"""The ROS sinks through RosVehicle, with a fake vehicle on the other side (a probe node publishing odometry and
listening to what hydroid sends). Needs rclpy (the ROS container); mavros_rc also needs mavros_msgs."""
import copy
import threading
import time
from pathlib import Path

import numpy as np
import pytest

rclpy = pytest.importorskip('rclpy')

from geometry_msgs.msg import Twist  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from std_msgs.msg import Float64MultiArray  # noqa: E402

from hydroid.describe import spec as S  # noqa: E402
from hydroid.ros.vehicle import RosVehicle  # noqa: E402

DESC = Path(__file__).resolve().parents[1] / 'descriptions'
NS = '/hydroid_test'


class Probe:
    """Publishes odometry at 50 Hz (when ``odom``) and records every message on the given topics."""

    def __init__(self, subs, odom=True):
        from rclpy.executors import SingleThreadedExecutor
        self.node = rclpy.create_node('hydroid_probe')
        self.got = {t: [] for t, _ in subs}
        for topic, typ in subs:
            self.node.create_subscription(typ, topic, self.got[topic].append, 50)
        if odom:
            pub = self.node.create_publisher(Odometry, NS + '/odom', 10)
            self.node.create_timer(0.02, lambda: pub.publish(Odometry()))
        self.exec = SingleThreadedExecutor()
        self.exec.add_node(self.node)
        threading.Thread(target=self.exec.spin, daemon=True).start()

    def close(self):
        self.exec.shutdown()
        self.node.destroy_node()


def until(cond, seconds=3.0):
    t0 = time.monotonic()
    while not cond() and time.monotonic() - t0 < seconds:
        time.sleep(0.02)
    return cond()


@pytest.fixture
def ros():
    rclpy.init()
    yield
    rclpy.try_shutdown()


def spec_with(io):
    sp = copy.copy(S.load(DESC / 'omni_boat'))
    sp.io = dict(io, odom=NS + '/odom')
    return sp


def test_twist_sink_is_the_contract(ros):
    probe = Probe([(NS + '/cmd', Twist), (NS + '/thr', Float64MultiArray)])
    veh = RosVehicle(spec_with({'command': NS + '/cmd', 'thrusters_out': NS + '/thr'}))
    try:
        assert veh.caps == {'body', 'thrusters'} and veh.meta == {'io_sink': 'twist'}
        assert until(lambda: 'odom' in veh.sample())
        for _ in range(5):
            veh.send_body([0.5, 0.25, 0, 0, 0, 0.1])
            veh.send_thrusters([0.1, 0.2, 0.3, 0.4])
            time.sleep(0.05)
        assert until(lambda: probe.got[NS + '/cmd'] and probe.got[NS + '/thr'])
        m = probe.got[NS + '/cmd'][-1]
        assert (m.linear.x, m.linear.y, m.angular.z) == (0.5, -0.25, -0.1)       # FRD -> FLU
        assert list(probe.got[NS + '/thr'][-1].data) == [0.1, 0.2, 0.3, 0.4]
    finally:
        veh.close()
    assert until(lambda: probe.got[NS + '/cmd'][-1].linear.x == 0.0, 1.0)       # neutral on close
    probe.close()


def test_thrusters_sink_mixes_and_records_the_mixer(ros):
    probe = Probe([(NS + '/thr', Float64MultiArray)])
    veh = RosVehicle(spec_with({'thrusters_out': {'topic': NS + '/thr'}, 'sink': 'thrusters'}))
    try:
        assert veh.meta['io_sink'] == 'thrusters' and veh.meta['mixer']['owner'] == 'hydroid'
        until(lambda: 'odom' in veh.sample())
        veh.send_body([0.5, 0, 0, 0, 0, 0])
        assert until(lambda: probe.got[NS + '/thr'])
        assert np.allclose(veh.sample()['thrusters']['a'], probe.got[NS + '/thr'][-1].data)
    finally:
        veh.close()
        probe.close()


def test_mavros_rc_refresh_neutral_and_release(ros):
    pytest.importorskip('mavros_msgs')
    from mavros_msgs.msg import OverrideRCIn
    probe = Probe([(NS + '/rc', OverrideRCIn)])
    veh = RosVehicle(spec_with({'sink': 'mavros_rc', 'rc': {'topic': NS + '/rc'}}))
    got = probe.got[NS + '/rc']
    try:
        assert veh.caps == {'body'} and veh.meta['rc']['channels']['surge'] == 5
        veh.send_body([0.5, 0, 0.25, 0, 0, 0])
        n0 = len(got)
        time.sleep(0.3)                                  # no new command: the 20 Hz refresh repeats it
        assert len(got) - n0 >= 3
        ch = list(got[-1].channels)
        assert ch[4] == 1700 and ch[2] == 1400 and ch[6:] == [OverrideRCIn.CHAN_NOCHANGE] * 12
        time.sleep(0.7)                                  # past the deadman: neutral
        assert list(got[-1].channels)[:6] == [1500] * 6
    finally:
        veh.close()
    assert until(lambda: list(got[-1].channels)[:6] == [OverrideRCIn.CHAN_RELEASE] * 6, 1.0)
    assert any(list(m.channels)[:6] == [1500] * 6 for m in got[-8:])       # neutral before the release
    n = len(got)
    time.sleep(0.2)
    assert len(got) == n                                  # nothing after close
    probe.close()


def test_mavros_rc_refuses_without_odometry(ros):
    pytest.importorskip('mavros_msgs')
    with pytest.raises(ValueError, match='refuses to start: no odometry'):
        RosVehicle(spec_with({'sink': 'mavros_rc', 'rc': {'topic': NS + '/rc'}}))
