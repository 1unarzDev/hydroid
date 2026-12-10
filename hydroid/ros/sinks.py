"""The ROS sinks (hydroid.io.sinks says what a sink is). Each takes the node the source spins, so publishing needs
no executor of its own."""
from __future__ import annotations

import time

import numpy as np

from ..io import sinks as SK
from . import convert as CV


def _topic(x):
    return x['topic'] if isinstance(x, dict) else x


class TwistSink(SK.Sink):
    """The contract: body effort as a Twist (FLU) on io.command; io.thrusters_out (when set) for per-thruster
    pulses. The vehicle's own mixer does the rest."""
    name = 'twist'

    def __init__(self, node, spec, io):
        from geometry_msgs.msg import Twist
        from std_msgs.msg import Float64MultiArray
        if 'command' not in io:
            raise ValueError(f'{spec.source}: io.command is required to drive (or use watch)')
        self.spec, self._Twist, self._F64 = spec, Twist, Float64MultiArray
        self.cmd_pub = node.create_publisher(Twist, io['command'], 10)
        self.thr_pub = None
        if io.get('thrusters_out'):
            self.thr_pub = node.create_publisher(Float64MultiArray, _topic(io['thrusters_out']), 10)
        self.caps = frozenset({'body'} | ({'thrusters'} if self.thr_pub else set()))

    def send_body(self, e):
        lin, ang = CV.effort_to_twist(np.clip(e, -1, 1))
        m = self._Twist()
        m.linear.x, m.linear.y, m.linear.z = map(float, lin)
        m.angular.x, m.angular.y, m.angular.z = map(float, ang)
        self.cmd_pub.publish(m)

    def send_thrusters(self, a):
        if self.thr_pub is None:
            return super().send_thrusters(a)
        self.thr_pub.publish(self._F64(data=[float(x) for x in np.clip(a, -1, 1)]))

    def stop(self):
        self.send_body(np.zeros(6))
        if self.thr_pub is not None:
            self.thr_pub.publish(self._F64(data=[0.0] * self.spec.n))


class ThrustersSink(SK.MixingSink):
    """Per-thruster commands only (io.thrusters_out, Float64MultiArray in [-1, 1]); body effort is mixed by
    hydroid."""
    name = 'thrusters'

    def __init__(self, node, spec, io):
        from std_msgs.msg import Float64MultiArray
        super().__init__(spec)
        self._F64 = Float64MultiArray
        self.pub = node.create_publisher(Float64MultiArray, _topic(io['thrusters_out']), 10)

    def _write(self, a):
        self.pub.publish(self._F64(data=[float(x) for x in a]))


class MavrosRcSink(SK.Sink):
    """An ArduSub-style autopilot through mavros: body effort as RC overrides (OverrideRCIn), refreshed at 20 Hz
    from a wall-clock thread (the autopilot drops overrides that stop coming). After DEADMAN s without a command
    the refresh sends neutral; close() sends neutral, then releases every mapped channel (0 = back to the pilot).
    It refuses to start without odometry: hydroid's safety (returns, bounds) needs it."""
    name = 'mavros_rc'
    caps = frozenset({'body'})
    RATE = 20.0

    def __init__(self, node, spec, io, odom_age, wait=3.0, deadman=SK.DEADMAN):
        try:
            from mavros_msgs.msg import OverrideRCIn
        except ImportError:
            raise ValueError('io.sink mavros_rc needs mavros_msgs (install ros-<distro>-mavros-msgs)') from None
        self.rc = SK.rc_config(io.get('rc'))
        t0 = time.monotonic()
        while not odom_age() < 0.5:
            if time.monotonic() - t0 > wait:
                raise ValueError(f'{spec.source}: io.sink mavros_rc refuses to start: no odometry on {io["odom"]} '
                                 f'in the last {wait:.0f} s')
            time.sleep(0.05)
        self._Msg, self.deadman = OverrideRCIn, deadman
        self.pub = node.create_publisher(OverrideRCIn, self.rc['topic'], 10)
        self._e, self._last, self._closed = np.zeros(6), time.monotonic(), False
        self.meta = dict(rc=dict(self.rc, sign=SK.RC_SIGN))
        self._tick = SK.Ticker(self._refresh, 1.0 / self.RATE)

    def _pub(self, ch):
        self.pub.publish(self._Msg(channels=ch))

    def _refresh(self):
        if self._closed:
            return
        e = self._e if time.monotonic() - self._last <= self.deadman else np.zeros(6)
        self._pub(SK.rc_pwm(e, self.rc))

    def send_body(self, e):
        self._e, self._last = np.clip(np.nan_to_num(np.asarray(e, float)), -1, 1), time.monotonic()
        self._pub(SK.rc_pwm(self._e, self.rc))

    def stop(self):
        self.send_body(np.zeros(6))

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._tick.stop()
        try:
            for _ in range(5):
                self._pub(SK.rc_pwm(np.zeros(6), self.rc))
                time.sleep(0.02)
        finally:
            for _ in range(3):
                self._pub(SK.rc_release(self.rc))
                time.sleep(0.02)


def make(node, spec, io, odom_age, observe=False):
    """The sink io.sink names (default twist); observe-only gets none."""
    kind = SK.kind(io, observe)
    if kind == 'none':
        return SK.NullSink()
    if kind == 'twist':
        return TwistSink(node, spec, io)
    if kind == 'thrusters':
        return ThrustersSink(node, spec, io)
    if kind == 'tether':
        return SK.TetherSink(spec, io['tether'])
    if kind == 'mavros_rc':
        return MavrosRcSink(node, spec, io, odom_age)
    raise ValueError(f'{spec.source}: unknown io.sink {kind!r}; one of {", ".join(SK.SINKS)}')
