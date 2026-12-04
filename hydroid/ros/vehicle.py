"""The Vehicle interface over ROS 2: one source (odometry plus optional taps) and one sink (where commands go),
both from the sidecar's ``io:``.

    io:
      command: /cmd_vel_effort        # geometry_msgs/Twist, body effort in [-1, 1] (FLU)   [needed to drive, twist]
      odom: /odom/local               # nav_msgs/Odometry                                    [needed]
      thrusters: {topic: /thrusters/pwm, type: pwm, neutral: 1500, span: 400}   # readback after the mixer
      thrusters_out: {topic: /hydroid/thrusters}   # std_msgs/Float64MultiArray per-thruster commands (optional)
      observed: /cmd_vel/applied      # the stack's own command Twist: watch uses it as the command; while hydroid
                                      # drives it is recorded as what the stack actually applied (optional)
      imu: /imu/data                  # sensor_msgs/Imu (optional)
      depth: {topic: /depth, type: float}          # std_msgs/Float64 (m, down) or type: pressure (FluidPressure)
      battery: /battery               # sensor_msgs/BatteryState (optional)
      steer: /azimuth/angles          # std_msgs/Float64MultiArray, measured azimuth angles (rad, joint axis; azimuths)
      surfaces: /fins/angles          # std_msgs/Float64MultiArray, measured deflections (rad, joint axis; surfaces)
      sink: twist                     # where commands go (default twist); see hydroid.io.sinks
      tether: {group: thrusters}      # sink tether: the pin group, one pin per thruster in the sidecar order
                                      #   (map: PATH, else $TETHER_MAP)
      rc: {channels: {pitch: 1, roll: 2, heave: 3, yaw: 4, surge: 5, sway: 6}, neutral: 1500, span: 400,
           topic: /mavros/rc/override}   # sink mavros_rc (these are the defaults; reversed: [axis, ...] flips)

Sinks: ``twist`` (io.command, plus io.thrusters_out when set: the vehicle mixes), ``thrusters`` (io.thrusters_out
only), ``tether`` (a bare vehicle's pins; 0.5 s deadman, always closed safe) and ``mavros_rc`` (RC overrides for an
ArduSub-style autopilot; 20 Hz refresh, released on close, needs odometry flowing). The per-thruster sinks mix body
effort with hydroid's own mixer and record it in the log meta (``mixer: {owner: hydroid, ...}``).

Topics are subscribed with sensor-data QoS. Commands go out at the caller's tick (hydroid ticks at 20 Hz while it
drives) and stop() publishes neutral several times. Time is the node clock, so use_sim_time works with crane.
"""
from __future__ import annotations

import threading
import time

import numpy as np

from ..io import sinks as SK
from . import convert as CV
from . import sinks as RS


class RosSource:
    """Odometry plus the optional taps, latest value per stream (behaviour as before the sink split)."""

    def __init__(self, node, spec, observe=False):
        from rclpy.qos import qos_profile_sensor_data
        from nav_msgs.msg import Odometry
        self.io = dict(spec.io or {})
        self.node, self.spec, self.observe = node, spec, observe
        self._lock = threading.Lock()
        self._latest = {}
        self._odom_t = None
        if 'odom' not in self.io:
            raise ValueError(f'{spec.source}: io.odom is required (the odometry topic)')
        node.create_subscription(Odometry, self.io['odom'], self._on_odom, qos_profile_sensor_data)
        self._optional(qos_profile_sensor_data)

    # ------------------------------------------------------------------ subscriptions
    def _optional(self, qos):
        io = self.io
        t = io.get('thrusters')
        if t:
            kind = t.get('type', 'pwm') if isinstance(t, dict) else 'pwm'
            topic = t['topic'] if isinstance(t, dict) else t
            if kind == 'pwm':
                from std_msgs.msg import UInt16MultiArray as M
            else:
                from std_msgs.msg import Float64MultiArray as M
            neutral = float(t.get('neutral', 1500)) if isinstance(t, dict) else 1500.0
            span = float(t.get('span', 400)) if isinstance(t, dict) else 400.0
            rev = t.get('reversed') if isinstance(t, dict) else None

            def on_thr(msg):
                a = np.asarray(msg.data, float)
                a = CV.pwm_to_effort(a, neutral, span, rev) if kind == 'pwm' else np.clip(a, -1, 1)
                self._put('thrusters', a=a)
            self.node.create_subscription(M, topic, on_thr, qos)
        if io.get('observed'):
            from geometry_msgs.msg import Twist

            name = 'body' if self.observe else 'body_applied'   # while hydroid drives: what the stack applied

            def on_obs(msg):
                self._put(name, e=CV.twist_to_effort((msg.linear.x, msg.linear.y, msg.linear.z),
                                                     (msg.angular.x, msg.angular.y, msg.angular.z)))
            self.node.create_subscription(Twist, io['observed'], on_obs, qos)
        for name in ('steer', 'surfaces'):    # measured joint angles (rad, about each URDF joint's axis): no frame flip
            if io.get(name):
                from std_msgs.msg import Float64MultiArray
                self.node.create_subscription(Float64MultiArray, io[name], lambda m, n=name: self._put(
                    n, a=np.asarray(m.data, float)), qos)
        if io.get('battery'):
            from sensor_msgs.msg import BatteryState
            self.node.create_subscription(BatteryState, io['battery'],
                                          lambda m: self._put('battery', v=np.array(m.voltage)), qos)
        if io.get('imu'):
            from sensor_msgs.msg import Imu
            self.node.create_subscription(Imu, io['imu'], lambda m: self._put(
                'imu', acc=CV.FLIP3 * np.array([m.linear_acceleration.x, m.linear_acceleration.y,
                                                m.linear_acceleration.z]),
                gyro=CV.FLIP3 * np.array([m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z])), qos)
        d = io.get('depth')
        if d:
            topic = d['topic'] if isinstance(d, dict) else d
            if isinstance(d, dict) and d.get('type') == 'pressure':
                from sensor_msgs.msg import FluidPressure
                self.node.create_subscription(FluidPressure, topic, lambda m: self._put(
                    'depth', z=np.array(CV.depth_from_pressure(m.fluid_pressure))), qos)
            else:
                from std_msgs.msg import Float64
                self.node.create_subscription(Float64, topic, lambda m: self._put('depth', z=np.array(m.data)), qos)

    def _on_odom(self, msg):
        p, q, tw = msg.pose.pose.position, msg.pose.pose.orientation, msg.twist.twist
        self._put('odom', **CV.odom_to_frd((p.x, p.y, p.z), (q.x, q.y, q.z, q.w),
                                           (tw.linear.x, tw.linear.y, tw.linear.z),
                                           (tw.angular.x, tw.angular.y, tw.angular.z)))
        self._odom_t = time.monotonic()

    def odom_age(self):
        """Wall seconds since the last odometry message (inf before the first)."""
        return np.inf if self._odom_t is None else time.monotonic() - self._odom_t

    def _put(self, name, **fields):
        with self._lock:
            self._latest[name] = fields

    def sample(self):
        with self._lock:
            return {k: dict(v) for k, v in self._latest.items()}


class RosVehicle:
    """One RosSource and one sink (io.sink) on one node; plans, drive and verify see only the Vehicle interface."""
    realtime = True

    def __init__(self, spec, node_name='hydroid', observe=False, use_sim_time=None):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        if not rclpy.ok():
            rclpy.init()
        self.spec, self.observe = spec, observe
        self.io = dict(spec.io or {})
        params = [] if use_sim_time is None else [rclpy.parameter.Parameter('use_sim_time', value=bool(use_sim_time))]
        self.node = rclpy.create_node(node_name, parameter_overrides=params)
        self.exec = None
        try:
            self.source = RosSource(self.node, spec, observe)
            self.exec = SingleThreadedExecutor()
            self.exec.add_node(self.node)
            self._spin = threading.Thread(target=self.exec.spin, daemon=True)
            self._spin.start()
            self.sink = RS.make(self.node, spec, self.io, self.source.odom_age, observe)   # after spin: odom flows
        except BaseException:
            self._shutdown()
            raise
        self.meta = dict(io_sink=SK.kind(self.io, observe), **self.sink.meta)

    @property
    def caps(self):
        return self.sink.caps

    # ------------------------------------------------------------------ Vehicle interface
    def now(self):
        return self.node.get_clock().now().nanoseconds * 1e-9

    def sleep(self, dt):
        end = self.now() + dt
        while self.now() < end:
            time.sleep(min(0.005, max(dt / 10, 0.001)))

    def sample(self):
        out = self.sink.sample()            # what a mixing sink wrote; a real readback tap wins
        out.update(self.source.sample())
        return out

    def send_body(self, e):
        self.sink.send_body(e)

    def send_thrusters(self, a):
        self.sink.send_thrusters(a)

    def stop(self):
        self.sink.stop()

    def close(self):
        try:
            for _ in range(5):
                self.stop()
                time.sleep(0.02)
        finally:
            try:
                self.sink.close()
            finally:
                self._shutdown()

    def _shutdown(self):
        if self.exec is not None:
            self.exec.shutdown()
        self.node.destroy_node()
