"""The Vehicle interface over ROS 2: the two-topic contract plus optional taps, from the sidecar's ``io:``.

    io:
      command: /cmd_vel_effort        # geometry_msgs/Twist, body effort in [-1, 1] (FLU)   [needed to drive]
      odom: /odom/local               # nav_msgs/Odometry                                    [needed]
      thrusters: {topic: /thrusters/pwm, type: pwm, neutral: 1500, span: 400}   # readback after the mixer
      thrusters_out: {topic: /hydroid/thrusters}   # std_msgs/Float64MultiArray per-thruster commands (optional)
      observed: /cmd_vel/applied      # the stack's own command Twist: watch uses it as the command; while hydroid
                                      # drives it is recorded as what the stack actually applied (optional)
      imu: /imu/data                  # sensor_msgs/Imu (optional)
      depth: {topic: /depth, type: float}          # std_msgs/Float64 (m, down) or type: pressure (FluidPressure)
      battery: /battery               # sensor_msgs/BatteryState (optional)

Topics are subscribed with sensor-data QoS. Commands go out at the caller's tick (hydroid ticks at 20 Hz while it
drives) and stop() publishes neutral several times. Time is the node clock, so use_sim_time works with crane.
"""
from __future__ import annotations

import threading
import time

import numpy as np

from . import convert as CV


class RosVehicle:
    realtime = True

    def __init__(self, spec, node_name='hydroid', observe=False, use_sim_time=None):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from geometry_msgs.msg import Twist
        from nav_msgs.msg import Odometry
        from std_msgs.msg import Float64MultiArray
        if not rclpy.ok():
            rclpy.init()
        self.io = dict(spec.io or {})
        self.spec, self.observe = spec, observe
        params = [] if use_sim_time is None else [rclpy.parameter.Parameter('use_sim_time', value=bool(use_sim_time))]
        self.node = rclpy.create_node(node_name, parameter_overrides=params)
        self._lock = threading.Lock()
        self._latest = {}
        self._Twist, self._F64 = Twist, Float64MultiArray
        if 'odom' not in self.io:
            raise ValueError(f'{spec.source}: io.odom is required (the odometry topic)')
        self.node.create_subscription(Odometry, self.io['odom'], self._on_odom, qos_profile_sensor_data)
        self.cmd_pub = None
        if not observe:
            if 'command' not in self.io:
                raise ValueError(f'{spec.source}: io.command is required to drive (or use watch)')
            self.cmd_pub = self.node.create_publisher(Twist, self.io['command'], 10)
        thr_out = self.io.get('thrusters_out')
        self.thr_pub = None
        if thr_out and not observe:
            self.thr_pub = self.node.create_publisher(Float64MultiArray, thr_out['topic'] if isinstance(thr_out, dict)
                                                      else thr_out, 10)
        self._optional(qos_profile_sensor_data)
        self.exec = SingleThreadedExecutor()
        self.exec.add_node(self.node)
        self._spin = threading.Thread(target=self.exec.spin, daemon=True)
        self._spin.start()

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

    def _put(self, name, **fields):
        with self._lock:
            self._latest[name] = fields

    # ------------------------------------------------------------------ Vehicle interface
    def now(self):
        return self.node.get_clock().now().nanoseconds * 1e-9

    def sleep(self, dt):
        end = self.now() + dt
        while self.now() < end:
            time.sleep(min(0.005, max(dt / 10, 0.001)))

    def sample(self):
        with self._lock:
            return {k: dict(v) for k, v in self._latest.items()}

    def send_body(self, e):
        if self.cmd_pub is None:
            return
        lin, ang = CV.effort_to_twist(np.clip(e, -1, 1))
        m = self._Twist()
        m.linear.x, m.linear.y, m.linear.z = map(float, lin)
        m.angular.x, m.angular.y, m.angular.z = map(float, ang)
        self.cmd_pub.publish(m)

    def send_thrusters(self, a):
        if self.thr_pub is None:
            raise RuntimeError('no per-thruster output: set io.thrusters_out in hydroid.yaml')
        self.thr_pub.publish(self._F64(data=[float(x) for x in np.clip(a, -1, 1)]))

    def stop(self):
        self.send_body(np.zeros(6))
        if self.thr_pub is not None:
            self.thr_pub.publish(self._F64(data=[0.0] * self.spec.n))

    def close(self):
        try:
            for _ in range(5):
                self.stop()
                time.sleep(0.02)
        finally:
            self.exec.shutdown()
            self.node.destroy_node()
