"""Test-only ROS node: the boat end of an integration test (not a simulator product; crane is the simulator).

It listens to the per-thruster PWM the vehicle's real driver publishes (/thrusters/pwm), steps a faulted loopback
copy of the vehicle on the wall clock and publishes nav_msgs/Odometry (/odom/local, REP-103). It also publishes the
TRUE body wrench (/hydroid_test/wrench, Float64MultiArray FRD X Y Z K M N) so a test can measure leakage through the
real driver. The faults come from ``loopback.faulty(spec, seed)``, so an evaluator can rebuild the same truth.

    python3 -m hydroid_research.integration.plant_node --vehicle DIR --seed N
"""
from __future__ import annotations

import argparse
import math

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--vehicle', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--pwm', default='/thrusters/pwm')
    ap.add_argument('--odom', default='/odom/local')
    ap.add_argument('--rate', type=float, default=50.0)
    a = ap.parse_args(argv)
    import rclpy
    from nav_msgs.msg import Odometry
    from std_msgs.msg import Float64MultiArray, UInt16MultiArray
    from hydroid import loopback as L
    from hydroid.describe import spec as S
    from hydroid.ros.convert import pwm_to_effort
    sp = S.load(a.vehicle)
    pl = L.faulty(sp, a.seed)
    rclpy.init()
    node = rclpy.create_node('hydroid_test_plant')
    pub = node.create_publisher(Odometry, a.odom, 10)
    wpub = node.create_publisher(Float64MultiArray, '/hydroid_test/wrench', 10)
    state = dict(last=None)

    def on_pwm(msg):
        pl.send_thrusters(pwm_to_effort(np.asarray(msg.data, float)))
    node.create_subscription(UInt16MultiArray, a.pwm, on_pwm, 10)
    dt = 1.0 / a.rate

    def tick():
        pl.advance(dt)
        m = pl.measure()['odom']
        o = Odometry()
        o.header.stamp = node.get_clock().now().to_msg()
        o.header.frame_id, o.child_frame_id = 'odom', 'base_link'
        x, y, z = m['pos'][0], -m['pos'][1], -m['pos'][2]
        r, p, yw = m['rpy'][0], -m['rpy'][1], -m['rpy'][2]
        cr, sr, cp, spp, cy, sy = (math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2),
                                   math.cos(yw / 2), math.sin(yw / 2))
        o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = float(x), float(y), float(z)
        q = o.pose.pose.orientation
        q.w = cr * cp * cy + sr * spp * sy
        q.x = sr * cp * cy - cr * spp * sy
        q.y = cr * spp * cy + sr * cp * sy
        q.z = cr * cp * sy - sr * spp * cy
        t = o.twist.twist
        t.linear.x, t.linear.y, t.linear.z = float(m['lin'][0]), float(-m['lin'][1]), float(-m['lin'][2])
        t.angular.x, t.angular.y, t.angular.z = float(m['ang'][0]), float(-m['ang'][1]), float(-m['ang'][2])
        pub.publish(o)
        w = pl.ph.thr.wrench(pl.a)
        w[[0, 1, 5]] += pl.ph.bias
        wpub.publish(Float64MultiArray(data=[float(v) for v in w]))
    node.create_timer(dt, tick)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
