"""Leakage through a real vehicle stack: publish one body effort at a time on the command topic, read the test
plant's TRUE wrench, and report the effort-equivalent leakage (as in the validation matrix).

    python3 -m hydroid_research.integration.measure_leak --vehicle DIR --seed N [--command /cmd_vel_effort]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--vehicle', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--command', default='/cmd_vel_effort')
    ap.add_argument('--level', type=float, default=0.6)
    a = ap.parse_args(argv)
    import rclpy
    from geometry_msgs.msg import Twist
    from std_msgs.msg import Float64MultiArray
    from hydroid import loopback as L
    from hydroid.describe import spec as S
    from hydroid.ros.convert import effort_to_twist
    sp = S.load(a.vehicle)
    truth = L.faulty(sp, a.seed).ph
    full = np.abs(truth.thr.A) @ ((truth.thr.kf + truth.thr.kr) / 2)
    rclpy.init()
    node = rclpy.create_node('hydroid_test_leak')
    pub = node.create_publisher(Twist, a.command, 10)
    got = []
    node.create_subscription(Float64MultiArray, '/hydroid_test/wrench', lambda m: got.append(np.array(m.data)), 10)

    def hold(e, seconds):
        lin, ang = effort_to_twist(e)
        msg = Twist()
        msg.linear.x, msg.linear.y, msg.linear.z = map(float, lin)
        msg.angular.x, msg.angular.y, msg.angular.z = map(float, ang)
        got.clear()
        t_end = time.time() + seconds
        while time.time() < t_end:
            pub.publish(msg)
            rclpy.spin_once(node, timeout_sec=0.05)
        tail = got[len(got) // 2:]
        return np.mean(tail, axis=0) if tail else np.full(6, np.nan)
    hold(np.zeros(6), 3.0)
    rows = [k for k in (0, 1, 5) if full[k] > 1e-6]
    cross, per = 0.0, {}
    for i in rows:
        for sgn in (1, -1):
            e = np.zeros(6)
            e[i] = sgn * a.level
            w = hold(e, 3.0)
            c = max(abs(w[k]) / full[k] for k in rows if k != i)
            per[f'{i}{"+" if sgn > 0 else "-"}'] = float(c)
            cross = max(cross, c)
    w0 = hold(np.zeros(6), 3.0)
    still = max(abs(w0[k]) / full[k] for k in rows)
    print(json.dumps(dict(cross=float(cross), still=float(still), per=per)))


if __name__ == '__main__':
    main()
