"""ROS <-> hydroid frames, in one place (no rclpy here, so it is tested anywhere).

ROS is REP-103: body FLU (x forward, y left, z up), world ENU-like. hydroid is body FRD, world NED-like. The odom
frame's axes are whatever the vehicle uses, so the world map is a half turn about x: (x, y, z) -> (x, -y, -z),
yaw -> -yaw. That keeps hydroid's world right-handed and consistent with its body frame without assuming the odom
x axis points north or east (only consistency matters for identification).
"""
from __future__ import annotations

import math

import numpy as np

FLIP3 = np.array([1.0, -1.0, -1.0])


def quat_to_rpy(x, y, z, w):
    sinr = 2 * (w * x + y * z)
    cosr = 1 - 2 * (x * x + y * y)
    sinp = max(-1.0, min(1.0, 2 * (w * y - z * x)))
    siny = 2 * (w * z + x * y)
    cosy = 1 - 2 * (y * y + z * z)
    return math.atan2(sinr, cosr), math.asin(sinp), math.atan2(siny, cosy)


def odom_to_frd(pos, quat, lin, ang):
    """nav_msgs/Odometry parts (pose in the odom frame, twist in the child (body) frame) -> hydroid odom fields."""
    r, p, y = quat_to_rpy(*quat)
    return dict(pos=FLIP3 * np.asarray(pos, float), rpy=np.array([r, -p, -y]),
                lin=FLIP3 * np.asarray(lin, float), ang=FLIP3 * np.asarray(ang, float))


def effort_to_twist(e):
    """hydroid body effort (6, FRD: X Y Z K M N) -> Twist fields (linear xyz, angular xyz) in FLU."""
    e = np.asarray(e, float)
    return (e[0], -e[1], -e[2]), (e[3], -e[4], -e[5])


def twist_to_effort(linear, angular):
    return np.array([linear[0], -linear[1], -linear[2], angular[0], -angular[1], -angular[2]], float)


def pwm_to_effort(pwm, neutral=1500.0, span=400.0, reversed_=None):
    a = (np.asarray(pwm, float) - neutral) / span
    if reversed_ is not None:
        a = np.where(np.asarray(reversed_, bool), -a, a)
    return np.clip(a, -1.0, 1.0)


def depth_from_pressure(pa, surface=101325.0, rho=1000.0):
    return (float(pa) - surface) / (rho * 9.80665)
