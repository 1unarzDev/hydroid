"""FRD <-> FLU, in one place.

hydroid works in body FRD (x forward, y starboard, z down) and a NED-like world; ROS (REP-103), astro's vehicle
configs and the planar sim use body FLU (x forward, y port, z up) and an ENU-like world. The two differ by a half
turn about x, so every conversion is a sign flip of y and z (and of the moments about them), and each one is its own
inverse: the same function goes either way.

  vectors (x, y, z), angular rates (p, q, r), Euler angles (roll, pitch, yaw)    FLIP3
  6-axis efforts and wrenches (X, Y, Z, K, M, N)                                FLIP6
  planar triples (surge, sway, yaw)                                             PLANAR
  tensors (inertia)                                                             S T S with S = diag(FLIP3)
  sign-split matrix pairs (decoupling, body gains)                              ``split_pair``: a positive command on
                                                                                a flipped axis is a negative one in
                                                                                the other frame, so its column comes
                                                                                from the other matrix
"""
from __future__ import annotations

import math

import numpy as np

FLIP3 = np.array([1.0, -1.0, -1.0])
FLIP6 = np.array([1.0, -1.0, -1.0, 1.0, -1.0, -1.0])
PLANAR = FLIP3                                   # (surge, sway, yaw)
FLU_TO_FRD = np.diag(FLIP3)                      # also FRD_TO_FLU
FRD_TO_FLU = FLU_TO_FRD


def vec(v):
    """A body vector, rate or (roll, pitch, yaw) triple in the other frame."""
    return FLIP3 * np.asarray(v, float)


def six(v):
    """A 6-axis effort or wrench (X, Y, Z, K, M, N) in the other frame."""
    return FLIP6 * np.asarray(v, float)


def planar(v):
    """A planar (surge, sway, yaw) triple in the other frame."""
    return PLANAR * np.asarray(v, float)


def tensor(T):
    """A 3x3 tensor (inertia) in the other frame."""
    return FLU_TO_FRD @ np.asarray(T, float) @ FLU_TO_FRD


def interval(lo, hi, flip):
    """A 90 % interval (lo, hi) of a vector flipped by ``flip``: negated entries swap their ends."""
    a, b = flip * np.asarray(lo, float), flip * np.asarray(hi, float)
    return np.minimum(a, b), np.maximum(a, b)


def split_pair(Mp, Mn, flip=None):
    """A sign-split pair of square matrices (rows and columns on the same axes, e.g. a decoupling C, C- or body
    gains Gp, Gn) in the other frame. ``flip`` defaults to FLIP6 for 6x6 and PLANAR for 3x3."""
    Mp, Mn = np.asarray(Mp, float), np.asarray(Mn, float)
    flip = (FLIP6 if Mp.shape[0] == 6 else PLANAR) if flip is None else np.asarray(flip, float)
    out = {1: np.eye(len(flip)), -1: np.eye(len(flip))}
    for s in (1, -1):
        for j in range(len(flip)):
            src = Mp if s * flip[j] > 0 else Mn
            out[s][:, j] = flip * src[:, j] * flip[j]
    return out[1], out[-1]


def signed_axis(name, flip):
    """A signed-axis label ('sway+') in the other frame ('sway-' when the axis flips)."""
    axis, sign = name[:-1], name[-1]
    return axis + (sign if flip > 0 else {'+': '-', '-': '+'}[sign])


def heading_deg(direction):
    """Planar heading in degrees, counter-clockwise from +x in FLU, of an FRD direction (a thruster's push)."""
    d = vec(direction)
    return math.degrees(math.atan2(d[1], d[0]))
