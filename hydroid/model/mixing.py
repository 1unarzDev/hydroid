"""The one mixer law: body effort -> per-thruster commands, with a correction applied the way a vehicle applies it.

Two families of vehicle mixer exist (docs/GLOSSARY.md "mixer family"):

  thrust space   the whole (corrected) effort is turned into thrust and allocated: T = part(C e+ + C- e- + trim),
                 command a = sgn(T) sqrt(|T| / k).
  effort space   each axis is decoupled alone and mixed in effort space, then the parts add in thrust:
                 T = sum_j p_j|p_j| with p_j = part((C or C-)[:, j] e_j), the trim is its own part;
                 a = sgn(T) sqrt(|T|).

``part`` is the mixer's linear map from a 6-vector to per-(virtual) thruster values. Which map is a property of
the mixer, not of the law:

  * hydroid's stand-in mixer (``actuators.Mixer``: the loopback plant, hydroid's own mixer on the tether/thrusters
    sinks) maps through the nominal geometry;
  * a measured mixer (``measured(mm)``, identified from a per-thruster readback by ``export.derive.mixer_fit``) maps
    through its fitted per-sign columns, the sign taken per component.

Commands are scaled down together when any exceeds 1 (the vehicle keeps the direction, loses magnitude).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np

ALL6 = (0, 1, 2, 3, 4, 5)


@dataclass
class Law:
    """What a mixer needs to be applied: its family, linear part, the body axes it reads, the thrust scale k
    (thrust space; 1 = already in command^2 units) and, for steerable thrusters, ``turn(T) -> (T, angles)``."""
    space: str
    part: Callable[[np.ndarray], np.ndarray]
    axes: Sequence[int] = ALL6
    k: object = 1.0
    turn: Optional[Callable] = None


def turn(T, n, steered, ranges):
    """Virtual thrusts -> (per-thruster thrust (n,), steered angles). ``T`` holds the n thrusters' thrust along their
    zero-angle direction, then, per steered thruster j (``steered``, in order), its thrust at +90 deg; the angle is
    atan2 of the pair. Out of ``ranges`` [(lo, hi)] the thruster reverses when the opposite angle is in range, else it
    takes the nearest angle in range and keeps the projection. An azimuth mixer is linear in these virtual thrusts."""
    T = np.asarray(T, float)
    Tr, ang = T[:n].copy(), np.zeros(len(steered))
    for k, j in enumerate(steered):
        t0, t1 = T[j], T[n + k]
        mag, th = float(np.hypot(t0, t1)), float(np.arctan2(t1, t0))
        lo, hi = ranges[k]
        if mag < 1e-12:
            th = float(np.clip(0.0, lo, hi))
        elif not lo <= th <= hi:
            alt = th - np.pi * np.sign(th)
            if lo <= alt <= hi:
                th, mag = float(alt), -mag
            else:
                thc = float(np.clip(th, lo, hi))
                mag, th = mag * float(np.cos(th - thc)), thc
        Tr[j], ang[k] = mag, th
    return Tr, ang


def virtual(T, ang, steered):
    """The inverse of ``turn``: per-thruster thrust T (N, n) and measured angles ang (N, n_steered) -> virtual thrusts
    (N, n + n_steered): a steered thruster's thrust split along its zero-angle and +90 deg directions."""
    T = np.atleast_2d(np.asarray(T, float))
    if not steered:
        return T
    ang = np.atleast_2d(np.asarray(ang, float))
    out = T.copy()
    extra = []
    for k, j in enumerate(steered):
        out[:, j] = T[:, j] * np.cos(ang[:, k])
        extra.append(T[:, j] * np.sin(ang[:, k]))
    return np.column_stack([out] + extra)


def measured(mm) -> Law:
    """A mixer identified from the readback (dict with space, Mp, Mn (n x 6); with steered thrusters also
    ``steered`` [j] and ``ranges`` [(lo, hi)], the rows of Mp/Mn then being virtual thrusters, see ``turn``)."""
    Mp, Mn = mm['Mp'], mm['Mn']
    st = list(mm.get('steered') or ())
    tf = None
    if st:
        n, rg = Mp.shape[0] - len(st), list(mm['ranges'])
        tf = lambda T: turn(T, n, st, rg)
    return Law(mm['space'], lambda v: Mp @ np.maximum(v, 0) + Mn @ np.minimum(v, 0), turn=tf)


def mix(law: Law, e, C=None, Cn=None, trim=None):
    """(thruster commands (n,), steered angles or None) for body effort ``e`` with decoupling C (positive efforts),
    C- (negative efforts; default C) and a trim effort added, applied the way the law's family applies them."""
    e = np.asarray(e, dtype=float)
    C = np.eye(6) if C is None else C
    Cn = C if Cn is None else Cn
    if law.space == 'effort':
        T = np.zeros_like(law.part(np.zeros(6)))
        for j in law.axes:
            if e[j] == 0:
                continue
            p = law.part((C if e[j] > 0 else Cn)[:, j] * e[j])
            T += p * np.abs(p)
        if trim is not None and np.any(trim):
            p = law.part(np.asarray(trim, float))
            T += p * np.abs(p)
        k = 1.0
    else:
        v = C @ np.maximum(e, 0) + Cn @ np.minimum(e, 0)
        if trim is not None:
            v = v + trim
        T = law.part(v)
        k = law.k
    ang = None
    if law.turn is not None:
        T, ang = law.turn(T)
    a = np.sign(T) * np.sqrt(np.abs(T) / k)
    peak = np.max(np.abs(a)) if a.size else 0.0
    return (a / peak if peak > 1.0 else a), ang
