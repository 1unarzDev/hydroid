"""The one mixer law: body effort -> per-thruster commands, with a correction applied the way a vehicle applies it.

Two families of vehicle mixer exist (docs/GLOSSARY.md "mixer family"):

  thrust space   the whole (corrected) effort is turned into thrust and allocated: T = part(C e+ + C- e- + trim),
                 command a = sgn(T) sqrt(|T| / k).
  effort space   each axis is decoupled alone and mixed in effort space, then the parts add in thrust:
                 T = sum_j p_j|p_j| with p_j = part((C or C-)[:, j] e_j), the trim is its own part; a = sgn(T) sqrt(|T|).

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


def measured(mm) -> Law:
    """A mixer identified from the readback (dict with space, Mp, Mn (n x 6)): per-component sign."""
    Mp, Mn = mm['Mp'], mm['Mn']
    return Law(mm['space'], lambda v: Mp @ np.maximum(v, 0) + Mn @ np.minimum(v, 0))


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
