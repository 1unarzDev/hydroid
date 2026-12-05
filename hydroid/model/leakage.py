"""Cross-axis leakage: the one metric behind the export gate, the validation matrix and ``hydroid verify``.

Effort-equivalent: an off-axis wrench (or force) divided by that axis's full-effort scale ``full``. 0.05 means
"pushing this axis leaks 5 % of a full command on another axis".

  * ``leakage`` *predicts* it through a model: each actuated planar axis pushed at +-level (halved while the
    command saturates, so the test stays within the vehicle's authority), the largest other-axis wrench (cross); and
    the wrench at zero command (still). The export gate runs it on posterior draws, the matrix on the truth. Both
    normalise by the thrusters' reach (every thruster helping at full).
  * ``cross_of`` is the per-hold step; ``hydroid verify`` calls it on the force *measured* from odometry, normalised
    by the card's effort gain (a body-path card has no thruster reach, so verify cannot use it). The two numbers are
    therefore comparable before/after on one vehicle, not across the two uses.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from .actuators import PLANAR as PLANAR_ROWS


def cross_of(w, pushed: int, full, rows: Sequence[int]) -> float:
    """Largest |w_k| / full_k over ``rows`` other than ``pushed`` (0 when there is none)."""
    return max([0.0] + [abs(w[k]) / full[k] for k in rows if k != pushed])


def leakage_rows(push: Callable, full, axes: Sequence[int], bias6=None, level: float = 0.6, sat: float = 0.98,
                 halvings: int = 4):
    """Per planar row (X, Y, N): (cross (3,), still (3,)). cross[k] is the largest |w_k| / full_k over every pushed
    axis other than k; still[k] the zero-command one. ``leakage`` is their maxima."""
    bias6 = np.zeros(6) if bias6 is None else np.asarray(bias6, float)
    rows = [k for k in PLANAR_ROWS if full[k] > 1e-6]
    cross, still = np.zeros(3), np.zeros(3)
    for i in axes:
        for sgn in (1, -1):
            lvl = level
            for _ in range(halvings):
                e = np.zeros(6)
                e[i] = sgn * lvl
                w, a = push(e)
                if a is None or np.max(np.abs(a)) < sat:
                    break
                lvl *= 0.5
            w = w + bias6
            for r, k in enumerate(PLANAR_ROWS):
                if k in rows and k != i:
                    cross[r] = max(cross[r], abs(w[k]) / full[k])
    w0, _ = push(np.zeros(6))
    w0 = w0 + bias6
    for r, k in enumerate(PLANAR_ROWS):
        if k in rows:
            still[r] = abs(w0[k]) / full[k]
    return cross, still


def leakage(push: Callable, full, axes: Sequence[int], bias6=None, level: float = 0.6, sat: float = 0.98,
            halvings: int = 4):
    """(cross, still) for ``push(e6) -> (wrench6, thruster commands or None)``; ``full`` (6,) per-axis scale;
    ``axes`` the planar axes to push; ``bias6`` a constant wrench added to every result (the vehicle's bias)."""
    cross, still = leakage_rows(push, full, axes, bias6, level, sat, halvings)
    return float(cross.max()), float(still.max())
