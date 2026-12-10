"""Actuator kinds: one module per kind, each saying what its actuators add to the fit, the plans and the report.

The fit is linear in every identified actuator gain, so a kind hands the fit its regressors as the per-sample wrench
per unit of each gain (``Block``); the fit owns smoothing, the sample mask and placing rows into the equations, and
simply adds blocks up. A kind also names the streams it reads (``streams``: ``Dataset`` attribute -> measured) and
whether each is a command (delayed and lagged with the profiled values) or a measured state (used as is: a measured
fin or steer angle must not get the thruster lag).

    params(rows, gains)            [(name, prior mean, prior sd)] in registration order (it sets the least-squares
                                   vector and the random-draw order, so it is part of reproducibility)
    blocks(st, nu_r, vs, gains, rows)  [Block]: raw regressors before smoothing (st: stream -> state)
    reference_force(...)           force (N, 3) at the prior gains, for the CG-offset term spanning all actuators
    bollard(gains)                 coefficients of the gains in the total forward thrust at full surge
    apply(ph, sol, lag, d)         write the fitted gains into a Physical (d: identified CG offset)
    excite(spec, tc, plan, ...)    extra primitives that excite this kind's gains

``uses_flow``: its regressors depend on the relative velocity (a fin's lift); otherwise they are reused across the
fit's current search.

``ties_masses``: a kind that models the physical actuators (thrusters) makes the Coriolis/Munk forces follow the
masses exactly; one that identifies an unknown mixer (body gains) gets free Coriolis coefficients instead, since
each row's scale is its own.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Block:
    """Regressors of k gains. ``sig`` (N,) or (N, k) with ``dirs`` (k, 6): column f's wrench is sig[:, f] * dirs[f]
    (a 1-D ``sig`` is shared by every column); or ``sig`` (N, k, 6) with ``dirs`` None: a wrench direction that moves
    from sample to sample (a steered thruster, a fin's lift)."""
    names: tuple
    sig: np.ndarray
    dirs: np.ndarray = None


class Kind:
    key = ''
    streams = {'thr': False}       # Dataset stream -> measured (True: a measured state, not lagged or delayed)
    ties_masses = True
    uses_flow = False              # its regressors read the relative velocity nu_r (else the fit caches them while
                                   # it searches the current)

    def params(self, rows, gains):
        return []

    def blocks(self, st, nu_r, vs, gains, rows):
        return []

    def reference_force(self, st, nu_r, vs, smooth):
        return None

    def bollard(self, gains):
        return {}

    def apply(self, ph, sol, lag, d):
        pass

    def excite(self, spec, tc, plan, levels=(), thrusters=False):
        return []

    def describe(self, spec):
        """Lines for ``hydroid check``: each actuator, the commands it reads and the axes it pushes."""
        return []


def groups(spec, prior, actuator, shape='linear', axes=()):
    """The kinds a fit on ``actuator`` commands uses for this vehicle, in a fixed order."""
    if actuator == 'none':
        return []
    extra = []
    if getattr(spec, 'surfaces', None):
        from .surface import SurfaceKind
        extra.append(SurfaceKind(spec, prior))
    if actuator == 'body':
        from .body import BodyKind
        return [BodyKind(spec, prior, shape, axes)] + extra
    from .thruster import ThrusterKind
    return [ThrusterKind(spec, prior)] + extra


def kinds(spec):
    """The physical actuator kinds of a vehicle (what plans excite and ``hydroid check`` lists)."""
    return groups(spec, None, 'thrusters')


def pushes(col, spec, rows=None, tol=0.05):
    """Axis names an actuator's wrench column (6,) touches, each marked '(coupled)' when the vehicle cannot push that
    axis on its own (only together with others) and '(at speed)' for a surface-only axis."""
    from ..model.actuators import AXES, PLANAR, VERTICAL
    rows = rows or (list(PLANAR) + (list(VERTICAL) if spec.submerged else []))
    col = np.abs(np.asarray(col, float))
    big = col[rows].max() if len(rows) else 0.0
    free = set(spec.axes())
    out = []
    for r in rows:
        if col[r] > tol * max(big, 1e-9):
            out.append(AXES[r] if AXES[r] in free else f'{AXES[r]} (coupled)')
    return out
