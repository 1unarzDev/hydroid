"""Plans: which primitives to run, simple to thorough. Each is a list of primitives sized to the vehicle and arena.

quick      still, then single-axis steps at three levels per actuated axis (both signs). The classic ladder,
           generalised to any actuated axis set. ~10 minutes on a boat.
standard   quick plus doublets (fast transients: added mass, lag), longer steps up to full effort, and, when a
           per-thruster output exists, one pulse per thruster (asymmetry, dead or reversed thrusters).
optimized  standard plus closed-loop validation flights and the validation-driven refit (from the study, where it
           was the method that made models ready; proven there on simulated ROV step tasks only). Not built yet.
"""
from __future__ import annotations

import numpy as np

from ..model.physical import nominal
from . import primitives as PR

PLANAR_AXES = ('surge', 'sway', 'yaw')
VERTICAL_AXES = ('heave',)


def _time_constants(spec, prior):
    """Rough rise and coast times per axis from the prior (sizes holds and coasts)."""
    M = np.diag(prior.M)
    out = {}
    for i, a in enumerate(PLANAR_AXES):
        tau = M[i] / max(prior.lin[i] + prior.quad[i] * 0.5, 1e-3)
        out[a] = float(np.clip(3 * tau, 3.0, 12.0))
    if prior.vertical is not None:
        v = prior.vertical
        out['heave'] = float(np.clip(3 * v.m_w / max(v.d1_w + 0.3 * v.d2_w, 1e-3), 3.0, 10.0))
    return out


def _axes(spec):
    ax = [a for a in PLANAR_AXES if a in spec.axes()]
    if spec.submerged:
        ax += [a for a in VERTICAL_AXES if a in spec.axes()]
    return ax


def quick(spec, prior=None, levels=(0.3, 0.6, 0.9), arena=None, fit_check=True, thrusters=False):
    prior = prior or nominal(spec)
    arena = arena or spec.arena or {}
    tc = _time_constants(spec, prior)
    prims = [PR.still(20.0)]
    for a in _axes(spec):
        for lvl in levels:
            for sgn in (1, -1):
                prims.append(PR.step(a, sgn * lvl, hold=tc[a], coast=tc[a]))
    prims += _coupled(spec, tc, levels, thrusters)
    prims.append(PR.still(10.0))
    return _fit(prims, spec, prior, arena) if fit_check else prims


def _coupled(spec, tc, levels, thrusters):
    """Step ladders for thrusters that push only coupled axes (no single body axis can excite them alone)."""
    out = []
    for j, touched in spec.coupled():
        t = max(tc.get(a, 5.0) for a in touched)
        for lvl in levels:
            for sgn in (1, -1):
                if thrusters:
                    p = PR.pulse(spec.n, j, sgn * lvl, hold=t, coast=t, name=spec.thrusters[j].name)
                    p.kind = 'step'
                    out.append(p)
                else:   # body efforts on each touched axis; the vehicle's own mixer decides what it can do
                    out += [PR.step(a, sgn * lvl, hold=t, coast=t) for a in touched if a not in spec.axes()]
    return out


def standard(spec, prior=None, arena=None, thrusters=False, fit_check=True):
    prior = prior or nominal(spec)
    arena = arena or spec.arena or {}
    tc = _time_constants(spec, prior)
    prims = quick(spec, prior, levels=(0.35, 0.7, 1.0), arena=arena, fit_check=False, thrusters=thrusters)[:-1]
    for a in _axes(spec):
        for lvl in (0.6, -0.6):
            prims.append(PR.doublet(a, lvl, half=max(1.0, tc[a] / 4), coast=tc[a]))
    if thrusters:
        for j, t in enumerate(spec.thrusters):
            for lvl in (0.5, -0.5):
                prims.append(PR.pulse(spec.n, j, lvl, hold=3.0, coast=4.0, name=t.name))
    prims.append(PR.still(10.0))
    return _fit(prims, spec, prior, arena) if fit_check else prims


def _fit(prims, spec, prior, arena):
    """Shrink holds until every primitive's pessimistic footprint fits; drop what still cannot."""
    var = PR.variants(spec, prior)
    out = []
    for p in prims:
        for _ in range(4):
            got = PR.footprints([p], spec, var, arena)
            if got:
                out.append(got[0])
                break
            if p.kind == 'still':
                break
            p.phases = [(d * (0.6 if name != 'coast' else 1.0), c, name) for d, c, name in p.phases]
    return out


PLANS = {'quick': quick, 'standard': standard}
