"""Plans: which primitives to run, simple to thorough. Each is a list of primitives sized to the vehicle and arena.

quick      still, then single-axis steps at three levels per actuated axis (both signs). The classic ladder,
           generalised to any actuated axis set, plus what each actuator kind adds (coupled-thruster ladders, turns
           at speed for surfaces, roll/pitch doublets on a sub). ~10 minutes on a boat.
standard   quick plus doublets (fast transients: added mass, lag), longer steps up to full effort, and, when a
           per-thruster output exists, one pulse per thruster (asymmetry, dead or reversed thrusters).
optimized  not a fixed list (plans/optimized.py): standard, then rounds of the manoeuvres that shrink the corrections'
           uncertainty most per second of water until it plateaus or the budget ends, then held-out validation
           flights and a ready / not ready verdict; the study's validation-flight refit (CLID) only behind a flag.
"""
from __future__ import annotations

import numpy as np

from .. import actuate as A
from ..model.physical import nominal
from . import primitives as PR

PLANAR_AXES = ('surge', 'sway', 'yaw')
VERTICAL_AXES = ('heave',)


def time_constants(spec, prior):
    """Rough rise and coast times per axis from the prior (sizes holds and coasts)."""
    M = np.diag(prior.M)
    out = {}
    for i, a in enumerate(PLANAR_AXES):
        tau = M[i] / max(prior.lin[i] + prior.quad[i] * 0.5, 1e-3)
        out[a] = float(np.clip(3 * tau, 3.0, 12.0))
    if prior.vertical is not None:
        v = prior.vertical
        out['heave'] = float(np.clip(3 * v.m_w / max(v.d1_w + 0.3 * v.d2_w, 1e-3), 3.0, 10.0))
        # roll and pitch: the restoring period (a doublet's half is a quarter of it, the coast two periods)
        for a, I, k in (('roll', v.I_p, v.k_p), ('pitch', v.I_q, v.k_q)):
            out[a + '_period'] = float(2 * np.pi * np.sqrt(I / k)) if k > 0 else 4.0
            out[a] = float(np.clip(2 * out[a + '_period'], 3.0, 10.0))
    return out


def plan_axes(spec):
    ax = [a for a in PLANAR_AXES if a in spec.axes()]
    if spec.submerged:
        ax += [a for a in VERTICAL_AXES if a in spec.axes()]
    return ax


def quick(spec, prior=None, levels=(0.3, 0.6, 0.9), arena=None, fit_check=True, thrusters=False):
    prior = prior or nominal(spec)
    arena = arena or spec.arena or {}
    tc = time_constants(spec, prior)
    prims = [PR.still(20.0)]
    for a in plan_axes(spec):
        for lvl in levels:
            for sgn in (1, -1):
                prims.append(PR.step(a, sgn * lvl, hold=tc[a], coast=tc[a]))
    prims += _coupled(spec, tc, levels, thrusters)
    prims.append(PR.still(10.0))
    return fit_to_arena(prims, spec, prior, arena) if fit_check else prims


def _coupled(spec, tc, levels, thrusters):
    """What each actuator kind adds to the quick ladder (e.g. a step ladder for a thruster that pushes only coupled
    axes, which no single body axis can excite alone)."""
    out = []
    for k in A.kinds(spec):
        out += k.excite(spec, tc, 'quick', levels, thrusters)
    return out


def standard(spec, prior=None, arena=None, thrusters=False, fit_check=True):
    prior = prior or nominal(spec)
    arena = arena or spec.arena or {}
    tc = time_constants(spec, prior)
    prims = quick(spec, prior, levels=(0.35, 0.7, 1.0), arena=arena, fit_check=False, thrusters=thrusters)[:-1]
    for a in plan_axes(spec):
        for lvl in (0.6, -0.6):
            prims.append(PR.doublet(a, lvl, half=max(1.0, tc[a] / 4), coast=tc[a]))
    for k in A.kinds(spec):
        prims += k.excite(spec, tc, 'standard', thrusters=thrusters)
    prims.append(PR.still(10.0))
    return fit_to_arena(prims, spec, prior, arena) if fit_check else prims


ATT_MIN_LEVEL = 0.05    # a roll / pitch primitive scaled below this effort is dropped (below the thrusters' deadband)


def fit_to_arena(prims, spec, prior, arena):
    """Shrink holds until every primitive's pessimistic footprint fits; drop what still cannot. A roll / pitch
    primitive (driven open loop) is scaled down in level instead until its pessimistic attitude excursion stays within
    primitives.attitude_max() (12-06: the quick plan's 0.5-0.8 roll / pitch doublets tumble a BlueROV2 heavy, BG 1 cm);
    dropped when that needs less than ATT_MIN_LEVEL."""
    var = PR.variants(spec, prior)
    att_max = PR.attitude_max()
    out = []
    for p in prims:
        for _ in range(4):
            got = PR.footprints([p], spec, var, arena)
            if got:
                out.append(got[0])
                break
            if p.kind == 'still':
                break
            att = p.meta.get('attitude')
            if att is not None and att > att_max:
                f = 0.8 * att_max / att            # the response is close to linear in the level
                if abs(p.level) * f < ATT_MIN_LEVEL:
                    break
                p.phases = [(d, np.asarray(c, float) * f, name) for d, c, name in p.phases]
                p.level = float(p.level * f)
                continue
            p.phases = [(d * (0.6 if name != 'coast' else 1.0), c, name) for d, c, name in p.phases]
    return out


def spin(spec, prior=None, level=0.4, hold=2.0, coast=4.0, arena=None):
    """The sign check's short plan (``hydroid check --spin``): a still, then each thruster alone at +-level."""
    from ..model.physical import nominal
    prior = prior or nominal(spec)
    prims = [PR.still(10.0)]
    for j, t in enumerate(spec.thrusters):
        for sgn in (1, -1):
            prims.append(PR.pulse(spec.n, j, sgn * level, hold=hold, coast=coast, name=t.name))
    return fit_to_arena(prims, spec, prior, arena if arena is not None else (spec.arena or {}))


PLANS = {'quick': quick, 'standard': standard}
