"""What any correction could achieve on the truth (validation.md G1 re-anchor and G10(b) harmful perturbations).

The vehicle's own stack can apply a correction only through its mixer's pre-matrix and trim: decoupling C (positive
efforts) and C- (negative efforts) on the axes the mixer pushes, and a constant trim effort on them. ``best`` searches
that whole space on the loopback truth for the correction minimising the same max-over-axes-and-signs cross leakage
G1 scores (the study's oracle: it sees the truth, which hydroid never does). ``harmful`` builds the G10(b)
perturbation by the pre-registered rule.

Search: a seeded differential evolution over the whole bounded space (global: a weak oracle would sit near hydroid's
own result and make the re-anchored G1 vacuous), then bounded Powell from it, from the identity, from two seeded
random starts, from the correction hydroid's solvers derive on the true model (``from_truth``) and from hydroid's own
correction (so the oracle is never above it), keeping the best; the objective
is the matrix's own leakage (cell.leakage), so the oracle is exactly as hard to satisfy as G1.
"""
from __future__ import annotations

import numpy as np

from hydroid import loopback as L

NEVER_WORSE = 0.02   # the per-axis band (validation.md G9, applied to each axis)
BOUND = 1.0          # off-diagonals and trims in [-1, 1] (a mixer pre-matrix entry beyond that is not a correction)


def _space(sp, ph):
    mix = L.Plant(sp, ph).mixer
    return [i for i in (0, 1, 5) if i in mix.axes]


def unpack(x, ax):
    """(C, C-, trim) from the search vector: per sign the off-diagonals among ``ax``, then the trim on ``ax``."""
    C, Cn, trim = np.eye(6), np.eye(6), np.zeros(6)
    k = 0
    for M in (C, Cn):
        for j in ax:
            for i in ax:
                if i != j:
                    M[i, j] = x[k]
                    k += 1
    trim[ax] = x[k:k + len(ax)]
    return C, Cn, trim


def from_truth(sp, ph, mixer, level=0.6):
    """The correction a perfect identification would derive: hydroid's own decoupling and trim solvers on the true
    model, through the vehicle's mixer measured exactly (noise-free single-axis holds at the plan's levels). A start
    for the search, never the answer by itself."""
    from hydroid.export import derive as X
    from hydroid.model.actuators import AXES
    mix = L.Plant(sp, ph).mixer
    mix.space = mixer
    E, A, G = [], [], []
    for k in [i for i in (0, 1, 5) if i in mix.axes]:
        for lvl in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
            for sgn in (1, -1):
                e = np.zeros(6)
                e[k] = sgn * lvl
                a, ang = mix.mix(e)
                if np.max(np.abs(a)) < 0.98:
                    E.append(e)
                    A.append(a)
                    G.append(ang if ang is not None else np.zeros(0))
    st = X.steer_ranges(ph.thr) if ph.thr.steered else None
    mm = X.mixer_fit(np.array(E), np.array(A), np.array(G) if st else None, st)
    if mm is None:
        return None
    axes = [AXES[i] for i in (0, 1, 5) if i in mix.axes]
    C, Cn = X.decoupling_numeric(ph, mm, axes, level)
    trim = X.trim_numeric(ph, mm, ph.bias, axes)
    return C, Cn, trim


def pack(corr, ax):
    """The search vector of a correction (C, C-, trim): the inverse of ``unpack`` on the space's entries."""
    C, Cn, trim = (np.asarray(x, float) for x in corr)
    return np.array([M[i, j] for M in (C, Cn) for j in ax for i in ax if i != j] + [trim[i] for i in ax])


def best(sp, ph, mixer, level=0.6, restarts=2, seed=0, also=()):
    """(cross_best, still_at_best, (C, C-, trim), cross_search) over the mixer's expressible correction space on the
    truth ``ph``: the best known correction (``also`` included) and what the oracle's own search reached without them.
    ``also``: corrections to start from as well (the cell passes hydroid's, so the oracle is never above it: a local
    search alone can stall in a corner of a 15-dimensional space)."""
    from scipy.optimize import differential_evolution, minimize
    from .cell import leakage
    ax = _space(sp, ph)
    n = 2 * len(ax) * (len(ax) - 1) + len(ax)
    if n == 0:
        raw = leakage(sp, ph, None, level, mixer)
        return raw[0], raw[1], (np.eye(6), np.eye(6), np.zeros(6)), raw[0]
    raw_rows = np.concatenate(leakage(sp, ph, None, level, mixer, rows=True))

    def f(x):
        """Cross leakage, under the same per-axis never-worse rule hydroid is held to: a correction that raises any
        axis (cross or still) by more than 0.02 is not an admissible answer, so it is penalised by its excess."""
        rows = np.concatenate(leakage(sp, ph, unpack(np.clip(x, -BOUND, BOUND), ax), level, mixer, rows=True))
        excess = max(0.0, float(np.max(rows - raw_rows)) - NEVER_WORSE)
        return float(rows[:3].max()) + 10.0 * excess
    rng = np.random.default_rng(seed)
    starts = [np.zeros(n)] + [rng.uniform(-0.2, 0.2, n) for _ in range(restarts)]
    try:
        tc = from_truth(sp, ph, mixer, level)
    except (ValueError, np.linalg.LinAlgError):
        tc = None
    own = [np.clip(pack(c, ax), -BOUND, BOUND) for c in ([tc] if tc is not None else [])]
    given = [np.clip(pack(c, ax), -BOUND, BOUND) for c in also]
    top = None
    # a global search first (a weak oracle would sit near hydroid's own result and make the re-anchored bound
    # vacuous), then local polishing from it and from every start
    de = differential_evolution(f, [(-BOUND, BOUND)] * n, seed=int(seed), maxiter=60, popsize=12, tol=1e-6,
                                polish=False, init='sobol')
    starts += [de.x] + own

    def polish(xs):
        top = None
        for x0 in xs:
            r = minimize(f, x0, method='Powell', bounds=[(-BOUND, BOUND)] * n,
                         options=dict(xtol=1e-3, ftol=1e-5, maxfev=4000))
            if top is None or r.fun < top.fun:
                top = r
        return top
    top = polish(starts)
    search = float(leakage(sp, ph, unpack(np.clip(top.x, -BOUND, BOUND), ax), level, mixer)[0]) if top.fun < 1.0 \
        else float('inf')                    # the oracle's own search: what proves (or not) a physical limit
    if given:
        g = polish(given)
        top = g if g.fun < top.fun else top
    corr = unpack(np.clip(top.x, -BOUND, BOUND), ax)
    lb = leakage(sp, ph, corr, level, mixer)
    for c in also:                           # anything the stack accepts is in its space, packed or not
        lc = leakage(sp, ph, c, level, mixer)
        rows = np.concatenate(leakage(sp, ph, c, level, mixer, rows=True))
        if lc[0] < lb[0] and np.max(rows - raw_rows) <= NEVER_WORSE:
            lb, corr = lc, tuple(np.asarray(x, float) for x in c)
    raw = leakage(sp, ph, None, level, mixer)
    search = min(search, raw[0])
    if raw[0] < lb[0]:                       # the identity is in the space: never report worse than no correction
        return raw[0], raw[1], (np.eye(6), np.eye(6), np.zeros(6)), search
    return lb[0], lb[1], corr, search


FIXED = np.eye(6)
FIXED[5, 0] = FIXED[5, 1] = FIXED[1, 5] = 0.3     # G10(b) pre-registered wrong decoupling


def harmful(sp, ph, mixer, raw, oracle_corr, level=0.6):
    """The G10(b) perturbation: (kind, (C, C-, trim) or None, true rise). The fixed +0.3 off-diagonals when they raise
    the true leakage (cross or still) by >= 0.02; else the oracle's correction with its sign flipped, scaled 1, 2, 4,
    8 x until the rise is >= 0.05; else the most harmful correction the space expresses if it rises >= 0.05; else
    none (no harmful correction is expressible: reported per vehicle, see validation.md)."""
    from .cell import leakage
    rise = lambda c: max(a - b for a, b in zip(leakage(sp, ph, c, level, mixer), raw))
    fixed = (FIXED, FIXED, np.zeros(6))
    r = rise(fixed)
    if r >= 0.02:
        return 'offdiag', fixed, r
    C, Cn, trim = oracle_corr
    I6 = np.eye(6)
    for k in (1.0, 2.0, 4.0, 8.0):
        c = (I6 - k * (C - I6), I6 - k * (Cn - I6), -k * np.asarray(trim, float))
        r = rise(c)
        if r >= 0.05:
            return f'flipped x{k:g}', c, r
    # the vehicle's correction is (nearly) the identity, so flipping it harms nothing: the most harmful correction
    # the same space can express instead (a bounded search maximising the rise; reviewer finding, 2026-12-05)
    from scipy.optimize import differential_evolution
    ax = _space(sp, ph)
    n = 2 * len(ax) * (len(ax) - 1) + len(ax)
    if n:
        de = differential_evolution(lambda x: -rise(unpack(x, ax)), [(-BOUND, BOUND)] * n, seed=0, maxiter=40,
                                    popsize=10, tol=1e-6, polish=False, init='sobol')
        if -de.fun >= 0.05:
            return 'max-harm', unpack(de.x, ax), float(-de.fun)
        r = max(r, float(-de.fun))
    return 'none', None, r
