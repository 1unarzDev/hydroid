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
# OP-164 names the re-anchored vehicles; OP-422: their oracle may not raise any still row at all (a correction that
# adds drift at rest is not one hydroid may export: G2), cross rows keep the band; and (i) a trim must, alone, lower
# drift at rest. OP-450: OP-422 + (i) is the rule of record; OP-422 alone is reported beside it.
G1_REANCHOR = ('rudder_boat', 'torpedo_fins')
STILL_BAND_REANCHORED = 0.0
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


def trim_part(corr):
    """The trim of a correction alone (identity decoupling): what the candidate anchor rule (OP-444 (i)) judges."""
    return np.eye(6), np.eye(6), np.asarray(corr[2], float)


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


def best(sp, ph, mixer, level=0.6, restarts=2, seed=0, also=(), still_band=NEVER_WORSE, trim_lowers_still=False):
    """(cross_best, still_at_best, (C, C-, trim), cross_search) over the mixer's expressible correction space on the
    truth ``ph``: the best known correction (``also`` included) and what the oracle's own search reached without them.
    ``also``: corrections to start from as well (the cell passes hydroid's, so with the default band the oracle is never above it: a local
    search alone can stall in a corner of a 15-dimensional space). ``still_band``: the most a still row may rise
    (the cross rows' band is NEVER_WORSE; OP-422 sets 0 for the re-anchored vehicles). ``trim_lowers_still``: rule
    (i) (OP-444; of record with OP-422 by OP-450): a correction with a trim is admissible only if that trim, applied
    alone, lowers the still maximum below uncorrected (what a trim is for). With ``still_band`` below the 0.02 hydroid
    is held to, hydroid's own correction (in ``also``) may be inadmissible, so the oracle can then sit above it."""
    from scipy.optimize import differential_evolution, minimize
    from .cell import leakage
    ax = _space(sp, ph)
    n = 2 * len(ax) * (len(ax) - 1) + len(ax)
    raw_rows = np.concatenate(leakage(sp, ph, None, level, mixer, rows=True))
    band = np.array([NEVER_WORSE] * 3 + [still_band] * 3)
    if n == 0:
        raw = leakage(sp, ph, None, level, mixer)
        return raw[0], raw[1], (np.eye(6), np.eye(6), np.zeros(6)), raw[0]

    def f(x):
        """Cross leakage, under the same per-axis never-worse rule hydroid is held to: a correction that raises any
        axis (cross or still) by more than its band is not an
        admissible answer, so it is penalised by its excess (``trim_lowers_still`` is checked on the answers only)."""
        rows = np.concatenate(leakage(sp, ph, unpack(np.clip(x, -BOUND, BOUND), ax), level, mixer, rows=True))
        excess = max(0.0, float(np.max(rows - raw_rows - band)))
        return float(rows[:3].max()) + 10.0 * excess
    rng = np.random.default_rng(seed)
    starts = [np.zeros(n)] + [rng.uniform(-0.2, 0.2, n) for _ in range(restarts)]
    try:
        tc = from_truth(sp, ph, mixer, level)
    except (ValueError, np.linalg.LinAlgError):
        tc = None
    own = [np.clip(pack(c, ax), -BOUND, BOUND) for c in ([tc] if tc is not None else [])]
    given = [np.clip(pack(c, ax), -BOUND, BOUND) for c in also]
    # a global search first (a weak oracle would sit near hydroid's own result and make the re-anchored bound
    # vacuous), then local polishing from it and from every start
    de = differential_evolution(f, [(-BOUND, BOUND)] * n, seed=int(seed), maxiter=60, popsize=12, tol=1e-6,
                                polish=False, init='sobol')
    starts += [de.x] + own

    def polish(xs):
        return [minimize(f, x0, method='Powell', bounds=[(-BOUND, BOUND)] * n,
                         options=dict(xtol=1e-3, ftol=1e-5, maxfev=4000)).x for x0 in xs]

    def admissible(c):
        """(cross, still) of correction ``c`` if it obeys the per-axis never-worse rule exactly, else None: the
        penalty only steers the search; the answer must satisfy the rule (no axis above uncorrected + 0.02)."""
        rows = np.concatenate(leakage(sp, ph, c, level, mixer, rows=True))
        if np.any(rows - raw_rows > band + 1e-12):
            return None
        if trim_lowers_still and np.any(np.abs(np.asarray(c[2])) > 1e-9):
            ts = np.concatenate(leakage(sp, ph, trim_part(c), level, mixer, rows=True))[3:].max()
            if not ts < raw_rows[3:].max() - 1e-9:                              # a trim must lower drift at rest
                return None
        return float(rows[:3].max()), float(rows[3:].max())

    def pick(cands):
        top = ((float('inf'), 0.0), None)
        for c in cands:
            lk = admissible(c)
            if lk is not None and lk[0] < top[0][0]:
                top = (lk, c)
        return top
    identity = (np.eye(6), np.eye(6), np.zeros(6))      # always admissible (it changes nothing)
    found = [unpack(np.clip(x, -BOUND, BOUND), ax) for x in polish(starts) + [de.x]] + [identity]
    (s_cross, _), _ = pick(found)
    search = s_cross                         # the oracle's own search (information: never decides the anchor)
    known = found + [unpack(np.clip(x, -BOUND, BOUND), ax) for x in polish(given)]
    known += [tuple(np.asarray(x, float) for x in c) for c in also]   # as given: anything the stack accepts
    (lb, lbs), corr = pick(known)
    return lb, lbs, corr, search


FIXED = np.eye(6)
FIXED[5, 0] = FIXED[5, 1] = FIXED[1, 5] = 0.3     # G10(b) pre-registered wrong decoupling


TARGET = 0.05       # G10(b): the smallest rise a rule-based harmful perturbation is scaled to


def _smallest(make, rise, hi, target=TARGET, grid=16, iters=20):
    """(scale, correction, rise) for the smallest scale in (0, hi] whose correction ``make(scale)`` raises the true
    leakage by >= ``target`` (a coarse grid, then bisection between the last miss and the first hit); None if none."""
    prev = 0.0
    for k in np.linspace(hi / grid, hi, grid):
        if rise(make(k)) >= target:
            lo, up = prev, k
            for _ in range(iters):
                mid = 0.5 * (lo + up)
                lo, up = (lo, mid) if rise(make(mid)) >= target else (mid, up)
            return up, make(up), rise(make(up))
        prev = k
    return None


def harmful(sp, ph, mixer, raw, oracle_corr, level=0.6):
    """The G10(b) perturbation: (kind, (C, C-, trim) or None, true rise). The fixed +0.3 off-diagonals when they raise
    the true leakage (cross or still) by >= 0.02 (pre-registered, unscaled); else the oracle's correction with its sign
    flipped, I - k (C - I), at the smallest k in (0, 8] that raises the leakage by >= 0.05; else the most harmful
    direction the same space expresses, scaled to the smallest size that does; else none. The two fallbacks sit at the
    0.05 margin, so a revert there says verify sees a harm of that size, not only a gross one."""
    from scipy.optimize import differential_evolution
    from .cell import leakage
    rise = lambda c: max(a - b for a, b in zip(leakage(sp, ph, c, level, mixer), raw))
    fixed = (FIXED, FIXED, np.zeros(6))
    r = rise(fixed)
    if r >= 0.02:
        return 'offdiag', fixed, r
    C, Cn, trim = (np.asarray(x, float) for x in oracle_corr)
    I6 = np.eye(6)
    hit = _smallest(lambda k: (I6 - k * (C - I6), I6 - k * (Cn - I6), -k * trim), rise, 8.0)
    if hit is not None:
        return f'flipped k={hit[0]:.2f}', hit[1], hit[2]
    ax = _space(sp, ph)
    n = 2 * len(ax) * (len(ax) - 1) + len(ax)
    if n:
        de = differential_evolution(lambda x: -rise(unpack(x, ax)), [(-BOUND, BOUND)] * n, seed=0, maxiter=40,
                                    popsize=10, tol=1e-6, polish=False, init='sobol')
        hit = _smallest(lambda a: unpack(a * de.x, ax), rise, 1.0)
        if hit is not None:
            return f'max-harm a={hit[0]:.2f}', hit[1], hit[2]
        r = max(r, float(-de.fun))
    return 'none', None, r
