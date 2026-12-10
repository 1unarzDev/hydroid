"""Verify a correction on the vehicle: the same short test before and after it is applied, measured from odometry.

The test: a still, then each actuated planar axis as doublets at +-level (default 0.6: one half each way, so every
doublet gives both signs and the second half brakes the first, which lets a half last longer inside the arena than a
step and its coast). Each half is as long as the arena allows, up to the axis's settling time; an axis whose halves
are short gets more doublets, so every axis and sign has about ``HOLD_S`` seconds of holds. Order alternates
(+ then -, - then +), so each sign is seen both from rest and from the other sign's motion.

Each hold is measured by inverse dynamics with the card's model (mass, damping, Coriolis): the planar force that
explains the hold's velocity history, fitted as the slope of ``M nu_r(t) - integral(theta phi(nu_r))`` over the
hold (an integral form, so no differentiated odometry). A hold need not reach steady state; short holds still count.
Velocities are taken relative to the session's still drift, so a water current (and any constant push) does not
count as leakage. The off-axis force, divided by that axis's effort gain from the card, is the hold's signed
off-axis effort; ``hydroid.model.leakage.cross_of`` of the mean over an axis-and-sign's holds is that group's cross
leakage, and the session's leakage is the worst group, the same max over axes and signs the matrix and the export
gate use. Averaging signed forces before taking the magnitude keeps sensor noise from inflating the small values.

The zero-command push (what a trim changes) is judged too: over each settled quiet stretch (no body command for
3 s; a trim keeps the thrusters running there) the same inverse dynamics give the planar force at rest, with the
velocity taken relative to the water current the card's fit measured (``fit.current_world``: verify assumes the same
water as the characterization run, best the same day). Its effort-equivalent magnitude per row, maximised over rows,
is the still leakage, the zero-command half of the matrix's metric. A card without a current does not judge it.

``before``: a ``hydroid verify CARD --before`` run saved beside the card (best: same water, same day), else the holds
of the card's own log at a level within 0.15 of the test level. Verdict per correction (bootstrap over holds within
each axis and sign, and over quiet stretches for the still leakage): revert when the cross or the still leakage is
higher by more than ``worse`` in >= 90 % of resamples; else keep when one of them is lower in >= 90 %; else
inconclusive.
"""
from __future__ import annotations

import json

import numpy as np

from .est import dataset as D
from .model import planar as P
from .model.leakage import cross_of
from .plans import plans as PL, primitives as PR

PLANAR3 = {'surge': 0, 'sway': 1, 'yaw': 5}
ROW = {0: 0, 1: 1, 5: 2}
HOLD_S = 12.0           # s of holds wanted per axis and sign
MAX_REPS = 6
MIN_HALF = 1.0          # s: a shorter half leaves too little after the settle to measure


def _longest_half(spec, axis, level, tc, var, arena):
    """Longest doublet half (s) up to the axis's settling time whose pessimistic footprint fits, or None."""
    h = max(2 * tc[axis], 6.0)
    while h >= MIN_HALF:
        if PR.footprints([PR.doublet(axis, level, h, tc[axis])], spec, var, arena):
            return h
        h *= 0.8
    return None


def plan(spec, prior=None, level=0.6, reps=None):
    """The verify test. ``reps`` fixes the doublets per axis; default: enough for ``HOLD_S`` s per sign (2..6)."""
    from .model.physical import nominal
    prior = prior or nominal(spec)
    tc = PL.time_constants(spec, prior)
    arena = spec.arena or {}
    var = PR.variants(spec, prior)
    per = {}
    for a in PL.plan_axes(spec):
        if a not in PLANAR3:
            continue
        h = _longest_half(spec, a, level, tc, var, arena)
        if h is not None:
            per[a] = (h, reps or int(np.clip(np.ceil(HOLD_S / h), 2, MAX_REPS)))
    prims = [PR.still(20.0)]
    for r in range(max([n for _, n in per.values()], default=0)):
        for a, (h, n) in per.items():
            if r < n:
                prims.append(PR.doublet(a, level if r % 2 == 0 else -level, h, tc[a]))
    prims.append(PR.still(10.0))
    return PL.fit_to_arena(prims, spec, prior, arena)


def _model(card):
    m = card['model']
    M = np.diag(np.asarray(m['mass'], float))
    th = P.theta_from_damping(np.abs(np.asarray(m['damping_linear'], float)),
                              np.abs(np.asarray(m['damping_quadratic'], float))) + P.coriolis_theta(M[0, 0], M[1, 1])
    from .model.physical import SPEED_CELLS
    for k, v in (m.get('speed_terms') or {}).items():      # force -= Dx u v / u r
        r, b = SPEED_CELLS[k]
        th[r, P.IDX[b]] -= float(v)
    Gp = np.asarray(card['corrections']['Gp'], float)
    Gn = np.asarray(card['corrections']['Gn'], float)
    full = np.array([(abs(Gp[i, i]) + abs(Gn[i, i])) / 2 for i in (0, 1, 5)])
    return M, th, full


def _runs(mask):
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    return np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)


def hold_force(t, nu_r, M, th):
    """Planar force (3,) that explains a hold's relative velocity history under the model ``M nu_r' = theta phi(nu_r)
    + tau``: the least-squares slope of ``M nu_r(t) - integral theta phi(nu_r) dt`` against t."""
    g = P.phi(nu_r) @ th.T
    integ = np.vstack([np.zeros(3), np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(t)[:, None], axis=0)])
    y = nu_r @ M.T - integ
    tc = t - t.mean()
    return (tc @ (y - y.mean(axis=0))) / (tc @ tc)


def measure(log, card, level=0.6, tol=0.15, settle=0.4, tail=0.3, min_s=0.6):
    """Per-hold signed off-axis effort and cross leakage, and the still's yaw rate, from a log (a hydroid log or a
    Log-like object). ``settle``/``tail`` s are dropped at each hold's start and end (thruster lag, smoothing)."""
    ds = D.build(log)
    M, th, full = _model(card)
    body = np.nan_to_num(ds.body) if ds.body is not None else np.zeros((len(ds), 6))
    # zero BODY command for 3 s (a trim keeps the thrusters running at zero command, so the fit's 'still', which
    # means quiet thrusters, would never see the corrected vehicle at rest)
    quiet = np.all(np.abs(body) < 1e-3, axis=1)
    run = np.zeros(len(quiet))
    for i in range(len(quiet)):
        run[i] = (run[i - 1] if i else 0.0) + ds.dt if quiet[i] else 0.0
    still = (run >= 3.0) & ds.valid
    # judge only the settled second half of each quiet stretch (a return manoeuvre's motion dies out first)
    for part in _runs(run > 0):
        still[part[:len(part) // 2]] = False
    # still drift in the world frame: current plus any constant push, subtracted from every hold
    if still.sum() * ds.dt >= 3.0:
        c, s = np.cos(ds.psi[still]), np.sin(ds.psi[still])
        vw = np.column_stack([c * ds.nu[still, 0] - s * ds.nu[still, 1], s * ds.nu[still, 0] + c * ds.nu[still, 1]])
        drift_w = vw.mean(axis=0)
        yaw_still = float(np.mean(ds.nu[still, 2]))
    else:
        drift_w, yaw_still = np.zeros(2), float('nan')
    out = dict(cross=[], axis=[], sign=[], off=[], yaw_still=yaw_still, drift_world=drift_w.tolist())
    mag = np.abs(body)
    main = np.argmax(mag, axis=1)
    lvl = mag[np.arange(len(body)), main]
    single = (np.sort(mag, axis=1)[:, -2] < 0.05) & (np.abs(lvl - level) <= tol) & np.isin(main, list(ROW))
    # rows with an effort scale: the axes this test pushes alone (an axis nothing pushes alone, e.g. a rudder boat's
    # sway and yaw, has only a small fitted gain, and dividing by it would turn noise into leakage)
    pushed = {ROW[int(k)] for k in np.unique(main[single])}
    judged = np.array([full[r] > 1e-6 and r in pushed for r in range(3)])
    cur = (card.get('fit') or {}).get('current_world')
    if cur is not None:
        # the push at rest: force over each settled quiet stretch, relative to the card's water current
        cw = np.asarray(cur, float)[:2]
        out['still_off'] = []
        for w in _runs(still):
            if len(w) * ds.dt < 2 * min_s:
                continue
            c, s = np.cos(ds.psi[w]), np.sin(ds.psi[w])
            nur = ds.nu[w].copy()
            nur[:, 0] -= c * cw[0] + s * cw[1]
            nur[:, 1] -= -s * cw[0] + c * cw[1]
            tau = hold_force(ds.t[w], nur, M, th)
            out['still_off'].append(np.where(judged, tau / np.where(judged, full, 1.0), 0.0).tolist())
    key = np.where(single, main * 2 + (body[np.arange(len(body)), main] > 0), -1)
    n0, n1 = int(round(settle / ds.dt)), int(round(tail / ds.dt))
    for run in _runs(single):
        for part in np.split(run, np.flatnonzero(np.diff(key[run]) != 0) + 1):
            w = part[n0:len(part) - n1]
            if not len(w):
                continue
            ok = _runs(ds.valid[w])                         # the longest stretch with odometry
            w = w[max(ok, key=len)] if ok else w[:0]
            if len(w) * ds.dt < min_s:
                continue
            k = int(main[part[0]])
            c, s = np.cos(ds.psi[w]), np.sin(ds.psi[w])
            nur = ds.nu[w].copy()
            nur[:, 0] -= c * drift_w[0] + s * drift_w[1]
            nur[:, 1] -= -s * drift_w[0] + c * drift_w[1]
            tau = hold_force(ds.t[w], nur, M, th)
            off = np.where(judged, tau / np.where(judged, full, 1.0), 0.0)
            off[ROW[k]] = 0.0
            out['off'].append(off.tolist())
            out['cross'].append(_cross(off, k))
            out['axis'].append(k)
            out['sign'].append(1 if body[part[0], k] > 0 else -1)
    return out


def _cross(off3, pushed):
    """cross_of on a planar (3,) effort-equivalent off-axis vector (already normalised: full = 1)."""
    w = np.zeros(6)
    w[[0, 1, 5]] = off3
    return cross_of(w, pushed, np.ones(6), [k for k in ROW])


def _groups(m):
    g = {}
    for k, s, off in zip(m['axis'], m.get('sign', [0] * len(m['axis'])), m.get('off', [])):
        g.setdefault((int(k), int(s)), []).append(off)
    return {key: np.asarray(v, float) for key, v in g.items()}


def leak(groups, keys):
    """Session leakage: the worst axis-and-sign group's cross leakage of its mean off-axis effort."""
    return max(_cross(groups[key].mean(axis=0), key[0]) for key in keys)


def _boot(groups, keys, n, rng):
    """(n,) bootstrap draws of ``leak``: holds resampled within each group."""
    worst = np.zeros(n)
    for key in keys:
        X = groups[key]
        mean = X[rng.integers(0, len(X), (n, len(X)))].mean(axis=1)        # (n, 3)
        worst = np.maximum(worst, [_cross(m, key[0]) for m in mean])
    return worst


def verdict(before, after, worse=0.005, n=2000, seed=0):
    """keep / revert / inconclusive for the cross leakage (bootstrap over holds within each axis and sign of the
    worst group's leakage), and the still yaw rate change."""
    gb, ga = _groups(before), _groups(after)
    keys = sorted(set(gb) & set(ga))
    res = dict(before_median=leak(gb, keys) if keys else float('nan'),
               after_median=leak(ga, keys) if keys else float('nan'),
               holds_before=len(before['cross']), holds_after=len(after['cross']))
    yb, ya = before.get('yaw_still'), after.get('yaw_still')
    res['yaw_still_before'], res['yaw_still_after'] = yb, ya
    res['trim_verdict'] = trim_verdict(yb, ya)
    if 'off' not in before or 'off' not in after:
        res.update(verdict='inconclusive', reason='a measurement from an older hydroid: run verify --before again')
        return res
    if sum(len(gb[k]) for k in keys) < 3 or sum(len(ga[k]) for k in keys) < 3:
        res.update(verdict='inconclusive', reason='fewer than 3 usable holds on one side')
        return res
    rng = np.random.default_rng(seed)
    d = _boot(ga, keys, n, rng) - _boot(gb, keys, n, rng)
    res.update(change_median=float(np.median(d)), change_ci90=[float(np.percentile(d, 5)),
                                                             float(np.percentile(d, 95))])
    ds_ = None
    sb, sa = before.get('still_off'), after.get('still_off')
    if sb and sa and len(sb) >= 2 and len(sa) >= 2:
        sb, sa = np.asarray(sb, float), np.asarray(sa, float)
        res['still_before'], res['still_after'] = still_leak(sb), still_leak(sa)
        ds_ = _boot_still(sa, n, rng) - _boot_still(sb, n, rng)
        res.update(still_change_median=float(np.median(ds_)),
                   still_change_ci90=[float(np.percentile(ds_, 5)), float(np.percentile(ds_, 95))])
    worse_any = np.mean(d > worse) >= 0.9 or (ds_ is not None and np.mean(ds_ > worse) >= 0.9)
    if worse_any:
        res['verdict'] = 'revert'
    elif np.mean(d < 0) >= 0.9 or (ds_ is not None and np.mean(ds_ < 0) >= 0.9):
        res['verdict'] = 'keep'
    else:
        res['verdict'] = 'inconclusive'
    return res


def still_leak(S):
    """Still leakage: the largest row of the mean effort-equivalent push over the quiet stretches."""
    return float(np.max(np.abs(np.asarray(S, float).mean(axis=0))))


def _boot_still(S, n, rng):
    return np.array([still_leak(S[i]) for i in rng.integers(0, len(S), (n, len(S)))])


def trim_verdict(yb, ya, margin=0.003):
    """The zero-command yaw rate (rad/s) before and after: keep when it drops by more than ``margin`` (~0.2 deg/s,
    what a short still resolves), revert when it grows by more, else inconclusive."""
    if yb is None or ya is None or not (np.isfinite(yb) and np.isfinite(ya)):
        return 'inconclusive'
    if abs(ya) < abs(yb) - margin:
        return 'keep'
    if abs(ya) > abs(yb) + margin:
        return 'revert'
    return 'inconclusive'


def report(v, level):
    pct = lambda x: f'{100 * x:.1f} %'
    lines = ['# hydroid verify', '',
             f'Cross-axis leakage at {level:.0%} effort (worst axis and sign, mean over its holds, '
             f'effort-equivalent): before {pct(v["before_median"])} ({v["holds_before"]} holds), '
             f'after {pct(v["after_median"])} '
             f'({v["holds_after"]} holds).']
    if 'change_ci90' in v:
        lo, hi = v['change_ci90']
        lines.append(f'Change {pct(v["change_median"])} (90 %: {pct(lo)} to {pct(hi)}).')
    if 'still_change_ci90' in v:
        lo, hi = v['still_change_ci90']
        lines.append(f'Push with no command (worst axis, effort-equivalent, relative to the card\'s water current): '
                     f'before {pct(v["still_before"])}, after {pct(v["still_after"])} (change 90 %: {pct(lo)} to '
                     f'{pct(hi)}).')
    yb, ya = v.get('yaw_still_before'), v.get('yaw_still_after')
    if yb is not None and ya is not None and np.isfinite(yb) and np.isfinite(ya):
        lines.append(f'Yaw drift with no command: before {np.degrees(yb):+.2f} deg/s, '
                     f'after {np.degrees(ya):+.2f} deg/s.')
        lines.append(f'Trim (yaw drift with no command): {v.get("trim_verdict", "inconclusive")}.')
    say = {'keep': 'keep the correction: it measurably lowers the leakage.',
           'revert': 'revert the correction: the vehicle leaks more (pushed or at rest) with it than without it.',
           'inconclusive': 'inconclusive: run verify again (more holds) before deciding.'}
    lines += ['', f'**Verdict: {say[v["verdict"]]}**']
    if v.get('reason'):
        lines.append(f'({v["reason"]})')
    return '\n'.join(lines) + '\n'


def save(m, path):
    with open(path, 'w') as f:
        json.dump(m, f, indent=1)


def load(path):
    with open(path) as f:
        return json.load(f)
