"""Verify a correction on the vehicle: the same short test before and after it is applied, measured from odometry.

The test: a still, then each actuated planar axis held at +-level (default 0.6, twice each), bounded by the arena like
every plan. From each hold's steady part the force the vehicle needs to sustain its measured velocity is computed
with the card's model (damping and Coriolis); the off-axis part of it, as a fraction of that axis's full-effort gain,
is the hold's **cross leakage** (the validation matrix's metric, measured instead of predicted). Velocities are taken
relative to the session's still drift, so a water current (and any constant push) does not count as leakage.

The zero-command drift is judged on the still's yaw rate only: rotation has no current, translation does, so the
still's translation is reported but not judged.

``before``: a ``hydroid verify CARD --before`` run saved beside the card (best: same water, same day), else the holds
of the card's own log at a level within 0.15 of the test level. Verdict per correction (bootstrap over holds):
keep (after lower in >= 90 % of resamples), revert (after higher by more than ``worse`` in >= 90 %), else
inconclusive.
"""
from __future__ import annotations

import json

import numpy as np

from .est import dataset as D
from .model import planar as P
from .plans import plans as PL, primitives as PR

PLANAR3 = {'surge': 0, 'sway': 1, 'yaw': 5}
ROW = {0: 0, 1: 1, 5: 2}


def plan(spec, prior=None, level=0.6, reps=2):
    from .model.physical import nominal
    prior = prior or nominal(spec)
    tc = PL._time_constants(spec, prior)
    prims = [PR.still(20.0)]
    for _ in range(reps):
        for a in PL._axes(spec):
            if a not in PLANAR3:
                continue
            for sgn in (1, -1):
                prims.append(PR.step(a, sgn * level, hold=max(2 * tc[a], 6.0), coast=tc[a]))
    prims.append(PR.still(10.0))
    return PL._fit(prims, spec, prior, spec.arena or {})


def _model(card):
    m = card['model']
    M = np.diag(np.asarray(m['mass'], float))
    th = P.theta_from_damping(np.abs(np.asarray(m['damping_linear'], float)),
                              np.abs(np.asarray(m['damping_quadratic'], float))) + P.coriolis_theta(M[0, 0], M[1, 1])
    Gp = np.asarray(card['corrections']['Gp'], float)
    Gn = np.asarray(card['corrections']['Gn'], float)
    full = np.array([(abs(Gp[i, i]) + abs(Gn[i, i])) / 2 for i in (0, 1, 5)])
    return th, full


def _runs(mask):
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    return np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)


def measure(log, card, level=0.6, tol=0.15, settle=0.5):
    """Per-hold cross leakage and the still's yaw rate from a log (a hydroid log or a Log-like object)."""
    ds = D.build(log)
    th, full = _model(card)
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
    out = dict(cross=[], axis=[], yaw_still=yaw_still, drift_world=drift_w.tolist())
    mag = np.abs(body)
    main = np.argmax(mag, axis=1)
    lvl = mag[np.arange(len(body)), main]
    single = (np.sort(mag, axis=1)[:, -2] < 0.05) & (np.abs(lvl - level) <= tol) & np.isin(main, list(ROW))
    key = np.where(single, main * 2 + (body[np.arange(len(body)), main] > 0), -1)
    for run in _runs(single):
        for part in np.split(run, np.flatnonzero(np.diff(key[run]) != 0) + 1):
            if len(part) * ds.dt < 3.0:
                continue
            w = part[int(len(part) * settle):]
            w = w[ds.valid[w]]
            if len(w) < 10:
                continue
            k = int(main[part[0]])
            c, s = np.cos(ds.psi[w]), np.sin(ds.psi[w])
            nu_c = np.column_stack([c * drift_w[0] + s * drift_w[1], -s * drift_w[0] + c * drift_w[1]])
            nur = ds.nu[w].copy()
            nur[:, :2] -= nu_c
            tau = -(P.phi(nur.mean(axis=0)) @ th.T)          # force that sustains the steady relative velocity
            off = [abs(tau[ROW[j]]) / max(full[ROW[j]], 1e-9) for j in ROW if j != k and full[ROW[j]] > 1e-6]
            if off:
                out['cross'].append(float(max(off)))
                out['axis'].append(k)
    return out


def verdict(before, after, worse=0.005, n=2000, seed=0):
    """keep / revert / inconclusive for the cross leakage (bootstrap of the median difference over holds), and the
    still yaw rate change."""
    b, a = np.asarray(before['cross'], float), np.asarray(after['cross'], float)
    res = dict(before_median=float(np.median(b)) if len(b) else float('nan'),
               after_median=float(np.median(a)) if len(a) else float('nan'), holds_before=len(b), holds_after=len(a))
    if len(b) < 3 or len(a) < 3:
        res.update(verdict='inconclusive', reason='fewer than 3 usable holds on one side',
                   trim_verdict=trim_verdict(before.get('yaw_still'), after.get('yaw_still')))
        return res
    rng = np.random.default_rng(seed)
    d = np.array([np.median(rng.choice(a, len(a))) - np.median(rng.choice(b, len(b))) for _ in range(n)])
    res.update(change_median=float(np.median(d)), change_ci90=[float(np.percentile(d, 5)),
                                                             float(np.percentile(d, 95))])
    if np.mean(d < 0) >= 0.9:
        res['verdict'] = 'keep'
    elif np.mean(d > worse) >= 0.9:
        res['verdict'] = 'revert'
    else:
        res['verdict'] = 'inconclusive'
    yb, ya = before.get('yaw_still'), after.get('yaw_still')
    res['yaw_still_before'], res['yaw_still_after'] = yb, ya
    res['trim_verdict'] = trim_verdict(yb, ya)
    return res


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
    lines = [f'# hydroid verify', '',
             f'Cross-axis leakage at {level:.0%} effort (median over holds, effort-equivalent): before '
             f'{pct(v["before_median"])} ({v["holds_before"]} holds), after {pct(v["after_median"])} '
             f'({v["holds_after"]} holds).']
    if 'change_ci90' in v:
        lo, hi = v['change_ci90']
        lines.append(f'Change {pct(v["change_median"])} (90 %: {pct(lo)} to {pct(hi)}).')
    yb, ya = v.get('yaw_still_before'), v.get('yaw_still_after')
    if yb is not None and ya is not None and np.isfinite(yb) and np.isfinite(ya):
        lines.append(f'Yaw drift with no command: before {np.degrees(yb):+.2f} deg/s, after {np.degrees(ya):+.2f} deg/s.')
        lines.append(f'Trim (yaw drift with no command): {v.get("trim_verdict", "inconclusive")}.')
    say = {'keep': 'keep the correction: it measurably lowers the leakage.',
           'revert': 'revert the correction: the vehicle leaks more with it than without it.',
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
