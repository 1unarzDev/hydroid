"""Owner-Epsilon held-out check (docs/BENCHMARKS.md "Real-data checks"): fit on the three earliest sessions, score
6-DOF free-run prediction on the three later sessions (all one configuration, 40101).

    .venv/bin/python -m bench.epsilon_heldout [--refit] [--pem-minutes 6] [--iters 150]

Product input (lab.data.epsilon): RCOUT PWM as per-thruster commands, IMU, CG depth from pressure, and the optical
pose the vehicle's own controller used (odom; velocity = the corpus's causal 5-fix OLS slope). Never given to a fit:
summary outcomes, fault labels (driver_failed_channel, fail_code, repair codes), controller CTL demands.

Fits (fit sessions 10-26, 10-30, 11-04; portions depth, yaw, axis, coast, release, still: bollard/weigh are
mechanically constrained, task/failure kept for testing):
  ee         hydroid.est.fit (product equation-error MAP, planar + decoupled vertical, per-thruster gains)
  ee_shared  the same with one forward/one reverse gain shared by all thrusters (diagnostic)
  pem        hydroid.est.pem.fit(multistep=dict(h=6.0), theta0=ee Physical): the 6-DOF card, on a few minutes of
             the first fit session (one trial per manoeuvre type, round-robin until ``--pem-minutes``)
Models scored: zero (hold pose), const_vel (constant body twist), nominal (hydroid.model.six.Card.prior(spec)), ee,
ee_shared, pem. Score (bench.epsilon_scoring): free runs from anchors every 5 s in each held-out trial, from the
optical pose + causal velocity + IMU gyro at t0, on the logged PWM; errors vs the optical reference at 1, 3, 10 s.
Aggregation: per trial the mean over its anchors; per session and portion the mean over trials; 'all' = every
portion except failure (injected driver burnout); session 'ALL' = mean of the three session values (+ their sd).

Outputs: results/epsilon_heldout.csv (summary rows only); fits, per-window rows and traces under
~/.cache/hydroid-runs/2026-12/epsilon/ (local, never committed: derived from the owner's telemetry).
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import resource
import time
from pathlib import Path

import numpy as np

from bench import epsilon_scoring as S
from hydroid.est import dataset as D, fit as F, pem as PEM
from hydroid.model import six as SX
from lab.data import epsilon as E

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path('~/.cache/hydroid-runs/2026-12/epsilon').expanduser()
FIT_SESSIONS = ('epsilon_20261026', 'epsilon_20261030', 'epsilon_20261104')
TEST_SESSIONS = ('epsilon_20261109', 'epsilon_20261115', 'epsilon_20261119')
FIT_PORTIONS = ('depth', 'yaw', 'axis', 'coast', 'release', 'still')
SCORE_PORTIONS = ('depth', 'yaw', 'axis', 'coast', 'release', 'still', 'task', 'failure')
CONFIG = 40101
MODELS = ('zero', 'const_vel', 'nominal', 'ee', 'ee_shared', 'ee_edge', 'pem')


# ------------------------------------------------------------------------------------------------ fits
def _usable(log):
    return 'odom' in log and log['odom'].t.size > 50


def fit_ee(gains='per', law='prop'):
    t0 = time.time()
    logs = [E.load_trial(s, r).log for s in FIT_SESSIONS for r in E.trials(s, FIT_PORTIONS)]
    logs = [g for g in logs if _usable(g)]
    log = E.concat(logs, meta=dict(sessions=list(FIT_SESSIONS)))
    ds = D.build(log)
    t1 = time.time()
    f = F.fit(ds, E.spec(CONFIG, law=law), actuator='thrusters', gains=gains)
    return dict(fit=f, n_trials=len(logs), n_samples=int(f.n), load_s=t1 - t0, fit_s=time.time() - t1,
                seconds_data=float(sum(g['odom'].t[-1] - g['odom'].t[0] for g in logs)))


def pem_trials(minutes):
    """One trial per manoeuvre type of the first fit session (axis trials once per axis), round-robin until the
    budget is reached."""
    s = FIT_SESSIONS[0]
    groups = {}
    for r in E.trials(s, FIT_PORTIONS):
        key = (r['portion_code'], r.get('axis_code') if r['portion_code'] == 405 else None)
        groups.setdefault(key, []).append(r)
    out, total, i = [], 0.0, 0
    while total < 60 * minutes and any(i < len(v) for v in groups.values()):
        for k in sorted(groups, key=str):
            if i < len(groups[k]) and total < 60 * minutes:
                out.append(groups[k][i])
                total += float(groups[k][i]['duration_s'])
        i += 1
    return s, out


def warm_start(log, sp, segs, ph, max_sd=3.0):
    """pem.warm_from_physical(EE Physical) on the same layout pem.fit builds, with every coordinate more than
    ``max_sd`` prior sds from the prior mean put back at the prior mean. Why: the EE fit pins gains at a bound (here all
    four horizontal forward gains at ~4e-18); warm_from_physical copies log(4e-18) = -40, 80 sd out, where exp() kills
    the gradient and the PEM never moves them (first 2-min run: kf_FL..RR stayed 0.0). Product fix belongs in pem.py."""
    grid = PEM.build_grid(log, sp, segs, pose_stream='odom')
    card = SX.Card.prior(sp)
    L = PEM.extend_layout(card.layout, grid, sp, multistep=True)
    th = PEM.warm_from_physical(L, ph)
    bad = np.abs(th - L.mu) > max_sd * L.sd
    th[bad] = L.mu[bad]
    return th, [n for n, b in zip(L.names, bad) if b]


def fit_pem(ee_fit, minutes=6.0, iters=150, h=6.0, verbose=True):
    t0 = time.time()
    s, rows = pem_trials(minutes)
    logs = [E.load_trial(s, r).log for r in rows]
    logs = [g for g in logs if _usable(g)]
    log = E.concat(logs, meta=dict(sessions=[s]))
    sp = E.spec(CONFIG)
    segs = [(g['t0'] + 0.5, g['t1'] - 0.5) for g in log.meta['segments'] if g['t1'] - g['t0'] > 4.0]
    r_imu = np.asarray(logs[0].meta['imu_pos_frd'], float)
    th0, reset = warm_start(log, sp, segs, ee_fit.physical())
    fp = PEM.fit(log, sp, segs, pose_stream='odom', r_imu=r_imu, theta0=th0, maxiter=iters,
                 multistep=dict(h=h), verbose=verbose)
    return dict(card=fp.card, pem_s=fp.seconds, total_s=time.time() - t0, message=fp.message, iters=fp.iters,
                warm_reset=reset,
                n_trials=len(logs), trials=[r['trial_id'] for r in rows], h=h,
                seconds_data=float(sum(b - a for a, b in segs)),
                peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


def _cached(name, fn, refit):
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f'{name}.pkl'
    if refit or not p.exists():
        r = fn()
        with open(p, 'wb') as fh:
            pickle.dump(r, fh)
    with open(p, 'rb') as fh:
        return pickle.load(fh)


def fits(refit=(), minutes=6.0, iters=150, pem=True):
    ee = _cached('ee', fit_ee, 'ee' in refit)
    ees = _cached('ee_shared', lambda: fit_ee('shared'), 'ee_shared' in refit)
    out = dict(ee=ee, ee_shared=ees, ee_edge=_cached('ee_edge', lambda: fit_ee(law='edge'), 'ee_edge' in refit))
    if pem:
        out['pem'] = _cached(f'pem_{minutes:g}min', lambda: fit_pem(ee['fit'], minutes, iters), 'pem' in refit)
    return out


def models(fr, names=MODELS):
    sp = E.spec(CONFIG)
    make = dict(zero=S.Zero, const_vel=S.ConstVel, nominal=lambda: S.Card(SX.Card.prior(sp), sp, 'nominal'),
                ee=lambda: S.Physical6(fr['ee']['fit'].physical(), fr['ee']['fit'].current, 'ee'),
                ee_shared=lambda: S.Physical6(fr['ee_shared']['fit'].physical(), fr['ee_shared']['fit'].current,
                                              'ee_shared'),
                ee_edge=lambda: S.Physical6(fr['ee_edge']['fit'].physical(), fr['ee_edge']['fit'].current, 'ee_edge'),
                pem=lambda: S.Card(fr['pem']['card'], sp, 'pem'))
    return [make[n]() for n in names]


# ------------------------------------------------------------------------------------------------ score
def score(fr, sessions=TEST_SESSIONS, portions=SCORE_PORTIONS, every=5.0, names=MODELS):
    ms = models(fr, names)
    rows = []
    for s in sessions:
        for r in E.trials(s, portions):
            tr = E.load_trial(s, r)
            if not _usable(tr.log):
                continue
            for x in S.score_trial(ms, tr.log, tr.truth, every=every):
                x.update(session=s, trial_id=r['trial_id'], portion=tr.info['portion'])
                rows.append(x)
    return rows


def aggregate(rows):
    """Per trial: mean over anchors; per (session, portion): mean over trials (+ n_trials); portion 'all' excludes
    failure; session 'ALL': mean over sessions + between-session sd (metric suffix _sd_sessions)."""
    tri = {}
    for r in rows:
        tri.setdefault((r['session'], r['portion'], r['trial_id'], r['model'], r['horizon']), []).append(r)
    per_trial = []
    for (s, p, t, m, h), rs in tri.items():
        d = dict(session=s, portion=p, trial_id=t, model=m, horizon=h, n_windows=len(rs))
        for met in S.METRICS:
            v = np.array([x[met] for x in rs], float)
            d[met] = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
        per_trial.append(d)
    grp = {}
    for d in per_trial:
        for p in (d['portion'],) + (('all',) if d['portion'] != 'failure' else ()):
            grp.setdefault((d['session'], p, d['model'], d['horizon']), []).append(d)
    out = []
    for (s, p, m, h), ds in sorted(grp.items(), key=lambda kv: str(kv[0])):
        for met in S.METRICS:
            v = np.array([x[met] for x in ds], float)
            v = v[np.isfinite(v)]
            if v.size:
                out.append(dict(session=s, portion=p, model=m, horizon=h, metric=met, value=float(v.mean()),
                                n_trials=int(v.size)))
    by = {}
    for o in out:
        by.setdefault((o['portion'], o['model'], o['horizon'], o['metric']), []).append(o)
    for (p, m, h, met), os_ in sorted(by.items(), key=lambda kv: str(kv[0])):
        if len(os_) < 2:
            continue
        v = np.array([o['value'] for o in os_])
        n = sum(o['n_trials'] for o in os_)
        out.append(dict(session='ALL', portion=p, model=m, horizon=h, metric=met, value=float(v.mean()), n_trials=n))
        out.append(dict(session='ALL', portion=p, model=m, horizon=h, metric=f'{met}_sd_sessions',
                        value=float(v.std(ddof=1)), n_trials=n))
    return per_trial, out


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in r.items()})


def fit_summary(fr):
    ee = fr['ee']['fit']
    ph = ee.physical()
    out = dict(ee=dict(fit_s=round(fr['ee']['fit_s'], 1), n_trials=fr['ee']['n_trials'],
                       seconds_data=round(fr['ee']['seconds_data']), delay=ee.delay, lag=ee.lag,
                       M=np.diag(ph.M).round(3).tolist(), lin=ph.lin.round(3).tolist(), quad=ph.quad.round(3).tolist(),
                       kf=np.round(ph.thr.kf, 3).tolist(), kr=np.round(ph.thr.kr, 3).tolist(),
                       vertical=None if ph.vertical is None else {k: round(float(v), 4) for k, v in
                                                                   vars(ph.vertical).items()},
                       constraints=[c['note'] for c in ee.diag.get('constraints', [])]),
               pem=dict(pem_s=round(fr['pem']['pem_s'], 1), n_trials=fr['pem']['n_trials'],
                        seconds_data=round(fr['pem']['seconds_data']), iters=fr['pem']['iters'],
                        message=fr['pem']['message'], peak_rss_mb=round(fr['pem'].get('peak_rss_mb', 0)),
                        card={k: [round(a, 4), round(b, 4)] for k, (a, b) in fr['pem']['card'].summary().items()
                              if not k.startswith(('R_', 'Q_', 'S_ms', 'ba'))}))
    return out


def plot_trial(fr, session, trial_id, path, every=5.0, names=MODELS):
    """Truth (optical) vs every model's 10 s free runs from each anchor of one trial, six panels (x, y, z, roll, pitch,
    yaw) + the thruster commands. Local only (derived from telemetry)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tr = E.load_trial(session, trial_id)
    ms = models(fr, names)
    _, traj = S.score_trial(ms, tr.log, tr.truth, every=every, keep=True)
    fig, ax = plt.subplots(7, 1, figsize=(13, 17), sharex=True)
    tt, v = tr.truth.t, tr.truth['valid']
    t0 = tt[0]
    lab = ('x N (m)', 'y E (m)', 'z down (m)', 'roll (rad)', 'pitch (rad)', 'yaw (rad)')
    for j in range(6):
        y = tr.truth['pos'][:, j] if j < 3 else tr.truth['rpy'][:, j - 3]
        ax[j].plot(tt[v] - t0, y[v], 'k', lw=2, label='optical')
        ax[j].set_ylabel(lab[j])
    cols = dict(zero='0.6', const_vel='tab:orange', nominal='tab:purple', ee='tab:blue', ee_shared='tab:cyan',
                ee_edge='tab:green',
                pem='tab:red')
    for name, (t0s, eta) in traj.items():
        tg = 0.02 * np.arange(eta.shape[1])
        for b in range(len(t0s)):
            for j in range(6):
                ax[j].plot(t0s[b] + tg - t0, eta[b, :, j], color=cols.get(name, 'g'), lw=0.8,
                           label=name if b == 0 and j == 0 else None)
    th = tr.log['thrusters']
    ax[6].plot(th.t - t0, th['a'])
    ax[6].legend(E.THRUSTERS, ncol=6, fontsize=7)
    ax[6].set_ylabel('a')
    ax[0].legend(ncol=7, fontsize=8)
    ax[0].set_title(f'{trial_id} ({tr.info["portion"]})')
    for j in range(3, 6):
        y = tr.truth['rpy'][v][:, j - 3]
        ax[j].set_ylim(y.min() - 0.3, y.max() + 0.3)
    for j in range(3):
        y = tr.truth['pos'][v][:, j]
        ax[j].set_ylim(y.min() - 1.5, y.max() + 1.5)
    fig.tight_layout()
    fig.savefig(path, dpi=70)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--refit', nargs='*', default=(), help='ee, ee_shared, pem')
    ap.add_argument('--pem-minutes', type=float, default=6.0)
    ap.add_argument('--iters', type=int, default=150)
    ap.add_argument('--every', type=float, default=5.0)
    ap.add_argument('--fit-only', action='store_true')
    ap.add_argument('--plot', nargs=2, metavar=('SESSION', 'TRIAL'), help='plot one trial and exit')
    ap.add_argument('--models', nargs='*', default=list(MODELS), help='score these (rows cached per model)')
    ap.add_argument('--rescore', action='store_true')
    a = ap.parse_args(argv)
    T0 = time.time()
    fr = fits(set(a.refit), a.pem_minutes, a.iters, pem='pem' in a.models or a.fit_only)
    if a.plot:
        p = CACHE / 'plots' / f'{a.plot[1]}.png'
        p.parent.mkdir(parents=True, exist_ok=True)
        plot_trial(fr, a.plot[0], a.plot[1], p, a.every, a.models)
        print(p)
        return
    if 'pem' in fr:
        (CACHE / 'fits.json').write_text(json.dumps(fit_summary(fr), indent=1, default=str))
        print(f'fits ready {time.time() - T0:.0f} s; ee fit {fr["ee"]["fit_s"]:.0f} s, pem fit '
              f'{fr["pem"]["pem_s"]:.0f} s on {fr["pem"]["seconds_data"]:.0f} s of data', flush=True)
    if a.fit_only:
        return
    rows = []
    for m in a.models:
        tag = f'pem_{a.pem_minutes:g}min' if m == 'pem' else m
        p = CACHE / f'rows_{tag}_every{a.every:g}.pkl'
        if a.rescore or not p.exists():
            with open(p, 'wb') as fh:
                pickle.dump(score(fr, every=a.every, names=(m,)), fh)
            print(f'scored {m} ({time.time() - T0:.0f} s)', flush=True)
        with open(p, 'rb') as fh:
            rows += pickle.load(fh)
    write_csv(CACHE / 'per_window.csv', rows, ['session', 'trial_id', 'portion', 't0', 'model', 'horizon', *S.METRICS])
    per_trial, summ = aggregate(rows)
    write_csv(CACHE / 'per_trial.csv', per_trial,
              ['session', 'portion', 'trial_id', 'model', 'horizon', 'n_windows', *S.METRICS])
    write_csv(ROOT / 'results' / 'epsilon_heldout.csv', summ,
              ['session', 'portion', 'model', 'horizon', 'metric', 'value', 'n_trials'])
    print(f'scored {len({r["trial_id"] for r in rows})} held-out trials, '
          f'{len(rows) // len(a.models) // 3} windows, {time.time() - T0:.0f} s total')
    for met in ('pos_err_m', 'depth_err_m', 'yaw_err_rad', 'pitch_err_rad', 'roll_err_rad'):
        for h in S.HORIZONS:
            vals = {o['model']: o['value'] for o in summ if o['session'] == 'ALL' and o['portion'] == 'all'
                    and o['metric'] == met and o['horizon'] == h}
            print(met, h, {m: round(vals.get(m, np.nan), 3) for m in a.models})


if __name__ == '__main__':
    main()
