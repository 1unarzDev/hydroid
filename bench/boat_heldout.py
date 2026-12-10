"""Owner-boat held-out check (docs/BENCHMARKS.md "Real-data checks"): fit the product estimator on four sessions,
score free-run prediction on the four later sessions that repeat the same configurations (10101-10104 in order).

    .venv/bin/python -m bench.boat_heldout [--refit] [--jobs 8]

Fit: hydroid.est.dataset.build + hydroid.est.fit.fit, actuator='thrusters' (PWMA readback), on the surgesway, yaw,
turns and dock trials of the fit sessions (open-loop duty holds and closed-loop dock runs alike), every trial one
segment of one Log (lab.data.owner_boat.concat: trials placed 5 s apart on one clock, the gaps masked by the
dataset builder). Two fits: 'fit' pooled over all four sessions (one spec, the mean of the four configs; all
open-loop trials but only every 8th dock trial: the product fit needs ~5 KB per sample, this box has ~2 GB free) and
'fit_cfg' per configuration (session k's fit predicts the held-out session with the same config).
Score (bench.boat_scoring): from each held-out trial's first valid TRUTH pose ('start') and from the first valid
TRUTH pose after the first non-neutral command ('cmd'), with the ODL velocity at that instant, integrate on the logged
PWMA; errors vs TRUTH (valid rows only) and ODL body velocity at 1, 3, 10 s. Baselines with the same scoring: zero
motion, constant body twist, the description's nominal model (hydroid.model.physical.nominal, no fit).
Aggregation is by session (trials within a session are not independent): per session and portion the mean over
trials; 'ALL' = mean of the four session means, with the between-session sd.

Outputs: results/boat_heldout.csv (summary rows only); per-trial rows, fits and plots under
~/.cache/hydroid-runs/2026-12/boat/ (local, never committed: derived from the owner's telemetry).
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from bench import boat_scoring as S
from hydroid.est import dataset as D, fit as F
from hydroid.model.physical import nominal
from lab.data import owner_boat as B

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path('~/.cache/hydroid-runs/2026-12/boat').expanduser()
FIT_SESSIONS = ('boat_20261023', 'boat_20261027', 'boat_20261030', 'boat_20261104')
TEST_SESSIONS = ('boat_20261110', 'boat_20261113', 'boat_20261117', 'boat_20261121')
PORTIONS = ('surgesway', 'yaw', 'turns', 'dock')


# ------------------------------------------------------------------------------------------------ fit
def _fit_job(key, sessions, dock_every=1):
    """One product fit on the given sessions' trials; every ``dock_every``-th dock trial (by nn) is kept, the rest
    dropped (memory: the product fit holds dense regressors for every sample, ~1.3 GB per session at dt 0.05)."""
    t0 = time.time()
    trials = []
    for s in sessions:
        k = 0
        for r in B.trials(s, PORTIONS):
            if int(r['portion_code']) == 107:
                k += 1
                if (k - 1) % dock_every:
                    continue
            trials.append((s, r))
    logs = [B.load_trial(s, r).log for s, r in trials]
    cfgs = sorted({lg.meta['config_id'] for lg in logs})
    log = B.concat(logs, meta=dict(sessions=list(sessions)))
    sp = B.spec(cfgs)
    ds = D.build(log)
    t1 = time.time()
    f = F.fit(ds, sp, actuator='thrusters')
    import resource
    out = dict(key=key, sessions=list(sessions), configs=cfgs, n_trials=len(logs), dock_every=dock_every,
               peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, n_samples=int(f.n),
               n_grid=len(ds), load_s=t1 - t0, fit_s=time.time() - t1, fit=f)
    with open(CACHE / f'fit_{key}.pkl', 'wb') as fh:
        pickle.dump(out, fh)
    return key


POOLED_DOCK_EVERY = 8      # pooled fit: all open-loop trials of the four sessions + every 8th dock trial


def fits(refit=False, jobs=1):
    CACHE.mkdir(parents=True, exist_ok=True)
    plan = {'pooled': (FIT_SESSIONS, POOLED_DOCK_EVERY)}
    plan.update({f'cfg{B.sessions()[s]["config_id"]}': ((s,), 1) for s in FIT_SESSIONS})
    todo = [k for k in plan if refit or not (CACHE / f'fit_{k}.pkl').exists()]
    if todo:
        with ProcessPoolExecutor(min(jobs, len(todo))) as ex:
            list(ex.map(_fit_job, todo, [plan[k][0] for k in todo], [plan[k][1] for k in todo]))
    out = {}
    for k in plan:
        with open(CACHE / f'fit_{k}.pkl', 'rb') as fh:
            out[k] = pickle.load(fh)
    return out


def fit_summary(fr):
    f = fr['fit']
    s = f.sol
    return dict(key=fr['key'], configs=fr['configs'], n_trials=fr['n_trials'], dock_every=fr.get('dock_every', 1),
                peak_rss_mb=fr.get('peak_rss_mb'), n_samples=fr['n_samples'],
                fit_s=round(fr['fit_s'], 1), delay=f.delay, lag=f.lag, current=[float(x) for x in f.current],
                params={n: [round(float(m), 4), round(s.sd(n), 4)] for n, m in zip(s.names, s.mean)},
                sigma=f.diag.get('sigma'))


# ------------------------------------------------------------------------------------------------ score
def models_for(fitres, config_id):
    fp = fitres['pooled']['fit']
    fc = fitres[f'cfg{config_id}']['fit']
    return [S.Physical(fp.physical(), fp.current, 'fit'), S.Physical(fc.physical(), fc.current, 'fit_cfg'),
            S.Physical(nominal(B.spec(config_id)), (0.0, 0.0), 'nominal'), S.Zero(), S.ConstVel()]


def _score_job(session, fitres, keep_dir=None):
    rows = []
    cfg = B.sessions()[session]['config_id']
    ms = models_for(fitres, cfg)
    for r in B.trials(session, PORTIONS):
        tr = B.load_trial(session, r)
        if 'odom' not in tr.log or tr.log['odom'].t.size < 10:
            continue
        for x in S.score_trial(ms, tr.log, tr.truth):
            x.update(session=session, trial_id=r['trial_id'], portion=tr.info['portion'],
                     derate_fl_1=tr.info.get('derate_fl_1'), injected_delay_s=tr.info.get('injected_delay_s'),
                     outcome_code=tr.info.get('outcome_code'))
            rows.append(x)
    return rows


def aggregate(rows, models):
    """Summary rows: per (session, portion, anchor, horizon, metric, model) the mean (and median) over trials;
    portion 'all' = all trials of the session; session 'ALL' = mean of the session values, plus its between-session
    sd (metric suffix _sd_sessions)."""
    out = []
    sessions = sorted({r['session'] for r in rows})
    portions = sorted({r['portion'] for r in rows}) + ['all']
    idx = {}
    for r in rows:
        for p in (r['portion'], 'all'):
            idx.setdefault((r['session'], p, r['anchor'], r['horizon'], r['model']), []).append(r)
    for (s, p, an, h, m), rs in sorted(idx.items(), key=lambda kv: str(kv[0])):
        for met in S.METRICS:
            v = np.array([x[met] for x in rs], float)
            v = v[np.isfinite(v)]
            if v.size == 0:
                continue
            out.append(dict(session=s, portion=p, horizon=h, metric=f'{met}@{an}', model=m,
                            value=float(np.mean(v)), n_trials=int(v.size)))
            out.append(dict(session=s, portion=p, horizon=h, metric=f'{met}_median@{an}', model=m,
                            value=float(np.median(v)), n_trials=int(v.size)))
    by = {}
    for o in out:
        by.setdefault((o['portion'], o['horizon'], o['metric'], o['model']), []).append(o)
    for (p, h, met, m), os_ in sorted(by.items(), key=lambda kv: str(kv[0])):
        if len(os_) < 2:
            continue
        v = np.array([o['value'] for o in os_])
        n = sum(o['n_trials'] for o in os_)
        base, an = met.split('@')
        out.append(dict(session='ALL', portion=p, horizon=h, metric=met, model=m, value=float(v.mean()), n_trials=n))
        out.append(dict(session='ALL', portion=p, horizon=h, metric=f'{base}_sd_sessions@{an}', model=m,
                        value=float(v.std(ddof=1)), n_trials=n))
    return out


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in r.items()})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--refit', action='store_true')
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--fit-jobs', type=int, default=1, help='parallel fits (each ~1.3-2.5 GB)')
    ap.add_argument('--insample', action='store_true', help='also score the fit sessions (in-sample reference)')
    a = ap.parse_args(argv)
    T0 = time.time()
    fitres = fits(a.refit, jobs=a.fit_jobs)
    t_fit = time.time() - T0
    (CACHE / 'fits.json').write_text(json.dumps({k: fit_summary(v) for k, v in fitres.items()}, indent=1))
    sessions = list(TEST_SESSIONS) + (list(FIT_SESSIONS) if a.insample else [])
    with ProcessPoolExecutor(min(a.jobs, len(sessions))) as ex:
        parts = list(ex.map(_score_job, sessions, [fitres] * len(sessions)))
    rows = [r for p in parts for r in p]
    fields = ['session', 'trial_id', 'portion', 'anchor', 'model', 'horizon', *S.METRICS, 'derate_fl_1',
              'injected_delay_s', 'outcome_code']
    write_csv(CACHE / 'per_trial.csv', rows, fields)
    models = ['fit', 'fit_cfg', 'nominal', 'zero', 'const_vel']
    held = [r for r in rows if r['session'] in TEST_SESSIONS]
    summ = aggregate(held, models)
    write_csv(ROOT / 'results' / 'boat_heldout.csv', summ,
              ['session', 'portion', 'horizon', 'metric', 'model', 'value', 'n_trials'])
    if a.insample:
        write_csv(CACHE / 'insample_summary.csv', aggregate([r for r in rows if r['session'] in FIT_SESSIONS],
                                                            models),
                  ['session', 'portion', 'horizon', 'metric', 'model', 'value', 'n_trials'])
    print(f'fits {t_fit:.0f} s (cached unless --refit), scoring {time.time() - T0 - t_fit:.0f} s, '
          f'{len({r["trial_id"] for r in held})} held-out trials')
    for k, v in fitres.items():
        print(k, 'fit_s', round(v['fit_s']), 'n_trials', v['n_trials'], 'delay', v['fit'].delay, 'lag', v['fit'].lag)


if __name__ == '__main__':
    main()
