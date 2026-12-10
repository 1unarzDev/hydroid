"""hydroid's own fits on the OSL BlueROV2 trajectory dataset, scored by bench/osl_protocol.py exactly as its baselines
(strathe's README protocol: 14 runs of 16-02 and 19-02-2024 held out, whole-run velocity replay from the logged twist at
the first sample with the real orientation fed in, skill 1 - RMSE/RMSE(zero) per u/v/w/p/q/r pooled over the held-out
samples, mean position drift after 10 s from logged pose and twist).

Fits see the 25 TRAIN runs only, as one hydroid.log.Log (runs 5 s apart on one clock, gaps masked): odom = the
logged pose with the body twist differentiated from that pose (the dataset's own Bu..Br are not given to the fits;
the derived thrust/wrench columns are never read), thrusters = raw PWM as a = (pwm - 1500) / 400. No IMU in the data.
  hydroid_ee     hydroid.est.dataset.build(dt=0.1) + hydroid.est.fit.fit(actuator='thrusters'); ProductSim rollout
  hydroid_pem    the product's hydroid.est.pem.fit with multistep=dict(h=10.0) (filter likelihood for the noise
                 coordinates, 10 s free-run simulation error for the dynamics; filter grid 0.02 s, pose every 5th
                 step) on evenly spread 20 s windows of the train runs (windows whose filter diverges at the prior
                 dropped); CardSim rollout, zero disturbance
  hydroid_pem_1step  the same card on the one-step filter likelihood alone (bench.hydroid_rov.pem_fit)
  hydroid_prior  the description's 6-DOF card prior (no data)
Rollouts: Heun, each 0.1 s sample split into ``NSUB`` substeps, logged orientation written into the state at every
sample (the protocol); ``*_free`` rows: the same fits run as free 6-DOF models (own attitude, start pose logged).

    .venv/bin/python -m bench.hydroid_osl [--pem-minutes 4] [--maxiter 300] [--skip-pem] [--refit]
Appends rows to results/osl_baselines.csv (previous hydroid_* rows replaced); fits under ~/.cache/hydroid-runs/.
"""
from __future__ import annotations

import argparse
import csv
import pickle
import time
from pathlib import Path

import numpy as np

from bench import hydroid_rov as HR
from bench import osl_protocol as OP
from hydroid.est import dataset as DS, fit as F
from hydroid.log import Log, Stream
from hydroid.model import six as SX
from lab.data import osl

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path('~/.cache/hydroid-runs/2026-12/osl').expanduser()
OUT = ROOT / 'results' / 'osl_baselines.csv'
SPLIT = 'heldout_16-02+19-02'
GAP_S = 5.0
NSUB = 5                       # rollout substeps: Heun at 0.02 s (stability of the quadratic yaw damping)
PEM_DT = 0.02                  # filter grid (pose every 5th step); at 0.1 s explicit Heun is unstable above ~0.2 rad/s
WIN_S = 20.0
# (model name, pickle tag, multistep): the product PEM with the free-run stage over the 10 s drift horizon, and the
# one-step filter likelihood alone (bench.hydroid_rov.pem_fit, guarded optimiser)
PEM_VARIANTS = (('hydroid_pem_1step', '', None), ('hydroid_pem', '_ms', dict(h=10.0)))


def train_log(logs, gap=GAP_S):
    """One Log from several runs placed ``gap`` s apart: odom pos/rpy as logged, twist from pose; thrusters a.
    Returns (log, [(t0, t1) per run])."""
    ts, pos, rpy, lin, ang, a, spans = [], [], [], [], [], [], []
    off = 0.0
    for g in logs:
        o = g['odom']
        t = o.t - o.t[0] + off
        li, an = HR.pose_twist(t, o['pos'], o['rpy'])
        ts.append(t), pos.append(o['pos']), rpy.append(np.unwrap(o['rpy'], axis=0)), lin.append(li), ang.append(an)
        a.append(g['thrusters']['a'])
        spans.append((float(t[0]), float(t[-1])))
        off = t[-1] + gap
    t = np.concatenate(ts)
    log = Log({'dataset': 'osl', 'part': 'train', 'runs': [g.meta['run'] for g in logs]},
              {'odom': Stream(t, {'pos': np.vstack(pos), 'rpy': np.vstack(rpy), 'lin': np.vstack(lin),
                                  'ang': np.vstack(ang)}),
               'thrusters': Stream(t, {'a': np.vstack(a)})})
    return log, spans


def windows(spans, minutes, win_s=WIN_S):
    """Evenly spread non-overlapping win_s windows over all runs, ``minutes`` in total."""
    cand = [(a + k * win_s, a + (k + 1) * win_s) for a, b in spans for k in range(int((b - a) // win_s))]
    n = min(len(cand), int(round(minutes * 60 / win_s)))
    idx = np.unique(np.round(np.linspace(0, len(cand) - 1, n)).astype(int))
    return [cand[i] for i in idx]


def score(models, test):
    rows = []

    def add(model, metric, axis, val):
        rows.append({'split': SPLIT, 'model': model, 'metric': metric, 'axis': axis, 'value': f'{val:.6g}'})

    sk = OP.skill(models, test)
    for m in models:
        pooled, perrun, rm = sk[m.name]
        for j, ax in enumerate(OP.AXES):
            add(m.name, 'skill_pooled', ax, pooled[j])
            add(m.name, 'skill_mean_per_run', ax, perrun[j])
            add(m.name, 'rmse_pooled', ax, rm[j])
        d = OP.drift(m, test)
        nbad = int((~np.isfinite(d)).sum())
        d = d[np.isfinite(d)]
        add(m.name, 'drift10s_mean_m', '-', d.mean())
        add(m.name, 'drift10s_median_m', '-', np.median(d))
        add(m.name, 'drift10s_n_windows', '-', len(d))
        if nbad:
            add(m.name, 'drift10s_n_diverged', '-', nbad)
        print(f'{m.name:14s} skill ' + ' '.join(f'{ax}={pooled[j]:+.2f}' for j, ax in enumerate(OP.AXES))
              + f' | drift10s mean {d.mean():.2f} m median {np.median(d):.2f} m (n={len(d)}, diverged {nbad})',
              flush=True)
    return rows


def append_rows(rows, out=OUT):
    out = Path(out)
    done = {(r['split'], r['model']) for r in rows}
    keep = []
    if out.exists():
        with open(out) as f:
            keep = [r for r in csv.DictReader(f) if (r['split'], r['model']) not in done]
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['split', 'model', 'metric', 'axis', 'value'])
        w.writeheader()
        w.writerows(keep + rows)


def shift_commands(g, k):
    """Copy of a run with its thruster commands moved ``k`` samples EARLIER (a[i] <- a[i + k], last held): the clock
    alignment hydroid's check stage should find (SYSTEM 3.1). In this dataset the commanded wrench correlates best with
    the acceleration ~0.2-0.3 s BEFORE it is logged (train runs), which no causal delay >= 0 can represent."""
    a = np.asarray(g['thrusters']['a'], float)
    a2 = np.vstack([a[k:], np.repeat(a[-1:], k, axis=0)]) if k else a
    st = dict(g.streams)
    st['thrusters'] = Stream(g['thrusters'].t, dict(g['thrusters'].data, a=a2))
    return Log(dict(g.meta, cmd_shift_samples=k), st)


def run(pem_minutes, maxiter, refit=False, out=OUT, skip_pem=False, root=None, only=None, shift=0):
    CACHE.mkdir(parents=True, exist_ok=True)
    logs = [osl.load_run(p) for p in osl.list_runs(root)]
    if shift:
        logs = [shift_commands(g, shift) for g in logs]
    sfx = f'_shift{shift}' if shift else ''
    train = [g for g in logs if not g.meta['heldout_strathe']]
    test = [g for g in logs if g.meta['heldout_strathe']]
    sp = HR.osl_spec()
    log, spans = train_log(train)
    rows = []

    def meta(model, k, v):
        rows.append({'split': SPLIT, 'model': model, 'metric': k, 'axis': '-', 'value': f'{v:.6g}'})

    models = []
    if only is None or any(n.startswith('hydroid_ee') for n in only):
        fe = CACHE / f'ee{sfx}.pkl'
        if refit or not fe.exists():
            tic = time.time()
            f = F.fit(DS.build(log, dt=osl.DT), sp, actuator='thrusters')
            pickle.dump(dict(fit=f, seconds=time.time() - tic), open(fe, 'wb'))
        r = pickle.load(open(fe, 'rb'))
        f = r['fit']
        print(f'EE fit {r["seconds"]:.0f} s, n={f.n}, delay {f.delay} lag {f.lag} current {np.round(f.current, 3)}',
              flush=True)
        meta(f'hydroid_ee{sfx}', 'fit_seconds', r['seconds'])
        models.append(HR.OslModel(HR.ProductSim(f, dt=osl.DT, nsub=NSUB), f'hydroid_ee{sfx}'))
        # free 6-DOF variant: the model's own attitude (with the orientation fed, p and q integrate the restoring
        # moment of the logged attitude with no angle feedback)
        models.append(HR.OslModel(HR.ProductSim(f, dt=osl.DT, nsub=NSUB), f'hydroid_ee{sfx}_free',
                                  feed_orientation=False))
    models.append(HR.OslModel(HR.CardSim(SX.Card.prior(sp, dofs=SX.SUBMERGED), sp, dt=osl.DT, nsub=NSUB),
                              f'hydroid_prior{sfx}'))
    for name, tag, ms in PEM_VARIANTS if not skip_pem else ():
        name = name + sfx
        if only is not None and name not in only and f'{name}_free' not in only:
            continue
        fp = CACHE / f'pem{tag}{sfx}.pkl'
        if refit or not fp.exists():
            segs = windows(spans, pem_minutes)
            card, info = HR.pem_fit(log, sp, segs, dt=PEM_DT, chunk_s=WIN_S, use_imu=False, maxiter=maxiter,
                                    multistep=ms)
            pickle.dump(dict(card=card, segs=segs, **info), open(fp, 'wb'))
        r = pickle.load(open(fp, 'rb'))
        print(f'{name} fit {r["seconds"]:.0f} s, {r["iters"]} iters ({r["message"]}), {len(r["segs"])} windows, '
              f'{len(r.get("dropped", []))} dropped', flush=True)
        for k in ('seconds', 'iters', 'nfev'):
            meta(name, f'fit_{k}', r.get(k, -1))
        meta(name, 'fit_minutes_of_data', sum(b - a for a, b in r.get('used', r['segs'])) / 60)
        meta(name, 'fit_windows_dropped', len(r.get('dropped', [])))
        meta(name, 'fit_multistep_h_s', (ms or {}).get('h', 0.0))
        models.insert(1, HR.OslModel(HR.CardSim(r['card'], sp, dt=osl.DT, nsub=NSUB), name))
        models.append(HR.OslModel(HR.CardSim(r['card'], sp, dt=osl.DT, nsub=NSUB), f'{name}_free',
                                  feed_orientation=False))
    if only:
        models = [m for m in models if m.name in only]
        rows = [r for r in rows if r['model'] in only]
    tic = time.time()
    rows += score(models, test)
    print(f'scoring {time.time() - tic:.0f} s', flush=True)
    append_rows(rows, out)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--pem-minutes', type=float, default=4.0)
    ap.add_argument('--maxiter', type=int, default=300)
    ap.add_argument('--skip-pem', action='store_true')
    ap.add_argument('--refit', action='store_true')
    ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--root', default=None)
    ap.add_argument('--only', nargs='+', default=None, help='score only these model names')
    ap.add_argument('--shift', type=int, default=0, help='move commands this many samples earlier (clock alignment)')
    a = ap.parse_args(argv)
    run(a.pem_minutes, a.maxiter, a.refit, a.out, a.skip_pem, a.root, a.only, a.shift)


if __name__ == '__main__':
    main()
