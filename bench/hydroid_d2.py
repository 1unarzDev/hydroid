"""hydroid's own fits on D2 (KTH Marinarium BlueROV2 Heavy), scored by bench/d2_protocol.py exactly as its baselines:
chronological 80/20 on the 50 Hz table (``split8020``), 1/10/100-step endpoint RMSE over every test start, raw
12-state, unit-normalised (train std), pose-only and per state.

Fits see the TRAIN 80 % only, as a hydroid.log.Log: odom = mocap pose from the harness table (pos, ZYX Euler) with the
body twist differentiated from that pose (no mocap twist), thrusters = PX4 actuator_motors in [-1, 1]; for the PEM
fit optionally the PX4 IMU (sensor_combined, read from the bag and mapped to the harness clock).
  hydroid_ee   current product estimator: hydroid.est.dataset.build + hydroid.est.fit.fit(actuator='thrusters')
               (planar + decoupled vertical channel); rollout bench.hydroid_rov.ProductSim
  hydroid_pem  6-DOF prediction-error fit, the product's hydroid.est.pem.fit with multistep=dict(h=2.0) (filter
               likelihood for the noise coordinates, free-run simulation error over the 2 s scoring horizon for the
               dynamics), on evenly spread 20 s windows of the train part (windows whose filter diverges at the
               prior dropped); rollout bench.hydroid_rov.CardSim with zero disturbance
  hydroid_pem_1step  the same card fitted on the one-step filter likelihood alone (bench.hydroid_rov.pem_fit:
               L-BFGS-B in prior-whitened coordinates with a finite wall on non-finite likelihoods, no covariance)
  hydroid_prior  the description's 6-DOF card prior (no data), as the "what does fitting buy" reference
Rollouts that diverge (|nu| > 50 or non-finite) are left out of the rmse rows and counted (n_diverged); the
``_holdfill`` rows count every start, a diverged one scored as the hold-start prediction.
Start states: ``x0causal`` (velocities from the previous 0.2 s of pose, bench.d2_protocol.causal_x0: hydroid's main
mode, no velocity truth) and the harness default (mocap twist at t0, for parity with the published baselines).

    .venv/bin/python -m bench.hydroid_d2 [--datasets ...] [--pem-minutes 3] [--maxiter 300] [--imu]
Appends rows to results/d2_baselines.csv (previous hydroid_* rows replaced); fits pickled under
~/.cache/hydroid-runs/2026-12/d2/.
"""
from __future__ import annotations

import argparse
import csv
import pickle
import time
from pathlib import Path

import numpy as np

from bench import d2_protocol as D2
from bench import hydroid_rov as HR
from hydroid.est import dataset as DS, fit as F
from hydroid.log import Log, Stream
from hydroid.model import six as SX

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path('~/.cache/hydroid-runs/2026-12/d2').expanduser()
REPO = Path('~/.cache/hydroid-data/d2_marinarium/raw/repo').expanduser()
OUT = ROOT / 'results' / 'd2_baselines.csv'
MODELS = ('hydroid_ee', 'hydroid_pem', 'hydroid_pem_1step', 'hydroid_prior')
# (model name, pickle tag, multistep): the product PEM with the free-run (simulation-error) stage over the scoring
# horizon (100 steps = 2 s), and the one-step filter likelihood alone (bench.hydroid_rov.pem_fit, guarded optimiser)
PEM_VARIANTS = (('hydroid_pem_1step', '', None), ('hydroid_pem', '_ms', dict(h=2.0)))


# ------------------------------------------------------------------------------------------------ data
def load(ds, repo=REPO):
    """(t, X, U) of the split8020 protocol (shipped-CSV semantics, NaN motor command -> 0) and the split index."""
    t, X, U = D2.build_from_bag(Path(repo) / D2.DATASETS[ds], 'zero')
    return t, X, U, int(D2.SPLIT * len(X))


def imu_stream(ds, repo=REPO):
    """PX4 sensor_combined (gyro, accel; FRD) on the harness clock: PX4 time -> bag clock with the loader's 5th-
    percentile offset (lab.data.d2_marinarium), then t0 = the first mocap message's receive time (the harness's)."""
    from lab.data import d2_marinarium as L
    db = sorted((Path(repo) / D2.DATASETS[ds]).glob('*.db3'))[0]
    bag = L._Bag(db)
    tb, tp, _ = L._px4(bag.rows(L.PX4 + 'actuator_motors'), '<12f', 20)
    off = float(np.percentile(tb - tp, 5))
    t0 = bag.rows(L.MOCAP)[0][0] * 1e-9
    _, ti, sc = L._px4(bag.rows(L.PX4 + 'sensor_combined'), '<3fIi3f', 8)
    return ti + off - t0, sc[:, 0:3], sc[:, 5:8]


def train_log(t, X, U, imu=None, s=None):
    """hydroid.log.Log of the train part: pose from the table, twist from pose, commands; IMU cut to the same span."""
    s = len(X) if s is None else s
    t, X, U = t[:s], X[:s], U[:s]
    lin, ang = HR.pose_twist(t, X[:, :3], X[:, 3:6])
    st = {'odom': Stream(t, {'pos': X[:, :3], 'rpy': X[:, 3:6], 'lin': lin, 'ang': ang}),
          'thrusters': Stream(t, {'a': U})}
    if imu is not None:
        ti, gyro, acc = imu
        k = (ti >= t[0]) & (ti <= t[-1])
        st['imu'] = Stream(ti[k], {'gyro': gyro[k], 'acc': acc[k]})
    return Log({'dataset': 'D2', 'part': 'train'}, st)


def windows(t0, t1, minutes, win_s=20.0):
    """Evenly spread (start, end) windows of win_s covering ``minutes`` of [t0, t1] (all of it if shorter)."""
    n = int(round(minutes * 60 / win_s))
    span = t1 - t0
    if n * win_s >= span - 1:
        return [(t0, t1)]
    starts = t0 + np.linspace(0, span - win_s, n)
    return [(float(a), float(a + win_s)) for a in starts]


# ------------------------------------------------------------------------------------------------ fits
def fit_ee(log, spec):
    tic = time.time()
    ds = DS.build(log, dt=0.05)
    f = F.fit(ds, spec, actuator='thrusters')
    return f, time.time() - tic


def fit_pem(log, spec, minutes, maxiter, use_imu, multistep=None):
    segs = windows(*log.span(), minutes)
    card, info = HR.pem_fit(log, spec, segs, dt=0.02, chunk_s=20.0, use_imu=use_imu, maxiter=maxiter,
                            multistep=multistep)
    return card, info, segs


# ------------------------------------------------------------------------------------------------ scoring
def score(ds, models, Xtr, Xte, Ute):
    rows = []
    scale = Xtr.std(0)
    x0c = D2.causal_x0(Xte)

    def add(model, H, metric, val):
        rows.append({'dataset': f'{ds}/split8020', 'model': model, 'horizon': H, 'metric': metric,
                     'value': f'{val:.6g}'})

    for m in models:
        for H in D2.HORIZONS:
            for tag, x0 in (('', None), ('_x0causal', x0c)):
                e = D2.endpoint_errors(m, Xte, Ute, H, x0=x0)
                nbad = int((~np.all(np.isfinite(e), axis=1)).sum())
                e = np.where(np.isfinite(e), e, np.nan)
                ok = np.all(np.isfinite(e), axis=1)
                if nbad:
                    add(m.name, H, f'n_diverged{tag}', nbad)
                    # every start counted: a diverged rollout scored as the hold-start prediction (what a tool that
                    # notices its simulation blew up would fall back to)
                    hold = Xte[:len(Xte) - H] - Xte[H:]
                    ef = np.where(ok[:, None], e, hold)
                    add(m.name, H, f'rmse12_raw{tag}_holdfill', D2.rmse(ef))
                    add(m.name, H, f'rmse12_unitnorm{tag}_holdfill', D2.rmse(ef, scale))
                ee = e[ok]
                add(m.name, H, f'rmse12_raw{tag}', D2.rmse(ee))
                add(m.name, H, f'rmse12_unitnorm{tag}', D2.rmse(ee, scale))
                add(m.name, H, f'rmse6_pose_raw{tag}', D2.rmse(ee, cols=slice(0, 6)))
                for j, stn in enumerate(D2.STATES):
                    add(m.name, H, f'rmse_{stn}{tag}', D2.rmse(ee, cols=[j]))
                print(f'  {ds} {m.name:14s} H={H:3d}{tag or " mocap-x0":>10s} raw={D2.rmse(ee):.4f} '
                      f'unit={D2.rmse(ee, scale):.4f} pose={D2.rmse(ee, cols=slice(0, 6)):.4f}'
                      + (f' diverged={nbad}' if nbad else ''), flush=True)
    return rows


def append_rows(rows, out=OUT, models=MODELS, datasets=None):
    """Append to the harness CSV, replacing earlier rows of the same (dataset, model)."""
    out = Path(out)
    keep = []
    done = {(r['dataset'], r['model']) for r in rows}
    if out.exists():
        with open(out) as f:
            keep = [r for r in csv.DictReader(f) if (r['dataset'], r['model']) not in done]
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['dataset', 'model', 'horizon', 'metric', 'value'])
        w.writeheader()
        w.writerows(keep + rows)


def run(datasets, pem_minutes, maxiter, use_imu, refit=False, out=OUT, skip_pem=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    sp = HR.d2_spec()
    allrows = []
    for ds in datasets:
        t, X, U, s = load(ds)
        Xtr, (Xte, Ute) = X[:s], (X[s:], U[s:])
        imu = imu_stream(ds) if use_imu else None
        log = train_log(t, X, U, imu, s)
        fe = CACHE / f'{ds}_ee.pkl'
        if refit or not fe.exists():
            f, sec = fit_ee(log, sp)
            pickle.dump(dict(fit=f, seconds=sec), open(fe, 'wb'))
        r = pickle.load(open(fe, 'rb'))
        f, sec_ee = r['fit'], r['seconds']
        print(f'{ds}: EE fit {sec_ee:.0f} s, n={f.n}, delay {f.delay} lag {f.lag} current {np.round(f.current, 3)}',
              flush=True)
        models = [HR.D2Model(HR.ProductSim(f), 'hydroid_ee'),
                  HR.D2Model(HR.CardSim(SX.Card.prior(sp, dofs=SX.SUBMERGED), sp), 'hydroid_prior')]
        rows = [{'dataset': f'{ds}/split8020', 'model': 'hydroid_ee', 'horizon': 0, 'metric': 'fit_seconds',
                 'value': f'{sec_ee:.1f}'}]
        for name, tag, ms in PEM_VARIANTS if not skip_pem else ():
            fp = CACHE / f'{ds}_pem{tag}{"_imu" if use_imu else ""}.pkl'
            if refit or not fp.exists():
                try:
                    card, info, segs = fit_pem(log, sp, pem_minutes, maxiter, use_imu, ms)
                except ValueError as e:          # every window's filter diverged at the prior
                    print(f'{ds}: {name} fit failed: {e}', flush=True)
                    rows.append({'dataset': f'{ds}/split8020', 'model': name, 'horizon': 0,
                                 'metric': 'fit_failed', 'value': '1'})
                    continue
                pickle.dump(dict(card=card, segs=segs, **info), open(fp, 'wb'))
            r = pickle.load(open(fp, 'rb'))
            print(f'{ds}: {name} fit {r["seconds"]:.0f} s, {r["iters"]} iters ({r["message"]}), '
                  f'{len(r["segs"])} windows, {len(r.get("dropped", []))} dropped', flush=True)
            models.insert(1, HR.D2Model(HR.CardSim(r['card'], sp), name))
            used = r.get('used', r['segs'])
            rows += [{'dataset': f'{ds}/split8020', 'model': name, 'horizon': 0, 'metric': k,
                      'value': f'{v:.6g}'} for k, v in (('fit_seconds', r['seconds']), ('fit_iters', r['iters']),
                                                       ('fit_nfev', r.get('nfev', -1)),
                                                       ('fit_minutes_of_data', sum(b - a for a, b in used) / 60),
                                                       ('fit_windows_dropped', len(r.get('dropped', []))),
                                                       ('fit_multistep_h_s', (ms or {}).get('h', 0.0)))]
        tic = time.time()
        rows += score(ds, models, Xtr, Xte, Ute)
        print(f'{ds}: scoring {time.time() - tic:.0f} s', flush=True)
        append_rows(rows, out)
        allrows += rows
    return allrows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--datasets', nargs='+', default=list(D2.DATASETS), choices=list(D2.DATASETS))
    ap.add_argument('--pem-minutes', type=float, default=3.0, help='minutes of train data the PEM fit sees')
    ap.add_argument('--maxiter', type=int, default=300)
    ap.add_argument('--imu', action='store_true', help='PEM also gets the PX4 IMU (gyro + specific force)')
    ap.add_argument('--skip-pem', action='store_true')
    ap.add_argument('--refit', action='store_true')
    ap.add_argument('--out', default=str(OUT))
    a = ap.parse_args(argv)
    run(a.datasets, a.pem_minutes, a.maxiter, a.imu, a.refit, a.out, a.skip_pem)


if __name__ == '__main__':
    main()
