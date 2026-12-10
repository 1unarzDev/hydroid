"""External validation V1: DFKI D1 BlueROV2 (Khanmeh et al., Sci. Data 13:35, 2026; Zenodo 17360027, CC BY 4.0), 14
piloted runs in the DFKI basin with a tether, Qualisys mocap. Reserved by the owner (12-06) and never fitted during
development: the real set is run only by the final harness (bench/final.py, final set, tagged commit, ``--real-final``);
dry runs use a synthetic D1-schema set written by ``synth`` (same files and columns, read by the same loader).

Protocol (fixed before any fit; data-blind). Scored exactly like D2 (bench/d2_protocol.py, bench/final_jobs.d2) so the
tables share one layout:
  * runs: every folder with rc-out.csv under the archive root (lab.data.d1_dfki.list_runs), sorted by relative path;
  * 2-fold cross-fitting by run: fold A = sorted runs 0, 2, 4, ..., fold B = 1, 3, 5, ...; models fitted on one fold
    predict every run of the other, so each run is predicted once by models that never saw it;
  * per run a 12-state table at D2's 50 Hz (DT = 0.02 s): X = [x y z phi theta psi u v w p q r], position = mocap in
    mocap-NED, heading = marker yaw, roll/pitch = the vehicle's attitude stream, body twist differentiated from that
    pose (D1's velocity file is not used: no velocity truth anywhere); U = rc-out PWM as a = (pwm - 1500) / 400, zero-
    order hold of the 10 Hz log. No tether input (an unmodelled disturbance, as in the field). Derived archive columns
    are not read;
  * models: hydroid_ee (hydroid.est.dataset.build + fit.fit(actuator='thrusters'); ProductSim), hydroid_pem (the
    product's hydroid.est.pem.fit, multistep h = 2 s as on D2, evenly spread 20 s windows of the fit fold; CardSim,
    zero disturbance); the D2 authors' baselines refitted on the fit fold with D1's 6 inputs: koopman_edmdc_rbf
    (their KoopmanEDMDc, K=500, gamma 3, ridge 0.1), di_like_ls; fossen_vonbenzon_untuned (their BlueROV2 class and
    T200 polynomial, D1's thruster geometry); hold_x0;
    (Koopman is fitted on the fit fold's tables stacked: its one-step pairs include one pair per run boundary.)
  * scoring: 1 / 10 / 100-step endpoint errors from every start of each held-out run (bench.d2_protocol.endpoint_errors),
    start states 'mocap_x0' (the table's state) and '_x0causal' (pose-only causal slope, bench.d2_protocol.causal_x0);
    rmse12_raw / rmse12_unitnorm (fit-fold std) / rmse6_pose_raw. Diverged rollouts are counted and left out of the
    rmse (n_diverged), as on D2. Intervals (bench/final_tables.d1): two-stage bootstrap, runs then 10 s blocks.
Vehicle description: descriptions/bluerov2_heavy (mass, inertia, T200 at 16 V) with D1's 6-thruster vectored geometry
(lab.data.d1_dfki.THRUSTERS_D1). D1 is a standard-frame BlueROV2 with a gripper and ballast: the description's mass is
the prior the fits start from, not a measured value.

    python -m bench.d1_external --fold A --run-dir RUN [--synthetic] [--quick]     (normally via bench/final.py)
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

DT = 0.02                # D2 protocol grid (50 Hz)
WIN_S = 20.0
SYNTH_RUNS = ('limited cable/5m', 'limited cable/6m', 'limited cable/7m', 'unlimited cable/circle',
              'unlimited cable/random', 'unlimited cable/serpentine')


# ------------------------------------------------------------------------------------------------ protocol
def run_names(root):
    from lab.data import d1_dfki as L
    root = Path(root)
    return sorted(str(p.relative_to(root)) for p in L.list_runs(root))


def folds(names):
    names = sorted(names)
    return {'A': names[0::2], 'B': names[1::2]}


def spec():
    from bench import hydroid_rov as HR
    from hydroid.describe import spec as S
    from lab.data.d1_dfki import THRUSTERS_D1
    base = S.load(HR.DESC)
    kf, kr = base.thrusters[0].kf, base.thrusters[0].kr
    n = len(THRUSTERS_D1['pos'])
    return HR._with_thrusters(base, 'bluerov2_d1', THRUSTERS_D1['pos'], THRUSTERS_D1['dir'], [kf] * n, [kr] * n)


def table(vl):
    """(t, X (n, 12), U (n, 6)) of one run on the DT grid (see module doc)."""
    from bench import hydroid_rov as HR
    gp, at, cmd = vl['gt_pose'], vl['attitude'], vl['cmd']
    ok = np.isfinite(gp['pos_ned']).all(1) & np.isfinite(gp['yaw'])
    tp = gp.t[ok]
    t0 = max(tp[0], at.t[0], cmd.t[0]) + 0.5
    t1 = min(tp[-1], at.t[-1], cmd.t[-1]) - 0.5
    t = np.arange(t0, t1, DT)
    pos = np.column_stack([np.interp(t, tp, gp['pos_ned'][ok, k]) for k in range(3)])
    yaw = np.interp(t, tp, gp['yaw'][ok])
    oka = np.isfinite(at['rpy'][:, :2]).all(1)
    rp = np.column_stack([np.interp(t, at.t[oka], np.unwrap(at['rpy'][oka, k])) for k in range(2)])
    rpy = np.column_stack([rp, yaw])
    lin, ang = HR.pose_twist(t, pos, rpy)
    okc = np.isfinite(np.asarray(cmd['u'], float)).all(1)
    tc, uc = cmd.t[okc], np.asarray(cmd['u'], float)[okc]
    k = np.clip(np.searchsorted(tc, t, side='right') - 1, 0, len(tc) - 1)
    U = (uc[k] - 1500.0) / 400.0
    return t, np.hstack([pos, rpy, lin, ang]), U


LOAD_ERRORS = {}


def load_tables(root, names):
    """Tables of the named runs; a run that fails to load is reported (LOAD_ERRORS) and left out, not hidden."""
    from lab.data import d1_dfki as L
    root = Path(root)
    out = []
    for n in names:
        try:
            vl = L.load_run(root / n, root)
            t, X, U = table(vl)
            if len(t) < 200 or not np.isfinite(X).all() or not np.isfinite(U).all():
                raise ValueError(f'{len(t)} samples, finite X {np.isfinite(X).all()}, finite U {np.isfinite(U).all()}')
        except Exception as e:              # noqa: BLE001
            LOAD_ERRORS[n] = f'{type(e).__name__}: {e}'[:300]
            print(f'D1 run {n}: not used ({LOAD_ERRORS[n]})', flush=True)
            continue
        tet = vl['tether'] if 'tether' in vl.streams else None
        out.append(dict(run=n, t=t, X=X, U=U,
                        tether_fr_median_n=float(np.nanmedian(tet['f_r'])) if tet is not None else None))
    return out


def train_log(tabs):
    """One hydroid Log of the fit fold (runs 5 s apart, gaps masked), as bench.hydroid_osl.train_log."""
    from bench import hydroid_osl as HO
    from hydroid.log import Log, Stream
    logs = [Log({'run': r['run']}, {'odom': Stream(r['t'], {'pos': r['X'][:, :3], 'rpy': r['X'][:, 3:6]}),
                                    'thrusters': Stream(r['t'], {'a': r['U']})}) for r in tabs]
    return HO.train_log(logs)


# ------------------------------------------------------------------------------------------------ baselines (6 inputs)
class Koopman6:
    """bench.d2_protocol.Koopman with D1's input dimension (their KoopmanEDMDc, same hyperparameters)."""
    name = 'koopman_edmdc_rbf'

    def __init__(self, mods, m, n_rbfs=500, gamma=3.0, ridge=1e-1):
        self.m = mods['koopman'].KoopmanEDMDc(state_dim=12, input_dim=m, n_rbfs=n_rbfs, gamma=gamma, ridge=ridge)

    def fit(self, X, U):
        self.m.fit(X, U)
        return self

    def lift(self, X0):
        return self.m._lift(X0)

    def step(self, Z, Ut, t):
        return Z @ self.m.A_.T + Ut @ self.m.B_.T

    def out(self, Z):
        return Z[:, :12]


def di6(tabs, ridge=1e-3):
    """bench.d2_protocol.DoubleIntegrator fitted on per-run forward differences (no pairs across run boundaries)."""
    from bench import d2_protocol as D2
    m = D2.DoubleIntegrator()
    dV = np.vstack([(r['X'][1:, 6:9] - r['X'][:-1, 6:9]) / DT for r in tabs])
    dW = np.vstack([(r['X'][1:, 9:12] - r['X'][:-1, 9:12]) / DT for r in tabs])
    G = np.vstack([r['U'][:-1] for r in tabs])
    A = G.T @ G + ridge * np.eye(G.shape[1])
    m.K_lin, m.K_ang = np.linalg.solve(A, G.T @ dV), np.linalg.solve(A, G.T @ dW)
    return m


def fossen6(mods):
    """bench.d2_protocol.Fossen (their BlueROV2 class, von Benzon 2022 parameters, untuned) with D1's thrusters."""
    from bench import d2_protocol as D2
    from lab.data.d1_dfki import THRUSTERS_D1
    f = D2.Fossen(mods, 'carry')
    pos, dirs = np.asarray(THRUSTERS_D1['pos'], float), np.asarray(THRUSTERS_D1['dir'], float)
    f.Bthr = np.array([np.r_[d, np.cross(p, d)] for p, d in zip(pos, dirs)]).T          # (6, 6)
    m = len(pos)

    def prepare(U, H):
        from scipy.signal import lfilter
        n = len(U) - H
        chain = np.lib.stride_tricks.sliding_window_view(U, H, axis=0)[:n]
        chain = np.moveaxis(chain, 2, 1).reshape(n * H, m)
        F = lfilter(f.b, f.a, f._static(chain), axis=0).reshape(n, H, m)
        f.tau = F @ f.Bthr.T
    f.prepare = prepare
    return f


# ------------------------------------------------------------------------------------------------ job
def job(run, fold, synthetic=False, quick=False, real_final=False):
    """Fit on ``fold``, score every run of the other fold. Writes RUN/out/d1/fit{fold}_errs.npz (per-start squared
    errors, keys model|H|start|kind, plus run|H run labels) and fit{fold}.csv (D2 long rows)."""
    from bench import d2_protocol as D2, final_jobs as FJ, hydroid_d2 as HD, hydroid_osl as HO, hydroid_rov as HR
    from lab.data import d1_dfki as L
    run = Path(run)
    if synthetic:
        root = run / 'real' / 'd1_synthetic'
        if not (root / SYNTH_RUNS[-1] / 'rc-out.csv').exists():
            synth(root, T=90.0 if quick else 150.0)
    else:
        if not real_final:
            raise SystemExit('D1 is the reserved external validation set: real data only in the final set '
                             '(bench/final.py passes --real-final there); use --synthetic for dry runs')
        root = L.default_root()
    fl = folds(run_names(root))
    other = 'B' if fold == 'A' else 'A'
    out = run / 'out' / 'd1'
    out.mkdir(parents=True, exist_ok=True)
    ds = 'D1/cv2fold_by_run'
    rows, errs = [], {}

    def add(model, H, metric, val):
        rows.append(dict(dataset=ds, model=model, horizon=H, metric=metric, value=f'{val:.6g}', fold_fit=fold))
    tic = time.time()
    tr, te = load_tables(root, fl[fold]), load_tables(root, fl[other])
    sp = spec()
    log, spans = train_log(tr)
    f_ee, sec = HD.fit_ee(log, sp)
    add('hydroid_ee', 0, 'fit_seconds', sec)
    models = [HR.D2Model(HR.ProductSim(f_ee), 'hydroid_ee')]
    minutes, maxiter = (0.5, 3) if quick else (6.0, 300)
    segs = HO.windows(spans, minutes, WIN_S)
    try:
        card, info = HR.pem_fit(log, sp, segs, dt=DT, chunk_s=WIN_S, use_imu=False, maxiter=maxiter,
                                multistep=dict(h=2.0))
        add('hydroid_pem', 0, 'fit_seconds', info['seconds'])
        add('hydroid_pem', 0, 'fit_minutes_of_data', sum(b - a for a, b in info.get('used', segs)) / 60)
        add('hydroid_pem', 0, 'fit_windows_dropped', len(info.get('dropped', [])))
        models.append(HR.D2Model(HR.CardSim(card, sp), 'hydroid_pem'))
    except Exception as e:                  # noqa: BLE001 - a failed fit is a result; the other rows still count
        print(f'D1 fit {fold}: hydroid_pem failed: {type(e).__name__}: {e}', flush=True)
        add('hydroid_pem', 0, 'fit_failed', 1)
    Xtr, Utr = np.vstack([r['X'] for r in tr]), np.vstack([r['U'] for r in tr])
    try:
        mods = D2.load_repo(HD.REPO)
        models += [Koopman6(mods, Utr.shape[1]).fit(Xtr, Utr), fossen6(mods)]
    except (FileNotFoundError, OSError) as e:
        print(f'D1: D2 authors\' repo not available ({e}); koopman / fossen rows skipped', flush=True)
    models.append(di6(tr))
    print(f'D1 fit {fold}: fits {time.time() - tic:.0f} s on {len(tr)} runs', flush=True)
    add('-', 0, 'n_runs_fit', len(tr))
    add('-', 0, 'n_runs_test', len(te))
    add('-', 0, 'n_train', len(Xtr))
    add('-', 0, 'n_test', sum(len(r['X']) for r in te))
    scale = Xtr.std(0)
    for r in te:
        Xte, Ute = r['X'], r['U']
        x0c = D2.causal_x0(Xte)
        for H in D2.HORIZONS:                       # (50, 150, 500) steps = 1/3/10 s; primary start mode: causal
            if len(Xte) <= H + 1:
                continue
            errs.setdefault(f'run|{H}', []).append(np.full(len(Xte) - H, r['run'], dtype=object))
            cands = [(m.name, (lambda m=m, x0=None: D2.endpoint_errors(m, Xte, Ute, H, x0=x0)),
                      (lambda m=m: D2.endpoint_errors(m, Xte, Ute, H, x0=x0c))) for m in models]
            hold = Xte[:len(Xte) - H] - Xte[H:]
            cands.append(('hold_x0', lambda: hold, lambda: hold))
            for name, f_m, f_c in cands:
                for tag, fe in (('', f_m), ('_x0causal', f_c)):
                    for kind, v in FJ.d2_sq_errors(D2, fe(), scale).items():
                        errs.setdefault(f'{name}|{H}|{tag}|{kind}', []).append(v)
        print(f'  scored {r["run"]} ({time.time() - tic:.0f} s)', flush=True)
    errs = {k: np.concatenate(v) for k, v in errs.items()}
    for k, v in errs.items():
        if k.startswith('run|'):
            continue
        name, H, tag, kind = k.split('|')
        nst = {'pose': 6, 'pos': 3}.get(kind, 12)
        metric = {'raw': 'rmse12_raw', 'unit': 'rmse12_unitnorm', 'pose': 'rmse6_pose_raw', 'pos': 'rmse3_pos_raw'}[kind]
        add(name, int(H), metric + tag, float(np.sqrt(np.nanmean(v) / nst)))
        if kind == 'raw' and np.isnan(v).any():
            add(name, int(H), f'n_diverged{tag}', int(np.isnan(v).sum()))
    band_info = None
    if 'card' in locals():                  # H5: conformal bands of the PEM card (bench/bands_gen.py)
        try:
            from bench import bands_gen as BG
            band_info = BG.d1_rows(card, sp, log, spans, info.get('used', segs), te, fold,
                                   run / 'out' / 'bands', quick=quick)
            print(f'D1 fit {fold}: band rows {band_info["n_cal"]} cal / {band_info["n_test"]} test', flush=True)
        except Exception as e:              # noqa: BLE001 - a failed band score is reported, the errors still count
            band_info = dict(error=f'{type(e).__name__}: {e}'[:500])
            print(f'D1 fit {fold}: band rows failed: {band_info["error"]}', flush=True)
    np.savez_compressed(out / f'fit{fold}_errs.npz', **{k: (v.astype(str) if k.startswith('run|') else v)
                                                          for k, v in errs.items()})
    with open(out / f'fit{fold}.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, ['dataset', 'model', 'horizon', 'metric', 'value', 'fold_fit'])
        w.writeheader()
        w.writerows(rows)
    (out / f'info_fit{fold}.json').write_text(json.dumps(dict(
        fold_fit=fold, runs_fit=fl[fold], runs_test=fl[other], synthetic=synthetic, quick=quick, load_errors=LOAD_ERRORS,
        seconds=time.time() - tic, tether_fr_median_n={r['run']: r['tether_fr_median_n'] for r in tr + te},
        bands=band_info),
        indent=1, default=str))
    print(f'D1 fit {fold} -> {other}: {time.time() - tic:.0f} s', flush=True)


# ------------------------------------------------------------------------------------------------ synthetic set
def synth(root, runs=SYNTH_RUNS, T=150.0, seed=0, dt=0.01):
    """Synthetic D1-schema runs (the archive's files and columns, as lab.data.d1_dfki reads them) from the 6-DOF card
    prior of ``spec()`` with perturbed damping, driven by random piecewise-constant PWM. For dry runs and tests only:
    no physics claim."""
    from bench import hydroid_rov as HR
    from hydroid.model import six as SX
    root = Path(root)
    sp = spec()
    g = np.random.default_rng(seed)
    card = SX.Card.prior(sp, dofs=SX.SUBMERGED)
    th = np.asarray(card.theta, float).copy()
    th[card.layout.sl['logD1']] += g.normal(0, 0.3, 6)
    card.theta = th
    sim = HR.CardSim(card, sp, dt=dt, nsub=1)
    for i, name in enumerate(runs):
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        n = int(T / sim.dt)
        tt = np.arange(n) * sim.dt
        seg = np.floor(tt / g.uniform(2.0, 4.0)).astype(int)
        levels = g.uniform(-0.35, 0.35, (seg.max() + 1, 6))
        levels[:, 4:] *= 0.3
        a = levels[seg]
        tau = sim.tau(sim.effective(a))
        Z = np.zeros((n, 12))
        Z[0, :3] = [g.uniform(-3, 3), g.uniform(-3, 3), 2.0]
        Z[0, 5] = g.uniform(-np.pi, np.pi)
        for k in range(n - 1):
            Z[k + 1] = sim.step(Z[k:k + 1], tau[k:k + 1])[0]
            Z[k + 1, 2] = np.clip(Z[k + 1, 2], 0.3, 6.0)
        _write_d1_files(d, tt + 100.0 * i, Z, a, g)


def _write_d1_files(d, t, Z, a, g):
    def w(name, cols, rows):
        with open(d / name, 'w') as f:
            f.write(','.join(cols) + '\n')
            np.savetxt(f, rows, delimiter=',', fmt='%.6f')
    k250 = np.arange(0, len(t), max(1, int(round(0.004 / (t[1] - t[0])))))
    k10 = np.arange(0, len(t), int(round(0.1 / (t[1] - t[0]))))
    k100 = np.arange(0, len(t), int(round(0.01 / (t[1] - t[0]))))
    pos_w = Z[:, :3] * np.array([1.0, -1.0, -1.0])                  # NED -> mocap world (z up)
    psi = Z[:, 5]
    hx = 0.15 * np.column_stack([np.cos(psi), -np.sin(psi), np.zeros_like(psi)])
    off = np.array([0.0, -0.1, 0.1])
    n250 = len(k250)
    w('pose.csv', ['time', 'x', 'y', 'z'], np.column_stack([t[k250], pos_w[k250] + g.normal(0, 5e-4, (n250, 3))]))
    q = np.zeros((n250, 13))
    q[:, 0] = t[k250]
    q[:, 4:7] = pos_w[k250] + hx[k250] + off
    q[:, 10:13] = pos_w[k250] - hx[k250] + off
    w('qtm_rov.csv', [f'c{j}' for j in range(13)], q)
    vel = np.gradient(Z[:, :3], t, axis=0) * np.array([1.0, -1.0, -1.0])
    w('velocity.csv', ['time', 'vx', 'vy', 'vz', 'wx', 'wy', 'wz'], np.column_stack([t[k250], vel[k250], Z[k250, 9:12]]))
    pwm = 1500.0 + 400.0 * a
    w('rc-out.csv', ['time'] + [f'ch{j + 1}' for j in range(6)], np.column_stack([t[k10], pwm[k10]]))
    w('rc-in.csv', ['time', 'port'] + [f'ch{j + 1}' for j in range(6)],
      np.column_stack([t[k10], np.zeros(len(k10)), pwm[k10]]))
    w('battery.csv', ['time', 'id', 'voltage'], np.column_stack([t[k10], np.zeros(len(k10)), 15.6 + 0 * t[k10]]))
    acc = np.tile([0.0, 0.0, -1.0], (len(k10), 1)) + g.normal(0, 0.01, (len(k10), 3))
    w('imu_scaled.csv', ['time', 'id', 'ax', 'ay', 'az', 'gx', 'gy', 'gz'],
      np.column_stack([t[k10], np.zeros(len(k10)), acc, Z[k10, 9:12]]))
    yaw_att = np.angle(np.exp(1j * (Z[k10, 5] + np.pi)))
    w('attitude.csv', ['time', 'roll', 'pitch', 'yaw', 'rr', 'pr', 'yr'],
      np.column_stack([t[k10], Z[k10, 3], Z[k10, 4], yaw_att, Z[k10, 9:12]]))
    w('pressure2.csv', ['time', 'id', 'press_abs'],
      np.column_stack([t[k10], np.zeros(len(k10)), 101325.0 + 1000.0 * 9.80665 * Z[k10, 2]]))
    w('tension.csv', ['time', 'f_h', 'f_v'], np.column_stack([t[k100], g.normal(2, 0.5, (len(k100), 2))]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--fold', choices=('A', 'B'), required=True)
    ap.add_argument('--synthetic', action='store_true')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--real-final', action='store_true', help='set by bench/final.py in the final set only')
    a = ap.parse_args(argv)
    job(a.run_dir, a.fold, a.synthetic, a.quick, a.real_final)


if __name__ == '__main__':
    main()
