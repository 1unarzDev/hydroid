"""IMU mount tilt from rest gravity (M-k): world owner catamaran sessions WITH idle stretches (the boat drifts with
no command, as between manoeuvres on the Nov bags), the IMU mounted tilted (world/logs OWNER_IMU_TILT, roll -6.4 /
pitch -6.1 deg, unknown to the stack).

    .venv/bin/python -m bench.imu_tilt check --seeds 21 22 23 24 25        # tilt recovery + heading-bias gate inputs
    .venv/bin/python -m bench.imu_tilt fit --seed 21 --out results/mk/imu_tilt_21.json   # PEM fits (box: world data)

check: per seed, the rest-gravity tilt vs the world's, and the kinematic heading-bias gate (pooled coherence, median
|b| of the coherent chunks) on the clean and on a heading-corrupted copy (36 deg + 10 deg drift, bench.yaw_bias),
with the IMU levelled by the measured tilt and without (imu_level=None).
fit: PEM on the clean and the corrupted training log with the default (auto) heading-bias decision and forced off /
on, tilt corrected (auto) and not (none); held-out 10 s from the odometry estimate vs world truth (bench.pem_world.score).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

OFFSET, DRIFT = 36.0, 10.0


def session_rest(seed, T, rest_p=0.35, amp=250, suite_kw=None, odom_2d=True):
    """bench.pem_world.session with idle holds: at each command change, with probability ``rest_p`` the thrusters go
    to neutral for 3-8 s (otherwise random PWM held ~3 s, as there). ``odom_2d``: the logged odometry reports roll =
    pitch = 0 (and no roll/pitch rate), as the boat's 2-D EKF output does; the world EKF logs its own roll/pitch, which
    carry the IMU tilt (its attitude is levelled with the same tilted accelerometer) and so would hide it."""
    from world import logs as WL, plant as WP, pool as WPO, vehicles as WV
    veh = WV.load('owner_cat')
    pool = WPO.preset('basin')
    c = np.asarray(pool.poly, float).mean(axis=0)
    pl = WP.Plant(veh, pool, seed=seed, pos=(float(c[0]), float(c[1]), 0.0))
    rng = np.random.default_rng(seed)
    dt, t, cmds = 0.02, 0.0, []
    pwm = np.full(veh.n_thr, 1500)
    until = 0.0
    while t < T:
        if t >= until and rng.random() < dt / 3.0:
            if rng.random() < rest_p:
                pwm = np.full(veh.n_thr, 1500)
                until = t + rng.uniform(3.0, 8.0)
            else:
                pwm = (1500 + rng.uniform(-amp, amp, veh.n_thr) * (rng.random(veh.n_thr) < 0.7)).astype(int)
        pl.step(pwm, dt)
        cmds.append(dict(t=t, pwm=pwm.copy()))
        t += dt
    tr = pl.truth()
    log = WL.make_log(tr, cmds, WL.suite('owner_boat', **(suite_kw or {})), seed=seed, pool=pool, hidden={})
    if odom_2d:
        od = log['odom']
        rpy = np.array(od['rpy'], float)
        rpy[:, :2] = 0.0
        od.data['rpy'] = rpy
        if 'ang' in od.data:
            ang = np.array(od['ang'], float)
            ang[:, :2] = 0.0
            od.data['ang'] = ang
    return log, tr


def gate(log, sp, imu_level):
    from hydroid.est import pem as PEM
    from hydroid.model import six as SX
    g = PEM.build_grid(log, sp, [(3.0, log['odom'].t[-1] - 0.5)], dofs=SX.SURFACE, pose_stream='odom',
                       imu_level=imu_level)
    r = PEM.kinematic_yaw_bias(g.y['pose'], g.m['pose'], g.y['acc'], g.m['acc'], g.valid, 0.02, SX.SURFACE,
                               g.t.shape[0], min_coh=0.0)
    coh = r[2] >= PEM.YAW_BIAS_KIN_COH
    med = float(np.degrees(np.median(np.abs(r[0][coh])))) if coh.any() else float('nan')
    on = bool(r[3] >= PEM.YAW_BIAS_KIN_COH and coh.any() and med >= np.degrees(PEM.YAW_BIAS_MIN))
    return dict(coh=round(float(r[3]), 3), b_session_deg=round(float(np.degrees(r[1])), 1), med_abs_b_deg=round(med, 1),
                default_on=on)


def check(seeds, T=300.0):
    from bench.yaw_bias import corrupt
    from hydroid.check import kinematic as K
    from lab.data import owner_boat as OB
    from world import logs as WL
    sp = OB.spec(10101)
    rows = []
    for s in seeds:
        log, _ = session_rest(s, T)
        tl = K.imu_tilt(log, pose='odom')                 # what the fit levels with (2-D odometry: the full tilt)
        blog, _ = corrupt(log, OFFSET, DRIFT)
        row = dict(seed=s, truth_deg=np.round(np.degrees(WL.OWNER_IMU_TILT), 2).tolist(),
                   est_deg=None if tl is None else [round(np.degrees(tl['roll']), 2), round(np.degrees(tl['pitch']), 2)],
                   n_spans=0 if tl is None else tl['n_spans'], words=K.tilt_words(tl))
        for name, lg in (('clean', log), ('bias', blog)):
            for lv in ('auto', None):
                row[f'{name}_{lv or "none"}'] = gate(lg, sp, lv)
        print(json.dumps(row), flush=True)
        rows.append(row)
    return rows


def fit(seed, out, T=300.0, Ttest=180.0, iters=200, ms=6.0,
        runs='clean_auto_auto,bias_auto_auto,bias_on_auto,bias_off_auto,clean_auto_none,bias_on_none'):
    """runs: data_yawbias_imulevel (yawbias auto/on/off; imulevel auto/none)."""
    from bench import boat_scoring as BS
    from bench import pem_world as PW
    from bench.card_model import CardModel
    from bench.yaw_bias import corrupt
    from hydroid.est import dataset as D, fit as F, pem as PEM
    from lab.data import owner_boat as OB
    sp = OB.spec(10101)
    log, _ = session_rest(seed, T)
    tlog, ttr = session_rest(seed + 100, Ttest, rest_p=0.0)
    blog, _ = corrupt(log, OFFSET, DRIFT)
    r_imu = np.array([-0.06, 0.10, -0.10])
    res = dict(seed=seed, offset_deg=OFFSET, drift_deg=DRIFT)
    ee = {}
    models = []
    for run in runs.split(','):
        data, yb, lv = run.split('_')
        lg = log if data == 'clean' else blog
        if data not in ee:
            ee[data] = F.fit(D.build(lg), sp, actuator='thrusters')
            models.append(BS.Physical(ee[data].physical(), ee[data].current, f'ee_{data}'))
        t0 = time.time()
        f = PEM.fit(lg, sp, [(3.0, T - 0.5)], pose_stream='odom', r_imu=r_imu, theta0=ee[data].physical(),
                    maxiter=iters, multistep=dict(h=ms), yaw_bias=dict(auto=None, on=True, off=False)[yb],
                    imu_level=None if lv == 'none' else 'auto')
        models.append(CardModel(f.card, sp, f'pem_{run}'))
        res[f'{run}_wall_s'] = round(time.time() - t0, 1)
        res[f'{run}_info'] = {k: f.card.info.get(k) for k in ('ok', 'warnings', 'yaw_bias', 'imu_tilt', 'nsub')}
        print(run, res[f'{run}_wall_s'], 's', res[f'{run}_info'], flush=True)
    pos, yaw = PW.score(models, tlog, ttr, horizons=(10.0,))
    res['heldout_10s'] = {m: (round(pos[m][10.0], 3), round(yaw[m][10.0], 3)) for m in pos}
    print(json.dumps(res, indent=1, default=float), flush=True)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, indent=1, default=float))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=('check', 'fit'))
    ap.add_argument('--seeds', type=int, nargs='+', default=[21, 22, 23, 24, 25])
    ap.add_argument('--seed', type=int, default=21)
    ap.add_argument('--runs', default=None)
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    if a.mode == 'check':
        rows = check(a.seeds)
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(rows, indent=1, default=float))
    else:
        fit(a.seed, a.out, **({'runs': a.runs} if a.runs else {}))


if __name__ == '__main__':
    main()
