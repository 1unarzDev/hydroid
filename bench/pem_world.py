"""EE vs PEM on the world (independent truth: CRANE marine6 + realistic thrusters/sensors/team EKF).

Train and test sessions are separate world runs (different seeds: battery state, sensor biases, clocks, unit spread
is the same vehicle). The tool sees only the Log (team odometry, IMU, thruster commands); scoring uses world truth.

    python -m bench.pem_world --vehicle owner_cat --pool basin --train 300 --test 180 --iters 80
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from bench import boat_scoring as BS
from bench.card_model import CardModel
from hydroid.est import dataset as D, fit as F, pem as PEM
from hydroid.model import six as SX

OUT = Path('~/.cache/hydroid-runs/2026-12/world').expanduser()


def session(vehicle, pool_name, T, seed, amp=250, pos=None):
    from world import logs as WL, plant as WP, pool as WPO, vehicles as WV
    veh = WV.load(vehicle)
    pool = WPO.preset(pool_name)
    poly = np.asarray(pool.poly, float)
    c = poly.mean(axis=0)
    pl = WP.Plant(veh, pool, seed=seed, pos=pos or (float(c[0]), float(c[1]), 0.0))
    rng = np.random.default_rng(seed)
    dt, t, cmds = 0.02, 0.0, []
    pwm = np.full(veh.n_thr, 1500)
    while t < T:
        if rng.random() < dt / 3.0:
            pwm = (1500 + rng.uniform(-amp, amp, veh.n_thr) * (rng.random(veh.n_thr) < 0.7)).astype(int)
        pl.step(pwm, dt)
        cmds.append(dict(t=t, pwm=pwm.copy()))
        t += dt
    tr = pl.truth()
    hid = {}
    log = WL.make_log(tr, cmds, 'owner_boat', seed=seed, pool=pool, hidden=hid)
    return log, tr, veh


def truth_planar(tr):
    """(t, pose (x, y, yaw), nu (u, v, r)) of the world truth."""
    return tr['t'], np.column_stack([tr['pos'][:, 0], tr['pos'][:, 1], np.unwrap(tr['rpy'][:, 2])]), \
        tr['nu'][:, [0, 1, 5]]


def score(models, log, tr, horizons=(1.0, 3.0, 10.0), every=5.0):
    """Free-run windows every ``every`` s from the team-odometry estimate; error vs truth at each horizon."""
    tt, tp, tn = truth_planar(tr)
    od = log['odom']
    th = log['thrusters']
    rows = {m.name: {h: [] for h in horizons} for m in models}
    yaw = {m.name: {h: [] for h in horizons} for m in models}
    t0s = np.arange(od.t[0] + 5.0, od.t[-1] - max(horizons) - 1.0, every)
    for t0 in t0s:
        k = int(np.searchsorted(od.t, t0))
        pose0 = np.array([od['pos'][k, 0], od['pos'][k, 1], od['rpy'][k, 2]])
        nu0 = np.array([od['lin'][k, 0], od['lin'][k, 1], od['ang'][k, 2]])
        # the estimate's pose is in the EKF frame (drifted): score the DISPLACEMENT from t0 against truth's displacement
        kt = int(np.searchsorted(tt, od.t[k]))
        for m in models:
            t, pose, _ = m.run(th.t, th['a'], od.t[k], pose0, nu0, od.t[k] + max(horizons) + 0.05)
            for h in horizons:
                i = min(int(round(h / 0.02)), len(t) - 1)
                j = int(np.searchsorted(tt, od.t[k] + h))
                if j >= len(tt) or not np.all(np.isfinite(pose[i])):
                    continue
                dp_m = _rot(-pose0[2], pose[i, :2] - pose0[:2])
                dp_t = _rot(-tp[kt, 2], tp[j, :2] - tp[kt, :2])
                rows[m.name][h].append(float(np.hypot(*(dp_m - dp_t))))
                yaw[m.name][h].append(float(abs(BS.wrap((pose[i, 2] - pose0[2]) - (tp[j, 2] - tp[kt, 2])))))
    return {m: {h: (float(np.mean(v)) if v else np.nan) for h, v in d.items()} for m, d in rows.items()}, \
        {m: {h: (float(np.mean(v)) if v else np.nan) for h, v in d.items()} for m, d in yaw.items()}


def _rot(a, v):
    c, s = np.cos(a), np.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--vehicle', default='owner_cat')
    ap.add_argument('--pool', default='basin')
    ap.add_argument('--train', type=float, default=300)
    ap.add_argument('--test', type=float, default=180)
    ap.add_argument('--iters', type=int, default=80)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--pose', default='odom', help="pose stream the PEM fits: odom (team EKF) or optical")
    ap.add_argument('--qb', type=float, default=None, help='disturbance random-walk intensity (accel/sqrt(s)); prior sd 0.3 when set')
    ap.add_argument('--no-imu', action='store_true')
    ap.add_argument('--no-acc', action='store_true', help='gyro only')
    ap.add_argument('--ms', type=float, default=None, help='multi-step free-run horizon (s) for the dynamics')
    ap.add_argument('--ms-b', default='zero')
    ap.add_argument('--no-xterms', action='store_true', help='card without the speed-dependent sway-yaw terms')
    ap.add_argument('--qnu', type=float, default=None, help='velocity process-noise intensity; prior sd 0.3 when set')
    a = ap.parse_args(argv)
    from lab.data import owner_boat as OB
    sp = OB.spec(10101)
    t0 = time.time()
    log, tr, veh = session(a.vehicle, a.pool, a.train, a.seed)
    tlog, ttr, _ = session(a.vehicle, a.pool, a.test, a.seed + 100)
    print(f'world sessions {time.time() - t0:.1f} s')
    t0 = time.time()
    ee = F.fit(D.build(log), sp, actuator='thrusters')
    ph = ee.physical()
    print(f'EE fit {time.time() - t0:.1f} s; delay {ee.delay:.3f} M {np.diag(ph.M).round(2)}')
    t0 = time.time()
    r_imu = np.array([-0.06, 0.10, -0.10])          # nominal IMU mount from the description (configs.csv, FRD)
    fp = PEM.fit(log, sp, [(3.0, a.train - 0.5)], pose_stream=a.pose, r_imu=r_imu, theta0=ph, maxiter=a.iters,
                 use_imu=not a.no_imu, q_b=a.qb, use_acc=not a.no_acc, q_nu=a.qnu,
                 multistep=None if a.ms is None else dict(h=a.ms, b=a.ms_b), card_kw=dict(speed_terms=not a.no_xterms))
    print(f'PEM fit {fp.seconds:.1f} s, {fp.iters} iters, {fp.message}')
    card_ee = SX.Card(fp.card.layout, PEM.warm_from_physical(fp.card.layout, ph))
    models = [BS.Zero(), BS.ConstVel(), BS.Physical(ph, ee.current, 'ee'), CardModel(card_ee, sp, 'ee_card'),
              CardModel(fp.card, sp, 'pem')]
    pos, yaw = score(models, tlog, ttr)
    for m in pos:
        print(f'  {m:10s} pos ' + ' '.join(f'{h:>4}s {v:.3f}' for h, v in pos[m].items())
              + ' | yaw ' + ' '.join(f'{v:.3f}' for v in yaw[m].values()))
    summ = fp.card.summary()
    print(json.dumps({k: [round(x, 4) for x in v] for k, v in summ.items()}))
    print('truth: mass', veh.mass, 'added diag', np.round(np.diag(np.array(veh.added_mass))[[0, 1, 5]], 2))
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f'{a.vehicle}_{a.seed}_{a.pose}_qb{a.qb}_imu{int(not a.no_imu)}_acc{int(not a.no_acc)}_qnu{a.qnu}_ms{a.ms}{a.ms_b}_xt{int(not a.no_xterms)}'
    (OUT / f'pem_world_{tag}.json').write_text(json.dumps(dict(pos=pos, yaw=yaw, args=vars(a), card=summ)))
    import pickle
    with open(OUT / f'pem_world_{tag}.pkl', 'wb') as fh:
        pickle.dump(dict(card=fp.card, theta=fp.card.theta, cov=fp.card.cov, names=fp.card.layout.names, ph=ph,
                         current=ee.current, args=vars(a)), fh)


if __name__ == '__main__':
    main()
