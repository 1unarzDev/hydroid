"""Heading-measurement bias state in PEM (M-j): world catamaran sessions with an injected, slowly drifting heading
offset in the TRAINING log's odometry (yaw, and the body twist the EKF builds from it), as on the owner's boat
(11-28: +37...-21 deg; 11-24/25: ~-140 deg). The tool sees only the corrupted log; the held-out session is clean and
scored against world truth (bench.pem_world.score, 10 s displacement in the start heading frame).

Per seed: EE (warm start, also on the corrupted log), PEM with the bias state off / on; plus PEM on the clean log
(bias state on: the no-offset regression). Parameter error is scale-free (D/M, kf/M per DOF, the force scale is a flat
direction of motion data) against the clean-log PEM card of the same seed with the state OFF (the reference card
the old code would fit without the offset).

    .venv/bin/python -m bench.yaw_bias --seed 21 --offset 36 --drift 10 --out results/yaw_bias_21.json
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np


def corrupt(log, offset_deg, drift_deg, period_s=240.0):
    """Copy of ``log`` with odometry heading + b(t), b = offset + drift * sin(2 pi t / period); the body twist rotated
    as an EKF with that heading would build it (R(-b) nu)."""
    out = copy.deepcopy(log)
    od = out['odom']
    t = od.t
    b = np.radians(offset_deg + drift_deg * np.sin(2 * np.pi * (t - t[0]) / period_s))
    rpy = np.array(od['rpy'], float)
    rpy[:, 2] = np.arctan2(np.sin(rpy[:, 2] + b), np.cos(rpy[:, 2] + b))
    od.data['rpy'] = rpy
    if 'lin' in od.data:
        lin = np.array(od['lin'], float)
        u, v = lin[:, 0].copy(), lin[:, 1].copy()
        lin[:, 0] = np.cos(b) * u + np.sin(b) * v
        lin[:, 1] = -np.sin(b) * u + np.cos(b) * v
        od.data['lin'] = lin
    return out, b


def sf_params(card):
    L = card.layout
    th = np.asarray(card.theta, float)
    lm = th[L.sl['logM']]
    out = {}
    for k, d in enumerate(L.dofs):
        ax = 'XYZKMN'[d]
        out[f'D1/M_{ax}'] = float(th[L.sl['logD1']][k] - lm[k])
        out[f'D2/M_{ax}'] = float(th[L.sl['logD2']][k] - lm[k])
    # thrust per unit mass, surge and yaw directions: log kf - log M_X / M_N (mean over thrusters)
    kf = np.mean(th[L.sl['logkf']])
    for k, d in enumerate(L.dofs):
        out[f'kf/M_{"XYZKMN"[d]}'] = float(kf - lm[k])
    return out


def param_err(card, ref):
    a, b = sf_params(card), sf_params(ref)
    return {k: round(abs(a[k] - b[k]), 3) for k in a}, round(float(np.mean([abs(a[k] - b[k]) for k in a])), 3)


def main(argv=None):
    from bench import pem_speed as PS
    from bench import pem_world as PW
    from bench import boat_scoring as BS
    from bench.card_model import CardModel
    from hydroid.est import dataset as D, fit as F, pem as PEM
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=21)
    ap.add_argument('--offset', type=float, default=36.0)
    ap.add_argument('--drift', type=float, default=10.0)
    ap.add_argument('--ms', type=float, default=6.0)
    ap.add_argument('--iters', type=int, default=200)
    ap.add_argument('--runs', default='clean_off,clean_on,bias_off,bias_on')
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    S = PS.sessions(a.seed, 300, 180)
    sp = S['sp']
    seg = (3.0, 300 - 0.5)
    r_imu = np.array([-0.06, 0.10, -0.10])
    blog, b = corrupt(S['log'], a.offset, a.drift)
    ee_b = F.fit(D.build(blog), sp, actuator='thrusters')
    res = dict(seed=a.seed, offset_deg=a.offset, drift_deg=a.drift, injected_deg_range=[
        round(float(np.degrees(b.min())), 1), round(float(np.degrees(b.max())), 1)])
    cards = {}
    models = [BS.Physical(S['ph'], S['current'], 'ee_clean'), BS.Physical(ee_b.physical(), ee_b.current, 'ee_bias')]
    for run in a.runs.split(','):
        data, yb = run.split('_')
        log, ph = (S['log'], S['ph']) if data == 'clean' else (blog, ee_b.physical())
        t0 = time.time()
        f = PEM.fit(log, sp, [seg], pose_stream='odom', r_imu=r_imu, theta0=ph, maxiter=a.iters,
                    multistep=dict(h=a.ms), yaw_bias=(yb == 'on'))
        cards[run] = f.card
        models.append(CardModel(f.card, sp, f'pem_{run}'))
        res[f'{run}_wall_s'] = round(time.time() - t0, 1)
        res[f'{run}_info'] = dict(ok=f.card.info['ok'], warnings=f.card.info['warnings'],
                                  yaw_bias=f.card.info.get('yaw_bias'), nsub=f.card.info.get('nsub'))
        print(run, res[f'{run}_wall_s'], 's', f.card.info.get('yaw_bias'), flush=True)
    pos, yaw = PW.score(models, S['tlog'], S['ttr'], horizons=(10.0,))
    res['heldout_10s'] = {m: (round(pos[m][10.0], 3), round(yaw[m][10.0], 3)) for m in pos}
    if 'clean_off' in cards:
        for run, c in cards.items():
            res[f'{run}_param_err'] = param_err(c, cards['clean_off'])
    print(json.dumps(res, indent=1, default=float), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
