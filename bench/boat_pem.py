"""Owner-boat held-out check of the prediction-error fit (hydroid.est.pem, multi-step) next to the product EE fit.

Per configuration: fit on the fit session's OPEN-LOOP trials (surgesway, yaw, turns; closed-loop dock data biased
the EE fit, BENCHMARKS), predict the held-out session with the same configuration (bench.boat_heldout split and
scorer: free runs from the truth pose + ODL velocity at the 'cmd' anchor, errors vs TRUTH at 1/3/10 s). The tool sees
ODL odometry, IMU (gyro z, acc x/y) and PWMA only; TRUTH is scorer-only.

    .venv/bin/python -m bench.boat_pem [--configs 10101 10102] [--ms 6] [--refit]

Models scored: 'pem' (multi-step card), 'ee_ol' (product EE fit on the same open-loop trials: the warm start),
'fit_cfg' (the cached product fit of bench.boat_heldout on all trials of that session), zero, const_vel.
Fits and per-trial rows stay under ~/.cache/hydroid-runs/2026-12/boat/ (derived from the owner's telemetry).
"""
from __future__ import annotations

import argparse
import json
import pickle
import time

import numpy as np

from bench import boat_heldout as BH, boat_scoring as S
from bench.card_model import CardModel
from hydroid.est import dataset as D, fit as F, pem as PEM
from lab.data import owner_boat as B

OPEN_LOOP = ('surgesway', 'yaw', 'turns')


def fit_config(session, ms=6.0, iters=200, verbose=False, xterms=True):
    t0 = time.time()
    logs = [B.load_trial(session, r).log for r in B.trials(session, OPEN_LOOP)]
    logs = [g for g in logs if 'odom' in g and g['odom'].t.size > 50]
    log = B.concat(logs, meta=dict(sessions=[session]))
    cfg = int(logs[0].meta['config_id'])
    sp = B.spec(cfg)
    ee = F.fit(D.build(log), sp, actuator='thrusters')
    ph = ee.physical()
    segs = [(s['t0'] + 0.5, s['t1'] - 0.5) for s in log.meta['segments'] if s['t1'] - s['t0'] > 4.0]
    r_imu = np.asarray(logs[0].meta.get('imu_pos_frd', np.zeros(3)), float)
    fp = PEM.fit(log, sp, segs, pose_stream='odom', r_imu=r_imu, theta0=ph, maxiter=iters,
                 multistep=None if ms is None else dict(h=ms), verbose=verbose, card_kw=dict(speed_terms=xterms))
    out = dict(session=session, config=cfg, n_trials=len(logs), seconds_data=float(sum(b - a for a, b in segs)),
               ee=ee, card=fp.card, pem_s=fp.seconds, total_s=time.time() - t0, message=fp.message, ms=ms)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--configs', type=int, nargs='*', default=None)
    ap.add_argument('--ms', type=float, default=6.0)
    ap.add_argument('--iters', type=int, default=200)
    ap.add_argument('--refit', action='store_true')
    ap.add_argument('--no-xterms', action='store_true')
    a = ap.parse_args(argv)
    BH.CACHE.mkdir(parents=True, exist_ok=True)
    sess = B.sessions()
    fitres = BH.fits(False)
    rows = []
    for fs, ts in zip(BH.FIT_SESSIONS, BH.TEST_SESSIONS):
        cfg = int(sess[fs]['config_id'])
        if a.configs and cfg not in a.configs:
            continue
        assert int(sess[ts]['config_id']) == cfg
        tag = f'ms{a.ms}_xt{int(not a.no_xterms)}'
        path = BH.CACHE / f'pem_cfg{cfg}_{tag}.pkl'
        if a.refit or not path.exists():
            r = fit_config(fs, ms=a.ms, iters=a.iters, xterms=not a.no_xterms)
            with open(path, 'wb') as fh:
                pickle.dump(r, fh)
        with open(path, 'rb') as fh:
            r = pickle.load(fh)
        print(f'cfg {cfg}: {r["n_trials"]} open-loop trials, {r["seconds_data"]:.0f} s, PEM {r["pem_s"]:.0f} s, '
              f'{r["message"][:40]}', flush=True)
        sp = B.spec(cfg)
        fc = fitres[f'cfg{cfg}']['fit']
        models = [CardModel(r['card'], sp, 'pem'), S.Physical(r['ee'].physical(), r['ee'].current, 'ee_ol'),
                  S.Physical(fc.physical(), fc.current, 'fit_cfg'), S.Zero(), S.ConstVel()]
        for row in B.trials(ts, BH.PORTIONS):
            tr = B.load_trial(ts, row)
            if 'odom' not in tr.log or tr.log['odom'].t.size < 10:
                continue
            for x in S.score_trial(models, tr.log, tr.truth):
                x.update(session=ts, trial_id=row['trial_id'], portion=tr.info['portion'])
                rows.append(x)
    names = ['pem', 'ee_ol', 'fit_cfg', 'zero', 'const_vel']
    summ = BH.aggregate(rows, names)
    BH.write_csv(BH.CACHE / f'pem_per_trial_{tag}.csv', rows,
                 ['session', 'trial_id', 'portion', 'anchor', 'model', 'horizon', *S.METRICS])
    out = {}
    for o in summ:
        if o['metric'] in ('pos_err_m@cmd', 'yaw_err_rad@cmd') and o['portion'] in ('all', 'dock', 'surgesway',
                                                                                      'yaw', 'turns'):
            out.setdefault(f"{o['session']}|{o['portion']}|{o['metric']}", {}).setdefault(o['model'], {})[
                o['horizon']] = round(o['value'], 3)
    for k in sorted(out):
        if k.split('|')[1] == 'all' or k.startswith('ALL'):
            print(k, json.dumps(out[k]))
    (BH.CACHE / f'pem_summary_{tag}.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
