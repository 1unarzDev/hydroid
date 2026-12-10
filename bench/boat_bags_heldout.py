"""Held-out check on the owner's November boat bags (lab.data.boat_bags): fit on 11-24/25/27, predict 11-28.

Manual driving through watch mode with fast turns and sustained spins (|r| up to 1.4 rad/s), plus one nav2 autonomy
run. Split by time (day). The tool sees /odom/local (team EKF), IMU and per-thruster PWM only. Scorer reference: the
GNSS-fused /odom/global, which the tool never sees. Free runs of 10 s from anchors every 4 s inside driven windows:
pose from the reference at t0, u/v from the EKF twist at t0, r from the gyro at t0 (what the vehicle knows), then
commands alone. Anchors are labelled by the largest |gyro r| in [t0, t0 + 10]: spin > 0.8, turn 0.3-0.8, straight.

    .venv/bin/python -m bench.boat_bags_heldout prep          # local: read bags -> clipped logs (cache dir)
    .venv/bin/python -m bench.boat_bags_heldout fit [--ms 6] [--iters 200] [--no-xterms]
    .venv/bin/python -m bench.boat_bags_heldout score
    --move 155553 160646 --name bb_cov   (fit also on the earlier 11-28 bags; predict the later ones)

Fit set: bags whose EKF publishes a twist (EE needs it; PEM gets the same bags). 004437-watch lies inside
004419-watch and is skipped. Everything derived from telemetry stays under the cache dir (never committed); the
aggregate table goes to results/boat_bags_heldout.csv.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np

from bench import boat_scoring as S
from bench.card_model import CardModel
from hydroid.log import Log, Stream

CACHE = Path(os.environ.get('HYDROID_RUNS', '~/.cache/hydroid-runs/2026-12')).expanduser() / 'boat_bags'
MOVE = ()      # test-day bags moved into the fit set (still split by time: earlier bags fit, later bags test)
FIT_DAYS = ('2026-11-24', '2026-11-25', '2026-11-27')
TEST_DAYS = ('2026-11-28',)
SKIP = {'004437-watch', '184031-hwcheck'}
CONFIG = 10104
H = 10.0
EVERY = 4.0
HORIZONS = (1.0, 3.0, 10.0)
NAMES = ('pem', 'ee', 'zero', 'const_vel')


def regime(rmax):
    return 'spin' if rmax > 0.8 else 'turn' if rmax > 0.3 else 'straight'


# ------------------------------------------------------------------------------------------------ prep (local)
def prep():
    from lab.data import boat_bags as BB
    CACHE.mkdir(parents=True, exist_ok=True)
    parts, src, info, covered = [], [], [], []
    for d, p, dur, tops in BB.bags():
        if p.name in SKIP or d not in FIT_DAYS + TEST_DAYS:
            continue
        fit_bag = d in FIT_DAYS or p.name in MOVE
        g = BB.load(p, CONFIG, tops)
        tw = BB.has_twist(g)
        win = BB.drop_covered(BB.windows(g), covered)     # overlapping recordings enter once
        info.append(dict(day=d, bag=p.name, span_s=float(g['odom'].t[-1] - g['odom'].t[0]), twist=tw,
                         windows=len(win), driven_s=float(sum(b - a for a, b in win))))
        print(info[-1], flush=True)
        if fit_bag:
            if tw:
                for a, b in win:
                    parts.append(BB.clip(g, a, b))
                    src.append((p.name, a, b))
        else:
            ref = BB.reference(p, CONFIG)['odom']
            keep = Log(dict(g.meta, bag=p.name, day=d, windows=win), {})
            for n in ('odom', 'imu', 'thrusters', 'battery'):
                if n in g:
                    keep.streams[n] = g[n]
            keep.streams['ref'] = Stream(ref.t, dict(pos=ref['pos'], rpy=ref['rpy']))
            keep.save(CACHE / f'test_{p.name}.npz')
        del g
    from lab.data import owner_boat as OB
    fl = OB.concat(parts, meta=dict(bags=sorted({s[0] for s in src})))
    fl.save(CACHE / 'fit.npz')
    (CACHE / 'prep.json').write_text(json.dumps(dict(bags=info, fit_windows=src), indent=1))


# ------------------------------------------------------------------------------------------------ fit
def spec():
    from lab.data import boat_bags as BB
    return BB.spec(CONFIG)


def fit(ms=6.0, iters=200, xterms=True, verbose=True):
    from hydroid.est import dataset as D, fit as F, pem as PEM
    log = Log.load(CACHE / 'fit.npz')
    sp = spec()
    t0 = time.time()
    ee = F.fit(D.build(log), sp, actuator='thrusters')
    ee_s = time.time() - t0
    segs = [(s['t0'] + 0.5, s['t1'] - 0.5) for s in log.meta['segments'] if s['t1'] - s['t0'] > 4.0]
    fp = PEM.fit(log, sp, segs, pose_stream='odom', r_imu=np.zeros(3), theta0=ee.physical(), maxiter=iters,
                 multistep=None if ms is None else dict(h=ms), verbose=verbose, card_kw=dict(speed_terms=xterms))
    out = dict(ee=ee, card=fp.card, ee_s=ee_s, pem_s=fp.seconds, message=fp.message, ms=ms, xterms=xterms,
               seconds_data=float(sum(b - a for a, b in segs)), n_segments=len(segs))
    tag = f'ms{ms}_xt{int(xterms)}'
    with open(CACHE / f'fit_{tag}.pkl', 'wb') as fh:
        pickle.dump(out, fh)
    print(f'fit {tag}: {len(segs)} windows, {out["seconds_data"]:.0f} s; EE {ee_s:.0f} s; PEM {fp.seconds:.0f} s '
          f'{fp.message[:50]}', flush=True)
    return out


# ------------------------------------------------------------------------------------------------ score
def score_bag(models, g):
    th, od, im, ref = g['thrusters'], g['odom'], g['imu'], g['ref']
    truth = Stream(ref.t, dict(valid=np.all(np.isfinite(ref['pos'][:, :2]), axis=1), pos=ref['pos'][:, :2],
                               yaw=ref['rpy'][:, 2]))
    r_gyro = im['gyro'][:, 2]
    odom_nu = np.column_stack([od['lin'][:, 0], od['lin'][:, 1], np.interp(od.t, im.t, r_gyro)])
    rows = []
    for a, b in g.meta['windows']:
        t = a + 1.0
        while t + H <= b:
            k = int(np.clip(np.searchsorted(truth.t, t), 0, len(truth.t) - 1))
            t0 = float(truth.t[k])
            pose0 = np.array([truth['pos'][k, 0], truth['pos'][k, 1], truth['yaw'][k]])
            j = max(0, int(np.searchsorted(im.t, t0, side='right')) - 1)
            nu0 = np.array([np.interp(t0, od.t, od['lin'][:, 0]), np.interp(t0, od.t, od['lin'][:, 1]), r_gyro[j]])
            sel = (im.t >= t0) & (im.t <= t0 + H)
            rmax = float(np.abs(r_gyro[sel]).max()) if sel.any() else 0.0
            for m in models:
                tt, pose, nu = m.run(th.t, th['a'], t0, pose0, nu0, t0 + H + 0.25)
                for h, e in S.errors(tt, pose, nu, t0, truth, od.t, odom_nu, HORIZONS).items():
                    rows.append(dict(bag=g.meta['bag'], t0=t0, regime=regime(rmax), rmax=rmax, model=m.name,
                                     horizon=h, **e))
            t += EVERY
    return rows


def score(tag):
    with open(CACHE / f'fit_{tag}.pkl', 'rb') as fh:
        r = pickle.load(fh)
    sp = spec()
    models = [CardModel(r['card'], sp, 'pem'), S.Physical(r['ee'].physical(), r['ee'].current, 'ee'), S.Zero(),
              S.ConstVel()]
    rows = []
    for f in sorted(CACHE.glob('test_*.npz')):
        g = Log.load(f)
        g.meta['windows'] = [tuple(w) for w in g.meta['windows']]
        rr = score_bag(models, g)
        print(f'{g.meta["bag"]}: {len(rr) // (len(models) * len(HORIZONS))} anchors', flush=True)
        rows += rr
    import csv
    keys = ['bag', 't0', 'regime', 'rmax', 'model', 'horizon', *S.METRICS]
    with open(CACHE / f'per_anchor_{tag}.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)
    agg = aggregate(rows)
    Path('results').mkdir(exist_ok=True)
    with open(f'results/{CACHE.name}_heldout_{tag}.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(agg[0]))
        w.writeheader()
        w.writerows(agg)
    for a in agg:
        if a['horizon'] == H or a['horizon'] == 3.0:
            print(a, flush=True)
    return agg


def aggregate(rows):
    out = []
    groups = {}
    for x in rows:
        for reg in ('all', x['regime']):
            groups.setdefault((reg, x['model'], x['horizon']), []).append(x)
    for (reg, m, h), xs in sorted(groups.items()):
        pe = np.array([x['pos_err_m'] for x in xs], float)
        ye = np.array([x['yaw_err_rad'] for x in xs], float)
        re = np.array([x['r_err_radps'] for x in xs], float)
        out.append(dict(regime=reg, model=m, horizon=h, n=int(np.isfinite(pe).sum()),
                        pos_med_m=round(float(np.nanmedian(pe)), 3), pos_mean_m=round(float(np.nanmean(pe)), 3),
                        yaw_med_rad=round(float(np.nanmedian(ye)), 3), r_med_radps=round(float(np.nanmedian(re)), 3)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('prep', 'fit', 'score', 'all'))
    ap.add_argument('--ms', type=float, default=6.0)
    ap.add_argument('--iters', type=int, default=200)
    ap.add_argument('--no-xterms', action='store_true')
    ap.add_argument('--move', nargs='*', default=(), help='test-day bags to fit on (earlier ones only)')
    ap.add_argument('--name', default='boat_bags', help='cache subdirectory (one per split)')
    ap.add_argument('--fit-days', nargs='*', default=None)
    ap.add_argument('--test-days', nargs='*', default=None)
    a = ap.parse_args(argv)
    global CACHE, MOVE, FIT_DAYS, TEST_DAYS
    if a.fit_days is not None:
        FIT_DAYS = tuple(a.fit_days)
    if a.test_days is not None:
        TEST_DAYS = tuple(a.test_days)
    CACHE = CACHE.parent / a.name
    MOVE = tuple(a.move)
    tag = f'ms{a.ms}_xt{int(not a.no_xterms)}'
    if a.stage == 'prep':
        prep()
    if a.stage in ('fit', 'all'):
        fit(a.ms, a.iters, not a.no_xterms)
    if a.stage in ('score', 'all'):
        score(tag)


if __name__ == '__main__':
    main()
