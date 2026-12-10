"""Are the fitted card's uncertainty bands honest? Coverage of predicted position bands on held-out free runs, raw and
with the conformal scale of hydroid.est.bands (SYSTEM 3.4; LESSONS: the old catamaran fit covered 1-19 %).

Band at horizon h = the posterior ensemble's q-radius (48 draws of the dynamics coordinates of card.cov) around the
ensemble mean, times a per-horizon split-conformal scale. Nominal q = 0.90. Frames:
  ref   start pose and reference positions from the scorer's reference (boat: GNSS-fused /odom/global; world: truth)
  own   start pose and reference positions from the vehicle's own odometry (what the product can calibrate on)
  own>ref  scale calibrated in the own frame (product), coverage scored against the reference

    .venv/bin/python -m bench.band_coverage same --name bb_28      # first half by time calibrates, second half tests
    .venv/bin/python -m bench.band_coverage transfer               # cards bb_27/bb_28, days 11-27 <-> 11-28
    .venv/bin/python -m bench.band_coverage world --seeds 21 22 23 24 25

Boat bags: the owner's November data, local only (caches under ~/.cache/hydroid-runs/2026-12, never committed).
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import pickle
from pathlib import Path

import numpy as np

from hydroid.est import bands as B
from hydroid.log import Log, Stream

RUNS = Path('~/.cache/hydroid-runs/2026-12').expanduser()
OUT = RUNS / 'bands'
HS = B.HORIZONS
Q = B.Q


def _bag_logs(name):
    out = []
    for f in sorted((RUNS / name).glob('test_*.npz')):
        g = Log.load(f)
        g.meta['windows'] = [tuple(w) for w in g.meta['windows']]
        out.append(g)
    return out


def _card(name):
    return pickle.load(open(RUNS / name / 'fit_ms6.0_xt1.pkl', 'rb'))['card']


def rows_for(card, sp, logs, frame, tag, samples=B.SAMPLES, every=B.EVERY, disturbance=0.0):
    """Score rows of ``card`` on ``logs`` (cached by tag): frame 'ref' or 'own'."""
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f'rows_{tag}_{frame}{"_dist%g" % disturbance if disturbance else ""}.pkl'
    if f.exists():
        return pickle.loads(f.read_bytes())
    rows = []
    for g in logs:
        rr = B.scores(card, sp, g, g.meta['windows'], HS, Q, samples, every, pose_stream='odom',
                      ref_stream='ref' if frame == 'ref' else None, disturbance=disturbance)
        for r in rr:
            r['bag'] = g.meta.get('bag', '')
        rows += rr
        print(f'  {tag} {frame} {g.meta.get("bag", "")}: {len(rr) // len(HS)} anchors', flush=True)
    f.write_bytes(pickle.dumps(rows))
    return rows


def split_time(rows):
    x = sorted(rows, key=lambda r: (r['t0'], r['horizon']))
    t0s = sorted({r['t0'] for r in x})
    cut = t0s[len(t0s) // 2]
    return [r for r in x if r['t0'] < cut], [r for r in x if r['t0'] >= cut]


def evaluate(cal, test, kinds=('ratio', 'abs')):
    """Raw coverage of the test rows and conformal coverage with scales from the calibration rows."""
    out = dict(n_cal={h: sum(r['horizon'] == h for r in cal) for h in HS},
               n_test={h: sum(r['horizon'] == h for r in test) for h in HS},
               raw=B.coverage(test, {h: 1.0 for h in HS}))
    for k in kinds:
        sc = B.scale_from(cal, HS, Q, k)
        out[f'scale_{k}'] = sc
        out[f'cov_{k}'] = B.coverage(test, sc, k)
    out['median_r_q'] = {h: float(np.median([r['r_q'] for r in test if r['horizon'] == h])) for h in HS}
    out['median_dist'] = {h: float(np.median([r['dist'] for r in test if r['horizon'] == h])) for h in HS}
    return out


def _fmt(d):
    return ' / '.join(f'{d.get(h, np.nan):.2f}' for h in HS)


def table_row(label, ev):
    return dict(case=label, n_cal=_fmt(ev['n_cal']).replace('.00', ''), n_test=_fmt(ev['n_test']).replace('.00', ''),
                raw=_fmt(ev['raw']), scale_ratio=_fmt(ev['scale_ratio']), cov_ratio=_fmt(ev['cov_ratio']),
                scale_abs_m=_fmt(ev['scale_abs']), cov_abs=_fmt(ev['cov_abs']))


def same(name):
    from bench import boat_bags_heldout as BB
    card, sp = _card(name), BB.spec()
    out = []
    for frame in ('ref', 'own'):
        rows = rows_for(card, sp, _bag_logs(name), frame, name)
        cal, test = split_time(rows)
        out.append(table_row(f'{name} {frame}: first half -> second half', evaluate(cal, test)))
    return out


def transfer(disturbance=0.0):
    """Cards fit on 11-24/25 (bb_27) and on early 11-28 (bb_28); held-out days 11-27 (bb_27 test bag) and late
    11-28 (bb_28 test bags). Both days are held out for both cards."""
    from bench import boat_bags_heldout as BB
    sp = BB.spec()
    days = {'11-27': _bag_logs('bb_27'), '11-28': _bag_logs('bb_28')}
    out = []
    for cname in ('bb_28', 'bb_27'):
        card = _card(cname)
        R = {(d, fr): rows_for(card, sp, logs, fr, f'{cname}_on_{d}', disturbance=disturbance)
             for d, logs in days.items() for fr in ('ref', 'own')}
        for fr in ('ref', 'own'):
            for d in days:
                cal, test = split_time(R[(d, fr)])
                out.append(table_row(f'card {cname} {fr}: {d} first half -> {d} second half', evaluate(cal, test)))
            for a, b in (('11-27', '11-28'), ('11-28', '11-27')):
                out.append(table_row(f'card {cname} {fr}: {a} -> {b}', evaluate(R[(a, fr)], R[(b, fr)])))
        # the product path: scale from the vehicle's own odometry, coverage against the GNSS reference
        for a, b in (('11-27', '11-28'), ('11-28', '11-27')):
            ev = evaluate(R[(a, 'own')], R[(b, 'ref')])
            out.append(table_row(f'card {cname} own>ref: {a} -> {b}', ev))
        for d in days:
            cal, _ = split_time(R[(d, 'own')])
            _, test = split_time(R[(d, 'ref')])
            out.append(table_row(f'card {cname} own>ref: {d} first half -> {d} second half', evaluate(cal, test)))
    return out


# ------------------------------------------------------------------------------------------------ world
def _truth_stream(tr):
    t = np.asarray(tr['t'], float)
    if 'rpy' in tr:
        rpy = np.asarray(tr['rpy'], float)
    else:                                                # quaternion (w, x, y, z) -> roll, pitch, yaw
        w, x, y, z = (np.asarray(tr['q'], float)[:, i] for i in range(4))
        rpy = np.column_stack([np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
                               np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)),
                               np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))])
    return Stream(t, dict(pos=np.asarray(tr['pos'], float), rpy=rpy))


def world(seeds, fit_end=225.0, every=2.0, iters=200):
    """World catamaran (pem_speed sessions): PEM card fit on [3, fit_end] s of the train session (cold, EE warm
    start); the product's calibration on the held-back [fit_end, 299.5] s of the SAME log (own odometry); coverage on
    the held-out session (seed + 100) against world truth (start pose from truth) and in its own odometry."""
    from bench import pem_speed as PS
    from hydroid.est import pem as PEM
    out = []
    allc, allt, allo = [], [], []
    for s in seeds:
        S = PS.sessions(s, 300, 180)
        sp = S['sp']
        cf = OUT / f'world_card_{s}_{fit_end:.0f}.pkl'
        OUT.mkdir(parents=True, exist_ok=True)
        if cf.exists():
            card = pickle.loads(cf.read_bytes())
        else:
            f = PEM.fit(S['log'], sp, [(3.0, fit_end)], pose_stream='odom', r_imu=np.array([-0.06, 0.10, -0.10]),
                        theta0=S['ph'], maxiter=iters, multistep=dict(h=6.0))
            card = f.card
            cf.write_bytes(pickle.dumps(card))
        log = S['log']
        log.meta['windows'] = [(fit_end, float(log['odom'].t[-1]) - 0.5)]
        tlog = copy.copy(S['tlog'])
        tlog.streams = dict(S['tlog'].streams, ref=_truth_stream(S['ttr']))
        a, b = tlog['odom'].t[0] + 3.0, tlog['odom'].t[-1] - 0.5
        tlog.meta = dict(tlog.meta, windows=[(a, b)])
        cal = B.scores(card, sp, log, log.meta['windows'], HS, Q, every=every, pose_stream='odom')
        test_ref = B.scores(card, sp, tlog, tlog.meta['windows'], HS, Q, every=every, pose_stream='odom',
                            ref_stream='ref')
        test_own = B.scores(card, sp, tlog, tlog.meta['windows'], HS, Q, every=every, pose_stream='odom')
        out.append(table_row(f'world seed {s}: own held-back -> held-out session vs truth', evaluate(cal, test_ref)))
        out.append(table_row(f'world seed {s}: own held-back -> held-out session own odom', evaluate(cal, test_own)))
        allc += [dict(r, t0=r['t0'] + 1e4 * s) for r in cal]
        allt += test_ref
        allo += test_own
    out.append(table_row('world pooled seeds: own held-back -> held-out vs truth', evaluate(allc, allt)))
    out.append(table_row('world pooled seeds: own held-back -> held-out own odom', evaluate(allc, allo)))
    return out


def nmin(card_name='bb_28', frame='own', test_frame='ref', sizes=(10, 15, 20, 30, 40, 60, 80, 120), reps=200,
         seed=0):
    """How many calibration anchors does a stable 10 s scale need? Contiguous blocks of n anchors (one stretch of
    driving, as the product would hold back) drawn from the 11-28 first half calibrate (own odometry); coverage of
    the 11-28 second half (same day) and of 11-27 (other day) against the reference. Reports per n the mean and the
    10th percentile of coverage over random block positions."""
    rng = np.random.default_rng(seed)
    R28c = rows_for(_card(card_name), None, None, frame, f'{card_name}_on_11-28')
    R28t = rows_for(_card(card_name), None, None, test_frame, f'{card_name}_on_11-28')
    R27t = rows_for(_card(card_name), None, None, test_frame, f'{card_name}_on_11-27')
    cal_all, _ = split_time(R28c)
    _, test_same = split_time(R28t)
    t0s = sorted({r['t0'] for r in cal_all})
    out = []
    for n in sizes:
        if n > len(t0s):
            continue
        cs, cx = {h: [] for h in HS}, {h: [] for h in HS}
        for _ in range(reps):
            i = int(rng.integers(0, len(t0s) - n + 1))
            keep = set(t0s[i:i + n])
            cal = [r for r in cal_all if r['t0'] in keep]
            sc = B.scale_from(cal, HS, Q, 'ratio')
            a, b = B.coverage(test_same, sc), B.coverage(R27t, sc)
            for h in HS:
                cs[h].append(a[h])
                cx[h].append(b[h])
        row = dict(case=f'{card_name} cal {frame} n={n}')
        for h in HS:
            row[f'same_{h:g}s_mean'] = round(float(np.mean(cs[h])), 3)
            row[f'same_{h:g}s_p10'] = round(float(np.quantile(cs[h], 0.1)), 3)
            row[f'other_{h:g}s_mean'] = round(float(np.mean(cx[h])), 3)
            row[f'other_{h:g}s_p10'] = round(float(np.quantile(cx[h], 0.1)), 3)
        out.append(row)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=('same', 'transfer', 'world', 'nmin'))
    ap.add_argument('--name', default='bb_28')
    ap.add_argument('--seeds', type=int, nargs='*', default=[21, 22, 23, 24, 25])
    ap.add_argument('--out', default=None)
    ap.add_argument('--disturbance', type=float, default=0.0, help='propagate the fitted disturbance (x intensity)')
    a = ap.parse_args(argv)
    res = same(a.name) if a.mode == 'same' else transfer(a.disturbance) if a.mode == 'transfer' else \
        nmin(a.name) if a.mode == 'nmin' else world(a.seeds)
    for r in res:
        print(json.dumps(r), flush=True)
    Path('results').mkdir(exist_ok=True)
    out = a.out or (f'results/band_coverage_{a.mode}{"_" + a.name if a.mode in ("same", "nmin") else ""}'
                    f'{"_dist%g" % a.disturbance if a.disturbance else ""}.csv')
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(res[0]))
        w.writeheader()
        w.writerows(res)


if __name__ == '__main__':
    main()
