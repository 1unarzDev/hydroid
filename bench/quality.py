"""Scorer for the quality labels (hydroid.quality; owner #2) on the world: inject a known fault in a known window, run
the product's labeller on the log, compare with the truth. The scorer may use world truth; the product never does.

Sessions: the owner-like catamaran in the 8x8 backyard pool (waterfall jet on), driven by the world's manual operator
model (world.online.Manual), owner_boat sensor suite. One fault per session, in a seeded window:
  none      clean
  dropout   pulses lost on every channel for 3 s (owner pool day 11-04; world.faults dropouts)
  cut       one thruster's pulses lost for 8 s
  sag       battery internal resistance x5 for 20 s (weak cell / hot connector): voltage sags under load
  gust      a 0.25 m/s water-current burst for 6 s (pump, wake)
  wall      a sloppy operator (wall margin 0.3 m instead of 1.6): natural wall contacts (truth contact flag)
  reset     the team EKF's pose jumps 1 m at one instant (relocalisation; injected in the log)
  gap       odometry silent for 1.5 s (injected in the log)
  heading   the odometry heading off by 35 deg from t0 on (compass offset; yaw and body twist rotated, position kept;
            injected in the log), surge+yaw driving (a person driving a boat forward and turning)
  headvar   the heading off by +30 deg for 40 s, then back (a heading estimate that wanders), surge+yaw driving

Window truth (scorer only): the injected interval, truth contact (padded 0.25 s), truth wall distance < 1 m, truth
voltage < 90 % of the session's resting voltage, waterfall water speed at the vehicle > 0.1 m/s. A flagged window is
a true positive when any of these holds; recall per fault type counts the windows of its own condition.

Fit comparison (``--fit``): train on faulty sessions (several faults each), EE and PEM fitted with and without the
label weights, 10 s free-run error on clean held-out sessions (displacement vs truth, as bench/pem_world.py).

    python -m bench.quality --labels --seeds 0-9            # dev
    python -m bench.quality --labels --seeds 100-119        # held out (thresholds frozen)
    python -m bench.quality --fit --seeds 0-2 --test-seeds 50-52
"""
from __future__ import annotations

import argparse
import contextlib
import json
import pickle
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

OUT = Path('~/.cache/hydroid-runs/2026-12/quality').expanduser()
KINDS = ('none', 'dropout', 'cut', 'sag', 'gust', 'wall', 'reset', 'gap', 'heading', 'headvar')
DUR = dict(dropout=3.0, cut=8.0, sag=20.0, gust=6.0, reset=0.1, gap=1.5, heading=1e9, headvar=40.0)
SEVERE = ('dropout', 'cut', 'wall', 'reset', 'gap', 'headvar')   # should read suspect or invalid
T_SESSION = 150.0
START = (4.0, 4.0, -0.17)


# ----------------------------------------------------------------------------------------------- injection
@contextlib.contextmanager
def plant_hooks(events):
    """Patch world.plant.Plant.step for the session: ``events`` [(t0, t1, kind, arg)] with kind 'current' (arg: NED
    (cx, cy) m/s added to the uniform current) or 'r0' (arg: factor on the battery's R0)."""
    from world import plant as WP
    orig = WP.Plant.step

    def step(self, pwm, dt=0.02):
        if not hasattr(self, '_q_base'):
            self._q_base = (self.p[WP.CUR:WP.CUR + 3].copy(), float(self.bp[2]))
        cur, r0 = self._q_base[0].copy(), self._q_base[1]
        for t0, t1, kind, arg in events:
            if t0 <= self.t < t1:
                if kind == 'current':
                    cur[:2] += np.asarray(arg, float)
                elif kind == 'r0':
                    r0 *= float(arg)
        self.p[WP.CUR:WP.CUR + 3] = cur
        self.bp[2] = r0
        return orig(self, pwm, dt)
    WP.Plant.step = step
    try:
        yield
    finally:
        WP.Plant.step = orig


WALL_FRAME = None          # None: walls from the team odometry + launch point; 'optical': the logged optical stream


def public_spec(pool, frame=None):
    """What the team hands the tool: the rough description (world.describe) with the pool polygon and the launch
    point as the arena (``frame``: a logged pose stream in the pool frame, e.g. 'optical')."""
    from world import describe as WD
    sp = WD.describe('owner_cat', pool)
    sp.arena = dict(sp.arena, polygon=np.asarray(pool.poly, float).tolist(), origin=list(START[:2]))
    if frame:
        sp.arena['frame'] = frame
    return sp


def simulate(faults_list, seed, T=T_SESSION, margin=1.6, axes=('x', 'y', 'yaw'), heading_fault=None):
    """One manual session with the faults ``faults_list`` [(kind, t0, arg)]. Returns (log, truth50, spec, inj) where
    inj lists (kind, t0, t1, detail)."""
    from world import faults as WF, logs as WL, online as O, pool as PL
    pool = PL.preset('backyard')
    op = O.Manual(axes=tuple(axes), seed=seed, margin=margin)
    drops, hooks, inj, post = [], [], [], []
    for kind, t0, arg in faults_list:
        t1 = t0 + DUR.get(kind, 0.0)
        if kind == 'dropout':
            drops.append((t0, t1, None))
        elif kind == 'cut':
            drops.append((t0, t1, [int(arg)]))
        elif kind == 'sag':
            hooks.append((t0, t1, 'r0', 5.0))
        elif kind == 'gust':
            hooks.append((t0, t1, 'current', arg))
        elif kind in ('reset', 'gap', 'heading', 'headvar'):
            post.append((kind, t0, min(t1, T + 1.0), arg))
        inj.append((kind, float(t0), float(t1), arg if not isinstance(arg, np.ndarray) else arg.tolist()))
    ss = O.SessionSpec('owner_cat', pool, WL.owner_boat(), op.segment(T), seed=seed, start_pos=START,
                       start_rpy=(0.0, 0.0, float(np.random.default_rng(seed).uniform(-3, 3))),
                       env=PL.Env.waterfall(pool, U0=0.3),
                       faults=WF.Faults(dropouts=drops, heading_fault=heading_fault), odom_offset=START)
    with plant_hooks(hooks):
        log, hid = O.simulate(ss)
    for kind, t0, t1, arg in post:
        od = log['odom']
        if kind == 'reset':
            m = od.t >= t0
            od.data['pos'] = od['pos'].copy()
            od.data['pos'][m, :2] += np.asarray(arg, float)
        elif kind == 'gap':
            keep = (od.t < t0) | (od.t >= t1)
            od.t = od.t[keep]
            od.data = {k: v[keep] for k, v in od.data.items()}
        elif kind in ('heading', 'headvar'):
            dlt = np.where((od.t >= t0) & (od.t < t1), float(arg), 0.0)
            rpy, lin = od['rpy'].copy(), od['lin'].copy()
            rpy[:, 2] = (rpy[:, 2] + dlt + np.pi) % (2 * np.pi) - np.pi
            c, s_ = np.cos(dlt), np.sin(dlt)              # world velocity unchanged: body twist rotated by -delta
            lin0 = od['lin']
            lin[:, 0], lin[:, 1] = c * lin0[:, 0] + s_ * lin0[:, 1], -s_ * lin0[:, 0] + c * lin0[:, 1]
            od.data['rpy'], od.data['lin'] = rpy, lin
    tr = hid['truth']
    k = max(1, int(round(0.02 / float(np.median(np.diff(tr['t'][:100]))))))
    tr50 = {n: np.asarray(tr[n])[::k] for n in ('t', 'pos', 'rpy', 'nu', 'contact', 'wall_dist', 'volt', 'water_n')}
    dom = hid.get('domains', {}).get('vehicle', {'offset': 0.0, 'drift': 0.0})
    tr50['clock'] = dom
    return log, tr50, public_spec(pool), inj


def one_fault(kind, seed, T=T_SESSION):
    """([(kind, t0, arg)], operator wall margin, operator axes)."""
    g = np.random.default_rng(1000 + seed)
    t0 = float(g.uniform(30.0, T - 35.0))
    xyz = ('x', 'y', 'yaw')
    if kind == 'none':
        return [], 1.6, xyz
    if kind == 'wall':
        return [], 0.3, xyz
    if kind == 'heading':
        return [('heading', 0.0, np.radians(35.0))], 1.6, ('x', 'yaw')
    if kind == 'headvar':
        return [('headvar', float(g.uniform(20.0, T - 60.0)), np.radians(30.0))], 1.6, ('x', 'yaw')
    arg = None
    if kind == 'cut':
        arg = int(g.integers(4))
    elif kind == 'gust':
        a = g.uniform(0, 2 * np.pi)
        arg = (0.25 * np.cos(a), 0.25 * np.sin(a))
    elif kind == 'reset':
        a = g.uniform(0, 2 * np.pi)
        arg = (np.cos(a), np.sin(a))
    return [(kind, t0, arg)], 1.6, xyz


def session(kind, seed, T=T_SESSION):
    p = OUT / 'sessions' / f'{kind}_{seed}_{T:.0f}.pkl'
    if p.exists():
        with open(p, 'rb') as fh:
            return pickle.load(fh)
    fl, margin, axes = one_fault(kind, seed, T)
    out = simulate(fl, seed, T, margin, axes)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'wb') as fh:
        pickle.dump(out, fh)
    return out


# ----------------------------------------------------------------------------------------------- truth per window
def _to_log_time(tr, t):
    """Truth (plant) time -> the log's vehicle clock (offset + drift)."""
    c = tr.get('clock') or {}
    return float(c.get('offset', 0.0)) + (1.0 + float(c.get('drift', 0.0))) * np.asarray(t, float)


def window_truth(windows, tr, inj):
    """Per window: set of true conditions."""
    tl = _to_log_time(tr, tr['t'])
    con = tr['contact'] > 0
    vrest = float(np.percentile(tr['volt'], 95))
    low = tr['volt'] < 0.9 * vrest
    near = tr['wall_dist'] < 1.0
    jet = np.linalg.norm(tr['water_n'][:, :2], axis=1) > 0.1
    out = []
    for w in windows:
        c = set()
        sel = (tl >= w.t0) & (tl < w.t1)
        selp = (tl >= w.t0 - 0.25) & (tl < w.t1 + 0.25)
        if np.any(con[selp]):
            c.add('wall')
        if np.any(near[sel]):
            c.add('near_wall')
        if np.any(low[sel]):
            c.add('low_volt')
        if np.any(jet[sel]):
            c.add('jet')
        for kind, t0, t1, _ in inj:
            a, b = _to_log_time(tr, [t0, max(t1, t0 + 0.05)])
            if kind in ('reset', 'gap', 'heading', 'headvar'):   # injected in the log: on the log clock
                a, b = t0, max(t1, t0 + 0.05)
            if w.t0 < b and w.t1 > a:
                c.add(kind)
        out.append(c)
    return out


def score_session(kind, seed, T=T_SESSION):
    from hydroid import quality as Q
    log, tr, sp, inj = session(kind, seed, T)
    if WALL_FRAME:
        sp.arena['frame'] = WALL_FRAME
    t0 = time.time()
    q = Q.label(log, sp)
    dt = time.time() - t0
    truth = window_truth(q.windows, tr, inj)
    rows = []
    for w, c in zip(q.windows, truth):
        rows.append(dict(t0=w.t0, t1=w.t1, label=w.label, kinds={k: v for k, v in w.kinds.items() if v > 0},
                         truth=sorted(c)))
    return dict(kind=kind, seed=seed, rows=rows, seconds=dt, checks=q.meta.get('checks'))


def aggregate(results):
    """Precision of flags, recall per fault type (non-trusted and suspect+), false-flag rate on clean windows."""
    cond_any = ('wall', 'near_wall', 'low_volt', 'jet') + KINDS[1:]
    flagged = tp = sflag = stp = 0
    rec = {k: [0, 0, 0] for k in KINDS[1:] + ('near_wall', 'low_volt', 'jet')}
    clean_n = clean_flag = 0
    by_kind_flag = {}
    for r in results:
        for row in r['rows']:
            c = set(row['truth'])
            bad = row['label'] != 'trusted'
            sev = row['label'] in ('suspect', 'invalid')
            flagged += bad
            tp += bad and bool(c & set(cond_any))
            sflag += sev
            stp += sev and bool(c & set(SEVERE + ('sag', 'gust', 'heading')))
            for k in rec:
                if k in c:
                    rec[k][0] += 1
                    rec[k][1] += bad
                    rec[k][2] += sev
            if not c:
                clean_n += 1
                clean_flag += bad
                for k in row['kinds']:
                    by_kind_flag[k] = by_kind_flag.get(k, 0) + 1
    out = dict(precision_flag=tp / max(flagged, 1), n_flag=flagged, precision_suspect=stp / max(sflag, 1),
               n_suspect=sflag, clean_windows=clean_n, false_flag_rate=clean_flag / max(clean_n, 1),
               false_flag_evidence=by_kind_flag,
               recall={k: dict(n=v[0], flagged=v[1] / max(v[0], 1), suspect=v[2] / max(v[0], 1))
                       for k, v in rec.items()})
    return out


def _score_job(a):
    global WALL_FRAME
    kind, seed, WALL_FRAME = a
    try:
        return score_session(kind, seed)
    except Exception as e:          # noqa: BLE001 - a failing session is reported, not hidden
        return dict(kind=kind, seed=seed, error=repr(e), rows=[])


def run_labels(seeds, kinds=KINDS, procs=4, tag='dev', frame=None):
    jobs = [(k, s, frame) for s in seeds for k in kinds]
    with get_context('spawn').Pool(procs) as pool:
        res = pool.map(_score_job, jobs, chunksize=1)
    errs = [r for r in res if r.get('error')]
    agg = aggregate([r for r in res if not r.get('error')])
    agg['errors'] = [(r['kind'], r['seed'], r['error']) for r in errs]
    agg['seeds'] = list(seeds)
    agg['label_seconds_median'] = float(np.median([r['seconds'] for r in res if not r.get('error')]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'labels_{tag}.json').write_text(json.dumps(dict(summary=agg, sessions=res), default=str))
    return agg


# ----------------------------------------------------------------------------------------------- drifting heading
HDRIFT_T = 300.0


def session_hdrift(seed, T=HDRIFT_T):
    """The world's drifting heading fault (world.logs.HeadingFault defaults: OU sd 20 deg, tau 600 s, re-draws 0.3 /min,
    matched to the Nov bags) in the team odometry, surge+yaw driving."""
    from world import logs as WL
    p = OUT / 'sessions' / f'hdrift_{seed}_{T:.0f}.pkl'
    if p.exists():
        with open(p, 'rb') as fh:
            return pickle.load(fh)
    out = simulate([], seed, T, margin=1.6, axes=('x', 'yaw'), heading_fault=WL.HeadingFault())
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'wb') as fh:
        pickle.dump(out, fh)
    return out


def _hdg_words(ev):
    """The per-window offset the labeller reported (deg, heading minus course), or None."""
    import re
    for e in ev:
        m = re.match(r'heading off(?:set)? (?:by )?~([+-]\d+) deg', e)
        if m:
            return float(m.group(1))
    return None


def score_hdrift(seed):
    """Per window: the true heading error d (truth yaw - odometry yaw, window mean; scorer only), the label, the
    heading evidence severity and the offset it reported."""
    from hydroid import quality as Q
    log, tr, sp, _ = session_hdrift(seed)
    q = Q.label(log, sp)
    od = log['odom']
    tl = _to_log_time(tr, tr['t'])
    ty = np.unwrap(tr['rpy'][:, 2])
    d = np.angle(np.exp(1j * (np.interp(od.t, tl, ty) - np.asarray(od['rpy'], float)[:, 2])))
    spd = np.hypot(tr['nu'][:, 0], tr['nu'][:, 1])
    rows = []
    for w in q.windows:
        m = (od.t >= w.t0) & (od.t < w.t1)
        dw = float(np.degrees(np.angle(np.mean(np.exp(1j * d[m]))))) if m.any() else np.nan
        mt = (tl >= w.t0) & (tl < w.t1)
        rows.append(dict(t0=w.t0, label=w.label, d_deg=dw, sev=int(w.kinds.get('heading', -1)),
                         est=_hdg_words(w.evidence), moving=bool(mt.any() and np.mean(spd[mt] > 0.25) > 0.3)))
    return dict(seed=seed, rows=rows, checks=q.meta.get('checks', {}).get('heading'),
                notes=[n for n in q.meta.get('notes', []) if 'heading' in n])


def _hdrift_job(seed):
    try:
        return score_hdrift(seed)
    except Exception as e:          # noqa: BLE001
        return dict(seed=seed, error=repr(e), rows=[])


def run_hdrift(seeds, procs=3, tag='hdrift'):
    with get_context('spawn').Pool(procs) as pool:
        res = pool.map(_hdrift_job, seeds, chunksize=1)
    rows = [r for x in res for r in x['rows'] if np.isfinite(r['d_deg'])]
    big = [r for r in rows if abs(r['d_deg']) > 20.0]
    small = [r for r in rows if abs(r['d_deg']) < 10.0]
    judged = [r for r in rows if r['est'] is not None]
    bigm = [r for r in big if r.get('moving')]
    smallm = [r for r in small if r.get('moving')]
    err = [abs(np.angle(np.exp(1j * np.radians(r['est'] + r['d_deg'])))) for r in judged]   # est ~ -d
    agg = dict(seeds=list(seeds), windows=len(rows), big_n=len(big), small_n=len(small), judged_n=len(judged),
               big_heading_flag=float(np.mean([r['sev'] >= 1 for r in big])) if big else None,
               big_non_trusted=float(np.mean([r['label'] != 'trusted' for r in big])) if big else None,
               big_suspect=float(np.mean([r['label'] in ('suspect', 'invalid') for r in big])) if big else None,
               small_heading_flag=float(np.mean([r['sev'] >= 1 for r in small])) if small else None,
               moving_big_n=len(bigm), moving_small_n=len(smallm),
               moving_big_heading_flag=float(np.mean([r['sev'] >= 1 for r in bigm])) if bigm else None,
               moving_big_suspect=float(np.mean([r['label'] in ('suspect', 'invalid') for r in bigm])) if bigm else None,
               moving_small_heading_flag=float(np.mean([r['sev'] >= 1 for r in smallm])) if smallm else None,
               est_err_deg_median=float(np.degrees(np.median(err))) if err else None,
               est_err_deg_p90=float(np.degrees(np.percentile(err, 90))) if err else None,
               sessions=[dict(seed=x['seed'], checks=x.get('checks'), notes=x.get('notes'), error=x.get('error'),
                              d_range=[round(min(r['d_deg'] for r in x['rows']), 1),
                                       round(max(r['d_deg'] for r in x['rows']), 1)] if x['rows'] else None)
                         for x in res])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'{tag}.json').write_text(json.dumps(dict(summary=agg, sessions=res), default=str))
    return agg


# ----------------------------------------------------------------------------------------------- fit comparison
def train_session(seed, T=300.0):
    """A training session with several faults: two dropouts, a thruster cut, two gusts, a battery sag, a pose
    reset and an odometry gap, with a sloppy operator (wall margin 0.6 m)."""
    p = OUT / 'sessions' / f'train_{seed}_{T:.0f}.pkl'
    if p.exists():
        with open(p, 'rb') as fh:
            return pickle.load(fh)
    g = np.random.default_rng(2000 + seed)
    slots = np.sort(g.choice(np.arange(20.0, T - 30.0, 25.0), 8, replace=False))
    a = g.uniform(0, 2 * np.pi, 3)
    fl = [('dropout', slots[0], None), ('cut', slots[1], int(g.integers(4))),
          ('gust', slots[2], (0.25 * np.cos(a[0]), 0.25 * np.sin(a[0]))), ('sag', slots[3], None),
          ('dropout', slots[4], None), ('gust', slots[5], (0.25 * np.cos(a[1]), 0.25 * np.sin(a[1]))),
          ('cut', slots[6], int(g.integers(4))), ('gap', slots[7], None)]
    out = simulate(fl, seed, T, margin=0.6)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'wb') as fh:
        pickle.dump(out, fh)
    return out


def test_session(seed, T=180.0):
    p = OUT / 'sessions' / f'test_{seed}_{T:.0f}.pkl'
    if p.exists():
        with open(p, 'rb') as fh:
            return pickle.load(fh)
    out = simulate([], seed, T, margin=1.6)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'wb') as fh:
        pickle.dump(out, fh)
    return out


def free_run_error(models, log, tr, h=10.0, every=5.0):
    """10 s free-run displacement error vs truth from the team odometry's state every ``every`` s, skipping windows
    with truth wall contact (the card has no wall)."""
    from bench import boat_scoring as BS
    tl = _to_log_time(tr, tr['t'])
    od, th = log['odom'], log['thrusters']
    con = tr['contact'] > 0
    errs = {m.name: [] for m in models}
    yaws = {m.name: [] for m in models}
    for t0 in np.arange(od.t[0] + 5.0, od.t[-1] - h - 1.0, every):
        k = int(np.searchsorted(od.t, t0))
        kt, j = int(np.searchsorted(tl, od.t[k])), int(np.searchsorted(tl, od.t[k] + h))
        if j >= len(tl) or np.any(con[kt:j]):
            continue
        pose0 = np.array([od['pos'][k, 0], od['pos'][k, 1], od['rpy'][k, 2]])
        nu0 = np.array([od['lin'][k, 0], od['lin'][k, 1], od['ang'][k, 2]])
        dp_t = _rot(-tr['rpy'][kt, 2], tr['pos'][j, :2] - tr['pos'][kt, :2])
        dy_t = BS.wrap(tr['rpy'][j, 2] - tr['rpy'][kt, 2])
        for m in models:
            t, pose, _ = m.run(th.t, th['a'], od.t[k], pose0, nu0, od.t[k] + h + 0.05)
            i = min(int(round(h / 0.02)), len(t) - 1)
            if not np.all(np.isfinite(pose[i])):
                errs[m.name].append(np.nan)
                continue
            dp_m = _rot(-pose0[2], pose[i, :2] - pose0[:2])
            errs[m.name].append(float(np.hypot(*(dp_m - dp_t))))
            yaws[m.name].append(float(abs(BS.wrap((pose[i, 2] - pose0[2]) - dy_t))))
    return errs, yaws


def _rot(a, v):
    c, s = np.cos(a), np.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def fit_variants(log, sp, labels, pem=True, ms=6.0):
    """EE and PEM, weighted by the labels and unweighted. Returns {name: model} + info."""
    from bench import boat_scoring as BS
    from bench.card_model import CardModel
    from hydroid.est import dataset as D, fit as F, pem as PEM
    out, info = {}, {}
    t_a, t_b = log.span()
    for wtd in (False, True):
        tag = 'w' if wtd else 'u'
        t0 = time.time()
        ds = D.build(log, labels=labels if wtd else None)
        ee = F.fit(ds, sp, actuator='thrusters')
        ph = ee.physical()
        info[f'ee_{tag}_s'] = round(time.time() - t0, 1)
        out[f'ee_{tag}'] = BS.Physical(ph, ee.current, f'ee_{tag}')
        if pem:
            segs = labels.segments(min_s=8.0) if wtd else [(t_a + 1.0, t_b - 0.5)]
            t0 = time.time()
            fp = PEM.fit(log, sp, segs, pose_stream='odom', r_imu=np.array([-0.06, 0.10, -0.10]), theta0=ph,
                         maxiter=200, multistep=dict(h=ms), weight=labels.weight_at if wtd else None,
                         yaw_bias=False)     # no heading fault in these sessions: A/B of the weights only
            info[f'pem_{tag}_s'] = round(time.time() - t0, 1)
            info[f'pem_{tag}_ok'] = bool(fp.card.info.get('ok'))
            info[f'pem_{tag}_warn'] = fp.card.info.get('warnings')
            out[f'pem_{tag}'] = CardModel(fp.card, sp, f'pem_{tag}')
    out['zero'] = BS.Zero()
    return out, info


def run_fit(train_seeds, test_seeds, pem=True, tag='dev', weights=None):
    from hydroid import quality as Q
    tests = [test_session(s) for s in test_seeds]
    rows = []
    for s in train_seeds:
        log, tr, sp, inj = train_session(s)
        q = Q.label(log, sp, weights=weights)
        models, info = fit_variants(log, sp, q, pem=pem)
        res = {}
        for ts, (tlog, ttr, _, _) in zip(test_seeds, tests):
            e, y = free_run_error(list(models.values()), tlog, ttr)
            for m in e:
                res.setdefault(m, dict(pos=[], yaw=[]))
                res[m]['pos'] += e[m]
                res[m]['yaw'] += y[m]
        summ = {m: dict(pos=float(np.nanmean(v['pos'])), yaw=float(np.nanmean(v['yaw'])), n=len(v['pos']),
                        nan=int(np.sum(~np.isfinite(v['pos'])))) for m, v in res.items()}
        rows.append(dict(seed=s, info=info, labels=q.seconds(), score=summ, raw=res))
        print(f'train {s}: labels {q.seconds()}', flush=True)
        for m, v in summ.items():
            print(f'  {m:8s} 10 s pos {v["pos"]:.3f} m  yaw {v["yaw"]:.3f} rad  (n {v["n"]}, nan {v["nan"]})',
                  flush=True)
        print('  ', info, flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f'fit_{tag}.json').write_text(json.dumps(rows, default=str))
    return rows


def run_bags(days=('2026-11-24', '2026-11-25', '2026-11-28'), fit=False, tag='bags'):
    """The November boat bags (owner driving ``hydroid watch``; ~/boatdata, local only, never committed): the labels on
    each whole bag as watch mode sees it, and with ``fit`` the product path (hydroid.api.identify: EE, then PEM on the
    labelled stretches) cold on the first bag and warm on the next ones (timing, primary model, envelope)."""
    from hydroid import api, quality as Q
    from lab.data import boat_bags as BB
    rows, prev = [], None
    for d, p, dur, tops in BB.bags():
        if d not in days:
            continue
        try:
            log = BB.load(p, tops=tops)
        except Exception as e:          # noqa: BLE001 - a cut recording is reported, not hidden
            rows.append(dict(bag=p.name, day=d, error=repr(e)))
            continue
        sp = BB.spec(bag_topics=tops)
        t0 = time.time()
        q = Q.label(log, sp)
        r = dict(bag=p.name, day=d, span=log.span(), label_s=round(time.time() - t0, 2), seconds=q.seconds(),
                 checks=q.meta.get('checks'), notes=q.meta.get('notes'), words=q.words(40))
        print(f'{d} {p.name}: ' + q.words()[0], flush=True)
        for w in q.words(40)[1:]:
            print('   ' + w, flush=True)
        if fit and log.span()[1] - log.span()[0] > 60:
            t1 = time.time()
            try:
                res = api.identify(log, sp, plan='watch', pem=True, theta0=prev, draws=20)
                r['identify_s'] = round(time.time() - t1, 1)
                r['pem'] = {k: v for k, v in res.card['pem'].items() if k != 'theta'}
                r['primary'] = res.card['fit']['primary']
                r['envelope'] = res.envelope_words
                if res.pem is not None and res.card['pem'].get('ok'):
                    prev = res.pem.card
                print(f'   identify {r["identify_s"]} s, primary {r["primary"]}, PEM '
                      f'{ {k: r["pem"].get(k) for k in ("used", "ok", "warm", "seconds", "fitted_s", "reason")} }',
                      flush=True)
            except Exception as e:      # noqa: BLE001
                r['identify_error'] = repr(e)
                print('   identify failed', repr(e), flush=True)
        rows.append(r)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f'{tag}.json').write_text(json.dumps(rows, default=str))
    return rows


def _seeds(s):
    if '-' in s:
        a, b = s.split('-')
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(',')]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', action='store_true')
    ap.add_argument('--fit', action='store_true')
    ap.add_argument('--seeds', default='0-4')
    ap.add_argument('--test-seeds', default='50-51')
    ap.add_argument('--kinds', default=','.join(KINDS))
    ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--tag', default='dev')
    ap.add_argument('--no-pem', action='store_true')
    ap.add_argument('--bags', action='store_true', help='November boat bags (local only)')
    ap.add_argument('--bag-fit', action='store_true', help='with --bags: the product fit path, cold then warm')
    ap.add_argument('--hdrift', action='store_true', help="the world's drifting heading fault (--seeds)")
    ap.add_argument('--days', default='2026-11-24,2026-11-25,2026-11-28', help='with --bags: the bag days')
    ap.add_argument('--wall-frame', default=None, help="pose stream in the pool frame for the walls (e.g. optical)")
    a = ap.parse_args(argv)
    if a.labels:
        agg = run_labels(_seeds(a.seeds), tuple(a.kinds.split(',')), a.procs, a.tag, a.wall_frame)
        print(json.dumps(agg, indent=1, default=str))
    if a.hdrift:
        agg = run_hdrift(_seeds(a.seeds), a.procs, a.tag if a.tag != 'dev' else 'hdrift')
        print(json.dumps({k: v for k, v in agg.items() if k != 'sessions'}, indent=1, default=str))
        for x in agg['sessions']:
            print(x, flush=True)
    if a.bags:
        run_bags(days=tuple(a.days.split(',')), fit=a.bag_fit, tag=a.tag if a.tag != 'dev' else 'bags')
    if a.fit:
        run_fit(_seeds(a.seeds), _seeds(a.test_seeds), pem=not a.no_pem, tag=a.tag)


if __name__ == '__main__':
    main()
