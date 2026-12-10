"""Job entry points of bench/final.py (``python -m bench.final x <job> --run-dir RUN ...``).

Each wrapper imports a paper bench from the run's source snapshot, points its cache / output paths into the run dir
(module attributes or the env vars the bench reads; the benches themselves are not edited) and calls the bench's own
functions with the paper settings. Owner data (bags, boat and Epsilon corpora) stay under RUN/real on this machine.

    x pem_world  --seed S                       bench.pem_world --ms 6 (multi-step 6 s + speed terms)
    x gen_arm    --seeds .. [--prior P]         bench.generality configs (run_many equivalent); --prior: the G1 twin
    x ttr        --scenario SC --seed S --group adaptive,fixed_len [--backend ee]
    x bags       --split bb_28|bb_27|bb_x28 [--quick]     prep -> fit (EE + PEM ms 6) -> score, per-anchor rows
    x owner_boat [--quick]                      bench.boat_heldout (EE fits pooled + per config, scores)
    x owner_boat_pem --config C [--quick]       bench.boat_pem for one configuration (after owner_boat)
    x epsilon    [--quick]                      bench.epsilon_heldout
    x d2         --dataset DS [--quick]         hydroid EE/PEM + the D2 authors' baselines, per-start errors kept
    x bands      [--quick]                      band coverage rows on every bag split (same day, own frame, transfer)
    x bands_owner_boat / bands_epsilon [--quick]   band rows of the PEM cards on the corpora's held-out sessions
    (D2 band rows are written by ``x d2`` itself: test part, and train windows the PEM fit did not use)
    x quality --mode labels|hdrift|fit --seeds a,b [--test-seeds ..]   bench.quality on world seeds
    x osl [--pseudo] [--quick]                  hydroid EE/PEM + protocol baselines on OSL, per-run skill and drift
    x d1 --fold A|B [--synthetic] [--quick]     bench.d1_external: DFKI D1 2-fold cross-fitting by run
    x gen_select --seeds .. --select M          G2: api.identify select=rules vs M on the generality sessions
    x pw_prior --seed S --prior P / x pw_select --seed S --select M     the same on the pem_world seeds
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np


def _mk(p):
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ------------------------------------------------------------------------------------------------ world
def pem_world(run, seed, quick=False, prior=None):
    """bench.pem_world --ms 6 at one seed; ``prior``: the G1 twin (out/pem_world_prior). The result JSON gets the
    sessions' ``session_sha1``."""
    from bench import pem_world as PW
    PW.OUT = _mk(run / 'out' / ('pem_world_prior' if prior else 'pem_world'))
    shas = hook_sessions(PW)
    if prior:
        force_prior(prior)
    try:
        PW.main(['--seed', str(seed), '--ms', '6'])
    finally:
        for f in PW.OUT.glob(f'pem_world_owner_cat_{seed}_*ms6.0zero_xt1.json'):
            _stamp(f, shas)


def ttr(run, scenario, seed, group, backend='ee'):
    os.environ['HYDROID_RUNS'] = str(run / 'out')            # bench.time_to_ready: RUNS = $HYDROID_RUNS/ttr
    try:
        from bench import time_to_ready as T
    except ImportError as e:
        raise SystemExit(f'time_to_ready not importable in this snapshot: {e}')
    missing = [a for a in ('job', 'collect', 'SCENARIOS', 'FIELDS') if not hasattr(T, a)]
    if missing:
        raise SystemExit(f'bench.time_to_ready lacks {missing}: interface changed, update bench/final_jobs.py')
    if scenario not in T.SCENARIOS:
        raise SystemExit(f'unknown time-to-ready scenario {scenario}; have {sorted(T.SCENARIOS)}')
    rows = T.job((scenario, int(seed), list(group), backend, 'final'))
    print(json.dumps([{k: r.get(k) for k in ('scenario', 'seed', 'method', 'ready', 'ready_s', 'success', 'error')}
                      for r in rows], default=str))
    if any(r.get('error') for r in rows):
        raise SystemExit('time_to_ready job reported errors (rows kept)')


# ------------------------------------------------------------------------------------------------ November bags
def bags(run, split, quick=False):
    from bench.final import BAG_SPLITS
    os.environ['HYDROID_RUNS'] = str(run / 'real')            # boat_bags_heldout CACHE = $HYDROID_RUNS/<name>
    if (run / 'bagdata').is_dir():                             # on a rented box: the copied bags (deleted by finish)
        os.environ['HYDROID_BOAT_BAGS'] = str(run / 'bagdata')
        from lab.data import boat_bags as BB
        BB.ROOT = run / 'bagdata'
    from bench import boat_bags_heldout as BBH
    BBH.CACHE = run / 'real' / 'boat_bags'
    work = _mk(run / 'out' / 'bags')
    os.chdir(work)                                             # score() writes results/<name>_heldout_<tag>.csv
    args = ['--name', split, *BAG_SPLITS[split]]
    t = time.time()
    BBH.main(['prep', *args])
    t1 = time.time()
    BBH.main(['fit', '--iters', '3' if quick else '200', '--ms', '6', *args])
    t2 = time.time()
    BBH.main(['score', '--ms', '6', *args])
    (work / f'{split}_timing.json').write_text(json.dumps(dict(prep_s=t1 - t, fit_s=t2 - t1, score_s=time.time() - t2)))


# ------------------------------------------------------------------------------------------------ owner corpora
BOAT_CONFIGS = (10101, 10102, 10103, 10104)       # bench.boat_heldout fit/test pairs, in order


def owner_boat(run, quick=False):
    """Product EE fits (pooled + per configuration) and their scores on the held-out sessions."""
    from bench import boat_heldout as BH
    BH.CACHE = _mk(run / 'real' / 'boat')
    BH.ROOT = _mk(run / 'out' / 'owner_boat')                 # results/boat_heldout.csv goes here
    if quick:                                                  # one fit/test pair (same configuration)
        BH.FIT_SESSIONS, BH.TEST_SESSIONS = BH.FIT_SESSIONS[:1], BH.TEST_SESSIONS[:1]
    BH.main(['--jobs', '2', '--fit-jobs', '1'])


def owner_boat_pem(run, config, quick=False):
    """bench.boat_pem for one configuration, in its own cache subdirectory (boat_pem rewrites one per-trial file
    per call) that links the EE fits of ``owner_boat``."""
    from bench import boat_heldout as BH, boat_pem as BP
    base = run / 'real' / 'boat'
    sub = _mk(base / f'pem_{config}')
    for f in base.glob('fit_*.pkl'):
        if not (sub / f.name).exists():
            (sub / f.name).symlink_to(f)
    BH.CACHE = sub
    if quick:
        BH.FIT_SESSIONS, BH.TEST_SESSIONS = BH.FIT_SESSIONS[:1], BH.TEST_SESSIONS[:1]
    BP.main(['--iters', '3' if quick else '200', '--ms', '6', '--configs', str(config)])
    pk = sub / 'pem_cfg{}_ms6.0_xt1.pkl'.format(config)
    if pk.exists() and not (base / pk.name).exists():
        (base / pk.name).symlink_to(pk)


def epsilon(run, quick=False):
    from bench import epsilon_heldout as EH
    EH.CACHE = _mk(run / 'real' / 'epsilon')
    EH.ROOT = _mk(run / 'out' / 'epsilon')
    EH.main(['--pem-minutes', '1', '--iters', '3', '--every', '20'] if quick else [])


# ------------------------------------------------------------------------------------------------ D2 (public)
D2_FOLDS = 5


def d2_horizons(D2):
    """Endpoint horizons in 50 Hz steps: D2.D2_HORIZONS = (10, 50, 150, 500) (D2's home H = 10, then 1/3/10 s)."""
    return tuple(getattr(D2, 'D2_HORIZONS', (10, 50, 150, 500)))


def d2_sq_errors(D2, e, scale):
    """Per-start squared endpoint errors {raw (12 states), unit (12, / train std), pose (6), pos (3)}; NaN where any
    state diverged. D2.sq_errors when the snapshot has it (the analysis worker's), else the same sums here."""
    f = getattr(D2, 'sq_errors', None)
    if f is not None:
        return dict(f(e, scale))
    e = np.asarray(e, float)
    ok = np.all(np.isfinite(e), axis=1)
    z = np.where(np.isfinite(e), e, 0.0)
    sums = dict(raw=np.sum(z ** 2, 1), unit=np.sum((z / scale) ** 2, 1), pose=np.sum(z[:, :6] ** 2, 1),
                pos=np.sum(z[:, :3] ** 2, 1))
    return {k: np.where(ok, v, np.nan) for k, v in sums.items()}


def d2_fold_span(n, fold, folds=D2_FOLDS):
    """Chronological fold ``fold`` of ``folds`` (forward chaining, train strictly before test): the test block is
    [c, c + 0.1) of the record with c = 0.5, 0.6, ..., 0.9 for 5 folds (disjoint test blocks covering the last half);
    the fit uses everything before c. Returns (s, e) sample indices: train [:s], test [s:e]."""
    if not 0 <= fold < folds:
        raise ValueError(f'fold {fold} outside 0..{folds - 1}')
    w = 0.5 / folds
    c = 0.5 + w * fold
    return int(round(c * n)), int(round((c + w) * n))


def d2(run, dataset, quick=False, fold=None):
    """hydroid EE + PEM (multi-step 2 s, the bench.hydroid_d2 'hydroid_pem' variant) and the D2 authors' baselines
    (Koopman EDMDc refit on the same train part) on the chronological 80/20 split, or on chronological fold ``fold``
    of D2_FOLDS (``d2_fold_span``); per-start squared endpoint errors are saved for block bootstrap intervals and the
    long-format rows (results/d2_baselines.csv schema) are written."""
    from bench import d2_protocol as D2, hydroid_d2 as HD, hydroid_rov as HR
    HD.CACHE = _mk(run / 'real' / 'd2')
    out = _mk(run / 'out' / 'd2')
    t, X, U, s = HD.load(dataset)
    e_ = len(X)
    if fold is not None:
        s, e_ = d2_fold_span(len(X), int(fold))
    Xtr, Utr, Xte, Ute = X[:s], U[:s], X[s:e_], U[s:e_]
    log = HD.train_log(t, X, U, None, s)
    sp = HR.d2_spec()
    rows, errs = [], {}
    ds = f'{dataset}/split8020' if fold is None else f'{dataset}/chrono{fold}of{D2_FOLDS}'
    stem = dataset if fold is None else f'{dataset}_chrono{fold}'

    def add(model, H, metric, val):
        rows.append(dict(dataset=ds, model=model, horizon=H, metric=metric, value=f'{val:.6g}'))
    tic = time.time()
    f_ee, sec_ee = HD.fit_ee(log, sp)
    add('hydroid_ee', 0, 'fit_seconds', sec_ee)
    models = [HR.D2Model(HR.ProductSim(f_ee), 'hydroid_ee')]
    minutes, maxiter = (0.5, 3) if quick else (3.0, 300)
    try:
        card, info, segs = HD.fit_pem(log, sp, minutes, maxiter, False, dict(h=2.0))
        add('hydroid_pem', 0, 'fit_seconds', info['seconds'])
        add('hydroid_pem', 0, 'fit_minutes_of_data', sum(b - a for a, b in info.get('used', segs)) / 60)
        models.append(HR.D2Model(HR.CardSim(card, sp), 'hydroid_pem'))
    except ValueError as e:
        print(f'{dataset}: hydroid_pem fit failed: {e}', flush=True)
        add('hydroid_pem', 0, 'fit_failed', 1)
    mods = D2.load_repo(HD.REPO)
    models += [D2.Koopman(mods).fit(Xtr, Utr), D2.DoubleIntegrator().fit(Xtr, Utr), D2.Fossen(mods, 'carry')]
    print(f'{dataset}: fits {time.time() - tic:.0f} s', flush=True)
    add('-', 0, 'n_train', len(Xtr))
    add('-', 0, 'n_test', len(Xte))
    scale = Xtr.std(0)
    x0c = D2.causal_x0(Xte)

    def keep(name, H, tag, e):
        ok = np.all(np.isfinite(e), axis=1)
        sq = d2_sq_errors(D2, e, scale)
        sse, ssu, ssp = sq['raw'], sq['unit'], sq['pose']
        for kind, v in sq.items():
            errs[f'{name}|{H}|{tag}|{kind}'] = v
        if (~ok).any():
            add(name, H, f'n_diverged{tag}', int((~ok).sum()))
        add(name, H, f'rmse12_raw{tag}', float(np.sqrt(np.nanmean(sse) / 12)))
        add(name, H, f'rmse12_unitnorm{tag}', float(np.sqrt(np.nanmean(ssu) / 12)))
        add(name, H, f'rmse6_pose_raw{tag}', float(np.sqrt(np.nanmean(ssp) / 6)))
        add(name, H, f'rmse3_pos_raw{tag}', float(np.sqrt(np.nanmean(sq['pos']) / 3)))
    for m in models:
        for H in d2_horizons(D2):
            for tag, x0 in (('', None), ('_x0causal', x0c)):     # primary start mode: causal ('_x0causal')
                keep(m.name, H, tag, D2.endpoint_errors(m, Xte, Ute, H, x0=x0))
            print(f'  {dataset} {m.name} H={H} done {time.time() - tic:.0f} s', flush=True)
    for H in d2_horizons(D2):
        e = Xte[:len(Xte) - H] - Xte[H:]
        for tag in ('', '_x0causal'):          # hold the start state (pose part is the same in both start modes)
            keep('hold_x0', H, tag, e)
    np.savez_compressed(out / f'{stem}_errs.npz', **errs)
    if 'card' in locals() and fold is None:                                  # band rows: the 80/20 split only
        try:
            d2_bands(run, dataset, card, sp, t, X, U, s, log, info.get('used', segs), quick)
        except Exception as e:                                            # noqa: BLE001
            print(f'{dataset}: band rows failed: {type(e).__name__}: {e}', flush=True)
    with open(out / f'{stem}.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, ['dataset', 'model', 'horizon', 'metric', 'value'])
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------------------------------------ band coverage
BAND_DAY = {'bb_28': '11-28', 'bb_27': '11-27', 'bb_x28': '11-28'}


def bands(run, quick=False):
    """Band rows (per anchor: dist to the ensemble mean, q-radius) of each split's PEM card on its own held-out bags in
    the reference frame (GNSS-fused /odom/global) and the vehicle's own frame (EKF odometry), plus the transfer
    cards bb_28 -> 11-27 and bb_27 -> late 11-28. Tables (calibration halves, coverage, CIs) are made by
    bench/final_tables.py."""
    from bench import band_coverage as BC, boat_bags_heldout as BBH
    from hydroid.est import bands as B
    BC.RUNS = run / 'real'
    BC.OUT = _mk(run / 'real' / 'bands')
    out = _mk(run / 'out' / 'bands')
    sp = BBH.spec()
    samples = 8 if quick else B.SAMPLES
    have = [n for n in BAND_DAY if (run / 'real' / n / 'fit_ms6.0_xt1.pkl').exists()]
    cases = [(n, n) for n in have]                                    # (card, held-out logs)
    if 'bb_28' in have and 'bb_27' in have:
        cases += [('bb_28', 'bb_27'), ('bb_27', 'bb_28')]
    for card_name, logs_name in cases:
        card, logs = BC._card(card_name), BC._bag_logs(logs_name)
        for frame in ('ref', 'own'):
            tag = f'{card_name}_on_{logs_name}'
            rows = BC.rows_for(card, sp, logs, frame, tag, samples=samples)
            keys = ['bag', 't0', 'horizon', 'dist', 'r_q']
            with open(out / f'rows_{tag}_{frame}.csv', 'w', newline='') as fh:
                w = csv.DictWriter(fh, keys, extrasaction='ignore')
                w.writeheader()
                w.writerows(rows)
            print(f'bands {tag} {frame}: {len(rows)} rows', flush=True)


def _write_band_rows(path, rows):
    keys = ['bag', 't0', 'horizon', 'dist', 'r_q', 'trial']
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, keys, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def _ref_stream(truth, yaw=None):
    """Reference Stream (pos (N, 3), rpy (N, 3)) from a scorer truth stream (valid rows only)."""
    from hydroid.log import Stream
    v = np.asarray(truth['valid'], bool) if 'valid' in truth.data else np.ones(truth.t.size, bool)
    pos = np.asarray(truth['pos'], float)[v]
    if pos.shape[1] == 2:
        pos = np.column_stack([pos, np.zeros(len(pos))])
    if 'rpy' in truth.data:
        rpy = np.asarray(truth['rpy'], float)[v]
    else:
        z = np.zeros(int(v.sum()))
        rpy = np.column_stack([z, z, np.asarray(truth['yaw'], float)[v]])
    return Stream(truth.t[v], dict(pos=pos, rpy=rpy))


def d2_bands(run, dataset, card, sp, t, X, U, s, log, used, quick=False):
    """D2 band rows: the PEM card on the test part (start pose and reference = mocap pose, the only pose there is)
    and on the train part's windows the fit did not use (calibration the product could do on its own data)."""
    from bench import hydroid_rov as HR
    from hydroid.est import bands as B
    from hydroid.log import Log, Stream
    out = _mk(run / 'out' / 'bands')
    samples = 8 if quick else B.SAMPLES
    thetas = B.draws(card, samples, 0)
    tt, Xt, Ut = t[s:], X[s:], U[s:]
    lin, ang = HR.pose_twist(tt, Xt[:, :3], Xt[:, 3:6])
    tlog = Log({'dataset': 'D2', 'part': 'test'}, {
        'odom': Stream(tt, {'pos': Xt[:, :3], 'rpy': Xt[:, 3:6], 'lin': lin, 'ang': ang}),
        'thrusters': Stream(tt, {'a': Ut})})
    win = [(float(tt[0]) + 2.5, float(tt[-1]) - 0.25)]
    rows = B.scores(card, sp, tlog, win, B.HORIZONS, B.Q, samples, B.EVERY, pose_stream='odom', thetas=thetas)
    for r in rows:
        r['bag'] = dataset
    _write_band_rows(out / f'rows_d2_{dataset}_on_test_ref.csv', rows)
    a0, a1 = float(t[0]) + 2.5, float(t[s - 1]) - 0.25
    gaps, prev = [], a0
    for a, b in sorted(used):
        if a - prev > 14.0:
            gaps.append((prev, a))
        prev = max(prev, b)
    if a1 - prev > 14.0:
        gaps.append((prev, a1))
    rows = B.scores(card, sp, log, gaps, B.HORIZONS, B.Q, samples, B.EVERY, pose_stream='odom', thetas=thetas)
    for r in rows:
        r['bag'] = dataset
    _write_band_rows(out / f'rows_d2_{dataset}_on_cal_ref.csv', rows)
    print(f'{dataset}: band rows test/cal written', flush=True)


def bands_corpus(run, which, quick=False):
    """Band rows of the PEM cards on the owner corpora's held-out sessions (start pose from the reference in the
    'ref' frame, from the vehicle's own odometry in the 'own' frame). t0 is offset by 1e9 s per held-out session so
    that time order across sessions is session order."""
    import copy
    import pickle
    from hydroid.est import bands as B
    out = _mk(run / 'out' / 'bands')
    samples = 8 if quick else B.SAMPLES
    rows = {'ref': [], 'own': []}
    if which == 'owner_boat':
        from bench import boat_heldout as BH, boat_scoring as S
        from lab.data import owner_boat as OB
        sess = OB.sessions()
        pairs = list(zip(BH.FIT_SESSIONS, BH.TEST_SESSIONS))[:1 if quick else None]
        for k, (_, ts) in enumerate(pairs):
            cfg = int(sess[ts]['config_id'])
            f = run / 'real' / 'boat' / f'pem_cfg{cfg}_ms6.0_xt1.pkl'
            if not f.exists():
                print(f'no PEM card for config {cfg}', flush=True)
                continue
            card, sp = pickle.load(open(f, 'rb'))['card'], OB.spec(cfg)
            thetas = B.draws(card, samples, 0)
            for i, row in enumerate(OB.trials(ts, BH.PORTIONS)):
                if quick and i >= 25:
                    break
                tr = OB.load_trial(ts, row)
                if 'odom' not in tr.log or tr.log['odom'].t.size < 10:
                    continue
                t_cmd = S.anchor_times(tr.log, tr.truth, 'cmd')
                if t_cmd is None:
                    continue
                g = copy.copy(tr.log)
                g.streams = dict(tr.log.streams, ref=_ref_stream(tr.truth))
                win = [(float(t_cmd) - 1.0, float(g['odom'].t[-1]) - 0.25)]
                for frame in rows:
                    rr = B.scores(card, sp, g, win, B.HORIZONS, B.Q, samples, B.EVERY, pose_stream='odom',
                                  ref_stream='ref' if frame == 'ref' else None, thetas=thetas)
                    for r in rr:
                        r.update(bag=ts, t0=r['t0'] + 1e9 * k, trial=row['trial_id'])
                    rows[frame] += rr
    elif which == 'epsilon':
        from bench import epsilon_heldout as EH
        from lab.data import epsilon as E
        cards = sorted((run / 'real' / 'epsilon').glob('pem_*min.pkl'))
        if not cards:
            raise SystemExit('no Epsilon PEM card in the run')
        card, sp = pickle.load(open(cards[0], 'rb'))['card'], E.spec(EH.CONFIG)
        thetas = B.draws(card, samples, 0)
        rows.pop('own')                                   # the optical pose is both the odometry and the reference
        for k, ts in enumerate(EH.TEST_SESSIONS[:1 if quick else None]):
            for i, row in enumerate(E.trials(ts, [p for p in EH.SCORE_PORTIONS if p != 'failure'])):
                if quick and i >= 25:
                    break
                tr = E.load_trial(ts, row)
                if not EH._usable(tr.log):
                    continue
                g = copy.copy(tr.log)
                g.streams = dict(tr.log.streams, ref=_ref_stream(tr.truth))
                od = g['odom'].t
                win = [(float(od[0]) + 2.0, float(od[-1]) - 0.25)]
                rr = B.scores(card, sp, g, win, B.HORIZONS, B.Q, samples, B.EVERY, pose_stream='odom',
                              ref_stream='ref', thetas=thetas)
                for r in rr:
                    r.update(bag=ts, t0=r['t0'] + 1e9 * k, trial=row['trial_id'])
                rows['ref'] += rr
    for frame, rr in rows.items():
        _write_band_rows(out / f'rows_{which}_on_{which}_{frame}.csv', rr)
        print(f'bands {which} {frame}: {len(rr)} rows', flush=True)


# ------------------------------------------------------------------------------------------------ quality labels
def _quality_init(out):
    from bench import quality as Q
    Q.OUT = Path(out)


def quality(run, mode, seeds, test_seeds=(), procs=4):
    """bench.quality on the given world seeds; sessions cached and results written under RUN/out/quality/<job>.
    labels / hdrift: the bench's own session scorers (Q._score_job / Q._hdrift_job) in a spawn pool whose workers get
    the run's output dir (Q.OUT is a module constant); fit: Q.run_fit (EE and PEM, label-weighted and unweighted)."""
    from multiprocessing import get_context
    from bench import quality as Q
    out = _mk(run / 'out' / 'quality' / f'{mode}_{seeds[0]}_{seeds[-1]}')
    Q.OUT = out
    t = time.time()
    if mode == 'labels':
        with get_context('spawn').Pool(procs, initializer=_quality_init, initargs=(str(out),)) as pool:
            res = pool.map(Q._score_job, [(k, s, None) for s in seeds for k in Q.KINDS], chunksize=1)
            # the pool-frame pose variant (walls from the logged optical stream; same cached sessions)
            res_pool = pool.map(Q._score_job, [(k, s, 'optical') for s in seeds for k in Q.KINDS], chunksize=1)
        (out / 'labels.json').write_text(json.dumps(dict(seeds=list(seeds), kinds=list(Q.KINDS), sessions=res,
                                                         sessions_pool=res_pool, seconds=time.time() - t),
                                                    default=str))
        print(f'labels {seeds}: {len(res)} sessions, {sum(bool(r.get("error")) for r in res)} errors, '
              f'{time.time() - t:.0f} s', flush=True)
    elif mode == 'hdrift':
        with get_context('spawn').Pool(procs, initializer=_quality_init, initargs=(str(out),)) as pool:
            res = pool.map(Q._hdrift_job, list(seeds), chunksize=1)
        (out / 'hdrift.json').write_text(json.dumps(dict(seeds=list(seeds), sessions=res, seconds=time.time() - t),
                                                    default=str))
        print(f'hdrift {seeds}: {sum(len(r["rows"]) for r in res)} windows, {time.time() - t:.0f} s', flush=True)
    elif mode == 'fit':
        Q.run_fit(list(seeds), list(test_seeds), pem=True, tag='final')
        print(f'fit {seeds} -> {test_seeds}: {time.time() - t:.0f} s', flush=True)


# ------------------------------------------------------------------------------------------------ OSL (third party)
def osl(run, pseudo=False, quick=False):
    """OSL BlueROV2 (Heriot-Watt; authors' permission, owner 12-06), strathe's split (25 train runs, 14 runs of 16-02 /
    19-02-2024 held out), as bench/hydroid_osl.py: hydroid_ee (dt 0.1, ProductSim, NSUB substeps), hydroid_pem (the
    product PEM, multistep h = 10 s, 20 s windows; CardSim), hydroid_prior, their *_free variants, and
    bench/osl_protocol.py's baselines (zero_motion, constant_velocity, linear_axis_ee). Per held-out run and model the
    replay squared errors per axis (for skill = 1 - RMSE/RMSE(zero) with run-bootstrap intervals) and the 10 s drift
    of every window are written to RUN/out/osl. ``pseudo`` (dev): train runs only, every 5th train run as the test
    set; quick: 4 fit runs, 2 test runs, PEM 0.5 min / 3 iterations."""
    from bench import hydroid_osl as HO, hydroid_rov as HR, osl_protocol as OP
    from hydroid.est import dataset as DS, fit as F
    from hydroid.model import six as SX
    from lab.data import osl as L
    out = _mk(run / 'out' / 'osl')
    logs = [L.load_run(p) for p in L.list_runs()]
    train = [g for g in logs if not g.meta['heldout_strathe']]
    test = [g for g in logs if g.meta['heldout_strathe']]
    if pseudo:                       # never the held-out dates outside the final set
        test, train = train[::5], [g for i, g in enumerate(train) if i % 5]
    if quick:
        train, test = train[:4], test[:2]
    t0 = time.time()
    sp = HR.osl_spec()
    log, spans = HO.train_log(train)
    info = dict(split='pseudo (train runs only)' if pseudo else HO.SPLIT, quick=quick,
                runs_train=[g.meta['run'] for g in train], runs_test=[g.meta['run'] for g in test])
    f = F.fit(DS.build(log, dt=L.DT), sp, actuator='thrusters')
    info['ee_seconds'] = time.time() - t0
    models = [HR.OslModel(HR.ProductSim(f, dt=L.DT, nsub=HO.NSUB), 'hydroid_ee'),
              HR.OslModel(HR.ProductSim(f, dt=L.DT, nsub=HO.NSUB), 'hydroid_ee_free', feed_orientation=False),
              HR.OslModel(HR.CardSim(SX.Card.prior(sp, dofs=SX.SUBMERGED), sp, dt=L.DT, nsub=HO.NSUB), 'hydroid_prior')]
    minutes, maxiter = (0.5, 3) if quick else (4.0, 300)
    segs = HO.windows(spans, minutes)
    t1 = time.time()
    try:
        card, pi = HR.pem_fit(log, sp, segs, dt=HO.PEM_DT, chunk_s=HO.WIN_S, use_imu=False, maxiter=maxiter,
                              multistep=dict(h=10.0))
        models.insert(1, HR.OslModel(HR.CardSim(card, sp, dt=L.DT, nsub=HO.NSUB), 'hydroid_pem'))
        models.append(HR.OslModel(HR.CardSim(card, sp, dt=L.DT, nsub=HO.NSUB), 'hydroid_pem_free',
                                  feed_orientation=False))
        info.update(pem_seconds=pi['seconds'], pem_iters=pi.get('iters'), pem_message=str(pi.get('message')),
                    pem_minutes_of_data=sum(b - a for a, b in pi.get('used', segs)) / 60,
                    pem_windows_dropped=len(pi.get('dropped', [])))
    except Exception as e:                                                # noqa: BLE001
        info['pem_error'] = f'{type(e).__name__}: {e}'[:500]
        info['pem_seconds'] = time.time() - t1
        print('OSL PEM fit failed:', info['pem_error'], flush=True)
    models += [OP.ZeroMotion(), OP.ConstantVelocity(), OP.LinearAxis().fit(train)]
    print(f'OSL fits {time.time() - t0:.0f} s', flush=True)
    per, dr = [], []
    for g in test:
        v = OP.body_vel(g)
        ss = (v ** 2).sum(0)
        for m in models:
            e = m.replay(g, 0, len(v)) - v
            fin = np.isfinite(e).all(1)
            se = np.where(np.isfinite(e), e, 0.0) ** 2
            for j, ax in enumerate(OP.AXES):
                per.append(dict(run=g.meta['run'], date=g.meta['date'], model=m.name, axis=ax, se=float(se[:, j].sum()),
                                ss=float(ss[j]), n=len(v), n_nonfinite=int((~fin).sum())))
            for k, d in enumerate(OP.drift(m, [g])):
                dr.append(dict(run=g.meta['run'], date=g.meta['date'], model=m.name, window=k, drift10s_m=float(d)))
        print(f'  scored {g.meta["run"]} ({time.time() - t0:.0f} s)', flush=True)
    for name, rows in (('per_run.csv', per), ('drift.csv', dr)):
        with open(out / name, 'w', newline='') as fh:
            w = csv.DictWriter(fh, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    info.update(n_train=len(train), n_test=len(test), seconds=time.time() - t0)
    (out / 'info.json').write_text(json.dumps(info, indent=1, default=str))


# ------------------------------------------------------------------------------------------------ G1 / G2 rows
# Extra comparison rows for the learned prior (G1) and method selection (G2), on the generality and pem_world seeds.
# Enabled per run by --opts '{"prior": "learned"}' / '{"select": "verify"}' (bench/final.py build_jobs); the benches
# are not edited: G1 re-runs them with hydroid.est.fit.fit / hydroid.est.pem.fit defaulting to the other prior, G2
# runs api.identify with select='rules' and with select=<mode> on the same sessions and scores both primaries with the
# bench's own scorer.
G_THREADS = 1


def _prior_default():
    import inspect
    from hydroid.est import fit as F, pem as PEM
    ds = [inspect.signature(f).parameters.get('prior') for f in (F.fit, PEM.fit)]
    if any(d is None for d in ds):
        raise SystemExit('hydroid.est.fit.fit / pem.fit take no prior= in this snapshot (G1 not landed)')
    return 'learned' if ds[0].default == 'learned' else 'default'


def prior_arms(want):
    """(base, variant) priors: the base arm is the snapshot's default (the plain bench run); the variant is ``want``,
    or the other prior when ``want`` already is the default (G1 became the default: the row is then vs the hand-coded
    prior)."""
    if want not in ('learned', 'default'):
        raise SystemExit(f'prior must be learned or default, not {want!r}')
    base = _prior_default()
    return base, (want if want != base else ('default' if base == 'learned' else 'learned'))


def force_prior(prior):
    """Every hydroid.est.fit.fit / hydroid.est.pem.fit call that does not name a prior uses ``prior``."""
    import functools
    from hydroid.est import fit as F, pem as PEM
    if prior == 'learned':
        from hydroid.est import prior_learned as PLD
        try:
            PLD.get()
        except Exception as e:                                                 # noqa: BLE001
            raise SystemExit(f'learned prior not loadable in this snapshot ({type(e).__name__}: {e}); is '
                             f'hydroid/est/data/prior_learned.npz committed?')
    for mod, npos in ((F, 6), (PEM, 99)):                 # F.fit: prior is the 6th positional; PEM.fit: keyword only
        f0 = getattr(mod.fit, '__wrapped__', mod.fit)

        def w(*a, _f0=f0, _n=npos, **kw):
            if len(a) < _n:
                kw.setdefault('prior', prior)
            return _f0(*a, **kw)
        mod.fit = functools.wraps(f0)(w)


def _variant_info(out, **kw):
    out = _mk(out)
    (out / 'variant.json').write_text(json.dumps(kw, indent=1))


def _spawn_many(seeds, jobs, timeout, out, argv_of, on_timeout=None):
    """One subprocess per unit (crash/timeout isolation), ``jobs`` at a time, like bench.generality.run_many."""
    import subprocess
    import sys
    env = dict(os.environ, OMP_NUM_THREADS=str(G_THREADS), OPENBLAS_NUM_THREADS=str(G_THREADS),
               MKL_NUM_THREADS=str(G_THREADS), NUMBA_NUM_THREADS=str(G_THREADS),
               XLA_FLAGS=f'--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads={G_THREADS}')
    todo, running, bad = list(seeds), {}, []
    while todo or running:
        while todo and len(running) < jobs:
            s = todo.pop(0)
            fh = open(out / f'unit_{s}.log', 'w')
            p = subprocess.Popen([sys.executable, '-m', 'bench.final', 'x', *argv_of(s)], stdout=fh,
                                 stderr=subprocess.STDOUT, env=env)
            running[s] = (p, time.time(), fh)
        time.sleep(2)
        for s, (p, t0, fh) in list(running.items()):
            if p.poll() is not None:
                fh.close()
                del running[s]
                print(f'done {s} rc {p.returncode} {time.time() - t0:.0f} s', flush=True)
                if p.returncode:
                    bad.append(s)
            elif time.time() - t0 > timeout:
                p.kill()
                p.wait()
                fh.close()
                del running[s]
                print(f'timeout {s}', flush=True)
                if on_timeout:
                    on_timeout(s, env)
    return bad


# Generated sessions are bit-exact on one machine but NOT across machines (closed-loop chaos amplifies 1e-14 float
# differences), so both arms of a paired comparison run on one host (bench/final.py: same Job.group) and every
# per-unit result records the sha1 of its session arrays; the paired tables pair only matching fingerprints.
def _sha_update(h, x):
    from hydroid.log import Log, Stream
    if isinstance(x, Log):
        for n in sorted(x.streams):
            h.update(f'<{n}>'.encode())
            _sha_update(h, x.streams[n])
    elif isinstance(x, Stream):
        _sha_update(h, x.t)
        _sha_update(h, x.data)
    elif isinstance(x, dict):
        for k in sorted(x, key=str):
            h.update(f'[{k}]'.encode())
            _sha_update(h, x[k])
    elif isinstance(x, (list, tuple)):
        for v in x:
            _sha_update(h, v)
    elif isinstance(x, np.ndarray) and x.dtype != object:
        h.update(f'{x.dtype.str}{x.shape}'.encode())
        h.update(np.ascontiguousarray(x).tobytes())
    elif isinstance(x, (bool, int, float, np.number, str)):
        h.update(repr(x).encode())
    # anything else (vehicle objects, ...) is not session data


def session_sha1(*sessions):
    """sha1 of the session arrays (every Log stream's t and fields, truth dicts, numeric scalars), in order."""
    import hashlib
    h = hashlib.sha1()
    for x in sessions:
        _sha_update(h, x)
    return h.hexdigest()


def hook_sessions(mod, attr='session'):
    """Wrap ``mod.<attr>`` (a session generator) so each returned session's sha1 is appended to the returned list."""
    f0 = getattr(mod, attr)
    shas = []

    def w(*a, **kw):
        out = f0(*a, **kw)
        shas.append(session_sha1(out))
        return out
    setattr(mod, attr, w)
    return shas


def _stamp(path, shas):
    """Add the session fingerprint to a per-unit JSON result."""
    path = Path(path)
    if not path.exists() or not shas:
        return
    rec = json.loads(path.read_text())
    rec['session_sha1'] = session_sha1(*shas) if len(shas) > 1 else shas[0]
    rec['session_sha1_parts'] = list(shas)
    rec['host'] = __import__('socket').gethostname()
    path.write_text(json.dumps(rec, indent=1, default=float))


def _seed(v):
    """A generality config id: an int seed, or a named lab/gen vehicle (lab/gen/named.py NAMED key)."""
    try:
        return int(v)
    except (TypeError, ValueError):
        return str(v)


def gen_source_kw(source, *fns):
    """bench.generality vehicle source: 'world' (world/generate, the default: no keyword) or 'labgen' / 'labgen_named'
    (lab/gen grammar through world/from_labgen.py; the bridge worker's bench.generality switch). The keyword is passed
    only when every function accepts ``source=``; otherwise the job stops (no silent fallback to world vehicles)."""
    if source in (None, '', 'world'):
        return {}
    import inspect
    lack = [getattr(f, '__qualname__', str(f)) for f in fns if 'source' not in inspect.signature(f).parameters]
    if lack:
        raise SystemExit(f'bench.generality has no vehicle source switch for {source!r} ({", ".join(lack)} lack '
                         'source=): the lab/gen bridge (world/from_labgen.py) is not in this snapshot')
    return dict(source=source)


def truncate_session(sess, fit_s):
    """(log, truth, amp) of a generated session cut to its first ``fit_s`` seconds (from the odometry start): the
    G1 fit-budget arm. The session itself is generated in full first (same draws, same fingerprint as the base)."""
    from hydroid.log import Log, Stream
    log, tr, rest = sess[0], sess[1], tuple(sess[2:])
    t0 = log.span()[0]
    t_end = t0 + float(fit_s)
    st = {}
    for k, s_ in log.streams.items():
        m = s_.t <= t_end
        st[k] = Stream(s_.t[m], {kk: np.asarray(v)[m] for kk, v in s_.data.items()})
    tr2 = dict(tr)
    tt = np.asarray(tr.get('t', []), float)
    if tt.size:
        m = tt <= t_end
        for k, v in tr.items():
            if hasattr(v, 'shape') and getattr(v, 'shape', (0,))[:1] == tt.shape:
                tr2[k] = np.asarray(v)[m]
    return (Log(dict(log.meta, fit_budget_s=float(fit_s)), st), tr2, *rest)


def hook_fit_budget(GEN, fit_s):
    """Wrap GEN.session so the FIT session (T == GEN.FIT_S) is truncated to ``fit_s`` s after it is generated (and
    fingerprinted by hook_sessions, which must be installed first): setup check, EE and PEM see only the budget; the
    held-out test session is unchanged. bench/generality.run_one is not modified."""
    inner = GEN.session

    def session(cfg, T, seed, kind, *a, **k):
        out = inner(cfg, T, seed, kind, *a, **k)
        return truncate_session(out, fit_s) if float(T) == float(GEN.FIT_S) else out
    GEN.session = session


def gen_arm(run, seeds, want, jobs, timeout, version, tier='fossen', source='world', fit_s=None):
    """bench.generality configurations, one subprocess each (as bench.generality.run_many: crash/timeout isolation,
    1 BLAS thread, PEM timeout -> rescored without PEM): ``want`` None = the plain run (out/generality), else the G1
    twin with the other prior (out/generality_prior). Each cfg_<seed>.json gets ``session_sha1``."""
    suf = tier_suffix(tier)
    bud = budget_suffix(fit_s)
    if want:
        base, var = prior_arms(want)
        out = _mk(run / 'out' / f'generality_prior{bud}{suf}')
        _variant_info(out, bench='generality', base=base, variant=var, gen_version=version, truth=tier,
                      source=source, fit_s=fit_s)
    else:
        var, out = None, _mk(run / 'out' / f'generality{bud}{suf}')
        _variant_info(out, bench='generality', truth=tier, gen_version=version, source=source, fit_s=fit_s)
    todo = [s for s in seeds if not (out / f'cfg_{s}.json').exists()
            or 'score' not in json.loads((out / f'cfg_{s}.json').read_text())]
    one = lambda s, *x: ['gen_one', '--run-dir', str(run), '--seed', str(s), '--gen-version', str(version),  # noqa
                         '--truth', tier, '--source', source, *(['--prior', var] if var else []),
                         *(['--fit-s', str(fit_s)] if fit_s else []), *x]

    def on_timeout(s, env):                                   # as bench.generality: score what exists without PEM
        import subprocess
        import sys
        subprocess.run([sys.executable, '-m', 'bench.final', 'x', *one(s, '--no-pem')], env=env,
                       stdout=open(out / f'unit_{s}_nopem.log', 'w'), stderr=subprocess.STDOUT)
        f = out / f'cfg_{s}.json'
        rec = json.loads(f.read_text()) if f.exists() else dict(seed=s, status={}, errors={})
        rec['status']['pem'], rec.setdefault('errors', {})['pem'] = 'timeout', f'killed after {timeout} s'
        f.write_text(json.dumps(rec, indent=1, default=float))
    bad = _spawn_many(todo, jobs, timeout, out, one, on_timeout)
    if bad:
        raise SystemExit(f'generality prior={var or "snapshot default"}: configs {bad} failed')


def budget_suffix(fit_s):
    """Output-dir tag of the G1 fit-budget arm: '' (full fit session) or '_b<seconds>'."""
    return f'_b{float(fit_s):g}' if fit_s else ''


def gen_one(run, seed, prior, version, pem=True, tier='fossen', source='world', fit_s=None):
    from bench import generality as GEN
    kw = gen_source_kw(source, GEN.run_one)
    shas = hook_sessions(GEN)
    if fit_s:
        hook_fit_budget(GEN, fit_s)
    if prior:
        force_prior(prior)
    out = run / 'out' / (('generality_prior' if prior else 'generality') + budget_suffix(fit_s) + tier_suffix(tier))
    try:
        GEN.run_one(seed, out=out, pem=pem, version=version, **tier_kw(tier), **kw)
    finally:
        _stamp(out / f'cfg_{seed}.json', shas)


def _arm(log, spec, arm, draws=20, select_kw=None):
    """api.identify with select=<arm>: (result, primary kind, info). ``info['mode']``: the selection's mode ('none' =
    verification deferred to the rules: scored as a tie with the rules arm)."""
    from hydroid import api as API
    t = time.time()
    r = API.identify(log, spec, select=arm, actuator='thrusters', draws=draws, select_kw=select_kw)
    f = r.card.get('fit', {})
    prim = 'pem' if f.get('primary') == 'pem' and r.pem is not None else 'ee'
    sel = (r.meta or {}).get('selection') or {}
    info = dict(primary=prim, why=f.get('primary_why'), seconds=time.time() - t, mode=sel.get('mode'),
                winner=sel.get('winner'), select=sel.get('select'), selection_why=sel.get('why'),
                weights=sel.get('weights'))
    return r, prim, info


def _card_pred(r, spec):
    """The exported single card of an identify Result (card['fit']['primary']: the PEM card or the EE fit), as a
    batched predictor: what a user who takes the card (not the stack) gets."""
    from hydroid.est import select as SEL
    if r.card.get('fit', {}).get('primary') == 'pem' and r.pem is not None:
        return SEL.CardRun(r.pem.card, spec)
    return SEL.EERun(r.fit, len(spec.thrusters))


def _cand_preds(r, spec):
    """{candidate: batched predictor} of every refitted candidate of a selection run with refit='all' (fixed choice
    and oracle-in-hindsight rows)."""
    from hydroid.est import select as SEL
    sel = getattr(r, 'selection', None)
    out = {}
    for n, f in ((sel.fits or {}).items() if sel is not None else ()):
        try:
            p = SEL.runner(SEL.BY_NAME[n], f, spec) if f is not None else None
        except Exception:                                                      # noqa: BLE001
            p = None
        if p is not None:
            out[n] = p
    return out


TIERS = {'fossen': ('fossen', False), 'indep': ('indep', False), 'strong': ('indep', True)}


def tier_kw(tier):
    """bench.generality truth tier: fossen (default world truth), indep (world/indep.py independent truth), strong
    (indep at the upper ends of the sourced ranges, generality.STRONG)."""
    from bench import generality as GEN
    truth, strong = TIERS[tier]
    return dict(truth=truth, knobs='all', overrides=dict(GEN.STRONG) if strong else None)


def tier_suffix(tier):
    return '' if tier == 'fossen' else f'_{tier}'



class _Batched:
    """api.free_run_model predictor on bench.generality's batched interface, with a name."""

    def __init__(self, pred, name):
        self.pred, self.name = pred, name

    def run(self, a_hist, dt, P, eta0, nu0):
        return self.pred.run(a_hist, dt, P, eta0, nu0)


class _Planar:
    """api.free_run_model predictor on bench.boat_scoring's planar interface run(cmd_t, cmd_a, t0, pose0, nu0, t_end)
    -> (t, E (x, y, psi), U (u, v, r)); 2 s of logged commands before t0 warm the delay pipeline, as CardModel."""

    def __init__(self, pred, name, pre=2.0):
        self.pred, self.name, self.pre = pred, name, pre

    def run(self, cmd_t, cmd_a, t0, pose0, nu0, t_end, dt=0.02):
        t = np.arange(t0 - self.pre, t_end + dt / 2, dt)
        idx = np.clip(np.searchsorted(cmd_t, t, side='right') - 1, 0, len(cmd_t) - 1)
        a = np.asarray(cmd_a, float)[idx][None]
        P = int(round(self.pre / dt))
        p0, n0 = np.asarray(pose0, float), np.asarray(nu0, float)
        eta0 = np.array([[p0[0], p0[1], 0, 0, 0, p0[2]]])
        nuv0 = np.array([[n0[0], n0[1], 0, 0, 0, n0[2]]])
        eta = np.asarray(self.pred.run(a, dt, P, eta0, nuv0))[0]               # (K+1, 6) from t0
        E = eta[:, [0, 1, 5]]
        U = np.full_like(E, np.nan)
        return t[P:P + len(E)], E, U

def _modes(mode):
    return [m for m in str(mode).split(',') if m]


def _wide(modes):
    """The arm whose candidates are all refitted (refit='all') and scored: verify_all when run, else the last mode."""
    return 'verify_all' if 'verify_all' in modes else (modes[-1] if modes else None)


def gen_select(run, seeds, mode, jobs, timeout, version, tier='fossen', outdir=None, source='world'):
    """api.identify(select='rules') and select=<each mode> ('verify', 'verify_all', 'learned'; comma list; '' = the
    rules arm only) on the same generality sessions, in one process per config; out/<outdir>/sel_<s>.json
    (default generality_select[_<tier>])."""
    outdir = outdir or f'generality_select{tier_suffix(tier)}'
    out = _mk(run / 'out' / outdir)
    _variant_info(out, bench='generality', base='rules', variant=_modes(mode), gen_version=version, truth=tier,
                  source=source)
    todo = [s for s in seeds if not (out / f'sel_{s}.json').exists()
            or 'score' not in json.loads((out / f'sel_{s}.json').read_text())]
    one = lambda s: ['gen_select_one', '--run-dir', str(run), '--seed', str(s), '--select', mode,   # noqa: E731
                     '--gen-version', str(version), '--truth', tier, '--outdir', outdir, '--source', source]

    def on_timeout(s, env):
        f = out / f'sel_{s}.json'
        rec = json.loads(f.read_text()) if f.exists() else dict(seed=s, status={}, errors={})
        rec['status']['timeout'] = f'killed after {timeout} s'
        f.write_text(json.dumps(rec, indent=1, default=float))
    bad = _spawn_many(todo, jobs, timeout, out, one, on_timeout)
    if bad:
        raise SystemExit(f'generality select={mode} truth={tier}: configs {bad} failed')


def gen_select_one(run, seed, mode, version, tier='fossen', outdir=None, source='world'):
    """Models scored on the held-out session: rules (its primary); per mode the selection's predictor (stack when
    chosen) and the exported single card (<mode>_card); on the widest arm every refitted candidate (cand:<name>)."""
    import traceback
    from bench import generality as GEN
    from bench import epsilon_scoring as S
    from hydroid import check as CK
    from hydroid import api as A
    modes = _modes(mode)
    out = _mk(run / 'out' / (outdir or f'generality_select{tier_suffix(tier)}'))
    path = out / f'sel_{seed}.json'
    rec = dict(seed=_seed(seed), select=modes, truth=tier, source=source, status={}, errors={}, arms={})
    save = lambda: path.write_text(json.dumps(rec, indent=1, default=float))     # noqa: E731
    cfg = GEN.Config(seed, version=version, **tier_kw(tier), **gen_source_kw(source, GEN.Config))
    rec.update(cfg.summary, gen_version=cfg.version)
    fs = GEN.session(cfg, GEN.FIT_S, cfg.fit_seed, 'holds')
    ts = GEN.session(cfg, GEN.TEST_S, cfg.test_seed, 'pilot')
    (flog, _, _), (tlog, ttr, _) = fs, ts
    parts = [session_sha1(fs), session_sha1(ts)]
    rec.update(session_sha1=session_sha1(*parts), session_sha1_parts=parts, host=__import__('socket').gethostname())
    spec_c = cfg.spec                                        # the same setup-check correction as bench.generality
    try:
        spec_c, _ = GEN.corrected_spec(cfg.spec, CK.thrusters(flog, cfg.spec))
    except Exception:                                                          # noqa: BLE001
        rec['errors']['check'] = traceback.format_exc()[-1500:]
    save()
    models = [S.Zero(), S.ConstVel()]
    for arm in ('rules', *modes):
        try:
            wide = arm == _wide(modes)
            r, prim, info = _arm(flog, spec_c, arm, select_kw=dict(refit='all') if wide else None)
            rec['arms'][arm] = info
            rec['status'][arm] = 'ok'
            models.append(GEN.EE6(r.fit.physical(), r.fit.current, f'{arm}_ee', cfg.veh.n_thr))
            models.append(_Batched(A.free_run_model(r, spec_c), arm))     # both arms through the same predictor
            if arm != 'rules':
                models.append(_Batched(_card_pred(r, spec_c), f'{arm}_card'))
            if wide:
                cp = _cand_preds(r, spec_c)
                info['cands_scored'] = sorted(cp)
                models += [_Batched(p, f'cand:{n}') for n, p in cp.items()]
        except Exception:                                                      # noqa: BLE001
            rec['status'][arm] = 'crash'
            rec['errors'][arm] = traceback.format_exc()[-3000:]
        save()
    sc, _, _ = GEN.score(models, tlog, ttr, cfg.sub)
    rec['score'] = {m: {str(h): v for h, v in d.items()} for m, d in sc.items()}
    save()


def pw_prior(run, seed, want):
    base, var = prior_arms(want)
    _variant_info(run / 'out' / 'pem_world_prior', bench='pem_world', base=base, variant=var)
    pem_world(run, seed, prior=var)


def pw_select(run, seed, mode, outdir=None):
    """api.identify(select='rules') and select=<each mode> on the same pem_world sessions (bench.pem_world defaults:
    owner_cat in the basin, 300 s train at seed s, 180 s test at s + 100), the same models as gen_select_one;
    out/<outdir>/pw_select_<s>.json (default pem_world_select)."""
    import traceback
    from bench import boat_scoring as BS, pem_world as PW
    from lab.data import owner_boat as OB
    from hydroid import api as A
    modes = _modes(mode)
    out = _mk(run / 'out' / (outdir or 'pem_world_select'))
    _variant_info(out, bench='pem_world', base='rules', variant=modes)
    sp = OB.spec(10101)
    fs = PW.session('owner_cat', 'basin', 300, seed)
    ts = PW.session('owner_cat', 'basin', 180, seed + 100)
    (log, _, _), (tlog, ttr, _) = fs, ts
    parts = [session_sha1(fs), session_sha1(ts)]
    rec = dict(seed=int(seed), select=modes, status={}, errors={}, arms={}, session_sha1=session_sha1(*parts),
               session_sha1_parts=parts, host=__import__('socket').gethostname(), family='owner_cat')
    models = [BS.Zero(), BS.ConstVel()]
    for arm in ('rules', *modes):
        try:
            wide = arm == _wide(modes)
            r, prim, info = _arm(log, sp, arm, select_kw=dict(refit='all') if wide else None)
            rec['arms'][arm] = info
            rec['status'][arm] = 'ok'
            models.append(BS.Physical(r.fit.physical(), r.fit.current, f'{arm}_ee'))
            models.append(_Planar(A.free_run_model(r, sp), arm))           # both arms through the same predictor
            if arm != 'rules':
                models.append(_Planar(_card_pred(r, sp), f'{arm}_card'))
            if wide:
                cp = _cand_preds(r, sp)
                info['cands_scored'] = sorted(cp)
                models += [_Planar(p, f'cand:{n}') for n, p in cp.items()]
        except Exception:                                                      # noqa: BLE001
            rec['status'][arm] = 'crash'
            rec['errors'][arm] = traceback.format_exc()[-3000:]
    pos, yaw = PW.score(models, tlog, ttr)
    rec['pos'] = {m: {str(h): v for h, v in d.items()} for m, d in pos.items()}
    rec['yaw'] = {m: {str(h): v for h, v in d.items()} for m, d in yaw.items()}
    (out / f'pw_select_{seed}.json').write_text(json.dumps(rec, indent=1, default=float))


# ------------------------------------------------------------------------------------------------ job-entry guard
class FreshBlockError(SystemExit):
    pass


def guard(run, bench, seeds=(), tests=(), source='world'):
    """Job-entry check (bench/final.py also checks at launch): in a final run (<run>/inputs/final_guard.json set
    'final', written by the launcher after the tag check) the source must be clean and contain the method tag, and
    every seed must lie in its declared fresh block (bench.final.FRESH, which must equal the guard file's copy);
    outside a final run no seed may lie in any fresh block. ``bench``: detection | ttr | quality | pem_world |
    generality. Raises FreshBlockError."""
    from bench import final as FN
    f = Path(run) / 'inputs' / 'final_guard.json'
    g = json.loads(f.read_text()) if f.exists() else {}
    fresh = {k: [tuple(b) for b in v] for k, v in FN.FRESH.items()}
    every = [b for v in fresh.values() for b in v]
    ints = [int(v) for v in seeds if str(v).lstrip('-').isdigit()]
    tints = [int(v) for v in tests if str(v).lstrip('-').isdigit()]
    if g.get('set') != 'final':
        hit = [v for v in ints + tints if any(a <= v <= b for a, b in every)]
        if hit:
            raise FreshBlockError(f'{bench}: seeds {hit[:5]} lie in a declared fresh block but this is not a final run '
                                  f'({f} set {g.get("set")!r})')
        return False
    if g.get('dirty') or not g.get('tag_ok'):
        raise FreshBlockError(f'{bench}: final run from a dirty source or without the method tag ({g.get("requested")})')
    if {k: [tuple(b) for b in v] for k, v in g.get('fresh', {}).items()} != fresh:
        raise FreshBlockError(f'{bench}: the guard file\'s fresh blocks differ from this snapshot\'s bench.final.FRESH')

    def need(block, vals):
        bad = [v for v in vals if not any(a <= v <= b for a, b in fresh[block])]
        if bad:
            raise FreshBlockError(f'{bench}: final-run seeds {bad[:5]} outside the declared fresh block {block} '
                                  f'{fresh[block]}')
    if len(ints) != len(list(seeds)) and not (bench == 'generality' and source == 'labgen_named'):
        raise FreshBlockError(f'{bench}: non-integer seeds {list(seeds)[:5]} in a final run')
    if bench == 'detection':
        need('detection', ints)
    elif bench == 'ttr':
        need('ttr', ints)
    elif bench == 'quality':
        need('quality_labels', ints)
        need('quality_test', tints)
    elif bench == 'pem_world':
        need('pem_world', ints)
        need('pem_world_test', [v + int(g.get('pw_test_offset', FN.PW_TEST_OFFSET)) for v in ints])
    elif bench == 'generality':
        if source == 'labgen':
            need('labgen', ints)
        elif source == 'labgen_named':
            names = FN.labgen_named()
            bad = [v for v in seeds if str(v).partition(':')[0] not in names]
            if bad:
                raise FreshBlockError(f'generality: {bad} are not lab/gen/named.py vehicles')
        else:
            raise FreshBlockError('generality: world/generate configurations have no fresh block (seeds >= 41,000 '
                                  'spent); the final H1 runs on lab/gen')
    else:
        raise FreshBlockError(f'{bench}: no declared fresh block')
    return True


def detection_entry(argv):
    """`x detection --run-dir RUN <bench.detection args>`: the job-entry guard, then bench.detection.main."""
    if len(argv) < 3 or argv[1] != '--run-dir':
        raise SystemExit('usage: x detection --run-dir RUN --seeds a:b ...')
    run, rest = Path(argv[2]), list(argv[3:])
    seeds = []
    if '--seeds' in rest:
        lo, hi = map(int, rest[rest.index('--seeds') + 1].split(':'))
        seeds = list(range(lo, hi))
    guard(run, 'detection', seeds)
    from bench import detection as DET
    DET.main(rest)


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'detection':
        return detection_entry(argv)
    ap = argparse.ArgumentParser()
    ap.add_argument('job', choices=('pem_world', 'ttr', 'bags', 'owner_boat', 'owner_boat_pem', 'epsilon', 'd2', 'bands',
                                    'bands_owner_boat', 'bands_epsilon', 'quality', 'osl', 'd1', 'gen_arm',
                                    'gen_one', 'gen_select', 'gen_select_one', 'pw_prior', 'pw_select',
                                    'gen_bands', 'gen_bands_one', 'pw_bands'))
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--seed', type=_seed)
    ap.add_argument('--scenario')
    ap.add_argument('--group', default='')
    ap.add_argument('--backend', default='ee')
    ap.add_argument('--split')
    ap.add_argument('--dataset')
    ap.add_argument('--config')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--mode', choices=('labels', 'hdrift', 'fit'))
    ap.add_argument('--seeds', default='')
    ap.add_argument('--test-seeds', default='')
    ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--pseudo', action='store_true', help='osl: train runs only (dev)')
    ap.add_argument('--fold', choices=('A', 'B', *map(str, range(D2_FOLDS))), help='d1: A|B; d2: chronological 0..4')
    ap.add_argument('--synthetic', action='store_true', help='d1: synthetic D1-schema runs (dev)')
    ap.add_argument('--real-final', action='store_true', help='d1: the real set (final set only)')
    ap.add_argument('--prior', help='G1 rows: learned|default (the arm compared with the snapshot default)')
    ap.add_argument('--select', help='G2 rows: verify|verify_all|learned, or a comma list (each vs select=rules)')
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--timeout', type=float, default=4200)
    ap.add_argument('--gen-version', type=int, default=2)
    ap.add_argument('--no-pem', action='store_true')
    ap.add_argument('--truth', default='fossen', choices=sorted(TIERS), help='generality truth tier')
    ap.add_argument('--outdir', default=None, help='G2 / repro output dir under <run>/out')
    ap.add_argument('--fit-s', type=float, default=None, help='G1 fit budget: the fit session cut to its first s')
    ap.add_argument('--source', default='world', choices=('world', 'labgen', 'labgen_named'),
                    help='generality vehicles: world/generate or lab/gen (bridge switch)')
    a = ap.parse_args(argv)
    run = Path(a.run_dir).resolve()
    ints = lambda v: [x for x in str(v or '').split(',') if x]                  # noqa: E731
    if a.job in ('pem_world', 'pw_prior', 'pw_select', 'pw_bands'):
        guard(run, 'pem_world', [a.seed])
    elif a.job == 'ttr':
        guard(run, 'ttr', [a.seed])
    elif a.job == 'quality':
        guard(run, 'quality', ints(a.seeds), ints(a.test_seeds))
    elif a.job in ('gen_arm', 'gen_select', 'gen_bands'):
        guard(run, 'generality', ints(a.seeds), source=a.source)
    elif a.job in ('gen_one', 'gen_select_one', 'gen_bands_one'):
        guard(run, 'generality', [a.seed], source=a.source)
    if a.job == 'pem_world':
        pem_world(run, a.seed, a.quick)
    elif a.job == 'ttr':
        ttr(run, a.scenario, a.seed, [g for g in a.group.split(',') if g], a.backend)
    elif a.job == 'bags':
        bags(run, a.split, a.quick)
    elif a.job == 'owner_boat':
        owner_boat(run, a.quick)
    elif a.job == 'owner_boat_pem':
        owner_boat_pem(run, int(a.config), a.quick)
    elif a.job == 'epsilon':
        epsilon(run, a.quick)
    elif a.job == 'd2':
        d2(run, a.dataset, a.quick, None if a.fold is None else int(a.fold))
    elif a.job == 'bands':
        bands(run, a.quick)
    elif a.job == 'bands_owner_boat':
        bands_corpus(run, 'owner_boat', a.quick)
    elif a.job == 'bands_epsilon':
        bands_corpus(run, 'epsilon', a.quick)
    elif a.job == 'quality':
        ints = lambda x: [int(v) for v in x.split(',') if v]      # noqa: E731
        quality(run, a.mode, ints(a.seeds), ints(a.test_seeds), a.procs)
    elif a.job == 'osl':
        osl(run, a.pseudo, a.quick)
    elif a.job == 'd1':
        from bench import d1_external as D1X
        D1X.job(run, a.fold, synthetic=a.synthetic, quick=a.quick, real_final=a.real_final)
    elif a.job == 'gen_arm':
        gen_arm(run, [_seed(v) for v in a.seeds.split(',') if v], a.prior, a.jobs, a.timeout, a.gen_version, a.truth,
                a.source, a.fit_s)
    elif a.job == 'gen_select':
        gen_select(run, [_seed(v) for v in a.seeds.split(',') if v], a.select or '', a.jobs, a.timeout, a.gen_version,
                   a.truth, a.outdir, a.source)
    elif a.job == 'gen_one':
        gen_one(run, a.seed, a.prior, a.gen_version, pem=not a.no_pem, tier=a.truth, source=a.source, fit_s=a.fit_s)
    elif a.job == 'gen_select_one':
        gen_select_one(run, a.seed, a.select or '', a.gen_version, a.truth, a.outdir, a.source)
    elif a.job == 'gen_bands':
        from bench import bands_gen as BG
        BG.gen_bands(run, [_seed(v) for v in a.seeds.split(',') if v], a.jobs, a.timeout, a.gen_version, a.truth,
                     a.source, a.quick)
    elif a.job == 'gen_bands_one':
        from bench import bands_gen as BG
        BG.gen_bands_one(run, a.seed, a.gen_version, a.truth, a.source, a.quick)
    elif a.job == 'pw_bands':
        from bench import bands_gen as BG
        BG.pw_bands(run, a.seed, a.quick)
    elif a.job == 'pw_prior':
        pw_prior(run, a.seed, a.prior)
    elif a.job == 'pw_select':
        pw_select(run, a.seed, a.select or '', a.outdir)


if __name__ == '__main__':
    main()
