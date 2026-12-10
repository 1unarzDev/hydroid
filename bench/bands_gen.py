"""H5: are hydroid's error bands honest on the final sets? Split-conformal 1/3/10 s position-band coverage at the
nominal q = 0.90 (hydroid.est.bands: posterior ensemble q-radius x a per-horizon conformal scale), with the raw
posterior band (scale 1) as the contrast.

Calibration split = the product's (hydroid.est.bands.holdout / calibrate): the scale comes from windows of the
session's OWN log that the fit did not see, scored in the vehicle's own odometry (never truth):
  world sets (pem_world, generality / lab/gen vehicles): the PEM card is refitted on the first 75 % of the fit session
      (bands.holdout(frac=0.25): the last quarter is held back), with the run's own settings (pem_world: ms 6, 80
      iterations; generality: PEM_KW after the setup check's corrected description); the held-back quarter
      calibrates; coverage is scored on the held-out test session against world truth (start pose and reference
      from truth: 'ref') and in its own odometry ('own'). The EE warm start uses the whole fit session (warm start
      only, as bench/band_coverage.py world).
  D1 (real, no refit): the 2-fold job's PEM card (fit on 6 min of 20 s windows of the fit fold); calibration on the
      fit fold's windows the fit did not use (gaps >= 14 s, as the D2 band rows); coverage on every run of the other
      fold, start pose and reference = the dataset's pose (the only pose there is).
Rows per anchor (unit, t0, horizon, dist, r_q, frame) go to <run>/out/bands/h5_*.csv; bench/final_tables.py
``h5_bands`` makes the tables (scale per unit from its own calibration rows, coverage pooled over units, cluster
bootstrap by unit, 10k resamples).

The generality rows come from a post-hoc job (bench.final x gen_bands) that regenerates the configuration's sessions
on the same host as its gen_arm shard (Job.group; session_sha1 recorded and compared with cfg_<seed>.json):
bench/generality.run_one is not touched.
"""
from __future__ import annotations

import csv
import json
import socket
import time
import traceback
from pathlib import Path

import numpy as np

ROW_KEYS = ['unit', 'family', 'frame', 't0', 'horizon', 'dist', 'r_q']
HOLD_FRAC = 0.25           # hydroid.est.bands.holdout default: the last quarter of the fit data calibrates
MIN_GAP_S = 14.0           # a calibration window must hold a 10 s horizon after the 1 s lead (as the D2 band rows)


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, ROW_KEYS, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def read_rows(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ('t0', 'horizon', 'dist', 'r_q'):
            r[k] = float(r[k])
    return rows


def unused_windows(spans, used, min_s=MIN_GAP_S, lead=2.5, tail=0.25):
    """Parts of ``spans`` (fit-fold runs) not covered by the fit's ``used`` windows, each >= ``min_s`` long."""
    out = []
    for a0, b0 in spans:
        a, b = a0 + lead, b0 - tail
        cur = a
        for u0, u1 in sorted(used):
            if u1 <= cur or u0 >= b:
                continue
            if u0 - cur >= min_s:
                out.append((cur, u0))
            cur = max(cur, u1)
        if b - cur >= min_s:
            out.append((cur, b))
    return out


def _tag(rows, unit, family, frame):
    for r in rows:
        r.update(unit=str(unit), family=family, frame=frame)
    return rows


def holdout_rows(card_fit, sp, flog, tlog, ttr, unit, family, samples=None, every=None):
    """World session pair -> band rows. ``card_fit(windows)`` fits the PEM card on the given fit windows (the run's own
    settings). Fit windows / calibration windows from bands.holdout on the fit span (3 s settle, 0.5 s tail)."""
    import copy
    from bench import band_coverage as BC
    from hydroid.est import bands as B
    samples = samples or B.SAMPLES
    every = every or B.EVERY
    a, b = flog.span()
    fit_w, cal_w = B.holdout([(a + 3.0, b - 0.5)], HOLD_FRAC)
    t = time.time()
    card = card_fit(fit_w)
    info = dict(fit_windows=fit_w, cal_windows=cal_w, refit_seconds=time.time() - t)
    th = B.draws(card, samples, 0)
    cal = B.scores(card, sp, flog, cal_w, B.HORIZONS, B.Q, samples, every, pose_stream='odom', thetas=th)
    tl = copy.copy(tlog)
    tl.streams = dict(tlog.streams, ref=BC._truth_stream(ttr))
    ta, tb = tlog.span()
    win = [(ta + 3.0, tb - 0.5)]
    ref = B.scores(card, sp, tl, win, B.HORIZONS, B.Q, samples, every, pose_stream='odom', ref_stream='ref', thetas=th)
    own = B.scores(card, sp, tl, win, B.HORIZONS, B.Q, samples, every, pose_stream='odom', thetas=th)
    rows = _tag(cal, unit, family, 'cal') + _tag(ref, unit, family, 'ref') + _tag(own, unit, family, 'own')
    info.update(n={f: sum(r['frame'] == f for r in rows) for f in ('cal', 'ref', 'own')},
                seconds=time.time() - t)
    return rows, info


# ------------------------------------------------------------------------------------------------ pem_world
def pw_bands(run, seed, quick=False):
    """pem_world sessions (owner_cat, basin, 300 s train at seed, 180 s test at seed + 100): product holdout refit,
    rows -> out/bands/h5_pem_world_<seed>.csv (+ .json with windows, fingerprints)."""
    from bench import final_jobs as FJ, pem_world as PW
    from hydroid.est import dataset as D, fit as F, pem as PEM
    from lab.data import owner_boat as OB
    out = FJ._mk(Path(run) / 'out' / 'bands')
    sp = OB.spec(10101)
    fs = PW.session('owner_cat', 'basin', 300, seed)
    ts = PW.session('owner_cat', 'basin', 180, seed + 100)
    (log, _, _), (tlog, ttr, _) = fs, ts
    ph = F.fit(D.build(log), sp, actuator='thrusters').physical()
    iters = 3 if quick else 80

    def fit(w):
        return PEM.fit(log, sp, w, pose_stream='odom', r_imu=np.array([-0.06, 0.10, -0.10]), theta0=ph,
                       maxiter=iters, multistep=dict(h=6.0, b='zero')).card
    rows, info = holdout_rows(fit, sp, log, tlog, ttr, seed, 'owner_cat', samples=8 if quick else None)
    write_rows(out / f'h5_pem_world_{seed}.csv', rows)
    parts = [FJ.session_sha1(fs), FJ.session_sha1(ts)]
    (out / f'h5_pem_world_{seed}.json').write_text(json.dumps(dict(
        seed=seed, host=socket.gethostname(), session_sha1=FJ.session_sha1(*parts), session_sha1_parts=parts,
        quick=quick, **info), indent=1, default=float))


# ------------------------------------------------------------------------------------------------ generality
def gen_bands_one(run, seed, version, tier='fossen', source='world', quick=False):
    """One generality configuration (world/generate or lab/gen): regenerate its sessions (same host as its gen_arm
    shard), setup check -> corrected description, EE warm start, PEM refit on the product holdout, band rows ->
    out/bands_gen<suf>/h5_<seed>.csv; status in h5_<seed>.json (fin-steered vehicles: 'unsupported', no rows)."""
    from bench import final_jobs as FJ, generality as GEN
    from hydroid import check as CK
    from hydroid.est import dataset as D, fit as F, pem as PEM
    run = Path(run)
    out = FJ._mk(run / 'out' / f'bands_gen{FJ.tier_suffix(tier)}')
    rec = dict(seed=FJ._seed(seed), truth=tier, source=source, host=socket.gethostname(), status='started')
    path = out / f'h5_{seed}.json'
    save = lambda: path.write_text(json.dumps(rec, indent=1, default=float))     # noqa: E731
    try:
        cfg = GEN.Config(seed, version=version, **FJ.tier_kw(tier), **FJ.gen_source_kw(source, GEN.Config))
        fam = cfg.summary.get('family', '')
        rec.update(family=fam, submerged=bool(cfg.sub))
        fs = GEN.session(cfg, GEN.FIT_S, cfg.fit_seed, 'holds')
        ts = GEN.session(cfg, GEN.TEST_S, cfg.test_seed, 'pilot')
        (flog, ftr, _), (tlog, ttr, _) = fs, ts
        parts = [FJ.session_sha1(fs), FJ.session_sha1(ts)]
        rec.update(session_sha1=FJ.session_sha1(*parts), session_sha1_parts=parts)
        base = run / 'out' / f'generality{FJ.tier_suffix(tier)}' / f'cfg_{seed}.json'
        if base.exists():
            rec['session_match_gen_arm'] = json.loads(base.read_text()).get('session_sha1') == rec['session_sha1']
        if cfg.veh.n_srv:
            rec['status'] = 'unsupported'
            rec['error'] = 'the six.Card has no control surfaces (fin-steered vehicle)'
            save()
            return
        spec_c, _ = GEN.corrected_spec(cfg.spec, CK.thrusters(flog, cfg.spec))
        ph = F.fit(D.build(flog), spec_c, actuator='thrusters').physical()
        r_imu = GEN.imu_lever(cfg, spec_c)          # described CG, never the true one (audit 12-07)
        kw = dict(GEN.PEM_KW, maxiter=3) if quick else GEN.PEM_KW

        def fit(w):
            return PEM.fit(flog, spec_c, w, pose_stream='odom', r_imu=r_imu, theta0=ph, **kw).card
        rows, info = holdout_rows(fit, spec_c, flog, tlog, ttr, seed, fam, samples=8 if quick else None)
        write_rows(out / f'h5_{seed}.csv', rows)
        rec.update(status='ok', quick=quick, **info)
    except Exception:                                                          # noqa: BLE001
        rec['status'] = 'crash'
        rec['error'] = traceback.format_exc()[-3000:]
    save()


def gen_bands(run, seeds, jobs, timeout, version, tier='fossen', source='world', quick=False):
    """gen_bands_one per configuration, one subprocess each (crash/timeout isolation, as gen_arm)."""
    from bench import final_jobs as FJ
    run = Path(run)
    out = FJ._mk(run / 'out' / f'bands_gen{FJ.tier_suffix(tier)}')
    todo = [s for s in seeds if not (out / f'h5_{s}.json').exists()
            or json.loads((out / f'h5_{s}.json').read_text()).get('status') not in ('ok', 'unsupported')]
    one = lambda s: ['gen_bands_one', '--run-dir', str(run), '--seed', str(s), '--gen-version', str(version),  # noqa
                     '--truth', tier, '--source', source, *(['--quick'] if quick else [])]

    def on_timeout(s, env):
        f = out / f'h5_{s}.json'
        rec = json.loads(f.read_text()) if f.exists() else dict(seed=s)
        rec.update(status='timeout', error=f'killed after {timeout} s')
        f.write_text(json.dumps(rec, indent=1, default=float))
    bad = FJ._spawn_many(todo, jobs, timeout, out, one, on_timeout)
    if bad:
        raise SystemExit(f'generality bands truth={tier}: configs {bad} failed')


# ------------------------------------------------------------------------------------------------ D1
def d1_rows(card, sp, log, spans, used, te, fold, out, quick=False):
    """D1 band rows of one fold's PEM card: calibration on the fit fold's unused windows, coverage on each test run."""
    from hydroid.est import bands as B
    from hydroid.log import Log, Stream
    samples = 8 if quick else B.SAMPLES
    th = B.draws(card, samples, 0)
    cal_w = unused_windows(spans, used)
    rows = _tag(B.scores(card, sp, log, cal_w, B.HORIZONS, B.Q, samples, B.EVERY, pose_stream='odom', thetas=th),
                f'fit{fold}', 'd1', 'cal')
    for r in te:
        g = Log({'run': r['run']}, {'odom': Stream(r['t'], {'pos': r['X'][:, :3], 'rpy': r['X'][:, 3:6]}),
                                    'thrusters': Stream(r['t'], {'a': r['U']})})
        win = [(float(r['t'][0]) + 2.5, float(r['t'][-1]) - 0.25)]
        if win[0][1] - win[0][0] < MIN_GAP_S:
            continue
        rows += _tag(B.scores(card, sp, g, win, B.HORIZONS, B.Q, samples, B.EVERY, pose_stream='odom', thetas=th),
                     r['run'], 'd1', 'ref')
    write_rows(Path(out) / f'h5_d1_fit{fold}.csv', rows)
    return dict(cal_windows=cal_w, n_cal=sum(r['frame'] == 'cal' for r in rows),
                n_test=sum(r['frame'] == 'ref' for r in rows))
