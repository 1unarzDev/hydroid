"""Detection benchmark on the world: can hydroid.check find thruster setup errors, and does it beat ArduSub
MOTORDETECT?

Cases: vehicles (owner_cat, bluerov2_heavy, epsilon_auv) x fault draws (world.faults.draw, seeds; plus healthy
vehicles for false alarms) x data sources x sensor suites:
  pulses   the tool drives: one channel at a time, +a / off / -a / off (2 s on, 2 s off), twice, a gentle depth and
           attitude hold for submerged vehicles (through the described allocation)
  manual   manual-like driving: random wrench steps (1-4 s) on the actuated axes plus an operator pulling back
           towards the pool centre / start heading / depth (the operator looks at the vehicle: world truth), mixed
           through the description's allocation and the stack's thrust law
  motordetect  ArduSub MOTORDETECT (bench/baselines/motordetect.py), stock and tuned, on the same faulty vehicle
Suites: each vehicle's own stack (owner_boat, bluerov2_ardusub, epsilon) and mocap_only (no IMU: pose-derived
accelerations).

Truth labels per channel come from the Faults (scorer only). Scored types: reversed, permuted, dead, derated
(gain <= 0.85; 0.85-0.95 don't care), misoriented (axis moved >= 7 deg; 2-7 deg don't care), dropout (window
overlapping >= 1 s of non-zero command). Body faults (CG, buoyancy) are always drawn and act as nuisance.

    .venv/bin/python -m bench.detection [--quick] [--seeds 0:12] [--dev]

Dev seeds (method tuning) are 1000+; reported numbers use seeds 0+ (held out from the last method change).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from world import describe as WD, faults as WF, logs as WL, plant as WP, pool as WPool, vehicles as WV  # noqa: E402
from bench.baselines import motordetect as MD  # noqa: E402
from hydroid import check  # noqa: E402
from hydroid.check import segment as CH  # noqa: E402

RESULTS = ROOT / 'results'
VEHICLES = {
    # vehicle: (pool, start depth, own suite, pulse amplitude, manual duration s)
    'owner_cat': ('backyard', 0.0, 'owner_boat', 0.5, 180.0),
    'bluerov2_heavy': ('tank', 1.0, 'bluerov2_ardusub', 0.4, 180.0),
    'epsilon_auv': ('small', 1.0, 'epsilon', 0.6, 180.0),
}
TYPES = ('reversed', 'permuted', 'dead', 'derated', 'misoriented')
DT = 0.02
ON_S, OFF_S, REPS = 2.0, 2.0, 2


# ----------------------------------------------------------------------------- truth labels (scorer)
def channel_labels(f: WF.Faults, veh):
    """Per command channel: set of fault labels, set of don't-care labels."""
    n = veh.n_thr
    chan = f.channel_of(n)
    phys = {int(chan[i]): i for i in range(n)}
    sign, gain = f.thruster_sign(n), f.thruster_gain(n)
    out = []
    for c in range(n):
        i = phys[c]
        lab, dc = set(), set()
        if i != c:
            lab.add('permuted')
        if i in f.dead:
            lab.add('dead')
            dc |= {'reversed', 'misoriented', 'derated'}
        else:
            if sign[i] < 0:
                lab.add('reversed')
            g = gain[i]
            if g <= 0.85:
                lab.add('derated')
            elif g < 0.95:
                dc.add('derated')
            if g <= 0.12:
                lab.add('dead')
            d0 = np.asarray(veh.thrusters[i].dir, float)
            d0 /= np.linalg.norm(d0)
            d1 = f.thruster_rotation(i) @ d0
            ang = np.degrees(np.arccos(np.clip(d0 @ d1, -1, 1)))
            if ang >= 7.0:
                lab.add('misoriented')
            elif ang > 2.0:
                dc.add('misoriented')
        out.append((lab, dc))
    return out


def dropout_truth(f: WF.Faults, cmd_t, cmd_a, min_on_s=1.0):
    """Dropout windows that overlap >= min_on_s of non-zero command (the detectable ones)."""
    out = []
    on = np.any(np.abs(cmd_a) > 0.02, axis=1)
    for w in f.dropouts:
        m = (cmd_t >= w[0]) & (cmd_t < w[1]) & on
        if m.sum() * DT >= min_on_s:
            out.append((float(w[0]), float(w[1])))
    return out


def score_channels(verdicts, labels):
    """Rows (type, tp, fp, fn) contributions for one run. verdicts: list of verdict strings per channel; a verdict
    in the channel's don't-care set counts neither way."""
    rows = {t: [0, 0, 0] for t in TYPES + ('any',)}
    for v, (lab, dc) in zip(verdicts, labels):
        for t in TYPES:
            if v == t and t in lab:
                rows[t][0] += 1
            elif v == t and t not in dc:
                rows[t][1] += 1
            if t in lab and v != t:
                rows[t][2] += 1
        bad = v not in ('ok', 'inconclusive', 'untested')
        if bad and lab:
            rows['any'][0] += 1
        elif bad and not lab and not dc:
            rows['any'][1] += 1
        if lab and not bad:
            rows['any'][2] += 1
    return rows


def score_dropouts(flagged, truth):
    """(tp, fp, fn): a true window is found if any flagged window overlaps it; a flagged window overlapping no true
    window is a false alarm."""
    tp = sum(any(a < w1 and b > w0 for a, b in flagged) for w0, w1 in truth)
    fp = sum(not any(a < w1 and b > w0 for w0, w1 in truth) for a, b in flagged)
    return tp, fp, len(truth) - tp


def md_verdicts(status):
    return ['reversed' if s == 'reversed' else ('failed' if s == 'failed' else s) for s in status]


# ----------------------------------------------------------------------------- driving programs
_PINV = {}


def _alloc(spec, wrench, axes):
    A = spec.allocation()
    k = (A.tobytes(), tuple(axes))
    if k not in _PINV:
        _PINV[k] = np.linalg.pinv(A[list(axes)])
    return _PINV[k] @ np.asarray(wrench)[list(axes)]


def _hold(spec, st, ref, veh, axes_hold):
    """Operator/tool hold wrench (N, N m) on the given axes from the true state (world side). Gains are scaled by
    each axis' actuator reach (a fraction of full authority per unit error), so a vehicle with strong thrusters and
    small inertia (BlueROV2 Heavy: one 0.4 pulse on a vectored thruster rolls it 20-30 deg) is actually held."""
    from world.sensors import quat_to_R
    R = quat_to_R(st['q'][None])[0]
    nu = st['nu']
    reach = _reach(spec)
    w = np.zeros(6)
    e_pos_b = R.T @ (np.asarray(ref['pos']) - st['pos'])
    rpy = np.array([np.arctan2(R[2, 1], R[2, 2]), -np.arcsin(np.clip(R[2, 0], -1, 1)), np.arctan2(R[1, 0], R[0, 0])])
    epsi = (ref['psi'] - rpy[2] + np.pi) % (2 * np.pi) - np.pi
    for k in (0, 1):
        if k in axes_hold:
            w[k] = reach[k] * (0.15 * e_pos_b[k] - 0.3 * nu[k])
    if 2 in axes_hold:                         # depth PID (positively buoyant vehicles need a steady push)
        ez = float(ref['pos'][2] - st['pos'][2])
        ref['iz'] = float(np.clip(ref.get('iz', 0.0) + ez * DT, -3.0, 3.0))
        w[:3] += R.T @ np.array([0.0, 0.0, reach[2] * (0.3 * ez + 0.05 * ref['iz'])])
        w[2] -= reach[2] * 0.2 * nu[2]
    if 3 in axes_hold:
        w[3] = reach[3] * (0.3 * -rpy[0] - 0.05 * nu[3])
    if 4 in axes_hold:
        w[4] = reach[4] * (0.3 * -rpy[1] - 0.05 * nu[4])
    if 5 in axes_hold:
        w[5] = reach[5] * (0.15 * epsi - 0.05 * nu[5])
    return np.clip(w, -0.6 * reach, 0.6 * reach)


_REACH = {}


def _reach(spec):
    k = spec.allocation().tobytes()
    if k not in _REACH:
        _REACH[k] = np.asarray(spec.actuators().reach(), float)
    return _REACH[k]


def _to_pwm(spec, pm, T):
    a = WD.thrust_to_command(T, spec, pm.thrust_law)
    return a, pm.pwm(a)


def drive(vname, faults, source, seed, duration=None, quick=False):
    """Run the plant; returns (truth, command records, spec, pool, plant)."""
    pool_name, z0, _, amp, dur_manual = VEHICLES[vname]
    veh = WV.load(vname)
    pm = WD.nominal_pwm_map(veh)
    P = WPool.preset(pool_name)
    spec = WD.describe(veh, pool=P)
    lo, hi = P.extent
    c = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, z0])
    rng = np.random.default_rng([seed, 7])
    psi0 = float(rng.uniform(-np.pi, np.pi))
    pl = WP.Plant(veh, P, faults=faults, seed=seed, pos=tuple(c), rpy=(0.0, 0.0, psi0))
    n = veh.n_thr
    sub = not veh.surface
    ref = {'pos': c, 'psi': psi0}
    # attitude hold only on axes the vehicle can actuate (Epsilon has ~no pitch authority: holding pitch would
    # saturate the horizontals and pin the vehicle to a wall)
    reach = spec.actuators().reach()
    att = tuple(k for k in (3, 4) if sub and reach[k] > 0.1 * reach[3:].max())
    hold_axes = ((0, 1, 2) + att) if sub else ()        # submerged pulses: station keeping keeps it off the walls
    cmds = []
    if source == 'pulses':
        reps = 1 if quick else REPS
        per = 2 * (ON_S + OFF_S)
        T = n * per * reps + 2.0
        for k in range(int(T / DT)):
            t = k * DT
            a = np.zeros(n)
            kk = int(t // per)
            j = kk % n
            ph = t - kk * per
            if t < n * per * reps:
                if ph < ON_S:
                    a[j] = amp
                elif ON_S + OFF_S <= ph < 2 * ON_S + OFF_S:
                    a[j] = -amp
            if sub:
                Th = _alloc(spec, _hold(spec, pl.state, ref, veh, hold_axes), hold_axes)
                ah, _ = _to_pwm(spec, pm, Th)
                a = np.clip(a + ah, -1, 1)
            pwm = pm.pwm(a)
            pl.step(pwm, DT)
            cmds.append(dict(t=t, pwm=pwm))
    elif source == 'manual':
        T = (duration or dur_manual) * (0.5 if quick else 1.0)
        axes = (0, 1, 2, 5) if sub else (0, 1, 5)
        exc = np.zeros(6)
        t_next = 0.0
        for k in range(int(T / DT)):
            t = k * DT
            if t >= t_next:
                exc = np.zeros(6)
                for ax in axes:
                    if rng.random() < 0.7:
                        exc[ax] = rng.uniform(-0.45, 0.45) * reach[ax]
                t_next = t + rng.uniform(1.0, 4.0)
            w = exc + _hold(spec, pl.state, ref, veh, axes + att)
            Th = _alloc(spec, w, axes + att)
            a, pwm = _to_pwm(spec, pm, Th)
            pl.step(pwm, DT)
            cmds.append(dict(t=t, pwm=pwm))
    else:
        raise ValueError(source)
    return pl.truth(), cmds, spec, P, pl


P_HEADING_ASV = 0.25   # estimator heading fault (world.logs.HeadingFault) on ASV sessions, healthy or not


def draw_faults(n, seed, healthy, asv=False):
    ph = P_HEADING_ASV if asv else 0.0
    if healthy:
        f = WF.draw(n, seed, p_sign=0, p_rot=0, p_perm=0, p_dead=0, p_derate=0, p_dropout=0, p_heading=ph)
    else:
        f = WF.draw(n, seed, p_sign=0.12, p_rot=0.15, p_perm=0.12, p_dead=0.05, p_derate=0.15, p_dropout=0.25,
                    session_s=150.0, p_heading=ph)
    return f


# ----------------------------------------------------------------------------- one case
import os  # noqa: E402
CACHE = Path(os.environ.get('HYDROID_DET_CACHE', Path.home() / '.cache/hydroid-scratch/detection'))


def _key(cs, suite, quick):
    return f'{cs.vehicle}_s{cs.seed}_h{int(cs.healthy)}_{cs.source}_{suite}{"_q" if quick else ""}'


def case_log(cs, f, quick=False, suites=None):
    """The case's Log (cached on disk; one simulation serves every suite of the same drive), command times and
    normalised commands, and the description."""
    from hydroid.log import Log
    CACHE.mkdir(parents=True, exist_ok=True)
    suites = suites or [VEHICLES[cs.vehicle][2], 'mocap_only']
    if cs.suite not in suites:
        suites = suites + [cs.suite]
    path = CACHE / (_key(cs, cs.suite, quick) + '.npz')
    cpath = CACHE / (_key(cs, 'cmd', quick) + '.npz')
    veh = WV.load(cs.vehicle)
    spec = WD.describe(veh, pool=WPool.preset(VEHICLES[cs.vehicle][0]))
    if not path.exists() or not cpath.exists():
        truth, cmds, spec, P, pl = drive(cs.vehicle, f, cs.source, cs.seed, quick=quick)
        ct = np.array([c_['t'] for c_ in cmds])
        pw = np.array([c_['pwm'] for c_ in cmds], float)
        np.savez_compressed(cpath, t=ct, pwm=pw)
        for su in suites:
            lg = WL.make_log(truth, cmds, su, seed=cs.seed, pool=P,
                             heading_fault=f.heading_fault if su != 'mocap_only' else None)
            lg.save(CACHE / (_key(cs, su, quick) + '.npz'))
        del truth
    z = np.load(cpath)
    return Log.load(path), z['t'], (z['pwm'] - 1500.0) / 400.0, spec

@dataclass
class Case:
    vehicle: str
    seed: int
    healthy: bool
    source: str
    suite: str


def run_case(cs: Case, quick=False):
    veh = WV.load(cs.vehicle)
    f = draw_faults(veh.n_thr, cs.seed, cs.healthy, asv=VEHICLES[cs.vehicle][2] == 'owner_boat')
    labels = channel_labels(f, veh)
    row = dict(vehicle=cs.vehicle, seed=cs.seed, healthy=int(cs.healthy), source=cs.source, suite=cs.suite,
               faults=json.dumps(f.describe(), default=str))
    t0 = time.time()
    if cs.source.startswith('motordetect'):
        pool_name, z0, *_ = VEHICLES[cs.vehicle]
        P = WPool.preset(pool_name)
        spec = WD.describe(veh, pool=P)
        lo, hi = P.extent
        c = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, z0)
        pl = WP.Plant(veh, P, faults=f, seed=cs.seed, pos=c)
        tuned = cs.source == 'motordetect_tuned'
        sc, ts, fr = _tuned(cs.vehicle)
        res = MD.run(pl, spec, seed=cs.seed, tuned=tuned, threshold_scale=sc, thrust_s=ts, factor_frac=fr)
        verd = md_verdicts(res.status)
        # ROC points of the baseline: the same unit re-run with its gyro thresholds x MD_SWEEP (MOTORDETECT has no
        # continuous score; its thresholds are the only knob that moves its operating point)
        base = sc if tuned else 1.0
        sweep = {f'{m:g}': md_verdicts(md_run(veh, f, cs.vehicle, cs.seed, tuned, base * m, ts, fr).status)
                 for m in MD_SWEEP}
        row.update(pool_s=round(res.duration_s, 1), verdicts=json.dumps(verd), drop_tp=0, drop_fp=0, drop_fn=0,
                   md_sweep=json.dumps(sweep))
    else:
        log, ct, ca, spec = case_log(cs, f, quick)
        res = check.thrusters(log, spec)
        verd = [v.verdict for v in res.verdicts]
        hl = CH.segment_health(log, spec, res=res)
        flagged = [(w.t0, w.t1) for w in hl.dropouts]
        dtruth = dropout_truth(f, ct, ca)
        tp, fp, fn = score_dropouts(flagged, dtruth)
        fit = res.meta['fit']
        row.update(pool_s=round(float(ct[-1]), 1), verdicts=json.dumps(verd), drop_tp=tp, drop_fp=fp, drop_fn=fn,
                   delay=fit.delay, post_ok=json.dumps(_post_ok(res)),
                   gains=json.dumps([round(v.gain, 2) for v in res.verdicts]),
                   lr_perm=round(float(res.log_lr_perm), 2), perm_gate=json.dumps(res.meta.get('perm_gate')),
                   p_perm=json.dumps([round(v.posterior.get('permuted', 0.0), 3) for v in res.verdicts]))
    out = [_scored(row, verd, labels, t0)]
    if cs.source == 'pulses' and not quick:
        # anytime: the same check on the first repetition only (half the pool time)
        t1 = time.time()
        sig = check.signals.build(log, spec)
        half = veh.n_thr * 2 * (ON_S + OFF_S) + 1.0
        rh = check.thrusters(log, spec, sig=sig, mask=sig.t < sig.t[0] + half)
        vh = [v.verdict for v in rh.verdicts]
        # (its own posteriors and gains: the full run's must not leak into this row)
        out.append(_scored(dict(row, source='pulses_half', pool_s=round(half, 1), verdicts=json.dumps(vh),
                                drop_tp=0, drop_fp=0, drop_fn=0, lr_perm=round(float(rh.log_lr_perm), 2),
                                perm_gate=json.dumps(rh.meta.get('perm_gate')), delay=rh.meta['fit'].delay,
                                post_ok=json.dumps(_post_ok(rh)),
                                gains=json.dumps([round(v.gain, 2) for v in rh.verdicts]),
                                p_perm=json.dumps([round(v.posterior.get('permuted', 0.0), 3) for v in rh.verdicts])),
                           vh, labels, t1))
    return out


def _post_ok(res):
    """Per channel P(ok) from the check's posterior, 4 significant digits (the H3 ROC ranks channels by it)."""
    return [float(f"{float(v.posterior.get('ok', float('nan'))):.4g}") for v in res.verdicts]


def md_run(veh, f, vname, seed, tuned, scale, thrust_s, factor_frac=None):
    """One MOTORDETECT run on a fresh plant of the unit (same seed: same vehicle, faults and gyro noise). Stock with
    scale != 1 scales ArduSub's thresholds (stock behaviour otherwise: fixed 0.5 s thrust, stop at the first failed
    motor), for the stock ROC points."""
    pool_name, z0, *_ = VEHICLES[vname]
    P = WPool.preset(pool_name)
    spec = WD.describe(veh, pool=P)
    lo, hi = P.extent
    pl = WP.Plant(veh, P, faults=f, seed=seed, pos=((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, z0))
    if tuned or scale == 1.0:
        return MD.run(pl, spec, seed=seed, tuned=tuned, threshold_scale=scale, thrust_s=thrust_s,
                      factor_frac=MD.FACTOR_FRAC if factor_frac is None else factor_frac)
    th0 = MD.THRESH
    try:
        MD.THRESH = tuple(x * scale for x in th0)
        return MD.run(pl, spec, seed=seed, tuned=False)
    finally:
        MD.THRESH = th0


def _scored(row, verd, labels, t0):
    row = dict(row)
    for t, (a, b, c) in score_channels(verd, labels).items():
        row[f'{t}_tp'], row[f'{t}_fp'], row[f'{t}_fn'] = a, b, c
    row['labels'] = json.dumps([sorted(l) for l, _ in labels])
    row['dont_care'] = json.dumps([sorted(d) for _, d in labels])
    row['cpu_s'] = round(time.time() - t0, 1)
    return row


# equal tuning for the baseline (H3): per vehicle (threshold scale, thrust s, factor fraction) chosen by tune_md on dev
# seeds TUNE_SEEDS (faulty + healthy units) for the largest Youden J = faulty-channel detection rate - healthy-run
# false-alarm rate (the H3 objective: find faults, few false alarms); ties -> lower false alarm, then the shorter test,
# then the factor fraction nearest ArduSub's frame tables (0.4). Grid TUNE_SCALE x TUNE_THRUST x TUNE_FRAC; the optimum
# must be interior on every axis (results/md_tune_dev.md). factor_frac sets which roll/pitch/yaw moments the expected
# response table counts (bench/baselines/motordetect.factors): on the world BlueROV2 Heavy a vectored thruster's roll
# and pitch moments (26 % of its largest) turn the vehicle at 0.3-0.7 rad/s within 0.5 s, above the stock 0.4 rad/s
# thresholds, so the stock table (0.4: those axes 0) reads healthy thrusters as bad (stock false alarm 19/20 on dev).
# Previous values (12-06, most healthy motors reading ok only): owner_cat (0.35, 1.0) on the thrust grid edge,
# bluerov2_heavy (1.5, 0.5), epsilon_auv (0.5, 0.5).
# Chosen 12-07 on dev 1000-1019 (results/md_tune_dev.md; det / FA / J): owner_cat 0.71 / 0.00 / +0.71 (stock 0.29 / 1.00),
# bluerov2_heavy 0.68 / 0.35 / +0.33 (stock 0.16 / 0.95; best at factor_frac 0.4 is J 0.00), epsilon_auv 0.63 / 0.10 /
# +0.53 (stock 0.37 / 0.25); all interior.
TUNED = {'owner_cat': (2.0, 3.0, 0.4), 'bluerov2_heavy': (0.7, 0.5, 0.25), 'epsilon_auv': (0.35, 0.5, 0.4)}
TUNE_SEEDS = (1000, 1020)
TUNE_SCALE = (0.05, 0.1, 0.15, 0.2, 0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 3.0, 4.0)
TUNE_THRUST = (0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
TUNE_FRAC = (0.15, 0.25, 0.4, 0.6)
MD_SWEEP = (0.25, 0.5, 0.7, 1.4, 2.0, 4.0)       # ROC points: threshold multipliers around each operating point


def _tuned(vname):
    t = TUNED.get(vname, (1.0, MD.THRUST_S, MD.FACTOR_FRAC))
    return (t + (MD.FACTOR_FRAC,))[:3]


def _md_flags(verd):
    return [int(v in ('reversed', 'failed')) for v in verd]


def _tune_unit(args):
    vname, seed, healthy, grid = args
    veh = WV.load(vname)
    f = draw_faults(veh.n_thr, seed, healthy, asv=VEHICLES[vname][2] == 'owner_boat')
    labels = channel_labels(f, veh)
    out = []
    for tuned, sc, ts, fr in grid:
        t0 = time.time()
        try:
            r = md_run(veh, f, vname, seed, tuned, sc, ts, fr)
            fl, ok, dur = _md_flags(md_verdicts(r.status)), 1, r.duration_s
        except Exception:                                   # noqa: BLE001  (a crash: worst case for the baseline)
            fl, ok, dur = None, 0, float('nan')
        out.append(dict(vehicle=vname, seed=seed, healthy=int(healthy), tuned=int(tuned), scale=sc, thrust_s=ts,
                        factor_frac=fr, flags=json.dumps(fl), ran=ok, pool_s=round(dur, 1),
                        cpu_s=round(time.time() - t0, 2), labels=json.dumps([sorted(l) for l, _ in labels]),
                        dont_care=json.dumps([sorted(d) for _, d in labels])))
    return out


def md_operating(rows):
    """(detection, false alarm, n faulty channels, n healthy runs) of one MOTORDETECT setting over tune rows: a
    faulty channel (any scored label) is detected when flagged; a healthy run is a false alarm when any motor is
    flagged; a crashed run counts as all-missed (faulty) / false alarm (healthy)."""
    det = nf = fa = nh = 0
    for r in rows:
        fl = json.loads(r['flags']) if isinstance(r['flags'], str) else r['flags']
        labs = json.loads(r['labels'])
        if int(r['healthy']):
            nh += 1
            fa += 1 if fl is None else int(any(fl))
        else:
            for j, lab in enumerate(labs):
                if lab:
                    nf += 1
                    det += 0 if fl is None else fl[j]
    return det / max(nf, 1), fa / max(nh, 1), nf, nh


def _rkey(r):
    return (r['vehicle'], int(r['seed']), int(r['healthy']), int(r['tuned']), float(r['scale']),
            float(r['thrust_s']), float(r.get('factor_frac') or MD.FACTOR_FRAC))


def tune_md(seeds, jobs=1, out_stem=None, reuse=None):
    """Grid over (threshold scale, thrust s, factor fraction) per vehicle on dev units (faulty + healthy); writes
    <stem>.csv/.md (default results/md_tune_dev) and returns {vehicle: (scale, thrust_s, factor_frac)} at the best
    Youden J. ``reuse``: an earlier tune csv whose cells are not re-run (same code, same seeds)."""
    assert max(seeds) < 8_000_000, 'tune_md runs on dev seeds only'
    import multiprocessing as mp
    old = []
    if reuse and Path(reuse).exists():
        with open(reuse, newline='') as fh:
            old = [r for r in csv.DictReader(fh) if int(r['seed']) in seeds]
    have = {_rkey(r) for r in old}
    full = [(True, sc, ts, fr) for fr in TUNE_FRAC for sc in TUNE_SCALE for ts in TUNE_THRUST] + \
        [(False, 1.0, MD.THRUST_S, MD.FACTOR_FRAC)]
    tasks = []
    for v in VEHICLES:
        for s in seeds:
            for h in (False, True):
                todo = [g for g in full if (v, s, int(h), int(g[0]), float(g[1]), float(g[2]), float(g[3]))
                        not in have]
                for k in range(0, len(todo), 40):                       # chunks: balance long-thrust cells
                    tasks.append((v, s, h, todo[k:k + 40]))
    rows = list(old)
    print(f'tune_md: {len(old)} cells reused, {sum(len(t[3]) for t in tasks)} to run in {len(tasks)} tasks', flush=True)
    if jobs > 1:
        with mp.get_context('fork').Pool(jobs) as p:
            for rr in p.imap_unordered(_tune_unit, tasks):
                rows += rr
    else:
        for u in tasks:
            rows += _tune_unit(u)
    stem = out_stem or str(RESULTS / 'md_tune_dev')
    Path(stem).parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(f'{stem}.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)
    return md_tune_summary(rows, f'{stem}.md', seeds)


def md_tune_summary(rows, md_path=None, seeds=None):
    best, L = {}, [f'# MOTORDETECT tuning (dev seeds {min(seeds)}-{max(seeds)}, faulty + healthy units)' if seeds
                   else '# MOTORDETECT tuning', '',
                   'Objective: Youden J = faulty-channel detection - healthy-run false alarm; ties: lower false alarm, '
                   'then shorter test, then factor fraction nearest 0.4. Cells: det / FA / J.', '']
    for v in VEHICLES:
        R = [r for r in rows if r['vehicle'] == v]
        if not R:
            continue
        st = [r for r in R if not int(r['tuned'])]
        d0, f0, nf, nh = md_operating(st)
        groups = {}
        for r in R:
            if int(r['tuned']):
                k_ = _rkey(r)[4:]
                groups.setdefault(k_, []).append(r)
        cells = {}
        for k_, rr in groups.items():
            d, fa, *_ = md_operating(rr)
            pool = float(np.nanmedian([float(r['pool_s']) for r in rr]))
            cells[k_] = (d, fa, d - fa, pool)
        k = max(cells, key=lambda c: (round(cells[c][2], 9), -cells[c][1], -cells[c][3], -abs(c[2] - 0.4)))
        best[v] = k
        axes = (('scale', TUNE_SCALE, 0), ('thrust', TUNE_THRUST, 1), ('factor_frac', TUNE_FRAC, 2))
        edge = [a for a, g, i in axes if k[i] in g and g.index(k[i]) in (0, len(g) - 1)]
        L += [f'## {v}: stock det {d0:.2f} FA {f0:.2f} (J {d0 - f0:+.2f}); tuned optimum scale {k[0]:g}, thrust '
              f'{k[1]:g} s, factor_frac {k[2]:g}: det {cells[k][0]:.2f} FA {cells[k][1]:.2f} J {cells[k][2]:+.2f} '
              f'({nf} faulty channels, {nh} healthy runs; ' + ('ON GRID EDGE: ' + ', '.join(edge) if edge else
                                                              'interior') + ')', '']
        fr_best = {fr: max([c for c in cells if c[2] == fr], key=lambda c: cells[c][2], default=None)
                   for fr in TUNE_FRAC}
        L.append('Best J per factor_frac: ' + '; '.join(f'{fr:g}: {cells[c][2]:+.2f} at ({c[0]:g}, {c[1]:g} s)'
                                                        for fr, c in fr_best.items() if c is not None))
        L += ['', f'Slice at factor_frac {k[2]:g}:', '',
              '| scale \\ thrust s | ' + ' | '.join(f'{t:g}' for t in TUNE_THRUST) + ' |',
              '|---|' + '---|' * len(TUNE_THRUST)]
        for sc in TUNE_SCALE:
            cs_ = [(sc, t, k[2]) for t in TUNE_THRUST]
            L.append(f'| {sc:g} | ' + ' | '.join(
                ((f'**{cells[c][0]:.2f}/{cells[c][1]:.2f}/{cells[c][2]:+.2f}**' if c == k else
                  f'{cells[c][0]:.2f}/{cells[c][1]:.2f}/{cells[c][2]:+.2f}') if c in cells else '-') for c in cs_)
                + ' |')
        L.append('')
    if md_path:
        Path(md_path).write_text('\n'.join(L) + '\n')
    print('\n'.join(L))
    return best


# ----------------------------------------------------------------------------- sensor checks
SENSOR_SUITES = {'owner_cat': ('owner_boat', dict(optical_skew=True)),
                 'bluerov2_heavy': ('bluerov2_ardusub', dict(mocap_ref=True)),
                 'epsilon_auv': ('epsilon', {})}
SENSOR_VARIANTS = ('healthy', 'mount', 'lever')


def run_sensor_case(vname, seed):
    """One manual drive, three logs (healthy / IMU mount error 5 deg / lever error 6 cm); rows per check item with
    the truth from the log's hidden record."""
    from world import sensors as WS
    rng = np.random.default_rng([seed, 11])
    veh = WV.load(vname)
    f = draw_faults(veh.n_thr, seed, True)
    truth, cmds, spec, P, pl = drive(vname, f, 'manual', seed)
    rows = []
    for var in SENSOR_VARIANTS:
        sname, kw = SENSOR_SUITES[vname]
        su = WL.suite(sname, **kw)
        sp_imu = su.spec('imu')
        if var == 'mount':
            ax = rng.standard_normal(3)
            ax /= np.linalg.norm(ax)
            rpy = WS.R_to_rpy(WS.rotvec_to_R(np.radians(5.0) * ax))
            sp_imu.sensor = WS.with_mount_error(sp_imu.sensor, rpy=tuple(rpy))
        elif var == 'lever':
            d = rng.standard_normal(3)
            sp_imu.sensor = WS.with_mount_error(sp_imu.sensor, lever=tuple(0.06 * d / np.linalg.norm(d)))
        hid = {}
        log = WL.make_log(truth, cmds, su, seed=seed, pool=P, hidden=hid)
        rep = check.sensors(log, spec)
        me = hid['sensors']['imu']['mount_err']
        ang = float(np.degrees(np.linalg.norm(WS.R_to_rotvec(WS.rpy_to_R(me['rpy'])))))
        lev = float(np.linalg.norm(me['lever']))
        base = dict(vehicle=vname, seed=seed, source=f'sensors:{var}', suite=sname)
        it = rep.get('imu mount error')
        rows.append(dict(base, check='mount', truth=round(ang, 2), est=None if it is None else
                         round(float(np.linalg.norm(it.value)), 2), flag=None if it is None else int(it.flag),
                         positive=int(ang > 3.0), dont_care=int(2.0 <= ang <= 3.0)))
        it = rep.get('imu lever arm')
        est = None
        if it is not None:
            lev_d = np.asarray(log.meta['sensors']['imu']['lever'])
            est = round(float(np.linalg.norm(np.nan_to_num(np.asarray(it.value) - lev_d))), 3)
        rows.append(dict(base, check='lever', truth=round(lev, 3), est=est, flag=None if it is None else int(it.flag),
                         positive=int(lev > 0.05), dont_care=int(0.025 <= lev <= 0.05)))
        for name in ('optical', 'mocap'):
            it = rep.get(f'clock {name} vs imu')
            if it is None or name not in log.meta['streams']:
                continue
            dom = log.meta['streams'][name]['clock_domain']
            off = hid['domains'][dom]['offset']
            rows.append(dict(base, check=f'clock {name}', truth=round(off, 3), est=round(float(it.value), 3),
                             flag=int(it.flag), positive=int(abs(off) > 0.05), dont_care=0))
        it = rep.get('heading distortion (position-dependent)')
        if it is not None and var == 'healthy':
            comp = any(type(x.sensor).__name__ == 'Compass' for x in su.sensors) and \
                'mag' in (su.ekf.aids if su.ekf else ())
            rows.append(dict(base, check='heading distortion', truth=int(comp), est=round(float(it.value), 1),
                             flag=int(it.flag), positive=int(comp), dont_care=0))
    return rows


def sensor_summary(rows):
    out = {}
    for r in rows:
        d = out.setdefault(r['check'], dict(tp=0, fp=0, fn=0, tn=0, n=0, err=[]))
        if r['flag'] is None or r['dont_care']:
            continue
        d['n'] += 1
        k = ('tp' if r['flag'] else 'fn') if r['positive'] else ('fp' if r['flag'] else 'tn')
        d[k] += 1
        if r['check'].startswith('clock'):
            d['err'].append(abs(r['est'] - r['truth']))
    return out


def cases(seeds, n_healthy, quick=False):
    out = []
    for v, (_, _, suite, *_) in VEHICLES.items():
        for s in seeds:
            for h in (False,) + ((True,) if s - seeds[0] < n_healthy else ()):
                for src in ('pulses', 'manual'):
                    for su in (suite, 'mocap_only'):
                        if quick and su == 'mocap_only':
                            continue
                        out.append(Case(v, s, h, src, su))
                out.append(Case(v, s, h, 'motordetect', '-'))
                out.append(Case(v, s, h, 'motordetect_tuned', '-'))
    return out


# ----------------------------------------------------------------------------- summary
def summarize(rows):
    """Per method (source x suite family): precision/recall per type, false-alarm rate on healthy vehicles."""
    def fam(r):
        if r['source'].startswith('motordetect'):
            return r['source']
        return f"{r['source']}/{'imu' if r['suite'] != 'mocap_only' else 'pose'}"
    out = {}
    for r in rows:
        if str(r.get('source', '')).startswith('sensors'):
            continue
        k = fam(r)
        d = out.setdefault(k, {t: [0, 0, 0] for t in TYPES + ('any', 'dropout')} | {'healthy_runs': 0, 'fa_runs': 0,
                                                                                    'pool_s': [], 'runs': 0})
        for t in TYPES + ('any',):
            for i, s in enumerate(('tp', 'fp', 'fn')):
                d[t][i] += int(r[f'{t}_{s}'])
        for i, s in enumerate(('tp', 'fp', 'fn')):
            d['dropout'][i] += int(r.get(f'drop_{s}', 0) or 0)
        d['runs'] += 1
        d['pool_s'].append(float(r['pool_s']))
        if int(r['healthy']):
            d['healthy_runs'] += 1
            v = json.loads(r['verdicts'])
            d['fa_runs'] += int(any(x not in ('ok', 'inconclusive', 'untested') for x in v))
    return out


def pr(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else float('nan')
    r = tp / (tp + fn) if tp + fn else float('nan')
    return p, r


def write_md(rows, path, title):
    S = summarize(rows)
    order = [k for k in ('pulses/imu', 'pulses_half/imu', 'manual/imu', 'pulses/pose', 'pulses_half/pose', 'manual/pose',
                         'motordetect', 'motordetect_tuned') if k in S]
    L = [f'# Detection benchmark ({title})', '',
         'P/R per channel and fault type; FA = healthy runs with any thruster flagged; pool s = median session length.',
         '', '| method | ' + ' | '.join(TYPES + ('any', 'dropout')) + ' | FA | pool s |',
         '|' + '---|' * (len(TYPES) + 5)]
    for k in order:
        d = S[k]
        cells = []
        for t in TYPES + ('any', 'dropout'):
            p, r = pr(*d[t])
            cells.append(f'{p:.2f}/{r:.2f}' if np.isfinite(p) or np.isfinite(r) else '-')
        fa = f"{d['fa_runs']}/{d['healthy_runs']}"
        L.append(f'| {k} | ' + ' | '.join(c.replace('nan', '-') for c in cells) + f' | {fa} | '
                 f'{np.median(d["pool_s"]):.0f} |')
    vs = sorted({r['vehicle'] for r in rows if not str(r.get('source', '')).startswith('sensors')})
    if len(vs) > 1:
        L += ['', 'Per vehicle, any-fault P/R and FA (pulses/imu; manual/imu; motordetect_tuned):']
        for v in vs:
            Sv = summarize([r for r in rows if r['vehicle'] == v])
            parts = []
            for k in ('pulses/imu', 'manual/imu', 'motordetect_tuned'):
                if k in Sv:
                    p_, r_ = pr(*Sv[k]['any'])
                    parts.append(f"{p_:.2f}/{r_:.2f} FA {Sv[k]['fa_runs']}/{Sv[k]['healthy_runs']}".replace('nan', '-'))
            L.append(f'- {v}: ' + '; '.join(parts))
    srows = [r for r in rows if str(r.get('source', '')).startswith('sensors')]
    if srows:
        L += ['', '| sensor check | TP | FP | FN | TN | note |', '|---|---|---|---|---|---|']
        for k, d in sorted(sensor_summary(srows).items()):
            note = f'median abs error {np.median(d["err"]) * 1000:.0f} ms' if d['err'] else ''
            L.append(f"| {k} | {d['tp']} | {d['fp']} | {d['fn']} | {d['tn']} | {note} |")
    path.write_text('\n'.join(L) + '\n')
    return '\n'.join(L)


def _run_group(args):
    group, quick = args
    rows, errors = [], []
    for c in group:                     # one drive's suites in order: the first simulates and caches the log
        try:
            rows += run_case(c, quick=quick)
        except Exception as e:
            errors.append(dict(vehicle=c.vehicle, seed=c.seed, source=c.source, suite=c.suite, error=repr(e)[:200]))
    return rows, errors


def _run_parallel(cs, quick, jobs, t0):
    import multiprocessing as mp
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[k] = '1'
    groups = {}
    for c in cs:
        groups.setdefault((c.vehicle, c.seed, c.healthy, c.source if c.source in ('pulses', 'manual') else
                           c.source + c.suite), []).append(c)
    rows, errors = [], []
    with mp.get_context('fork').Pool(jobs) as p:
        for i, (rr, ee) in enumerate(p.imap_unordered(_run_group, [(g, quick) for g in groups.values()])):
            rows += rr
            errors += ee
            for r in rr:
                print(f'[{i + 1}/{len(groups)} {time.time() - t0:.0f}s] {r["vehicle"]} s{r["seed"]} h{r["healthy"]} '
                      f'{r["source"]} {r["suite"]}: {r["verdicts"]} labels {r["labels"]}', flush=True)
            for e in ee:
                print('ERROR', e, flush=True)
    return rows, errors


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='0:10')
    ap.add_argument('--healthy', type=int, default=5)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--dev', action='store_true', help='dev seeds (1000+), written to results/detection_dev.*')
    ap.add_argument('--vehicles', default=','.join(VEHICLES))
    ap.add_argument('--sensors', action='store_true', help='also run the sensor-check cases')
    ap.add_argument('--sensor-seeds', type=int, default=3)
    ap.add_argument('--jobs', type=int, default=1, help='parallel processes (one per drive: vehicle x seed x source)')
    ap.add_argument('--stem', default=None, help='results/<stem>.csv/.md (default detection / detection_dev)')
    ap.add_argument('--tune-md', action='store_true', help='MOTORDETECT grid on dev TUNE_SEEDS (results/md_tune_dev)')
    ap.add_argument('--tune-reuse', default=None, help='earlier tune csv: its cells are not re-run')
    ap.add_argument('--sources', default=None, help='only these sources (comma list; dev re-runs of one arm)')
    a = ap.parse_args(argv)
    if a.tune_md:
        print('best', tune_md(list(range(*TUNE_SEEDS)), jobs=a.jobs, out_stem=a.stem, reuse=a.tune_reuse))
        return
    s0, s1 = (int(x) for x in a.seeds.split(':'))
    off = 1000 if a.dev else 0
    seeds = list(range(s0 + off, s1 + off))
    cs = [c for c in cases(seeds, a.healthy, a.quick) if c.vehicle in a.vehicles.split(',')
          and (a.sources is None or c.source in a.sources.split(','))]
    stem = a.stem or ('detection_dev' if a.dev else 'detection')
    rows, errors = [], []
    t0 = time.time()
    if a.jobs > 1:
        rows, errors = _run_parallel(cs, a.quick, a.jobs, t0)
    for i, c in enumerate(cs if a.jobs <= 1 else []):
        try:
            rr = run_case(c, quick=a.quick)
        except Exception as e:                                  # a crash is a result too: record it
            print('ERROR', c, repr(e)[:200], flush=True)
            errors.append(dict(vehicle=c.vehicle, seed=c.seed, source=c.source, suite=c.suite, error=repr(e)[:200]))
            continue
        rows += rr
        for r in rr:
            print(f'[{i + 1}/{len(cs)} {time.time() - t0:.0f}s] {c.vehicle} s{c.seed} h{int(c.healthy)} '
                  f'{r["source"]} {c.suite}: {r["verdicts"]} labels {r["labels"]}', flush=True)
    if a.sensors:
        for v in a.vehicles.split(','):
            for sd in seeds[:a.sensor_seeds]:
                try:
                    rows += run_sensor_case(v, sd)
                    print(f'sensors {v} s{sd} done {time.time() - t0:.0f}s', flush=True)
                except Exception as e:
                    print('ERROR sensors', v, sd, repr(e)[:200], flush=True)
                    errors.append(dict(vehicle=v, seed=sd, source='sensors', error=repr(e)[:200]))
    RESULTS.mkdir(exist_ok=True)
    # the units this shard was asked for and the ones that crashed: the H3 tables count a missing unit as the worst
    # case for the method that lost it (bench/final_tables_h3.py)
    units = sorted({(c.vehicle, c.seed, int(c.healthy)) for c in cs})
    (RESULTS / f'{stem}_units.json').write_text(json.dumps(dict(
        seeds=seeds, healthy=a.healthy, vehicles=a.vehicles.split(','), quick=bool(a.quick),
        units=[list(u) for u in units], sources=sorted({c.source for c in cs}) + (['pulses_half'] if not a.quick
                                                                                    else []),
        errors=errors), default=str))         # (json, not csv: final_tables globs det_*.csv as result rows)
    keys = sorted({k for r in rows for k in r})
    with open(RESULTS / f'{stem}.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)
    print(write_md(rows, RESULTS / f'{stem}.md', f'seeds {seeds[0]}-{seeds[-1]}'))
    if errors:
        print('ERRORS', errors)


if __name__ == '__main__':
    main()
