"""One validation-matrix cell: a vehicle with random faults, one plan, one estimator path, one ablation.

Metrics (all from the loopback truth, which the estimator never sees):
  drift_*     a 25 s straight run at 0.6 surge effort from rest in still water, before and after applying hydroid's
              exported correction (C, C-, trim effort into the vehicle's mixer): heading change (deg) and lateral
              track error (m). Also after the baseline 'ladder' correction (the astro/mhseals method, re-implemented
              in baseline.py) when that arm is on.
  pred_nrmse  open-loop prediction of a fresh 60 s multi-axis sequence (velocities, 5 s windows reset to truth),
              normalised by the truth's velocity spread; a body fit is simulated through its body gains.
  z_*         |estimate - truth| / sd for quantities with a truth (CG offset, yaw bias, current, net buoyancy);
              coverage = share of cells with z < 1.645 (90 %).
  water_s     simulated water time of the plan including resets.
"""
from __future__ import annotations

import os
import time

import numpy as np

from hydroid import loopback as L
from hydroid.describe import spec as S
from hydroid.est import dataset as D, fit as F, signs as SG
from hydroid.export import derive as X, gate as G
from hydroid.io import LoopbackVehicle
from hydroid.model import leakage as LK
from hydroid.model.actuators import PLANAR
from hydroid.plans import plans as PL, runner as R


REVERSALS = ('reversed_thruster', 'reversed_readback')   # G11 ablations (validation.md)


def draw_faults(sp, rng):
    asym = np.exp(rng.normal(0, 0.08, sp.n))
    f = dict(asym=asym, cg=[rng.normal(0, 0.02), rng.normal(0, 0.03), 0.0],
             bias=[rng.normal(0, 0.02) * sp.mass, rng.normal(0, 0.02) * sp.mass, rng.normal(0, 0.05) * sp.inertia[2, 2] * 5])
    if sp.submerged:
        f['buoyancy'] = rng.normal(0, 0.01) * sp.mass * 9.81
        f['trim'] = (rng.normal(0, 0.01), rng.normal(0, 0.01))
    cur = rng.normal(0, 0.03, 2)
    return f, cur


def _pushes(sp, ph, correction, mixer):
    """push(e) -> (true wrench, thruster commands) through the vehicle's (corrected) mixer, the full-effort scale, the
    axes the mixer is asked to push and the bias wrench."""
    pl = L.Plant(sp, ph)
    mix = pl.mixer
    mix.space = mixer
    if correction is not None:
        mix.C, mix.Cn, mix.trim = correction
    ax = [i for i in (0, 1, 5) if i in mix.axes]                  # axes the mixer is asked to push
    full = ph.reach(sp.top_speed())                                # surfaces: at top speed
    bias6 = np.zeros(6)
    bias6[[0, 1, 5]] = ph.bias

    def push(e):
        a, ang = mix.mix(e)
        return ph.thr.wrench(a, ang), a
    return push, full, ax, bias6


def leakage(sp, ph, correction=None, level=0.6, mixer='thrust', rows=False):
    """Effort-equivalent leakage through the vehicle's (corrected) mixer, from the TRUE wrench: for each actuated
    planar axis pushed at +-level, the largest other-axis wrench divided by that axis's own full-effort gain; and at
    zero command, the bias (plus trim) the same way. 0.05 = 'pure surge leaks 5 % of a full yaw command'.
    ``rows``: per planar row (X, Y, N) instead, (cross (3,), still (3,)) (the per-axis never-worse check)."""
    push, full, ax, bias6 = _pushes(sp, ph, correction, mixer)
    if rows:
        return LK.leakage_rows(push, full, ax, bias6, level)
    return LK.leakage(push, full, ax, bias6, level)


def straight_run(sp, ph, correction=None, seconds=8.0, effort=0.6, mixer='thrust'):
    pl = L.Plant(sp, ph, current=(0.0, 0.0), sensors=L.Sensors(0, 0, 0, 0, 0), seed=0)
    pl.mixer.space = mixer
    if correction is not None:
        pl.mixer.C, pl.mixer.Cn, pl.mixer.trim = correction
    e = np.zeros(6)
    e[0] = effort
    for _ in range(int(seconds / 0.05)):
        pl.send_body(e)
        pl.advance(0.05)
    return float(np.degrees(abs(pl.x[2]))), float(abs(pl.x[1]))


def predict_nrmse(sp, truth, fit, ds_seed=99, seconds=60.0):
    rng = np.random.default_rng(ds_seed)
    seq = [rng.uniform(-0.6, 0.6, 6) * np.isin(np.arange(6), [0, 1, 5]) for _ in range(int(seconds / 3))]
    ph = fit.physical()
    tp = L.Plant(sp, truth, sensors=L.Sensors(0, 0, 0, 0, 0), seed=0)
    if fit.actuator == 'body':
        bg = fit.body_gain()
        mp = None
    else:
        mp = L.Plant(sp, ph, sensors=L.Sensors(0, 0, 0, 0, 0), seed=0)
    err, ref = [], []
    for k, e in enumerate(seq):
        if k % 2 == 0:                                   # 6 s windows: reset the model to the truth state
            state = (tp.x.copy(), tp.a.copy())
            mx = state[0].copy()
            if mp is not None:
                mp.x, mp.a = state[0].copy(), state[1].copy()
        for _ in range(int(3.0 / 0.05)):
            tp.send_body(e)
            tp.advance(0.05)
            if mp is not None:
                mp.send_body(e)
                mp.advance(0.05)
                mv = mp.x[3:6]
            else:
                from hydroid.model import planar as P
                w = bg.wrench(e)
                if ph.surf is not None:                  # surfaces from the measured deflection at the model speed
                    w = w + ph.surf.wrench(tp.dl, mx[3:6])
                nud = P.accel(ph.M, ph.theta(), mx[3:6], mx[2], w[list(PLANAR)], ph.bias, fit.current * 0)
                mx[3:6] = mx[3:6] + 0.05 * nud
                mv = mx[3:6]
            err.append(mv - tp.x[3:6])
            ref.append(tp.x[3:6].copy())
    err, ref = np.array(err), np.array(ref)
    return (np.sqrt(np.mean(err ** 2, axis=0)) / np.maximum(np.std(ref, axis=0), 1e-6)).tolist()


def run(cell):
    t0 = time.time()
    rng = np.random.default_rng(cell['seed'])
    veh = cell['vehicle']
    if not os.path.exists(veh):
        from .vehicles import make
        veh = make(veh)
    sp = S.load(veh)
    faults, cur = draw_faults(sp, rng)
    if cell.get('ablation') == 'no_current':
        cur = np.zeros(2)
    if cell.get('ablation') == 'dead_thruster':
        faults['dead'] = int(rng.integers(sp.n))
    truth = L.truth(sp, seed=cell['seed'], level=cell.get('level', 0.3), **faults)
    flip = int(rng.integers(sp.n)) if cell.get('ablation') in REVERSALS else None
    if cell.get('ablation') == 'reversed_thruster':      # G11: the propeller pushes the other way (handedness/wiring)
        truth.thr.A[:, flip] *= -1
        st = list(truth.thr.steer or ())
        if st and st[flip] is not None:                   # a steered thruster pushes along its turned direction
            st[flip] = st[flip][:2] + (-np.asarray(st[flip][2], float),) + tuple(st[flip][3:])
            truth.thr.steer = tuple(st)
    sen = L.Sensors()
    if cell.get('ablation') == 'noisy':
        sen = L.Sensors(pos=0.3, yaw=0.02, vel=0.05, rate=0.02, depth=0.05)
    if cell.get('ablation') == 'latency':
        sen.latency = 0.2
    pl = L.Plant(sp, truth, current=cur, sensors=sen, seed=cell['seed'], sag=0.15 if cell.get('ablation') == 'sag' else 0.0)
    if cell.get('ablation') == 'reversed_readback':      # G11: the stack reads this thruster back with the other sign
        measure = pl.measure

        def flipped():
            m = measure()
            m['thrusters']['a'][flip] *= -1
            return m
        pl.measure = flipped
    mixer = cell.get('mixer', 'thrust')
    pl.mixer.space = mixer
    thr = cell['path'] == 'thrusters'
    if cell['plan'].startswith('manual'):
        # a person drives the quick plan's prompts by hand; hydroid only listens
        from .operator import drive
        prims = PL.quick(sp)
        log = drive(pl, prims, np.random.default_rng(cell['seed'] + 1), heading_hold=cell['plan'] == 'manual_hh')
    elif cell['plan'] == 'optimized':
        # standard + adaptive rounds (the validation flights are not fitted); the cell fits the fitted part itself
        from hydroid.plans import optimized as OPT
        res = OPT.run(LoopbackVehicle(pl), sp, thrusters=thr, actuator=cell['path'], say=None, seed=int(cell['seed']),
                      unsaturate=thr)
        log = res.log
    else:
        prims = PL.PLANS[cell['plan']](sp, thrusters=thr)
        # a body-path vehicle has no readback, so the runner cannot see a saturated step (unsaturate off)
        log = R.run(LoopbackVehicle(pl), prims, axes=sp.axes(), unsaturate=thr)
    water = float(pl.t)
    signs = SG.check_signs(log, sp)
    if any(r.thrust != 'unknown' for r in signs):        # G11: the sign check on every log with single-thruster pulses
        sg = dict(flagged=[r.index for r in signs if r.bad],
                  thrust=[r.thrust for r in signs], readback=[r.readback for r in signs])
        if flip is not None:
            r = signs[flip]
            sg.update(flipped=flip, kind=cell['ablation'],
                      caught=r.thrust == 'reversed' if cell['ablation'] == 'reversed_thruster' else r.readback == 'flipped',
                      judged_ok=r.thrust == 'ok' if cell['ablation'] == 'reversed_thruster' else r.readback == 'ok')
        if flip is not None:                              # hydroid stops here (it fits nothing); so does the cell
            return dict(cell, water_s=water, signs=sg, run_s=time.time() - t0)
    ds = D.build(log)
    kw = {}
    if cell.get('ablation') == 'bollard':
        kw['bollard'] = float(np.sum(np.abs(truth.thr.A[0]) * truth.thr.kf * (truth.thr.A[0] > 0))
                              + np.sum(np.abs(truth.thr.A[0]) * truth.thr.kr * (truth.thr.A[0] < 0)))
    if cell.get('ablation') == 'no_volt':
        ds.volt = None
    if cell.get('ablation') == 'no_command':   # no command tap: coasts only, every command number withheld
        cell = dict(cell, path='none')
    fit = F.fit(ds, sp, actuator=cell['path'], **kw)
    d = X.derive(fit, ds)
    if not cell.get('ungated'):               # what hydroid exports: corrections that pass the export gate
        d = G.gate(fit, ds, d, draws=60, seed=int(cell['seed']))
    out = dict(cell, water_s=water, fit_s=0.0, gain_source=d['gain_source'])
    if any(r.thrust != 'unknown' for r in signs):
        out['signs'] = sg
    corr = (d.get('decoupling', np.eye(6)), d.get('decoupling_negative', np.eye(6)), d.get('trim_effort', np.zeros(6)))
    if fit.actuator == 'none':                # the pass rule: nothing command-dependent exported
        out['exported_command_numbers'] = sorted(k for k in ('Gp', 'Gn', 'decoupling', 'decoupling_negative',
                                                              'trim_effort', 'speed', 'cg_offset') if k in d)
        out['coast_t95'] = d['coast_t95']
        out['bias_velocity'] = np.asarray(d['bias_velocity']).tolist()
        out['bias_velocity_true'] = [float(X.steady_speed(truth.lin[i], truth.quad[i], truth.bias[i])) for i in range(3)]
    out['leak_raw'] = leakage(sp, truth, mixer=mixer)
    out['leak_hyd'] = leakage(sp, truth, corr, mixer=mixer)
    if cell.get('ablation', 'none') == 'none' or cell.get('verify'):
        # G1 re-anchor and per-axis never-worse (validation.md, 2026-12-05): what any correction could achieve on
        # the truth, and the per-row leakage before and after hydroid's correction
        from . import oracle as O
        seed = int(cell['seed'])
        # the dev-8 oracle (0.02 on every row): the anchor for every other vehicle, and for all vehicles the source
        # of the G10(b) sign-flipped perturbation (kept as at dev-8, so G10(b) is not changed by the anchor rule)
        lb, lbs, best_corr, lsearch = O.best(sp, truth, mixer, seed=seed, also=[corr])
        out['oracle_rule'] = 'band 0.02'
        if cell['vehicle'] in O.G1_REANCHOR:
            # OP-422 + (i) (OP-450, the rule of record for the re-anchored vehicles): no still row may rise, and a
            # trim must lower drift at rest; OP-422 alone is reported beside it (information)
            out['leak_best_422'] = list(O.best(sp, truth, mixer, seed=seed, also=[corr],
                                               still_band=O.STILL_BAND_REANCHORED)[:2])
            lb, lbs, _, lsearch = O.best(sp, truth, mixer, seed=seed, also=[corr], still_band=O.STILL_BAND_REANCHORED,
                                         trim_lowers_still=True)
            out['oracle_rule'] = 'OP-422 + (i)'
        out['leak_best'] = [lb, lbs]
        out['leak_best_search'] = lsearch
        out['rows_raw'] = [x.tolist() for x in leakage(sp, truth, mixer=mixer, rows=True)]
        out['rows_hyd'] = [x.tolist() for x in leakage(sp, truth, corr, mixer=mixer, rows=True)]
    out['drift_raw'] = straight_run(sp, truth, mixer=mixer)
    out['drift_hyd'] = straight_run(sp, truth, corr, mixer=mixer)
    out['mixer_found'] = d.get('mixer')
    out['notes'] = d.get('notes')
    out['gate'] = d.get('gate')
    if cell.get('verify'):              # G10: does hydroid verify decide right on the truth?
        from hydroid import verify as V
        from hydroid.export import card as XC
        card = XC.build(fit, d)
        # G10(b) harmful perturbation by the pre-registered rule (validation.md, 2026-12-05): the fixed +0.3
        # off-diagonals where they raise the true leakage by >= 0.02, else the oracle's correction sign-flipped
        kind, harm, rise = O.harmful(sp, truth, mixer, out['leak_raw'], best_corr)
        out['verify_bad_kind'], out['verify_bad_rise'] = kind, float(rise)

        def vrun(c):
            p2 = L.Plant(sp, truth, current=cur, sensors=sen, seed=cell['seed'] + 7)
            p2.mixer.space = mixer
            if c is not None:
                p2.mixer.C, p2.mixer.Cn, p2.mixer.trim = c
            return V.measure(R.run(LoopbackVehicle(p2), V.plan(sp), axes=sp.axes()), card)
        before = vrun(None)
        out['verify_good'] = V.verdict(before, vrun(corr))['verdict']
        if harm is not None:
            out['verify_bad'] = V.verdict(before, vrun(harm))['verdict']
    if cell.get('baseline'):
        from .baseline import ladder
        lc, lw, rep = ladder(sp, truth, cur, seed=cell['seed'], mixer=mixer)
        out['leak_ladder'] = leakage(sp, truth, lc, mixer=mixer)
        out['drift_ladder'] = straight_run(sp, truth, lc, mixer=mixer)
        out['water_ladder_s'] = lw
        out['ladder_converged'] = sum(1 for r in rep if r.get('converged')) / max(len(rep), 1)
    # a command-free fit has no command model to predict a driven sequence with
    out['pred_nrmse'] = predict_nrmse(sp, truth, fit) if fit.actuator != 'none' else None
    s = fit.sol
    z = {}
    if fit.actuator == 'thrusters':
        z['cgy'] = abs(s['cgy'] - faults['cg'][1]) / max(s.sd('cgy'), 1e-9)
    z['bias_yaw'] = abs(s['b2'] - faults['bias'][2]) / max(s.sd('b2'), 1e-9)
    if 'fnet' in s.names:
        z['fnet'] = abs(s['fnet'] - faults['buoyancy']) / max(s.sd('fnet'), 1e-9)
    out['z'] = z
    out['est'] = dict(cgy=s.get('cgy'), b2=s['b2'], cur=fit.current.tolist())
    out['true'] = dict(cgy=faults['cg'][1], b2=faults['bias'][2], cur=list(map(float, cur)))
    out['run_s'] = time.time() - t0
    return out
