"""The optimized plan: standard, then adaptive excitation chosen by information, then held-out validation flights.

1. **Standard** (with one pulse per thruster when the vehicle takes per-thruster commands), then a fit.
2. **Adaptive step.** Candidates are every actuated axis's and actuator kind's primitives at several levels and holds,
   each shrunk until its pessimistic footprint fits the arena (``plans._fit``). Each candidate is simulated once on
   the standard fit's MAP model and turned into regressor rows through the fit's own assembly
   (``est.fit.information``); its score is how much it shrinks the posterior of the **correction quantities**
   (decoupling-relevant gains, bias/trim, CG offset, net buoyancy) per second of water time, the log-determinant of
   that block of the linearised posterior covariance. The best few (a greedy batch, each pick conditioned on the
   ones before it) run on the water, the fit is redone on everything, and the loop repeats until the block's width
   stops shrinking (``Plateau``: under 10 % over two rounds) or the water-time budget is spent.
3. **Validation flights**, never fitted: a still and straight holds per planar axis at 60 % (``validation_plan``). The
   off-axis drift each one shows (mean body velocities over the settled half of the hold) is predicted from the
   fit's posterior (draws of the model driven with the recorded commands, from the measured start state) and
   compared with what was measured. Ready when the measured drift is inside the predicted 90 % interval (plus a
   small sensor floor) on all but one in ten checks; otherwise not ready, with each miss in plain words.

``refit='clid'`` (off by default; needs jax): the study's validation-flight refit (``est.clid``) on a first set of
validation flights, judged on a second, fresh set.
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field

import numpy as np

from .. import actuate as A
from ..model import planar as P
from ..model.physical import nominal
from . import plans as PL, primitives as PR, runner as R

BATCH = 4                   # primitives run between refits
PLATEAU_REL = 0.10          # stop when the correction block's width shrinks less than this ...
PLATEAU_ROUNDS = 2          # ... over this many refits
FLOOR = np.array([0.01, 0.01, 0.005, 0.01])      # u, v (m/s), r (rad/s), w (m/s): sensor floor on a window mean
DRAWS = 40
COMP = ('surge', 'sway', 'yaw', 'heave')


# ------------------------------------------------------------------------------------------------- what to shrink
def correction_names(f):
    """The fit's parameters behind the exported corrections: per-thruster gains (thrusters path) or the body-gain
    entries among the decoupled axes (body path), the bias (trim), the CG offset and the net buoyancy."""
    out = []
    dec = {0, 1, 2, 5}
    for n in f.sol.names:
        if n in ('b0', 'b1', 'b2', 'cgx', 'cgy', 'fnet', 'off_roll', 'off_pitch'):
            out.append(n)
        elif f.actuator == 'thrusters' and re.fullmatch(r'k[fr]\d+', n):
            out.append(n)
        elif f.actuator == 'body' and re.fullmatch(r'G[pn]\d\d', n) and int(n[2]) in dec and int(n[3]) in dec:
            out.append(n)
    return out


def _unscaled_cov(f):
    from ..est.fit import INTERVAL_SCALE
    return f.sol.cov / INTERVAL_SCALE.get(f.actuator, 1.0) ** 2


def _gain_names(f, names):
    """The gains that set the force scale: every thruster gain, or the body-gain diagonal."""
    if f.actuator == 'thrusters':
        return [n for n in names if n[0] == 'k']
    return [n for n in names if n[0] == 'G' and n[2] == n[3]]


RESTORING = {'off_roll': 'kp', 'off_pitch': 'kq'}   # a static roll/pitch moment matters relative to its restoring


def ratio_map(f):
    """Linear map T (q x p) from the fit's parameters to the correction quantities in scale-free form: each divided
    by the mean gain s (the force scale is a flat direction of the likelihood that the priors alone set; trim,
    decoupling, CG offset and ballast follow ratios, which data do pin), a static roll/pitch moment by its restoring
    coefficient (the trim angle). One gain ratio is left out (they sum to a constant). Linearised at the MAP:
    d(x/s) = dx/s - x ds/s^2."""
    names = f.sol.names
    corr = correction_names(f)
    gains = _gain_names(f, corr)
    gi = [names.index(n) for n in gains]
    x = f.sol.mean
    s = float(np.mean(np.abs(x[gi]))) if gi else 1.0
    dscale = np.zeros(len(names))
    if gi:
        dscale[gi] = np.sign(x[gi]) / len(gi)
    keep = [n for n in corr if not (gains and n == gains[-1])]
    T = np.zeros((len(keep), len(names)))
    for r, n in enumerate(keep):
        j = names.index(n)
        if RESTORING.get(n) in names:
            k = names.index(RESTORING[n])
            den, dden = x[k], np.eye(len(names))[k]
        else:
            den, dden = s, dscale
        T[r, j] = 1.0 / den
        T[r] -= x[j] * dden / den ** 2
    return T


class Posterior:
    """The fit's linearised posterior information (before the interval calibration) and the covariance of its
    scale-free correction quantities (``ratio_map``)."""

    def __init__(self, f):
        C = _unscaled_cov(f)
        C = 0.5 * (C + C.T) + 1e-12 * np.eye(len(C))
        self.H = np.linalg.inv(C)
        self.T = ratio_map(f)

    def logdet(self, H):
        S = self.T @ np.linalg.inv(H) @ self.T.T
        sign, ld = np.linalg.slogdet(0.5 * (S + S.T))
        return float(ld) if sign > 0 else float('inf')


def width(f):
    """Geometric mean of the scale-free correction quantities' posterior sds (calibrated, as reported)."""
    T = ratio_map(f)
    sd = np.sqrt(np.maximum(np.diag(T @ f.sol.cov @ T.T), 1e-30))
    return float(np.exp(np.mean(np.log(sd)))) if len(sd) else float('nan')


class Plateau:
    """The study's stop rule (hydroid_research stop/validate), small: keep the best width so far; stop when it has
    shrunk by less than ``rel`` over the last ``rounds`` refits."""

    def __init__(self, rel=PLATEAU_REL, rounds=PLATEAU_ROUNDS):
        self.rel, self.rounds, self.hist = rel, rounds, []

    def add(self, w):
        self.hist.append(min(w, self.hist[-1]) if self.hist else w)

    @property
    def done(self):
        h, m = self.hist, self.rounds
        return len(h) > m and (h[-1 - m] - h[-1]) < self.rel * h[-1 - m]


# ------------------------------------------------------------------------------------------------- candidates
def candidates(spec, prior=None, arena=None, thrusters=False):
    """Every primitive the adaptive step may choose from, sized to the arena."""
    prior = prior or nominal(spec)
    arena = arena or spec.arena or {}
    tc = PL.time_constants(spec, prior)
    prims = [PR.still(20.0), PR.still(40.0)]
    for a in PL.plan_axes(spec):
        for lvl in (0.5, 1.0):
            for sgn in (1, -1):
                for k in (1.0, 2.0):
                    prims.append(PR.step(a, sgn * lvl, hold=k * tc[a], coast=tc[a]))
        for lvl in (0.6, -0.6):
            prims.append(PR.doublet(a, lvl, half=max(1.0, tc[a] / 4), coast=tc[a]))
    for kd in A.kinds(spec):
        prims += kd.excite(spec, tc, 'quick', (0.5, 1.0), thrusters)
        prims += kd.excite(spec, tc, 'standard', thrusters=thrusters)
    for kd in A.kinds(spec):
        prims += kd.excite(spec, tc, 'optimized', thrusters=thrusters)
    seen, out = set(), []
    for p in prims:
        key = (p.label, round(p.duration, 1))
        if key not in seen:
            seen.add(key)
            out.append(p)
    return PL.fit_to_arena(out, spec, prior, arena)


def simulate(spec, ph, current, p):
    """The dataset a primitive would give on the model ``ph`` (noise-free sensors), for scoring it; None when the
    model cannot run it (a fit whose damping or masses make it diverge: such a model cannot score the manoeuvre)."""
    from ..est import dataset as D
    from ..io import LoopbackVehicle
    from ..loopback import Plant, Sensors
    pl = Plant(spec, ph, current=tuple(np.asarray(current, float)[:2]), sensors=Sensors(0, 0, 0, 0, 0), seed=0,
               dt=0.05)
    with np.errstate(over='ignore', invalid='ignore'):
        log = R.run(LoopbackVehicle(pl), [copy.deepcopy(p)], axes=spec.axes(), do_reset=False)
    od = log['odom']
    if not all(np.all(np.isfinite(od[k])) for k in ('pos', 'lin', 'ang')):
        return None
    return D.build(log)


def choose(f, infos, cost_s, k=BATCH, budget_s=float('inf')):
    """Greedy batch: up to ``k`` candidate indices, each the largest drop of the correction block's log-determinant
    per second given the ones already picked, while the batch fits ``budget_s``. Returns (picks, gains)."""
    post = Posterior(f)
    H = post.H.copy()
    base = post.logdet(H)
    picks, gains, spent = [], [], 0.0
    for _ in range(k):
        best = None
        for i, (I, c) in enumerate(zip(infos, cost_s)):
            if i in picks or spent + c > budget_s or not np.any(I):
                continue
            g = (base - post.logdet(H + I)) / c
            if best is None or g > best[1]:
                best = (i, g)
        if best is None or not best[1] > 0:
            break
        i = best[0]
        picks.append(i)
        gains.append(float(best[1]))
        H = H + infos[i]
        base = post.logdet(H)
        spent += cost_s[i]
    return picks, gains


# ------------------------------------------------------------------------------------------------- validation
def validation_plan(spec, prior=None, level=0.6):
    """Fresh straight runs, never fitted: a still, then each actuated planar axis held at +-level once (steps, each
    from rest: ``windows`` judges a step's settled half; verify's doublets serve a different estimator)."""
    prior = prior or nominal(spec)
    tc = PL.time_constants(spec, prior)
    prims = [PR.still(20.0)]
    for a in PL.plan_axes(spec):
        if a in ('surge', 'sway', 'yaw'):
            for sgn in (1, -1):
                prims.append(PR.step(a, sgn * level, hold=max(2 * tc[a], 6.0), coast=tc[a]))
    prims.append(PR.still(10.0))
    return PL.fit_to_arena(prims, spec, prior, spec.arena or {})


def _predict(f, ph, bg, act, ds, i0, i1, vs):
    """Body velocities (u, v, r, w) from sample i0 to i1 of the model ``ph`` (body gains ``bg`` on the body path)
    driven by the actuator states ``act``, from the measured state at i0 (Euler at the dataset rate)."""
    dt = ds.dt
    a = act[i0:i1]
    if bg is not None:
        W = bg.wrench(a)
    else:
        W = ph.thr.thrust(a) @ ph.thr.A.T
        if ph.thr.steered and ds.steer is not None:
            W = np.array([ph.thr.wrench(x, g) for x, g in zip(a, ds.steer[i0:i1])])
    W = W * vs[i0:i1, None]
    M, th, cur = ph.M, ph.theta(), np.asarray(f.current, float)
    nu, psi = ds.nu[i0].copy(), float(ds.psi[i0])
    vert = ph.vertical is not None and ds.vert is not None
    if vert:
        V = ds.vert
        w, phi, the, p, q = (float(V[k][i0]) for k in ('w', 'phi', 'theta', 'p', 'q'))
    out = np.zeros((i1 - i0, 4))
    for k in range(i1 - i0):
        wr = W[k]
        if ph.surf is not None and ds.surfaces is not None:
            wr = wr + ph.surf.wrench(ds.surfaces[i0 + k], nu - P.body_current(psi, cur))
        nud = P.accel(M, th, nu, psi, wr[[0, 1, 5]], ph.bias, cur)
        if vert:
            wd, pd, qd = ph.vertical.accel(w, phi, the, p, q, wr[2], wr[3], wr[4])
            w, p, q = w + dt * wd, p + dt * pd, q + dt * qd
            phi, the = phi + dt * p, the + dt * q
        nu = nu + dt * nud
        psi += dt * nu[2]
        out[k] = (nu[0], nu[1], nu[2], w if vert else np.nan)
    return out


def windows(log, ds):
    """Validation windows: (label, judged components, first sample, window samples) per still and straight hold."""
    out = []
    body = np.nan_to_num(ds.body) if ds.body is not None else np.zeros((len(ds), 6))
    for s in log.meta.get('segments') or []:
        if s['kind'] not in ('still', 'step'):
            continue
        idx = np.flatnonzero(ds.seg == s['id'])
        if s['kind'] == 'step':
            idx = idx[np.any(np.abs(body[idx]) > 1e-6, axis=1)]
        if len(idx) * ds.dt < 1.5:           # short holds still say how it drifts (no steady state needed)
            continue
        win = idx[len(idx) // 2:]
        win = win[ds.valid[win]]
        if len(win) < 10:
            continue
        main = {'surge': 0, 'sway': 1, 'yaw': 2}.get(s.get('axis'))
        comps = [c for c in (0, 1, 2) if c != main]
        if ds.vert is not None:
            comps.append(3)
        out.append((s['label'], comps, int(idx[0]), win))
    return out


def measured(ds, win):
    w = ds.vert['w'][win].mean() if ds.vert is not None else np.nan
    return np.r_[ds.nu[win].mean(axis=0), w]


def validate(f, log, draws=DRAWS, seed=0, say=None):
    """Predicted vs measured off-axis drift on validation flights the fit never saw. Returns a dict with the
    verdict ('ready' / 'not ready'), plain reasons, and every check."""
    from ..est import dataset as D, fit as F
    ds = D.build(log)
    if not f.spec.submerged:
        ds.vert = None
    cmd = ds.thr if f.actuator == 'thrusters' else ds.body
    if f.actuator == 'none' or cmd is None:
        return dict(verdict='not ready', reasons=['no command model: nothing to predict the flights with'],
                    checks=[])
    act = F.actuator_state(np.nan_to_num(cmd), ds.dt, f.delay, f.lag)
    if ds.volt is not None and np.all(np.isfinite(ds.volt)) and np.median(ds.volt) > 1:
        vs = (np.clip(ds.volt, 1, None) / np.median(ds.volt)) ** 1.2
    else:
        vs = np.ones(len(ds))
    wins = windows(log, ds)
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(f.sol.cov + 1e-12 * np.eye(len(f.sol.mean)))
    models = []
    for _ in range(draws):
        f2 = copy.copy(f)
        f2.sol = copy.copy(f.sol)
        f2.sol.mean = f.sol.mean + L @ rng.standard_normal(len(f.sol.mean))
        models.append((f2.physical(), f2.body_gain() if f.actuator == 'body' else None))
    checks = []
    for label, comps, i0, win in wins:
        pred = []
        for ph, bg in models:
            with np.errstate(all='ignore'):
                y = _predict(f, ph, bg, act, ds, i0, int(win[-1]) + 1, vs)
            pred.append(y[win - i0].mean(axis=0))
        pred = np.array(pred)
        m = measured(ds, win)
        for c in comps:
            col = pred[:, c]
            col = col[np.isfinite(col)]
            if not len(col) or not np.isfinite(m[c]):
                continue
            lo, hi = np.percentile(col, 5) - FLOOR[c], np.percentile(col, 95) + FLOOR[c]
            checks.append(dict(flight=label, axis=COMP[c], measured=float(m[c]), lo=float(lo), hi=float(hi),
                               median=float(np.median(col)), inside=bool(lo <= m[c] <= hi)))
    miss = [c for c in checks if not c['inside']]
    allowed = int(np.floor(0.1 * len(checks)))
    ready = bool(checks) and len(miss) <= allowed

    def fmt(c, x):
        return f'{np.degrees(x):+.2f} deg/s' if c['axis'] == 'yaw' else f'{x:+.3f} m/s'
    outside = [f'{c["flight"]}: {c["axis"]} drift measured {fmt(c, c["measured"])}, predicted {fmt(c, c["lo"])} '
               f'to {fmt(c, c["hi"])}' for c in miss]
    reasons = []
    if not checks:
        reasons.append('no usable validation flight (holds too short or odometry gaps)')
    elif not ready:
        reasons.append(f'{len(miss)} of {len(checks)} drift checks outside the predicted 90 % interval (at most '
                       f'{allowed} allowed): the model does not yet predict how this vehicle drifts')
        reasons += outside
    return dict(verdict='ready' if ready else 'not ready', reasons=reasons, checks=checks, outside=outside,
                misses=len(miss), allowed=allowed)


# ------------------------------------------------------------------------------------------------- the plan
@dataclass
class Result:
    log: object                    # everything fitted (standard + adaptive), one Log
    fit: object                    # final fit
    fit_standard: object           # the fit after standard alone
    validation: dict
    validation_log: object
    meta: dict = field(default_factory=dict)
    log_standard: object = None    # the standard part alone (what fit_standard saw)


def run(veh, spec, minutes=20.0, thrusters=False, refit=None, actuator='auto', say=print, on_segment=None,
        draws=DRAWS, seed=0, unsaturate=True):
    """Run the optimized plan on ``veh``. ``minutes``: water-time budget of the adaptive step (standard and the
    validation flights come on top). ``unsaturate``: as runner.run (re-run a saturated step lower). Returns a
    Result; the card meta is in ``result.meta``."""
    from ..est import dataset as D, fit as F
    from ..log import merge
    out = say or (lambda *a, **k: None)

    def say(msg, **_):
        out(msg, flush=True) if out is print else out(msg)
    prior = nominal(spec)
    arena = spec.arena or {}
    axes = spec.axes()
    water = {}
    t0 = veh.now()
    std = PL.standard(spec, prior, arena, thrusters=thrusters)
    say(f'standard: {len(std)} manoeuvres, ~{sum(p.duration for p in std) / 60:.0f} min plus returns', flush=True)
    log0 = R.run(veh, std, meta=dict(plan='optimized', part='standard'), axes=axes, on_segment=on_segment,
                 unsaturate=unsaturate)
    water['standard_s'] = veh.now() - t0
    home = log0.meta['home']
    resets = [s['t1'] - s['t0'] for s in log0.meta['segments'] if s['kind'] == 'reset' and 't1' in s]
    reset_s = float(np.median(resets)) if resets else 15.0
    logs = [log0]
    say('fitting standard ...', flush=True)
    f = F.fit(D.build(log0), spec, actuator=actuator)
    f_std = f
    cands = candidates(spec, prior, arena, thrusters=thrusters)
    ph0 = f.physical()
    sims = [simulate(spec, ph0, f.current, p) for p in cands]
    diverged = sum(x is None for x in sims)
    if diverged:                     # the standard fit cannot run these: they cannot be scored, so they are not picked
        say(f'adaptive step: {diverged} of {len(cands)} candidates diverge on the standard fit\'s model; dropped',
            flush=True)
        cands, sims = [p for p, x in zip(cands, sims) if x is not None], [x for x in sims if x is not None]
    cost = [p.duration + (0.0 if p.kind == 'still' else reset_s) for p in cands]
    plateau = Plateau()
    plateau.add(width(f))
    rounds, budget, used, stop = [], 60.0 * float(minutes), 0.0, 'budget'
    overrun = 1.0
    say(f'adaptive step: {len(cands)} candidate manoeuvres, budget {minutes:g} min; correction width '
        f'{width(f):.4g}', flush=True)
    while True:
        if plateau.done:
            stop = 'plateau'
            break
        infos = [F.information(f, s) for s in sims]
        picks, gains = choose(f, infos, [c * overrun for c in cost], BATCH, budget - used)
        if not picks:
            stop = 'budget' if any(np.any(I) for I in infos) else 'nothing informative left'
            break
        batch = [copy.deepcopy(cands[i]) for i in picks]
        say(f'round {len(rounds) + 1}: ' + ', '.join(p.label for p in batch), flush=True)
        t1 = veh.now()
        lg = R.run(veh, batch, meta=dict(plan='optimized', part=f'adaptive {len(rounds) + 1}'), axes=axes,
                   on_segment=on_segment, home=home, unsaturate=unsaturate)
        used += veh.now() - t1
        # the water a batch really took over its estimate (resets that drift further, saturated steps repeated
        # lower): later picks are costed with the worst overrun seen, so the budget holds
        overrun = max(overrun, (veh.now() - t1) / max(sum(cost[i] for i in picks), 1e-9))
        logs.append(lg)
        f = F.fit(D.build(merge(logs)), spec, actuator=f.actuator)
        plateau.add(width(f))
        rounds.append(dict(manoeuvres=[p.label for p in batch], score_per_s=gains, water_s=veh.now() - t1,
                           width=width(f)))
        say(f'  correction width {width(f):.4g} (water {used / 60:.1f} of {minutes:g} min)', flush=True)
        if used >= budget:
            stop = 'budget'
            break
    water['adaptive_s'] = used
    log = merge(logs, meta=dict(plan='optimized'))
    clid = None
    t2 = veh.now()
    if refit == 'clid':
        from ..est import clid as CL
        say('validation flights for the CLID refit ...', flush=True)
        lv = R.run(veh, validation_plan(spec, prior), meta=dict(plan='optimized', part='clid flights'), axes=axes,
                   on_segment=on_segment, home=home)
        f, clid = CL.refit(f, [lv])
        say(f'CLID refit: loss {clid["f0"]:.4g} -> {clid["f1"]:.4g}', flush=True)
    say('validation flights (not fitted) ...', flush=True)
    lval = R.run(veh, validation_plan(spec, prior), meta=dict(plan='optimized', part='validation'), axes=axes,
                 on_segment=on_segment, home=home)
    water['validation_s'] = veh.now() - t2
    water['total_s'] = veh.now() - t0
    val = validate(f, lval, draws=draws, seed=seed)
    meta = dict(optimized=dict(stop=stop, rounds=rounds, water=water, minutes=float(minutes),
                               width_standard=width(f_std), width=width(f), refit=refit or 'none',
                               candidates=len(cands), clid=clid),
                validation=dict(verdict=val['verdict'], reasons=val['reasons'], outside=val.get('outside', []),
                                misses=val.get('misses', 0), checks=len(val['checks'])))
    return Result(log, f, f_std, val, lval, meta, log0)
