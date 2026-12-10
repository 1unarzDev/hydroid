"""Time to ready (M-e, the paper's main loop result): how much pool time until the termination rule says ready, and
is the vehicle then really control-ready?

For each scenario (vehicle x pool x suite x faults x the team's controller card x the team's task; bench.m1 plus pool
variants from 3x2 m to 40x25 m) and dev seed, each METHOD drives the world through ``bench.m1.PoolSide`` (sessions
from the launch point, every second charged), fits with the same backend, and is stopped by the same rule
(hydroid.plans.loop: (a) ensemble agreement on the predicted task metric, (b) a fresh validation flight inside the
calibrated band, (c) no unresolved setup flag; else the budget):

  adaptive    hydroid.plans.loop: a short seed set, then task- and pool-aware designed batches (M-c)
  quick       the product's fixed quick plan, in ~2-minute chunks (cycled when spent)
  standard    the product's fixed standard plan, likewise
  fixed_len   the standard plan for exactly the adaptive run's pool time on that seed, scored at the end (equal
              pool time: does the designed sequence beat a fixed one of the same length?)
  manual      world.online.Manual operator (ASSUMED model: OU stick wander, level changes, wall recentring; no
              operator data exist) in 2-minute chunks

Scored with world truth (bench only): the team controller re-tuned on the final model by bench.m1's rule
(``m1.tune``, ``m1.feed_forward``) and flown on the TRUE plant (``m1.run_task``, ``m1.task_metrics``); success as
bench.m1. False ready = ready declared and the true task fails. Reference rows: 'team' (original gains, no model)
and 'oracle' (true parameters through the same rule: DIAGNOSTIC of task feasibility, never a method).

Dev seeds 0-9 only (the lead keeps 100+ and fresh generated configs for the final runs).

    .venv/bin/python -m bench.time_to_ready --scenarios cat_dock rov_small_dock --seeds 0 1 --jobs 8
    .venv/bin/python -m bench.time_to_ready --summary
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np

from bench import m1 as M1
from bench import m1_model as MM
from hydroid.plans import loop as LP
from hydroid.plans import plans as PP
from world import logs as WL
from world import online as O
from world import pool as WP

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path(os.environ.get('HYDROID_RUNS', '~/.cache/hydroid-runs/2026-12')).expanduser() / 'ttr'
BUDGET_S = M1.BUDGET_S       # 1200 s, as bench.m1 (field practice ~15-25 min)
CHUNK_S = LP.BATCH_S         # fixed and manual methods run in chunks of the adaptive batch length
METHODS = ('adaptive', 'quick', 'standard', 'fixed_len', 'manual')
AXMAP = {'x': 'surge', 'y': 'sway', 'z': 'heave', 'yaw': 'yaw'}


# ================================================================================================ scenarios
def _lem_scen(base, name, pool, centre, A, B, Tl, yaw_mode, yaw_amp, tol, start_z, note, env=None):
    c = np.array(centre, float)
    ref_pool = M1._lemniscate(c, A, B, Tl, yaw_mode, yaw_amp=yaw_amp)
    p0, r0, _, _ = ref_pool(0.0)
    has_pos = O._has_pos_aid(base.suite())
    start = (float(c[0]), float(c[1]), start_z)
    off = np.zeros(3) if has_pos else np.array([start[0], start[1], 0.0])
    segs = [M1.TaskSeg('hold', 10.0, 'hold', sp=dict(pos=p0 - off, rpy=tuple(r0))),
            M1.TaskSeg('figure8', 2 * Tl, 'track', ref=M1._shift(ref_pool, off))]
    task = M1.Task('track', base.task.axes, segs, off, pos_axes=base.task.pos_axes, tol_rms=tol)
    return replace(base, name=name, pool=pool, task=task, start=start, start_rpy=tuple(r0), id_start=start,
                   env=env if env is not None else base.env, note=note)


def cat_basin_fig8(seed=0):
    """Owner-like catamaran (FL derated 0.65, boat suite: no position aid) in the 40x25x1.8 basin, no waterfall,
    the dock PID tracking a 12 x 6 m lemniscate at 0.8 m/s peak (2x the Nav2 0.4 m/s cap): the speed-extrapolation
    case (November: test speeds outran the fit's)."""
    base = M1.cat_dock(seed)
    A, B = 6.0, 3.0
    Tl = 2 * np.pi * np.hypot(A, B) / 0.8
    s = _lem_scen(base, 'cat_basin_fig8', WP.preset('basin'), (20.0, 12.5, base.start[2]), A, B, Tl, 'tangent', 0.0,
                  0.3, base.start[2], 'boat figure-8 at 0.8 m/s peak in the 40x25 basin', env=WP.Env())
    return replace(s, suite=lambda: WL.owner_boat())


def rov_tank_fig8(seed=0):
    """BlueROV2 Heavy (rov_fig8_fast faults, mocap, team LQR) in a 10x5x2 tank: a 2.5 x 1.0 m lemniscate at 1.0 m
    depth, 30 s per lap, heading wave 0.3 rad, tether to the short wall."""
    base = M1.rov_fig8_fast(seed)
    env = WP.Env(tether=WP.Tether(anchor=(0.0, 2.5, 0.0), length=12.0))
    return _lem_scen(base, 'rov_tank_fig8', WP.preset('tank'), (5.0, 2.5, 1.0), 2.5, 1.0, 30.0, 'wave', 0.3, 0.2,
                     1.0, 'BlueROV2 figure-8 in a 10x5 tank', env=env)


def rov_small_dock(seed=0):
    """BlueROV2 Heavy in the smallest team pool (3x2x2), mocap, team LQR: station keeping with 0.4 m x steps, depth
    steps 0.8 <-> 1.2 m and heading steps, 12 s per goal (capture 0.10 m / 0.08 rad for 1 s), tether to the short
    wall. The arena where most steady holds do not fit."""
    base = M1.rov_fig8_fast(seed)
    pool = WP.preset('small')
    goals = [((1.5, 1.0, 0.8), 0.0), ((1.9, 1.0, 0.8), 0.0), ((1.9, 1.0, 1.2), 0.6), ((1.1, 1.0, 1.2), 0.6),
             ((1.1, 1.0, 0.8), -0.4), ((1.5, 1.0, 1.0), 0.0)]
    segs = [M1.TaskSeg(f'goal_{k}', 12.0, 'hold', sp=dict(pos=np.array(g, float), rpy=(0.0, 0.0, y)))
            for k, (g, y) in enumerate(goals)]
    task = M1.Task('dock', base.task.axes, segs, np.zeros(3), pos_axes=(0, 1, 2),
                   capture=dict(pos_m=0.10, yaw_rad=0.08, hold_s=1.0), settle_s=6.0)
    env = WP.Env(tether=WP.Tether(anchor=(0.0, 1.0, 0.0), length=8.0))
    return replace(base, name='rov_small_dock', pool=pool, task=task, start=(1.5, 1.0, 0.8), start_rpy=(0.0, 0.0, 0.0),
                   id_start=(1.5, 1.0, 1.0), env=env, speedup=1.0, note='BlueROV2 station/depth steps in 3x2x2')


GEN_SEEDS = tuple(range(2000, 2024))   # generator v2 configs already used in development (bench/generality v2 set)


def gen_profile_path(gseed):
    """World profile of generated config ``gseed`` (world.generate v2) as a JSON file world.vehicles.load accepts."""
    from world import generate as GN
    d = RUNS / 'gen'
    d.mkdir(parents=True, exist_ok=True)
    p = d / f'gen_{gseed}.json'
    if not p.exists():
        tmp = p.with_suffix(f'.{os.getpid()}.tmp')
        tmp.write_text(json.dumps(GN.profile(gseed, version=2), default=_js))
        os.replace(tmp, p)
    return str(p)


def gen_scenario(gseed, seed=0):
    """A generated vehicle (world.generate v2) in its venue (bench.generality.pool_for / suite_for / env_for, its own
    assembly faults), the ASSUMED team PID (world.scenarios._team_pid) on its actuated axes, tracking a lemniscate
    sized to the pool (A = min(0.2 L, 3 m), B = A / 2) at 0.4 m/s peak with the heading along the path, after a 10 s
    hold; tol 0.3 m RMS."""
    from bench import generality as G
    from world import generate as GN, scenarios as WS
    from world.describe import describe
    path = gen_profile_path(gseed)
    prof = json.loads(Path(path).read_text())
    pool = G.pool_for(prof)
    spec = describe(path, pool, tables=True)
    sub = bool(prof['generator']['submerged'])
    ax = spec.axes()
    if 'surge' not in ax or 'yaw' not in ax or (sub and 'heave' not in ax):
        raise ValueError(f'gen{gseed}: needs surge and yaw (and heave if submerged) authority, has {ax}')
    axes = tuple(a for a, b in (('x', 'surge'), ('y', 'sway'), ('z', 'heave'), ('yaw', 'yaw')) if b in ax)
    card = WS._team_pid(spec, axes, name=f'team_pid_gen{gseed}')
    lo, hi = pool.extent
    c = 0.5 * (lo + hi)
    L = float(min(hi - lo))
    z = float(np.clip(0.4 * pool.depth, 0.6, 1.5)) if sub else float(spec.prior.get('z0', 0.0)) if spec.prior else 0.0
    A = float(min(0.2 * L, 3.0))
    B = 0.5 * A
    Tl = 2 * np.pi * np.hypot(A, B) / 0.4
    centre = np.array([c[0], c[1], z])
    suite = (lambda: G.suite_for(prof))
    has_pos = O._has_pos_aid(suite())
    ref_pool = M1._lemniscate(centre, A, B, Tl, 'tangent')
    p0, r0, _, _ = ref_pool(0.0)
    start = (float(c[0]), float(c[1]), z)
    off = np.zeros(3) if has_pos else np.array([start[0], start[1], 0.0])
    segs = [M1.TaskSeg('hold', 10.0, 'hold', sp=dict(pos=p0 - off, rpy=tuple(r0))),
            M1.TaskSeg('figure8', 2 * Tl, 'track', ref=M1._shift(ref_pool, off))]
    task = M1.Task('track', axes, segs, off, pos_axes=(0, 1, 2) if sub else (0, 1), tol_rms=0.3)
    faults = GN.faults(prof, session_seed=1000 * seed + 7, session_s=BUDGET_S)
    return M1.Scenario(f'gen{gseed}', path, pool, suite, G.env_for(prof, pool, seed), faults, card, task, start,
                       tuple(r0), 1.0, start, note=f'generated {prof["generator"]["family"]} '
                                                   f'{prof["generator"]["layout"]} in {pool.name}')


SCENARIOS = {**{k: v for k, v in M1.SCENARIOS.items() if k != 'auv_depth_steps'},
             'cat_basin_fig8': cat_basin_fig8, 'rov_tank_fig8': rov_tank_fig8, 'rov_small_dock': rov_small_dock}
SCENARIOS.update({f'gen{g}': (lambda seed=0, g=g: gen_scenario(g, seed)) for g in GEN_SEEDS})
NAMED = [k for k in SCENARIOS if not k.startswith('gen')]


# ================================================================================================ public -> loop inputs
def margin_of(spec):
    """Wall margin: half the vehicle's largest dimension + 0.3 m (odometry error and reaction), at least 0.4 m."""
    hb = getattr(spec, 'hull_box', None)
    size = max(float(hb[1] - hb[0]), float(hb[2])) if hb else 1.0
    return max(0.5 * size + 0.3, 0.4)


def loop_task(scen, public):
    """The scenario's task as the loop sees it (public information: the reference, the card, the stack timing)."""
    t = scen.task
    card = public['card']
    axes = tuple(AXMAP[a] for a in t.axes if a in AXMAP)
    sd = float(public['odom_age'] + card.delay + 0.5 / card.rate)
    track = [s for s in t.segs if s.kind == 'track']
    if track:
        s = track[0]
        Tl = s.T / 2.0
        ts = np.arange(0.0, Tl, 0.1)
        nus = np.array([M1._ref_nu(s.ref, x)[0] for x in ts])
        w = 2 * np.pi / Tl
        speed, amp, tol = {}, {}, {}
        for a in axes:
            v = max(float(np.max(np.abs(nus[:, LP.BODY[a]]))), 0.05 if a != 'yaw' else 0.05)
            speed[a], amp[a] = v, v / w
            tol[a] = M1.TOL_ANG if a == 'yaw' else float(t.tol_rms)
        return LP.Task(axes, amp, tol, speed, 'track', duration=float(min(s.T, 90.0)), effort_limit=card.effort_limit,
                       sensor_delay=sd)
    sps = [s.sp for s in t.segs if s.kind == 'hold']
    amp = {}
    for a in axes:
        if a == 'yaw':
            d = [abs(float(M1.wrap(sps[k + 1]['rpy'][2] - sps[k]['rpy'][2]))) for k in range(len(sps) - 1)]
        else:
            i = {'surge': 0, 'sway': 1, 'heave': 2}[a]
            d = [abs(float(sps[k + 1]['pos'][i] - sps[k]['pos'][i])) for k in range(len(sps) - 1)]
        d = [x for x in d if x > 1e-6]
        amp[a] = float(np.mean(d)) if d else 0.2
    tol = {a: (t.capture['yaw_rad'] if a == 'yaw' else t.capture['pos_m']) for a in axes}
    hold = float(t.segs[0].T)
    return LP.Task(axes, amp, tol, {}, 'dock', duration=4 * hold, hold=hold, settle=float(t.settle_s),
                   effort_limit=card.effort_limit, sensor_delay=sd)


def arena_of(public):
    sp = public['spec']
    home = np.asarray(public['home'], float)
    return LP.Arena(np.asarray(public['pool_odom'], float), home if not public['surface'] else home[:2],
                    None if public['surface'] else float(public['depth']), margin_of(sp))


def effort_map_of(public):
    """The team stack's mixer (public: description, PWM map, card): body effort -> logged thruster command."""
    alloc = O.Allocator(public['spec'], public['pmap'], public['card'])
    n = public['spec'].n
    return lambda e: M1._a_log(alloc, e, n)


# ================================================================================================ execution
def program(public, prims, reset_s=LP.RESET_S, heading=0.0):
    """Primitives as world Segments (bench.m1.plan_program for an arbitrary list): the team's controller returns the
    vehicle home between primitives; submerged primitives run on top of the team's hold of roll, pitch, depth and
    heading minus the primitive's own axes; stills open loop. ``heading`` (rad): the home heading of this batch (the
    first primitive is preceded by a turn to it)."""
    card = public['card']
    home = public['home']
    sp = dict(pos=np.asarray(home, float), rpy=np.array([0.0, 0.0, heading]), lin=np.zeros(3), ang=np.zeros(3))
    prog = []
    for k, p in enumerate(prims):
        if (k or heading) and (p.kind != 'still' or k == 0):
            prog.append(O.Segment(f'reset_{k}', reset_s, lambda t, ctx: O.Request(sp=sp, axes=tuple(card.axes)),
                                  dict(kind='hold', axes=list(card.axes))))
        bounds = np.cumsum([0.0] + [ph[0] for ph in p.phases])
        hold = ()
        if not public['surface'] and p.kind != 'still':
            own = {M1.PLAN_AXIS.get(a) for a in str(p.axis).split('+')}
            hold = tuple(a for a in card.axes if a in M1.HOLD_SUB and a not in own)

        def fn(t, ctx, p=p, bounds=bounds, hold=hold):
            i = min(int(np.searchsorted(bounds, t, side='right') - 1), len(p.phases) - 1)
            cmd = np.asarray(p.phases[i][1], float)
            kw = dict(sp=sp, axes=hold) if hold else {}
            return O.Request(a=cmd.copy(), **kw) if p.space == 'thrusters' else O.Request(e=cmd.copy(), **kw)
        prog.append(O.Segment(f'{p.kind}_{p.axis or p.thruster}_{k}', p.duration, fn,
                              dict(kind=p.kind, axis=p.axis, level=float(p.level), space=p.space,
                                   closed=bool(hold), held=list(hold))))
    return prog


class ManualBatch:
    def __init__(self, T, seed):
        self.T, self.seed = T, seed

    def __str__(self):
        return f'manual {self.T:.0f} s'


class ManualProposer:
    """Chunks of manual driving by the world's ASSUMED operator model (world.online.Manual)."""
    name = 'manual'

    def __init__(self, seed, chunk=CHUNK_S):
        self.seed, self.chunk, self.k = seed, chunk, 0

    def first(self, st):
        return self.next(st)

    def next(self, st):
        self.k += 1
        return ManualBatch(min(self.chunk, max(st.remaining, 0.0)), 1000 * self.seed + self.k)


class Executor:
    def __init__(self, pool):
        self.pool = pool
        self.contact = []
        pub = pool.public
        poly = np.asarray(pub['pool_poly'], float)
        dims = poly.max(0) - poly.min(0)
        self.manual_margin = float(min(1.5, 0.3 * dims.min()))
        card = pub['card']
        self.manual_axes = tuple(a for a in ('x', 'y', 'z', 'yaw') if a in card.axes and
                                 (a != 'z' or not pub['surface']))
        self.batches = 0
        self.rotate = os.environ.get('TTR_ROTATE', '0') == '1' and 'yaw' in card.axes   # opt-in (not in dev5)

    def heading(self):
        """Home heading of the next primitive batch: 0, 90, 180, 270 deg in turn (LP.HEADINGS), so a world-fixed current
        and a body-fixed force bias are told apart (12-06: from one heading the EE read thruster spread as a 4 cm/s
        current; manual driving, all headings, did not)."""
        return float(LP.HEADINGS[self.batches % len(LP.HEADINGS)]) if self.rotate else 0.0

    def __call__(self, batch):
        pool = self.pool
        if pool.remaining < 1.0:
            raise LoopBudget()
        if isinstance(batch, ManualBatch):
            op = O.Manual(axes=self.manual_axes, seed=batch.seed, margin=self.manual_margin)
            prog = op.segment(batch.T)
        else:
            prog = program(pool.public, batch, heading=self.heading())
            self.batches += 1
        u0 = pool.used
        log = pool.run(prog, name=str(type(batch).__name__))
        tr = pool._hidden[-1]['truth']                       # bench bookkeeping only (never to the loop)
        self.contact.append(round(float(np.sum(tr['contact']) * np.median(np.diff(tr['t']))), 2))
        return log, pool.used - u0


class LoopBudget(Exception):
    pass


# ================================================================================================ one run
def to_m1(belief, spec):
    if belief is None:
        return None
    if belief.kind == 'pem':
        return MM.from_card(belief.model.card, spec, name='pem')
    if belief.kind == 'prior':                       # the description's prior handed on (loop select_prior)
        return MM.from_physical(belief.model, spec, (0.0, 0.0), name='prior')
    f = belief.model
    return MM.from_physical(f.physical(), spec, f.current, name='ee')


REL = 1.25   # task infeasible at its tolerance even with the true parameters: control-ready = within 25 % of the
#              oracle's error (the same retune on the true plant parameters) on that seed


def ctrl_track_rms(task, log):
    """Track RMS position error in the controller's own frame (logged odometry vs the odometry-frame reference):
    separates control from estimator drift when the suite has no position aid (as bench.m1 does for docking)."""
    e, _ = ctrl_track_errors(task, log)
    return float(np.sqrt(np.mean(e ** 2))) if len(e) else np.nan


def ctrl_track_errors(task, log):
    """(per-sample controller-frame position errors inside the scored part, sample period s)."""
    od = log['odom']
    t0 = float(log.meta['segments'][0]['t0']) if log.meta.get('segments') else 0.0
    odt = replace(task, to_pool=np.zeros(3))
    t = np.asarray(od.t, float) - t0
    m, ep, _ = M1.track_errors(odt, t, np.asarray(od['pos'], float), np.asarray(od['rpy'], float)[:, 2])
    return ep[m], float(np.median(np.diff(t))) if len(t) > 1 else 0.1


def true_score(scen, seed, public, model, nominal):
    card, plants = M1.tune(model, scen, public, nominal)
    log, hidden = M1.run_task(scen, seed, card, model, public)
    met = M1.task_metrics(scen.task, hidden['truth'], log)
    if scen.task.kind == 'track':
        met['rms_ctrl'] = ctrl_track_rms(scen.task, log)
    me = {a: round(p['m'], 3) for a, p in plants.items()}
    return met, me


def task_error(scen, met):
    """The error the success test uses: true pose with a position aid, the controller frame without one."""
    if scen.task.kind == 'track':
        return met['rms_pos'] if scen.has_pos_aid else met['rms_ctrl']
    return met.get('rms_ctrl', met['rms_pos'])


def success(scen, met, ref):
    """``ref=None``: the HEADLINE success (REALITY 2, no oracle scoring): the team's controller, retuned on the fitted
    model and flown on the TRUE plant, meets the team's own tolerance (track error <= tol, every dock goal captured; no
    contact). With ``ref`` (the oracle, context column success_vs_oracle only): where the oracle fails the target on
    this seed, within REL x the oracle's error / at least the oracle's captures. Returns (ok, target)."""
    tol = scen.task.tol_rms
    if scen.task.kind == 'track':
        e = task_error(scen, met)
        target = tol if ref is None or ref['err'] <= tol else REL * ref['err']
        return bool(e <= target and met['contact_s'] == 0.0), float(target)
    if met['success'] or ref is None or ref['success']:
        return bool(met['success']), np.nan
    return bool(met.get('captured_ctrl', 0) >= ref['captured'] and met['contact_s'] == 0.0), np.nan


def reachable_ref(scen, ref):
    """Scenario-design column (never a criterion): the exact-parameter reference meets the team's tolerance on this
    seed (track: its error <= tol; dock: every goal captured)."""
    if scen.task.kind == 'track':
        return bool(ref['err'] <= scen.task.tol_rms)
    return bool(ref['success'])


def oracle_ref(scen_name, seed, tag='dev'):
    """The oracle's task error on this seed (cached on disk): the feasibility reference of ``success``."""
    f = RUNS / tag / f'oracle_{scen_name}_s{seed}.json'
    if f.exists():
        return json.loads(f.read_text())
    scen = SCENARIOS[scen_name](seed)
    pub = M1.public_info(scen)
    spec = pub['spec']
    om = MM.oracle_model(scen.vehicle, scen.pool, scen.faults, 1000 * seed + 900, spec)
    met, _ = true_score(scen, seed, pub, om, MM.nominal_model(spec))
    ref = dict(err=task_error(scen, met), success=bool(met['success']), captured=met.get('captured_ctrl', 0))
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(ref, default=_js))
    os.replace(tmp, f)
    return ref


def _env_default(name, default):
    return os.environ.get(name, default)


def run_method(scen_name, seed, method, backend='ee', budget=BUDGET_S, fixed_s=None, say=print, tag='dev',
               fly=None, agree_scale=None, select_prior=None, current_gains=None):
    """One run. The loop options are explicit arguments (the harness pins them); None reads the TTR_* environment
    variable with the recorded default: fly TTR_FLY_TASK '1', agree_scale TTR_AGREE_SCALE 'one', select_prior
    TTR_SELECT_PRIOR '1', current_gains TTR_CURRENT_GAINS '1'. The values used are written to the row ('config')."""
    fly_on = _env_default('TTR_FLY_TASK', '1') == '1' if fly is None else bool(fly)
    agree_scale = _env_default('TTR_AGREE_SCALE', 'one') if agree_scale is None else agree_scale
    select_prior = _env_default('TTR_SELECT_PRIOR', '1') == '1' if select_prior is None else bool(select_prior)
    current_gains = _env_default('TTR_CURRENT_GAINS', '1') == '1' if current_gains is None else bool(current_gains)
    config = dict(fly_task=fly_on, agree_scale=agree_scale, select_prior=select_prior, current_gains=current_gains)
    scen = SCENARIOS[scen_name](seed)
    pool = M1.PoolSide(scen, seed, budget if fixed_s is None else fixed_s)
    pub = pool.public
    spec = pub['spec']
    task = loop_task(scen, pub)
    arena = arena_of(pub)
    em = effort_map_of(pub)
    if method == 'adaptive':
        prop = 'adaptive'
    elif method in ('quick', 'standard', 'fixed_len'):
        plan = 'quick' if method == 'quick' else 'standard'
        prop = LP.Fixed(PP.PLANS[plan](spec, thrusters=True), CHUNK_S, cycle=True, name=method)
    elif method == 'hybrid':                                # the standard set once, then the adaptive designer
        prop = LP.Hybrid(PP.PLANS['standard'](spec, thrusters=True), CHUNK_S)
    elif method == 'manual':
        prop = ManualProposer(seed)
    else:
        raise ValueError(method)
    ex = Executor(pool)
    t0 = time.time()
    fly = make_fly_task(scen, seed, pub, spec) if fly_on else None
    res = LP.run(_stoppable(ex), spec, task, arena, propose=prop, budget_s=pool.budget, backend=backend,
                 effort_map=em, say=lambda m: say(f'[{scen_name} s{seed} {method}] {m}'), seed=seed,
                 terminate=(method != 'fixed_len'), agree_scale=agree_scale,
                 fly_task=fly, select_prior=select_prior, current_gains=current_gains)
    wall = time.time() - t0
    nominal = MM.nominal_model(spec)
    gains = getattr(res, 'gains', 'retuned')
    model = None if gains == 'current' else to_m1(res.belief, spec)   # None: the team's own card
    met, me = true_score(scen, seed, pub, model, nominal)
    ref = oracle_ref(scen_name, seed, tag)                 # context only (best achievable with exact parameters)
    ok, _ = success(scen, met, None)                       # headline: the team's tolerance met on the true plant
    ok_rel, target = success(scen, met, ref)
    ready = res.verdict == 'ready'
    sc = setup_cols(scen, res, spec)
    contact = float(sum(np.sum(h['truth']['contact']) * np.median(np.diff(h['truth']['t'])) for h in pool._hidden))
    row = dict(scenario=scen_name, seed=seed, method=method, backend=backend, verdict=res.verdict, stop=res.stop,
               agree_scale=agree_scale, config=json.dumps(config),
               reachable=reachable_ref(scen, ref), ready=ready, ready_s=round(res.ready_s, 1) if ready else '', pool_s=round(res.pool_s, 1),
               rounds=len(res.rounds), success=ok, false_ready=bool(ready and not ok), success_m1=bool(met['success']),
               never_ready_feasible=bool(not ready and not sc['correct_stop'] and ok),
               success_vs_oracle=ok_rel, task_err=task_error(scen, met), target=target, oracle_err=ref['err'],
               rms_pos=met['rms_pos'], max_pos=met['max_pos'], rms_yaw=met['rms_yaw'], contact_s=met['contact_s'],
               captured_ctrl=met.get('captured_ctrl', ''), rms_ctrl=met.get('rms_ctrl', ''),
               id_contact_s=round(contact, 2), wall_s=round(wall, 1), kappa=res.rounds[-1].get('kappa') if res.rounds
               else '', model=('current gains' if gains == 'current' else
                                     res.belief.kind if res.belief else ''), m_e=json.dumps(me),
               final_a=res.final.get('a', '') if hasattr(res, 'final') else '',
               notes=json.dumps(res.notes), limits=json.dumps(res.limits, default=float), reason=res.reason,
               d_margin='noise' if fly is not None else '', tol=tol_of(scen), warnings=json.dumps(res.warnings), **sc)
    trace = dict(row=row, rounds=res.rounds, sessions=pool.sessions, session_contact_s=ex.contact,
                 task=dict(axes=task.axes, amp=task.amp, speed=task.speed, tol=task.tol, kind=task.kind,
                           sensor_delay=task.sensor_delay), arena=dict(radius=arena.radius(), margin=arena.margin))
    return row, trace


FLY_SEED = 600   # (d) flights: session seeds 1000 seed + 600 + k (identification sessions use + 10 + k, the scored
#                  task + 900: the scored flight is never the validation flight)


def make_fly_task(scen, seed, pub, spec):
    """(d) for the bench: the team's controller retuned on the current model by bench.m1's rule (the same retune
    the true score uses) flies the whole task in a fresh session; judged from the LOG only (controller frame:
    odometry vs reference / setpoint), as the team would watch it: track: hydroid.plans.loop.judge_track (the
    flight's own RMS with its own bootstrap noise as the margin); dock: hydroid.plans.loop.judge_dock (every goal
    captured, steady error within the capture box).
    Truth from that session is never read. Its duration is charged as pool time."""
    nominal = MM.nominal_model(spec)
    k = [0]

    def fly(belief):
        k[0] += 1
        model = to_m1(belief, spec)
        card, _ = M1.tune(model, scen, pub, nominal)
        ss = O.SessionSpec(scen.vehicle, scen.pool, scen.suite(), M1.task_program(scen, pub, model),
                           seed=1000 * seed + FLY_SEED + k[0], start_pos=scen.start, start_rpy=scen.start_rpy,
                           env=scen.env, faults=scen.faults, card=card, soc0=scen.soc0,
                           odom_offset=tuple(scen.task.to_pool) if not scen.has_pos_aid else (0.0, 0.0, 0.0))
        log, _ = O.simulate(ss)                       # the second value is the truth record: not used
        secs = float(sum(sg.T for sg in scen.task.segs))
        if scen.task.kind == 'track':
            e, dt = ctrl_track_errors(scen.task, log)
            return dict(LP.judge_track(e, dt, scen.task.tol_rms, seed=k[0]), seconds=secs, k=k[0])
        g = M1.ctrl_dock_metrics(scen.task, log)
        cap = int(sum(np.isfinite(x['t_capture']) for x in g))
        return dict(LP.judge_dock(cap, len(g), [x['rms_pos'] for x in g], scen.task.capture['pos_m']),
                    seconds=secs, k=k[0])
    return fly


def _stoppable(ex):
    def run(batch):
        try:
            return ex(batch)
        except (LoopBudget, M1.BudgetExceeded):
            return None, 0.0
    return run


def reference_rows(scen_name, seed, tag='dev'):
    """'team' (original gains) and 'oracle' (true parameters through the same retune; diagnostic of feasibility)."""
    scen = SCENARIOS[scen_name](seed)
    pub = M1.public_info(scen)
    spec = pub['spec']
    nominal = MM.nominal_model(spec)
    rows = []
    for name, model in (('team', None),
                        ('oracle', MM.oracle_model(scen.vehicle, scen.pool, scen.faults, 1000 * seed + 900, spec))):
        met, me = true_score(scen, seed, pub, model, nominal)
        ok, target = success(scen, met, None)                  # the team's tolerance met on the true plant
        rows.append(dict(scenario=scen_name, seed=seed, method=name, backend='', verdict='', stop='', ready='',
                         ready_s='', pool_s=0.0, rounds=0, success=ok, success_m1=bool(met['success']),
                         task_err=task_error(scen, met), target=target, false_ready='',
                         rms_pos=met['rms_pos'], max_pos=met['max_pos'], rms_yaw=met['rms_yaw'],
                         contact_s=met['contact_s'], captured_ctrl=met.get('captured_ctrl', ''),
                         rms_ctrl=met.get('rms_ctrl', ''), m_e=json.dumps(me), tol=tol_of(scen),
                         feasible=reached(scen, met) if name == 'oracle' else ''))
    return rows


ROT_TRUE_DEG = 5.0   # bench-side: a thruster rotated at least this much counts as truly misoriented when scoring a stop


def true_wiring_faults(scen):
    """{thruster index: set of kinds} of the scenario's hidden faults a fit cannot absorb (bench-side scoring only)."""
    f, out = scen.faults, {}
    for i, sg in (f.sign or {}).items():
        if sg < 0:
            out.setdefault(int(i), set()).add('reversed')
    for i in (f.dead or ()):
        out.setdefault(int(i), set()).add('dead')
    for i, r in (f.rot or {}).items():
        if np.degrees(np.linalg.norm(r)) >= ROT_TRUE_DEG:
            out.setdefault(int(i), set()).add('misoriented')
    if f.perm is not None:
        for i, c in enumerate(f.perm):
            if int(c) != i:
                out.setdefault(i, set()).add('permuted')
    return out


def setup_cols(scen, res, spec):
    """Scoring of a stop on a setup flag ('fix thruster X'): correct when every flagged thruster truly has a wiring
    fault (a reversed flag on a reversed thruster, etc.; a permuted flag on any permuted channel); partial when some
    but not all flags are true (the stop is warranted, one instruction is spurious); false when none is."""
    truth = true_wiring_faults(scen)
    st = res.stop == 'setup'
    fl = res.rounds[-1].get('flags', []) if (st and res.rounds) else []
    hit = [f['verdict'] in truth.get(int(f['index']), set()) for f in fl]
    ok = st and bool(fl) and all(hit)
    return dict(setup_stop=st, correct_stop=bool(ok), partial_stop=bool(st and any(hit) and not all(hit)),
                false_stop=bool(st and not any(hit)),
                wiring_fault=json.dumps({str(k): sorted(v) for k, v in truth.items()}),
                flags=json.dumps([f'{f["name"]}:{f["verdict"]}' for f in fl]))


def tol_of(scen):
    return scen.task.tol_rms if scen.task.kind == 'track' else scen.task.capture['pos_m']


def reached(scen, met):
    """The team's own tolerance met (track RMS <= tol, every dock goal captured; no contact): on the oracle row this
    is the scenario's feasibility check (scenario design, never a method's score)."""
    if scen.task.kind == 'track':
        return bool(task_error(scen, met) <= scen.task.tol_rms and met['contact_s'] == 0.0)
    return bool(met['success'])


# ================================================================================================ driver
FIELDS = ['scenario', 'seed', 'method', 'backend', 'agree_scale', 'verdict', 'stop', 'ready', 'ready_s', 'pool_s', 'rounds',
          'success', 'false_ready', 'never_ready_feasible', 'success_vs_oracle', 'success_m1', 'task_err', 'target', 'oracle_err', 'rms_pos', 'max_pos', 'rms_yaw', 'contact_s', 'captured_ctrl', 'rms_ctrl',
          'id_contact_s', 'wall_s', 'kappa', 'model', 'm_e', 'final_a', 'notes', 'limits', 'reason', 'd_margin', 'tol',
          'feasible', 'reachable', 'config', 'warnings', 'setup_stop', 'correct_stop', 'partial_stop', 'false_stop', 'wiring_fault', 'flags', 'error']


def job(args):
    """One (scenario, seed, method group) job; writes its rows and traces under RUNS/<tag>/."""
    scen_name, seed, group, backend, tag = args
    out = RUNS / tag
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    log = open(out / f'{scen_name}_s{seed}_{"+".join(group)}.log', 'w')

    def say(m):
        log.write(m + '\n')
        log.flush()
    t_ad = None
    for method in group:
        try:
            if method == 'reference':
                rows += reference_rows(scen_name, seed, tag)
                continue
            fixed_s = None
            if method == 'fixed_len':
                if t_ad is None:
                    f = out / f'{scen_name}_s{seed}_adaptive.json'
                    if f.exists():
                        t_ad = json.loads(f.read_text())['row']['pool_s']
                if t_ad is None:
                    raise RuntimeError('fixed_len needs the adaptive run of this seed first')
                fixed_s = float(t_ad)
            row, trace = run_method(scen_name, seed, method, backend, fixed_s=fixed_s, say=say, tag=tag)
            if method == 'adaptive':
                t_ad = row['pool_s']
            (out / f'{scen_name}_s{seed}_{method}.json').write_text(json.dumps(trace, default=_js))
            rows.append(row)
            say(f'ROW {json.dumps(row, default=_js)}')
        except Exception as ex:                                     # noqa: BLE001  a failed run is a result
            say(traceback.format_exc())
            rows.append(dict(scenario=scen_name, seed=seed, method=method, backend=backend,
                             error=f'{type(ex).__name__}: {ex}'))
    with open(out / f'{scen_name}_s{seed}_{"+".join(group)}.rows.json', 'w') as fh:
        json.dump(rows, fh, default=_js)
    log.close()
    return rows


def _js(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def collect(tag):
    rows = []
    for f in sorted((RUNS / tag).glob('*.rows.json')):
        rows += json.loads(f.read_text())
    return rows


def write_csv(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as fh:
        w = csv.DictWriter(fh, FIELDS, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)


# ================================================================================================ summary
def boot(vals, fn, n=2000, seed=0, q=(0.05, 0.95)):
    vals = list(vals)
    if not vals:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    est = fn(vals)
    bs = [fn([vals[i] for i in rng.integers(0, len(vals), len(vals))]) for _ in range(n)]
    bs = [b for b in bs if np.isfinite(b)]
    if not bs:
        return (est, np.nan, np.nan)
    return (est, float(np.quantile(bs, q[0])), float(np.quantile(bs, q[1])))


def _ttr(r, budget=BUDGET_S):
    """Pool seconds to a correct terminal verdict: a ready that holds on the true plant, or a correct stop on a setup
    flag ('fix thruster X'); a run never reaching one, or declaring a false ready, counts as the budget (censored), so
    no method gains TTR by declaring ready wrongly."""
    T = lambda v: str(v).lower() == 'true'      # noqa: E731
    if T(r.get('ready')) and r.get('ready_s') not in ('', None) and not T(r.get('false_ready')):
        return float(r['ready_s'])
    if T(r.get('correct_stop')):
        return float(r['pool_s'])
    return float(budget)


def rescore(rows):
    """Headline success / false_ready / never_ready_feasible recomputed from a row's own columns (for result files
    written before the 12-07 redefinition: success was within 1.25 x the oracle where the oracle missed tol)."""
    T = lambda v: str(v).lower() == 'true'      # noqa: E731
    for r in rows:
        if r.get('error') or r.get('tol') in ('', None):
            continue
        if r.get('target') not in ('', None) and str(r.get('target')) != 'nan' or r.get('captured_ctrl') in ('', None):
            ok = float(r['task_err']) <= float(r['tol']) and float(r.get('contact_s') or 0.0) == 0.0     # track
        else:
            ok = T(r['success_m1'])                                                                       # dock
        r['success'] = ok
        if r.get('method') in ('team', 'oracle'):   # context rows: success only (they never declare ready)
            continue
        r['false_ready'] = T(r['ready']) and not ok
        r['never_ready_feasible'] = (not T(r['ready'])) and not T(r.get('correct_stop')) and ok
    return rows


def _line(g, budget):
    """ready, correct / false setup stops, TTR mean [CI] and median, true success [CI], false-ready rate [CI]."""
    T = lambda v: str(v).lower() == 'true'      # noqa: E731
    rd = [r for r in g if T(r['ready'])]
    cs = sum(T(r.get('correct_stop')) for r in g)
    fs = sum(T(r.get('false_stop')) for r in g)
    ps = sum(T(r.get('partial_stop')) for r in g)
    tt = boot([_ttr(r, budget) for r in g], np.mean)
    med = float(np.median([_ttr(r, budget) for r in g]))
    sc = boot([T(r['success']) for r in g], np.mean)
    fr = boot([T(r['false_ready']) for r in rd], np.mean) if rd else (np.nan, np.nan, np.nan)
    nf = sum(T(r.get('never_ready_feasible')) for r in g)
    ps = float(np.mean([float(r['pool_s']) for r in g]))
    return (f'{len(rd)}/{len(g)} | {cs} / {ps} / {fs} | {tt[0]:.0f} [{tt[1]:.0f}, {tt[2]:.0f}] | {med:.0f} | '
            f'{sc[0]:.2f} [{sc[1]:.2f}, {sc[2]:.2f}] | {sum(T(r["false_ready"]) for r in rd)}/{len(rd)} = '
            f'{fr[0]:.2f} [{fr[1]:.2f}, {fr[2]:.2f}] | {nf} | {ps:.0f} |')


HEAD = ('| ready | setup stops correct / partial / false | TTR s mean [90 % CI] (never = budget) | TTR median | success: team '
        'tol on the true plant [CI] | false ready / ready [CI] | not ready but feasible | pool s used |')


def summarize(rows, budget=BUDGET_S):
    """Markdown, headline first: every scenario counted (infeasible ones too), per method; then the benchmark-context
    feasibility split; then per scenario. Bootstrap 90 % intervals resample runs (seeds)."""
    T = lambda v: str(v).lower() == 'true'      # noqa: E731
    order = ['adaptive', 'quick', 'standard', 'fixed_len', 'manual']
    ok = [r for r in rows if not r.get('error')]
    out = ['All scenarios (headline):', '', '| method | n ' + HEAD, '|---|---|---|---|---|---|---|---|---|---|']
    for m in order:
        g = [r for r in ok if r['method'] == m]
        if g and m != 'fixed_len':
            out.append(f'| {m} | {len(g)} | ' + _line(g, budget))
        elif g:
            s = boot([T(r['success']) for r in g], np.mean)
            out.append(f'| fixed_len | {len(g)} | – | – | – | – | {s[0]:.2f} [{s[1]:.2f}, {s[2]:.2f}] | – | – | – |')
    err = [r for r in rows if r.get('error')]
    if err:
        out += ['', f'{len(err)} runs crashed: ' + '; '.join(f'{r["scenario"]} s{r["seed"]} {r["method"]}: '
                                                            f'{str(r["error"])[:80]}' for r in err[:10])]
    out += ['', feasibility_summary(ok, budget), '', 'Per scenario:', '',
            '| scenario | method | n ' + HEAD + ' task error m |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for sc in sorted({r['scenario'] for r in ok}):
        for m in order + ['team', 'oracle']:
            g = [r for r in ok if r['scenario'] == sc and r['method'] == m]
            if not g:
                continue
            te = np.mean([float(r['task_err']) for r in g])
            if m in ('team', 'oracle', 'fixed_len'):
                s = boot([T(r['success']) for r in g], np.mean)
                lab = {'team': 'team gains (reference)', 'oracle': 'exact parameters (context only)'}.get(m, m)
                out.append(f'| {sc} | {lab} | {len(g)} | – | – | – | – | '
                           f'{s[0]:.2f} [{s[1]:.2f}, {s[2]:.2f}] | – | – | – | {te:.3f} |')
                continue
            out.append(f'| {sc} | {m} | {len(g)} | ' + _line(g, budget) + f' {te:.3f} |')
    return '\n'.join(out)


FEASIBLE, INFEASIBLE = 0.8, 0.2   # oracle meets the team's tolerance on >= / <= this fraction of seeds (between: the
#                                   tolerance sits inside the seed-to-seed spread of the best possible model: marginal)


def feasibility(rows):
    """Scenario design, not method scoring: {scenario: (class, fraction of seeds the oracle meets the team's own
    tolerance)} from the oracle reference rows' ``feasible``."""
    T = lambda v: str(v).lower() == 'true'      # noqa: E731
    out = {}
    for sc in sorted({r['scenario'] for r in rows}):
        o = [r for r in rows if r['scenario'] == sc and r['method'] == 'oracle' and r.get('feasible') not in ('', None)]
        if not o:
            continue
        f = float(np.mean([T(r['feasible']) for r in o]))
        out[sc] = ('feasible' if f >= FEASIBLE else 'infeasible' if f <= INFEASIBLE else 'marginal', f)
    return out


def feasibility_summary(rows, budget=BUDGET_S):
    """Markdown, benchmark context only (scenario design; nothing in the loop reads it): scenarios split by whether
    readiness is attainable at the team's own tolerance (oracle check), the methods within each class, and the loop's
    stated reasons where the right answer is 'never ready'."""
    fz = feasibility(rows)
    if not fz:
        return ''
    out = ['Benchmark context: feasibility (oracle meets the team tolerance; scenario design, not a score):', '',
           '| scenario | feasibility |', '|---|---|']
    out += [f'| {sc} | {c} ({f:.0%} of seeds) |' for sc, (c, f) in fz.items()]
    out += ['', '| class | method | n ' + HEAD, '|---|---|---|---|---|---|---|---|---|---|---|']
    for cls in ('feasible', 'marginal', 'infeasible'):
        sc = {k for k, (c, _) in fz.items() if c == cls}
        for m in ('adaptive', 'quick', 'standard', 'manual'):
            g = [r for r in rows if r['scenario'] in sc and r['method'] == m]
            if g:
                out.append(f'| {cls} | {m} | {len(g)} | ' + _line(g, budget))
    inf = {k for k, (c, _) in fz.items() if c == 'infeasible'}
    if inf:
        out += ['', 'Stated reasons (adaptive) on infeasible scenarios, count over seeds:', '']
        for sc in sorted(inf):
            rs = [str(r.get('reason', '')) for r in rows if r['scenario'] == sc and r['method'] == 'adaptive']
            kinds = {}
            for x in rs:
                key = ('fix thruster (setup stop)' if x.startswith('fix thruster') else
                       'out of reach (repeated closed-loop misses)' if 'out of reach' in x else
                       'closed-loop flight missed' if 'closed-loop' in x else
                       'models disagree' if 'disagree' in x else 'validation' if 'validation' in x else
                       'check flag' if 'check' in x else x[:60] or '(none: ready)')
                kinds[key] = kinds.get(key, 0) + 1
            ex = next((x for x in rs if x), '')
            out.append(f'- {sc}: ' + '; '.join(f'{k} x{v}' for k, v in kinds.items()) + (f'. e.g. "{ex}"' if ex else ''))
    return '\n'.join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenarios', nargs='*', default=NAMED)
    ap.add_argument('--seeds', nargs='*', type=int, default=list(range(10)))
    ap.add_argument('--methods', nargs='*', default=['reference', 'adaptive', 'fixed_len', 'quick', 'standard',
                                                     'manual'])
    ap.add_argument('--backend', default='ee')
    ap.add_argument('--tag', default='dev')
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--resume', action='store_true', help='skip jobs whose rows file exists without an error row')
    a = ap.parse_args(argv)
    if any(s >= 100 for s in a.seeds):
        raise SystemExit('seeds 100+ are reserved for the final runs (lead)')
    if a.summary:
        rows = collect(a.tag)
        write_csv(rows, RUNS / a.tag / 'ttr.csv')
        print(summarize(rows))
        return
    jobs = []
    for sc in a.scenarios:
        for s in a.seeds:
            grp = [m for m in a.methods if m in ('adaptive', 'fixed_len')]
            if grp:
                jobs.append((sc, s, grp, a.backend, a.tag))
            for m in a.methods:
                if m not in ('adaptive', 'fixed_len'):
                    jobs.append((sc, s, [m], a.backend, a.tag))
    if a.resume:                                   # rows pulled from a box that stopped: run only what is missing
        def done(j):
            f = RUNS / j[4] / f'{j[0]}_s{j[1]}_{"+".join(j[2])}.rows.json'
            return f.exists() and not any(r.get('error') for r in json.loads(f.read_text()))
        jobs = [j for j in jobs if not done(j)]
    # longest first: adaptive+fixed_len groups
    jobs.sort(key=lambda j: -len(j[2]))
    if a.jobs <= 1:
        for j in jobs:
            job(j)
    else:
        import multiprocessing as mp
        with mp.get_context('spawn').Pool(a.jobs, maxtasksperchild=1) as p:
            for rows in p.imap_unordered(job, jobs):
                for r in rows:
                    print(json.dumps({k: r.get(k) for k in ('scenario', 'seed', 'method', 'ready', 'ready_s', 'pool_s',
                                                            'success', 'error')}, default=_js), flush=True)
    rows = collect(a.tag)
    write_csv(rows, RUNS / a.tag / 'ttr.csv')
    print(summarize(rows))


if __name__ == '__main__':
    main()
