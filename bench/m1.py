"""M1 readiness benchmark: does each method's model make the team's controller work on the vehicle?

For a dev scenario (vehicle x pool x sensor suite x faults x the team's controller card x the team's task), each METHOD
gets the same pool-time budget in the world (``PoolSide``: it chooses its own manoeuvres and only ever sees the Log),
returns a model (``bench.m1_model.M1Model``, converted from a Physical / six.Card / baseline model), and is scored on

  (a) the team's controller re-tuned and feed-forwarded with that model (``tune``, ``feed_forward``; the same rule
      for every method), run on the TRUE world plant: tracking error RMS / max, wall-contact time, energy, success;
  (b) free-run prediction error on a held-out flight (the team's task flown with its original gains, never seen by any
      method): position / yaw error after 2 s and 5 s from the true state;
  (c) pool seconds used.

"team" (the original card, no model) is the reference; "nominal" is the description's rough prior through the same
tuning rule (what the rule alone buys).

Tuning rule (documented, identical for every method; ``tune``). The bandwidth comes from the model and the task only
(v2, 12-06; v1 placed every model at a fixed target bandwidth, so an overestimated inertia simply raised the gains
and was rewarded on rov_fig8_fast):
  per controlled axis i the model gives an effective plant in the *requested-wrench* units of the team's stack,
      G_i(s) = e^{-s tau_d} / ((m_e s^2 + d_e s + k_e)(1 + s T_lag)),
      m_e = M_ii / g_i,  d_e = <dD_i/dnu_i>_ref / g_i,  k_e = restoring stiffness / g_i (roll/pitch),
  where g_i = realised / requested wrench through the stack's own allocator and thrust-law inversion and the MODEL's
  thrusters (secant over +-15/30/50 % effort), <dD_i/dnu_i>_ref the slope of the model's whole damping (D1 + 2 D2|v|,
  cross terms, the oracle's cross-flow strips) averaged along the task's reference body velocities (holds: at rest),
  tau_d = model delay + card delay + 0.5 / card rate (ZOH) + odometry age (public log meta), T_lag = model lag.
  The controller is the team's structure placed at one bandwidth w (PID: poles (s^2 + 2 zeta w s + w^2)(s + alpha w),
  zeta 0.9, alpha 0.15 -> kp = m_e w^2 (1 + 2 zeta alpha) - k_e, kd = max(m_e w (2 zeta + alpha) - d_e, 0),
  ki = m_e alpha w^3; LQR: the team's own weights Q = diag((m_e w^2)^2, (0.6 m_e w)^2), R = 1 on the model's damped
  double integrator (CARE), ki = 0.15 K_p w), and w is the LARGEST value on a log grid (0.05-30 rad/s; (2) must hold
  at every smaller w too, (1) only at w; restoring axes: w >= sqrt(k_e / m_e)) such that, on the model,
    (1) robustness: phase margin >= 45 deg and gain margin >= 2 of L = C G_i (Astrom & Murray 2021, Feedback
        Systems 2nd ed., stability margins: PM 30-60 deg, GM 2-5; Skogestad & Postlethwaite 2005 ch. 5: the delay
        bounds the crossover, w_c < 1 / theta);
    (2) no saturation inside the task tolerance: the feedback for an error of the task tolerance e_tol (track: RMS
        tolerance, dock: capture box; angles: capture yaw / TOL_ANG) plus the peak feed-forward along the reference
        stays within the effort limit, kp e_tol + kd w e_tol <= effort_limit * scale_i - max|ff_i| (floor 20 %)
        (Skogestad & Postlethwaite 2005 ch. 5, input constraints: the plant must deliver the reference with |u| <= 1);
    (3) no more than the task needs: track tasks w <= TASK_FACTOR x the highest reference frequency on the axis (99 %
        of the reference variance; Skogestad & Postlethwaite 2005 ch. 5, w_B > w_r, with a 10x margin); holds: no cap
        (regulation against the pool's disturbances gains from every bit of bandwidth the margins allow).
  A model that overstates the inertia now gets gains above what its own margins allow on the true plant, so the true
  loop runs with less phase margin than designed; one that understates it gets less bandwidth than the truth allows.
  The "oracle" row (bench.m1_model.oracle_model: the world's true parameters through the same rule; DIAGNOSTIC, never
  a method) checks that the rule is not confounded: truth should score at least as well as any method.
  Feed-forward (track tasks): tau_ff = M nu_dot_ref + C(nu_ref) nu_ref + D(nu_ref) nu_ref + g(eta_ref) along the
  reference (no bias, no current), turned into the stack's requested wrench by fixed-point inversion through the
  stack's allocator and the model's thrusters; holds feed forward only g(eta_sp).

Methods are plug-ins: ``METHODS[name] = fn(pool: PoolSide, cfg: dict) -> M1Model | None``.

    python -m bench.m1 --scenarios cat_dock rov_fig8_fast auv_depth_steps --seeds 0 1 --methods oracle team nominal ee_quick karras
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from bench import m1_model as MM
from world import logs as WL
from world import online as O
from world import pool as WP
from world import scenarios as WS
from world.describe import describe, nominal_pwm_map
from world.faults import Faults
from world.sensors import PoolDistortion, rpy_to_R, wrap

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path(os.environ.get('HYDROID_RUNS', '~/.cache/hydroid-runs/2026-12')).expanduser() / 'm1'
AXI = O.AXI
AX = O.AX
ZETA, ALPHA, LQR_C, LQR_KI = 0.9, 0.15, 0.6, 0.15
PM_MIN, GM_MIN = 45.0, 2.0   # deg, ratio: stability margins of the model loop (Astrom & Murray 2021)
TASK_FACTOR = 10.0           # track tasks: bandwidth <= this x the highest reference frequency (99 % of variance)
TOL_ANG = 0.1                # rad: angular tolerance of track tasks (dock tasks use the capture box)
SAT_FLOOR = 0.2              # fraction of the effort limit always left for feedback
W_GRID = np.geomspace(0.05, 30.0, 160)
GAIN_LEVELS = (0.15, 0.3, 0.5)
BUDGET_S = 1200.0            # pool seconds per method (field practice needs ~15-25 min; Karras reported ~330 s)


# ================================================================================================= tasks
@dataclass
class TaskSeg:
    name: str
    T: float
    kind: str                     # 'hold' | 'track'
    sp: dict = None               # hold: pos, rpy (odom frame)
    ref: object = None            # track: t -> (pos, rpy, vel_world, rate_world) (odom frame)


@dataclass
class Task:
    kind: str                     # 'dock' | 'track'
    axes: tuple
    segs: list
    to_pool: np.ndarray           # pool = odom + to_pool
    pos_axes: tuple = (0, 1)      # position components scored
    capture: dict = field(default_factory=lambda: dict(pos_m=0.12, yaw_rad=0.08, hold_s=1.0))
    tol_rms: float = 0.2          # track success: RMS position error (m)
    settle_s: float = 15.0        # dock: steady part of each hold starts this long after the goal changes

    @property
    def duration(self):
        return float(sum(s.T for s in self.segs))


@dataclass
class Scenario:
    name: str
    vehicle: str
    pool: object
    suite: object                 # factory () -> Suite
    env: object
    faults: Faults
    card: O.ControllerCard
    task: Task
    start: tuple                  # task start (pool frame) and rpy
    start_rpy: tuple
    speedup: float
    id_start: tuple               # identification sessions start here (pool frame)
    soc0: float = 0.9
    note: str = ''

    @property
    def has_pos_aid(self):
        return O._has_pos_aid(self.suite())


def _lemniscate(c, A, B, Tl, yaw_mode, yaw_amp=0.0, z=None):
    w = 2 * np.pi / Tl
    c = np.asarray(c, float)

    def ref(t):
        s, co = np.sin(w * t), np.cos(w * t)
        p = c + np.array([A * s, B * s * co, 0.0])
        v = np.array([A * w * co, B * w * (co * co - s * s), 0.0])
        if yaw_mode == 'tangent':
            acc = np.array([-A * w * w * s, -4 * B * w * w * s * co, 0.0])
            yaw = np.arctan2(v[1], v[0])
            sp2 = v[0] ** 2 + v[1] ** 2
            rate = (v[0] * acc[1] - v[1] * acc[0]) / max(sp2, 1e-9)
        else:
            yaw = yaw_amp * np.sin(0.5 * w * t)
            rate = yaw_amp * 0.5 * w * np.cos(0.5 * w * t)
        return p, np.array([0.0, 0.0, yaw]), v, np.array([0.0, 0.0, rate])
    return ref


def _shift(ref, off):
    off = np.asarray(off, float)

    def r(t):
        p, a, v, w = ref(t)
        return p - off, a, v, w
    return r


def cat_dock(seed=0):
    """Owner-like catamaran, 8x8 backyard pool, waterfall jet, FL derated 0.65, owner_boat suite (EKF on IMU + lidar
    odometry + compass; no position aid: odometry frame = launch point), the boat's dock PID (arm 1) docking to three
    goals, 35 s each (world.scenarios.cat_backyard_dock). Speed-up 1.5: dock faster than arm 1."""
    ss, t0 = WS.cat_backyard_dock(seed)
    start = np.array(ss.start_pos)
    off = np.array([start[0], start[1], 0.0])
    segs = []
    for k, (g, yaw) in enumerate(t0['goals_pool']):
        segs.append(TaskSeg(f'dock_{k}', 35.0, 'hold', sp=dict(pos=np.asarray(g, float) - off, rpy=(0.0, 0.0, yaw))))
    task = Task('dock', ('x', 'y', 'yaw'), segs, off)
    pool = ss.pool
    return Scenario('cat_dock', ss.vehicle, pool,
                    lambda: WL.owner_boat(distortion=PoolDistortion.at((7.0, 7.2, 0.0), 20.0, 2.0, below=2.5)),
                    ss.env, ss.faults, ss.card, task, tuple(start), ss.start_rpy, 1.5, (4.0, 4.0, start[2]),
                    note=WS.cat_backyard_dock.__doc__.split('.')[0])


def cat_fig8_fast(seed=0):
    """The same boat and pool, the dock PID tracking a lemniscate (2.4 x 1.4 m, heading along the path) at 0.6 m/s
    peak (1.5x the Nav2 0.4 m/s cap the team runs), after a 10 s hold at the crossing point; two laps."""
    base = cat_dock(seed)
    c = np.array([4.0, 4.0, base.start[2]])
    A, B = 2.4, 1.4
    Tl = 2 * np.pi * np.hypot(A, B) / 0.6
    ref_pool = _lemniscate(c, A, B, Tl, 'tangent')
    start = (4.0, 4.0, base.start[2])
    off = np.array([start[0], start[1], 0.0])
    p0, r0, _, _ = ref_pool(0.0)
    segs = [TaskSeg('hold', 10.0, 'hold', sp=dict(pos=p0 - off, rpy=tuple(r0))),
            TaskSeg('figure8', 2 * Tl, 'track', ref=_shift(ref_pool, off))]
    task = Task('track', ('x', 'y', 'yaw'), segs, off, tol_rms=0.3)
    return replace(base, name='cat_fig8_fast', task=task, start=start, start_rpy=tuple(r0), speedup=1.5,
                   note='boat figure-8 at 0.6 m/s peak (1.5x Nav2 cap)')


def rov_fig8_fast(seed=0):
    """BlueROV2 Heavy, 18x12x4 pool, mocap fused onboard (odometry = pool frame), team LQR (world.scenarios
    rov_18x12_figure8_lqr) tracking the same 4 x 2 m lemniscate at 1.5 m depth with the heading wave, 40 s per lap
    instead of the team's 50 s (peak 0.70 m/s vs 0.56 m/s), after a 10 s hold; two laps. (30 s per lap = 0.94 m/s
    is beyond the vehicle: quadratic drag 141 kg/m alone needs ~125 N of the 130 N datasheet surge.) Faults: CG 3 mm
    aft/low, +1 % buoyancy, T6 tilted 6 deg."""
    ss, _ = WS.rov_18x12_figure8_lqr(seed)
    c = np.array([9.0, 6.0, 1.5])
    Tl = 40.0
    ref = _lemniscate(c, 4.0, 2.0, Tl, 'wave', yaw_amp=0.5)
    segs = [TaskSeg('hold', 10.0, 'hold', sp=dict(pos=c, rpy=(0.0, 0.0, 0.0))),
            TaskSeg('figure8', 2 * Tl, 'track', ref=ref)]
    task = Task('track', ss.card.axes, segs, np.zeros(3), pos_axes=(0, 1, 2), tol_rms=0.2)
    return Scenario('rov_fig8_fast', ss.vehicle, ss.pool, WS.rov_mocap, ss.env, ss.faults, ss.card, task,
                    tuple(ss.start_pos), ss.start_rpy, 50.0 / Tl, (9.0, 6.0, 1.5),
                    note='BlueROV2 figure-8 at 40 s/lap (team: 50 s)')


def auv_depth_steps(seed=0):
    """Epsilon-like hover AUV (positively buoyant ~4.9 N, pitch passive, six pump thrusters with a 0.1 deadband) in the
    18x12x4 optical pool, epsilon suite (EKF on IMU + 10 Hz pressure + 10 Hz mocap with gaps: odometry = pool frame),
    the team's depth/heading PID from the corpus (z 18/3/8, yaw 1.2/0.15/0.5, net-buoyancy feed-forward 4.9 N) with an
    x/y hold (world.scenarios.auv_epsilon_depthhold). Task, the one the team flies before every mission: hold station
    and step depth 1.0 -> 1.6 -> 1.6 -> 0.8 -> 0.8 -> 1.2 m with heading steps 0 -> 0.8 -> -0.5 rad, 15 s per goal
    (the team's script: 20 s; speed-up 1.33); a goal is captured when x/y/z are within 0.10 m and yaw within 0.08 rad
    for 1 s, true pose. Fault: a 2.5 s window at t = 70 s where pulses do not reach the ESCs (in every session).
    Identification stress unlike the other two: net buoyancy vs heave thrust balance, a heave channel fitted under
    depth-hold feedback, pump thrust law and deadband, 10 Hz position data."""
    ss, _ = WS.auv_epsilon_depthhold(seed)
    xy = np.array([9.0, 6.0])
    segs = [TaskSeg(f'step_{k}', 15.0, 'hold', sp=dict(pos=np.array([xy[0], xy[1], z]), rpy=(0.0, 0.0, yaw)))
            for k, (z, yaw) in enumerate([(1.0, 0.0), (1.6, 0.0), (1.6, 0.8), (0.8, 0.8), (0.8, -0.5), (1.2, -0.5)])]
    task = Task('dock', tuple(ss.card.axes), segs, np.zeros(3), pos_axes=(0, 1, 2),
                capture=dict(pos_m=0.10, yaw_rad=0.08, hold_s=1.0), settle_s=8.0)
    return Scenario('auv_depth_steps', ss.vehicle, ss.pool, WL.epsilon, ss.env, ss.faults, ss.card, task,
                    tuple(ss.start_pos), ss.start_rpy, 20.0 / 15.0, (9.0, 6.0, 1.0),
                    note='Epsilon-like AUV depth/heading steps, 15 s per goal (team: 20 s)')


SCENARIOS = {f.__name__: f for f in (cat_dock, cat_fig8_fast, rov_fig8_fast, auv_depth_steps)}


# ================================================================================================= public info
def public_info(scen: Scenario):
    """What a team hands any method: description, controller card, stack PWM map, pool polygon and depth, where the
    odometry frame sits in the pool (launch point when no position aid), the suite's odometry timing."""
    spec = describe(scen.vehicle, scen.pool, tables=True)        # T200s with the vendor curve (world.describe)
    suite = scen.suite()
    pos_aid = O._has_pos_aid(suite)
    off = np.zeros(3) if pos_aid else np.array([scen.id_start[0], scen.id_start[1], 0.0])
    poly = np.asarray(scen.pool.poly, float)
    home = np.array(scen.id_start, float) - off
    return dict(spec=spec, card=scen.card, pmap=nominal_pwm_map(scen.vehicle), pool_poly=poly,
                pool_odom=poly - off[:2], depth=float(scen.pool.depth), odom_offset=off, home=home,
                surface=not spec.submerged, suite=suite.name,
                odom_age=float(suite.odom.latency + 0.5 / suite.odom.rate),
                imu_lever=np.asarray(suite.spec('imu').sensor.mount.lever, float))


# ================================================================================================= pool side
class BudgetExceeded(Exception):
    pass


class PoolSide:
    """A method's access to the pool: run programs (lists of world.online.Segment) on the vehicle; every session
    starts at ``id_start`` (the team puts the boat in at the same spot) and its duration is charged to the budget.
    Methods see Logs only (``public`` for the team's description, card and pool)."""

    def __init__(self, scen: Scenario, seed: int, budget_s=BUDGET_S, cache=None):
        self.scen, self.seed, self.budget = scen, seed, float(budget_s)
        self.public = public_info(scen)
        self.used = 0.0
        self.sessions = []                 # (name, seconds)
        self._cache = cache if cache is not None else {}
        self._hidden = []                  # for the bench's trace plots only (never returned to a method)

    @property
    def remaining(self):
        return self.budget - self.used

    def spec(self, program, k):
        sc = self.scen
        return O.SessionSpec(sc.vehicle, sc.pool, sc.suite(), program, seed=1000 * self.seed + 10 + k,
                             start_pos=sc.id_start, start_rpy=(0.0, 0.0, 0.0), env=sc.env, faults=sc.faults,
                             card=sc.card, soc0=sc.soc0, odom_offset=tuple(self.public['odom_offset']))

    def run(self, program, name='session', key=None):
        """Run a program (truncated to the remaining budget); returns the Log. ``key``: identical programs (same key)
        are simulated once per scenario/seed and charged to every method that runs them."""
        if self.remaining < 1.0:
            raise BudgetExceeded(name)
        program = WS._truncate(program, self.remaining)
        k = len(self.sessions)
        ck = (self.scen.name, self.seed, key, k) if key is not None else None
        if ck is not None and ck in self._cache:
            log, hidden = self._cache[ck]
        else:
            log, hidden = O.simulate(self.spec(program, k))
            if ck is not None:
                self._cache[ck] = (log, hidden)
        dur = float(hidden['truth']['t'][-1])
        self.used += dur
        self.sessions.append((name, dur))
        self._hidden.append(hidden)
        return log


# ================================================================================================= tuning
def _a_log(alloc, e, n_thr):
    pwm, _, _ = alloc.pwm(np.asarray(e, float))
    return (np.asarray(pwm[:n_thr], float) - 1500.0) / 400.0


def actuator_gain(model, alloc, scale, axis, n_thr, levels=GAIN_LEVELS):
    """Realised / requested wrench on one axis: the stack's allocation + thrust-law inversion, the model's thrusters."""
    g = []
    for L in levels:
        for s in (1.0, -1.0):
            e = np.zeros(6)
            e[axis] = s * L
            w = model.wrench(_a_log(alloc, e, n_thr))
            g.append(w[axis] / (s * L * scale[axis]))
    return max(float(np.mean(g)), 1e-3)


def task_nus(task: Task, dt=0.1):
    """Reference body velocities (N, 6) the damping is linearised along: the first tracking segment's samples, or the
    single zero velocity for regulation (near a setpoint only the linear damping acts; linearising at a transit speed
    overstates the damping and the loop limit-cycles: found on cat_dock, 12-06)."""
    for s in task.segs:
        if s.kind == 'track':
            ts = np.arange(0.0, s.T, dt)
            return np.array([_ref_nu(s.ref, t)[0] for t in ts])
    return np.zeros((1, 6))


def damping_slope(model, nus, axis, h=1e-6):
    """Operating-point linear damping on ``axis``: mean over ``nus`` of d D_axis(nu) / d nu_axis of the model's whole
    damping (diagonal D1 + 2 D2 |v| for a diagonal model; also its cross terms and, for the oracle, the world's
    cross-flow strips, whose yaw/sway damping exists only while the vehicle translates)."""
    e = np.zeros(6)
    e[axis] = h
    return float(np.mean([(model.damping(nu + e)[axis] - model.damping(nu - e)[axis]) / (2 * h) for nu in nus]))


def _ref_nu(ref, t):
    p, rpy, v, w = ref(t)
    R = rpy_to_R(rpy)
    ph, th = rpy[0], rpy[1]
    # body rates from Euler rates: w_world here is (roll_rate, pitch_rate, yaw_rate)
    T = np.array([[1, 0, -np.sin(th)], [0, np.cos(ph), np.sin(ph) * np.cos(th)],
                  [0, -np.sin(ph), np.cos(ph) * np.cos(th)]])
    return np.concatenate([R.T @ np.asarray(v, float), T @ np.asarray(w, float)]), rpy


@dataclass
class AxisPlant:
    m: float
    d: float
    k: float
    g: float
    w_team: float
    w: float
    tau_loop: float
    lag: float = 0.0
    w_margin: float = np.nan      # largest w meeting the margins
    w_sat: float = np.inf         # largest w meeting the saturation rule
    w_task: float = np.inf        # the task's cap
    pm: float = np.nan            # phase margin (deg) / gain margin at the chosen w (on the model)
    gm: float = np.nan


def loop_margins(m, d, k, kp, ki, kd, tau, lag, wgrid=None):
    """(phase margin deg, gain margin) of L = (kp + ki/s + kd s) e^{-s tau} / ((m s^2 + d s + k)(1 + s lag)).
    Phase is summed from its factors (continuous, no unwrapping): the PM is the smallest over the gain crossovers,
    the GM the smallest 1/|L| over the -180 deg crossings above the first gain crossover."""
    w = np.geomspace(1e-3, 1e3, 4000) if wgrid is None else wgrid
    num = kp + 1j * (kd * w - ki / w)
    den = (k - m * w * w) + 1j * d * w
    mag = np.abs(num) / np.abs(den) / np.sqrt(1.0 + (w * lag) ** 2)
    ph = np.arctan2(kd * w - ki / w, kp) - w * tau - np.arctan2(d * w, k - m * w * w) - np.arctan(w * lag)
    above = mag >= 1.0
    cross = np.flatnonzero(above[:-1] & ~above[1:])
    if not len(cross):
        return -180.0, 0.0
    pm = min(180.0 + np.degrees(np.interp(1.0, [mag[i + 1], mag[i]], [ph[i + 1], ph[i]])) for i in cross)
    i0 = cross[0]
    x = (ph + np.pi) / (2 * np.pi)
    pc = np.flatnonzero(np.floor(x[i0:-1]) != np.floor(x[i0 + 1:])) + i0
    gm = min((2.0 / (mag[i] + mag[i + 1]) for i in pc), default=np.inf)
    return float(pm), float(gm)


def axis_gains(card_type, p, w):
    """(kp, ki, kd) in requested-wrench units of the team's structure placed at bandwidth w on axis plant p."""
    if card_type == 'lqr':
        K = lqr_gain(p.m, p.d, w)
        return float(K[0]), LQR_KI * float(K[0]) * w, float(K[1])
    return pid_gains(p.m, p.d, p.k, w)


def task_tolerance(task: Task, axis):
    if axis in (0, 1, 2):
        return task.tol_rms if task.kind == 'track' else task.capture['pos_m']
    return TOL_ANG if task.kind == 'track' else task.capture['yaw_rad']


def task_bandwidth(task: Task, axis, frac=0.99, dt=0.1):
    """TASK_FACTOR x the highest reference frequency (rad/s) holding ``frac`` of the reference's variance on the
    axis (track segments, pose in the pool frame); inf for regulation-only tasks."""
    out = 0.0
    for s in task.segs:
        if s.kind != 'track':
            continue
        t = np.arange(0.0, s.T, dt)
        x = np.array([np.concatenate([s.ref(tt)[0], s.ref(tt)[1]])[axis] for tt in t])
        x = x - x.mean()
        if np.ptp(x) < 1e-6:
            continue
        P = np.abs(np.fft.rfft(x)) ** 2
        f = np.fft.rfftfreq(len(x), dt) * 2 * np.pi
        c = np.cumsum(P[1:]) / max(P[1:].sum(), 1e-12)
        out = max(out, float(f[1:][np.searchsorted(c, frac)]))
    return TASK_FACTOR * out if out > 0 else np.inf


def axis_plants(model, scen: Scenario, public, nominal=None, ff=None):
    """{axis: AxisPlant} of the team card's axes under ``model`` (see module doc). ``ff``: peak |feed-forward| request
    per axis (N, N m; default: computed from the model along the task)."""
    card, spec, pmap = scen.card, public['spec'], public['pmap']
    alloc = O.Allocator(spec, pmap, card)
    scale = np.asarray(card.wrench_scale, float)
    n = spec.n
    nominal = nominal or MM.nominal_model(spec)
    lag = float(np.mean(np.atleast_1d(model.lag)))
    tau = float(model.delay) + card.delay + 0.5 / card.rate + public['odom_age']
    if ff is None:
        ff = ff_peak(model, scen, public)
    out = {}
    nus = task_nus(scen.task)
    for k, a in enumerate(card.axes):
        i = AXI[a]
        g = actuator_gain(model, alloc, scale, i, n)
        gn = actuator_gain(nominal, alloc, scale, i, n)
        m_e = model.M[i, i] / g
        d_e = damping_slope(model, nus, i) / g
        k_e = (model.rest[3] if i == 3 else model.rest[4] if i == 4 else 0.0) / g
        mn = nominal.M[i, i] / gn
        kn = (nominal.rest[3] if i == 3 else nominal.rest[4] if i == 4 else 0.0) / gn
        if card.type == 'lqr':
            kp_team = float(np.asarray(card.K)[k, k])
        else:
            conv = card.conv.get(a, 1.0 / scale[i])
            kp_team = card.gain(card.kp, a) * conv * scale[i]
        w_team = float(np.sqrt(max(kp_team + kn, 1e-9) / mn))
        p = AxisPlant(float(m_e), float(max(d_e, 0.0)), float(max(k_e, 0.0)), g, w_team, np.nan, tau, lag)
        tol = task_tolerance(scen.task, i)
        head = max(card.effort_limit * scale[i] - float(ff.get(a, 0.0)), SAT_FLOOR * card.effort_limit * scale[i])
        w_task = float(task_bandwidth(scen.task, i))
        ok_m, ok_s, pms = [], [], []
        for w in W_GRID:
            kp, ki, kd = axis_gains(card.type, p, w)
            pm, gm = loop_margins(p.m, p.d, p.k, kp, ki, kd, tau, lag)
            pms.append(pm)
            ok_m.append(pm >= PM_MIN and gm >= GM_MIN)
            ok_s.append(kp * tol + kd * w * tol <= head)
        ok_m, ok_s, pms = np.array(ok_m), np.array(ok_s), np.array(pms)
        ok_s = np.cumprod(ok_s).astype(bool)          # the request grows with w: the first violation ends it
        w_lo = np.sqrt(p.k / p.m) if p.k > 0 else 0.0  # no slower than the passive restoring (roll/pitch): below
        ok_m &= W_GRID >= w_lo                         # it the placement clips kp to 0 and the loop does nothing
        ok_s |= (W_GRID <= max(w_lo, W_GRID[0])) & ok_s.any()
        p.w_margin = float(W_GRID[ok_m].max()) if ok_m.any() else np.nan
        p.w_sat = float(W_GRID[ok_s].max()) if ok_s.any() else float(W_GRID[0])
        p.w_task = w_task
        good = ok_m & ok_s & (W_GRID <= w_task)
        if good.any():
            p.w = float(W_GRID[good].max())
        else:                                          # nothing meets the margins: the best phase margin allowed
            allow = ok_s & (W_GRID <= w_task) & (W_GRID >= w_lo)
            allow = allow if allow.any() else (W_GRID == W_GRID[0])
            p.w = float(W_GRID[allow][np.argmax(pms[allow])])
        p.pm, p.gm = loop_margins(p.m, p.d, p.k, *axis_gains(card.type, p, p.w), tau, lag)
        out[a] = p
    return out


def ff_peak(model, scen: Scenario, public):
    """{axis: max |feed-forward request| (N, N m)} over the task's segments under ``model``."""
    card = scen.card
    scale = np.asarray(card.wrench_scale, float)
    out = {a: 0.0 for a in card.axes}
    for seg in scen.task.segs:
        ff = feed_forward(model, scen, public, seg, dt=0.1)
        if ff is None:
            continue
        for a in card.axes:
            out[a] = max(out[a], float(np.max(np.abs(ff[1][:, AXI[a]]))) * scale[AXI[a]])
    return out


def pid_gains(m, d, k, w, zeta=ZETA, alpha=ALPHA):
    """Wrench gains (kp, ki, kd) placing m s^3 + (d + kd) s^2 + (k + kp) s + ki at
    (s^2 + 2 zeta w s + w^2)(s + alpha w)."""
    kp = m * w * w * (1 + 2 * zeta * alpha) - k
    kd = max(m * w * (2 * zeta + alpha) - d, 0.0)
    ki = m * alpha * w ** 3
    return max(kp, 0.0), ki, kd


def lqr_gain(m, d, w, c=LQR_C):
    from scipy.linalg import solve_continuous_are
    A = np.array([[0.0, 1.0], [0.0, -d / m]])
    B = np.array([[0.0], [1.0 / m]])
    Q = np.diag([(m * w * w) ** 2, (c * m * w) ** 2])
    P = solve_continuous_are(A, B, Q, np.array([[1.0]]))
    return (B.T @ P)[0]


def tune(model, scen: Scenario, public, nominal=None):
    """The team's card re-tuned on ``model`` (None: the team's own card)."""
    card = scen.card
    if model is None:
        return card, {}
    plants = axis_plants(model, scen, public, nominal)
    scale = np.asarray(card.wrench_scale, float)
    if card.type == 'lqr':
        m = len(card.axes)
        K = np.zeros((m, 2 * m))
        ki = {}
        for k, a in enumerate(card.axes):
            gp, gi, gd = axis_gains('lqr', plants[a], plants[a].w)
            K[k, k], K[k, m + k] = gp, gd
            ki[a] = gi
        new = replace(card, K=K.tolist(), ki=ki, name=card.name + '+' + model.name)
    else:
        kp, ki, kd = {}, {}, {}
        for a in card.axes:
            p = plants[a]
            i = AXI[a]
            conv = card.conv.get(a, 1.0 / scale[i])
            gp, gi, gd = axis_gains('pid', p, p.w)
            kp[a], ki[a], kd[a] = gp / (conv * scale[i]), gi / (conv * scale[i]), gd / (conv * scale[i])
        new = replace(card, kp=kp, ki=ki, kd=kd, name=card.name + '+' + model.name)
    if 2 in model.dofs:            # the model's g(eta) feed-forward replaces the team's constant one (no double count)
        new = replace(new, ff={})
    return new, {a: vars(p) for a, p in plants.items()}


def wrench_request(model, alloc, tau, rows, scale, n_thr, iters=30, relax=0.8):
    """The stack request w (N) whose realised wrench under the model's thrusters is tau (fixed-point inversion with a
    relaxation that decays, keeping the best iterate: the stack's common-mode offset can flip a thruster through its
    deadband and make the plain iteration cycle)."""
    w = np.array(tau, float)
    best, err_best = w.copy(), np.inf
    for k in range(iters):
        real = model.wrench(_a_log(alloc, w / scale, n_thr))
        r = tau[rows] - real[rows]
        e = float(np.linalg.norm(r))
        if e < err_best:
            best, err_best = w.copy(), e
        w[rows] += relax / (1.0 + 0.15 * k) * r
    return best


def feed_forward(model, scen: Scenario, public, seg: TaskSeg, dt=0.02):
    """(t grid, e_ff (N, 6)) normalised feed-forward effort along a task segment (None: no model)."""
    if model is None:
        return None
    card, spec = scen.card, public['spec']
    alloc = O.Allocator(spec, public['pmap'], card)
    scale = np.asarray(card.wrench_scale, float)
    rows = [AXI[a] for a in card.axes if AXI[a] in card.alloc_rows]
    if seg.kind == 'hold':
        t = np.array([0.0])
        nu = np.zeros((1, 6))
        nud = np.zeros((1, 6))
        rpys = np.array([seg.sp['rpy']], float)
    else:
        t = np.arange(0.0, seg.T + dt, dt)
        nr = [_ref_nu(seg.ref, x) for x in t]
        nu = np.array([x[0] for x in nr])
        rpys = np.array([x[1] for x in nr])
        nud = np.gradient(nu, dt, axis=0)
    E = np.zeros((len(t), 6))
    for k in range(len(t)):
        tau = model.force_needed(rpys[k], nu[k], nud[k], env=False)
        w = wrench_request(model, alloc, tau, rows, scale, spec.n)
        e = np.zeros(6)
        e[rows] = np.clip(w[rows] / scale[rows], -card.effort_limit, card.effort_limit)
        E[k] = e
    return t, E


def task_program(scen: Scenario, public, model=None):
    """The team's task as world Segments, with the model's feed-forward when a model is given."""
    prog = []
    axes = tuple(scen.task.axes)
    for seg in scen.task.segs:
        ff = feed_forward(model, scen, public, seg)
        if seg.kind == 'hold':
            sp = dict(pos=np.asarray(seg.sp['pos'], float), rpy=np.asarray(seg.sp['rpy'], float),
                      lin=np.zeros(3), ang=np.zeros(3))
            e0 = None if ff is None else ff[1][0]
            prog.append(O.Segment(seg.name, seg.T, (lambda sp, e0: lambda t, ctx: O.Request(
                sp=sp, axes=axes, e=None if e0 is None else e0.copy()))(sp, e0),
                dict(kind='hold', axes=list(axes))))
        else:
            def fn(t, ctx, ref=seg.ref, ff=ff):
                p, r, v, w = ref(t)
                R = rpy_to_R(r)
                sp = dict(pos=np.asarray(p, float), rpy=np.asarray(r, float), lin=R.T @ np.asarray(v, float),
                          ang=np.asarray(w, float))
                e = None
                if ff is not None:
                    tg, E = ff
                    k = min(int(round(t / (tg[1] - tg[0]))), len(tg) - 1)
                    e = E[k].copy()
                return O.Request(sp=sp, axes=axes, e=e)
            prog.append(O.Segment(seg.name, seg.T, fn, dict(kind='track', axes=list(axes))))
    return prog


def run_task(scen: Scenario, seed, card, model, public):
    ss = O.SessionSpec(scen.vehicle, scen.pool, scen.suite(), task_program(scen, public, model),
                       seed=1000 * seed + 900, start_pos=scen.start, start_rpy=scen.start_rpy, env=scen.env,
                       faults=scen.faults, card=card, soc0=scen.soc0, odom_offset=tuple(scen.task.to_pool)
                       if not scen.has_pos_aid else (0.0, 0.0, 0.0))
    return O.simulate(ss)


# ================================================================================================= scorers
def _seg_bounds(task: Task):
    b = np.cumsum([0.0] + [s.T for s in task.segs])
    return [(float(b[i]), float(b[i + 1])) for i in range(len(task.segs))]


def track_errors(task: Task, t, pos, yaw):
    """Per truth sample in track segments: (mask, position error (m), yaw error (rad)) vs the pool-frame reference."""
    e_p = np.full(len(t), np.nan)
    e_y = np.full(len(t), np.nan)
    pa = list(task.pos_axes)
    for (t0, t1), s in zip(_seg_bounds(task), task.segs):
        if s.kind != 'track':
            continue
        m = (t >= t0) & (t < t1)
        for i in np.flatnonzero(m):
            p, r, _, _ = s.ref(t[i] - t0)
            e_p[i] = np.linalg.norm(pos[i, pa] - (np.asarray(p) + task.to_pool)[pa])
            e_y[i] = abs(wrap(yaw[i] - r[2]))
    return np.isfinite(e_p), e_p, e_y


def dock_metrics(task: Task, t, pos, yaw):
    """Per goal: capture time (first time the true pose stays inside the capture box for hold_s), steady RMS / max
    position error (from settle_s after the goal change to the end of the hold), final error (last 5 s mean)."""
    cap = task.capture
    out = []
    pa = list(task.pos_axes)
    for (t0, t1), s in zip(_seg_bounds(task), task.segs):
        if s.kind != 'hold':
            continue
        m = (t >= t0) & (t < t1)
        g = (np.asarray(s.sp['pos'], float) + task.to_pool)[pa]
        ep = np.linalg.norm(pos[m][:, pa] - g, axis=1)
        ey = np.abs(wrap(yaw[m] - s.sp['rpy'][2]))
        tt = t[m]
        inside = (ep < cap['pos_m']) & (ey < cap['yaw_rad'])
        t_cap = np.nan
        run_start = None
        for k in range(len(tt)):
            if inside[k]:
                run_start = tt[k] if run_start is None else run_start
                if tt[k] - run_start >= cap['hold_s']:
                    t_cap = run_start - t0
                    break
            else:
                run_start = None
        st = tt >= t0 + task.settle_s
        out.append(dict(goal=s.name, t_capture=float(t_cap), rms_pos=float(np.sqrt(np.mean(ep[st] ** 2))),
                        max_pos=float(ep[st].max()), final=float(np.mean(ep[tt >= t1 - 5.0])),
                        rms_yaw=float(np.sqrt(np.mean(ey[st] ** 2)))))
    return out


def ctrl_dock_metrics(task: Task, log):
    """Dock metrics in the controller's own frame (logged odometry vs setpoint): separates control from estimator
    drift (the boat suite has no position aid; its EKF drifts ~0.3-0.4 m over the 105 s task)."""
    od = log['odom']
    t0 = float(log.meta['segments'][0]['t0']) if log.meta.get('segments') else 0.0
    odt = replace(task, to_pool=np.zeros(3))
    return dock_metrics(odt, np.asarray(od.t, float) - t0, np.asarray(od['pos'], float),
                        np.asarray(od['rpy'], float)[:, 2])


def task_metrics(task: Task, truth, log=None):
    """Score one task run from the truth record (dock tasks: also the controller-frame capture from the log)."""
    t = truth['t']
    pos, yaw = truth['pos'], truth['rpy'][:, 2]
    h = float(np.median(np.diff(t)))
    contact = np.asarray(truth['contact'], float)
    energy = float(np.sum(np.asarray(truth['volt']) * np.abs(np.asarray(truth['current']))) * h) / 1000.0
    out = dict(contact_s=float(contact.sum() * h), energy_kJ=energy, duration_s=float(t[-1]))
    if task.kind == 'track':
        m, ep, ey = track_errors(task, t, pos, yaw)
        out.update(rms_pos=float(np.sqrt(np.mean(ep[m] ** 2))), max_pos=float(np.max(ep[m])),
                   rms_yaw=float(np.sqrt(np.mean(ey[m] ** 2))))
        out['success'] = bool(out['rms_pos'] <= task.tol_rms and out['contact_s'] == 0.0)
    else:
        g = dock_metrics(task, t, pos, yaw)
        out.update(rms_pos=float(np.sqrt(np.mean([x['rms_pos'] ** 2 for x in g]))),
                   max_pos=float(max(x['max_pos'] for x in g)),
                   rms_yaw=float(np.sqrt(np.mean([x['rms_yaw'] ** 2 for x in g]))),
                   t_capture=float(np.mean([x['t_capture'] for x in g])),
                   captured=int(sum(np.isfinite(x['t_capture']) for x in g)), goals=g)
        if log is not None:
            gc = ctrl_dock_metrics(task, log)
            out.update(t_capture_ctrl=float(np.nanmean([x['t_capture'] for x in gc]))
                       if any(np.isfinite(x['t_capture']) for x in gc) else np.nan,
                       captured_ctrl=int(sum(np.isfinite(x['t_capture']) for x in gc)),
                       rms_ctrl=float(np.sqrt(np.mean([x['rms_pos'] ** 2 for x in gc]))))
            ok = out['captured_ctrl'] == len(g)
        else:
            ok = out['captured'] == len(g)
        out['success'] = bool(ok and out['contact_s'] == 0.0)
    return out


def prediction_error(model, log, hidden, horizons=(2.0, 5.0), every=3.0, dt=0.02, pre=2.0, planar=None):
    """Free run of ``model`` on the logged per-thruster commands from the TRUE state every ``every`` s of a held-out
    flight; mean position (m) and |yaw| (rad) error after each horizon. ``planar``: score x/y only (default: the
    model's dofs decide; surface vessels always planar)."""
    tr = hidden['truth']
    t, pos, rpy, nu = tr['t'], tr['pos'], tr['rpy'], tr['nu']
    dv = hidden['domains']['vehicle']
    th = log['thrusters']
    tc = (np.asarray(th.t, float) - dv['offset']) / (1.0 + dv['drift'])
    A = np.asarray(th['a'], float)
    planar = (len(model.dofs) == 3) if planar is None else planar
    pa = [0, 1] if planar else [0, 1, 2]
    H = max(horizons)
    res = {h: ([], []) for h in horizons}
    for t0 in np.arange(t[0] + pre + 1.0, t[-1] - H - 0.1, every):
        k0 = int(np.searchsorted(t, t0))
        t0 = float(t[k0])                                         # start on a truth sample
        g = t0 - pre + dt * np.arange(int(round((pre + H) / dt)) + 1)
        j = np.clip(np.searchsorted(tc, g + 1e-9, side='right') - 1, 0, len(tc) - 1)
        a = np.where((g + 1e-9 >= tc[0])[:, None], A[j], 0.0)
        eta0 = np.concatenate([pos[k0], rpy[k0]])
        E, _ = model.simulate(a, dt, eta0, nu[k0], hold_until=int(round(pre / dt)))
        for h in horizons:
            i = int(round((pre + h) / dt))
            k = int(np.argmin(np.abs(t - (t0 + h))))
            if not np.all(np.isfinite(E[i])):
                res[h][0].append(np.nan)
                res[h][1].append(np.nan)
                continue
            res[h][0].append(float(np.linalg.norm(E[i, pa] - pos[k, pa])))
            res[h][1].append(float(abs(wrap(E[i, 5] - rpy[k, 2]))))
    out = {}
    for h, (p, y) in res.items():
        p, y = np.asarray(p), np.asarray(y)
        bad = ~np.isfinite(p)
        out[f'pred_pos_{h:g}s'] = float(np.mean(np.where(bad, 10.0, p))) if len(p) else np.nan   # blow-up = 10 m
        out[f'pred_yaw_{h:g}s'] = float(np.mean(np.where(bad, np.pi, y))) if len(y) else np.nan
        out[f'pred_blowups_{h:g}s'] = int(bad.sum())
    return out


def axis_errors(model, log, hidden, h=2.0, every=3.0, dt=0.02, pre=2.0):
    """Diagnostics: per body axis, the mean signed and RMS error of the free-run velocity after ``h`` s and the
    RMS of the true velocity change over the same window (how much there was to predict)."""
    tr = hidden['truth']
    t, pos, rpy, nu = tr['t'], tr['pos'], tr['rpy'], tr['nu']
    dv = hidden['domains']['vehicle']
    th = log['thrusters']
    tc = (np.asarray(th.t, float) - dv['offset']) / (1.0 + dv['drift'])
    A = np.asarray(th['a'], float)
    err, chg = [], []
    for t0 in np.arange(t[0] + pre + 1.0, t[-1] - h - 0.1, every):
        k0 = int(np.searchsorted(t, t0))
        t0 = float(t[k0])
        g = t0 - pre + dt * np.arange(int(round((pre + h) / dt)) + 1)
        j = np.clip(np.searchsorted(tc, g + 1e-9, side='right') - 1, 0, len(tc) - 1)
        a = np.where((g + 1e-9 >= tc[0])[:, None], A[j], 0.0)
        _, U = model.simulate(a, dt, np.concatenate([pos[k0], rpy[k0]]), nu[k0], hold_until=int(round(pre / dt)))
        k = int(np.argmin(np.abs(t - (t0 + h))))
        if np.all(np.isfinite(U[-1])):
            err.append(U[-1] - nu[k])
            chg.append(nu[k] - nu[k0])
    err, chg = np.array(err), np.array(chg)
    idx = list(model.dofs)
    return {AX[i]: dict(bias=float(err[:, i].mean()), rms=float(np.sqrt((err[:, i] ** 2).mean())),
                        change=float(np.sqrt((chg[:, i] ** 2).mean()))) for i in idx}


# ================================================================================================= methods
def m_team(pool, cfg):
    return None


def m_nominal(pool, cfg):
    return MM.nominal_model(pool.public['spec'])


HOLD_SUB = ('roll', 'pitch', 'z', 'yaw')            # what a submerged team holds while it steps (ArduSub ALT_HOLD-like)
PLAN_AXIS = {'surge': 'x', 'sway': 'y', 'heave': 'z', 'roll': 'roll', 'pitch': 'pitch', 'yaw': 'yaw'}


def plan_program(public, plan, reset_s=12.0):
    """A hydroid plan (hydroid.plans) as world Segments; between primitives the team's controller brings the vehicle
    back to ``home`` for ``reset_s`` (the plans runner's reset, on the team's card). Surface vessels: primitives open
    loop. Submerged vehicles: each primitive runs on top of the team's hold of roll, pitch, depth and heading minus
    the primitive's own axis (``HOLD_SUB``; per-thruster pulses add to the held loop), as a team flies a BlueROV2 in
    a stabilised mode and as the field-protocol baseline does; stills stay open loop. (12-06: open-loop surge/sway
    steps rolled the world BlueROV2 over (|roll| up to pi, |pitch| up to 1.3 rad: BG 1 cm, horizontal thrusters
    8.5 cm below the CG) and the planar + decoupled-vertical EE fit then returned thrust x0.3-0.6, m_e x2.8.)"""
    from hydroid.plans import plans as PP
    spec = public['spec']
    prims = PP.PLANS[plan](spec, thrusters=True)
    card = public['card']
    home = public['home']
    sp = dict(pos=np.asarray(home, float), rpy=np.zeros(3), lin=np.zeros(3), ang=np.zeros(3))
    prog = []
    for k, p in enumerate(prims):
        if k and p.kind != 'still':
            prog.append(O.Segment(f'reset_{k}', reset_s, lambda t, ctx: O.Request(sp=sp, axes=tuple(card.axes)),
                                  dict(kind='hold', axes=list(card.axes))))
        bounds = np.cumsum([0.0] + [ph[0] for ph in p.phases])
        hold = ()
        if not public['surface'] and p.kind != 'still':
            own = PLAN_AXIS.get(p.axis)
            hold = tuple(a for a in card.axes if a in HOLD_SUB and a != own)

        def fn(t, ctx, p=p, bounds=bounds, hold=hold):
            i = min(int(np.searchsorted(bounds, t, side='right') - 1), len(p.phases) - 1)
            cmd = np.asarray(p.phases[i][1], float)
            kw = dict(sp=sp, axes=hold) if hold else {}
            return O.Request(a=cmd.copy(), **kw) if p.space == 'thrusters' else O.Request(e=cmd.copy(), **kw)
        prog.append(O.Segment(f'{p.kind}_{p.axis or p.thruster}_{k}', p.duration, fn,
                              dict(kind=p.kind, axis=p.axis, level=float(p.level), space=p.space,
                                   closed=bool(hold), held=list(hold))))
    return prog


def _ee_fit(log, spec, smooth_s=0.6):
    from hydroid.est import dataset as D, fit as F
    ds = D.build(log, smooth_s=smooth_s)
    return F.fit(ds, spec, actuator='thrusters')


def m_ee(plan):
    def fn(pool, cfg):
        spec = pool.public['spec']
        log = pool.run(plan_program(pool.public, plan), f'plan_{plan}', key=f'plan_{plan}')
        t0 = time.time()
        f = _ee_fit(log, spec, cfg.get('smooth_s', 0.6))
        m = MM.from_physical(f.physical(), spec, f.current, name=f'ee_{plan}')
        m.info.update(fit_s=time.time() - t0, delay=f.delay, lag=f.lag)
        pool.last_log = log
        return m
    return fn


def m_pem(pool, cfg):
    """hydroid.est.pem.fit on the standard plan's data, warm started from the EE fit, multistep variant (filter ->
    noise coordinates, simulation error over h-second free runs -> dynamics; lead's call 2026-12-06: the one-step
    PEM loses in free run under model mismatch). The Laplace covariance is skipped (not used by the benchmark)."""
    from unittest import mock
    from hydroid.est import pem as PEM
    spec = pool.public['spec']
    log = pool.run(plan_program(pool.public, 'standard'), 'plan_standard', key='plan_standard')
    t0 = time.time()
    f = _ee_fit(log, spec)
    ph = f.physical()
    t_ee = time.time() - t0
    a, b = log.span()
    ms = None if not cfg.get('h') else dict(h=float(cfg['h']))
    no_cov = lambda model, theta, idx=None, **k: np.eye(len(theta) if idx is None else len(idx))   # noqa: E731
    import scipy.optimize as so
    _min, deadline, capped_at = so.minimize, t0 + float(cfg.get('wall_s', 2400.0)), []

    class _Stop(Exception):
        pass

    def capped(fun, x0, *args, options=None, **kw):
        """L-BFGS-B with maxfun = 3 maxiter and a shared wall-clock deadline (best iterate kept)."""
        options = dict(options or {})
        options.setdefault('maxfun', 3 * int(options.get('maxiter', 100)))
        best = [np.inf, np.asarray(x0, float).copy(), 0]

        def f(z):
            if time.time() > deadline:
                raise _Stop
            v, g = fun(z)
            best[2] += 1
            if v < best[0]:
                best[0], best[1] = float(v), np.array(z, float)
            return v, g
        try:
            return _min(f, x0, *args, options=options, **kw)
        except _Stop:
            capped_at.append(round(time.time() - t0, 1))
            return so.OptimizeResult(x=best[1], fun=best[0], nit=best[2], message='wall-clock cap', success=False)
    with mock.patch.object(PEM, 'laplace_cov', no_cov), mock.patch.object(so, 'minimize', capped):
        fp = PEM.fit(log, spec, [(a + 3.0, b - 0.5)], pose_stream='odom', r_imu=pool.public['imu_lever'], theta0=ph,
                     maxiter=int(cfg.get('maxiter', 200)), dt=float(cfg.get('dt', 0.02)), chunk_s=20.0, multistep=ms,
                     rounds=int(cfg.get('rounds', 2)), maxiter_noise=int(cfg.get('maxiter_noise', 30)), verbose=True)
    m = MM.from_card(fp.card, spec, name='pem')
    m.info.update(fit_s=time.time() - t0, ee_s=t_ee, pem_s=fp.seconds, iters=fp.iters, message=fp.message,
                  wall_capped=capped_at)
    return m


def m_oracle(pool, cfg):
    """DIAGNOSTIC reference, never a method: the world's TRUE parameters of the task session's plant
    (bench.m1_model.oracle_model) through the same tuning rule. No pool time; reads the world, not a Log."""
    sc = pool.scen
    return MM.oracle_model(sc.vehicle, sc.pool, sc.faults, 1000 * pool.seed + 900, pool.public['spec'])


def m_karras(pool, cfg):
    from bench.baselines import karras
    return karras.identify(pool, karras.Config(**cfg))


def m_field(pool, cfg):
    from bench.baselines import field_protocol
    return field_protocol.identify(pool, field_protocol.Config(**cfg))


METHODS = {'oracle': m_oracle, 'team': m_team, 'nominal': m_nominal, 'ee_quick': m_ee('quick'), 'ee_standard': m_ee('standard'),
           'pem': m_pem, 'karras': m_karras, 'field': m_field}


# ================================================================================================= driver
def evaluate(scen_name, seed, methods, cfgs=None, budget=BUDGET_S, out_rows=None, save=True, reuse=False):
    """``reuse``: take each method's model (and pool seconds) saved by an earlier run in RUNS instead of identifying
    again (re-scores a changed tuning rule / task flight only)."""
    import pickle
    scen = SCENARIOS[scen_name](seed)
    public = public_info(scen)
    nominal = MM.nominal_model(public['spec'])
    oracle = MM.oracle_model(scen.vehicle, scen.pool, scen.faults, 1000 * seed + 900, public['spec'])
    p_or = axis_plants(oracle, scen, public, nominal)
    cache = {}
    t0 = time.time()
    hf = RUNS / f'{scen_name}_s{seed}_heldout.pkl'
    if reuse and hf.exists():
        H = pickle.loads(hf.read_bytes())
        log_h, hid_h = H['log'], H['hidden']
    else:
        log_h, hid_h = run_task(scen, seed + 500, scen.card, None, public)   # held-out flight (team gains)
    print(f'[{scen_name} s{seed}] held-out flight {time.time() - t0:.0f} s wall', flush=True)
    if save and not (reuse and hf.exists()):
        import pickle
        RUNS.mkdir(parents=True, exist_ok=True)
        tr = hid_h['truth']
        (RUNS / f'{scen_name}_s{seed}_heldout.pkl').write_bytes(pickle.dumps(dict(
            log=log_h, hidden=dict(truth={k: tr[k] for k in ('t', 'pos', 'rpy', 'nu', 'contact')},
                                   domains=hid_h['domains']))))
    rows = []
    for name in methods:
        cfg = (cfgs or {}).get(name, {})
        pool = PoolSide(scen, seed, budget, cache)
        t0 = time.time()
        err = ''
        mf = RUNS / f'{scen_name}_s{seed}_{name}.model.pkl'
        try:
            if reuse and name != 'oracle' and mf.exists():
                model = pickle.loads(mf.read_bytes())
                z = np.load(RUNS / f'{scen_name}_s{seed}_{name}.npz')
                for nm, dur in json.loads(str(z['sessions'])):
                    pool.used += dur
                    pool.sessions.append((nm, dur))
            else:
                model = METHODS[name](pool, cfg)
        except Exception as ex:                                              # a failed method is a result
            import traceback
            traceback.print_exc()
            model, err = None, f'{type(ex).__name__}: {ex}'
        t_id = time.time() - t0
        if err and name != 'team':
            row = dict(scenario=scen_name, seed=seed, method=name, error=err, pool_s=pool.used)
            rows.append(row)
            continue
        card, plants = tune(model, scen, public, nominal)
        me_truth = {a: round(p['m'] / p_or[a].m, 2) for a, p in plants.items()}
        t1 = time.time()
        log, hidden = run_task(scen, seed, card, model, public)
        met = task_metrics(scen.task, hidden['truth'], log)
        pred = prediction_error(model, log_h, hid_h) if model is not None else {}
        id_contact = float(sum(np.sum(h['truth']['contact']) * np.median(np.diff(h['truth']['t']))
                               for h in pool._hidden))
        row = dict(scenario=scen_name, seed=seed, method=name, pool_s=round(pool.used, 1),
                   id_wall_s=round(t_id, 1), id_contact_s=round(id_contact, 2),
                   **{k: v for k, v in met.items() if k != 'goals'}, **pred,
                   model=json.dumps(model.summary()) if model is not None else '',
                   info=json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                                    for k, v in (model.info if model is not None else {}).items()}, default=str),
                   me_truth=json.dumps(me_truth),
                   gains=json.dumps({a: dict(w=round(p['w'], 3), m=round(p['m'], 2), d=round(p['d'], 2),
                                             g=round(p['g'], 3), wm=round(p['w_margin'], 3), ws=round(p['w_sat'], 3),
                                             wt=round(p['w_task'], 3), pm=round(p['pm'], 1)) for a, p in plants.items()}))
        rows.append(row)
        print(f'[{scen_name} s{seed}] {name:12s} pool {pool.used:6.0f} s  rms {met["rms_pos"]:.3f} max '
              f'{met["max_pos"]:.3f} contact {met["contact_s"]:.1f} s  success {met["success"]}  '
              f'pred5 {pred.get("pred_pos_5s", np.nan):.3f}  (id {t_id:.0f} s, task {time.time() - t1:.0f} s)',
              flush=True)
        if save:
            RUNS.mkdir(parents=True, exist_ok=True)
            if not (reuse and name != 'oracle'):
                (RUNS / f'{scen_name}_s{seed}_{name}.model.pkl').write_bytes(pickle.dumps(model))
            tr = hidden['truth']
            sv = dict(t=tr['t'][::8], pos=tr['pos'][::8], rpy=tr['rpy'][::8], contact=tr['contact'][::8])
            if pool._hidden:
                h0 = pool._hidden[0]['truth']
                sv.update(id_t=h0['t'][::20], id_pos=h0['pos'][::20], id_contact=h0['contact'][::20])
            np.savez_compressed(RUNS / f'{scen_name}_s{seed}_{name}.npz', **sv,
                                goals=json.dumps(met.get('goals', [])), sessions=json.dumps(pool.sessions),
                                info=row['info'])
        if out_rows is not None:
            out_rows.append(row)
    return rows


# Tuning budget, the same for every method: at most 3 configurations, tried on tuning seed 7 of each scenario (never
# reported), picked by the held-out free-run position error at 5 s. hydroid's PEM gets 1 (its fit costs minutes).
TUNE_SEED = 7
TUNE_GRID = {
    'karras': [dict(r_tau=0.1, thr_scale=1.0), dict(r_tau=0.3, thr_scale=1.0), dict(r_tau=0.3, thr_scale=0.3)],
    'field': [dict(steady_tol=0.03, rise_s=3.0), dict(steady_tol=0.06, rise_s=3.0), dict(steady_tol=0.03, rise_s=1.5)],
    'ee_quick': [dict(smooth_s=0.4), dict(smooth_s=0.6), dict(smooth_s=1.0)],
    'ee_standard': [dict(smooth_s=0.4), dict(smooth_s=0.6), dict(smooth_s=1.0)],
    'pem': [dict(h=6.0, maxiter=200, dt=0.02, wall_s=2400.0)],
}


def tune_configs(scen_name, methods, budget=BUDGET_S):
    """{method: best cfg} on the tuning seed, with every candidate's score."""
    scen = SCENARIOS[scen_name](TUNE_SEED)
    public = public_info(scen)
    log_h, hid_h = run_task(scen, TUNE_SEED + 500, scen.card, None, public)
    cache, best, table = {}, {}, {}
    for name in methods:
        grid = TUNE_GRID.get(name)
        if not grid:
            continue
        if len(grid) == 1:                                             # nothing to choose
            best[name] = dict(grid[0])
            continue
        table[name] = []
        for cfg in grid:
            pool = PoolSide(scen, TUNE_SEED, budget, cache)
            try:
                model = METHODS[name](pool, dict(cfg))
                sc = prediction_error(model, log_h, hid_h, horizons=(5.0,))['pred_pos_5s']
            except Exception as ex:                                    # noqa: BLE001
                sc = np.inf
                print(f'  tune {name} {cfg}: {type(ex).__name__}: {ex}')
            table[name].append((cfg, float(sc), float(pool.used)))
            print(f'[tune {scen_name}] {name:12s} {cfg} pred5 {sc:.3f} pool {pool.used:.0f} s', flush=True)
        best[name] = min(table[name], key=lambda x: x[1])[0]
    return best, table


FIELDS = ['scenario', 'seed', 'method', 'pool_s', 'id_wall_s', 'id_contact_s', 'success', 'rms_pos', 'max_pos',
          'rms_yaw', 't_capture', 'captured', 'rms_ctrl', 't_capture_ctrl', 'captured_ctrl', 'contact_s', 'energy_kJ',
          'pred_pos_2s', 'pred_yaw_2s', 'pred_pos_5s',
          'pred_yaw_5s', 'pred_blowups_5s', 'duration_s', 'error', 'cfg', 'me_truth', 'model', 'info', 'gains']


def write_csv(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open('a', newline='') as fh:
        w = csv.DictWriter(fh, FIELDS, extrasaction='ignore')
        if new:
            w.writeheader()
        for r in rows:
            w.writerow(r)


def diagnose(scen_name, seed, methods, h=2.0):
    """Per saved model (RUNS): summary and per-axis free-run velocity errors on the held-out flight."""
    import pickle
    H = pickle.loads((RUNS / f'{scen_name}_s{seed}_heldout.pkl').read_bytes())
    out = {}
    for n in methods:
        f = RUNS / f'{scen_name}_s{seed}_{n}.model.pkl'
        if not f.exists():
            continue
        m = pickle.loads(f.read_bytes())
        if m is None:
            continue
        out[n] = dict(model=m.summary(), axes=axis_errors(m, H['log'], H['hidden'], h=h))
    return out


def summarize(path):
    """Markdown table: per scenario x method, mean over seeds (success as k/n)."""
    import pandas as pd
    d = pd.read_csv(path)
    d = d[d['method'].notna()]
    out = ['| scenario | method | pool s | ID wall-contact s | success | RMS pos (m) | max pos (m) | RMS yaw | '
           'ctrl RMS / capt | contact s | energy kJ | pred pos 2 s / 5 s (m) | pred yaw 5 s |',
           '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    f = lambda x, n=2: '–' if pd.isna(x) else f'{x:.{n}f}'                                     # noqa: E731
    for (sc, m), g in d.groupby(['scenario', 'method'], sort=False):
        succ = g['success'].astype(str).str.lower().eq('true').sum()
        ctrl = f'{f(g["rms_ctrl"].mean())} / {f(g["captured_ctrl"].mean(), 1)}' if 'rms_ctrl' in g and \
            g['rms_ctrl'].notna().any() else '–'
        out.append(f'| {sc} | {m} | {f(g["pool_s"].mean(), 0)} | {f(g["id_contact_s"].mean(), 1)} | {succ}/{len(g)} | '
                   f'{f(g["rms_pos"].mean())} | {f(g["max_pos"].mean())} | {f(g["rms_yaw"].mean())} | {ctrl} | '
                   f'{f(g["contact_s"].mean(), 1)} | {f(g["energy_kJ"].mean(), 1)} | '
                   f'{f(g["pred_pos_2s"].mean())} / {f(g["pred_pos_5s"].mean())} | {f(g["pred_yaw_5s"].mean())} |')
    return '\n'.join(out)


def main(argv=None):
    global RUNS
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenarios', nargs='+', default=['cat_dock', 'rov_fig8_fast'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1])
    ap.add_argument('--methods', nargs='+', default=list(METHODS))
    ap.add_argument('--budget', type=float, default=BUDGET_S)
    ap.add_argument('--cfg', default='{}', help='json {method: {param: value}}')
    ap.add_argument('--out', default=str(ROOT / 'results' / 'm1.csv'))
    ap.add_argument('--diag', action='store_true', help='print per-axis diagnostics of saved models and exit')
    ap.add_argument('--tune', action='store_true', help='pick each method\'s config on the tuning seed first')
    ap.add_argument('--reuse', action='store_true', help='re-score the models saved in RUNS (no identification)')
    ap.add_argument('--runs', default=None, help='RUNS directory (default ~/.cache/hydroid-runs/2026-12/m1)')
    ap.add_argument('--tuned', default=str(RUNS / 'm1_tuning.json'), help='tuning results (read / written)')
    a = ap.parse_args(argv)
    if a.runs:
        RUNS = Path(a.runs).expanduser()
    if a.diag:
        for sc in a.scenarios:
            for s in a.seeds:
                for n, d in diagnose(sc, s, a.methods).items():
                    print(sc, s, n, json.dumps(d['model']))
                    print('    ' + '  '.join(f'{ax}: bias {v["bias"]:+.3f} rms {v["rms"]:.3f} (chg {v["change"]:.3f})'
                                             for ax, v in d['axes'].items()))
        return
    cfg_all = json.loads(a.cfg)
    tuned = json.loads(Path(a.tuned).read_text()) if Path(a.tuned).exists() else {}
    for sc in a.scenarios:
        if a.tune:
            best, table = tune_configs(sc, a.methods, a.budget)
            tuned[sc] = dict(best=best, table=table)
            Path(a.tuned).parent.mkdir(parents=True, exist_ok=True)
            Path(a.tuned).write_text(json.dumps(tuned, indent=1, default=str))
        cfgs = dict(tuned.get(sc, {}).get('best', {}))
        cfgs.update(cfg_all)
        for s in a.seeds:
            rows = evaluate(sc, s, a.methods, cfgs, a.budget, reuse=a.reuse)
            for r in rows:
                r['cfg'] = json.dumps(cfgs.get(r['method'], {}))
            write_csv(rows, a.out)


if __name__ == '__main__':
    main()
