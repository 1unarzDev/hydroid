"""Dev scenario library: (vehicle x pool x sensor suite x faults x program x seed), each a named function.

    log, hidden, task = run('cat_backyard_dock', seed=0)            # full session
    log, hidden, task = run('rov_3x2_steps', seed=1, max_s=30)       # first 30 s only (quick checks)

``log`` is what the tool gets (hydroid.log.Log); ``task['public']`` is what else the team hands the tool (the rough
description, the controller card, the pool, the stack's PWM map); ``hidden`` is truth (record, plant parameters,
faults, sensor errors, clocks) and ``task`` the scoring definition (references in the pool frame, capture criteria,
metric). Setpoints are in the team's odometry frame: the pool frame when the stack fuses a position aid (mocap),
otherwise the launch point (``task['odom_offset']`` is that point in the pool frame).

Arena safety: closed-loop programs keep the vehicle inside the walls by construction (references at >= 1 m from
walls, open-loop pulses short and alternating); wall contact still happens sometimes and is in the truth record
(``contact``) for the quality labels.

Team gains marked ASSUMED are what a team would tune on its rough model (target bandwidth on the description's
mass with a 1.5x added-mass guess); corpus gains are cited.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import logs as L
from . import online as O
from . import pool as PL
from .clock import StreamConfig
from .describe import describe
from .faults import Faults
from .odometry import EKFConfig
from .sensors import DVL, IMU, Channel, Compass, Mocap, Mount, PoolDistortion, Pressure

ADDED_GUESS = 1.5      # team's rough added-mass factor on the description mass/inertia (ASSUMED, sweep 1.2-2)


# ----------------------------------------------------------------------------- extra suites (team setups)
def rov_mocap(rate=50.0):
    """A BlueROV2 team in a pool with optical tracking streamed to the vehicle and fused (IMU + depth + compass +
    mocap pose), like the Epsilon setup in the 18x12x4 optical pool ([corpus] epsilon/reference/site_survey.csv)."""
    imu = IMU(mount=Mount((0.0, 0.0, 0.0)))
    sensors = [
        L.SensorSpec('imu', imu, StreamConfig(100, 0.004, src='ASSUMED onboard IMU 100 Hz')),
        L.SensorSpec('depth', Pressure(mount=Mount((-0.2, 0.1, -0.05))), StreamConfig(
            20, 0.01, src='ASSUMED onboard baro rate')),
        L.SensorSpec('mag', Compass(mount=Mount((0.0, 0.0, -0.05)), pool=PoolDistortion.at((6.0, 4.0, 1.0), 30.0, 1.0)),
                     StreamConfig(50, 0.005, src='ASSUMED'), logged=False),
        L.SensorSpec('mocap', Mocap(mount=Mount((0.0, 0.0, -0.15))), StreamConfig(
            rate, 0.04, burst_per_min=0.35, burst_s=(0.5, 4.0),
            src='ASSUMED Qualisys/OptiTrack streamed over the tether 50 Hz, 40 ms; gaps as D1')),
    ]
    ekf = L._with_declination(EKFConfig(aids=('mocap', 'depth', 'mag'), rate=50,
                                        mounts={s.name: s.sensor.mount for s in sensors}), sensors)
    return L.Suite('rov_mocap', sensors, StreamConfig(50, 0.03, src='ASSUMED odom 50 Hz / 30 ms'), ekf,
                   {'body': StreamConfig(50, 0.002, src='ASSUMED'), 'thrusters': StreamConfig(50, 0.005, src='ASSUMED')},
                   battery=StreamConfig(10, 0.01, src='ASSUMED'))


def ardusub(**kw):
    """bluerov2_ardusub with the onboard EKF emitting at 50 Hz for the onboard controller (ArduSub runs its EKF at
    the IMU rate); the logged odometry stays the 10 Hz MAVLink telemetry copy (world.logs.telemetry_mask)."""
    s = L.bluerov2_ardusub(**kw)
    s.ekf.rate = 50.0
    return s


def torpedo_dvl():
    """A small torpedo AUV: IMU + pressure + compass + DVL (Water Linked A50 class), dead reckoning."""
    sensors = [
        L.SensorSpec('imu', IMU(mount=Mount((0.1, 0.0, 0.0))), StreamConfig(100, 0.005, src='ASSUMED')),
        L.SensorSpec('depth', Pressure(mount=Mount((0.3, 0.0, -0.05))), StreamConfig(10, 0.025, src='as Epsilon PRESS')),
        L.SensorSpec('mag', Compass(mount=Mount((0.2, 0.0, -0.05)), pool=PoolDistortion.at((20.0, 5.0, 1.0), 10.0, 1.0)),
                     StreamConfig(25, 0.01, src='ASSUMED'), logged=False),
        L.SensorSpec('dvl', DVL(mount=Mount((-0.2, 0.0, 0.08))), StreamConfig(
            8, 0.1, src='ASSUMED Water Linked A50 class 4-15 Hz, ~0.1 s')),
    ]
    ekf = L._with_declination(EKFConfig(aids=('mag', 'depth', 'dvl'), rate=30,
                                        mounts={s.name: s.sensor.mount for s in sensors}), sensors)
    return L.Suite('torpedo_dvl', sensors, StreamConfig(30, 0.05, src='ASSUMED'), ekf,
                   {'body': StreamConfig(50, 0.002, src='ASSUMED'), 'thrusters': StreamConfig(50, 0.005, src='ASSUMED')},
                   battery=StreamConfig(10, 0.01, src='ASSUMED'))


# ----------------------------------------------------------------------------- controller cards
BOAT_SCALE = (129.6833836696, 129.6833836696, 129.6833836696, 79.0420223466, 79.0420223466, 79.0420223466)


def boat_dock_card(arm=1):
    """Owner boat dock controller ([corpus] boat/configs.csv arm gains, protocol.md): body-frame PID on the aged
    30 Hz ODL, integral clamped +-1, effort conversion 0.13 / 0.055, combined requests +-0.65, wrench limits
    129.68 N / 79.04 N m, geometry pinv + common-peak reduction + common-mode offset, quadratic law -> PWM."""
    g = {1: (0.7, 1.6, 0.08), 2: (0.5, 1.1, 0.08), 3: (1.0, 2.0, 0.08), 4: (1.4, 2.4, 0.08)}[arm]
    kp, kd, ki = ({a: v for a in ('x', 'y', 'yaw')} for v in g)
    return O.ControllerCard(f'owner_boat_dock_arm{arm}', 'pid', ('x', 'y', 'yaw'), kp=kp, ki=ki, kd=kd, rate=50.0,
                            conv=dict(x=0.13, y=0.13, yaw=0.055), wrench_scale=BOAT_SCALE, effort_limit=0.65,
                            i_limit=1.0, alloc_rows=(0, 1, 5),
                            src='[corpus] boat configs.csv arm gains + protocol.md (docs/SOURCES.md §6)')


def ardusub_althold_card(spec):
    """ArduSub ALT_HOLD-like depth + heading hold, collapsed to an equivalent PID in normalised effort: Sub defaults
    ATC_ANG_YAW_P 6 x ATC_RAT_YAW_P 0.18 (I 0.018) and PSC_POSZ_P 3 -> PSC_VELZ_P 8 -> PSC_ACCZ_P 0.5 (I 0.1, throttle
    per cm/s^2 / 1000), roll/pitch ATC_ANG_RLL_P 6 x ATC_RAT_RLL_P 0.135 [verify against the ArduSub parameter docs]:
    ~1.1 effort/rad + 0.18 effort/(rad/s) on yaw, ~1.2 effort/m + 0.4 effort/(m/s) on depth, roll/pitch held level.
    400 Hz onboard, here 50 Hz."""
    W = np.maximum(spec.max_wrench(), 1e-6)
    return O.ControllerCard('ardusub_althold', 'pid', ('z', 'roll', 'pitch', 'yaw'),
                            kp=dict(z=1.2, roll=0.8, pitch=0.8, yaw=1.08), kd=dict(z=0.4, roll=0.135, pitch=0.135, yaw=0.18),
                            ki=dict(z=0.3, roll=0.1, pitch=0.1, yaw=0.1), conv=dict(z=1.0, roll=1.0, pitch=1.0, yaw=1.0),
                            wrench_scale=tuple(np.round(W, 1)),
                            effort_limit=1.0, i_limit=1.0, alloc_rows=O.default_alloc_rows(spec), rate=50.0,
                            estimate='onboard', src='ArduSub Sub defaults collapsed to an equivalent PID (see ardusub_althold_card)')


def _team_pid(spec, axes, wn_lin=0.8, wn_ang=1.5, zeta=0.9, ki_frac=0.1, rate=50.0, name='team_pid', **kw):
    """ASSUMED team tuning: kp = m wn^2, kd = 2 zeta m wn, ki = ki_frac kp wn on the description's mass/inertia
    x ADDED_GUESS (gains in N/m, N s/m, N m/rad ...)."""
    I = np.diag(spec.inertia)
    meff = {'x': spec.mass, 'y': spec.mass, 'z': spec.mass, 'roll': I[0], 'pitch': I[1], 'yaw': I[2]}
    kp, kd, ki = {}, {}, {}
    for a in axes:
        m = ADDED_GUESS * meff[a]
        wn = wn_lin if a in ('x', 'y', 'z') else wn_ang
        kp[a], kd[a], ki[a] = m * wn * wn, 2 * zeta * m * wn, ki_frac * m * wn ** 3
    W = np.maximum(spec.max_wrench(), 1e-6)
    return O.ControllerCard(name, 'pid', tuple(axes), kp=kp, ki=ki, kd=kd, rate=rate,
                            wrench_scale=tuple(np.round(W, 1)), effort_limit=1.0, i_limit=kw.pop('i_limit', 2.0),
                            alloc_rows=O.default_alloc_rows(spec),
                            src=f'ASSUMED team tuning: wn {wn_lin}/{wn_ang} rad/s, zeta {zeta}, mass x {ADDED_GUESS}',
                            **kw)


def _team_lqr(spec, axes, wn_lin=2.0, wn_ang=3.5, c=0.6, ki_frac=0.15, rate=50.0, name='team_lqr'):
    """ASSUMED team LQR per axis on a double integrator with the description's mass x ADDED_GUESS, weights chosen
    for a bandwidth the team's delays tolerate: Q = diag((M wn^2)^2, (c M wn)^2), R = 1 -> K = [M wn^2,
    sqrt(2 M^2 wn^2 + c^2 M^2 wn^2)] (damping ratio sqrt(2 + c^2)/2). K on [pose errors, velocity errors] -> N, N m."""
    from scipy.linalg import solve_continuous_are
    I = np.diag(spec.inertia)
    W = np.maximum(spec.max_wrench(), 1e-6)
    meff = {'x': spec.mass, 'y': spec.mass, 'z': spec.mass, 'roll': I[0], 'pitch': I[1], 'yaw': I[2]}
    m = len(axes)
    K = np.zeros((m, 2 * m))
    ki = {}
    for k, a in enumerate(axes):
        M = ADDED_GUESS * meff[a]
        wn = wn_lin if a in ('x', 'y', 'z') else wn_ang
        A = np.array([[0.0, 1.0], [0.0, 0.0]])
        B = np.array([[0.0], [1.0 / M]])
        Q = np.diag([(M * wn * wn) ** 2, (c * M * wn) ** 2])
        R = np.array([[1.0]])
        P = solve_continuous_are(A, B, Q, R)
        Kk = (B.T @ P)[0]
        K[k, k], K[k, m + k] = Kk[0], Kk[1]
        ki[a] = ki_frac * Kk[0] * wn
    return O.ControllerCard(name, 'lqr', tuple(axes), K=K.tolist(), ki=ki, i_limit=1.0, rate=rate,
                            wrench_scale=tuple(np.round(W, 1)), alloc_rows=O.default_alloc_rows(spec),
                            src=f'ASSUMED team LQR + integral: wn {wn_lin}/{wn_ang} rad/s, c {c}, ki {ki_frac} Kp wn, '
                                f'mass x {ADDED_GUESS}')


# ----------------------------------------------------------------------------- helpers
def _odom(p, start, has_pos):
    """Pool-frame position -> the team's odometry frame (launch-point origin without a position aid; depth stays
    absolute when the stack has a depth sensor)."""
    p = np.asarray(p, float)
    return p if has_pos else p - np.array([start[0], start[1], 0.0])


def _truncate(program, max_s):
    if max_s is None:
        return program
    out, t = [], 0.0
    for s in program:
        if t >= max_s - 1e-9:
            break
        d = min(s.duration, max_s - t)
        out.append(replace(s, duration=d) if d < s.duration else s)
        t += d
    return out


def _public(ss, card, suite):
    veh = ss.vehicle
    from .describe import nominal_pwm_map
    return dict(description=describe(veh, ss.pool), controller=card, pool=dict(
        name=ss.pool.name, polygon=ss.pool.poly.tolist(), depth=float(ss.pool.depth)), pwm_map=nominal_pwm_map(veh),
        suite=suite.name)


# ----------------------------------------------------------------------------- scenarios
def cat_backyard_dock(seed=0):
    """Owner-like catamaran in the 8x8 backyard pool with the waterfall jet, owner_boat suite (EKF on IMU + lidar
    odometry + compass, aged 30 Hz ODL; GNSS and optical truth logged), FL derated to 0.65 (corpus injected
    fault), the boat's PID docking to three goals in turn (three approach neighbourhoods, as the corpus dock
    protocol)."""
    pool = PL.preset('backyard')
    start = (2.2, 2.0, -0.17)
    goals = [((5.6, 3.2, 0.0), 0.9), ((5.0, 5.8, 0.0), 2.6), ((2.6, 5.0, 0.0), -1.8)]
    card = boat_dock_card(1)
    prog = []
    for k, (g, yaw) in enumerate(goals):
        prog += O.hold(dict(pos=_odom(g, start, False), rpy=(0.0, 0.0, yaw)), ('x', 'y', 'yaw'), 35.0, f'dock_{k}')
    # compass distortion of the pool (owner: field doubled) placed at the far corner (pump/ladder; ASSUMED place)
    suite = L.owner_boat(distortion=PoolDistortion.at((7.0, 7.2, 0.0), 20.0, 2.0, below=2.5))
    ss = O.SessionSpec('owner_cat', pool, suite, prog, seed=seed, start_pos=start, start_rpy=(0.0, 0.0, 0.3),
                       env=PL.Env.waterfall(pool, U0=0.3), faults=Faults(derate={0: 0.65}), card=card,
                       soc0=0.9, odom_offset=start)
    task = dict(kind='dock', axes=('x', 'y', 'yaw'), goals_pool=[(list(g), yaw) for g, yaw in goals],
                capture=dict(pos_m=0.12, yaw_rad=0.08, samples=20, rate_hz=20),
                metric='time to capture and final error of the TRUE pose vs each goal (corpus dock_s)')
    return ss, task


def cat_backyard_manual(seed=0):
    """The same boat driven by a person with a joystick (ASSUMED operator model) for listen-only identification."""
    pool = PL.preset('backyard')
    start = (4.0, 4.0, -0.17)
    op = O.Manual(axes=('x', 'y', 'yaw'), seed=seed, margin=1.6)
    ss = O.SessionSpec('owner_cat', pool, L.owner_boat(), op.segment(120.0), seed=seed, start_pos=start,
                       start_rpy=(0.0, 0.0, 0.0), env=PL.Env.waterfall(pool, U0=0.3), odom_offset=start)
    return ss, dict(kind='manual', axes=('x', 'y', 'yaw'), metric='none (listen-only data for fitting)')


def rov_3x2_steps(seed=0):
    """BlueROV2 Heavy in the smallest team pool (3x2x2) on its tether, ArduSub-like stack (EKF on IMU + baro +
    compass, MAVLink telemetry logged at 10 Hz), depth + heading hold (ALT_HOLD-like PID) with depth and heading
    setpoint steps, then short surge/sway doublets and per-thruster pulses with depth/heading held. Faults: vertical
    thruster T5 derated to 0.7, T2 mounted 6 deg off in yaw."""
    pool = PL.preset('small')
    start = (1.5, 1.0, 0.6)
    ss0 = describe('bluerov2_heavy', pool)
    card = ardusub_althold_card(ss0)
    z, yaw = 0.6, 0.3
    prog = []
    for k, (zz, yy) in enumerate([(0.6, 0.3), (1.0, 0.3), (1.0, 0.9), (0.7, 0.9), (0.7, 0.0), (1.2, 0.0)]):
        prog += O.hold(dict(pos=(0.0, 0.0, zz), rpy=(0.0, 0.0, yy)), card.axes, 10.0, f'step_{k}')
    hold_sp = (dict(pos=np.array([0.0, 0.0, 1.0]), rpy=np.array([0.0, 0.0, 0.0]), lin=np.zeros(3), ang=np.zeros(3)),
               card.axes)
    prog += O.steps('x', (0.15, 0.3), on=1.0, off=3.0, hold=hold_sp)
    prog += O.steps('y', (0.15, 0.3), on=1.0, off=3.0, hold=hold_sp)
    for s in O.pulses(8, level=0.25, on=0.6, off=2.4, thrusters=range(4)):
        f0 = s.fn
        s.fn = (lambda f0: lambda t, ctx: _with_hold(f0(t, ctx), hold_sp))(f0)
        s.info['closed'] = True
        prog.append(s)
    env = PL.Env(tether=PL.Tether(anchor=(0.0, 1.0, 0.0), length=8.0))
    ss = O.SessionSpec('bluerov2_heavy', pool, ardusub(), prog, seed=seed, start_pos=start,
                       start_rpy=(0.0, 0.0, 0.3), env=env, faults=Faults(derate={4: 0.7}, rot={1: (0.0, 0.0, 0.1)}), card=card,
                       odom_offset=start)
    return ss, dict(kind='steps', axes=card.axes, metric='RMSE of TRUE depth/heading vs setpoint in closed-loop '
                                                               'segments; the open-loop segments are for fitting')


def _with_hold(req, hold_sp):
    """Direct thruster pulses on top of closed-loop depth/heading hold (the pulse adds to the allocated commands)."""
    req.sp, req.axes = hold_sp
    return req


def rov_18x12_figure8_lqr(seed=0):
    """BlueROV2 Heavy in the 18x12x4 pool with optical tracking fused onboard, team LQR tracking a figure-eight
    (lemniscate 4 x 2 m, 50 s per lap) at 1.5 m depth with a heading wave, after a 10 s hold. Faults: CG 3 mm aft
    and low, 1 % extra buoyancy, vertical T6 tilted 6 deg about x."""
    pool = PL.preset('pool18')
    start = (9.0, 6.0, 1.0)
    spec = describe('bluerov2_heavy', pool)
    card = _team_lqr(spec, ('x', 'y', 'z', 'roll', 'pitch', 'yaw'))
    c = np.array([9.0, 6.0, 1.5])
    A, B, Tl = 4.0, 2.0, 50.0
    w = 2 * np.pi / Tl

    def ref(t):
        s, co = np.sin(w * t), np.cos(w * t)
        p = c + np.array([A * s, B * s * co, 0.0])
        v = np.array([A * w * co, B * w * (co * co - s * s), 0.0])
        yaw = 0.5 * np.sin(0.5 * w * t)
        return p, np.array([0.0, 0.0, yaw]), v, np.array([0.0, 0.0, 0.25 * w * np.cos(0.5 * w * t)])
    prog = O.hold(dict(pos=c, rpy=(0.0, 0.0, 0.0)), card.axes, 10.0, 'hold')
    prog += O.track(ref, card.axes, 2 * Tl, 'figure8')
    f = Faults(cg_offset=(-0.003, 0.0, 0.003), buoyancy_scale=1.01, rot={5: (np.deg2rad(6.0), 0.0, 0.0)})
    ss = O.SessionSpec('bluerov2_heavy', pool, rov_mocap(), prog, seed=seed, start_pos=start, card=card, faults=f,
                       env=PL.Env(tether=PL.Tether(anchor=(0.0, 6.0, 0.0), length=20.0)))
    return ss, dict(kind='track', axes=card.axes, reference='lemniscate', centre=c.tolist(), size=(A, B), lap_s=Tl,
                    metric='RMSE of TRUE position/heading vs the reference (pool frame)')


def auv_epsilon_depthhold(seed=0):
    """Epsilon-like hover AUV (positively buoyant, pitch passive) in the 18x12x4 optical pool, epsilon suite (EKF
    on IMU + pressure + 10 Hz mocap), corpus depth/yaw PID ([corpus] epsilon/configs.csv) + ASSUMED x/y hold, depth
    steps 1.0 -> 1.6 -> 0.8 -> 1.2 m and heading steps. Fault: a 2.5 s window where pulses do not reach the ESCs
    (owner pool day 11-04)."""
    pool = PL.preset('pool18')
    start = (9.0, 6.0, 0.8)
    spec = describe('epsilon_auv', pool)
    base = _team_pid(spec, ('x', 'y'), wn_lin=0.6, name='epsilon_pid')
    card = replace(base, axes=('x', 'y', 'z', 'yaw'),
                   kp=dict(base.kp, z=18.0, yaw=1.2), ki=dict(base.ki, z=3.0, yaw=0.15), kd=dict(base.kd, z=8.0, yaw=0.5),
                   i_limit=3.0, ff=dict(z=4.9),
                   src=base.src + '; depth/yaw 18/3/8, 1.2/0.15/0.5 and net-buoyancy feed-forward 4.90 N [corpus] '
                                  'epsilon/configs.csv, physical_context.md')
    prog = []
    for k, (z, yaw) in enumerate([(1.0, 0.0), (1.6, 0.0), (1.6, 0.8), (0.8, 0.8), (0.8, -0.5), (1.2, -0.5)]):
        prog += O.hold(dict(pos=(9.0, 6.0, z), rpy=(0.0, 0.0, yaw)), card.axes, 20.0, f'step_{k}')
    ss = O.SessionSpec('epsilon_auv', pool, L.epsilon(), prog, seed=seed, start_pos=start, card=card,
                       faults=Faults(dropouts=[(70.0, 72.5, None)]))
    return ss, dict(kind='steps', axes=card.axes, metric='RMSE of TRUE depth/heading/position vs setpoint')


def torpedo_40x25_lines(seed=0):
    """REMUS-like torpedo in the 40x25x1.8 basin, IMU + pressure + compass + DVL dead reckoning, heading PID on
    the rudder and depth-via-pitch PID on the elevator (ASSUMED team gains), constant propeller effort: a racetrack
    of straight legs and rate-limited left turns (0.2 rad/s) at 0.9 m depth."""
    pool = PL.preset('basin')
    start = (12.0, 6.5, 0.9)
    spec = describe('remus_torpedo', pool)
    I = np.diag(spec.inertia)
    card = O.ControllerCard('torpedo_autopilot', 'pid', ('pitch', 'yaw'),
                            kp=dict(yaw=ADDED_GUESS * I[2] * 0.8, pitch=ADDED_GUESS * I[1] * 2.0),
                            kd=dict(yaw=ADDED_GUESS * I[2] * 2.5, pitch=ADDED_GUESS * I[1] * 2.5),
                            ki=dict(yaw=0.05 * ADDED_GUESS * I[2], pitch=0.2 * ADDED_GUESS * I[1]),
                            wrench_scale=(46.0, 4.0, 4.0, 0.1, 3.4, 2.5), alloc_rows=(0,), fins=True,
                            depth_via_pitch=(0.4, 0.3), i_limit=1.0,
                            src='ASSUMED team autopilot: PID on heading/pitch on the description inertia x 1.5, depth '
                                '-> pitch reference 0.4 rad/m (max 17 deg)')
    surge = lambda t: O._e('x', 0.4)                                            # noqa: E731
    rate, z = 0.2, 0.9
    Tturn = np.pi / rate

    def straight(yaw):
        return lambda t: (np.array([0.0, 0.0, z]), np.array([0.0, 0.0, yaw]), np.zeros(3), np.zeros(3))

    def turn(y0):
        return lambda t: (np.array([0.0, 0.0, z]), np.array([0.0, 0.0, y0 + rate * min(t, Tturn)]), np.zeros(3),
                          np.array([0.0, 0.0, rate if t < Tturn else 0.0]))
    prog = []
    for k, (fn, T) in enumerate([(straight(0.0), 8.0), (turn(0.0), Tturn + 2), (straight(np.pi), 8.0),
                                 (turn(np.pi), Tturn + 2), (straight(2 * np.pi), 8.0)]):
        prog += O.track(fn, card.axes, T, f'leg_{k}', e_ff=surge)
    ss = O.SessionSpec('remus_torpedo', pool, torpedo_dvl(), prog, seed=seed, start_pos=start, card=card,
                       odom_offset=start)
    return ss, dict(kind='lines', axes=('z', 'yaw'), metric='RMSE of TRUE heading and depth vs setpoint '
                                                              '(after each turn settles)')


def rov_tank_openloop(seed=0):
    """BlueROV2 Heavy in the 10x5x2 tank, open-loop identification program the tool would plan: per-thruster
    pulses, surge/sway/heave doublets at two levels, a yaw chirp and a 3-axis PRBS, each from rest, under the
    ArduSub-like stack (no position aid). Random fault draw (seeded)."""
    pool = PL.preset('tank')
    start = (5.0, 2.5, 1.0)
    prog = O.pulses(8, level=0.3, on=0.8, off=2.2)
    for ax in ('x', 'y', 'z'):
        prog += O.steps(ax, (0.15, 0.3), on=1.2, off=3.0)
    prog += O.chirp('yaw', 0.3, 0.05, 1.0, 25.0)
    prog += O.prbs(('x', 'y', 'yaw'), 0.15, 0.6, 20.0, seed=seed)
    from .faults import draw
    ss = O.SessionSpec('bluerov2_heavy', pool, ardusub(), prog, seed=seed, start_pos=start,
                       faults=draw(8, seed, session_s=sum(s.duration for s in prog)), odom_offset=start)
    return ss, dict(kind='openloop', metric='none (identification data)')


SCENARIOS = {f.__name__: f for f in (cat_backyard_dock, cat_backyard_manual, rov_3x2_steps, rov_18x12_figure8_lqr,
                                     auv_epsilon_depthhold, torpedo_40x25_lines, rov_tank_openloop)}


def names():
    return list(SCENARIOS)


def build(name, seed=0, max_s=None):
    ss, task = SCENARIOS[name](seed)
    ss = replace(ss, program=_truncate(ss.program, max_s))
    return ss, task


def run(name, seed=0, max_s=None):
    """(Log, hidden, task) of a named scenario (``max_s``: run only the first max_s seconds)."""
    ss, task = build(name, seed, max_s)
    log, hidden = O.simulate(ss)
    suite = ss.suite if not isinstance(ss.suite, str) else L.SUITES[ss.suite]()
    task = dict(task, name=name, seed=seed, public=_public(ss, ss.card, suite),
                odom_offset=list(ss.odom_offset) if not O._has_pos_aid(suite) else [0.0, 0.0, 0.0],
                duration_s=float(sum(s.duration for s in ss.program)), start_pos=list(ss.start_pos))
    hidden['scenario'] = name
    return log, hidden, task
