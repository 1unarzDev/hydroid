"""Loader for the owner's Epsilon AUV corpus (local only, never committed): ~/field_corpus_real_evaluation/epsilon
(override with $HYDROID_EPSILON_CORPUS). Read its DOMAIN_CONTEXT.md, SCOPE.md and reference/protocol.md first.
Never read prior/ or prior_summary_index.csv (later sessions' summaries).

A trial becomes a ``hydroid.log.Log`` (what the product may see) plus the optical reference (what the scorer reads)
and the scorer-only trial facts (outcome, injected faults, repairs):

    trial = load_trial('epsilon_20261109', 'epsilon_20261109_016')
    trial.log      Log: thrusters, imu, depth, odom (optical, see below), marks       (product input)
    trial.truth    Stream: pos (N,3) NED, rpy (N,3) NED/FRD, valid                   (scorer)
    trial.info     dict: the whole summary row + first_driver_failure_t (scorer only; never give these to a fit)

Frames: the corpus is ENU world (x east, y north, z up) / FLU body, ZYX Euler (checked: IMU specific force at rest
= g (-sin pitch, sin roll cos pitch, cos roll cos pitch) in FLU). Everything here is converted once to hydroid's NED
world (x north, y east, z down) / FRD body: p_ned = (y, x, -z)_enu; body vectors, rates and specific force flip y, z;
Euler (roll, pitch, yaw)_ned/frd = (roll, -pitch, pi/2 - yaw)_enu/flu (yaw kept unwrapped). Body origin: the CG
(POSE is the CG reference; configs geometry is FLU about the CG).

Clock: every stream's ``t`` is its source/acquisition time t_src (s, logger monotonic domain); the logged receipt time
t_mono is kept as ``t_rx``.

Streams (corpus -> Log):
  RCOUT -> thrusters  a (N,6) in [-1,1] = (pwm-1500)/400 (endpoints 1100/1900, neutral 1500, configs deadband
                      1460-1540 = 0.1), order FL, FR, RL, RR, VL, VR (physical_context thruster_order); pwm_us;
                      cmd_seq. The failed-driver flag (driver_failed_channel) is a fault label: info only. The
                      derived force1_n..force6_n are ignored (COMMON §4).
  IMU   -> imu        acc (N,3) specific force FRD at the IMU (meta imu_pos_frd), gyro (N,3) FRD, rpy (N,3) the
                      IMU's attitude registers (NED/FRD; heading carries a session bias).
  PRESS -> depth      z (N,) CG depth m (pressure depth corrected for the port's lever arm with the IMU attitude
                      interpolated at each PRESS epoch, as the protocol's offline reduction); z_sensor raw port depth;
                      pressure_pa.
  POSE  -> odom       (only with ``optical=True``, the default: the vehicle's own controller used this optical
                      position feedback, so it is a sensor of this vehicle in this pool, like mocap on a BlueROV2)
                      pos (N,3) NED, rpy (N,3), lin (N,3) body FRD, ang (N,3) body FRD from the IMU gyro at the pose
                      epochs. lin: the corpus's causal 5-fix OLS velocity is represented 0.2 s before its latest fix;
                      ``lin`` re-aligns it to its represented epoch (interpolated from valid rows onto the pose epochs;
                      offline, it uses fixes up to 0.2 s later), ``lin_causal`` is the estimate available at each row
                      (NaN where velocity_valid=0). Rows with fix_valid=0 or bench support (bench_state_code != 0)
                      are dropped.
  POSE  -> trial.truth (valid = fix_valid and free/tethered operation)
  marks -> one segment per trial.
Not loaded: CTL (controller wrench demand and its own observations), FSM, DET, LOAD (bollard only).

``spec(config_id)`` builds the product's VehicleSpec from configs.csv alone (no telemetry).
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from hydroid.log import Log, Stream

CORPUS = Path(os.environ.get('HYDROID_EPSILON_CORPUS', '~/field_corpus_real_evaluation/epsilon')).expanduser()
PORTION = {401: 'weigh', 402: 'bollard', 403: 'depth', 404: 'yaw', 405: 'axis', 406: 'coast', 407: 'release',
           408: 'task', 409: 'failure', 410: 'still'}
FREE = ('depth', 'yaw', 'axis', 'coast', 'release', 'still', 'task', 'failure')   # not mechanically constrained
THRUSTERS = ('FL', 'FR', 'RL', 'RR', 'VL', 'VR')
NEUTRAL_US, SPAN_US = 1500.0, 400.0
AXIS = {1: 'surge', 2: 'sway', 3: 'yaw', 4: 'heave', 5: 'pitch', 6: 'roll'}
# summary fields the product may see (protocol metadata an operator knows when planning the run)
META_FIELDS = ('portion_code', 'config_id', 'axis_code', 'amp', 'nn', 'task_code', 'depth_target_m')
NS = 1e-9


# ------------------------------------------------------------------------------------------------ frames
def enu_to_ned(p):
    """(..., 3) ENU -> NED (also world velocities). Its own inverse."""
    p = np.asarray(p, float)
    return np.stack([p[..., 1], p[..., 0], -p[..., 2]], axis=-1)


def flu_to_frd(v):
    """(..., 3) body vector / rate / specific force FLU -> FRD. Its own inverse."""
    return np.asarray(v, float) * np.array([1.0, -1.0, -1.0])


def euler_enu_to_ned(rpy):
    """(..., 3) ZYX Euler of FLU body in ENU -> ZYX Euler of FRD body in NED. Its own inverse."""
    rpy = np.asarray(rpy, float)
    return np.stack([rpy[..., 0], -rpy[..., 1], np.pi / 2 - rpy[..., 2]], axis=-1)


def rot_zyx(rpy):
    """(N,3) ZYX Euler -> (N,3,3) body-to-world rotation (same handedness in and out)."""
    rpy = np.atleast_2d(np.asarray(rpy, float))
    ph, th, ps = rpy[:, 0], rpy[:, 1], rpy[:, 2]
    cph, sph, cth, sth, cps, sps = np.cos(ph), np.sin(ph), np.cos(th), np.sin(th), np.cos(ps), np.sin(ps)
    R = np.empty((len(ph), 3, 3))
    R[:, 0] = np.stack([cps * cth, -sps * cph + cps * sth * sph, sps * sph + cps * cph * sth], -1)
    R[:, 1] = np.stack([sps * cth, cps * cph + sph * sth * sps, -cps * sph + sth * sps * cph], -1)
    R[:, 2] = np.stack([-sth, cth * sph, cth * cph], -1)
    return R


def pwm_to_a(pwm_us):
    return (np.asarray(pwm_us, float) - NEUTRAL_US) / SPAN_US


# ------------------------------------------------------------------------------------------------ tables
def _read(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def _num(x):
    if x is None or x == '':
        return float('nan')
    try:
        v = float(x)
    except ValueError:
        return x
    return int(v) if v.is_integer() and 'e' not in x.lower() and '.' not in x else v


@lru_cache(maxsize=None)
def configs():
    return {int(r['config_id']): {k: _num(v) for k, v in r.items()} for r in _read(CORPUS / 'configs.csv')}


@lru_cache(maxsize=None)
def sessions():
    return {r['session_id']: {k: _num(v) if k not in ('session_id', 'ctl_rev_code') else v for k, v in r.items()}
            for r in _read(CORPUS / 'sessions.csv')}


def available():
    return (CORPUS / 'sessions.csv').exists()


@lru_cache(maxsize=None)
def _summary(session, portion):
    p = CORPUS / 'data' / session / f'epsilon_{portion}.csv'
    if not p.exists():
        return ()
    return tuple({k: _num(v) if k not in ('session_id', 'trial_id') else v for k, v in r.items()} for r in _read(p))


def trials(session, portions=FREE):
    """Summary rows of a session's trials in the given portions, in trial order (nn)."""
    out = [r for p in portions for r in _summary(session, p)]
    return sorted(out, key=lambda r: r['nn'])


def _stream_file(session, kind, portion, nn):
    d = CORPUS / 'data' / session / kind
    for name in (f'epsilon_{portion}_{nn:02d}.csv', f'epsilon_{portion}_{nn}.csv'):
        if (d / name).exists():
            return d / name
    raise FileNotFoundError(f'{session} {kind} {portion} nn={nn}')


def _cols(path, names):
    with open(path, newline='') as f:
        r = csv.reader(f)
        hdr = next(r)
        idx = [hdr.index(n) for n in names]
        rows = [[row[i] if row[i] != '' else 'nan' for i in idx] for row in r]
    if not rows:
        return {n: np.zeros(0) for n in names}
    a = np.array(rows, dtype=np.float64)
    return {n: a[:, k] for k, n in enumerate(names)}


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float('nan')


# ------------------------------------------------------------------------------------------------ trial
@dataclass
class Trial:
    log: Log                       # product input
    truth: Stream                  # scorer only
    info: dict = field(default_factory=dict)   # scorer only


def _frd_point(cfg, name):
    return flu_to_frd([float(cfg[f'{name}_x_m']), float(cfg[f'{name}_y_m']), float(cfg[f'{name}_z_m'])]).tolist()


def load_trial(session, row, optical=True):
    """``row``: a summary row from ``trials`` (or a trial_id string). ``optical``: put the optical pose into the
    product log as 'odom' (default) or keep it scorer-only (the product then sees thrusters, IMU and depth)."""
    if isinstance(row, str):
        row = next(r for p in PORTION.values() for r in _summary(session, p) if r['trial_id'] == row)
    portion = PORTION[int(row['portion_code'])]
    nn = int(row['nn'])
    cfg = configs()[int(row['config_id'])]
    rc = _cols(_stream_file(session, 'RCOUT', portion, nn),
               ['t_src_ns', 't_mono_ns'] + [f'pwm{j}_us' for j in range(1, 7)] + ['cmd_seq', 'driver_failed_channel'])
    im = _cols(_stream_file(session, 'IMU', portion, nn),
               ['t_src_ns', 't_mono_ns', 'wx_radps', 'wy_radps', 'wz_radps', 'ax_mps2', 'ay_mps2', 'az_mps2',
                'roll_rad', 'pitch_rad', 'yaw_rad'])
    pr = _cols(_stream_file(session, 'PRESS', portion, nn), ['t_src_ns', 't_mono_ns', 'pressure_pa', 'depth_m'])
    po = _cols(_stream_file(session, 'POSE', portion, nn),
               ['t_src_ns', 't_mono_ns', 'x_m', 'y_m', 'z_m', 'roll_rad', 'pitch_rad', 'yaw_rad', 'vx_mps', 'vy_mps',
                'vz_mps', 'fix_valid', 'bench_state_code', 'velocity_valid', 'velocity_reference_t_src_ns'])
    streams = {}
    pwm = np.column_stack([rc[f'pwm{j}_us'] for j in range(1, 7)])
    streams['thrusters'] = Stream(rc['t_src_ns'] * NS, dict(a=pwm_to_a(pwm), pwm_us=pwm.astype(np.int32),
                                                           cmd_seq=rc['cmd_seq'], t_rx=rc['t_mono_ns'] * NS))
    ti = im['t_src_ns'] * NS
    rpy_imu = euler_enu_to_ned(np.column_stack([im['roll_rad'], im['pitch_rad'], im['yaw_rad']]))
    rpy_imu[:, 2] = np.unwrap(rpy_imu[:, 2])
    gyro = flu_to_frd(np.column_stack([im['wx_radps'], im['wy_radps'], im['wz_radps']]))
    streams['imu'] = Stream(ti, dict(acc=flu_to_frd(np.column_stack([im['ax_mps2'], im['ay_mps2'], im['az_mps2']])),
                                     gyro=gyro, rpy=rpy_imu, t_rx=im['t_mono_ns'] * NS))
    # depth at the CG: sensor depth + world-up component of the port lever arm (FLU) under the IMU attitude
    tp = pr['t_src_ns'] * NS
    lever_flu = np.array([float(cfg['pressure_x_m']), float(cfg['pressure_y_m']), float(cfg['pressure_z_m'])])
    rpy_enu_at = np.column_stack([np.interp(tp, ti, np.unwrap(im[k])) for k in ('roll_rad', 'pitch_rad', 'yaw_rad')])
    up = (rot_zyx(rpy_enu_at) @ lever_flu)[:, 2]
    streams['depth'] = Stream(tp, dict(z=pr['depth_m'] + up, z_sensor=pr['depth_m'], pressure_pa=pr['pressure_pa'],
                                       t_rx=pr['t_mono_ns'] * NS))
    # optical pose
    tq = po['t_src_ns'] * NS
    ok = (po['fix_valid'] > 0.5) & (po['bench_state_code'] < 0.5)
    pos = enu_to_ned(np.column_stack([po['x_m'], po['y_m'], po['z_m']]))
    rpy = euler_enu_to_ned(np.column_stack([po['roll_rad'], po['pitch_rad'], po['yaw_rad']]))
    rpy[:, 2] = np.unwrap(rpy[:, 2])
    truth = Stream(tq, dict(pos=pos, rpy=rpy, valid=ok, t_rx=po['t_mono_ns'] * NS))
    v_ned = enu_to_ned(np.column_stack([po['vx_mps'], po['vy_mps'], po['vz_mps']]))
    vok = (po['velocity_valid'] > 0.5) & ok
    if optical and ok.sum() >= 2:
        R = rot_zyx(rpy)
        # causal: each row's own estimate (represented 0.2 s earlier), rotated with that row's attitude
        lin_c = np.einsum('nji,nj->ni', R, v_ned)
        lin_c[~vok] = np.nan
        # aligned: the world velocity at its represented epoch, interpolated onto the pose epochs, then into the body
        tref = po['velocity_reference_t_src_ns'][vok] * NS
        if vok.sum() >= 2:
            vw = np.column_stack([np.interp(tq, tref, v_ned[vok, k]) for k in range(3)])
        else:
            vw = np.zeros((len(tq), 3))
        lin = np.einsum('nji,nj->ni', R, vw)
        ang = np.column_stack([np.interp(tq, ti, gyro[:, k]) for k in range(3)])
        streams['odom'] = Stream(tq[ok], dict(pos=pos[ok], rpy=rpy[ok], lin=lin[ok], ang=ang[ok], lin_causal=lin_c[ok],
                                              t_rx=po['t_mono_ns'][ok] * NS))
    t_all = np.concatenate([s.t for s in streams.values() if s.t.size])
    t0, t1 = float(t_all.min()), float(t_all.max())
    streams['marks'] = Stream(np.array([t0, t1]), dict(id=np.array([0, -1])))
    ax = AXIS.get(int(row['axis_code'])) if np.isfinite(_f(row.get('axis_code'))) else None
    seg = dict(id=0, name=portion, trial_id=row['trial_id'], portion=portion, t0=t0, t1=t1, axis=ax)
    for k in META_FIELDS:
        if k in row and row[k] != '' and not (isinstance(row[k], float) and not np.isfinite(row[k])):
            seg[k] = row[k]
    meta = dict(source='owner Epsilon corpus', session=session, trial_id=row['trial_id'], portion=portion,
                config_id=int(row['config_id']), axis=ax, segments=[seg],
                frames=dict(world='NED (from corpus ENU)', body='FRD about the CG (from corpus FLU)'),
                clock='t = t_src (acquisition, logger monotonic s); t_rx = t_mono (receipt)',
                thrusters=dict(order=list(THRUSTERS), neutral_us=NEUTRAL_US, span_us=SPAN_US),
                imu_pos_frd=_frd_point(cfg, 'imu'), pressure_pos_frd=_frd_point(cfg, 'pressure'),
                odom_source='optical POSE (10 Hz) + IMU gyro' if 'odom' in streams else None,
                odom_dropped=int((~ok).sum()), depth='CG depth (port lever arm corrected with IMU attitude)')
    info = dict(row)
    failed = np.flatnonzero(rc['driver_failed_channel'] > 0.5)
    info.update(session=session, portion=portion,
                first_driver_failure_t=float(rc['t_src_ns'][failed[0]] * NS) if failed.size else None)
    return Trial(Log(meta, streams), truth, info)


def shift(log, dt):
    from lab.data.owner_boat import shift as _shift
    return _shift(log, dt)


def concat(logs, gap=5.0, meta=None):
    """Several trial logs as one Log on one clock (trial k starts ``gap`` s after trial k-1's last sample; segment ids
    renumbered). Same as lab.data.owner_boat.concat."""
    from lab.data.owner_boat import concat as _concat
    return _concat(logs, gap=gap, meta=meta)


# ------------------------------------------------------------------------------------------------ vehicle
def edge_table(db, n=41):
    """(cmd, shape): a quadratic that restarts at the deadband edge, sign(a) ((|a| - db) / (1 - db))^2, normalised to
    1 at full command (the Epsilon bollard points follow it: e.g. 300 us -> 2.54 N where a|a| gives 2.81 N)."""
    a = np.concatenate([np.linspace(-1, -db, n), np.linspace(db, 1, n)])
    return a, np.sign(a) * ((np.abs(a) - db) / (1 - db)) ** 2


def spec(config_id=40101, configs_=None, law='prop'):
    """hydroid VehicleSpec (submerged, 6 thrusters) from configs.csv alone: the weighed mass, CAD inertia (diagonal),
    thruster positions/directions (FLU about the CG -> FRD), the config's forward/reverse thrust (5.15/4.14 N),
    deadband (0.1 of the 400 us span) and actuator lag (0.15 s); envelope 0.54 x 0.405 m as the hull box. Not used:
    the config's added-mass, damping, buoyancy and controller entries (an operator's description would not have them
    measured; the card's priors stay rough). ``law``: 'prop' (hydroid's a|a| outside the deadband) or 'edge' (a
    thrust table restarting at the deadband edge, ``edge_table``; only the planar/vertical EE path reads tables)."""
    from hydroid.describe.spec import Thruster, VehicleSpec
    from hydroid.frames import tensor
    c = (configs_ or configs())[int(config_id)]
    g = lambda k: float(c[k])           # noqa: E731
    cg = np.array([g('cg_x_m'), g('cg_y_m'), g('cg_z_m')])
    I_flu = np.diag([g('inertia_xx_kgm2'), g('inertia_yy_kgm2'), g('inertia_zz_kgm2')])
    db = (g('pwm_db_hi_us') - g('pwm_db_lo_us')) / 2 / SPAN_US
    thr = []
    for j, name in enumerate(THRUSTERS, start=1):
        p = np.array([g(f'thr_{j}_x_m'), g(f'thr_{j}_y_m'), g(f'thr_{j}_z_m')]) - cg
        d = np.array([g(f'thr_{j}_dir_x'), g(f'thr_{j}_dir_y'), g(f'thr_{j}_dir_z')])
        thr.append(Thruster(name, flu_to_frd(p), flu_to_frd(d / np.linalg.norm(d)), g('thrust_forward_n'),
                            g('thrust_reverse_n'), db, lag=g('actuator_tau_s'),
                            table=edge_table(db) if law == 'edge' else None))
    return VehicleSpec(f'epsilon_{config_id}', 'submerged', g('mass_kg'), tensor(I_flu), thr,
                       io=dict(thrusters=dict(type='pwm', neutral=NEUTRAL_US, span=SPAN_US)),
                       arena=dict(x=18.0, y=12.0, depth=4.0), cg_urdf=cg, hull_box=(-0.27, 0.27, 0.405),
                       source=f'{CORPUS}/configs.csv config {config_id}')
