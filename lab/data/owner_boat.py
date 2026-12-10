"""Loader for the owner's boat corpus (local only, never committed): ~/field_corpus_real_evaluation/boat
(override with $HYDROID_BOAT_CORPUS). Read its DOMAIN_CONTEXT.md and reference/protocol.md for the conventions.

A trial becomes a ``hydroid.log.Log`` (what the product may see) plus the optical reference (what only the scorer
may see) and the scorer-only trial facts (injected faults, outcome):

    trial = load_trial('boat_20261110', 'boat_20261110_042')
    trial.log      Log: thrusters, odom, imu, gnss, marks          (product input)
    trial.truth    Stream: pos (N,2) NED, yaw (N,) NED, valid      (scorer only; valid=0 rows are interpolated)
    trial.info     dict: derate_fl_1, injected_delay_s, outcome... (scorer only; never give these to a fit)

Frames: the corpus is ENU world / FLU body; everything here is converted once to hydroid's NED world / FRD body
(``enu_to_ned_*``, ``flu_to_frd_planar``). Clock: every stream's ``t`` is its source/acquisition time t_src (s, the
logger monotonic domain); receipt time t_mono is kept as the ``t_rx`` field.

Streams (corpus -> Log):
  PWMA  -> thrusters  a (N,4) in [-1,1] = (pwm-1500)/400, canonical FL, FR, RR, RL; pwm_us (N,4) raw; cmd_seq;
                      interlock
  ODL   -> odom       pos (N,3) NED (z=0); rpy (N,3) (0,0,yaw); lin (N,3) body FRD (ODL velocity is ENU world:
                      rotated into the ODL heading); ang (N,3) (0,0,r). ODL valid=0 rows are dropped (gaps).
                      This is the aged 30 Hz controller estimate, not truth.
  IMU   -> imu        acc (N,3) FRD (z unmeasured: NaN), gyro (N,3) (x, y unmeasured: NaN); at the IMU mount
                      (meta imu_pos_frd, base_link relative)
  GNSS  -> gnss       pos (N,2) NED antenna position, vel (N,2) NED antenna velocity (lever arm meta gnss_pos_frd)
  TRUTH -> trial.truth only
  marks -> one segment per trial (id 0 from the first to the last sample of the trial, -1 after)
Ignored on purpose (derived, COMMON §4 / worker brief): CMD eff_* (nominal wrench), wind_mps, wind_dir_rad,
water_temp_c; and the summaries' reductions (u_ss, tau_s, dead_s, ...).

``spec(config_id)`` builds the product's VehicleSpec for this boat from configs.csv geometry alone (no telemetry).
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from hydroid.log import Log, Stream

CORPUS = Path(os.environ.get('HYDROID_BOAT_CORPUS', '~/field_corpus_real_evaluation/boat')).expanduser()
PORTION = {101: 'weigh', 102: 'bollard', 103: 'yaw', 104: 'surgesway', 105: 'coast', 106: 'delay', 107: 'dock',
           108: 'turns', 109: 'still'}
THRUSTERS = ('FL', 'FR', 'RR', 'RL')        # canonical PWMA columns 1-4 (physical ODROID channels 1, 3, 2, 4)
NEUTRAL_US, SPAN_US = 1500.0, 400.0
AXIS = {1: 'surge', 2: 'sway', 3: 'yaw'}
# summary fields the scorer may use but no fit may see (injected faults and outcomes)
SCORER_ONLY = ('derate_fl_1', 'injected_delay_s', 'outcome_code', 'abort_code', 'startpose_code', 'reversal',
               'dock_objective_code', 'abort_phase_code')
# summary fields the product may see (protocol metadata an operator knows)
META_FIELDS = ('portion_code', 'config_id', 'command_semantics_code', 'arm_code', 'axis_code', 'amp', 'sign',
               'amp_us', 'thr_id', 'nn', 'block_code')


# ------------------------------------------------------------------------------------------------ frames
def enu_to_ned_pos(xy):
    """(..., 2) ENU (east, north) -> NED (north, east). Its own inverse."""
    xy = np.asarray(xy, float)
    return xy[..., ::-1].copy()


def enu_to_ned_yaw(yaw):
    """ENU yaw (CCW from east) -> NED yaw (CW from north). Its own inverse. Keeps an unwrapped series unwrapped."""
    return np.pi / 2 - np.asarray(yaw, float)


def flu_to_frd_planar(v):
    """(..., 3) planar body (surge, sway, yaw rate) FLU -> FRD. Its own inverse."""
    return np.asarray(v, float) * np.array([1.0, -1.0, -1.0])


def world_to_body(vxy, yaw):
    """World planar velocity (..., 2) -> body (surge, sway) in the same handedness (ENU->FLU or NED->FRD)."""
    vxy = np.asarray(vxy, float)
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([c * vxy[..., 0] + s * vxy[..., 1], -s * vxy[..., 0] + c * vxy[..., 1]], axis=-1)


def pwm_to_a(pwm_us):
    return (np.asarray(pwm_us, float) - NEUTRAL_US) / SPAN_US


# ------------------------------------------------------------------------------------------------ tables
def _read(path):
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    return rows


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
    """Vehicle configurations (descriptive geometry/mass, no telemetry): the corpus copy when present, else the copy
    kept in the repo (lab/data/boat_configs.csv; the local corpus was cleaned out 12-06)."""
    p = CORPUS / 'configs.csv'
    if not p.exists():
        p = Path(__file__).with_name('boat_configs.csv')
    return {int(r['config_id']): {k: _num(v) for k, v in r.items()} for r in _read(p)}


@lru_cache(maxsize=None)
def sessions():
    return {r['session_id']: {k: _num(v) if k != 'session_id' else v for k, v in r.items()}
            for r in _read(CORPUS / 'sessions.csv')}


def available():
    return (CORPUS / 'sessions.csv').exists()


@lru_cache(maxsize=None)
def _summary(session, portion):
    p = CORPUS / 'data' / session / f'boat_{portion}.csv'
    if not p.exists():
        return ()
    return tuple({k: _num(v) if k not in ('session_id', 'trial_id') else v for k, v in r.items()} for r in _read(p))


def trials(session, portions=('surgesway', 'yaw', 'turns', 'dock')):
    """Summary rows of a session's trials in the given portions, in trial order (nn)."""
    out = [r for p in portions for r in _summary(session, p)]
    return sorted(out, key=lambda r: r['nn'])


def _stream_file(session, kind, portion, nn):
    d = CORPUS / 'data' / session / kind
    for name in (f'boat_{portion}_{nn:02d}.csv', f'boat_{portion}_{nn}.csv'):
        if (d / name).exists():
            return d / name
    raise FileNotFoundError(f'{session} {kind} {portion} nn={nn}')


def _cols(path, names):
    with open(path, newline='') as f:
        r = csv.reader(f)
        hdr = next(r)
        idx = [hdr.index(n) for n in names]
        rows = [[row[i] for i in idx] for row in r]
    if not rows:
        return {n: np.zeros(0) for n in names}
    a = np.array(rows, dtype=float)
    return {n: a[:, k] for k, n in enumerate(names)}


# ------------------------------------------------------------------------------------------------ trial
@dataclass
class Trial:
    log: Log                       # product input
    truth: Stream                  # scorer only
    info: dict = field(default_factory=dict)   # scorer only


def _amp_us(row):
    if row.get('amp_us') not in (None, '') and np.isfinite(_f(row.get('amp_us'))):
        return float(row['amp_us'])
    if row.get('amp') not in (None, '') and np.isfinite(_f(row.get('amp'))):
        return float(row['amp']) * float(row.get('sign', 1) or 1) * SPAN_US
    return float('nan')


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float('nan')


def load_trial(session, row):
    """``row``: a summary row from ``trials`` (or a trial_id string)."""
    if isinstance(row, str):
        row = next(r for p in PORTION.values() for r in _summary(session, p) if r['trial_id'] == row)
    portion = PORTION[int(row['portion_code'])]
    nn = int(row['nn'])
    ns = 1e-9
    pw = _cols(_stream_file(session, 'PWMA', portion, nn),
               ['t_src_ns', 't_mono_ns', 'pwm1_us', 'pwm2_us', 'pwm3_us', 'pwm4_us', 'cmd_seq', 'interlock_code'])
    od = _cols(_stream_file(session, 'ODL', portion, nn),
               ['t_src_ns', 't_mono_ns', 'x_m', 'y_m', 'qz', 'qw', 'vx_mps', 'vy_mps', 'wz_radps', 'valid'])
    im = _cols(_stream_file(session, 'IMU', portion, nn), ['t_src_ns', 't_mono_ns', 'wz_radps', 'ax_mps2', 'ay_mps2'])
    gn = _cols(_stream_file(session, 'GNSS', portion, nn),
               ['t_src_ns', 't_mono_ns', 'gps_x_m', 'gps_y_m', 'gvx_mps', 'gvy_mps'])
    tr = _cols(_stream_file(session, 'TRUTH', portion, nn), ['t_src_ns', 't_mono_ns', 'x_m', 'y_m', 'yaw_rad', 'valid'])
    cfg = configs()[int(row['config_id'])]
    streams = {}
    pwm = np.column_stack([pw[f'pwm{j}_us'] for j in range(1, 5)])
    streams['thrusters'] = Stream(pw['t_src_ns'] * ns, dict(a=pwm_to_a(pwm), pwm_us=pwm.astype(np.int32),
                                                           cmd_seq=pw['cmd_seq'], interlock=pw['interlock_code'],
                                                           t_rx=pw['t_mono_ns'] * ns))
    ok = od['valid'] > 0.5
    yaw_enu = 2.0 * np.arctan2(od['qz'], od['qw'])[ok]
    v_flu = world_to_body(np.column_stack([od['vx_mps'], od['vy_mps']])[ok], yaw_enu)
    nu = flu_to_frd_planar(np.column_stack([v_flu, od['wz_radps'][ok]]))
    n = int(ok.sum())
    z = np.zeros(n)
    psi = np.unwrap(enu_to_ned_yaw(yaw_enu))
    streams['odom'] = Stream(od['t_src_ns'][ok] * ns, dict(
        pos=np.column_stack([enu_to_ned_pos(np.column_stack([od['x_m'], od['y_m']])[ok]), z]),
        rpy=np.column_stack([z, z, psi]), lin=np.column_stack([nu[:, 0], nu[:, 1], z]),
        ang=np.column_stack([z, z, nu[:, 2]]), t_rx=od['t_mono_ns'][ok] * ns))
    nan = np.full(len(im['t_src_ns']), np.nan)
    streams['imu'] = Stream(im['t_src_ns'] * ns, dict(acc=np.column_stack([im['ax_mps2'], -im['ay_mps2'], nan]),
                                                      gyro=np.column_stack([nan, nan, -im['wz_radps']]),
                                                      t_rx=im['t_mono_ns'] * ns))
    streams['gnss'] = Stream(gn['t_src_ns'] * ns, dict(
        pos=enu_to_ned_pos(np.column_stack([gn['gps_x_m'], gn['gps_y_m']])),
        vel=enu_to_ned_pos(np.column_stack([gn['gvx_mps'], gn['gvy_mps']])), t_rx=gn['t_mono_ns'] * ns))
    t_all = np.concatenate([s.t for s in streams.values() if s.t.size])
    t0, t1 = float(t_all.min()), float(t_all.max())
    streams['marks'] = Stream(np.array([t0, t1]), dict(id=np.array([0, -1])))
    seg = dict(id=0, name=portion, trial_id=row['trial_id'], portion=portion, t0=t0, t1=t1,
               axis=AXIS.get(int(row['axis_code'])) if np.isfinite(_f(row.get('axis_code'))) else None,
               amp_us=_amp_us(row))
    for k in META_FIELDS:
        if k in row and row[k] != '' and not (isinstance(row[k], float) and not np.isfinite(row[k])):
            seg[k] = row[k]
    meta = dict(source='owner boat corpus', session=session, trial_id=row['trial_id'], portion=portion,
                config_id=int(row['config_id']), command_semantics_code=int(row['command_semantics_code']),
                arm_code=int(row['arm_code']), axis=seg['axis'], amp_us=seg['amp_us'], segments=[seg],
                frames=dict(world='NED (from corpus ENU)', body='FRD (from corpus FLU)'),
                clock='t = t_src (acquisition, logger monotonic s); t_rx = t_mono (receipt)',
                thrusters=dict(order=list(THRUSTERS), neutral_us=NEUTRAL_US, span_us=SPAN_US),
                imu_pos_frd=_frd_point(cfg, 'imu'), gnss_pos_frd=_frd_point(cfg, 'gnss'),
                odom_dropped_invalid=int((~ok).sum()), odom_reference='base_link')
    yt = enu_to_ned_yaw(tr['yaw_rad'])          # TRUTH yaw is unwrapped within a trial; stays unwrapped
    truth = Stream(tr['t_src_ns'] * ns, dict(pos=enu_to_ned_pos(np.column_stack([tr['x_m'], tr['y_m']])), yaw=yt,
                                             valid=tr['valid'] > 0.5, t_rx=tr['t_mono_ns'] * ns))
    info = {k: row.get(k) for k in SCORER_ONLY if k in row}
    info.update(session=session, trial_id=row['trial_id'], portion=portion,
                t_start=_f(row.get('t_start_mono_ns')) * ns, t_end=_f(row.get('t_end_mono_ns')) * ns)
    return Trial(Log(meta, streams), truth, info)


def _frd_point(cfg, name):
    return [float(cfg[f'{name}_x_m']), -float(cfg[f'{name}_y_m']), -float(cfg[f'{name}_z_m'])]


def shift(log, dt):
    """The same log with every stream's clock (t, t_rx, segment times) moved by ``dt`` s."""
    out = Log(dict(log.meta), {})
    for n, s in log.streams.items():
        d = dict(s.data)
        if 't_rx' in d:
            d['t_rx'] = d['t_rx'] + dt
        out.streams[n] = Stream(s.t + dt, d)
    out.meta['segments'] = [dict(g, t0=g['t0'] + dt, t1=g['t1'] + dt) for g in log.meta.get('segments', [])]
    return out


def concat(logs, gap=5.0, meta=None):
    """Several trial logs as one Log on one clock: trial k starts ``gap`` s after trial k-1's last sample (a gap the
    dataset builder masks out, since odometry is silent). Segment ids are renumbered (hydroid.log.merge)."""
    from hydroid.log import merge
    out, t_next = [], 0.0
    for g in logs:
        t0, t1 = g.meta['segments'][0]['t0'], g.meta['segments'][0]['t1']
        s = shift(g, t_next - t0)
        out.append(s)
        t_next += (t1 - t0) + gap
    m = merge(out, meta)
    m.meta.pop('trial_id', None)
    return m


# ------------------------------------------------------------------------------------------------ vehicle
def spec(config_id=10101, configs_=None):
    """hydroid VehicleSpec for the boat from configs.csv geometry only: 4 T200 in a 45 deg X (canonical FL, FR, RR,
    RL), positions and thrust yaw from thr_k_*, mass/CG/inertia from the config row. Thrust gains: the product's
    T200 datasheet at 16 V (4S) -- consistent with the protocol's normalized-wrench limits (129.68 N surge/sway =
    sqrt(2)(kf+kr), 79.04 N m yaw); deadband 1484-1516 us = 0.04. ``config_id`` may be a list: the mean of those
    configs (one spec for a fit pooled over sessions with slightly different ballast)."""
    from hydroid.actuate.thruster import KGF, T200
    from hydroid.describe.spec import Thruster, VehicleSpec
    from hydroid.frames import tensor
    tab = configs_ or configs()
    ids = list(config_id) if isinstance(config_id, (list, tuple)) else [config_id]
    rows = [tab[int(i)] for i in ids]
    g = lambda k: float(np.mean([float(r[k]) for r in rows]))
    cg_flu = np.array([g('cg_x_m'), g('cg_y_m'), g('cg_z_m')])
    I_flu = np.array([[g('inertia_xx_kgm2'), g('inertia_xy_kgm2'), g('inertia_xz_kgm2')],
                      [g('inertia_xy_kgm2'), g('inertia_yy_kgm2'), g('inertia_yz_kgm2')],
                      [g('inertia_xz_kgm2'), g('inertia_yz_kgm2'), g('inertia_zz_kgm2')]])
    kf, kr = (x * KGF for x in T200[16])
    db = (g('pwm_db_hi_us') - g('pwm_db_lo_us')) / 2 / SPAN_US
    thr = []
    for j, name in enumerate(THRUSTERS, start=1):
        p_flu = np.array([g(f'thr_{j}_x_m'), g(f'thr_{j}_y_m'), g(f'thr_{j}_z_m')]) - cg_flu
        yaw = g(f'thr_{j}_yaw_rad')
        d_flu = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        flip = np.array([1.0, -1.0, -1.0])
        thr.append(Thruster(name, flip * p_flu, flip * d_flu, kf, kr, db))
    sp = VehicleSpec(f'owner_boat_{"_".join(str(i) for i in ids)}', 'surface', g('mass_kg'), tensor(I_flu), thr,
                     io=dict(thrusters=dict(type='pwm', neutral=NEUTRAL_US, span=SPAN_US)),
                     cg_urdf=cg_flu, source=f'{CORPUS}/configs.csv config {ids}')
    return sp
