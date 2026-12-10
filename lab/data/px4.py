"""PX4 public flight-log corpus, boats and UUVs (review.px4.io; licence CC-BY per flight_review PR #302, Jan 2025).

Selection (docs/knowledge/lit/DATASETS_2026-12-07.md §2.4): dbinfo.json rows with mav_type "Surface Vessel, Boat,
Ship" or "Submarine" (or autostart 60000-60999), sys_hw not *SITL*; files whose own info says SITL (ver_hw) are
dropped again at extraction; byte-identical files and repeated (vehicle, start time) pairs are deduplicated.
Platform = the vehicle (sys_uuid from the file, else dbinfo vehicle_uuid); different logs of one vehicle are one
platform (the catalog splits by platform, never by log).

Extraction (``extract``: runs where the .ulg files are, e.g. the rented box; reads only, never executes) writes one
hydroid Log npz per log plus a JSON sidecar to <root>/derived/:
  odom      vehicle_local_position (EKF2: pos NED, world velocity -> body with the attitude) + vehicle_attitude q
            + vehicle_angular_velocity; meta truth = 'onboard EKF (GNSS/baro/IMU fusion): not external truth'
  thrusters actuator_motors.control (normalised: [-1, 1] reversible, [0, 1] otherwise; NaN = stopped), else the
            actuator_outputs PWM mapped with (pwm - 1500) / 400 (UUV) or (pwm - PWM_MIN)/(PWM_MAX-PWM_MIN) (boat);
            meta['thrusters_from'] says which
  servos    actuator_servos.control (normalised [-1, 1]; a rudder or steering servo: NOT radians, mapping unknown)
  pwm       actuator_outputs.output (us) for the first noutputs channels
  body      vehicle_thrust_setpoint + vehicle_torque_setpoint as X Y Z K M N (normalised; the controller's demand)
  imu       sensor_combined gyro_rad, accelerometer_m_s2 (FRD)
  gps       vehicle_gps_position lat, lon (deg), alt (m), eph (m), vel_ned (m/s) when logged
  battery   battery_status voltage_v
  status    vehicle_status nav_state, arming_state (2 = armed)
Geometry (``spec``): control-allocation parameters when set (CA_ROTORi_P*, A*, CT for 6-DOF / multirotor-type
frames); differential-rover boats get two thrusters at +-RD_WHEEL_TRACK/2 (ASSUMED stand-in for the hull); masses
and inertias are ASSUMED by class, recorded in spec.prior['assumed'].
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from hydroid.log import Log, Stream

from . import extspec as X

ROOT = Path(os.environ.get('HYDROID_EXT', '/data/hydroid/ext')) / 'px4'
TOPICS = {'vehicle_local_position', 'vehicle_attitude', 'vehicle_angular_velocity', 'actuator_motors',
          'actuator_servos', 'actuator_outputs', 'actuator_controls_0', 'vehicle_thrust_setpoint',
          'vehicle_torque_setpoint', 'sensor_combined', 'vehicle_gps_position', 'sensor_gps', 'battery_status',
          'vehicle_status'}
PARAM_PREFIX = ('SYS_AUTOSTART', 'MAV_TYPE', 'CA_', 'PWM_MAIN', 'PWM_AUX', 'RD_', 'RA_', 'GND_', 'UUV_', 'BAT',
                'SENS_BOARD', 'EKF2_GPS_POS', 'EKF2_IMU_POS', 'IMU_', 'SYS_HITL', 'SIM_')
CA_AIRFRAME = {0: 'multirotor', 1: 'fixed_wing', 5: 'rover_ackermann', 6: 'rover_differential', 7: 'motors_6dof',
               9: 'custom', 13: 'rover_mecanum'}


# ============================================================================================= extraction (box side)
def _t(a):
    return np.asarray(a['timestamp'], float) * 1e-6


def _sitl(info, params):
    hw = str(info.get('ver_hw', ''))
    return 'SITL' in hw.upper() or bool(params.get('SYS_HITL', 0)) or str(info.get('sys_os_name', '')).lower() in (
        'linux',) and 'SITL' in hw.upper()


def to_log(u, row=None):
    """hydroid Log from a parsed ULog (lab.data.ulog.ULog) and its dbinfo manifest row (dict)."""
    row = dict(row or {})
    S, notes = {}, []
    lp, att, av = u.get('vehicle_local_position'), u.get('vehicle_attitude'), u.get('vehicle_angular_velocity')
    if lp is not None and att is not None and len(lp) > 10 and len(att) > 10:
        t = _t(lp)
        ta = _t(att)
        rpy_a = X.quat_wxyz_to_rpy(att['q'])
        rpy = X.interp_angles(t, ta, rpy_a)
        pos = np.column_stack([lp['x'], lp['y'], lp['z']]).astype(float)
        vw = np.column_stack([lp['vx'], lp['vy'], lp['vz']]).astype(float)
        lin = X.world_to_body(rpy, vw)
        if av is not None and len(av) > 10:
            w = np.asarray(av['xyz'], float)
            ang = np.column_stack([np.interp(t, _t(av), w[:, j]) for j in range(3)])
        else:
            ang = X.pose_twist(t, pos, rpy)[1]
        valid = np.asarray(lp['xy_valid'], float) if 'xy_valid' in lp.dtype.names else np.ones(len(t))
        S['odom'] = Stream(t, {'pos': pos, 'rpy': rpy, 'lin': lin, 'ang': ang, 'xy_valid': valid})
    mo = u.get('actuator_motors')
    ao = u.get('actuator_outputs')
    nout = 0
    if ao is not None and len(ao):
        nout = int(np.max(ao['noutputs']))
        if nout > 0:
            S['pwm'] = Stream(_t(ao), {'us': np.asarray(ao['output'], float)[:, :nout]})
    p = u.params
    cls = row.get('cls', '')
    if mo is not None and len(mo):
        c = np.asarray(mo['control'], float)
        used = np.where(np.isfinite(c).any(0) & (np.nan_to_num(np.abs(c)).max(0) > 0))[0]
        if used.size:
            S['thrusters'] = Stream(_t(mo), {'a': c[:, :used.max() + 1]})
            row['thrusters_from'] = 'actuator_motors.control'
            row['reversible_flags'] = int(np.max(mo['reversible_flags'])) if 'reversible_flags' in mo.dtype.names else None
    elif 'pwm' in S:
        us = S['pwm']['us']
        if cls.startswith('uuv'):
            a = (us - 1500.0) / 400.0
            row['thrusters_from'] = 'actuator_outputs (pwm-1500)/400 (UUV reversible ESC assumed)'
        else:
            lo, hi = float(p.get('PWM_MAIN_MIN', 1000)), float(p.get('PWM_MAIN_MAX', 2000))
            a = (us - lo) / max(hi - lo, 1.0)
            row['thrusters_from'] = f'actuator_outputs (pwm-{lo:g})/({hi:g}-{lo:g}) (one-way ESC assumed)'
        a[(us <= 0) | (us > 2500)] = np.nan
        S['thrusters'] = Stream(S['pwm'].t, {'a': np.clip(a, -1.2, 1.2)})
    sv = u.get('actuator_servos')
    if sv is not None and len(sv):
        c = np.asarray(sv['control'], float)
        used = np.where(np.isfinite(c).any(0))[0]
        if used.size:
            S['servos'] = Stream(_t(sv), {'cmd': c[:, :used.max() + 1]})
    ac = u.get('actuator_controls_0')
    if ac is not None and len(ac):
        S['controls'] = Stream(_t(ac), {'c': np.asarray(ac['control'], float)})
    ts, tq = u.get('vehicle_thrust_setpoint'), u.get('vehicle_torque_setpoint')
    if ts is not None and tq is not None and len(ts) > 2 and len(tq) > 2:
        tt = _t(ts)
        tqi = np.column_stack([np.interp(tt, _t(tq), np.asarray(tq['xyz'], float)[:, j]) for j in range(3)])
        S['body'] = Stream(tt, {'e': np.column_stack([np.asarray(ts['xyz'], float), tqi])})
    sc = u.get('sensor_combined')
    if sc is not None and len(sc):
        S['imu'] = Stream(_t(sc), {'gyro': np.asarray(sc['gyro_rad'], float),
                                   'acc': np.asarray(sc['accelerometer_m_s2'], float)})
    g = u.get('vehicle_gps_position')
    if g is None or not len(g):
        g = u.get('sensor_gps')
    if g is not None and len(g):
        nm = g.dtype.names
        if 'latitude_deg' in nm:
            lat, lon, alt = g['latitude_deg'], g['longitude_deg'], g['altitude_msl_m']
        else:
            lat, lon, alt = g['lat'] * 1e-7, g['lon'] * 1e-7, g['alt'] * 1e-3
        d = {'lat': np.asarray(lat, float), 'lon': np.asarray(lon, float), 'alt': np.asarray(alt, float)}
        if 'eph' in nm:
            d['eph'] = np.asarray(g['eph'], float)
        if 'vel_n_m_s' in nm:
            d['vel_ned'] = np.column_stack([g['vel_n_m_s'], g['vel_e_m_s'], g['vel_d_m_s']]).astype(float)
        if 'time_utc_usec' in nm:
            d['utc_s'] = np.asarray(g['time_utc_usec'], float) * 1e-6
        S['gps'] = Stream(_t(g), d)
    b = u.get('battery_status')
    if b is not None and len(b):
        S['battery'] = Stream(_t(b), {'v': np.asarray(b['voltage_v'], float)})
    st = u.get('vehicle_status')
    if st is not None and len(st):
        S['status'] = Stream(_t(st), {'nav_state': np.asarray(st['nav_state'], float),
                                      'arming_state': np.asarray(st['arming_state'], float)})
    info = {k: (v if isinstance(v, (str, int, float)) else str(v)) for k, v in u.info.items()
            if k.startswith(('ver_', 'sys_', 'time_ref'))}
    params = {k: v for k, v in u.params.items() if k.startswith(PARAM_PREFIX)}
    utc0 = None
    if 'gps' in S and 'utc_s' in S['gps'].data:
        ok = S['gps']['utc_s'] > 1e9
        utc0 = float(S['gps']['utc_s'][ok][0] - S['gps'].t[ok][0]) if ok.any() else None
    armed_s = 0.0
    if 'status' in S:
        tt, arm = S['status'].t, S['status']['arming_state'] == 2
        if len(tt) > 1:
            armed_s = float(np.sum(np.diff(tt)[arm[:-1]]))
    meta = dict(dataset='px4_public', run=row.get('log_id', ''), source=row.get('url', ''),
                licence='CC-BY (PX4 Flight Review public logs, PR #302)', vehicle_key=str(info.get('sys_uuid') or
                row.get('vehicle_uuid', '')), cls=cls, info=info, params=params, manifest=row,
                sitl=_sitl(u.info, u.params), utc_offset_s=utc0, armed_s=armed_s, dropouts_ms=u.dropouts_ms,
                truncated=u.truncated, truth='onboard EKF (GNSS/baro/IMU fusion): not external truth',
                frames=dict(body='FRD', world='NED (EKF local origin)'), notes=notes)
    return tidy(Log(meta, S))


def tidy(log):
    """Local clean-up (idempotent; also applied to boxes' earlier extractions in load()): every stream sorted by time
    with repeated stamps dropped; thrusters.a NaN (PX4: motor stopped / output disabled) -> 0; trailing motor columns
    that are idle (|a| < 0.02 in >= 99.5 % of samples) dropped; padded with idle columns up to CA_ROTOR_COUNT when the
    allocation geometry is used by spec()."""
    notes = log.meta.setdefault('notes', [])
    for n, st in list(log.streams.items()):
        if st.t.size > 1 and np.any(np.diff(st.t) <= 0):
            o = np.argsort(st.t, kind='stable')
            t = st.t[o]
            k = np.r_[True, np.diff(t) > 0]
            log.streams[n] = Stream(t[k], {f: np.asarray(v)[o][k] for f, v in st.data.items()})
            notes.append(f'{n}: sorted by time, {int((~k).sum())} repeated stamps dropped')
    if 'thrusters' in log.streams and log['thrusters'].t.size:
        th = log['thrusters']
        a = np.asarray(th['a'], float)
        nan = ~np.isfinite(a)
        if nan.any():
            a = np.where(nan, 0.0, a)
            notes.append(f'thrusters.a: {nan.mean():.1%} NaN (stopped / disabled) set to 0')
        idle = np.mean(np.abs(a) < 0.02, axis=0) >= 0.995
        keep = a.shape[1]
        while keep > 1 and idle[keep - 1]:
            keep -= 1
        p = log.meta.get('params', {})
        nrot = int(p.get('CA_ROTOR_COUNT', 0) or 0)
        if nrot and int(p.get('CA_AIRFRAME', -1)) in (0, 7, 9):
            keep = max(keep, nrot)
        if keep < a.shape[1]:
            notes.append(f'thrusters.a: idle trailing columns {keep}..{a.shape[1] - 1} dropped')
            a = a[:, :keep]
        elif keep > a.shape[1]:
            notes.append(f'thrusters.a: padded with idle columns to CA_ROTOR_COUNT = {keep}')
            a = np.column_stack([a, np.zeros((len(a), keep - a.shape[1]))])
        log.streams['thrusters'] = Stream(th.t, {**{k: v for k, v in th.data.items() if k != 'a'}, 'a': a})
    return log


def extract(raw_dir, out_dir, manifest, jobs=8):
    """Parse every <raw_dir>/<log_id>.ulg listed in ``manifest`` (dbinfo TSV) into <out_dir>/<log_id>.npz."""
    import csv
    from concurrent.futures import ProcessPoolExecutor
    rows = {r['log_id']: r for r in csv.DictReader(open(manifest), delimiter='\t')}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [(str(Path(raw_dir) / f'{k}.ulg'), str(out_dir), r) for k, r in rows.items()
            if (Path(raw_dir) / f'{k}.ulg').exists() and not (out_dir / f'{k}.json').exists()]
    with ProcessPoolExecutor(jobs) as ex:
        for msg in ex.map(_extract_one, todo, chunksize=1):
            print(msg, flush=True)


def _extract_one(args):
    path, out_dir, row = args
    from . import ulog
    k = row['log_id']
    try:
        h = hashlib.sha256(open(path, 'rb').read()).hexdigest()
        u = ulog.read(path, topics=TOPICS)
        log = to_log(u, row)
        log.meta['sha256'] = h
        dur = log.span()
        side = dict(log_id=k, sha256=h, sitl=log.meta['sitl'], vehicle_key=log.meta['vehicle_key'],
                    cls=row.get('cls'), streams={n: int(s.t.size) for n, s in log.streams.items()},
                    span_s=float(dur[1] - dur[0]), armed_s=log.meta['armed_s'], utc0=log.meta['utc_offset_s'],
                    ver_hw=log.meta['info'].get('ver_hw'), autostart=log.meta['params'].get('SYS_AUTOSTART'),
                    ca_airframe=log.meta['params'].get('CA_AIRFRAME'), thrusters_from=row.get('thrusters_from'))
        if 'odom' in log and 'thrusters' in log and not log.meta['sitl']:
            log.save(Path(out_dir) / f'{k}.npz')
            side['saved'] = True
        else:
            side['saved'] = False
        json.dump(side, open(Path(out_dir) / f'{k}.json', 'w'))
        return f'ok {k} {side["span_s"]:.0f}s saved={side["saved"]}'
    except Exception as e:                                  # untrusted files: record and continue
        json.dump(dict(log_id=k, error=repr(e)[:300], saved=False), open(Path(out_dir) / f'{k}.json', 'w'))
        return f'ERR {k} {e!r}'[:200]


# ============================================================================================= local side
def index(root=None):
    """[(log_id, sidecar dict)] of saved, non-SITL, deduplicated logs (byte hash, then vehicle + UTC start)."""
    d = Path(root or ROOT) / 'derived'
    seen_h, seen_v, out = set(), set(), []
    for j in sorted(d.glob('*.json')):
        s = json.load(open(j))
        if not s.get('saved') or s.get('sitl'):
            continue
        if s['sha256'] in seen_h:
            continue
        vk = (s['vehicle_key'], round(s['utc0']) if s.get('utc0') else None, round(s['span_s']))
        if vk[1] is not None and vk in seen_v:
            continue
        seen_h.add(s['sha256'])
        seen_v.add(vk)
        out.append((s['log_id'], s))
    return out


def sessions(root=None, min_armed_s=60.0):
    """Catalog session ids (log ids) with at least min_armed_s armed (or, when no status, the span) and a plausible
    thruster mapping: logs whose tidied thrusters.a is beyond +-1.05 in > 1 % of samples are dropped (a PWM channel
    mapped with the wrong ESC range or a non-motor output; listed in derived/_usable.json 'dropped')."""
    d = Path(root or ROOT) / 'derived'
    ids = [k for k, s in index(root) if max(s.get('armed_s') or 0.0, 0.0 if s.get('armed_s') else s['span_s'])
           >= min_armed_s]
    cache = d / '_usable.json'
    if cache.exists():
        c = json.load(open(cache))
        if c.get('ids') == ids:
            return c['usable']
    usable, dropped = [], {}
    for k in ids:
        a = load(k, root)['thrusters']['a']
        bad = float(np.mean(np.abs(a) > 1.05))
        if bad > 0.01:
            dropped[k] = f'thrusters.a beyond +-1.05 in {bad:.1%} of samples'
        else:
            usable.append(k)
    try:
        json.dump(dict(ids=ids, usable=usable, dropped=dropped), open(cache, 'w'), indent=1)
    except OSError:
        pass
    return usable


def load(log_id, root=None):
    return tidy(Log.load(Path(root or ROOT) / 'derived' / f'{log_id}.npz'))


def platform_of(log_id, root=None):
    s = json.load(open(Path(root or ROOT) / 'derived' / f'{log_id}.json'))
    return 'px4:' + str(s.get('vehicle_key'))


def platform(log_or_side):
    m = log_or_side.meta if hasattr(log_or_side, 'meta') else log_or_side
    return 'px4:' + str(m.get('vehicle_key'))


def spec(log):
    """VehicleSpec from the log's parameters (see module doc); assumed values listed in spec.prior['assumed']."""
    p, m = log.meta.get('params', {}), log.meta
    cls = str(m.get('cls', ''))
    sub = cls.startswith('uuv')
    n_used = log['thrusters']['a'].shape[1] if 'thrusters' in log else 0
    ca = int(p.get('CA_AIRFRAME', -1))
    assumed, th = {}, []
    nrot = int(p.get('CA_ROTOR_COUNT', 0))
    if nrot and ca in (0, 7, 9):
        for i in range(nrot):           # tidy() pads thrusters.a to CA_ROTOR_COUNT columns
            g = lambda k, d=0.0: float(p.get(f'CA_ROTOR{i}_{k}', d))
            pos = [g('PX'), g('PY'), g('PZ')]
            ax = np.array([g('AX'), g('AY'), g('AZ', -1.0)])
            if np.linalg.norm(ax) < 1e-6:
                ax = np.array([0, 0, -1.0])
            ct = g('CT', 6.5)
            th.append(X.thruster(f'R{i}', pos, ax, ct, ct))
        assumed['thrust'] = 'ASSUMED: kf = kr = CA_ROTORi_CT (the owner-set allocation coefficient, N at full)'
        for j in range(nrot, n_used):
            th.append(X.thruster(f'M{j}', [-0.4, 0.0, 0.1], [1, 0, 0], 20.0, 15.0))
        if n_used > nrot:
            assumed['extra_motors'] = (f'ASSUMED: motor columns {nrot}..{n_used - 1} beyond CA_ROTOR_COUNT as stern '
                                       'thrusters (placeholder only)')
    else:
        track = float(p.get('RD_WHEEL_TRACK', p.get('GND_WHEEL_BASE', 0.5)) or 0.5)
        n = max(n_used, 1)
        if n == 1:
            th = [X.thruster('main', [-0.4, 0.0, 0.1], [1, 0, 0], 20.0, 15.0)]
            assumed['layout'] = ('ASSUMED: one stern thruster on the centreline (steering by a servo / rudder: '
                                 'servos stream, geometry unknown), thrust 20 N fwd / 15 N rev')
        elif n == 2:
            th = [X.thruster('left', [-0.4, -track / 2, 0.1], [1, 0, 0], 20.0, 15.0),
                  X.thruster('right', [-0.4, track / 2, 0.1], [1, 0, 0], 20.0, 15.0)]
            assumed['layout'] = (f'ASSUMED: differential pair at y = +-{track / 2:.2f} m (RD_WHEEL_TRACK or 0.5 m '
                                 'default), 0.4 m aft of the CG, thrust 20 N fwd / 15 N rev (T200-class guess)')
        else:
            th = [X.thruster(f'M{j}', [-0.4, 0.0, 0.1], [1, 0, 0], 20.0, 15.0) for j in range(n)]
            assumed['layout'] = (f'ASSUMED: unknown layout of {n} motors (CA_AIRFRAME {ca}); every motor as a stern '
                                 'thruster (placeholder only: the geometry is not usable)')
    if sub:
        mass, I = 11.5, X.box_inertia(11.5, 0.46, 0.58, 0.25)
        assumed['mass'] = 'ASSUMED: 11.5 kg, BlueROV2-class box inertia (no mass parameter in PX4 UUV logs)'
    else:
        mass, I = 15.0, X.box_inertia(15.0, 1.2, 0.6, 0.3)
        assumed['mass'] = 'ASSUMED: 15 kg, 1.2 x 0.6 x 0.3 m box inertia (no mass parameter in PX4 boat logs)'
    if 'servos' in log:
        assumed['servos'] = 'servo channels logged (rudder/steering?): normalised commands, geometry unknown'
    return X.make_spec(f'px4_{m.get("vehicle_key", "")[-8:]}', 'submerged' if sub else 'surface', mass, I, th,
                       source=f'PX4 params of {m.get("run")}', assumed=assumed,
                       extra=dict(ca_airframe=CA_AIRFRAME.get(ca, ca), autostart=p.get('SYS_AUTOSTART')))


if __name__ == '__main__':
    import sys
    if sys.argv[1] == 'extract':
        extract(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 8)
