"""DFKI DeepLeng torpedo AUV, Eurex-LUNa under-ice trials in Lake Torneträsk / Abisko, March 2022 (Wehbe, Hildebrandt,
Creutz, Wirtz): Zenodo 7035132 (Lawnmower Vectoring, 30 min), 7035119 (Lawnmower Waypoints, 37 min), 7035064
(Rectangle Waypoints, 20 min); all CC BY 4.0 (Zenodo API, 2026-12-07). Paper: Hildebrandt et al., "Under-Ice Field
tests with an AUV in Abisko/Torneträsk", OCEANS 2022, doi 10.1109/OCEANS47191.2022.9977094.

Vehicle (DFKI DeepLeng system sheet; scout notes): 3 m x 0.28 m torpedo, ~130 kg; Kraken hubless main thruster on a
pan-tilt unit driven by two linear actuators; two Blue Robotics T200 lateral (sway) thrusters fore and aft; KVH 1750
FOG IMU, Nortek DVL 500 kHz, USBL (2-D), Valeport CTD.

Files are Rock pocolog logs exported to msgpack ({port: [samples], port.meta: {timestamps}}). ``extract`` (box side,
our own decoder lab.data.msgpack_lite) keeps per record:
  imu      sensor_kvh_1750.calibrated_sensors  acc, gyro (IMU frame: 180 deg about z from body; rotated in load)
  dvl      sensor_dvl_nortek.velocity_samples  DVL-frame velocity (45 deg about z from body; rotated in load);
           ground_distance (altitude)
  usbl     sensor_usbl.position_samples        x, y (2-D only, ~1 Hz, 0.1 m steps)
  ctd      sensor_ctd.pressure_samples (Pa), depth_samples (z up)
  main     act_thruster_main.joint_out speed (~10 Hz) and status_out target/actual velocity (~1 Hz)
  sway     act_thruster_sway_{front,rear}.status_out speed, current, duty_cycle (~65 Hz)
  vector   act_joint_dispatcher.vector_angle_command (pitch, yaw) = (tilt, pan) rad; 7035132 only
  linact   act_vectoring_input.cmd_out right, left linear-actuator commands (m; 7035132 only)
  pose     pose_estimator.pose_samples position, orientation (DFKI's own DVL/IMU/USBL fusion; 7035119/7035064)
Log (``load``): odom from the pose estimator (FLU/NWU -> FRD/NED), or for 7035132 a dead-reckoned stand-in (FOG yaw
integrated from the start heading 0, DVL velocity, CTD depth) flagged in meta; thrusters a = speed / its full-scale
reference (ASSUMED, see SPEED_REF); steer a = commanded (tilt, pan) when logged. No external truth (USBL is 2-D).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from hydroid.log import Log, Stream

from . import extspec as X

ROOT = Path(os.environ.get('HYDROID_EXT', '/data/hydroid/ext')) / 'dfki_deepleng_abisko'
RECORDS = {'7035064': 'rectangle_waypoints', '7035119': 'lawnmower_waypoints', '7035132': 'lawnmower_vectoring'}
FLU = np.array([1.0, -1.0, -1.0])
MAIN_SIGN = np.array([-1.0, 1.0, 1.0])     # main: negative logged speed pushes forward (DVL surge corr -0.40)
# Sensor -> body transforms from each record's config.yml (Rock frames, applied before FLU -> FRD):
IMU_ROT = np.array([-1.0, -1.0, 1.0])      # imu -> body: 180 deg about z (quat im (0, 0, 1), re 0). Checked on 7035064:
#                                            acc x/y vs g*sin(pitch)/-g*sin(roll) corr +0.998/+0.99 with it, gyro-
#                                            integrated roll/pitch change vs pose corr +0.999/+0.973 (all negative without)
DVL_YAW = np.pi / 4                        # dvl -> body: +45 deg about z (quat im (0, 0, 0.382683), re 0.92388).
#                                            Checked on 7035064: rotated DVL surge 0.38 vs pose-derived 0.37 m/s, corr
#                                            0.92; sway ~0 (unrotated, surge ~= sway ~= 0.33)


def _dvl_to_body(v):
    c, s = np.cos(DVL_YAW), np.sin(DVL_YAW)
    return np.column_stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1], v[:, 2]])


def _us(s):
    return float(s['time']['microseconds']) * 1e-6


def _vec(s, k):
    return list(s[k]['data'])


def _pick(port):
    if port.endswith('calibrated_sensors'):
        return lambda s: [_us(s)] + _vec(s, 'acc') + _vec(s, 'gyro')
    if port.endswith('velocity_samples'):
        return lambda s: [_us(s)] + _vec(s, 'velocity')
    if port.endswith(('ground_distance', 'depth_samples')):
        return lambda s: [_us(s), s['position']['data'][2]]
    if port.endswith('position_samples'):
        return lambda s: [_us(s)] + _vec(s, 'position')[:2]
    if port.endswith('pressure_samples'):
        return lambda s: [_us(s), s['pascal']]
    if port == 'act_thruster_main.joint_out':
        return lambda s: [_us(s), s['elements'][0]['speed']]
    if port == 'act_thruster_main.status_out':
        return lambda s: [s['target_velocity'], s['actual_velocity'], s['voltage_motor']]
    if port.startswith('act_thruster_sway') and port.endswith('status_out'):
        return lambda s: [_us(s), s['speed'], s['current'], s['duty_cycle']]
    if port in ('act_joint_dispatcher.vector_angle_command', 'act_vectoring_input.cmd_out'):
        return lambda s: [e['position'] for e in s['elements'][:2]]
    if port == 'pose_estimator.pose_samples':
        return lambda s: ([_us(s)] + _vec(s, 'position') + [s['orientation']['re']] + list(s['orientation']['im'])
                          + _vec(s, 'velocity') + _vec(s, 'angular_velocity'))
    return None


FILES = {'imu.msg': ['sensor_kvh_1750.calibrated_sensors'],
         'dvl.msg': ['sensor_dvl_nortek.velocity_samples', 'sensor_dvl_nortek.ground_distance'],
         'usbl.msg': ['sensor_usbl.position_samples'],
         'ctd.msg': ['sensor_ctd.pressure_samples', 'sensor_ctd.depth_samples'],
         'actuators_output.msg': ['act_thruster_main.joint_out', 'act_thruster_main.status_out',
                                  'act_thruster_sway_front.status_out', 'act_thruster_sway_rear.status_out'],
         'vector_angle_command.msg': ['act_joint_dispatcher.vector_angle_command'],
         'act_vectoring_input.msg': ['act_vectoring_input.cmd_out'],
         'pose_estimator.msg': ['pose_estimator.pose_samples']}
META_TS = ('act_thruster_main.status_out', 'act_joint_dispatcher.vector_angle_command', 'act_vectoring_input.cmd_out')


def extract(rec_dir, out):
    """One record directory of .msg files -> npz {port: (N, k) float array} (+ '<port>.ts' logger timestamps)."""
    from . import msgpack_lite as M
    rec_dir = Path(rec_dir)
    arrs = {}
    for fn, ports in FILES.items():
        p = rec_dir / fn
        if not p.exists():
            continue
        keep = set(ports) | {q + '.meta' for q in ports if q in META_TS}
        picks = {q: _pick(q) for q in ports}
        got = _decode_ports(M, p, keep, picks)
        for q in ports:
            if q in got:
                arrs[q] = np.asarray(got[q], float)
            if q + '.meta' in got:
                arrs[q + '.ts'] = np.asarray(got[q + '.meta'].get('timestamps', []), float) * 1e-6
    np.savez_compressed(out, **arrs)
    return {k: v.shape for k, v in arrs.items()}


def _decode_ports(M, path, keep, picks):
    import mmap
    out = {}
    with open(path, 'rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        d = M._D(m)
        for _ in range(d.map_len()):
            k = d.decode()
            if k in keep and k not in out:
                n = d.array_len()
                if n is None:
                    out[k] = d.decode()
                    continue
                pk = picks.get(k)
                rows = []
                for _ in range(n):
                    s = d.decode()
                    try:
                        rows.append(pk(s) if pk else s)
                    except (KeyError, TypeError, IndexError):
                        continue
                out[k] = rows
            else:
                d.skip()
    return out


# ============================================================================================= local side
def sessions(root=None):
    d = Path(root or ROOT) / 'derived'
    return [r for r in RECORDS if (d / f'{r}.npz').exists()]


def _quat_flu_to_rpy(re, im):
    rpy = X.quat_wxyz_to_rpy(np.column_stack([re, im]))
    return rpy * FLU


def load(rec, root=None):
    z = dict(np.load(Path(root or ROOT) / 'derived' / f'{rec}.npz', allow_pickle=False))
    S, notes = {}, []
    im = z['sensor_kvh_1750.calibrated_sensors']
    S['imu'] = Stream(im[:, 0], {'acc': im[:, 1:4] * IMU_ROT * FLU, 'gyro': im[:, 4:7] * IMU_ROT * FLU})
    dv = z.get('sensor_dvl_nortek.velocity_samples')
    if dv is not None and dv.size:
        S['dvl'] = Stream(dv[:, 0], {'v': _dvl_to_body(dv[:, 1:4]) * FLU})
    gd = z.get('sensor_dvl_nortek.ground_distance')
    if gd is not None and gd.size:
        S['altitude'] = Stream(gd[:, 0], {'h': gd[:, 1]})
    us = z.get('sensor_usbl.position_samples')
    if us is not None and us.size:
        S['usbl'] = Stream(us[:, 0], {'xy': us[:, 1:3] * np.array([1.0, -1.0])})
    dp = z.get('sensor_ctd.depth_samples')
    if dp is not None and dp.size:
        S['depth'] = Stream(dp[:, 0], {'z': -dp[:, 1]})
    pr = z.get('sensor_ctd.pressure_samples')
    if pr is not None and pr.size:
        S['pressure'] = Stream(pr[:, 0], {'p': pr[:, 1]})
    # thrusters: main (joint_out speed), sway front, sway rear
    mj = z['act_thruster_main.joint_out']
    sf, sr = z['act_thruster_sway_front.status_out'], z['act_thruster_sway_rear.status_out']
    t = np.unique(np.concatenate([mj[:, 0], sf[:, 0], sr[:, 0]]))
    t = t[(t >= max(mj[0, 0], sf[0, 0], sr[0, 0])) & (t <= min(mj[-1, 0], sf[-1, 0], sr[-1, 0]))]
    ok = lambda a: np.isfinite(a[:, 1])
    hold = lambda a: np.nan_to_num(a[ok(a), 1])[np.clip(np.searchsorted(a[ok(a), 0], t, 'right') - 1, 0, ok(a).sum() - 1)]
    raw = np.column_stack([hold(mj), hold(sf), hold(sr)])
    ref = np.array([float(np.percentile(np.abs(x[ok(x), 1]), 99.5)) or 1.0 for x in (mj, sf, sr)])
    a = raw / ref * MAIN_SIGN
    S['thrusters'] = Stream(t, {'a': np.clip(a, -1.5, 1.5)})
    S['thruster_raw'] = Stream(t, {'speed': raw})
    if 'act_thruster_main.status_out.ts' in z:
        st = z['act_thruster_main.status_out']
        S['main_status'] = Stream(z['act_thruster_main.status_out.ts'][:len(st)],
                                  {'target': st[:, 0], 'actual': st[:, 1], 'v_motor': st[:, 2]})
    notes.append('thrusters.a = speed / record 99.5th percentile |speed| (ASSUMED full scale) per thruster: refs '
                 + ', '.join(f'{r:.3g}' for r in ref) + '; main sign flipped (negative speed = forward: corr with DVL '
                 'surge -0.40 on 7035064)')
    va = z.get('act_joint_dispatcher.vector_angle_command')
    if va is not None and va.size:
        ts = z['act_joint_dispatcher.vector_angle_command.ts'][:len(va)]
        S['steer'] = Stream(ts, {'a': va[:, 1:2], 'tilt': va[:, 0]})
        notes.append('steer.a = COMMANDED pan (deepleng::vector::yaw, rad; column 1 of the port); steer.tilt = '
                     'commanded pitch (deepleng::vector::pitch). Element names checked in the raw port. The measured '
                     'angle comes from the slow linear actuators (act_vectoring_input holds their commands only); '
                     'vectoring is nonzero in only ~1-3 % of 7035132')
    li = z.get('act_vectoring_input.cmd_out')
    if li is not None and li.size:
        S['linact_cmd'] = Stream(z['act_vectoring_input.cmd_out.ts'][:len(li)], {'pos': li[:, :2]})
    pe = z.get('pose_estimator.pose_samples')
    if pe is not None and pe.size:
        tp = pe[:, 0]
        pos = pe[:, 1:4] * FLU
        rpy = _quat_flu_to_rpy(pe[:, 4], pe[:, 5:8])
        keep = np.r_[True, np.diff(tp) > 0]
        tp, pos, rpy = tp[keep], pos[keep], rpy[keep]
        lin, ang = X.pose_twist(tp, pos, rpy, smooth_s=1.0)
        gy = S['imu']['gyro']
        ang = np.column_stack([np.interp(tp, S['imu'].t, gy[:, j]) for j in range(3)])
        if 'dvl' in S:
            dvv = S['dvl']['v']
            okd = np.isfinite(dvv).all(1)
            lin = np.column_stack([np.interp(tp, S['dvl'].t[okd], dvv[okd, j]) for j in range(3)])
        notes.append('odom: pose estimator pos/rpy (stored at 1e-3 resolution); lin = DVL body velocity, ang = FOG '
                     'gyro (interpolated), not differentiated pose')
        S['odom'] = Stream(tp, {'pos': pos, 'rpy': rpy, 'lin': lin, 'ang': ang})
        truth = 'DFKI pose estimator (onboard DVL/IMU/USBL fusion): not external truth'
    else:
        truth = 'dead-reckoned stand-in (FOG yaw integration from 0, DVL velocity, CTD depth): not truth'
        S['odom'] = _dead_reckon(S)
        notes.append('no pose estimator in this record: odom is a crude dead-reckoned stand-in')
    meta = dict(dataset='dfki_deepleng', run=rec, mission=RECORDS[rec], licence='CC BY 4.0',
                source=f'https://zenodo.org/records/{rec}', vehicle_key='dfki_deepleng', truth=truth,
                frames=dict(body='FRD (from Rock x fwd, y left, z up)', world='NED-like (from Rock NWU)'),
                notes=notes)
    return Log(meta, S)


def _dead_reckon(S):
    im, dv = S['imu'], S['dvl']
    t = dv.t
    g = im['gyro']
    yaw_i = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:, 2] + g[:-1, 2]) * np.diff(im.t))])
    acc = im['acc']
    roll = np.arctan2(-acc[:, 1], -acc[:, 2])
    pitch = np.arctan2(acc[:, 0], np.hypot(acc[:, 1], acc[:, 2]))
    k = max(1, int(0.5 / np.median(np.diff(im.t))))
    sm = lambda x: np.convolve(x, np.ones(k) / k, mode='same')
    rpy = np.column_stack([np.interp(t, im.t, sm(roll)), np.interp(t, im.t, sm(pitch)), np.interp(t, im.t, yaw_i)])
    v = np.nan_to_num(dv['v'])
    vw = np.einsum('nij,nj->ni', X.rpy_to_R(rpy), v)
    pos = np.vstack([np.zeros(3), np.cumsum(0.5 * (vw[1:] + vw[:-1]) * np.diff(t)[:, None], axis=0)])
    if 'depth' in S:
        pos[:, 2] = np.interp(t, S['depth'].t, S['depth']['z'])
    ang = np.column_stack([np.interp(t, im.t, g[:, j]) for j in range(3)])
    rpy[:, 2] = (rpy[:, 2] + np.pi) % (2 * np.pi) - np.pi
    return Stream(t, {'pos': pos, 'rpy': rpy, 'lin': v, 'ang': ang})


def spec(log=None):
    """DeepLeng: 3.0 m x 0.28 m, ~130 kg; main thruster at the tail on a pan-tilt (steered, measured angle =
    commanded here); T200 sway thrusters fore and aft."""
    L, D, m = 3.0, 0.28, 130.0
    steer = (np.array([0, 0, 1.0]), -0.52, 0.52, 'vector_pan')
    th = [X.thruster('main', [-1.45, 0, 0], [1, 0, 0], 120.0, 60.0, lag=0.3, steer=steer),
          X.thruster('sway_front', [1.0, 0, 0], [0, 1, 0], 51.5, 40.2, lag=0.1),
          X.thruster('sway_rear', [-1.0, 0, 0], [0, 1, 0], 51.5, 40.2, lag=0.1)]
    return X.make_spec('dfki_deepleng', 'submerged', m, X.cylinder_inertia(m, L, D), th, slender=True,
                       hull_box=(-L / 2, L / 2, D), top_speed=1.0,
                       source='DFKI DeepLeng system sheet (scout DATASETS_2026-12-07 §2.1); Hildebrandt et al. 2022',
                       assumed={'inertia': 'ASSUMED: solid cylinder 3.0 x 0.28 m, 130 kg',
                                'thruster_pos': 'ASSUMED: main 1.45 m aft of the CG, sway T200s +-1.0 m',
                                'main_thrust': 'ASSUMED: Kraken hubless (T160-class) 120 N fwd / 60 N rev',
                                'sway_thrust': 'T200 datasheet at 16 V (51.5 / 40.2 N); the AUV bus voltage is '
                                               'higher (status voltage_motor ~39-48 V for the main): ASSUMED',
                                'steer': 'ASSUMED: one steering axis (pan, steer.a) modelled; tilt (steer.tilt) is '
                                         'not in the card; range +-0.52 rad (largest logged pan command). Sign checked: positive pan '
                                         'with forward main gives r < 0 (corr(pan*main, r) -0.91 on 7035132), i.e. a '
                                         'right-hand rotation about body +z (down)',
                                'speed_ref': 'ASSUMED: full scale = record 99.5th percentile |speed| per thruster'})


if __name__ == '__main__':
    if sys.argv[1] == 'extract':
        print(extract(sys.argv[2], sys.argv[3]))
