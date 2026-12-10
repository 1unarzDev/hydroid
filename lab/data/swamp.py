"""CNR-INM SWAMP ASV ITTC zig-zag (Ferretti, Motta, Bibuli): Zenodo 7825000 (2023-04-13), CC BY 4.0; access_right
'open' in the Zenodo API on 2026-12-07 (file 20220915_ 81424_swamp2_zigzag_azimuth60_rpm1600_deltayaw60.csv, also
saved by the scout as zigzag.csv). One run, ~58 s, 2022-09-15, Venice lagoon area.

Vehicle: SWAMP, a 1.23 x 1.1 m double-ended catamaran with four azimuth pump-jet thrusters (RL, FL, RR, FR), Odetti
et al., "SWAMP, an Autonomous Surface Vehicle expressly designed for extremely shallow waters", Ocean Eng. 216
(2020) 108205. Columns: GNSS lat/lon and projected x/y (m), roll/pitch/yaw (deg), body velocities (m/s), rates
(deg/s), accelerations; azimuth reference and four measured angles (deg); speed reference and four measured speeds
(rpm); four thrust forces (N); four currents (A).

Log streams: odom (projected x/y -> NED as (x, y), checked against the yaw; yaw deg -> rad; rates as logged; body
velocity differentiated from position because the logged surge/sway are unusable: GNSS-INS, not external truth); thrusters a = measured rpm / RPM_REF; steer a = measured azimuth angles (rad);
forces (N) and currents (A) per thruster. Time stamps are quantised (several rows share one stamp): rows are spread
evenly inside each stamp (ASSUMED uniform sampling).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from hydroid.log import Log, Stream

from . import extspec as X

ROOT = Path(os.environ.get('HYDROID_EXT', '/data/hydroid/ext')) / 'cnr_swamp_zigzag'
RPM_REF = 2000.0          # ASSUMED full-scale pump-jet speed (logged up to ~1670 rpm at a 1600 reference)
ORDER = ('RL', 'FL', 'RR', 'FR')


def _file(root=None):
    root = Path(root or ROOT)
    for p in [root / 'raw' / 'zigzag.csv', root / 'zigzag.csv'] + sorted((root / 'raw').glob('*.csv')):
        if p.exists():
            return p
    return root / 'raw' / 'zigzag.csv'


BTS = Path(os.environ.get('HYDROID_EXT', '/data/hydroid/ext')) / 'cnr_swamp_bts2023' / 'derived'


def sessions(root=None):
    out = ['zigzag_az60_rpm1600'] if _file(root).exists() else []
    return out + [f'bts2023/{p.stem}' for p in sorted(BTS.glob('*.npz'))]


def platform_of(session):
    return 'cnr_swamp:swamp'


def load_bts(stem):
    """Zenodo 10209891 "BTS 2023 Demo CNR-INM" (Aracri, Odetti, Bibuli; CC BY 4.0, open): closed-loop LOS path
    following at a constant 20 N surge reference, 10 Hz. Motion = the vehicle's filter estimates (no raw IMU/GNSS)."""
    z = dict(np.load(BTS / f'{stem}.npz'))
    t = z['time'] - z['time'][0] if np.ptp(z['time']) > 1 else (z['timeStamp'] - z['timeStamp'][0]) * 1e-3
    d2r = np.pi / 180
    yaw = (z['estimated_yaw'] * d2r + np.pi) % (2 * np.pi) - np.pi
    rpy = np.column_stack([np.zeros(len(t)), np.zeros(len(t)), yaw])
    lat, lon = z['estimated_latitude'], z['estimated_longitude']
    pos = np.column_stack([(lat - lat[0]) * 111132.9, (lon - lon[0]) * 111319.5 * np.cos(np.radians(lat[0])),
                           np.zeros(len(t))])
    tr = z['estimated_track'] * d2r                     # the N/E velocity and x/y fields disagree with the track
    vw = np.column_stack([z['estimated_speed'] * np.cos(tr), z['estimated_speed'] * np.sin(tr), np.zeros(len(t))])
    lin = X.world_to_body(rpy, vw)
    ang = np.column_stack([np.zeros(len(t)), np.zeros(len(t)), z['estimated_yaw_rate'] * d2r])
    S = {'odom': Stream(t, {'pos': pos, 'rpy': rpy, 'lin': lin, 'ang': ang}),
         'thrusters': Stream(t, {'a': np.column_stack([z[f'{k}_measured_thruster_speed'] for k in ORDER]) / RPM_REF}),
         'steer': Stream(t, {'a': np.column_stack([z[f'{k}_measured_thruster_azimuth_angle'] for k in ORDER]) * d2r}),
         'forces': Stream(t, {'current': np.column_stack([z[f'{k}_measured_thruster_current'] for k in ORDER])}),
         'reference': Stream(t, {'rpm': np.column_stack([z[f'{k}_reference_thruster_speed'] for k in ORDER]),
                                 'azimuth': np.column_stack([z[f'{k}_reference_thruster_azimuth_angle']
                                                             for k in ORDER]) * d2r,
                                 'wrench': np.column_stack([z['reference_surge_force_fore'],
                                                            z['reference_sway_force_starboard'],
                                                            z['reference_yaw_torque']])})}
    meta = dict(dataset='cnr_swamp', run=f'bts2023/{stem}', licence='CC BY 4.0', vehicle_key='cnr_swamp2',
                source='https://zenodo.org/records/10209891', truth='onboard filter estimates only',
                frames=dict(body='FRD', world='local NED from estimated lat/lon'),
                notes=['closed loop, constant surge reference', 'roll/pitch not logged (set 0)',
                       'velocity from estimated speed + track (the logged N/E velocity is ~155 deg off the track and '
                       'x/y ~46 deg off: unknown conventions, not used); lat/lon course agrees with the track'])
    return Log(meta, S)


def _times(date, hms):
    s = np.array([int(h[:2]) * 3600 + int(h[2:4]) * 60 + float(h[4:]) for h in hms])
    t = s.copy()
    i = 0
    while i < len(s):                                       # spread repeated stamps evenly to the next stamp
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            nxt = s[j + 1] if j + 1 < len(s) else s[i] + (j - i + 1) * 0.1
            t[i:j + 1] = s[i] + (nxt - s[i]) * np.arange(j - i + 1) / (j - i + 1)
        i = j + 1
    return t - t[0]


def load(session='zigzag_az60_rpm1600', root=None):
    if session.startswith('bts2023/'):
        return load_bts(session.split('/', 1)[1])
    p = _file(root)
    rows = [ln.strip().split(',') for ln in open(p) if ln.strip()]
    hdr = rows[0]
    body = [r for r in rows[1:] if r and r[0].isdigit()]
    a = np.array([[float(x) for x in r[2:]] for r in body])
    col = {h: a[:, i - 2] for i, h in enumerate(hdr) if i >= 2}
    t = _times([r[0] for r in body], [r[1] for r in body])
    d2r = np.pi / 180
    pos = np.column_stack([col['projection_x_coordinate'], col['projection_y_coordinate'], np.zeros(len(t))])
    rpy = np.column_stack([col['roll'], col['pitch'], col['yaw']]) * d2r
    lin_logged = np.column_stack([col['surge_velocity'], col['sway_velocity'], col['heave_velocity']])
    ang = np.column_stack([col['roll_rate'], col['pitch_rate'], col['yaw_rate']]) * d2r
    lin, _ = X.pose_twist(t, pos, rpy, smooth_s=1.0)
    S = {'odom': Stream(t, {'pos': pos, 'rpy': rpy, 'lin': lin, 'ang': ang}),
         'velocity_logged': Stream(t, {'lin': lin_logged}),
         'imu': Stream(t, {'gyro': ang, 'acc': np.column_stack([col['surge_acceleration'], col['sway_acceleration'],
                                                                 col['heave_acceleration']])}),
         'thrusters': Stream(t, {'a': np.column_stack([col[f'{k}_thruster_speed'] for k in ORDER]) / RPM_REF}),
         'steer': Stream(t, {'a': np.column_stack([col[f'{k}_azimuth_angle'] for k in ORDER]) * d2r}),
         'forces': Stream(t, {'f': np.column_stack([col[f'{k}_thruster_force'] for k in ORDER]),
                              'current': np.column_stack([col[f'{k}_thruster_current'] for k in ORDER])}),
         'reference': Stream(t, {'azimuth': col['azimuth_angle_reference'] * d2r,
                                 'rpm': col['thruster_speed_reference']})}
    meta = dict(dataset='cnr_swamp', run=session, licence='CC BY 4.0', source='https://zenodo.org/records/7825000',
                vehicle_key='cnr_swamp2', truth='GNSS-INS (onboard): not external truth',
                frames=dict(body='FRD', world='NED = (projection_x, projection_y): the course from these matches the '
                                              'yaw within ~7 deg (median), the swapped order does not'),
                notes=['acceleration channel heave_acceleration includes gravity (~ -9.8)',
                       'odom.lin differentiated from the projected position (1 s): the logged surge is ~0 while the '
                       'position moves at ~0.7 m/s and the logged sway is identically 0 (kept in velocity_logged)',
                       'time stamps quantised; spread evenly (ASSUMED)'])
    return Log(meta, S)


def spec(log=None):
    L, B = 1.23, 1.1
    m = 38.0
    pos = {'RL': [-0.40, -0.39, 0.15], 'FL': [0.40, -0.39, 0.15], 'RR': [-0.40, 0.39, 0.15], 'FR': [0.40, 0.39, 0.15]}
    th = [X.thruster(k, pos[k], [1, 0, 0], 25.0, 15.0, lag=0.2, steer=(np.array([0, 0, 1.0]), -np.pi, np.pi, f'{k}_az'))
          for k in ORDER]
    return X.make_spec('cnr_swamp', 'surface', m, X.box_inertia(m, L, B, 0.4), th, hull_box=(-L / 2, L / 2, B),
                       top_speed=1.0, source='Odetti et al. Ocean Eng. 216 (2020) 108205 (dimensions)',
                       assumed={'mass': 'ASSUMED: 38 kg (Odetti 2020: "less than 40 kg" class), box inertia',
                                'thruster_pos': 'ASSUMED: at +-0.40 m fore/aft, +-0.39 m (hull centrelines), 0.15 m '
                                                'below the CG',
                                'thrust': 'ASSUMED: 25 N fwd / 15 N rev at RPM_REF (logged ~10 N at ~1600 rpm)',
                                'azimuth_sign': 'ASSUMED: positive angle rotates thrust towards +y (starboard)'})
