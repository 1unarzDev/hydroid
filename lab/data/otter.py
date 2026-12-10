"""OsloMet Maritime Robotics Otter USV logs (github.com/LSJohnsen/Otter-USV @96fb445, MIT licence, checked 2026-12-07):
real runs in Oslo harbour (59.908 N, 10.72 E): 2024-03-07 and 2024-03-22 manual/controller logs (`Otter_API/logs/Otter
logs */`) and the 2026-05-12 PID/MPC/NMPC/DRL station-keeping and tracking experiments (`Otter_API/logs/
experiment_logs/`). The repo's simulator outputs (`simTime` columns, DRL_control/*, sim_logs/, hardware in the loop/)
are NOT used; byte-identical duplicates ("... copy.csv") are dropped.

Vehicle: Otter, 2.0 m twin hull, two fixed propellers (differential thrust); geometry and thrust from Fossen's
PythonVehicleSimulator otter.py (MIT): m = 55 kg + 25 kg payload, B = 1.08 m, propellers at y = +-0.395 m, thrust
+119.7 / -66.7 N per propeller. Commands are force demands into the vendor's allocator: tau_X (N), tau_N (N m) and,
in the 2026 logs, the normalised $PMARMAN X/N actually sent (X 200 N and N ~115 N m full scale, from their ratio).

Log streams: odom from GNSS lat/lon (local NED about the first fix), AHRS roll/pitch/yaw (deg -> rad), body rates
(deg/s -> rad/s), body velocity from SOG/COG rotated by yaw (or the logged surge/sway); body e = (X, 0, 0, 0, 0, N)
normalised demand; thrusters a = per-propeller thrust from an ASSUMED differential allocation of the demand / max.
Closed loop for the controller runs; ~9 Hz; no external truth.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

from hydroid.log import Log, Stream

from . import extspec as X

ROOT = Path(os.environ.get('HYDROID_EXT', '/data/hydroid/ext')) / 'oslomet_otter_lsjohnsen'
Y_PROP = 0.395
T_FWD, T_REV = 119.7, 66.7
X_FULL, N_FULL = 200.0, 115.0


def _files(root=None):
    d = Path(root or ROOT) / 'raw'
    seen, out = set(), []
    for p in sorted((d / 'logs').glob('*.csv')) + sorted((d / 'experiment_logs').glob('*.csv')):
        h = hashlib.md5(p.read_bytes()).hexdigest()
        if h in seen or 'simTime' in p.open().readline():
            continue
        seen.add(h)
        out.append(p)
    return out


def sessions(root=None, min_s=20.0):
    """Session ids (folder/stem) with at least min_s of valid GNSS rows (three early 2024 logs have none)."""
    out = []
    for p in _files(root):
        s = f'{p.parent.name}/{p.stem}'
        try:
            od = load(s, root)['odom']
        except (IndexError, ValueError):
            continue
        if od.t[-1] - od.t[0] >= min_s:
            out.append(s)
    return out


def _read(p):
    lines = [ln.rstrip('\n').split(';') for ln in open(p) if ln.strip()]
    hdr = lines[0]
    rows = lines[1:]
    stamp = [r[0] for r in rows]

    def col(k):
        if k not in hdr:
            return None
        i = hdr.index(k)
        return np.array([float(r[i]) if i < len(r) and r[i] not in ('', 'nan') else np.nan for r in rows])
    return stamp, col


def _t(stamp):
    out = []
    for s in stamp:
        d, hms = s.split('_', 1)
        h, m, sec, us = hms.split(':')
        out.append(int(h) * 3600 + int(m) * 60 + int(sec) + int(us) * 1e-6)
    return np.array(out)


def load(session, root=None):
    p = Path(root or ROOT) / 'raw' / f'{session}.csv'
    stamp, c = _read(p)
    t = _t(stamp)
    lat, lon = c('lat'), c('lon')
    ok = np.isfinite(t) & np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) > 1)
    ok &= np.r_[True, np.diff(t) > 0]
    t, lat, lon = t[ok], lat[ok], lon[ok]
    g = lambda k: (c(k)[ok] if c(k) is not None else np.full(len(t), np.nan))
    d2r = np.pi / 180
    rpy = np.column_stack([g('current_orientation_1'), g('current_orientation_2'), g('current_orientation_3')]) * d2r
    rpy[:, 2] = (rpy[:, 2] + np.pi) % (2 * np.pi) - np.pi
    ang = np.column_stack([g('current_rotational_velocities_1'), g('current_rotational_velocities_2'),
                           g('current_rotational_velocities_3')]) * d2r
    n = (lat - lat[0]) * 111132.9
    e = (lon - lon[0]) * 111319.5 * np.cos(np.radians(lat[0]))
    pos = np.column_stack([n, e, np.zeros(len(t))])
    sog, cog = g('current_speed'), g('current_course_over_ground') * d2r
    sog = np.where(sog > 20, np.nan, sog)              # first rows carry a garbage speed (e.g. 6.4e6)
    vw = np.column_stack([sog * np.cos(cog), sog * np.sin(cog), np.zeros(len(t))])
    lin = X.world_to_body(rpy, np.nan_to_num(vw))
    if np.isfinite(g('speed_surge')).mean() > 0.5:
        lin[:, 0], lin[:, 1] = np.nan_to_num(g('speed_surge')), np.nan_to_num(g('speed_sway'))
    S = {'odom': Stream(t - t[0], {'pos': pos, 'rpy': rpy, 'lin': lin, 'ang': np.nan_to_num(ang)})}
    if np.isfinite(g('PMARMAN_X')).any():
        ex, en, src = g('PMARMAN_X'), g('PMARMAN_N'), '$PMARMAN X/N (as sent)'
    else:
        ex, en, src = g('tau_X') / X_FULL, g('tau_N') / N_FULL, f'tau_X/{X_FULL:g}, tau_N/{N_FULL:g}'
    k = np.isfinite(ex) & np.isfinite(en)
    tk = t[k] - t[0]
    ex, en = np.clip(ex[k], -1, 1), np.clip(en[k], -1, 1)
    e6 = np.zeros((len(tk), 6))
    e6[:, 0], e6[:, 5] = ex, en
    S['body'] = Stream(tk, {'e': e6})
    Xd, Nd = ex * X_FULL, en * N_FULL
    Tp = Xd / 2 - Nd / (2 * Y_PROP)
    Ts = Xd / 2 + Nd / (2 * Y_PROP)
    nrm = lambda T: np.where(T >= 0, T / T_FWD, T / T_REV)
    S['thrusters'] = Stream(tk, {'a': np.clip(np.column_stack([nrm(Tp), nrm(Ts)]), -1, 1)})
    meta = dict(dataset='otter_oslomet', run=session, licence='MIT (repo LICENSE)', vehicle_key='oslomet_otter',
                source='https://github.com/LSJohnsen/Otter-USV/tree/96fb445/Otter_API/logs',
                truth='GNSS + AHRS (vendor): not external truth',
                frames=dict(body='FRD (ASSUMED vendor convention)', world='local NED about the first fix'),
                notes=[f'demand from {src}', 'thrusters.a from an ASSUMED differential allocation of the demand',
                       'controller runs are closed loop'])
    return Log(meta, S)


def spec(log=None):
    m, L, B = 80.0, 2.0, 1.08
    th = [X.thruster('port', [-0.95, -Y_PROP, 0.25], [1, 0, 0], T_FWD, T_REV, lag=0.3),
          X.thruster('stbd', [-0.95, Y_PROP, 0.25], [1, 0, 0], T_FWD, T_REV, lag=0.3)]
    return X.make_spec('otter', 'surface', m, X.box_inertia(m, L, B, 0.5), th, hull_box=(-L / 2, L / 2, B),
                       top_speed=3.0, source="Fossen PythonVehicleSimulator otter.py (MIT): m 55 + 25 kg, B 1.08 m, "
                                             "y_prop +-0.395 m, thrust 0.5*24.4*g / 0.5*13.6*g",
                       assumed={'inertia': 'ASSUMED: box 2.0 x 1.08 x 0.5 m (Fossen uses R44 = 0.4 B etc.)',
                                'payload': 'ASSUMED: Fossen default 25 kg payload',
                                'thruster_x': 'ASSUMED: propellers 0.95 m aft of the CG, 0.25 m below',
                                'allocation': 'ASSUMED: the vendor allocator is the plain differential split'})
