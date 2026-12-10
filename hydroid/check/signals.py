"""From a Log to the fixed-rate kinematic signals the checks use: body accelerations at the CG (6-D), body rates and
velocities, attitude and per-thruster commands, with no hydrodynamic model.

Sources, best first (each choice is recorded in ``Signals.src``):
  angular rate      IMU gyro (rotated by the described mount), else differentiated pose attitude
  angular accel     Savitzky-Golay derivative of the angular rate
  linear accel      IMU specific force + gravity (pose roll/pitch) moved from the IMU lever arm to the CG
                    (a_cg = a_imu - wd x r - w x (w x r)), else the second derivative of the pose position rotated
                    into body axes and moved from the pose point to the CG
  velocity          odometry ``lin``/``ang`` (the stack's estimate), else differentiated pose
Accelerations are inertial (d/dt v + w x v, body axes), so the rigid-body part of Newton's law is m a = F with no
Coriolis term. Rows a sensor suite cannot see stay NaN (e.g. a boat IMU with only acc x, y and gyro z gives X, Y, N).

Frames: body FRD about the description's CG (hydroid.describe.spec), world NED. Lever arms in the log meta are
relative to the body origin (the URDF root); the CG offset comes from ``spec.cg_urdf`` (FLU root frame).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import savgol_filter

G = 9.80665
POSE_STREAMS = ('odom', 'mocap', 'optical')


@dataclass
class Signals:
    t: np.ndarray                  # (N,) s
    dt: float
    acc: np.ndarray                # (N,6) inertial body accel at the CG [ax ay az pd qd rd]; NaN = not measured
    w: np.ndarray                  # (N,3) body rates
    nu: np.ndarray                 # (N,6) body velocity [u v w p q r] (NaN where unknown)
    rpy: np.ndarray                # (N,3) attitude
    pos: np.ndarray                # (N,3) world position of the pose point (NaN where unknown)
    a: np.ndarray                  # (N,n) per-thruster commands (zero-order hold); None without a thruster stream
    valid: np.ndarray              # (N,) usable samples
    win: int                       # smoothing window (samples) on the measured side; regressors get the same
    rows: tuple                    # body rows the checks use
    src: dict = field(default_factory=dict)
    seg: np.ndarray = None         # (N,) segment id from ``marks`` (-1 none)

    def smooth(self, x):
        return sg(np.asarray(x, float), self.win, self.dt)

    def __len__(self):
        return len(self.t)


def sg(y, win, dt, deriv=0):
    """Savitzky-Golay smoothing/derivative along axis 0 (NaN-free input)."""
    n = len(y)
    w = min(int(win), n - (1 - n % 2))
    if w < 5:
        return np.gradient(y, dt, axis=0) if deriv else y
    w += 1 - w % 2
    return savgol_filter(y, w, 2, deriv=deriv, delta=dt, axis=0, mode='interp')


def rpy_to_R(rpy):
    """(..., 3) ZYX roll, pitch, yaw -> (..., 3, 3) body -> world."""
    rpy = np.asarray(rpy, float)
    cr, sr = np.cos(rpy[..., 0]), np.sin(rpy[..., 0])
    cp, sp = np.cos(rpy[..., 1]), np.sin(rpy[..., 1])
    cy, sy = np.cos(rpy[..., 2]), np.sin(rpy[..., 2])
    R = np.empty(rpy.shape[:-1] + (3, 3))
    R[..., 0, 0] = cy * cp
    R[..., 0, 1] = cy * sp * sr - sy * cr
    R[..., 0, 2] = cy * sp * cr + sy * sr
    R[..., 1, 0] = sy * cp
    R[..., 1, 1] = sy * sp * sr + cy * cr
    R[..., 1, 2] = sy * sp * cr - cy * sr
    R[..., 2, 0] = -sp
    R[..., 2, 1] = cp * sr
    R[..., 2, 2] = cp * cr
    return R


def cg_frd(spec):
    """CG in body-origin FRD (m) from the description (zero when unknown)."""
    c = getattr(spec, 'cg_urdf', None)
    if c is None:
        return np.zeros(3)
    c = np.asarray(c, float)
    return np.array([c[0], -c[1], -c[2]])


def mount(log, name):
    """(lever FRD from the body origin, R sensor->body) as described in the log meta (zero / identity if absent)."""
    m = (log.meta.get('sensors') or {}).get(name) or {}
    lever = m.get('lever')
    if lever is None:
        lever = log.meta.get(f'{name}_pos_frd', (0.0, 0.0, 0.0))
    R = rpy_to_R(np.asarray(m.get('rpy', (0.0, 0.0, 0.0)), float))
    return np.asarray(lever, float), R


def interp(ts, y, t):
    """Linear interpolation per column; NaN columns stay NaN; outside the stream's span -> NaN."""
    y = np.asarray(y, float).reshape(len(ts), -1)
    out = np.full((len(t), y.shape[1]), np.nan)
    for j in range(y.shape[1]):
        ok = np.isfinite(y[:, j])
        if ok.sum() >= 2:
            out[:, j] = np.interp(t, ts[ok], y[ok, j], left=np.nan, right=np.nan)
    return out


def gap_ok(ts, t, max_gap):
    """True where the stream has samples on both sides closer than max_gap."""
    if len(ts) < 2:
        return np.zeros(len(t), bool)
    idx = np.clip(np.searchsorted(ts, t), 1, len(ts) - 1)
    gap = ts[idx] - ts[idx - 1]
    inside = (t >= ts[0]) & (t <= ts[-1])
    return inside & (gap <= max_gap)


def _fill(x):
    """NaN-free copy for filtering (linear fill per column; all-NaN columns -> 0)."""
    x = np.array(x, float, copy=True)
    n = len(x)
    idx = np.arange(n)
    for j in range(x.shape[1]):
        ok = np.isfinite(x[:, j])
        if ok.all():
            continue
        x[:, j] = np.interp(idx, idx[ok], x[ok, j]) if ok.sum() >= 2 else 0.0
    return x


def pose_stream(log):
    """Name of the pose stream to differentiate: the highest-rate one with position and attitude."""
    best, rate = None, 0.0
    for n in POSE_STREAMS:
        if n in log and 'pos' in log[n].data and 'rpy' in log[n].data and log[n].t.size > 10:
            r = (log[n].t.size - 1) / max(log[n].t[-1] - log[n].t[0], 1e-9)
            if r > rate:
                best, rate = n, r
    return best


def body_rates_from_rpy(rpy, dt, win):
    """Body rates from an attitude series (ZYX Euler-rate kinematics, Fossen 2011 eq. 2.27 inverse)."""
    e = np.unwrap(rpy, axis=0)
    ed = sg(e, win, dt, deriv=1)
    phi, th = e[:, 0], e[:, 1]
    p = ed[:, 0] - np.sin(th) * ed[:, 2]
    q = np.cos(phi) * ed[:, 1] + np.sin(phi) * np.cos(th) * ed[:, 2]
    r = -np.sin(phi) * ed[:, 1] + np.cos(phi) * np.cos(th) * ed[:, 2]
    return np.column_stack([p, q, r])


def build(log, spec, dt=0.02, smooth_s=0.3, max_gap=0.5, t_span=None, prefer='imu'):
    """Signals on a uniform grid of step ``dt`` over the commanded span (or ``t_span``). ``prefer='pose'`` ignores the
    IMU (the no-IMU path)."""
    src = {}
    if t_span is None:
        spans = [(log[n].t[0], log[n].t[-1]) for n in ('thrusters', 'odom', 'imu', 'mocap') if n in log]
        t0 = max(s[0] for s in spans)
        t1 = min(s[1] for s in spans)
    else:
        t0, t1 = t_span
    t = np.arange(t0, t1, dt)
    N = len(t)
    win = max(5, int(round(smooth_s / dt)) | 1)
    valid = np.ones(N, bool)
    cg = cg_frd(spec)
    # attitude and position (pose stream)
    ps = pose_stream(log)
    rpy = np.zeros((N, 3))
    pos = np.full((N, 3), np.nan)
    if ps is not None:
        st = log[ps]
        rp = np.unwrap(np.asarray(st['rpy'], float), axis=0)
        rpy = interp(st.t, rp, t)
        pos = interp(st.t, st['pos'], t)
        valid &= gap_ok(st.t, t, max_gap)
        src['pose'] = ps
        rpy = _fill(rpy)
    # gyro
    w = np.full((N, 3), np.nan)
    has_imu = prefer == 'imu' and 'imu' in log
    lever, Rm = mount(log, 'imu') if has_imu else (np.zeros(3), np.eye(3))
    if has_imu and 'gyro' in log['imu'].data:
        gs = np.asarray(log['imu']['gyro'], float)
        cols = np.isfinite(gs).any(axis=0)
        if cols.any():
            gb = interp(log['imu'].t, gs, t)
            if cols.all():
                gb = gb @ Rm.T
            w = gb
            valid &= gap_ok(log['imu'].t, t, max_gap)
            src['rate'] = 'imu'
    if ps is not None:
        wp = body_rates_from_rpy(rpy, dt, win)
        miss = ~np.isfinite(w).any(axis=0)
        # attitude that the pose stream really measures (a planar odometry carries zero roll/pitch: no information)
        meas = np.std(rpy, axis=0) > 1e-6
        for k in range(3):
            if miss[k] and meas[k]:
                w[:, k] = wp[:, k]
                src.setdefault('rate_pose_axes', []).append(int(k))
        src.setdefault('rate', 'pose')
    wf = _fill(w)
    wsm = sg(wf, win, dt)
    wd = sg(wf, win, dt, deriv=1)
    wd[:, ~np.isfinite(w).any(axis=0)] = np.nan
    # linear acceleration
    acc_lin = np.full((N, 3), np.nan)
    if has_imu and 'acc' in log['imu'].data and np.isfinite(np.asarray(log['imu']['acc'], float)).any(axis=0).sum() >= 2:
        fs = np.asarray(log['imu']['acc'], float)
        cols = np.isfinite(fs).any(axis=0)
        fb = interp(log['imu'].t, fs, t)
        if cols.all():
            fb = fb @ Rm.T
        R = rpy_to_R(rpy)
        gb = np.einsum('nji,j->ni', R, np.array([0.0, 0.0, G]))      # R^T g
        a_imu = sg(_fill(fb), win, dt) + gb
        a_imu[:, ~cols] = np.nan
        r = lever - cg
        ww = wsm
        a_cg = a_imu - np.cross(np.nan_to_num(wd), r) - np.cross(ww, np.cross(ww, r))
        acc_lin = a_cg
        src['acc'] = 'imu'
    elif ps is not None and np.isfinite(pos).any():
        pf = _fill(pos)
        an = sg(pf, win, dt, deriv=2)
        R = rpy_to_R(rpy)
        a_b = np.einsum('nji,nj->ni', R, an)
        r = -cg
        a_cg = a_b - np.cross(np.nan_to_num(wd), r) - np.cross(wsm, np.cross(wsm, r))
        meas = np.std(pf, axis=0) > 1e-6
        if not meas[2]:
            a_cg[:, 2] = np.nan
        acc_lin = a_cg
        src['acc'] = 'pose:' + ps
    acc = np.column_stack([acc_lin, wd])
    # velocities: odometry estimate, else pose derivative
    nu = np.full((N, 6), np.nan)
    if 'odom' in log and 'lin' in log['odom'].data:
        o = log['odom']
        nu[:, :3] = interp(o.t, o['lin'], t)
        if 'ang' in o.data:
            nu[:, 3:] = interp(o.t, o['ang'], t)
    elif ps is not None:
        R = rpy_to_R(rpy)
        vn = sg(_fill(pos), win, dt, deriv=1)
        nu[:, :3] = np.einsum('nji,nj->ni', R, vn)
        nu[:, 3:] = wsm
    if np.isfinite(w).any():
        for k in range(3):
            if np.isfinite(w[:, k]).any():
                nu[:, 3 + k] = wsm[:, k]
    nu = np.where(np.isfinite(nu), nu, np.nan)
    # commands
    a = None
    if 'thrusters' in log:
        th = log['thrusters']
        idx = np.clip(np.searchsorted(th.t, t, side='right') - 1, 0, len(th.t) - 1)
        a = np.asarray(th['a'], float).reshape(len(th.t), -1)[idx]
        a = np.nan_to_num(a)
        a[t < th.t[0]] = 0.0
    # segments
    seg = None
    if 'marks' in log:
        mk = log['marks']
        idx = np.searchsorted(mk.t, t, side='right') - 1
        seg = np.where(idx >= 0, np.asarray(mk['id'], float)[np.clip(idx, 0, None)], -1).astype(int)
    rows = (0, 1, 5) if getattr(spec, 'hull', 'submerged') == 'surface' else (0, 1, 2, 3, 4, 5)
    rows = tuple(i for i in rows if np.isfinite(acc[:, i]).mean() > 0.5)
    edge = win
    valid[:edge] = False
    valid[-edge:] = False
    valid &= np.isfinite(acc[:, list(rows)]).all(axis=1) if rows else valid
    return Signals(t, dt, acc, wsm, nu, rpy, pos, a, valid, win, rows, src, seg)
