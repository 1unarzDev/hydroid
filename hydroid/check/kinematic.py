"""Sensor checks by kinematic compatibility (flight-path reconstruction: Mulder et al. 1999; Klein & Morelli 2006):
streams that measure the same motion must agree once mount, lever arm, clock and heading errors are accounted for.
No hydrodynamics.

  clock      offset of each pose stream against the IMU: cross-correlation of the gyro with the pose-derived body
             rates (peak with parabolic refinement; block bootstrap sd)
  mount      IMU rotation (sensor -> body): Wahba/SVD on gyro vs independent pose-derived rates, plus gravity at
             rest (accelerometer vs the pose's roll/pitch). The stack's odometry is not independent when its EKF
             integrates this gyro through the *described* mount, so an external pose (mocap, optical) is preferred
             and the report says which was used
  lever      IMU lever arm: a_imu - a_pose = wd x r + w x (w x r) + bias, least squares (the centripetal signature)
  tilt       IMU mount roll/pitch from gravity at rest (rest spans: no command, low gyro, >= REST_MIN_S): the
             accelerometer must read straight down in the body frame when the vehicle sits still. Used by the fit
             (hydroid.est.pem levels the accelerometer and gyro with it) and reported in plain words
  heading    compass (or the odometry yaw that fuses it) against the integrated gyro: a constant offset, a gyro-bias
             drift, and a position-dependent part (quadratic in x, y) = pool distortion; plus heading against the
             course over ground (surface vehicles moving straight)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import signals as S

EXTERNAL_POSE = ('mocap', 'optical')


@dataclass
class Item:
    check: str
    value: object
    sd: object = None
    flag: bool = False
    note: str = ''


@dataclass
class SensorReport:
    items: list = field(default_factory=list)

    def get(self, check):
        return next((i for i in self.items if i.check == check), None)

    def words(self):
        out = ['sensors:']
        for i in self.items:
            v = i.value
            if isinstance(v, (list, tuple, np.ndarray)):
                v = '[' + ', '.join(f'{x:+.3g}' for x in np.ravel(v)) + ']'
            elif isinstance(v, float):
                v = f'{v:+.3g}'
            sd = ''
            if i.sd is not None:
                sd = ' +- ' + ('[' + ', '.join(f'{x:.2g}' for x in np.ravel(i.sd)) + ']'
                               if np.ndim(i.sd) else f'{i.sd:.2g}')
            out.append(f'  {"!!" if i.flag else "ok"} {i.check}: {v}{sd} {i.note}'.rstrip())
        return out


def _wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def _grid(log, names, dt):
    spans = [(log[n].t[0], log[n].t[-1]) for n in names if n in log]
    t0 = max(s[0] for s in spans)
    t1 = min(s[1] for s in spans)
    return np.arange(t0, t1, dt)


def pose_rates(log, name, t, dt, win):
    """Body rates from a pose stream's attitude on grid t (axes the stream does not measure -> NaN)."""
    st = log[name]
    rp = np.unwrap(np.asarray(st['rpy'], float), axis=0)
    e = S.interp(st.t, rp, t)
    e = S._fill(e)
    w = S.body_rates_from_rpy(e, dt, win)
    meas = np.std(rp, axis=0) > 1e-6
    if not meas[0] or not meas[1]:                  # planar pose: only the yaw rate is meaningful
        w[:, :2] = np.nan
    return w, e


def gyro_raw(log, t):
    g = np.asarray(log['imu']['gyro'], float)
    return S.interp(log['imu'].t, g, t)


def xcorr_offset(a, b, dt, max_lag_s=1.0):
    """tau maximising corr(a(t), b(t - tau)) (b leads a by tau when tau > 0). Returns (tau, peak corr)."""
    a = a - a.mean()
    b = b - b.mean()
    L = int(round(max_lag_s / dt))
    n = len(a)
    cs = np.full(2 * L + 1, -np.inf)
    for k in range(-L, L + 1):
        if k >= 0:
            x, y = a[k:], b[:n - k]
        else:
            x, y = a[:n + k], b[-k:]
        den = np.sqrt((x @ x) * (y @ y))
        cs[k + L] = (x @ y) / den if den > 0 else -np.inf
    i = int(np.argmax(cs))
    off = float(i - L)
    if 0 < i < 2 * L:
        y0, y1, y2 = cs[i - 1], cs[i], cs[i + 1]
        d = y0 - 2 * y1 + y2
        if d < 0:
            off += 0.5 * (y0 - y2) / d
    return off * dt, float(cs[i])


def clock_offsets(log, dt=0.01, smooth_s=0.25, blocks=4):
    """Offset of every pose stream against the IMU gyro (s; positive = the pose stream is stamped late)."""
    out = {}
    if 'imu' not in log or 'gyro' not in log['imu'].data:
        return out
    win = max(5, int(round(smooth_s / dt)) | 1)
    for name in ('odom', 'mocap', 'optical'):
        if name not in log or 'rpy' not in log[name].data:
            continue
        t = _grid(log, ('imu', name), dt)
        if len(t) < 10 / dt:
            continue
        g = gyro_raw(log, t)
        wp, _ = pose_rates(log, name, t, dt, win)
        axes = [k for k in range(3) if np.isfinite(g[:, k]).all() and np.isfinite(wp[:, k]).all()
                and np.std(wp[:, k]) > 0.02]
        if not axes:
            continue
        k = max(axes, key=lambda a: np.std(wp[:, a]))
        gs = S.sg(g[:, k:k + 1], win, dt)[:, 0]
        tau, c = xcorr_offset(wp[:, k], gs, dt)
        taus = []
        nb = len(t) // blocks
        for b in range(blocks):
            sl = slice(b * nb, (b + 1) * nb)
            if np.std(wp[sl, k]) > 0.02:
                taus.append(xcorr_offset(wp[sl, k], gs[sl], dt)[0])
        sd = float(np.std(taus) / np.sqrt(max(len(taus), 1))) if len(taus) > 1 else float('nan')
        out[name] = (tau, sd, c, 'pqr'[k])
    return out


def wahba(u, v, w=None):
    """Rotation R minimising sum w ||v - R u||^2 (rows of u, v are vector pairs)."""
    w = np.ones(len(u)) if w is None else w
    B = (v * w[:, None]).T @ u
    U, _, Vt = np.linalg.svd(B)
    d = np.sign(np.linalg.det(U @ Vt))
    return U @ np.diag([1, 1, d]) @ Vt


def R_to_rpy(R):
    return np.array([np.arctan2(R[2, 1], R[2, 2]), -np.arcsin(np.clip(R[2, 0], -1, 1)), np.arctan2(R[1, 0], R[0, 0])])


def mount_rotation(log, offsets=None, dt=0.02, smooth_s=0.3, blocks=5):
    """IMU sensor->body rotation from gyro vs pose rates (+ gravity at rest). Returns (rpy est, rpy sd, error angle
    deg vs described, pose stream used, n pairs) or None."""
    if 'imu' not in log or 'gyro' not in log['imu'].data:
        return None
    if not np.isfinite(np.asarray(log['imu']['gyro'], float)).all():
        return None                                                     # needs all three gyro axes
    src = next((n for n in EXTERNAL_POSE if n in log and 'rpy' in log[n].data), None)
    src = src or ('odom' if 'odom' in log else None)
    if src is None:
        return None
    win = max(5, int(round(smooth_s / dt)) | 1)
    t = _grid(log, ('imu', src), dt)
    tau = (offsets or {}).get(src, (0.0,))[0]
    wp, e = pose_rates(log, src, t, dt, win)
    if not np.isfinite(wp).all():
        return None
    g = S.sg(S._fill(gyro_raw(log, t - tau)), win, dt)
    _, Rd = S.mount(log, 'imu')
    u, v, wt = [g], [wp], [np.ones(len(t))]
    if 'acc' in log['imu'].data and np.isfinite(np.asarray(log['imu']['acc'], float)).all():
        f = S.sg(S._fill(S.interp(log['imu'].t, log['imu']['acc'], t - tau)), win, dt)
        rest = (np.linalg.norm(g, axis=1) < 0.03) & (np.abs(np.linalg.norm(f, axis=1) - S.G) < 0.3)
        if rest.sum() > 20:
            R = S.rpy_to_R(np.column_stack([e[:, 0], e[:, 1], np.zeros(len(t))]))
            gb = -np.einsum('nji,j->ni', R, np.array([0.0, 0.0, S.G]))   # specific force at rest, body
            # unit vectors weighted so that gravity counts like ~1 rad/s of rotation per sample
            u.append(f[rest] / S.G)
            v.append(gb[rest] / S.G)
            wt.append(np.full(rest.sum(), 0.2))
    U, V, Wt = np.vstack(u), np.vstack(v), np.concatenate(wt)
    if np.linalg.matrix_rank(V[np.linalg.norm(V, axis=1) > 0.05], tol=0.05) < 2:
        return None
    R = wahba(U, V, Wt)
    rs = []
    nb = len(U) // blocks
    for b in range(blocks):
        m = np.ones(len(U), bool)
        m[b * nb:(b + 1) * nb] = False
        rs.append(R_to_rpy(wahba(U[m], V[m], Wt[m])))
    sd = np.std(rs, axis=0) * np.sqrt(blocks - 1)
    err = Rd.T @ R
    ang = float(np.degrees(np.arccos(np.clip((np.trace(err) - 1) / 2, -1, 1))))
    return R_to_rpy(R), sd, ang, R_to_rpy(err), src, len(U)


REST_MIN_S = 2.0      # s: a rest span lasts at least this (boat Nov bags: 53 spans on 11-24/25, 29 on 11-28)
REST_CMD = 1e-3       # every thruster command |a| below this (normalised command; 0 when idle)
REST_GYRO = 0.05      # rad/s: smoothed gyro norm below this (a drifting boat rocks: real rest p90 ~0.02 rad/s)
TILT_MIN_DEG = 1.0    # deg: a smaller rest-gravity tilt is reported but not applied (estimate scatter ~0.4 deg)


def rest_spans(log, min_s=REST_MIN_S, cmd=REST_CMD, gyro=REST_GYRO, dt=0.02, smooth_s=0.5):
    """[(t0, t1)]: no thruster command and a still gyro for >= ``min_s`` (the first/last 0.5 s of each idle stretch
    dropped: the hull is still settling)."""
    if 'imu' not in log or 'gyro' not in log['imu'].data or 'thrusters' not in log:
        return []
    I, th = log['imu'], log['thrusters']
    t0, t1 = max(I.t[0], th.t[0]), min(I.t[-1], th.t[-1])
    if t1 - t0 < min_s:
        return []
    t = np.arange(t0, t1, dt)
    a = np.asarray(th['a'], float)
    k = np.clip(np.searchsorted(th.t, t, side='right') - 1, 0, len(th.t) - 1)       # zero-order hold
    idle = np.all(np.abs(np.nan_to_num(a[k], nan=1.0)) < cmd, axis=1)
    gr = np.asarray(I['gyro'], float).reshape(len(I.t), -1)
    cols = [j for j in range(gr.shape[1]) if np.isfinite(gr[:, j]).mean() > 0.5]    # all-NaN channels left out
    if not cols:
        return []
    gi = S.interp(I.t, gr[:, cols], t)
    fin = np.all(np.isfinite(gi), axis=1)
    g = S.sg(S._fill(gi), max(5, int(round(smooth_s / dt)) | 1), dt)
    still = idle & fin & (np.linalg.norm(g, axis=1) < gyro)
    out, i, n = [], 0, len(t)
    while i < n:
        if not still[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and still[j + 1]:
            j += 1
        a0, b0 = t[i] + 0.5, t[j] - 0.5
        if b0 - a0 >= min_s:
            out.append((float(a0), float(b0)))
        i = j + 1
    return out


def _min_rotation(u, v):
    """Smallest rotation R with R u = v (unit vectors)."""
    u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
    c = float(np.dot(u, v))
    w = np.cross(u, v)
    sn = float(np.linalg.norm(w))
    if sn < 1e-12:
        return np.eye(3)
    k = w / sn
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + sn * Kx + (1 - c) * Kx @ Kx


def imu_tilt(log, pose=None, spans=None):
    """IMU mount roll/pitch (sensor -> body) from gravity at rest. Per rest span: the mean specific force f_s; the
    body expects f_b = R_pose^T (0, 0, -g) (level when the pose has no roll/pitch, e.g. a 2-D odometry). R = the
    smallest rotation taking the median f_s onto f_b (yaw is not observable from gravity). Hull trim at rest and a
    sensor tilt cannot be told apart; both are what the accelerometer reads, so both are corrected.
    Returns dict(roll, pitch (rad), sd (rad, per-span scatter / sqrt(n)), n_spans, f (m/s^2, median), R, deg) or None."""
    if 'imu' not in log or 'acc' not in log['imu'].data:
        return None
    I = log['imu']
    acc = np.asarray(I['acc'], float).reshape(len(I.t), -1)
    if acc.shape[1] < 3 or not all(np.isfinite(acc[:, j]).any() for j in range(3)):
        return None                                      # gravity needs all three axes
    spans = rest_spans(log) if spans is None else spans
    if not spans:
        return None
    pose = pose or next((n for n in (*EXTERNAL_POSE, 'odom') if n in log and 'rpy' in log[n].data), None)
    fs, fb = [], []
    for a, b in spans:
        sel = (I.t >= a) & (I.t <= b) & np.all(np.isfinite(acc), axis=1)
        if sel.sum() < 10:
            continue
        fs.append(np.mean(acc[sel], axis=0))
        rp = np.zeros(2)
        if pose is not None:
            P = log[pose]
            ps = (P.t >= a) & (P.t <= b)
            if ps.any():
                rp = np.nanmean(np.asarray(P['rpy'], float)[ps, :2], axis=0)
        Rb = S.rpy_to_R(np.array([rp[0], rp[1], 0.0]))
        fb.append(-Rb.T @ np.array([0.0, 0.0, S.G]))
    if not fs:
        return None
    fs, fb = np.array(fs), np.array(fb)
    R = _min_rotation(np.median(fs, axis=0), np.median(fb, axis=0))
    per = np.array([R_to_rpy(_min_rotation(u, v))[:2] for u, v in zip(fs, fb)])
    sd = np.std(per, axis=0) / np.sqrt(len(per)) if len(per) > 1 else np.full(2, np.nan)
    rpy = R_to_rpy(R)
    return dict(roll=float(rpy[0]), pitch=float(rpy[1]), sd=sd, n_spans=len(fs), f=np.median(fs, axis=0), R=R,
                deg=float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))),
                scatter_deg=np.degrees(np.percentile(per, 90, axis=0) - np.percentile(per, 10, axis=0)))


def tilt_words(tl, log=None):
    """The plain-words sensor-setup finding (``log``: to say why there is none)."""
    if tl is None:
        if log is not None:
            if 'imu' not in log or 'acc' not in log['imu'].data:
                return 'IMU tilt not measured: no accelerometer'
            acc = np.asarray(log['imu']['acc'], float).reshape(len(log['imu'].t), -1)
            miss = [ax for j, ax in enumerate('xyz') if j >= acc.shape[1] or not np.isfinite(acc[:, j]).any()]
            if miss:
                return f'IMU tilt not measured: accelerometer {"/".join(miss)} channel missing'
        return 'IMU tilt not measured: no rest span (>= 2 s still, no command) to measure gravity'
    r, p = np.degrees(tl['roll']), np.degrees(tl['pitch'])
    if tl['deg'] < TILT_MIN_DEG:
        return f'IMU level within {TILT_MIN_DEG:g} deg (roll {r:+.1f} / pitch {p:+.1f} deg from {tl["n_spans"]} rest spans)'
    return (f'IMU mounted tilted {r:+.1f} deg roll / {p:+.1f} deg pitch (from {tl["n_spans"]} rest spans); '
            'corrected')


def lever_arm(log, spec, R_mount=None, offsets=None, dt=0.02, smooth_s=0.4):
    """IMU lever arm (body FRD from the body origin) from IMU accel vs pose-derived accel (needs a 3-D pose)."""
    if 'imu' not in log or 'acc' not in log['imu'].data:
        return None
    src = next((n for n in EXTERNAL_POSE if n in log and 'pos' in log[n].data), None) or \
        ('odom' if 'odom' in log else None)
    if src is None:
        return None
    acc = np.asarray(log['imu']['acc'], float)
    gy = np.asarray(log['imu']['gyro'], float)
    win = max(5, int(round(smooth_s / dt)) | 1)
    t = _grid(log, ('imu', src), dt)
    tau = (offsets or {}).get(src, (0.0,))[0]
    _, Rd = S.mount(log, 'imu')
    Rm = Rd if R_mount is None else R_mount
    st = log[src]
    pos = S._fill(S.interp(st.t, st['pos'], t))
    e = S._fill(S.interp(st.t, np.unwrap(np.asarray(st['rpy'], float), axis=0), t))
    R = S.rpy_to_R(e)
    an = S.sg(pos, win, dt, deriv=2)
    a_ref = np.einsum('nji,nj->ni', R, an)
    f = S.sg(S._fill(S.interp(log['imu'].t, acc, t - tau)), win, dt)
    w = S.sg(S._fill(S.interp(log['imu'].t, gy, t - tau)), win, dt)
    cols_f = np.isfinite(acc).any(axis=0)
    cols_w = np.isfinite(gy).any(axis=0)
    if cols_f.all():
        f = f @ Rm.T
    if cols_w.all():
        w = w @ Rm.T
    w[:, ~cols_w] = 0.0
    planar = np.std(np.asarray(st['rpy'], float)[:, :2]) < 1e-6
    if planar:                       # no roll/pitch from the pose: keep the yaw signature only, r_z as described
        w[:, :2] = 0.0
    wd = S.sg(w, win, dt, deriv=1)
    gb = np.einsum('nji,j->ni', R, np.array([0.0, 0.0, S.G]))
    y = f + gb - a_ref                                   # = wd x r + w x (w x r) + bias
    rows, Xs, ys = [], [], []
    for k in range(3):
        if not cols_f[k]:
            continue
        if k == 2 and (planar or np.std(pos[:, 2]) < 1e-6):
            continue
        # row k of [wd]x r + [w]x[w]x r, as a linear map of r
        Xk = np.zeros((len(t), 3))
        for c in range(3):
            ec = np.zeros(3)
            ec[c] = 1.0
            Xk[:, c] = (np.cross(wd, ec) + np.cross(w, np.cross(w, ec)))[:, k]
        B = np.zeros((len(t), 3))
        B[:, k] = 1.0
        Xs.append(np.column_stack([Xk, B]))
        ys.append(y[:, k])
        rows.append(k)
    if not Xs:
        return None
    m = slice(win, -win)
    X = np.vstack([x[m] for x in Xs])
    Y = np.concatenate([yy[m] for yy in ys])
    lever_d, _ = S.mount(log, 'imu')
    if planar:                       # r_z fixed at the described value
        Y = Y - X[:, 2] * lever_d[2]
        X = X.copy()
        X[:, 2] = 0.0
    c, *_ = np.linalg.lstsq(X, Y, rcond=None)
    e_ = Y - X @ c
    s2 = float(e_ @ e_) / max(len(Y) - 6, 1)
    cov = np.linalg.pinv(X.T @ X) * s2 * win                # correlated residuals over the filter window
    sd = np.sqrt(np.maximum(np.diag(cov)[:3], 0))
    if planar:
        c[2] = lever_d[2]
        sd[2] = float('nan')
    # the description's lever is from the body origin; the pose point is the body origin
    return c[:3], sd, lever_d, src


def _heading_track(log, dt=0.1):
    """Heading source (compass if logged, else the odometry yaw that fuses it) and the integrated gyro on a grid of
    step ``dt``: dict(t, psi, psi_g (integrated Euler yaw rate, starts at 0), psid, ph, th, src, ok (both streams
    present without a gap)) or None."""
    if 'imu' not in log or 'gyro' not in log['imu'].data or not np.isfinite(np.asarray(log['imu']['gyro'])[:, 2]).any():
        return None
    if 'mag' in log and 'm' in log['mag'].data:
        src = 'mag'
        t = _grid(log, ('imu', 'mag', 'odom') if 'odom' in log else ('imu', 'mag'), dt)
        _, Rm = S.mount(log, 'mag')
        mb = S.interp(log['mag'].t, log['mag']['m'], t) @ Rm.T
        e = S._fill(S.interp(log['odom'].t, np.unwrap(log['odom']['rpy'], axis=0), t)) if 'odom' in log \
            else np.zeros((len(t), 3))
        ph, th = e[:, 0], e[:, 1]
        mx = mb[:, 0] * np.cos(th) + mb[:, 1] * np.sin(ph) * np.sin(th) + mb[:, 2] * np.cos(ph) * np.sin(th)
        my = mb[:, 1] * np.cos(ph) - mb[:, 2] * np.sin(ph)
        psi = np.arctan2(-my, mx)
        ok = S.gap_ok(log['mag'].t, t, HCONS_MAX_GAP)
    elif 'odom' in log:
        src = 'odom yaw'
        t = _grid(log, ('imu', 'odom'), dt)
        e = S._fill(S.interp(log['odom'].t, np.unwrap(log['odom']['rpy'], axis=0), t))
        psi = e[:, 2]
        ph, th = e[:, 0], e[:, 1]
        ok = S.gap_ok(log['odom'].t, t, HCONS_MAX_GAP)
    else:
        return None
    if len(t) < 3:
        return None
    # integrate the Euler yaw rate on the IMU's own samples (trapezoid), then sample on the grid
    ti = log['imu'].t
    gi = np.asarray(log['imu']['gyro'], float)
    ok &= S.gap_ok(ti, t, HCONS_MAX_GAP)
    phi_i, th_i = np.interp(ti, t, ph), np.interp(ti, t, th)
    gi = np.where(np.isfinite(gi), gi, 0.0)
    psid_i = (gi[:, 1] * np.sin(phi_i) + gi[:, 2] * np.cos(phi_i)) / np.cos(th_i)
    psi_i = np.concatenate([[0.0], np.cumsum(0.5 * (psid_i[1:] + psid_i[:-1]) * np.diff(ti))])
    return dict(t=t, psi=psi, psi_g=np.interp(t, ti, psi_i), psid=np.interp(t, ti, psid_i), ph=ph, th=th, src=src,
                ok=ok & np.isfinite(psi))


# Compass (or compass-fused odometry yaw) against the integrated gyro, with no position: over a short window the
# gyro integrates to the heading change within its bias (a constant rate, removed per window) and scale error, so
# what is left is the compass's own wander -- a pool distortion swings it by tens of degrees as the vehicle moves
# (ArduSub reports 41-45 deg near rebar), an undisturbed compass by its noise and the EKF's smoothing.
HCONS_WIN_S = 20.0              # window (s, half overlap); a pool crossing takes 10-30 s
HCONS_MIN_VALID = 0.9           # a window is used when this fraction of it has both streams without a gap
HCONS_MAX_GAP = 0.5             # s: longer gaps in either stream break the integration
HCONS_DEG = 3.0                 # deg: flag when the 90th percentile of the per-window detrended RMS exceeds it


def heading_consistency(log, dt=0.1, win_s=HCONS_WIN_S):
    """Per-window RMS (deg) of compass heading minus integrated gyro after a per-window offset and rate (gyro bias);
    dict(p90_deg, median_deg, n_windows, src, worst_t (s, centre of the worst window)) or None."""
    hk = _heading_track(log, dt)
    if hk is None:
        return None
    t, ok = hk['t'], hk['ok']
    r = np.unwrap(_wrap(hk['psi'] - hk['psi_g']))
    rms, cen = [], []
    a = t[0]
    while a + win_s <= t[-1] + 1e-9:
        m = (t >= a) & (t < a + win_s)
        if m.sum() >= 10 and ok[m].mean() >= HCONS_MIN_VALID:
            mm = m & ok
            # a clock step or reset inside the window breaks the integration: unwrap the residual locally
            rr = np.unwrap(r[mm])
            X = np.column_stack([np.ones(mm.sum()), t[mm] - a])
            c, *_ = np.linalg.lstsq(X, rr, rcond=None)
            rms.append(float(np.sqrt(np.mean((rr - X @ c) ** 2))))
            cen.append(a + 0.5 * win_s)
        a += 0.5 * win_s
    if not rms:
        return None
    rms = np.degrees(np.array(rms))
    return dict(p90_deg=float(np.percentile(rms, 90)), median_deg=float(np.median(rms)), n_windows=len(rms),
                src=hk['src'], worst_t=float(cen[int(np.argmax(rms))] - t[0]))


def heading(log, spec, dt=0.1, poly=True):
    """Heading source (compass if logged, else the odometry yaw) vs the integrated gyro and vs the course over ground.
    Returns a dict or None."""
    hk = _heading_track(log, dt)
    if hk is None:
        return None
    out = {}
    t, psi, psi_g, psid, ph, th, src = (hk[k] for k in ('t', 'psi', 'psi_g', 'psid', 'ph', 'th', 'src'))
    pstream = next((n for n in ('optical', 'mocap', 'odom', 'gnss') if n in log and 'pos' in log[n].data), None)
    r = np.unwrap(_wrap(psi - psi_g))
    tt = (t - t[0]) / max(t[-1] - t[0], 1e-9)
    cols, names = [np.ones(len(t)), tt], ['offset', 'drift']
    if pstream is not None and poly:
        p = S._fill(S.interp(log[pstream].t, np.asarray(log[pstream]['pos'], float)[:, :2], t))
        sc = np.maximum(p.std(axis=0), 1e-6)
        x, y = (p[:, 0] - p[:, 0].mean()) / sc[0], (p[:, 1] - p[:, 1].mean()) / sc[1]
        if np.ptp(p[:, 0]) > 0.5 and np.ptp(p[:, 1]) > 0.5:
            cols += [x, y, x * x, x * y, y * y]
            names += ['x', 'y', 'xx', 'xy', 'yy']
    X = np.column_stack(cols)
    c, *_ = np.linalg.lstsq(X, r, rcond=None)
    e_ = r - X @ c
    n_eff = max(len(t) * dt / 5.0, 3.0)                  # residual correlation ~5 s (EKF, bias walk)
    s2 = float(e_ @ e_) / max(len(t) - X.shape[1], 1)
    cov = np.linalg.pinv(X.T @ X) * s2 * len(t) / n_eff
    out.update(source=src, gyro_drift_deg=float(np.degrees(c[1])), resid_deg=float(np.degrees(np.sqrt(s2))))
    if len(names) > 2:
        spat = X[:, 2:] @ c[2:]
        cs = c[2:]
        Cs = cov[2:, 2:]
        chi2 = float(cs @ np.linalg.solve(Cs + 1e-12 * np.eye(len(cs)), cs))
        out.update(distortion_pp_deg=float(np.degrees(np.ptp(spat))), distortion_chi2=chi2, distortion_dof=len(cs),
                   pose=pstream)
    # heading vs course over ground (moving straight, fast enough)
    vs = next((n for n in ('gnss', 'optical', 'mocap', 'odom') if n in log and 'pos' in log[n].data), None)
    if vs is not None and spec is not None and getattr(spec, 'hull', '') == 'surface':
        p = S._fill(S.interp(log[vs].t, np.asarray(log[vs]['pos'], float)[:, :2], t))
        v = S.sg(p, max(5, int(round(1.0 / dt)) | 1), dt, deriv=1)
        sp = np.linalg.norm(v, axis=1)
        m = (sp > 0.3) & (np.abs(psid) < 0.1)
        if 'odom' in log and 'lin' in log['odom'].data:      # moving forward per the stack's body velocity
            lin = S._fill(S.interp(log['odom'].t, log['odom']['lin'], t))
            m &= (lin[:, 0] > 0.25) & (np.abs(lin[:, 1]) < 0.2 * lin[:, 0])
        if m.sum() > 30:
            chi = np.arctan2(v[:, 1], v[:, 0])
            d = _wrap(psi[m] - chi[m])
            out.update(course_bias_deg=float(np.degrees(np.median(d))),
                       course_sd_deg=float(np.degrees(1.4826 * np.median(np.abs(d - np.median(d))))),
                       course_n=int(m.sum()), course_src=vs)
    return out


def check_sensors(log, spec, res=None, mount_deg=3.0, lever_m=0.05, clock_s=0.05, distortion_deg=5.0):
    """All sensor checks; ``res`` (a hydroid.check.thrusters result) adds the command -> motion delay (the onset
    delay profiled in the column fit: stack, ESC dead time and the command stream's clock together)."""
    rep = SensorReport()
    if res is not None and 'fit' in res.meta:
        f = res.meta['fit']
        prof = {k: v for k, v in f.profile.items() if k[1] == f.lag and k[2] == f.shape}
        rep.items.append(Item('command -> motion delay', f.delay, None,
                              note=f's (onset, from the column fit; thrust lag {f.lag:.2f} s; '
                                   f'{len(prof)} delays profiled)'))
    off = clock_offsets(log)
    for name, (tau, sd, c, ax) in off.items():
        rep.items.append(Item(f'clock {name} vs imu', tau, sd, flag=bool(abs(tau) > clock_s and c > 0.5),
                              note=f's (pose stamped late if > 0; {ax} rate, corr {c:.2f})'))
    mr = mount_rotation(log, off)
    if mr is not None:
        rpy, sd, ang, err, src, npairs = mr
        rep.items.append(Item('imu mount error', np.degrees(err), np.degrees(sd), flag=bool(ang > mount_deg),
                              note=f'deg rpy ({ang:.1f} deg total; vs {src}'
                                   f'{", not independent of the IMU" if src == "odom" else ""})'))
    tl = imu_tilt(log)
    if tl is not None:
        rep.items.append(Item('imu tilt (rest gravity)', np.degrees([tl['roll'], tl['pitch']]), np.degrees(tl['sd']),
                              flag=bool(tl['deg'] > mount_deg), note=tilt_words(tl)))
    la = lever_arm(log, spec, offsets=off)
    if la is not None:
        r, sd, rd, src = la
        d = float(np.linalg.norm(r - rd))
        rep.items.append(Item('imu lever arm', r, sd, flag=bool(d > lever_m and d > 3 * np.linalg.norm(np.nan_to_num(sd))),
                              note=f'm (described {np.round(rd, 2).tolist()}; vs {src})'))
    hd = heading(log, spec)
    if hd is not None:
        if 'distortion_pp_deg' in hd:
            flag = hd['distortion_pp_deg'] > distortion_deg and hd['distortion_chi2'] > 4 * hd['distortion_dof']
            rep.items.append(Item('heading distortion (position-dependent)', hd['distortion_pp_deg'], None, flag=bool(flag),
                                  note=f'deg peak-to-peak over the visited area ({hd["source"]} vs gyro, '
                                       f'chi2 {hd["distortion_chi2"]:.0f}/{hd["distortion_dof"]})'))
        if 'course_bias_deg' in hd and hd['course_sd_deg'] < 15:
            rep.items.append(Item('heading vs course over ground', hd['course_bias_deg'], hd['course_sd_deg'],
                                  flag=bool(abs(hd['course_bias_deg']) > 10),
                                  note=f'deg ({hd["course_n"]} straight samples, {hd["course_src"]}; includes sideslip)'))
        rep.items.append(Item('gyro heading drift', hd['gyro_drift_deg'], None, note='deg over the log'))
    hc = heading_consistency(log)
    if hc is not None:
        flag = hc['p90_deg'] > HCONS_DEG
        rep.items.append(Item('heading vs integrated gyro', hc['p90_deg'], None, flag=bool(flag),
                              note=(f'deg ({hc["src"]} minus integrated gyro, per {HCONS_WIN_S:g} s window after its '
                                    f'offset and gyro bias: 90th percentile of {hc["n_windows"]} windows, median '
                                    f'{hc["median_deg"]:.1f}' +
                                    (f'; the heading source wanders against the gyro (compass distortion or '
                                     f'interference, or a heading aid / gyro that drifts; worst around t = '
                                     f'{hc["worst_t"]:.0f} s): heading-based velocities and the yaw model inherit '
                                     f'it' if flag else '') + ')')))
    return rep
