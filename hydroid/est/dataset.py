"""From a Log to fixed-rate arrays the estimator uses: body velocities and their derivatives, commands, segments.

Velocities are smoothed and differentiated with a Savitzky-Golay filter (window ``smooth_s``); samples near gaps
(odometry silent for more than ``max_gap`` s) and near segment edges are masked out rather than interpolated.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import savgol_filter

from ..model.planar import wrap


@dataclass
class Dataset:
    t: np.ndarray
    dt: float
    pos: np.ndarray                # (N,2) world
    psi: np.ndarray                # (N,)
    nu: np.ndarray                 # (N,3) u v r (smoothed)
    nud: np.ndarray                # (N,3)
    thr: np.ndarray = None         # (N,n) per-thruster command, or None
    body: np.ndarray = None        # (N,6) body effort, or None
    seg: np.ndarray = None         # (N,) segment id (-1 none)
    valid: np.ndarray = None       # (N,) usable for fitting
    still: np.ndarray = None       # (N,) zero command long enough for the vehicle to coast to rest
    vert: dict = None              # w, wd, z, phi, theta, p, q, pd, qd (submerged only)
    volt: np.ndarray = None
    segments: list = None          # meta['segments'] from the log
    win: int = 1                   # smoothing window (samples) applied to velocities; regressors get the same
    steer: np.ndarray = None       # (N, n_steered) measured azimuth angles (rad), or None
    surfaces: np.ndarray = None    # (N, n_surfaces) measured surface deflections (rad), or None
    weight: np.ndarray = None      # (N,) fit weight from the quality labels (hydroid.quality), or None (all 1)
    label: np.ndarray = None       # (N,) quality label index (0 trusted, 1 degraded, 2 suspect, 3 invalid), or None

    def smooth(self, x):
        """The velocity filter, for command regressors (equation error needs both sides filtered alike)."""
        return _sg(np.asarray(x, float), self.win, self.dt)

    def __len__(self):
        return len(self.t)


def _sg(y, win, dt, deriv=0):
    n = len(y)
    w = min(win, n - (1 - n % 2))
    if w < 5:
        return np.gradient(y, dt, axis=0) if deriv else y
    w += 1 - w % 2
    return savgol_filter(y, w, 3 if w > 5 else 2, deriv=deriv, delta=dt, axis=0, mode='interp')


def _gap_mask(ts, t, max_gap):
    idx = np.clip(np.searchsorted(ts, t), 1, len(ts) - 1)
    gap = ts[idx] - ts[idx - 1]
    near = np.minimum(np.abs(t - ts[idx - 1]), np.abs(ts[idx] - t))
    return (gap <= max_gap) | (near <= 0.5 * max_gap)


FINITE_STREAMS = ('odom', 'imu', 'depth', 'mag', 'battery')   # sensor streams whose non-finite rows are dropped


def finite(log, streams=FINITE_STREAMS):
    """``log`` with every row of a sensor stream that holds a non-finite value (NaN/inf in any field column that is
    finite elsewhere; a driver glitch) dropped, so the row is a gap to everything downstream (velocity masking here,
    the quality labels' gap evidence, the PEM grid). The same Log object when nothing is dropped;
    ``meta['dropped_nonfinite']`` counts the rows dropped per stream."""
    drop = {}
    for name in streams:
        if name not in log:
            continue
        s = log[name]
        ok = np.ones(len(s.t), bool) & np.isfinite(s.t)
        for k, v in s.data.items():
            v = np.asarray(v)
            if v.dtype.kind in 'fc' and len(s.t):
                fin = np.isfinite(v.reshape(len(s.t), -1))
                fin = fin[:, fin.any(axis=0)]          # a column that is never finite is absent, not a glitch
                ok &= np.all(fin, axis=1)
        if not ok.all():
            drop[name] = ok
    if not drop:
        return log
    from ..log import Log, Stream
    st = dict(log.streams)
    for name, ok in drop.items():
        s = log[name]
        st[name] = Stream(s.t[ok], {k: np.asarray(v)[ok] for k, v in s.data.items()})
    meta = dict(log.meta)
    meta['dropped_nonfinite'] = {**meta.get('dropped_nonfinite', {}), **{n: int((~ok).sum()) for n, ok in drop.items()}}
    return Log(meta, st)


def build(log, dt=0.05, smooth_s=0.6, max_gap=0.3, settle_s=3.0, labels=None):
    """``labels`` (hydroid.quality.Labels): samples in suspect / invalid windows are not valid (suspect data is for
    checks only), degraded samples carry their down-weight in ``weight`` (the fit scales their rows by sqrt(weight)).
    Non-finite sensor samples are dropped first (``finite``): they become gaps, masked like any other."""
    log = finite(log)
    if 'odom' not in log:
        raise ValueError('the log has no odometry')
    t0, t1 = log.span()
    t = np.arange(t0, t1, dt)
    od = log['odom']
    pos = log.interp('odom', 'pos', t)[:, :2]
    rpy = log.interp('odom', 'rpy', t, angle=True)
    lin = log.interp('odom', 'lin', t)
    ang = log.interp('odom', 'ang', t)
    win = max(5, int(round(smooth_s / dt)))
    nu_raw = np.column_stack([lin[:, 0], lin[:, 1], ang[:, 2]])
    nu = _sg(nu_raw, win, dt)
    nud = _sg(nu_raw, win, dt, deriv=1)
    valid = _gap_mask(od.t, t, max_gap)
    thr = log.interp('thrusters', 'a', t, hold=True) if 'thrusters' in log else None
    # the vehicle's own applied command (e.g. a mux output) beats what was asked of it, when tapped
    src = 'body_applied' if 'body_applied' in log else 'body'
    body = log.interp(src, 'e', t, hold=True) if src in log else None
    seg = np.round(log.interp('marks', 'id', t, hold=True)).astype(int) if 'marks' in log else np.full(len(t), -1)
    # (segment changes are NOT masked: command steps are where delay, lag and added mass show)
    # 'still': no command for settle_s
    cmd = thr if thr is not None else body
    if cmd is not None:
        quiet = np.all(np.abs(cmd) < 1e-3, axis=1)
        run = np.zeros(len(t))
        for i in range(len(t)):
            run[i] = run[i - 1] + dt if (i and quiet[i]) else (dt if quiet[i] else 0.0)
        still = run >= settle_s
    else:
        still = np.zeros(len(t), bool)
    vert = None
    if 'depth' in log or np.any(np.abs(lin[:, 2]) > 0):
        z = log.interp('depth', 'z', t) if 'depth' in log else log.interp('odom', 'pos', t)[:, 2]
        w = _sg(lin[:, 2], win, dt)
        vert = dict(z=z, w=w, wd=_sg(lin[:, 2], win, dt, 1), phi=rpy[:, 0], theta=rpy[:, 1],
                    p=_sg(ang[:, 0], win, dt), q=_sg(ang[:, 1], win, dt),
                    pd=_sg(ang[:, 0], win, dt, 1), qd=_sg(ang[:, 1], win, dt, 1))
    volt = log.interp('battery', 'v', t) if 'battery' in log else None
    steer = log.interp('steer', 'a', t) if 'steer' in log else None    # measured angles: interpolated
    weight = label = None
    if labels is not None:
        label = labels.label_at(t)
        weight = labels.weight_at(t)
        valid = valid & (weight > 0)
    return Dataset(t, dt, pos, wrap(rpy[:, 2]), nu, nud, thr, body, seg, valid, still, vert, volt,
                   log.meta.get('segments'), win, steer,
                   log.interp('surfaces', 'a', t) if 'surfaces' in log else None, weight, label)


def current_from_still(ds, min_s=3.0):
    """World drift velocity (2,) during still stretches: an initial guess of the current (it also contains any
    body-fixed bias push, which the fit separates using heading changes)."""
    m = ds.still & ds.valid
    if m.sum() * ds.dt < min_s:
        return np.zeros(2)
    c, s = np.cos(ds.psi[m]), np.sin(ds.psi[m])
    u, v = ds.nu[m, 0], ds.nu[m, 1]
    return np.array([np.mean(c * u - s * v), np.mean(s * u + c * v)])
