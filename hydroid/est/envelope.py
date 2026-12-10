"""The operating envelope a fit has seen, and whether a prediction leaves it.

A fitted model is trustworthy where its data was: a boat fitted on short manual holds (|u| p95 0.44 m/s) and asked to
cruise at 1 m/s extrapolates its drag law (November bags, LOG 12-06). ``of(log, segments)`` summarises the body
velocity (odometry twist, else the pose differentiated) and the per-thruster efforts inside the fit segments: robust
ranges (low/high percentiles) and the time spent in sustained conditions. ``check(env, nu, a)`` gives the fraction of a
query trajectory outside those ranges (with a margin) and which axes are out, so a report can say "outside the fitted
envelope: surge 0.95 m/s > 0.52 seen" instead of a silent extrapolation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

AXES = ('u', 'v', 'r')
BINS = np.array([-1.0, -0.6, -0.35, -0.15, -0.05, 0.05, 0.15, 0.35, 0.6, 1.0])   # effort bins for held coverage
MIN_HELD_S = 10.0     # a held effort bin with less fitted time than this counts as not covered


@dataclass
class Envelope:
    lo: np.ndarray                    # (3,) u, v, r low percentile (m/s, m/s, rad/s)
    hi: np.ndarray                    # (3,) high percentile
    a_lo: np.ndarray                  # (n_thr,) effort low percentile
    a_hi: np.ndarray                  # (n_thr,) effort high percentile
    sustained_s: dict = field(default_factory=dict)   # {'u>0.5hi': s, ...} time near the edges, held >= hold_s
    seconds: float = 0.0
    q: float = 2.0
    held: np.ndarray = None           # (n_thr, len(BINS)-1) seconds each thruster HELD an effort in each bin (>= hold_s)

    def words(self):
        r = [f'fit envelope ({self.seconds:.0f} s, {self.q:g}-{100 - self.q:g} percentiles): ' + ', '.join(
            f'{ax} {lo:+.2f}..{hi:+.2f}' for ax, lo, hi in zip(AXES, self.lo, self.hi))]
        r.append('  efforts: ' + ', '.join(f'{lo:+.2f}..{hi:+.2f}' for lo, hi in zip(self.a_lo, self.a_hi)))
        if self.held is not None:
            thin = [f'{BINS[j]:+.2f}..{BINS[j + 1]:+.2f}' for j in range(len(BINS) - 1)
                    if self.held[:, j].min() < MIN_HELD_S and not (BINS[j] < 0 < BINS[j + 1])]
            if thin:
                r.append('  efforts never held long (< %g s on some thruster): %s' % (MIN_HELD_S, ', '.join(thin)))
        if self.sustained_s:
            r.append('  sustained near the edges: ' + ', '.join(f'{k} {v:.0f} s' for k, v in self.sustained_s.items()))
        return r


def _nu(log, t):
    od = log['odom']
    if 'lin' in od.data and 'ang' in od.data and np.abs(od['lin'][:, :2]).max() > 0.05:
        return np.column_stack([np.interp(t, od.t, od['lin'][:, 0]), np.interp(t, od.t, od['lin'][:, 1]),
                                np.interp(t, od.t, od['ang'][:, 2])])
    # pose only: differentiate (0.5 s central differences) and rotate into the body frame
    p = np.column_stack([np.interp(t, od.t, od['pos'][:, i]) for i in range(2)])
    yaw = np.unwrap(np.interp(t, od.t, np.unwrap(od['rpy'][:, 2])))
    dt = np.gradient(t)
    k = max(1, int(round(0.25 / np.median(dt))))
    dp = (np.roll(p, -k, 0) - np.roll(p, k, 0)) / (2 * k * dt[:, None])
    dy = (np.roll(yaw, -k) - np.roll(yaw, k)) / (2 * k * dt)
    dp[:k] = dp[k]
    dp[-k:] = dp[-k - 1]
    dy[:k] = dy[k]
    dy[-k:] = dy[-k - 1]
    c, s = np.cos(yaw), np.sin(yaw)
    return np.column_stack([c * dp[:, 0] + s * dp[:, 1], -s * dp[:, 0] + c * dp[:, 1], dy])


def _held(x, dt, hold_s):
    """Seconds spent in runs of True at least hold_s long."""
    tot, run = 0.0, 0.0
    for b in x:
        if b:
            run += dt
        else:
            tot += run if run >= hold_s else 0.0
            run = 0.0
    return tot + (run if run >= hold_s else 0.0)


def of(log, segments=None, dt=0.1, q=2.0, hold_s=3.0):
    """Envelope of the log inside ``segments`` [(t0, t1)] (default: meta['segments'], else the odometry span)."""
    if segments is None:
        segments = [(s['t0'], s['t1']) for s in log.meta.get('segments') or []] or [tuple(log['odom'].t[[0, -1]])]
    t = np.concatenate([np.arange(a, b, dt) for a, b in segments if b > a])
    nu = _nu(log, t)
    th = log['thrusters']
    idx = np.clip(np.searchsorted(th.t, t, side='right') - 1, 0, len(th.t) - 1)
    a = np.asarray(th['a'], float)[idx]
    lo, hi = np.percentile(nu, q, axis=0), np.percentile(nu, 100 - q, axis=0)
    sus = {}
    for i, ax in enumerate(AXES):
        sus[f'{ax}>{0.5 * hi[i]:.2f}'] = _held(nu[:, i] > 0.5 * hi[i], dt, hold_s)
        sus[f'{ax}<{0.5 * lo[i]:.2f}'] = _held(nu[:, i] < 0.5 * lo[i], dt, hold_s)
    held = np.zeros((a.shape[1], len(BINS) - 1))
    steady = np.zeros_like(a, bool)
    k = max(1, int(round(1.0 / dt)))
    steady[k:] = np.abs(a[k:] - a[:-k]) < 0.03                 # effort unchanged over 1 s
    for i in range(a.shape[1]):
        b = np.clip(np.searchsorted(BINS, a[:, i], side='right') - 1, 0, len(BINS) - 2)
        for j in range(len(BINS) - 1):
            held[i, j] = _held(steady[:, i] & (b == j), dt, hold_s)
    return Envelope(lo, hi, np.percentile(a, q, axis=0), np.percentile(a, 100 - q, axis=0), sus, float(len(t) * dt), q,
                    held)


def check(env, nu, a=None, margin=0.15):
    """(fraction of samples outside, {axis: largest excursion}) for a query (nu (N,3), optional efforts (N,n)).
    ``margin``: allowed excursion as a fraction of each range's width."""
    nu = np.atleast_2d(np.asarray(nu, float))
    w = np.maximum(env.hi - env.lo, 1e-6)
    lo, hi = env.lo - margin * w, env.hi + margin * w
    out = (nu < lo) | (nu > hi)
    worst = {}
    for i, ax in enumerate(AXES):
        if out[:, i].any():
            ex = np.where(nu[:, i] > hi[i], nu[:, i], np.where(nu[:, i] < lo[i], nu[:, i], np.nan))
            worst[ax] = float(ex[np.nanargmax(np.abs(ex))])
    bad = out.any(axis=1)
    if a is not None:
        a = np.atleast_2d(np.asarray(a, float))
        wa = np.maximum(env.a_hi - env.a_lo, 1e-6)
        oa = (a < env.a_lo - margin * wa) | (a > env.a_hi + margin * wa)
        if oa.any():
            worst['effort'] = float(np.abs(a[oa]).max())
        bad = bad | oa.any(axis=1)
        if env.held is not None:                                # a query holding an effort the fit never held
            k = max(1, min(len(a) - 1, 10))
            st = np.zeros_like(a, bool)
            st[k:] = np.abs(a[k:] - a[:-k]) < 0.03
            b = np.clip(np.searchsorted(BINS, a, side='right') - 1, 0, len(BINS) - 2)
            thin = env.held[np.arange(a.shape[1])[None, :], b] < MIN_HELD_S
            centre = (BINS[b] < 0) & (BINS[b + 1] > 0)
            hq = (st & thin & ~centre).any(axis=1)
            if hq.mean() > 0.3:
                worst['held_effort'] = float(np.abs(a[hq]).mean())
                bad = bad | hq
    return float(bad.mean()), worst
