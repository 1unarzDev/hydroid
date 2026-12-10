"""Thruster effect columns from motion, by equation-error regression (Doniec, Detweiler & Rus, ISER 2010, extended to
6-DOF, mixed driving and a profiled delay).

Per measured body row i (X Y Z K M N at the CG):

    acc_i(t) = sum_j b_ij u_j(t)  +  sum_k c_ik phi_k(t)  +  e_i(t)

  u_j      the description's thrust of channel j in N (``spec.actuators().thrust``: k s(a), s the propeller law with
           the described deadband), delayed by d, through a first-order lag tau and the measured side's smoothing
  phi_k    nuisance: constant + slow cosines (IMU bias walk, current, attitude error in the gravity removal), body
           velocities, |v|v, velocity products (damping, added-mass Coriolis), sin roll / sin pitch (restoring)
  b_.j     channel j's effect column: body acceleration per newton of described thrust. The description predicts
           b_.j = D A_.j (A = ``spec.allocation()``, D = diag of inverse effective inertias, unknown).

Thrust depends on the flow through the propeller: with inflow V_a along the thruster axis (vehicle speed plus
rotation at the thruster, in the thrust direction) a propeller with a linear K_T(J) gives
T = T_0 - sqrt(|T_0| T_max) V_a / V_0 (Fossen 2011 eqs. 6.103-6.105; T_max the described thrust at full command,
V_0 = J_0 n_max D the inflow speed that cancels full thrust), so u_j carries that loss with V_0 profiled per direction
(forward / reverse) and left out (V_0 = inf) unless the data ask for it (opt-in, INFLOW_V0; check.thrusters instead
cross-checks every verdict on the low-speed samples). The body velocity comes from a pose / odometry estimator whose
heading may be off, and the error drifts (a distorted compass rotates a GPS velocity into the wrong body axes; the
owner's boat logged sideslips of +37 .. -21 deg in pure surge on one day). The IMU accelerations do not see it, so
the offset is measured per window from straight runs (``velocity_heading``) and the velocity de-rotated when that
explains the motion better (MIN_GAIN).

The delay, lag and thrust-law exponent are profiled on a grid (weighted RSS); IRLS Huber weights take out wall bumps and spikes; the
column covariance is heteroscedasticity-and-autocorrelation consistent (Newey-West, Bartlett weights), since the
smoothed residuals are correlated over the filter window and longer.

The same regression works for per-thruster pulses (one channel at a time: columns nearly orthogonal) and for ordinary
manual or closed-loop logs (all channels mixed): only the conditioning differs, and the covariance says so.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import signals as S

DELAYS = np.round(np.arange(0.0, 0.82, 0.02), 3)
LAGS = (0.05, 0.15, 0.3)
SHAPES = (1.0, 1.5, 2.0)          # thrust-law exponent grid (2 = the description's propeller law)
NULL_REL = 0.03                 # relative eigenvalue of the command Gram matrix below which a combination is 'unexcited'
MAX_COS = 20                    # at most this many slow cosines (long concatenated logs)
SLOW_PERIOD_S = 40.0            # nuisance cosines down to this period (bias walk, current, attitude error)
# zero-thrust inflow speed grid (m/s; T200 3.5 at full rpm, J0 0.78). Off by default: on the benchmark worlds (which
# do have inflow loss) the profiled term made healthy owner_cat manual runs read derated / misoriented (FA 1/15 ->
# 3/15 on dev seeds 0-9) -- the velocity nuisance terms already absorb most of the loss and the extra interaction
# bends the columns. Opt in with fit_columns(inflow_grid=INFLOW_GRID).
INFLOW_V0 = (np.inf,)
INFLOW_GRID = (np.inf, 8.0, 4.0, 2.5, 1.5)
HEADING_WIN_S = 20.0            # velocity-heading windows (s, half overlap): the offset drifts within a session
HEADING_MIN_CONC = 0.8          # a window's estimate is used when its slip directions agree (resultant length)
HEADING_SPREAD_DEG = 30.0       # offsets spanning more than this across windows: "odometry heading unreliable"
MIN_GAIN = 0.005                # relative RSS drop a profiled refinement (per-class delay, inflow, heading) must buy
# External force fixed in the pool (current, wind, a tether to the deck, a wall): in body axes it turns with the
# heading (cos / sin yaw) and, for a tether or wall, grows with the distance from where it pulls (the body-axes
# projection of the world position). The constant and slow cosines only take out a force fixed in BODY axes; a pool-
# fixed one correlates with the commands that drive the vehicle into it (a taut tether read as two misoriented
# thrusters in the adversary tank run). Its regressors join the nuisance when they lower the profile RSS by EXT_GAIN.
# Only a dominant force: on the detection dev logs the terms take 5-34 % of the RSS of healthy pulse logs (heading
# and drift move with the pulsed thruster) and, admitted at 5 %, cost reversed detections and added false alarms
# (dev sweep 0.05 / 0.1 / 0.2 / off); the check's 'unexplained' answer covers the weaker cases.
EXT_GAIN = 0.5


@dataclass
class ColumnFit:
    B: np.ndarray                  # (6, n) effect columns (acc per N of described thrust); NaN on unmeasured rows
    cov: np.ndarray                # (n, 6, 6) covariance per column (diagonal across rows; rows fitted separately)
    crow: np.ndarray               # (6, n, n) covariance of each row across channels (mixed driving correlates them)
    rows: tuple
    delay: float
    lag: float
    shape: float                   # profiled thrust-law exponent
    sd: np.ndarray                 # (6,) residual sd per row
    profile: dict                  # (delay, lag) -> normalised RSS
    n_samples: int
    excitation: np.ndarray         # (n,) RMS of each thruster's regressor over the used samples (N)
    sig: S.Signals = field(repr=False, default=None)
    coef: dict = field(repr=False, default_factory=dict)   # row -> full coefficient vector (columns then nuisance)
    meta: dict = field(default_factory=dict)
    null: np.ndarray = None        # (k, n) unit channel combinations the commands never excited (in column units)
    delays: np.ndarray = None      # (n,) per-channel delay (s): thruster classes differ (ESC dead time 0.1-0.6 s)
    lags: np.ndarray = None        # (n,) per-channel lag (s)
    inflow: tuple = (np.inf, np.inf)   # profiled zero-thrust inflow speed V_0 (m/s), forward / reverse thrust
    yaw_offset: float = 0.0        # median heading offset of the velocity estimate (rad; sig.nu is de-rotated)

    @property
    def n(self):
        return self.B.shape[1]


def thrust(spec, a, p=2.0):
    """Described thrust (N) per channel for commands a (N, n), with the propeller-law exponent ``p`` (2 = the
    description's a|a|; the real curve of an ESC + motor lies between quadratic at low duty and near-linear at high
    duty, so the exponent is profiled like the delay). Thrusters with a measured table keep their table."""
    act = spec.actuators()
    a = np.clip(a, -1.0, 1.0)
    if p == 2.0:
        return act.thrust(a)
    s = np.where(np.abs(a) > act.deadband, np.sign(a) * np.abs(a) ** p, 0.0)
    if act.table is not None:
        s2 = act.shape(a)
        for j, tb in enumerate(act.table):
            if tb is not None:
                s[..., j] = s2[..., j]
    return np.where(s >= 0, act.kf, act.kr) * s


def shift_lag(u, dt, delay, lag):
    """u delayed by ``delay`` (s, linear interpolation between samples) through a first-order lag ``lag`` (s).
    ``delay`` and ``lag`` may be per-column arrays (u 2-D)."""
    if np.ndim(delay) or np.ndim(lag):
        out = np.empty_like(u)
        dd = np.broadcast_to(np.asarray(delay, float), (u.shape[1],))
        ll = np.broadcast_to(np.asarray(lag, float), (u.shape[1],))
        for j in range(u.shape[1]):
            out[:, j] = shift_lag(u[:, j], dt, float(dd[j]), float(ll[j]))
        return out
    n = len(u)
    k = delay / dt
    k0 = int(np.floor(k))
    f = k - k0
    out = np.zeros_like(u)
    if k0 < n:
        out[k0:] = u[:n - k0]
        if f > 0:
            prev = np.zeros_like(u)
            if k0 + 1 < n:
                prev[k0 + 1:] = u[:n - k0 - 1]
            out = (1 - f) * out + f * prev
    if lag > 0:
        al = 1.0 - np.exp(-dt / lag)
        from scipy.signal import lfilter
        out = lfilter([al], [1.0, al - 1.0], out, axis=0)
    return out


def nuisance(sig, mask=None):
    """(N, k) nuisance regressors and their names."""
    t = sig.t
    N = len(t)
    cols, names = [np.ones(N)], ['1']
    T = max(t[-1] - t[0], 1e-9)
    nf = min(int(np.floor(2 * T / SLOW_PERIOD_S)), MAX_COS)
    for k in range(1, nf + 1):
        cols.append(np.cos(np.pi * k * (t - t[0]) / T))
        names.append(f'cos{k}')
    nu = sig.nu
    have = [i for i in range(6) if np.isfinite(nu[:, i]).mean() > 0.9 and np.nanstd(nu[:, i]) > 1e-4]
    nuf = np.nan_to_num(nu)
    nus = sig.smooth(nuf)
    lab = 'uvwpqr'
    for i in have:
        cols.append(nus[:, i])
        names.append(lab[i])
        cols.append(sig.smooth(nuf[:, i] * np.abs(nuf[:, i])))
        names.append(f'{lab[i]}|{lab[i]}|')
    for a in range(len(have)):
        for b in range(a + 1, len(have)):
            i, j = have[a], have[b]
            cols.append(sig.smooth(nuf[:, i] * nuf[:, j]))
            names.append(lab[i] + lab[j])
    for k, nm in ((0, 'sin_roll'), (1, 'sin_pitch')):
        if np.std(sig.rpy[:, k]) > 1e-4:
            cols.append(np.sin(sig.rpy[:, k]))
            names.append(nm)
    X = np.column_stack(cols)
    sd = X.std(axis=0)
    sd[0] = 1.0
    sd[sd < 1e-12] = 1.0
    return X / sd, names


def external_terms(sig):
    """(N, k) regressors of a force fixed in the pool (body components of world x / y unit vectors, and of the
    world position about its session mean when the pose has one); None without a heading."""
    psi = sig.rpy[:, 2]
    if not np.all(np.isfinite(psi)) or np.std(psi) < 1e-3:
        return None
    c, s_ = np.cos(psi), np.sin(psi)
    cols = [c, s_]
    pos = sig.pos
    if pos is not None and np.isfinite(pos[:, :2]).all(axis=1).mean() > 0.9:
        p = np.nan_to_num(pos[:, :2] - np.nanmean(pos[:, :2], axis=0))
        if np.ptp(p[:, 0]) > 0.2 or np.ptp(p[:, 1]) > 0.2:
            cols += [c * p[:, 0] + s_ * p[:, 1], -s_ * p[:, 0] + c * p[:, 1]]
    X = np.column_stack(cols)
    sd = X.std(axis=0)
    sd[sd < 1e-12] = 1.0
    return X / sd


def axial_inflow(sig, spec):
    """(N, n) water inflow speed along each thruster's axis (m/s): body velocity plus rotation at the thruster,
    projected on its thrust direction (positive when the vehicle moves the way the thruster pushes). Zero where the
    velocity is unknown."""
    nu = np.nan_to_num(sig.nu)
    pos = np.array([np.asarray(t.pos, float) for t in spec.thrusters])          # (n, 3)
    dirs = np.array([np.asarray(t.dir, float) for t in spec.thrusters])
    v = nu[:, None, :3] + np.cross(nu[:, None, 3:], pos[None])                  # (N, n, 3)
    return sig.smooth(np.einsum('tnk,nk->tn', v, dirs))


def with_inflow(U, Va, spec, inflow):
    """Thrust after the inflow loss T_0 - sqrt(|T_0| T_max) V_a / V_0 (V_0 per thrust direction; never past zero)."""
    v0f, v0r = inflow
    if not (np.isfinite(v0f) or np.isfinite(v0r)):
        return U
    act = spec.actuators()
    fwd = U >= 0
    tmax = np.where(fwd, np.asarray(act.kf, float), np.asarray(act.kr, float))
    k = np.where(fwd, 1.0 / v0f, 1.0 / v0r)
    Ue = U - np.sqrt(np.abs(U) * tmax) * Va * k
    return np.where(fwd, np.maximum(Ue, 0.0), np.minimum(Ue, 0.0))


def rotate_velocity(sig, yaw):
    """Signals with the horizontal body velocity rotated by ``yaw`` (rad, about body z; scalar or per sample)."""
    if np.all(np.asarray(yaw) == 0.0):
        return sig
    from dataclasses import replace
    c, s_ = np.cos(yaw), np.sin(yaw)
    nu = sig.nu.copy()
    u, v = sig.nu[:, 0].copy(), sig.nu[:, 1].copy()
    nu[:, 0] = c * u - s_ * v
    nu[:, 1] = s_ * u + c * v
    return replace(sig, nu=nu)


def velocity_heading(sig, spec, win_s=HEADING_WIN_S):
    """Heading offset of the velocity estimate, per window, from steady straight runs (no thrust model): while the
    commanded horizontal effort is pure surge (|X| >= 0.9 of the X-Y-N effort, from the described allocation),
    the yaw rate is small and the vehicle moves, the true sideslip is near zero, so the direction of the logged
    body velocity relative to the commanded surge direction is the estimator's heading error (the owner's boat
    11-28: +37 .. -21 deg drifting over the session; about -140 deg on other days). Per window: speed-weighted
    circular mean (any angle) and its resultant length (concentration). Returns None without a horizontal velocity,
    else a dict with window centres (s), offsets (rad), concentrations, the per-sample offset (interpolated over
    the reliable windows, held at the ends) and the spread (deg) across reliable windows."""
    nu = sig.nu
    if sig.a is None or not (np.isfinite(nu[:, :2]).all(axis=1).mean() > 0.9 and np.nanstd(nu[:, :2]) > 1e-3):
        return None
    A = spec.allocation()
    tau = sig.smooth(thrust(spec, sig.a)) @ A.T                       # (N, 6) commanded wrench (described)
    tx = tau[:, 0]
    eff = np.sqrt(tau[:, 0] ** 2 + tau[:, 1] ** 2 + (tau[:, 5] / max(np.abs(A[5]).max(), 1e-6) *
                                                      max(np.abs(A[0]).max(), 1e-6)) ** 2)
    u, v = np.nan_to_num(nu[:, 0]), np.nan_to_num(nu[:, 1])
    r = np.nan_to_num(nu[:, 5])
    spd = np.hypot(u, v)
    sel = sig.valid & (np.abs(tx) >= 0.9 * eff) & (eff > 0.05 * np.percentile(eff, 95)) & (np.abs(r) < 0.05) & \
        (spd > 0.15)
    sgn = np.sign(tx)
    z = sgn * (u + 1j * v)                                            # velocity relative to the commanded surge
    t = sig.t
    cen, psi, conc = [], [], []
    a = t[0]
    while a < t[-1]:
        w = sel & (t >= a) & (t < a + win_s)
        if w.sum() * sig.dt >= 3.0:
            zz = np.sum(z[w] * spd[w])
            cen.append(a + 0.5 * win_s)
            psi.append(float(np.angle(zz)))
            conc.append(float(np.abs(zz) / max(np.sum(spd[w] ** 2), 1e-12)))
        a += 0.5 * win_s
    cen, psi, conc = np.array(cen), np.array(psi), np.array(conc)
    good = conc > HEADING_MIN_CONC if len(conc) else np.zeros(0, bool)
    if not good.any():
        return {'t': cen, 'psi': psi, 'conc': conc, 'per_sample': None, 'spread_deg': float('nan')}
    pu = np.unwrap(psi[good])
    per = np.interp(t, cen[good], pu)
    return {'t': cen, 'psi': psi, 'conc': conc, 'per_sample': per, 'spread_deg': float(np.degrees(pu.max() - pu.min())),
            'range_deg': (float(np.degrees(pu.min())), float(np.degrees(pu.max())))}


def regressors(sig, spec, delay, lag, a=None, p=2.0, inflow=(np.inf, np.inf)):
    a = sig.a if a is None else a
    u = thrust(spec, a, p)
    U = sig.smooth(shift_lag(u, sig.dt, delay, lag))
    return with_inflow(U, axial_inflow(sig, spec), spec, inflow)


def _solve(X, y, w, ridge):
    Xw = X * w[:, None]
    A = Xw.T @ X
    A[np.diag_indices_from(A)] += ridge
    return np.linalg.solve(A, Xw.T @ y)


def hac_cov(X, e, w, L, ridge, k=None):
    """Newey-West covariance of the first ``k`` weighted-LS coefficients (Bartlett weights, L lags): the score
    series is projected on those coefficients first, so the cost is N k L."""
    Xw = X * w[:, None]
    A = Xw.T @ X
    A[np.diag_indices_from(A)] += ridge
    Ai = np.linalg.inv(A)
    k = X.shape[1] if k is None else k
    q = np.ascontiguousarray((Xw * e[:, None]) @ Ai[:k].T)
    Sm = q.T @ q
    for l in range(1, L + 1):
        G = q[l:].T @ q[:-l]
        Sm += (1.0 - l / (L + 1.0)) * (G + G.T)
    return Sm


def fit_columns(log=None, spec=None, sig=None, delays=DELAYS, lags=LAGS, shapes=SHAPES, mask=None, huber=2.5,
                hac_s=1.5, delay=None, lag=None, shape=None, per_channel=True, profile_flow=True, inflow_grid=None,
                external=None):
    """Effect columns of every channel. ``sig``: prebuilt Signals (else built from ``log``); ``mask`` restricts the
    samples (a window); ``delay``/``lag`` fix them instead of profiling (scalars or per-channel arrays).
    ``per_channel``: after the common profile, each described thruster class's delay and lag are refined by
    coordinate descent: a vehicle mixes thruster classes whose ESC dead time and ramp differ (0.1-0.6 s), and a
    channel regressed at the wrong delay loses its fast response, which is all a feedback-regulated axis (attitude
    levelling, depth hold) shows -- one common delay made healthy vertical thrusters look dead. Per class, not per
    channel: under mixed (mixer-allocated) driving the channels of one class move together and a per-channel delay
    is not identifiable (it fitted 0.68 s on one of four identical boat thrusters and called it reversed).
    ``external``: the pool-fixed external-force terms (external_terms) join the nuisance when they lower the RSS by
    EXT_GAIN (None), always (True: the alternative a misorientation claim must beat) or never (False)."""
    if sig is None:
        sig = S.build(log, spec)
    if sig.a is None:
        raise ValueError('no per-thruster command stream (thrusters) in the log')
    n = sig.a.shape[1]
    rows = sig.rows
    m = sig.valid.copy() if mask is None else (sig.valid & mask)
    heading = velocity_heading(sig, spec) if profile_flow and not sig.src.get('heading_derotated') else None
    yaw = 0.0
    Phi, pnames = nuisance(sig)
    Y = sig.acc[:, list(rows)]
    Y = np.nan_to_num(Y)
    ysd = np.maximum(Y[m].std(axis=0), 1e-9)
    ridge_n = np.r_[np.zeros(n), np.full(Phi.shape[1], 1e-6 * max(m.sum(), 1))]
    lgrid = [lag] if lag is not None else list(lags)
    pgrid = [shape] if shape is not None else list(shapes)
    prof = {}
    Ys = Y[m] / ysd

    sm = {}                                     # smoothed thrust per exponent (smoothing commutes with delay and lag)
    md = m.copy()
    md[1::2] = False                            # every second sample is enough for the profile (smoothed signals)
    Ysd = Y[md] / ysd

    def rss_of(d, lg, p):
        if p not in sm:
            sm[p] = sig.smooth(thrust(spec, sig.a, p))
        U = shift_lag(sm[p], sig.dt, d, lg)
        usc = np.maximum(U[md].std(axis=0), 1e-9)
        X = np.column_stack([U / usc, Phi])[md]
        A = X.T @ X
        A[np.diag_indices_from(A)] += ridge_n + 1e-9
        Cc = np.linalg.solve(A, X.T @ Ysd)
        r = float(np.sum((Ysd - X @ Cc) ** 2)) / max(md.sum(), 1)
        prof[(float(d), float(lg), float(p))] = r
        return r

    if delay is not None and len(lgrid) * len(pgrid) == 1:
        d, lg, p = delay, lgrid[0], pgrid[0]
        per_channel = False
    else:
        dgrid = [delay] if delay is not None else list(delays)[::2]          # coarse, then refine around the best
        best = min(((rss_of(d, lg, p), d, lg, p) for p in pgrid for lg in lgrid for d in dgrid))
        _, d, lg, p = best
        if delay is None:
            step = float(np.median(np.diff(delays))) if len(delays) > 1 else 0.0
            for dd in (d - step, d + step):
                if dd >= delays[0] - 1e-9 and dd <= delays[-1] + 1e-9:
                    r = rss_of(dd, lg, p)
                    if r < best[0]:
                        best = (r, dd, lg, p)
            _, d, lg, p = best
    if heading is not None and heading['per_sample'] is not None:
        # the de-rotated velocity replaces the logged one when it explains the motion better (MIN_GAIN): with a
        # sound odometry heading the per-window estimate only adds its own noise
        sg_r = rotate_velocity(sig, -heading['per_sample'])
        Phi_r, pn_r = nuisance(sg_r)
        if p not in sm:
            sm[p] = sig.smooth(thrust(spec, sig.a, p))

        def _rss(Ph):
            U = shift_lag(sm[p], sig.dt, d, lg)
            usc = np.maximum(U[md].std(axis=0), 1e-9)
            X = np.column_stack([U / usc, Ph])[md]
            A = X.T @ X
            A[np.diag_indices_from(A)] += np.r_[np.zeros(n), np.full(Ph.shape[1], ridge_n[-1])] + 1e-9
            return float(np.sum((Ysd - X @ np.linalg.solve(A, X.T @ Ysd)) ** 2))
        heading['applied'] = _rss(Phi_r) < _rss(Phi) * (1.0 - MIN_GAIN)
        if heading['applied']:
            sig = sg_r
            sig.src = dict(sig.src, heading_derotated=True)
            Phi, pnames = Phi_r, pn_r
            yaw = float(np.median(heading['per_sample']))
    ext = None
    Xe = external_terms(sig) if (profile_flow or external) and external is not False else None
    if Xe is not None:
        if p not in sm:
            sm[p] = sig.smooth(thrust(spec, sig.a, p))

        def _rss2(Ph):
            U = shift_lag(sm[p], sig.dt, d, lg)
            usc = np.maximum(U[md].std(axis=0), 1e-9)
            X = np.column_stack([U / usc, Ph])[md]
            A = X.T @ X
            A[np.diag_indices_from(A)] += np.r_[np.zeros(n), np.full(Ph.shape[1], ridge_n[-1])] + 1e-9
            return float(np.sum((Ysd - X @ np.linalg.solve(A, X.T @ Ysd)) ** 2))
        r0, r1 = _rss2(Phi), _rss2(np.column_stack([Phi, Xe]))
        ext = {'gain': round(1.0 - r1 / max(r0, 1e-300), 4), 'n_terms': int(Xe.shape[1]),
               'applied': bool(external or r1 < r0 * (1.0 - EXT_GAIN)), 'forced': bool(external)}
        if ext['applied']:
            Phi = np.column_stack([Phi, Xe])
            pnames = list(pnames) + ['ext_cos', 'ext_sin', 'ext_x', 'ext_y'][:Xe.shape[1]]
            ridge_n = np.r_[np.zeros(n), np.full(Phi.shape[1], 1e-6 * max(m.sum(), 1))]
    dj = np.broadcast_to(np.asarray(d, float), (n,)).copy()
    lj = np.broadcast_to(np.asarray(lg, float), (n,)).copy()
    classes = thruster_classes(spec)
    if per_channel and len(classes) > 1 and delay is None:
        if p not in sm:
            sm[p] = sig.smooth(thrust(spec, sig.a, p))
        dj, lj = _per_channel(sm[p], sig.dt, md, Phi[md], Ysd, dj, lj, list(delays), lgrid, classes)
    inflow = (np.inf, np.inf)
    grid = INFLOW_V0 if inflow_grid is None else inflow_grid
    if profile_flow and len(grid) > 1 and (delay is None or len(lgrid) * len(pgrid) > 1):
        if p not in sm:
            sm[p] = sig.smooth(thrust(spec, sig.a, p))
        inflow = _flow_profile(sig, spec, shift_lag(sm[p], sig.dt, dj, lj), md, Ysd, ridge_n, grid)
    U = regressors(sig, spec, dj, lj, p=p, inflow=inflow)
    usc = np.maximum(U[m].std(axis=0), 1e-9)
    X = np.column_stack([U / usc, Phi])[m]
    B = np.full((6, n), np.nan)
    cov = np.zeros((n, 6, 6))
    crow = np.zeros((6, n, n))
    sd = np.full(6, np.nan)
    coef = {}
    L = max(1, int(round(hac_s / sig.dt)))
    for k, i in enumerate(rows):
        y = Y[m, k]
        wk = np.ones(len(y))
        for _ in range(2):                                   # IRLS with Huber weights
            c = _solve(X, y, wk, ridge_n + 1e-9)
            r = y - X @ c
            s = 1.4826 * np.median(np.abs(r)) + 1e-12
            z = np.abs(r) / (huber * s)
            wk = np.where(z <= 1, 1.0, 1.0 / np.maximum(z, 1e-12))
        C = hac_cov(X, r, wk, L, ridge_n + 1e-9, k=n)
        B[i] = c[:n] / usc
        crow[i] = C / np.outer(usc, usc)
        for j in range(n):
            cov[j, i, i] = C[j, j] / usc[j] ** 2
        sd[i] = float(np.sqrt(np.average(r ** 2, weights=wk)))
        coef[i] = (c, usc)
    exc = np.sqrt(np.mean(U[m] ** 2, axis=0))
    # channel combinations the commands did not excite (a mixer sends only wrench directions: e.g. a 4-thruster X
    # boat's common mode is never commanded): the columns are identified only modulo these directions
    # (after partialling out the nuisance terms: a constant hold thrust is absorbed by the bias, not excitation)
    Un = U[m] / usc
    Pm = Phi[m]
    if Pm.shape[1]:
        Un = Un - Pm @ np.linalg.lstsq(Pm, Un, rcond=None)[0]
    G = Un.T @ Un / max(len(Un), 1)
    ev, V = np.linalg.eigh(G)
    null = V[:, ev < NULL_REL * ev.max()].T if ev.max() > 0 else np.eye(n)
    if len(null):
        null = null / usc[None, :]
        null = null / np.linalg.norm(null, axis=1, keepdims=True)
    return ColumnFit(B, cov, crow, rows, float(np.median(dj)), float(np.median(lj)), float(p), sd, prof, int(m.sum()),
                     exc, sig, coef,
                     meta={'nuisance': pnames, 'src': dict(sig.src), 'gram_eig': (ev / max(ev.max(), 1e-30)).tolist(),
                           'heading': heading, 'external': ext},
                     null=null, delays=dj, lags=lj, inflow=inflow, yaw_offset=yaw)


def _flow_profile(sig, spec, Ush, md, Ysd, ridge_n, v0_grid=INFLOW_V0, sweeps=2):
    """Profile (V_0 forward, V_0 reverse) by coordinate descent on the RSS (``Ush`` the shifted smoothed described
    thrust; ``md``/``Ysd`` the profile samples). Each departure from the default (no inflow loss) must lower the RSS
    by MIN_GAIN, so low-speed data keep the static model."""
    if not (np.isfinite(sig.nu[:, :2]).all(axis=1).mean() > 0.9 and np.nanstd(sig.nu[:, :2]) > 1e-3):
        return (np.inf, np.inf)
    Phi, _ = nuisance(sig)
    Va = axial_inflow(sig, spec)
    ridge_n = np.r_[ridge_n[:Ush.shape[1]], np.full(Phi.shape[1], ridge_n[-1])]
    cache = {}

    def rss(v0f, v0r):
        if (v0f, v0r) not in cache:
            U = with_inflow(Ush, Va, spec, (v0f, v0r))
            usc = np.maximum(U[md].std(axis=0), 1e-9)
            X = np.column_stack([U / usc, Phi])[md]
            A = X.T @ X
            A[np.diag_indices_from(A)] += ridge_n + 1e-9
            Cc = np.linalg.solve(A, X.T @ Ysd)
            cache[(v0f, v0r)] = float(np.sum((Ysd - X @ Cc) ** 2)) / max(md.sum(), 1)
        return cache[(v0f, v0r)]

    cur = [np.inf, np.inf]
    r_cur = rss(*cur)
    for _ in range(sweeps):
        moved = False
        for k in (0, 1):
            for x in v0_grid:
                cand = list(cur)
                cand[k] = x
                r = rss(*cand)
                if r < r_cur * (1.0 - MIN_GAIN):
                    cur, r_cur, moved = cand, r, True
        if not moved:
            break
    return (float(cur[0]), float(cur[1]))


def thruster_classes(spec):
    """Channels grouped by described thruster class (same forward/reverse gain, deadband, lag and table): one ESC +
    motor type shares one dead time and ramp."""
    key = {}
    for j, t in enumerate(spec.thrusters):
        k = (round(float(t.kf), 3), round(float(t.kr), 3), round(float(getattr(t, 'deadband', 0.0) or 0.0), 4),
             round(float(getattr(t, 'lag', 0.0) or 0.0), 4), getattr(t, 'table', None) is not None)
        key.setdefault(k, []).append(j)
    return list(key.values())


def _per_channel(Usm, dt, md, Phi, Y, dj, lj, delays, lags, classes, sweeps=2, min_gain=0.005):
    """Coordinate descent on each thruster class's (delay, lag), the other classes fixed: RSS of Y on the shifted
    thrusts after partialling out the nuisance (Frisch-Waugh, one QR). A class moves only when the RSS drops by more
    than ``min_gain`` (relative). Usm: smoothed thrust on the full grid; md: the profile samples (every second valid
    sample); Phi, Y: on those samples."""
    Q, _ = np.linalg.qr(Phi)

    def resid(x):
        return x - Q @ (Q.T @ x)
    n = Usm.shape[1]
    Yr = resid(Y)
    cols = {}

    def col(j, d, lg):
        k = (j, round(float(d), 4), float(lg))
        if k not in cols:
            u = shift_lag(Usm[:, j], dt, float(d), float(lg))[md]
            sd_ = max(float(u.std()), 1e-9)
            cols[k] = resid(u / sd_)
        return cols[k]

    def rss(Ur):
        A = Ur.T @ Ur
        A[np.diag_indices_from(A)] += 1e-9 * max(np.trace(A), 1e-30)
        C = np.linalg.solve(A, Ur.T @ Yr)
        return float(np.sum((Yr - Ur @ C) ** 2))
    Ur = np.column_stack([col(j, dj[j], lj[j]) for j in range(n)])
    best = rss(Ur)
    grid = delays[::2]
    step = float(np.median(np.diff(delays))) if len(delays) > 1 else 0.0

    def put(cl, d, lg):
        for j in cl:
            Ur[:, j] = col(j, d, lg)
    for _ in range(sweeps):
        changed = False
        for cl in classes:
            d0, l0 = dj[cl[0]], lj[cl[0]]
            bj = (best, d0, l0)
            for lg in lags:
                for d in list(grid) + [bj[1] - step, bj[1] + step]:
                    if not (delays[0] - 1e-9 <= d <= delays[-1] + 1e-9):
                        continue
                    put(cl, d, lg)
                    r = rss(Ur)
                    if r < bj[0]:
                        bj = (r, d, lg)
            if bj[0] < best * (1.0 - min_gain) and (bj[1] != d0 or bj[2] != l0):
                best = bj[0]
                dj[cl], lj[cl] = bj[1], bj[2]
                changed = True
            put(cl, dj[cl[0]], lj[cl[0]])
        if not changed:
            break
    return dj, lj
