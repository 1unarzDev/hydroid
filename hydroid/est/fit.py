"""Identification of the planar model (and the vertical channel for submerged vehicles) from a Dataset.

Each equation of motion predicts an acceleration:

    planar i:   nur_dot_i = ( C_i(M, nu_r) + Theta_i phi(nu_r) + tau_i + b_i ) / M_ii
    heave:      w_dot     = ( d1 w + d2 w|w| + F_net + tau_z ) / M_w            (d1, d2 are force coefficients < 0)
    roll:       p_dot     = ( d1 p - k sin(phi) + L_0 + tau_k ) / I_p           (pitch alike)

A slender hull couples sway and yaw through the added mass m26: those two are solved together,
[sway_dot, yaw_dot] = [[M_22, m26], [m26, M_66]]^-1 (f_sway, f_yaw), so the accelerations stay on the left.

Written this way the measurement noise (in the differentiated velocity) is only on the left, and the force scale
is a flat direction of the likelihood: multiplying every mass, coefficient, gain and bias by the same factor changes
no prediction. The priors set it (datasheet thrust, an optional bollard pull, added-mass rules of thumb), and its
uncertainty shows up honestly in the covariance. (Putting the masses on the right-hand side instead makes the
likelihood *prefer* shrinking everything towards zero, because the noisy acceleration then appears on both sides.)

tau comes from an actuator model (hydroid.model.actuators): per-thruster gains on the actual thruster commands, or a
sign-split body-gain matrix on the body efforts given to the vehicle's own mixer. Command delay, actuator lag and the
water current enter non-linearly; they are profiled with the masses held at the prior (a fast linear solve), then
the final fit is the joint MAP over masses and coefficients (scipy least_squares, analytic Jacobian).
"""
from __future__ import annotations

import re

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.signal import lfilter

from .. import actuate as A
from ..actuate.body import nominal_body_gain  # noqa: F401  (re-exported: derive and older callers)
from ..actuate.thruster import DATASHEET_SD
from ..model import planar as P
from ..model.actuators import PLANAR, VERTICAL, BodyGain, body_columns, body_shape
from ..model.physical import Physical, nominal
from .dataset import Dataset, current_from_still
from .linear import Problem

DELAYS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.45)
LAGS = (0.02, 0.06, 0.12, 0.25)
TH_NAMES = {(r, b): f'th{r}_{b}' for r in range(3) for b in P.BASIS}
EQ_ROW = {'surge': 0, 'sway': 1, 'yaw': 5, 'heave': 2, 'roll': 3, 'pitch': 4}
GAIN_SD = {'datasheet': DATASHEET_SD, 'bollard': 0.05}
# Interval width calibration per estimator path: the posterior sd is multiplied by this to cover model-form error
# the noise model does not see (a body fit cannot represent the vehicle's mixer exactly). Calibrated on the
# validation matrix's dev seeds (docs/validation.md: 90 % intervals should hold the truth ~90 % of the time) and
# checked on the confirm seeds; 1.0 = uncalibrated.
# q90(z) / 1.645 on the dev waves: body from dev-3 (2026-12-04); thrusters from dev-5 (2026-12-05: yaw bias 1.18, net
# buoyancy 1.44, CG offset 1.58 needed; the largest, rounded up, so no calibrated quantity falls under 90 %)
INTERVAL_SCALE = {'thrusters': 1.6, 'body': 3.2}
INTERVAL_SCALE['none'] = INTERVAL_SCALE['body']    # not calibrated yet: the wider of the two
# Extra body-gain columns on top of the family (model.actuators.body_shape): '' none, 'linquad', 'pwl'. The family
# (linear | quadratic) is still chosen on its own column alone, so effort-space detection (export.derive) is unchanged.
BODY_EXTRA = ''
# Speed-dependent sway-yaw manoeuvring terms (Fossen 2011 §7.1; Clarke et al. 1983): Y_uv u v, Y_ur u r, N_uv u v,
# N_ur u r, as Theta entries on top of the Coriolis/Munk forces the masses fix (hydroid.model.six names them Dx_Yuv,
# Dx_Yur, Dx_Nuv, Dx_Nur with force -= Dx u nu: Dx = -th). Sign free, prior 0, sd 2 sqrt(M_i M_j) / L_hull. Why: on the
# world catamaran every fit without them had ~0.8 rad yaw error at 10 s (heading diverges on fast holds). A body fit
# already has free Coriolis coefficients on sway u r and yaw u v (ca1, ca2): only Y_uv and N_ur are new there, and
# Fit.physical folds ca1/ca2 into Y_ur/N_uv.
SPEED = ((1, 'uv'), (1, 'ur'), (2, 'uv'), (2, 'ur'))
SPEED_BODY = ((1, 'uv'), (2, 'ur'))
# Default OFF in this fit (lead, 12-06): fitted by one-step equation error they help 1-3 s predictions and turns but
# hurt 10 s error (world 3 seeds 1.12 -> 1.22 m; boat dock 0.38 -> 0.43 m); fitted by multi-step free-run error
# (hydroid.est.pem) they cut world 10 s error 1.10 -> 0.81 m. The EE fit stays the fast warm start without them.
SPEED_TERMS = False
# ... but only on the products the data excite: a pair (u v or u r) is fitted when at least SPEED_EXCITED of the usable
# samples have |u| and |v| (or |r|) both above SPEED_LEVEL x their 95th percentile. Single-axis holds never move both
# at once, and there the equation error hands the terms whatever yaw moment acts while moving (loopback, CG offset
# 3 cm, single-axis steps: N_ur 8.4 +- 2.4 against a true 0, CG offset estimate 0.021 m against 0.030).
SPEED_LEVEL = 0.3
SPEED_EXCITED = 0.02
# Submerged vehicles: the planar model and the decoupled vertical channel assume near-level attitude (no p/q Coriolis
# coupling, thrust and gravity projected at small roll/pitch). Samples whose roll or pitch is further than this from
# the session's median trim are left out and counted (Fit.diag['dropped_attitude']). 12-06, bench.m1: open-loop
# sway/surge steps rolled the world BlueROV2 to |roll| = pi and |pitch| 1.3 rad; fitted anyway, its thrust came out
# x0.3-0.6 (m_e x2.9). The bench now holds attitude as a team does; this keeps the fit honest when a log tumbles.
ATTITUDE_MAX = 0.35


def actuator_state(cmd, dt, delay, lag):
    """Thruster (or effort) state: the command held, shifted by ``delay`` and passed through a first-order lag."""
    k = int(round(delay / dt))
    c = np.vstack([np.repeat(cmd[:1], k, 0), cmd[:len(cmd) - k]]) if k else cmd.copy()
    if lag <= 0 or not len(c):
        return c
    al = 1.0 - np.exp(-dt / lag)
    # a[0] = c[0], a[i] = a[i-1] + al (c[i] - a[i-1]): one IIR pass (scipy) instead of a Python loop over samples
    a, _ = lfilter([al], [1.0, al - 1.0], c, axis=0, zi=(1.0 - al) * np.asarray(c[:1], float))
    return a


# ------------------------------------------------------------------------------------------------- model assembly
@dataclass
class Eq:
    name: str
    acc: np.ndarray                # measured (relative) acceleration
    mass: str                      # its mass parameter
    cols: dict                     # linear force terms: param -> column
    cor: dict = field(default_factory=dict)   # Coriolis force linear in masses: mass param -> column
    scale: float = 1.0             # typical force, for the first noise guess
    cross: dict = field(default_factory=dict)  # off-diagonal mass param -> the other equation's acceleration


@dataclass
class Model:
    params: dict = field(default_factory=dict)     # name -> (mu, sd)
    masses: dict = field(default_factory=dict)     # name -> (mu, sd)
    eqs: list = field(default_factory=list)
    extra: list = field(default_factory=list)      # pseudo-observations: (coefs {param: c}, value, sd)
    pair: tuple = None                             # (sway, yaw) equation indices solved through the 2x2 block
    bounds: dict = field(default_factory=dict)     # name -> (lo, hi): physical constraints (_bounds)

    def param(self, name, mu, sd):
        self.params.setdefault(name, (float(mu), max(float(sd), 1e-9)))
        return name


def _assemble(ds, spec, pr, msk, st, groups, cls, cur, vs, gains, vertical, speed=True, cache=None):
    md = Model()
    m, Iz = spec.mass, spec.inertia[2, 2]
    mrb = np.array([m, m, Iz])
    W = spec.max_wrench()
    Wp = np.array([W[0], max(W[1], W[0]), max(W[5], 1e-3)])
    M0 = np.diag(pr.M)
    for i in range(3):
        md.masses[f'M{i}'] = (M0[i], max(0.5 * (M0[i] - mrb[i]), 0.1 * mrb[i]))
    slender = bool(getattr(spec, 'slender', False))
    if slender:
        from ..model.physical import strip_m26
        md.masses['M26'] = (float(pr.M[1, 2]), strip_m26(spec)[1])
    th0 = P.theta_from_damping(pr.lin, pr.quad)
    for (r, b) in P.CLASSES[cls]:
        mu = th0[r, P.IDX[b]]
        ref = abs(th0[r, P.IDX[('u|u|', 'v|v|', 'r|r|')[r]]])
        md.param(TH_NAMES[(r, b)], mu, abs(mu) if mu else 0.3 * ref)
    ties = all(g.ties_masses for g in groups)
    speed = ('uv', 'ur') if speed is True else (speed or ())
    speed_free = tuple((r, b) for r, b in (SPEED if ties else SPEED_BODY) if b in speed)
    if speed_free:
        hb = getattr(spec, 'hull_box', None)
        Lh = float(hb[1] - hb[0]) if hb is not None else 1.0
        for r, b in speed_free:
            i, j = r, (1 if b == 'uv' else 2)                  # rows sway 1, yaw 2; columns v -> 1, r -> 2
            md.param(TH_NAMES[(r, b)], 0.0, 2.0 * np.sqrt(M0[i] * M0[j]) / Lh)
    for i in range(3):
        md.param(f'b{i}', 0.0, 0.1 * Wp[i])
    psi, nu, nud = ds.psi[msk], ds.nu[msk], ds.nud[msk]
    c, s_ = np.cos(psi), np.sin(psi)
    vcx, vcy = c * cur[0] + s_ * cur[1], -s_ * cur[0] + c * cur[1]
    ur, vr, r = nu[:, 0] - vcx, nu[:, 1] - vcy, nu[:, 2]
    acc = [nud[:, 0] - r * vcy, nud[:, 1] + r * vcx, nud[:, 2]]
    ph = P.phi(np.column_stack([ur, vr, r]))
    cols = [{}, {}, {}]
    cor = [{}, {}, {}]
    if ties:
        # one physical body: the Coriolis/Munk forces follow the masses exactly
        cor = [{'M1': vr * r}, {'M0': -ur * r}, {'M1': -ur * vr, 'M0': ur * vr}]
        if slender:
            cor[0]['M26'] = r * r
            cor[2]['M26'] = -ur * r
    else:
        # body gains: each row's scale is its own, so cross-row ties would carry one row's prior into another
        # (e.g. a mis-set sway added mass fixing the yaw Munk moment); the Coriolis coefficients are free instead
        for i, (col, mu) in enumerate(((vr * r, M0[1]), (-ur * r, M0[0]), (-ur * vr, M0[1] - M0[0]))):
            md.param(f'ca{i}', mu, max(0.5 * abs(mu), 0.2 * mrb[i]))
            cols[i][f'ca{i}'] = col
    for (rw, b) in P.CLASSES[cls] + tuple(speed_free):
        cols[rw][TH_NAMES[(rw, b)]] = ph[:, P.IDX[b]]
    for i in range(3):
        cols[i][f'b{i}'] = np.ones(len(ur))
    eqs = [Eq(n, acc[i], f'M{i}', cols[i], cor[i], 0.05 * Wp[i]) for i, n in enumerate(('surge', 'sway', 'yaw'))]
    if slender:
        eqs[1].cross, eqs[2].cross = {'M26': acc[2]}, {'M26': acc[1]}
        md.pair = (1, 2)
    if vertical and spec.submerged and ds.vert is not None and pr.vertical is not None:
        eqs += _vertical_eqs(md, ds, spec, pr, msk)
    # relative velocity on every sample (actuator regressors are built before smoothing and masking)
    c, s_ = np.cos(ds.psi), np.sin(ds.psi)
    nu_r = ds.nu - np.column_stack([c * cur[0] + s_ * cur[1], -s_ * cur[0] + c * cur[1], np.zeros(len(ds))])
    _actuator_cols(md, eqs, ds, groups, msk, st, nu_r, vs, gains, cache)
    md.eqs = eqs
    ov = getattr(pr, 'prior_overrides', None)
    if ov:
        # learned prior (hydroid.est.prior_learned.physical): its mean and sd replace the rule-of-thumb ones
        for n, v in ov.get('masses', {}).items():
            if n in md.masses:
                md.masses[n] = (float(v[0]), max(float(v[1]), 1e-9))
        for n, v in ov.get('params', {}).items():
            if n in md.params:
                md.params[n] = (float(v[0]), max(float(v[1]), 1e-9))
    md.bounds = _bounds(md, spec)
    if getattr(ds, 'weight', None) is not None:
        weight_rows(md, np.asarray(ds.weight, float)[msk])
    return md


def weight_rows(md, w):
    """Scale every equation's rows by sqrt(w) (quality-label weights, hydroid.quality): a weighted least squares in
    which a degraded sample counts w times a trusted one."""
    sw = np.sqrt(np.clip(w, 0.0, None))
    n = len(sw)

    def sc(x):
        x = np.asarray(x, float)
        return x * sw if x.shape == (n,) else np.broadcast_to(x, (n,)) * sw
    for e in md.eqs:
        e.acc = sc(e.acc)
        e.cols = {k: sc(v) for k, v in e.cols.items()}
        e.cor = {k: sc(v) for k, v in e.cor.items()}
        e.cross = {k: sc(v) for k, v in e.cross.items()}


# damping coefficients (force per velocity, sign as in the equation: <= 0 means damping >= 0)
DAMPING = {'th0_u': ('linear', 'surge'), 'th1_v': ('linear', 'sway'), 'th2_r': ('linear', 'yaw'),
           'th0_u|u|': ('quadratic', 'surge'), 'th1_v|v|': ('quadratic', 'sway'), 'th2_r|r|': ('quadratic', 'yaw'),
           'th1_|r|v': ('quadratic', 'sway'), 'th2_|v|r': ('quadratic', 'yaw'),
           'dw1': ('linear', 'heave'), 'dw2': ('quadratic', 'heave'), 'dp1': ('linear', 'roll'),
           'dq1': ('linear', 'pitch')}
RIGID = {'M0': 'mass', 'M1': 'mass', 'Mw': 'mass', 'M2': 'Izz', 'Ip': 'Ixx', 'Iq': 'Iyy'}
# Lower bound of each total (rigid + added) mass or inertia, as a fraction of the description's rigid value: added
# mass is >= 0 on the diagonal (positive-definite M_A), and a description is rarely off by 2x. Only binds when the data
# pull the force scale far below every prior (closed-loop or time-shifted commands); reported when it does.
MASS_FLOOR = 0.5
PHYSICAL_BOUNDS = True


def _bounds(md, spec):
    """Box constraints the solvers keep exactly (bounded least squares, never clipping afterwards): damping >= 0 per
    DOF (linear and quadratic), masses > 0 (at least MASS_FLOOR x rigid), the sway-yaw mass block positive definite,
    thruster gains >= 0 (a thruster that pushes the other way is caught before the fit by hydroid.est.signs, so a
    negative gain could only be the solver trading a weak thruster's gain against its neighbours')."""
    b = {}
    I = np.asarray(spec.inertia, float)
    rig = dict(mass=float(spec.mass), Izz=I[2, 2], Ixx=I[0, 0], Iyy=I[1, 1])
    for n, (mu, _) in md.masses.items():
        if n == 'M26':
            lim = 0.9 * np.sqrt(md.masses['M1'][0] * md.masses['M2'][0])
            b[n] = (-lim, lim)
        elif PHYSICAL_BOUNDS and n in RIGID:
            b[n] = (MASS_FLOOR * rig[RIGID[n]], np.inf)
        else:
            b[n] = (0.05 * abs(mu), np.inf)
    for n in md.params:
        if re.fullmatch(r'k[fr]\d*', n):
            b[n] = (0.0, np.inf)
        elif PHYSICAL_BOUNDS and n in DAMPING:
            b[n] = (-np.inf, 0.0)
    return b


def _vertical_eqs(md, ds, spec, pr, msk):
    V, v0, m, I = ds.vert, pr.vertical, spec.mass, spec.inertia
    W = spec.max_wrench()
    md.masses['Mw'] = (v0.m_w, max(0.5 * (v0.m_w - m), 0.15 * m))
    md.param('dw1', -v0.d1_w, v0.d1_w)
    md.param('dw2', -v0.d2_w, v0.d2_w)
    md.param('fnet', 0.0, 0.05 * m * 9.81)
    w = V['w'][msk]
    eqs = [Eq('heave', V['wd'][msk], 'Mw', dict(dw1=w, dw2=w * np.abs(w), fnet=np.ones(len(w))),
              scale=0.05 * max(W[2], 1.0))]
    for ax, ang, rate, accn, Ii, k0, d0, mn, dn, kn, on in (
            ('roll', 'phi', 'p', 'pd', I[0, 0], v0.k_p, v0.d1_p, 'Ip', 'dp1', 'kp', 'off_roll'),
            ('pitch', 'theta', 'q', 'qd', I[1, 1], v0.k_q, v0.d1_q, 'Iq', 'dq1', 'kq', 'off_pitch')):
        if np.std(V[ang][msk]) < 1e-3 and np.std(V[rate][msk]) < 1e-3:
            continue                                # no attitude signal: leave this channel out
        Itot = v0.I_p if ax == 'roll' else v0.I_q
        md.masses[mn] = (Itot, max(0.5 * (Itot - Ii), 0.15 * Ii))
        md.param(dn, -d0, d0)
        md.param(kn, k0, k0)
        md.param(on, 0.0, 0.3 * k0)
        eqs.append(Eq(ax, V[accn][msk], mn, {dn: V[rate][msk], kn: -np.sin(V[ang][msk]),
                                            on: np.ones(int(msk.sum()))}, scale=0.05 * max(k0, 1e-3)))
    return eqs


def speed_excited(ds, msk, level=None, frac=None):
    """The speed-term products ('uv', 'ur') this data set excites (SPEED_LEVEL, SPEED_EXCITED) and the fraction of
    usable samples moving on both axes of each."""
    level = SPEED_LEVEL if level is None else level
    frac = SPEED_EXCITED if frac is None else frac
    nu = ds.nu[msk]
    if not len(nu):
        return (), {}
    a = np.abs(nu)
    big = a > level * np.maximum(np.percentile(a, 95, axis=0), 1e-9)
    got = {'uv': float(np.mean(big[:, 0] & big[:, 1])), 'ur': float(np.mean(big[:, 0] & big[:, 2]))}
    return tuple(k for k, f in got.items() if f >= frac), got


def _actuator_cols(md, eqs, ds, groups, msk, st, nu_r, vs, gains, cache=None):
    """Each kind's regressors, smoothed like the velocities, masked, and added into the equation of each wrench row
    they touch; then the CG-offset term over the prior-gain forces of every actuator that has an application point.
    ``cache`` (a dict, per delay/lag/shape/rows): reused while only the current changes, unless a kind reads nu_r."""
    reuse = cache is not None and not any(g.uses_flow for g in groups)
    if reuse and 'add' in cache:
        params, add = cache['params'], cache['add']
    else:
        params, add = _actuator_terms(eqs, ds, groups, msk, st, nu_r, vs, gains)
        if reuse:
            cache['params'], cache['add'] = params, add
    for nm, mu, sd in params:
        md.param(nm, mu, sd)
    for e in eqs:
        for nm, col in add.get(e.name, {}).items():
            e.cols[nm] = e.cols.get(nm, 0) + col


def _actuator_terms(eqs, ds, groups, msk, st, nu_r, vs, gains):
    rows = [EQ_ROW[e.name] for e in eqs]
    sm = lambda x: ds.smooth(x)[msk]
    refs, params, add = [], [], {e.name: {} for e in eqs}
    for g in groups:
        params += list(g.params(rows, gains))
        for b in g.blocks(st, nu_r, vs, gains, rows):
            S = sm(b.sig)
            for f, nm in enumerate(b.names):
                for e, r in zip(eqs, rows):
                    if b.dirs is not None:
                        a = b.dirs[f, r]
                        if a == 0:
                            continue
                        col = a * (S if S.ndim == 1 else S[:, f])
                    else:
                        col = S[:, f, r]
                        if not np.any(col):
                            continue
                    add[e.name][nm] = add[e.name].get(nm, 0) + col
        ref = g.reference_force(st, nu_r, vs, sm)
        if ref is not None:
            refs.append(ref)
    if refs:
        # CG offset (a lever-arm error): extra yaw moment -dx Fy + dy Fx, with the forces at the prior gains
        F = sum(refs)
        params += [('cgx', 0.0, 0.05), ('cgy', 0.0, 0.05)]
        for e in eqs:
            if e.name == 'yaw':
                add[e.name]['cgx'] = -F[:, 1]
                add[e.name]['cgy'] = F[:, 0]
    return params, add


# ------------------------------------------------------------------------------------------------- solvers
def _linear(md, masses=None, iters=2, ess=1.0):
    """Masses held fixed (at the prior unless given): every equation becomes linear. Used for profiling."""
    Mv = {k: v[0] for k, v in md.masses.items()}
    Mv.update(masses or {})
    prob = Problem()
    for n, (mu, sd) in md.params.items():
        prob.param(n, mu, sd)
    for e in md.eqs:
        cor = sum(col * Mv[k] for k, col in e.cor.items()) if e.cor else 0.0
        if e.cross:                                 # inverse-dynamics form, for profiling only (masses fixed)
            cor = cor - sum(col * Mv[k] for k, col in e.cross.items())
        prob.block(e.name, Mv[e.mass] * e.acc - cor, e.cols, sigma=e.scale)
    bounds = {n: md.bounds[n] for n in md.params if n in md.bounds} if PHYSICAL_BOUNDS else None
    return prob.solve(iters=iters, ess=ess, bounds=bounds)


@dataclass
class Solution:
    names: list
    mean: np.ndarray
    cov: np.ndarray
    sigma: dict                    # equation -> residual sd of the acceleration
    nll: float

    def __getitem__(self, name):
        return float(self.mean[self.names.index(name)])

    def sd(self, name):
        i = self.names.index(name)
        return float(np.sqrt(self.cov[i, i]))

    def get(self, name, default=0.0):
        return self[name] if name in self.names else default


def tau_int(r, max_lag=400):
    """Integrated autocorrelation time of a residual series (samples): 1 + 2 sum of autocorrelations, summed in
    pairs until a pair turns negative (Geyer's initial positive sequence). Correlated residuals (smoothing, and
    systematic model error) carry less information than their count; the covariance is scaled by this."""
    r = np.asarray(r, float) - np.mean(r)
    n = len(r)
    if n < 20:
        return 1.0
    f = np.fft.rfft(r, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:min(n, max_lag)]
    ac = ac / ac[0]
    t = 1.0
    for k in range(1, len(ac) - 1, 2):
        pair = ac[k] + ac[k + 1]
        if pair < 0:
            break
        t += 2 * pair
    return float(max(t, 1.0))


class _Unit:
    """One equation, or the slender sway-yaw pair, reduced to its own columns: Z = [accelerations | force columns]
    (N, k) and its QR factor R (k, k). Every residual of the unit is Z c(x) with a coefficient vector c that depends on
    the parameters only, so ||Z c||^2 = ||R c||^2: the nonlinear solve works on k numbers per equation instead of N
    rows (the data enter once, through R), and Z is kept only for the residual series (noise level, correlation)."""

    def __init__(self, md, idx, ip, im):
        self.idx = tuple(idx)
        es = [md.eqs[i] for i in idx]
        cols = [e.acc for e in es]
        self.slots = []
        for e in es:
            start, ent = len(cols), []
            for k, col in e.cols.items():
                cols.append(col)
                ent.append(ip[k])
            for k, col in e.cor.items():
                cols.append(col)
                ent.append(im[k])
            self.slots.append((start, np.array(ent, int)))
        self.Z = np.column_stack([np.broadcast_to(np.asarray(c, float), (len(es[0].acc),)) for c in cols])
        self.R = np.linalg.qr(self.Z, mode='r')
        self.k = self.Z.shape[1]
        self.mass = [im[e.mass] for e in es]
        self.m26 = im.get('M26') if len(es) == 2 else None

    def coef(self, x, nall=None):
        """Coefficient vectors (one per equation) and, with ``nall``, their Jacobians d c / d x (k, nall)."""
        jac = nall is not None
        if len(self.idx) == 1:
            (s0, ent), me = self.slots[0], self.mass[0]
            F, Me = x[ent], x[me]
            c = np.zeros(self.k)
            c[0] = 1.0
            c[s0:] = -F / Me
            if not jac:
                return [c], None
            d = np.zeros((self.k, nall))
            d[s0 + np.arange(len(ent)), ent] = -1.0 / Me
            d[s0:, me] += F / Me ** 2
            return [c], [d]
        (sv, ev), (sr, er) = self.slots
        i22, i66, i26 = self.mass[0], self.mass[1], self.m26
        m22, m66, m26 = x[i22], x[i66], x[i26]
        D = m22 * m66 - m26 * m26
        a, b, g = m66 / D, m26 / D, m22 / D
        Fv, Fr = x[ev], x[er]
        cv, cr = np.zeros(self.k), np.zeros(self.k)
        cv[0], cr[1] = 1.0, 1.0
        cv[sv:sr], cv[sr:] = -a * Fv, b * Fr
        cr[sv:sr], cr[sr:] = b * Fv, -g * Fr
        if not jac:
            return [cv, cr], None
        D2 = D * D
        da = {i22: -m66 * m66 / D2, i66: -m26 * m26 / D2, i26: 2 * m26 * m66 / D2}
        db = {i22: -m26 * m66 / D2, i66: -m26 * m22 / D2, i26: (D + 2 * m26 * m26) / D2}
        dg = {i22: -m26 * m26 / D2, i66: -m22 * m22 / D2, i26: 2 * m22 * m26 / D2}
        dv, dr = np.zeros((self.k, nall)), np.zeros((self.k, nall))
        rv, rr = sv + np.arange(len(ev)), sr + np.arange(len(er))
        dv[rv, ev] += -a
        dv[rr, er] += b
        dr[rv, ev] += b
        dr[rr, er] += -g
        for q in (i22, i66, i26):
            dv[sv:sr, q] += -Fv * da[q]
            dv[sr:, q] += Fr * db[q]
            dr[sv:sr, q] += Fv * db[q]
            dr[sr:, q] += -Fr * dg[q]
        return [cv, cr], [dv, dr]


def _box(md, names):
    lo = np.full(len(names), -np.inf)
    hi = np.full(len(names), np.inf)
    for k, n in enumerate(names):
        if n in md.bounds:
            lo[k], hi[k] = md.bounds[n]
    return lo, hi


def _nonlinear(md, x0_lin, iters=3, ess=1.0):
    pnames = list(md.params)
    mnames = list(md.masses)
    names = pnames + mnames
    nall = len(names)
    ip = {n: i for i, n in enumerate(pnames)}
    im = {n: len(pnames) + i for i, n in enumerate(mnames)}
    mu = np.array([md.params[n][0] for n in pnames] + [md.masses[n][0] for n in mnames])
    sd = np.array([md.params[n][1] for n in pnames] + [md.masses[n][1] for n in mnames])
    pair = md.pair
    units = [_Unit(md, pair, ip, im)] if pair else []
    units += [_Unit(md, (i,), ip, im) for i in range(len(md.eqs)) if not (pair and i in pair)]
    x0 = np.concatenate([x0_lin, [md.masses[n][0] for n in mnames]])
    sig = [max(float(np.std(e.acc)) * 0.2, 1e-6) for e in md.eqs]
    ess_eq = [float(ess)] * len(md.eqs)
    ex_rows = []
    for coefs, val, s in md.extra:
        row = np.zeros(nall)
        for k, c in coefs.items():
            row[names.index(k)] = c / s
        ex_rows.append((row, val / s))

    def weights(sig):
        return [1.0 / (s * np.sqrt(q)) for s, q in zip(sig, ess_eq)]

    def resid(x, sig):
        w = weights(sig)
        out = []
        for u in units:
            cs, _ = u.coef(x)
            out += [w[i] * (u.R @ c) for c, i in zip(cs, u.idx)]
        out.append((x - mu) / sd)
        if ex_rows:
            out.append(np.array([row @ x - v for row, v in ex_rows]))
        return np.concatenate(out)

    def jac(x, sig):
        w = weights(sig)
        J = []
        for u in units:
            _, ds = u.coef(x, nall)
            J += [w[i] * (u.R @ d) for d, i in zip(ds, u.idx)]
        J.append(np.diag(1.0 / sd))
        if ex_rows:
            J.append(np.array([row for row, _ in ex_rows]))
        return np.vstack(J)

    def series(x):
        """Each equation's residual series (acceleration units)."""
        out = {}
        for u in units:
            cs, _ = u.coef(x)
            for c, i in zip(cs, u.idx):
                out[i] = u.Z @ c
        return [out[i] for i in range(len(md.eqs))]

    # Physical bounds (model._bounds): masses positive (and the 2x2 block positive definite), damping never negative,
    # thruster gains never negative. Every equation divides by its mass and scaling all masses, coefficients, gains and
    # biases by one factor c changes no prediction, c < 0 included: an unbounded solver can step across M = 0 into
    # that mirror (negative masses and gains, seen on a sub's quick plan).
    lo, hi = _box(md, names)
    x = np.clip(np.array(x0, float), lo, hi)
    for _ in range(iters):
        res = least_squares(resid, x, jac=jac, args=(sig,), method='trf', x_scale=sd, max_nfev=200,
                            bounds=(lo, hi))
        x = res.x
        new = []
        for i, r in enumerate(series(x)):
            new.append(max(float(np.sqrt(np.mean(r * r))), 1e-9))
            ess_eq[i] = max(float(ess), tau_int(r))          # data-driven: never below the smoothing floor
        sig = new
    J = jac(x, sig)
    cov = np.linalg.pinv(J.T @ J)
    nll = sum(len(e.acc) * np.log(s) for e, s in zip(md.eqs, sig))
    sol = Solution(names, x, 0.5 * (cov + cov.T), {e.name: s for e, s in zip(md.eqs, sig)}, nll)
    sol.tau = {e.name: q for e, q in zip(md.eqs, ess_eq)}
    sol.active = _active(x, lo, hi, names, sd, J.T @ resid(x, sig))
    return sol


def _active(x, lo, hi, names, sd, grad, tol=1e-3):
    """Parameters that end on a bound with the objective still pulling outward: (name, 'lower' | 'upper', bound)."""
    out = []
    for i, n in enumerate(names):
        if np.isfinite(lo[i]) and x[i] - lo[i] <= tol * sd[i] and grad[i] >= 0:
            out.append((n, 'lower', float(lo[i])))
        elif np.isfinite(hi[i]) and hi[i] - x[i] <= tol * sd[i] and grad[i] <= 0:
            out.append((n, 'upper', float(hi[i])))
    return out


def _eq_jac(e, Xe, th, Mv, w, npar, nall, im):
    """Jacobian rows of one (diagonal-mass) equation's weighted residual: -(X th + cor(M)) / M."""
    Me = Mv[e.mass]
    cor = sum(col * Mv[k] for k, col in e.cor.items()) if e.cor else 0.0
    rhs = Xe @ th + cor
    Je = np.zeros((len(e.acc), nall))
    Je[:, :npar] = -Xe * (w / Me)
    Je[:, im[e.mass]] += rhs * (w / Me ** 2)
    for k, col in e.cor.items():
        Je[:, im[k]] += -col * (w / Me)
    return Je


def _pair_jac(md, X, pair, i, Mv, cp, w, npar, names, im):
    """Jacobian rows of the sway (i = pair[0]) or yaw residual through the 2x2 mass block."""
    iv, ir = pair
    ev, er = md.eqs[iv], md.eqs[ir]
    fv, fr, pv, pr, D = cp
    m22, m66, m26 = Mv[ev.mass], Mv[er.mass], Mv['M26']
    sway = i == iv
    p = pv if sway else pr
    J = np.zeros((len(p), len(names)))
    # d pred / d theta and through the Coriolis columns: (m66 dfv - m26 dfr) / D, or (m22 dfr - m26 dfv) / D
    a_v, a_r = (m66 / D, -m26 / D) if sway else (-m26 / D, m22 / D)
    J[:, :npar] = -w * (a_v * X[iv] + a_r * X[ir])
    for k in set(ev.cor) | set(er.cor):
        J[:, im[k]] += -w * (a_v * ev.cor.get(k, 0.0) + a_r * er.cor.get(k, 0.0))
    # the block itself
    if sway:
        dm22, dm66, dm26 = -pv * m66 / D, (fv - pv * m22) / D, (-fr + 2 * m26 * pv) / D
    else:
        dm22, dm66, dm26 = (fr - pr * m66) / D, -pr * m22 / D, (-fv + 2 * m26 * pr) / D
    J[:, im[ev.mass]] += -w * dm22
    J[:, im[er.mass]] += -w * dm66
    J[:, im['M26']] += -w * dm26
    return J


def _speed_notes(on, speed, moving):
    if not on:
        return []
    miss = [k for k in ('uv', 'ur') if k not in speed]
    if not miss:
        return []
    what = {'uv': 'surge with sway (Y_uv, N_uv)', 'ur': 'surge with yaw (Y_ur, N_ur)'}
    return [f'speed terms not fitted for {" or ".join(what[k] for k in miss)}: the data never move on both axes at '
            f'once ({", ".join(f"{100 * moving.get(k, 0):.1f} %" for k in miss)} of samples; '
            f'{100 * SPEED_EXCITED:g} % needed); add combined holds to identify them']


MASS_DOF = {'M0': 'surge', 'M1': 'sway', 'M2': 'yaw', 'Mw': 'heave', 'Ip': 'roll', 'Iq': 'pitch'}


def constraint_report(sol, spec):
    """The physical constraints the MAP ends on, as rows {param, side, bound, note}: a diagnostic, not an error (e.g.
    "quadratic damping pinned at 0 on sway: the data do not support it"). An active constraint means the data
    alone would have gone past it (closed-loop or time-shifted commands, a missing model term)."""
    out = []
    for n, side, bound in getattr(sol, 'active', []) or []:
        if n in DAMPING:
            kind, dof = DAMPING[n]
            note = f'{kind} damping pinned at 0 on {dof}: the data do not support it (they pull it negative)'
        elif n in MASS_DOF:
            note = (f'{MASS_DOF[n]} mass pinned at its floor ({MASS_FLOOR:g} x the description\'s rigid '
                    f'{RIGID[n]}): the data pull the force scale below every prior (closed-loop or time-shifted '
                    f'commands, or a wrong thrust law?)')
        elif n == 'M26':
            note = 'sway-yaw added mass at its limit (0.9 sqrt(M22 M66)): the 2x2 mass block would lose definiteness'
        elif re.fullmatch(r'k[fr]\d*', n):
            j = n[2:]
            who = spec.thrusters[int(j)].name if j else 'every thruster'
            way = 'forward' if n[1] == 'f' else 'reverse'
            note = (f'{way} gain of {who} pinned at 0: the data say it does not push that way (dead, derated, or '
                    f'a mapping error?)')
        else:
            note = f'{n} on its {side} bound {bound:g}'
        out.append(dict(param=n, side=side, bound=bound, value=sol[n], note=note))
    return out


# ------------------------------------------------------------------------------------------------- result
@dataclass
class Fit:
    sol: Solution
    actuator: str                  # thrusters | body
    shape: str                     # body only: family[+extra] (model.actuators.body_shape)
    axes: tuple                    # body only: command axes fitted
    delay: float
    lag: float
    current: np.ndarray
    cls: str
    spec: object
    prior: Physical
    n: int
    diag: dict = field(default_factory=dict)
    speed: tuple = ()              # speed-term products fitted: 'uv' and/or 'ur' (SPEED / SPEED_BODY)

    def physical(self):
        """The MAP model as a Physical. A body fit keeps the nominal thrusters; its gains are in ``body_gain()``."""
        s, ph = self.sol, self.prior.copy()
        ph.M = np.diag([s['M0'], s['M1'], s['M2']])
        if 'M26' in s.names:
            ph.M[1, 2] = ph.M[2, 1] = s['M26']
        th = np.zeros((3, P.K))
        for (r, b), nm in TH_NAMES.items():
            if nm in s.names:
                th[r, P.IDX[b]] = s[nm]
        ph.lin = -np.array([th[0, P.IDX['u']], th[1, P.IDX['v']], th[2, P.IDX['r']]])
        ph.quad = -np.array([th[0, P.IDX['u|u|']], th[1, P.IDX['v|v|']], th[2, P.IDX['r|r|']]])
        if 'ca0' in s.names:
            # a body fit's free Coriolis coefficients (ca_i on v r, -u r, -u v) differ from the ones Physical derives
            # from M (coriolis_theta): the difference goes into Theta, so the Physical predicts what the fit fitted
            ref = P.coriolis_theta(ph.M[0, 0], ph.M[1, 1], ph.M[1, 2])
            th[0, P.IDX['vr']] += s['ca0'] - ref[0, P.IDX['vr']]
            th[1, P.IDX['ur']] += -s['ca1'] - ref[1, P.IDX['ur']]
            th[2, P.IDX['uv']] += -s['ca2'] - ref[2, P.IDX['uv']]
            th[0, P.IDX['rr']] -= ref[0, P.IDX['rr']]
            th[2, P.IDX['ur']] -= ref[2, P.IDX['ur']]
        ph.extra = {(r, b): float(th[r, P.IDX[b]]) for r in range(3) for b in P.BASIS
                    if th[r, P.IDX[b]] != 0 and b not in ('u', 'v', 'r', 'u|u|', 'v|v|', 'r|r|')}
        ph.bias = np.array([s.get(f'b{i}') for i in range(3)])
        ph.delay = self.delay
        d = np.array([s.get('cgx'), s.get('cgy'), 0.0])
        for g in self.groups():
            g.apply(ph, s, self.lag, d)
        if ph.vertical is not None and 'Mw' in s.names:
            v = ph.vertical
            v.m_w, v.d1_w, v.d2_w, v.F_net = s['Mw'], -s['dw1'], -s['dw2'], s['fnet']
            if 'Ip' in s.names:
                v.I_p, v.d1_p, v.k_p, v.L_0 = s['Ip'], -s['dp1'], s['kp'], s['off_roll']
            if 'Iq' in s.names:
                v.I_q, v.d1_q, v.k_q, v.M_0 = s['Iq'], -s['dq1'], s['kq'], s['off_pitch']
        return ph

    def groups(self):
        return A.groups(self.spec, self.prior, self.actuator, self.shape, self.axes)

    def body_gain(self):
        """(Gp, Gn) (6,6) for a body-actuator fit; columns of axes not fitted are zero (NaN everywhere for a
        command-free fit: nothing about the commands was measured)."""
        if self.actuator == 'none':
            return BodyGain(np.full((6, 6), np.nan), np.full((6, 6), np.nan), self.shape, self.lag)
        mats = {}
        for pre, _ in body_columns(self.shape, 0.0):
            P = np.zeros((2, 6, 6))
            for k, sg in enumerate('pn'):
                for i in range(6):
                    for j in range(6):
                        P[k, i, j] = self.sol.get(f'{pre}{sg}{i}{j}')
            mats[pre] = (P[0], P[1])
        Gp, Gn = mats.pop('G')
        return BodyGain(Gp, Gn, self.shape, self.lag, mats)


def _inputs(ds, spec, pr, actuator, axes, cmd, body_mixed='drop'):
    """The command streams a fit on ``actuator`` reads, the usable-sample mask, the battery-voltage thrust scale and
    how many multi-axis body samples were left out. Shared by the fit and by ``assemble`` (the information of new
    data under an existing fit)."""
    if ds.volt is not None and np.all(np.isfinite(ds.volt)) and np.median(ds.volt) > 1:
        vs = (np.clip(ds.volt, 1, None) / np.median(ds.volt)) ** 1.2
    else:
        vs = np.ones(len(ds))
    msk = ds.valid & np.all(np.isfinite(cmd), axis=1)    # NaN: this command path was not in use (e.g. body
    cmd = np.nan_to_num(cmd)                              # efforts during per-thruster pulses)
    msk &= level_mask(ds, spec)
    streams = {('thr' if actuator == 'thrusters' else 'body'): cmd}
    for g in A.groups(spec, pr, actuator, 'linear', axes):
        for name in g.streams:
            if name not in streams:
                x = getattr(ds, name, None)
                if x is None:
                    raise ValueError(f'actuator={actuator}: the log has no {name} stream (io.{name}), which this '
                                     f'vehicle\'s {g.key} need')
                msk &= np.all(np.isfinite(x), axis=1)
                streams[name] = np.nan_to_num(x)
    dropped = 0
    if actuator == 'body' and body_mixed == 'drop' and axes:
        # several axes at once: a mixer's per-thruster forward/reverse split depends on the combination, which a
        # sign-split body model cannot represent; use single-axis data when there is enough of it
        multi = np.sum(np.abs(cmd[:, list(axes)]) > 0.1, axis=1) > 1
        if np.sum(msk & ~multi) > 0.5 * np.sum(msk):
            dropped = int(np.sum(msk & multi))
            msk &= ~multi
    return streams, msk, vs, dropped


def level_mask(ds, spec, limit=None):
    """Samples where a submerged vehicle is near its trim attitude (ATTITUDE_MAX); all True otherwise."""
    limit = ATTITUDE_MAX if limit is None else limit
    if not getattr(spec, 'submerged', False) or ds.vert is None:
        return np.ones(len(ds), bool)
    out = np.ones(len(ds), bool)
    for k in ('phi', 'theta'):
        a = np.asarray(ds.vert[k], float)
        if np.all(np.isfinite(a)):
            out &= np.abs(a - np.median(a)) < limit
    return out


def _build(ds, spec, pr, actuator, axes, streams, delay, lag, cur, shp, rows, cls, vs, gains, vertical, bollard,
           speed=True, cache=None):
    gs = A.groups(spec, pr, actuator, shp, axes)
    if cache is not None and 'st' in cache:
        st = cache['st']
    else:
        st = {}
        for g in gs:
            for name, measured in g.streams.items():
                if name not in st:
                    raw = streams[name]
                    st[name] = raw if measured else actuator_state(raw, ds.dt, delay, lag)
        if cache is not None:
            cache['st'] = st
    md = _assemble(ds, spec, pr, rows, st, gs, cls, cur, vs, gains, vertical, speed, cache)
    if bollard is not None:
        coefs = {}
        for g in gs:
            coefs.update(g.bollard(gains))
        md.extra.append((coefs, float(bollard), GAIN_SD['bollard'] * float(bollard)))
    return md


def assemble(f, ds):
    """The fit's equations (``Model``) on another dataset ``ds`` under an existing fit ``f``: the same command
    streams, delay, lag, current, actuator shape and axes, so the regressor rows are exactly the ones the fit would
    add if ``ds`` were part of its data. None when ``ds`` has no command stream for this fit or no usable sample."""
    cmd = ds.thr if f.actuator == 'thrusters' else ds.body
    if f.actuator == 'none' or cmd is None:
        return None
    try:
        streams, msk, vs, _ = _inputs(ds, f.spec, f.prior, f.actuator, f.axes, cmd)
    except ValueError:
        return None
    if f.actuator == 'body' and f.axes and f.diag.get('dropped_multi_axis'):
        multi = np.sum(np.abs(np.nan_to_num(cmd)[:, list(f.axes)]) > 0.1, axis=1) > 1
        msk &= ~multi
    if msk.sum() < 5:
        return None
    return _build(ds, f.spec, f.prior, f.actuator, f.axes, streams, f.delay, f.lag, f.current, f.shape, msk, f.cls,
                  vs, 'per', True, None, getattr(f, 'speed', False))


def information(f, ds):
    """Linearised (Gauss-Newton) information ``ds`` would add to the fit ``f``'s parameters, at its MAP, with its
    residual noise levels and correlation times: J^T J in ``f.sol.names`` order, before the interval calibration
    (``INTERVAL_SCALE``; divide the fit's covariance by its square to compare). Parameters the new data do not
    touch get zero rows; parameters only the new data have (a channel the fit never saw) are ignored."""
    names = f.sol.names
    out = np.zeros((len(names), len(names)))
    md = assemble(f, ds)
    if md is None:
        return out
    pnames, mnames = list(md.params), list(md.masses)
    allm = pnames + mnames
    im = {n: len(pnames) + i for i, n in enumerate(mnames)}
    x = np.array([f.sol.get(n, md.params[n][0]) for n in pnames] + [f.sol.get(n, md.masses[n][0]) for n in mnames])
    th, Mv = x[:len(pnames)], {n: x[im[n]] for n in mnames}
    ip = {n: i for i, n in enumerate(pnames)}
    X = []
    for e in md.eqs:
        Xe = np.zeros((len(e.acc), len(pnames)))
        for k, col in e.cols.items():
            Xe[:, ip[k]] = col
        X.append(Xe)
    tau = getattr(f.sol, 'tau', {}) or {}
    rows = []
    cp = None
    if md.pair:
        iv, ir = md.pair
        fv = X[iv] @ th + (sum(col * Mv[k] for k, col in md.eqs[iv].cor.items()) if md.eqs[iv].cor else 0.0)
        fr = X[ir] @ th + (sum(col * Mv[k] for k, col in md.eqs[ir].cor.items()) if md.eqs[ir].cor else 0.0)
        m22, m66, m26 = Mv[md.eqs[iv].mass], Mv[md.eqs[ir].mass], Mv['M26']
        D = m22 * m66 - m26 * m26
        cp = (fv, fr, (m66 * fv - m26 * fr) / D, (m22 * fr - m26 * fv) / D, D)
    for i, (e, Xe) in enumerate(zip(md.eqs, X)):
        s = f.sol.sigma.get(e.name)
        if s is None:                               # an equation the fit did not have
            continue
        w = 1.0 / (s * np.sqrt(max(float(tau.get(e.name, 1.0)), 1.0)))
        if md.pair and i in md.pair:
            rows.append(_pair_jac(md, X, md.pair, i, Mv, cp, w, len(pnames), allm, im))
        else:
            rows.append(_eq_jac(e, Xe, th, Mv, w, len(pnames), len(allm), im))
    if not rows:
        return out
    J = np.vstack(rows)
    idx = {n: i for i, n in enumerate(names)}
    keep = [j for j, n in enumerate(allm) if n in idx]
    J = J[:, keep]
    at = [idx[allm[j]] for j in keep]
    out[np.ix_(at, at)] = J.T @ J
    return out


def fit(ds: Dataset, spec, actuator='auto', cls='auto', shape='auto', prior=None, gains='per',
        current='auto', delays=DELAYS, lags=LAGS, ess=None, vertical=True, bollard=None, body_mixed='drop',
        body_extra=None, speed_terms=None):
    """Fit the model. ``prior``: None/'default' (hydroid.model.physical.nominal from the description), a Physical, or
    'learned' (hydroid.est.prior_learned: the context-conditioned prior's mean and sd). ``speed_terms`` (default SPEED_TERMS, on when the description has control surfaces): the speed-dependent sway-yaw terms Y_uv, Y_ur, N_uv,
    N_ur (Physical.speed_terms). ``bollard``: measured total forward thrust (N) at full surge command, if you have one (it
    pins the force scale far tighter than the datasheet).

    Body path: ``shape`` is the family (linear | quadratic, 'auto' picks by residual on the family column alone, with
    the delay and lag); ``body_extra`` (default BODY_EXTRA) adds columns for the current search and the final fit.

    ``cls`` (model.planar.CLASSES), 'auto': 'coupled' on per-thruster commands, else 'diagonal'. A hull's coupled
    damping is the cross-flow drag of yawing sway (Y_|r|v, N_|v|r, model.planar.COUPLED). With the thruster geometry
    known it is identifiable; with free body gains it is confounded with the cross gains (both scale with the steady
    state), so a body fit stays diagonal. A description with control surfaces turns the speed terms on (fin lift is
    u v / u r; dev torpedo_fins 10 s error 2.6 -> 2.0 m, generality dev-4 2.3 -> 0.5 m)."""
    if isinstance(prior, str) and prior == 'default':
        prior = None
    if prior is not None and not hasattr(prior, 'M'):
        # 'learned' (or a LearnedPrior / npz path): hydroid.est.prior_learned mapped to the planar Physical
        from . import prior_learned as PLR
        prior, ov = PLR.physical(spec, None if (isinstance(prior, str) and prior == 'learned') else prior)
        prior.prior_overrides = ov
    pr = prior or nominal(spec)
    if actuator == 'auto':
        actuator_ = 'thrusters' if ds.thr is not None and np.any(np.abs(ds.thr) > 0.05) else 'body'
    else:
        actuator_ = actuator
    if cls == 'auto':
        cls = 'coupled' if actuator_ == 'thrusters' else 'diagonal'
    speed_on = (SPEED_TERMS or bool(getattr(spec, 'surfaces', None))) if speed_terms is None else bool(speed_terms)
    if actuator == 'none':
        return _fit_none(ds, spec, pr, cls, current, ess, vertical, speed_on)
    if actuator == 'auto':
        actuator = 'thrusters' if ds.thr is not None and np.any(np.abs(ds.thr) > 0.05) else 'body'
    cmd = ds.thr if actuator == 'thrusters' else ds.body
    if cmd is None:
        raise ValueError(f'actuator={actuator}: the log has no {actuator} command stream')
    axes = ()
    if actuator == 'body':
        axes = tuple(j for j in range(6) if np.any(np.abs(cmd[:, j]) > 0.05)
                     and (j in PLANAR or (vertical and spec.submerged and j in VERTICAL)))
        if getattr(spec, 'surfaces', None):
            # surfaces are their own kind (measured deflections); body gains model only what the thrusters push
            from ..model.actuators import AXES
            axes = tuple(j for j in axes if AXES[j] in spec.axes())
    streams, msk, vs, dropped = _inputs(ds, spec, pr, actuator, axes, cmd, body_mixed)
    speed, moving = speed_excited(ds, msk) if speed_on else ((), {})
    ess = ess if ess is not None else max(1.0, 0.3 / ds.dt)
    shapes = ('linear', 'quadratic') if (actuator == 'body' and shape == 'auto') else (
        (shape if shape != 'auto' else 'linear'),)
    cur0 = current_from_still(ds) if isinstance(current, str) else np.asarray(current, float)
    sub = np.zeros(len(ds), bool)
    sub[::3] = True

    def build(delay, lag, cur, shp, rows, cache=None):
        return _build(ds, spec, pr, actuator, axes, streams, delay, lag, cur, shp, rows, cls, vs, gains, vertical,
                      bollard, speed, cache)

    rows_sub = msk & sub
    best = None
    for shp in shapes:
        for d in delays:
            for lg in lags:
                sol = _linear(build(d, lg, cur0, shp, rows_sub))
                if best is None or sol.rss < best[0]:
                    best = (sol.rss, d, lg, shp)
    _, d, lg, shp = best
    extra = BODY_EXTRA if body_extra is None else body_extra
    if actuator == 'body' and extra and '+' not in shp:
        shp = f'{shp}+{extra}'
        body_shape(shp)
    cur = cur0
    if isinstance(current, str) and current == 'auto':
        cache = {}                                  # actuator regressors do not move with the current
        f = lambda c: _linear(build(d, lg, c, shp, rows_sub, cache)).rss
        cur = minimize(f, cur0, method='Nelder-Mead', options=dict(xatol=2e-3, fatol=1e-3, maxiter=60)).x
    md = build(d, lg, cur, shp, msk)
    lin = _linear(md, ess=ess)
    sol = _nonlinear(md, lin.mean, ess=ess)
    sol.cov = sol.cov * INTERVAL_SCALE.get(actuator, 1.0) ** 2
    return Fit(sol, actuator, shp, axes, d, lg, np.asarray(cur), cls, spec, pr, int(msk.sum()),
               dict(sigma=sol.sigma, tau=getattr(sol, 'tau', {}), dropped_multi_axis=dropped, bollard=bollard,
                    dropped_attitude=int(np.sum(ds.valid & ~level_mask(ds, spec))),
                    constraints=constraint_report(sol, spec), speed_excitation=moving,
                    notes=_speed_notes(speed_on, speed, moving)), speed=speed)


# ------------------------------------------------------------------------------------------------- command-free
def coast_mask(ds, settle_s=1.0, moving=0.08):
    """Samples with no thrust: every recorded command quiet for ``settle_s`` (the thrust has died away). With no
    command recorded at all, odometry alone: every planar axis either decelerating or slower than ``moving`` (drifting
    with the current) for ``settle_s``. That also admits braking by reverse thrust and slow thrusting, so a command
    tap is always better."""
    cmds = [np.nan_to_num(x) for x in (ds.thr, ds.body) if x is not None]
    if cmds:
        quiet = np.all(np.hstack([np.abs(c) < 1e-3 for c in cmds]), axis=1)
    else:
        mv = np.abs(ds.nu) > moving
        quiet = np.all(~mv | (ds.nu * ds.nud < 0), axis=1)
    run = np.zeros(len(ds))
    for i in range(len(ds)):
        run[i] = (run[i - 1] if i else 0.0) + ds.dt if quiet[i] else 0.0
    return run >= settle_s


def _fit_none(ds, spec, pr, cls, current, ess, vertical, speed_on=True):
    """Decays, coasts and stills only: no actuator term, so only what does not need a force scale is identified
    (damping and bias relative to the mass, the current, restoring relative to inertia, static trim). Masses keep
    their prior; every command-dependent number is withheld downstream (export.derive)."""
    # thrust has died away after the command delay plus three actuator lags (the prior's: nothing here measures them)
    settle = float(pr.delay + 3 * np.max(pr.thr.lag)) if pr.thr is not None and pr.thr.n else 0.5
    msk = ds.valid & coast_mask(ds, settle_s=max(settle, 2 * ds.dt))
    if msk.sum() < 50:
        raise ValueError(f'actuator=none: fewer than 50 coasting samples (no command for {settle:.2f} s); record '
                         f'stills and let the vehicle coast after each push')
    ess = ess if ess is not None else max(1.0, 0.3 / ds.dt)
    speed, moving = speed_excited(ds, msk) if speed_on else ((), {})
    vs = np.ones(len(ds))
    cur0 = current_from_still(ds) if isinstance(current, str) else np.asarray(current, float)
    sub = np.zeros(len(ds), bool)
    sub[::3] = True
    build = lambda cur, rows: _assemble(ds, spec, pr, rows, {}, [], cls, cur, vs, 'per', vertical, speed)
    cur = cur0
    if isinstance(current, str) and current == 'auto':
        f = lambda c: _linear(build(c, msk & sub)).rss
        cur = minimize(f, cur0, method='Nelder-Mead', options=dict(xatol=2e-3, fatol=1e-3, maxiter=60)).x
    md = build(cur, msk)
    sol = _nonlinear(md, _linear(md, ess=ess).mean, ess=ess)
    sol.cov = sol.cov * INTERVAL_SCALE['none'] ** 2
    return Fit(sol, 'none', 'linear', (), 0.0, 0.0, np.asarray(cur), cls, spec, pr, int(msk.sum()),
               dict(sigma=sol.sigma, tau=getattr(sol, 'tau', {}), dropped_multi_axis=0, bollard=None,
                    coast_samples=int(msk.sum()), constraints=constraint_report(sol, spec), speed_excitation=moving,
                    notes=_speed_notes(speed_on, speed, moving)), speed=speed)
