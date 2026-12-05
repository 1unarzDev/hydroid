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

from .. import actuate as A
from ..actuate.body import nominal_body_gain  # noqa: F401  (re-exported: derive and older callers)
from ..actuate.thruster import DATASHEET_SD
from ..model import planar as P
from ..model.actuators import PLANAR, VERTICAL, BodyGain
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


def actuator_state(cmd, dt, delay, lag):
    """Thruster (or effort) state: the command held, shifted by ``delay`` and passed through a first-order lag."""
    k = int(round(delay / dt))
    c = np.vstack([np.repeat(cmd[:1], k, 0), cmd[:len(cmd) - k]]) if k else cmd.copy()
    if lag <= 0:
        return c
    al = 1.0 - np.exp(-dt / lag)
    a = np.empty_like(c)
    a[0] = c[0]
    for i in range(1, len(c)):
        a[i] = a[i - 1] + al * (c[i] - a[i - 1])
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

    def param(self, name, mu, sd):
        self.params.setdefault(name, (float(mu), max(float(sd), 1e-9)))
        return name


def _assemble(ds, spec, pr, msk, st, groups, cls, cur, vs, gains, vertical):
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
    if all(g.ties_masses for g in groups):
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
    for (rw, b) in P.CLASSES[cls]:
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
    _actuator_cols(md, eqs, ds, groups, msk, st, nu_r, vs, gains)
    md.eqs = eqs
    return md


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


def _actuator_cols(md, eqs, ds, groups, msk, st, nu_r, vs, gains):
    """Each kind's regressors, smoothed like the velocities, masked, and added into the equation of each wrench row
    they touch; then the CG-offset term over the prior-gain forces of every actuator that has an application point."""
    rows = [EQ_ROW[e.name] for e in eqs]
    sm = lambda x: ds.smooth(x)[msk]
    refs = []
    for g in groups:
        for nm, mu, sd in g.params(rows, gains):
            md.param(nm, mu, sd)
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
                    e.cols[nm] = e.cols.get(nm, 0) + col
        ref = g.reference_force(st, nu_r, vs, sm)
        if ref is not None:
            refs.append(ref)
    if refs:
        # CG offset (a lever-arm error): extra yaw moment -dx Fy + dy Fx, with the forces at the prior gains
        F = sum(refs)
        md.param('cgx', 0.0, 0.05)
        md.param('cgy', 0.0, 0.05)
        for e in eqs:
            if e.name == 'yaw':
                e.cols['cgx'] = -F[:, 1]
                e.cols['cgy'] = F[:, 0]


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
    return prob.solve(iters=iters, ess=ess)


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


def _nonlinear(md, x0_lin, iters=3, ess=1.0):
    pnames = list(md.params)
    mnames = list(md.masses)
    names = pnames + mnames
    ip = {n: i for i, n in enumerate(pnames)}
    im = {n: len(pnames) + i for i, n in enumerate(mnames)}
    mu = np.array([md.params[n][0] for n in pnames] + [md.masses[n][0] for n in mnames])
    sd = np.array([md.params[n][1] for n in pnames] + [md.masses[n][1] for n in mnames])
    X = []
    for e in md.eqs:
        Xe = np.zeros((len(e.acc), len(pnames)))
        for k, col in e.cols.items():
            Xe[:, ip[k]] = col
        X.append(Xe)
    x0 = np.concatenate([x0_lin, [md.masses[n][0] for n in mnames]])
    sig = [max(float(np.std(e.acc)) * 0.2, 1e-6) for e in md.eqs]

    def split(x):
        return x[:len(pnames)], {n: x[im[n]] for n in mnames}

    ess_eq = [float(ess)] * len(md.eqs)
    pair = md.pair

    def force(i, th, Mv):
        e = md.eqs[i]
        cor = sum(col * Mv[k] for k, col in e.cor.items()) if e.cor else 0.0
        return X[i] @ th + cor

    def coupled(th, Mv):
        """Sway and yaw through the 2x2 block: (f_v, f_r, pred_v, pred_r, det)."""
        iv, ir = pair
        fv, fr = force(iv, th, Mv), force(ir, th, Mv)
        m22, m66, m26 = Mv[md.eqs[iv].mass], Mv[md.eqs[ir].mass], Mv['M26']
        D = m22 * m66 - m26 * m26
        return fv, fr, (m66 * fv - m26 * fr) / D, (m22 * fr - m26 * fv) / D, D

    def predict(i, th, Mv, cp):
        if pair and i in pair:
            return cp[2] if i == pair[0] else cp[3]
        return force(i, th, Mv) / Mv[md.eqs[i].mass]

    def resid(x, sig):
        th, Mv = split(x)
        out = []
        cp = coupled(th, Mv) if pair else None
        for i, (e, Xe, s, q) in enumerate(zip(md.eqs, X, sig, ess_eq)):
            if pair and i in pair:
                out.append((e.acc - predict(i, th, Mv, cp)) / (s * np.sqrt(q)))
                continue
            cor = sum(col * Mv[k] for k, col in e.cor.items()) if e.cor else 0.0
            out.append((e.acc - (Xe @ th + cor) / Mv[e.mass]) / (s * np.sqrt(q)))
        out.append((x - mu) / sd)
        for coefs, val, s in md.extra:
            out.append(np.array([(sum(c * x[names.index(k)] for k, c in coefs.items()) - val) / s]))
        return np.concatenate(out)

    def jac(x, sig):
        th, Mv = split(x)
        J = []
        cp = coupled(th, Mv) if pair else None
        for i, (e, Xe, s, q) in enumerate(zip(md.eqs, X, sig, ess_eq)):
            w = 1.0 / (s * np.sqrt(q))
            if pair and i in pair:
                J.append(_pair_jac(md, X, pair, i, Mv, cp, w, len(pnames), names, im))
                continue
            J.append(_eq_jac(e, Xe, th, Mv, w, len(pnames), len(names), im))
        J.append(np.diag(1.0 / sd))
        for coefs, val, s in md.extra:
            row = np.zeros(len(names))
            for k, c in coefs.items():
                row[names.index(k)] = c / s
            J.append(row[None])
        return np.vstack(J)

    # Every equation divides by its mass, and scaling all masses, coefficients, gains and biases by one factor c
    # changes no prediction, c < 0 included: an unbounded solver can step across M = 0 into that mirror (negative
    # masses and gains, seen on a sub's quick plan). Masses stay positive.
    lo = np.full(len(names), -np.inf)
    hi = np.full(len(names), np.inf)
    for n in mnames:
        lo[im[n]] = 0.05 * abs(md.masses[n][0])
    if 'M26' in md.masses:      # the block stays positive definite: |m26| < sqrt(m22 m66) (90 % of the priors')
        lim = 0.9 * np.sqrt(md.masses['M1'][0] * md.masses['M2'][0])
        lo[im['M26']], hi[im['M26']] = -lim, lim
    # Thruster gains stay >= 0: a thruster that pushes the other way is caught before the fit (hydroid.est.signs),
    # so a negative gain here could only be the solver trading a weak thruster's gain against its neighbours'.
    for k, n in enumerate(names):
        if re.fullmatch(r'k[fr]\d*', n):
            lo[k] = 0.0
    bounds = (lo, hi)
    x = np.array(x0, float)
    x = np.maximum(x, np.where(np.isfinite(lo), lo, -np.inf))
    for n in mnames:
        x[im[n]] = max(x[im[n]], 1.01 * lo[im[n]]) if n != 'M26' else float(np.clip(x[im[n]], 0.99 * lo[im[n]],
                                                                                    0.99 * hi[im[n]]))
    for _ in range(iters):
        res = least_squares(resid, x, jac=jac, args=(sig,), method='trf', x_scale=sd, max_nfev=200, bounds=bounds)
        x = res.x
        th, Mv = split(x)
        new = []
        cp = coupled(th, Mv) if pair else None
        for i, (e, Xe) in enumerate(zip(md.eqs, X)):
            if pair and i in pair:
                r = e.acc - predict(i, th, Mv, cp)
            else:
                cor = sum(col * Mv[k] for k, col in e.cor.items()) if e.cor else 0.0
                r = e.acc - (Xe @ th + cor) / Mv[e.mass]
            new.append(max(float(np.sqrt(np.mean(r * r))), 1e-9))
            ess_eq[i] = max(float(ess), tau_int(r))          # data-driven: never below the smoothing floor
        sig = new
    J = jac(x, sig)
    cov = np.linalg.pinv(J.T @ J)
    nll = sum(len(e.acc) * np.log(s) for e, s in zip(md.eqs, sig))
    sol = Solution(names, x, 0.5 * (cov + cov.T), {e.name: s for e, s in zip(md.eqs, sig)}, nll)
    sol.tau = {e.name: q for e, q in zip(md.eqs, ess_eq)}
    return sol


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


# ------------------------------------------------------------------------------------------------- result
@dataclass
class Fit:
    sol: Solution
    actuator: str                  # thrusters | body
    shape: str                     # body only: linear | quadratic
    axes: tuple                    # body only: command axes fitted
    delay: float
    lag: float
    current: np.ndarray
    cls: str
    spec: object
    prior: Physical
    n: int
    diag: dict = field(default_factory=dict)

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
        ph.extra = {(r, b): th[r, P.IDX[b]] for r in range(3) for b in P.BASIS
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
        Gp, Gn = np.zeros((6, 6)), np.zeros((6, 6))
        for i in range(6):
            for j in range(6):
                Gp[i, j] = self.sol.get(f'Gp{i}{j}')
                Gn[i, j] = self.sol.get(f'Gn{i}{j}')
        return BodyGain(Gp, Gn, self.shape, self.lag)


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


def _build(ds, spec, pr, actuator, axes, streams, delay, lag, cur, shp, rows, cls, vs, gains, vertical, bollard):
    gs = A.groups(spec, pr, actuator, shp, axes)
    st = {}
    for g in gs:
        for name, measured in g.streams.items():
            if name not in st:
                raw = streams[name]
                st[name] = raw if measured else actuator_state(raw, ds.dt, delay, lag)
    md = _assemble(ds, spec, pr, rows, st, gs, cls, cur, vs, gains, vertical)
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
                  vs, 'per', True, None)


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
        current='auto', delays=DELAYS, lags=LAGS, ess=None, vertical=True, bollard=None, body_mixed='drop'):
    """Fit the model. ``bollard``: measured total forward thrust (N) at full surge command, if you have one (it
    pins the force scale far tighter than the datasheet).

    ``cls`` (model.planar.CLASSES), 'auto': 'coupled' on per-thruster commands, else 'diagonal'. A hull's coupled
    damping (yaw moment from sway speed N_v, sway force from yaw rate Y_r) is real; left out, a steady sway hold's
    N_v v is read as a CG offset along x and a front/rear thruster imbalance (dev-4: pvc_sub cgx 2-3.5 sd off, the
    decoupling then over-corrects yaw). With the thruster geometry known it is identifiable; with free body gains
    it is confounded with the cross gains (both scale with the steady state), so a body fit stays diagonal."""
    pr = prior or nominal(spec)
    if actuator == 'auto':
        actuator_ = 'thrusters' if ds.thr is not None and np.any(np.abs(ds.thr) > 0.05) else 'body'
    else:
        actuator_ = actuator
    if cls == 'auto':
        cls = 'coupled' if actuator_ == 'thrusters' else 'diagonal'
    if actuator == 'none':
        return _fit_none(ds, spec, pr, cls, current, ess, vertical)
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
    ess = ess if ess is not None else max(1.0, 0.3 / ds.dt)
    shapes = ('linear', 'quadratic') if (actuator == 'body' and shape == 'auto') else (
        (shape if shape != 'auto' else 'linear'),)
    cur0 = current_from_still(ds) if isinstance(current, str) else np.asarray(current, float)
    sub = np.zeros(len(ds), bool)
    sub[::3] = True

    def build(delay, lag, cur, shp, rows):
        return _build(ds, spec, pr, actuator, axes, streams, delay, lag, cur, shp, rows, cls, vs, gains, vertical,
                      bollard)

    best = None
    for shp in shapes:
        for d in delays:
            for lg in lags:
                sol = _linear(build(d, lg, cur0, shp, msk & sub))
                if best is None or sol.rss < best[0]:
                    best = (sol.rss, d, lg, shp)
    _, d, lg, shp = best
    cur = cur0
    if isinstance(current, str) and current == 'auto':
        f = lambda c: _linear(build(d, lg, c, shp, msk & sub)).rss
        cur = minimize(f, cur0, method='Nelder-Mead', options=dict(xatol=2e-3, fatol=1e-3, maxiter=60)).x
    md = build(d, lg, cur, shp, msk)
    lin = _linear(md, ess=ess)
    sol = _nonlinear(md, lin.mean, ess=ess)
    sol.cov = sol.cov * INTERVAL_SCALE.get(actuator, 1.0) ** 2
    return Fit(sol, actuator, shp, axes, d, lg, np.asarray(cur), cls, spec, pr, int(msk.sum()),
               dict(sigma=sol.sigma, tau=getattr(sol, 'tau', {}), dropped_multi_axis=dropped, bollard=bollard))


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


def _fit_none(ds, spec, pr, cls, current, ess, vertical):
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
    vs = np.ones(len(ds))
    cur0 = current_from_still(ds) if isinstance(current, str) else np.asarray(current, float)
    sub = np.zeros(len(ds), bool)
    sub[::3] = True
    build = lambda cur, rows: _assemble(ds, spec, pr, rows, {}, [], cls, cur, vs, 'per', vertical)
    cur = cur0
    if isinstance(current, str) and current == 'auto':
        f = lambda c: _linear(build(c, msk & sub)).rss
        cur = minimize(f, cur0, method='Nelder-Mead', options=dict(xatol=2e-3, fatol=1e-3, maxiter=60)).x
    md = build(cur, msk)
    sol = _nonlinear(md, _linear(md, ess=ess).mean, ess=ess)
    sol.cov = sol.cov * INTERVAL_SCALE['none'] ** 2
    return Fit(sol, 'none', 'linear', (), 0.0, 0.0, np.asarray(cur), cls, spec, pr, int(msk.sum()),
               dict(sigma=sol.sigma, tau=getattr(sol, 'tau', {}), dropped_multi_axis=0, bollard=None,
                    coast_samples=int(msk.sum())))
