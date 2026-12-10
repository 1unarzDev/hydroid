"""The 6-DOF model card: Fossen's equations with a DOF mask, written once for numpy and jax (``xp``).

    M nu_dot + C(nu) nu + D(nu) nu + g(eta) = tau_thr(a) + b

* Frames: world NED, body FRD, Euler ZYX (roll, pitch, yaw); wrench order X Y Z K M N (hydroid.model.actuators).
* ``dofs``: the active degrees of freedom, (0, 1, 5) for a surface vessel (heave/roll/pitch held by the water plane
  and treated as constraints), all six for a submerged one. Inactive velocities are zero and their rows are dropped.
* M is the total (rigid + added) mass, diagonal per active DOF plus the couplings a port/starboard-symmetric body
  allows (sway-yaw m26, sway-roll m24, roll-yaw m46, surge-pitch m15, heave-pitch m35). Rigid and added mass are not
  separable from motion alone; control only needs the total. The weighed rigid mass, when known, is a prior floor.
* C is the Kirchhoff form of M (Fossen 2011 eq. 3.46) — valid for the rigid-body and added-mass parts alike.
* D: linear + quadratic per active DOF (positive).
* g: restoring for submerged vehicles, linear in four parameters: net weight W-B (N) and the moment coefficients
  (x_g W - x_b B, y_g W - y_b B, z_g W - z_b B) (N m); Fossen 2011 eq. 4.6.
* tau_thr: per-thruster thrust k+/- s(a) with the propeller law s(a) = a|a| outside the deadband (the same law as
  hydroid.model.actuators.prop_shape), optionally scaled by (V/V0)^gamma, through the allocation about the CG; the CG
  offset r_g (x, y[, z]) moves every lever arm. Command delay and first-order lag are applied to the command
  sequence before the law (``effective_commands``).
* b: body-frame disturbance acceleration (current, tether, wakes, wall effects, bias), a state of the estimator, not a
  parameter; in acceleration units so it cannot break the force-scale symmetry.

The parameter vector ``theta`` is unconstrained: positive quantities are stored as logs. ``Layout`` names every
coordinate and knows its prior; nothing is ever pinned at a true value (REALITY §2): every coordinate has a prior
with a finite sd and the data decide.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

G = 9.80665
SURFACE = (0, 1, 5)
SUBMERGED = (0, 1, 2, 3, 4, 5)
COUPLINGS = ((1, 5), (1, 3), (3, 5), (0, 4), (2, 4))     # allowed by port/starboard symmetry
V0 = 16.0


@dataclass
class Layout:
    """Names, slices and priors of theta for one vehicle."""
    dofs: tuple
    n_thr: int
    couplings: tuple
    restoring: bool
    xterms: tuple = ()             # speed-dependent manoeuvring terms: (row, col) -> force -= Dx * u * nu[col]
    names: list = field(default_factory=list)
    sl: dict = field(default_factory=dict)
    mu: np.ndarray = None
    sd: np.ndarray = None

    def add(self, key, mu, sd, labels=None):
        mu = np.atleast_1d(np.asarray(mu, float))
        sd = np.broadcast_to(np.atleast_1d(np.asarray(sd, float)), mu.shape)
        a = len(self.names)
        labels = labels or ([key] if mu.size == 1 else [f'{key}[{i}]' for i in range(mu.size)])
        self.names += list(labels)
        self.sl[key] = slice(a, a + mu.size)
        self.mu = mu.copy() if self.mu is None else np.concatenate([self.mu, mu])
        self.sd = sd.copy() if self.sd is None else np.concatenate([self.sd, sd])

    @property
    def p(self):
        return len(self.names)

    def get(self, theta, key):
        return theta[self.sl[key]]


def _ax(i):
    return 'XYZKMN'[i]


def layout(spec, nominal_phys=None, dofs=None, couplings=None, mass_known=None, sd_scale=1.0, speed_terms=True):
    """Theta layout and priors from a vehicle description (hydroid.describe.spec.VehicleSpec).

    Priors are deliberately wide (factor ~e on masses/damping/gains): the description is rough. ``mass_known``: a
    weighed rigid mass (kg); then the total masses get it as their centre-ish (added mass on top) with a tighter sd on
    the force scale. ``nominal_phys``: hydroid.model.physical.nominal(spec) supplies the planar centres."""
    from . import physical as PH
    dofs = tuple(dofs or (SUBMERGED if spec.submerged else SURFACE))
    ph = nominal_phys or PH.nominal(spec)
    if couplings is None:
        couplings = tuple(c for c in COUPLINGS if c[0] in dofs and c[1] in dofs)
        if not getattr(spec, 'slender', False):
            couplings = tuple(c for c in couplings if c != (1, 5)) if not spec.submerged else couplings
    L = Layout(dofs=dofs, n_thr=spec.n, couplings=tuple(couplings), restoring=spec.submerged)
    m = float(mass_known or spec.mass)
    I = np.diag(spec.inertia)
    fr = PH.ADDED['submerged' if spec.submerged else 'surface']
    # total mass centres per DOF: rigid * (1 + added fraction)
    frac = dict(zip((0, 1, 5, 2, 3, 4), fr)) if spec.submerged else dict(zip((0, 1, 5), fr))
    rigid = {0: m, 1: m, 2: m, 3: I[0], 4: I[1], 5: I[2]}
    mu_M = [rigid[i] * (1 + frac.get(i, 0.3)) for i in dofs]
    sd_m = 0.25 if mass_known else 0.7
    L.add('logM', np.log(mu_M), sd_m * sd_scale, [f'logM_{_ax(i)}' for i in dofs])
    if couplings:
        sc = [0.25 * np.sqrt(rigid[i] * rigid[j]) for i, j in couplings]
        L.add('Mc', np.zeros(len(couplings)), sc, [f'M_{_ax(i)}{_ax(j)}' for i, j in couplings])
    # damping centres: the nominal planar model, rules of thumb elsewhere
    lin = {0: ph.lin[0], 1: ph.lin[1], 5: ph.lin[2]}
    quad = {0: ph.quad[0], 1: ph.quad[1], 5: ph.quad[2]}
    if ph.vertical is not None:
        v = ph.vertical
        lin.update({2: v.d1_w, 3: v.d1_p, 4: v.d1_q})
        quad.update({2: v.d2_w, 3: 0.1 * v.d1_p, 4: 0.1 * v.d1_q})
    L.add('logD1', np.log([max(lin.get(i, 1.0), 1e-3) for i in dofs]), 1.2 * sd_scale,
          [f'logD1_{_ax(i)}' for i in dofs])
    L.add('logD2', np.log([max(quad.get(i, 1.0), 1e-3) for i in dofs]), 1.2 * sd_scale,
          [f'logD2_{_ax(i)}' for i in dofs])
    # Linear manoeuvring derivatives scaled with surge speed (Fossen 2011 §7.1; Clarke et al. 1983): Y_v u v, Y_r u r,
    # N_v u v, N_r u r. Why: sway-yaw coupling at speed (the hydrodynamic N_v beyond the Munk moment the masses fix)
    # decides whether a fast surge hold stays straight; without it heading diverges at speed (world catamaran 12-06:
    # 0.8 rad yaw error at 10 s for every card fit; owner boat: fast holds split into turns). Sign free, prior 0.
    if speed_terms and 0 in dofs and 1 in dofs and 5 in dofs:
        pairs = ((1, 1), (1, 5), (5, 1), (5, 5))
        Mi = dict(zip(dofs, mu_M))
        hb = getattr(spec, 'hull_box', None)
        Lh = float(hb[1] - hb[0]) if hb else 1.0
        L.xterms = pairs
        L.add('Dx', np.zeros(4), [2.0 * np.sqrt(Mi[i] * Mi[j]) / Lh * sd_scale for i, j in pairs],
              ['Dx_Yuv', 'Dx_Yur', 'Dx_Nuv', 'Dx_Nur'])
    if L.restoring:
        Wn_sd = 0.05 * m * G
        k = m * G * 0.02                                      # BG ~ 2 cm
        wn = float(getattr(spec, 'prior', {}).get('wet_weight_n', 0.0))   # W - B if the description states it
        L.add('rest', [wn, 0.0, 0.0, k], [Wn_sd, 0.3 * k + 0.05, 0.3 * k + 0.05, 2.0 * k],
              ['W-B', 'xgW-xbB', 'ygW-ybB', 'zgW-zbB'])
    kf = np.array([t.kf for t in spec.thrusters], float)
    kr = np.array([t.kr for t in spec.thrusters], float)
    L.add('logkf', np.log(np.maximum(kf, 1e-3)), 0.5 * sd_scale, [f'logkf_{t.name}' for t in spec.thrusters])
    L.add('logkr', np.log(np.maximum(kr, 1e-3)), 0.5 * sd_scale, [f'logkr_{t.name}' for t in spec.thrusters])
    L.add('rg', np.zeros(2), 0.05, ['rg_x', 'rg_y'])
    L.add('logdelay', np.log(0.15), 0.8, ['logdelay'])
    L.add('loglag', np.log(0.1), 0.8, ['loglag'])
    return L


# ------------------------------------------------------------------------------------------------ the card
@dataclass
class Card:
    """A fitted (or prior) 6-DOF model: layout + theta (+ covariance)."""
    layout: Layout
    theta: np.ndarray
    cov: np.ndarray = None
    A0: np.ndarray = None          # (6, n) allocation about the description's origin (per newton)
    pos: np.ndarray = None         # (n, 3) thruster positions (FRD, from the description's origin)
    dirs: np.ndarray = None        # (n, 3) thrust directions
    deadband: np.ndarray = None    # (n,) command fraction
    info: dict = field(default_factory=dict)

    @classmethod
    def prior(cls, spec, **kw):
        L = layout(spec, **kw)
        pos = np.array([t.pos for t in spec.thrusters], float)
        dirs = np.array([t.dir for t in spec.thrusters], float)
        db = np.array([t.deadband for t in spec.thrusters], float)
        return cls(L, L.mu.copy(), np.diag(L.sd ** 2), spec.allocation(), pos, dirs, db)

    def value(self, key):
        v = self.layout.get(self.theta, key)
        return np.exp(v) if key.startswith('log') else v

    def sd(self, key):
        if self.cov is None:
            return None
        s = self.layout.sl[key]
        return np.sqrt(np.diag(self.cov)[s])

    def summary(self):
        out = {}
        for n, v, s in zip(self.layout.names, self.theta,
                           np.sqrt(np.diag(self.cov)) if self.cov is not None else [np.nan] * len(self.theta)):
            if n.startswith('log'):
                out[n[3:]] = (float(np.exp(v)), float(np.exp(v) * s))
            else:
                out[n] = (float(v), float(s))
        return out


# ------------------------------------------------------------------------------------------- dynamics (xp)
def _skew_cross(xp, a, b):
    return xp.stack([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def mass_matrix(xp, L, theta):
    """Full 6x6 total mass (inactive DOFs get 1 on the diagonal so the matrix stays invertible)."""
    M = xp.eye(6)
    d = xp.exp(theta[L.sl['logM']])
    idx = np.array(L.dofs)
    M = M.at[idx, idx].set(d) if hasattr(M, 'at') else _np_set_diag(M, idx, d)
    if L.couplings:
        c = theta[L.sl['Mc']]
        for k, (i, j) in enumerate(L.couplings):
            if hasattr(M, 'at'):
                M = M.at[i, j].set(c[k]).at[j, i].set(c[k])
            else:
                M[i, j] = M[j, i] = c[k]
    return M


def _np_set_diag(M, idx, d):
    M = np.array(M, dtype=float)
    M[idx, idx] = d
    return M


def full_nu(xp, L, nu_a):
    nu = xp.zeros(6, dtype=nu_a.dtype)
    idx = np.array(L.dofs)
    return nu.at[idx].set(nu_a) if hasattr(nu, 'at') else _np_put(nu, idx, nu_a)


def _np_put(v, idx, x):
    v = np.array(v, dtype=float)
    v[idx] = x
    return v


def coriolis(xp, M, nu):
    """C(nu) nu, Kirchhoff form of a symmetric M (Fossen 2011 eq. 3.46)."""
    v, w = nu[:3], nu[3:]
    p1 = M[:3, :3] @ v + M[:3, 3:] @ w
    p2 = M[3:, :3] @ v + M[3:, 3:] @ w
    return xp.concatenate([_skew_cross(xp, w, p1), _skew_cross(xp, v, p1) + _skew_cross(xp, w, p2)])


def restoring(xp, L, theta, rpy):
    if not L.restoring:
        return xp.zeros(6)
    Wn, mx, my, mz = theta[L.sl['rest']][0], theta[L.sl['rest']][1], theta[L.sl['rest']][2], theta[L.sl['rest']][3]
    ph, th = rpy[0], rpy[1]
    sph, cph, sth, cth = xp.sin(ph), xp.cos(ph), xp.sin(th), xp.cos(th)
    return xp.stack([Wn * sth, -Wn * cth * sph, -Wn * cth * cph,
                     -my * cth * cph + mz * cth * sph,
                     mz * sth + mx * cth * cph,
                     -mx * cth * sph - my * sth])


def allocation(xp, card_static, theta, L):
    """(6, n) allocation about the CG (description origin shifted by r_g)."""
    pos, dirs = card_static
    rg = theta[L.sl['rg']]
    shift = xp.stack([rg[0], rg[1], 0.0 * rg[0]])
    p = pos - shift[None, :]
    mom = xp.stack([p[:, 1] * dirs[:, 2] - p[:, 2] * dirs[:, 1],
                    p[:, 2] * dirs[:, 0] - p[:, 0] * dirs[:, 2],
                    p[:, 0] * dirs[:, 1] - p[:, 1] * dirs[:, 0]], axis=0)
    return xp.concatenate([dirs.T, mom], axis=0)


def thrust_tables(spec):
    """Per-thruster (cmd, shape) arrays from the description's thrust tables, or None if no thruster has one."""
    tabs = [getattr(t, 'table', None) for t in spec.thrusters]
    if not any(t is not None for t in tabs):
        return None
    return [None if t is None else (np.asarray(t[0], float), np.asarray(t[1], float)) for t in tabs]


def thrust(xp, L, theta, a, deadband, volt_scale=1.0, tables=None):
    """Per-thruster thrust (..., n) from effective commands a (..., n) in [-1, 1]: the propeller law a|a| outside
    the deadband, or the description's normalised thrust table where a thruster has one (e.g. a quadratic restarting
    at the deadband edge, which fits Epsilon's bollard data; with a|a| its hold chatter just outside the deadband
    reads as steady push and the EE fit pinned the horizontal gains at 0)."""
    s = xp.where(xp.abs(a) > deadband, a * xp.abs(a), 0.0)
    if tables is not None:
        cols = [s[..., j] if tab is None else xp.interp(a[..., j], tab[0], tab[1]) for j, tab in enumerate(tables)]
        s = xp.stack(cols, axis=-1)
    kf, kr = xp.exp(theta[L.sl['logkf']]), xp.exp(theta[L.sl['logkr']])
    return xp.where(s >= 0, kf, kr) * s * volt_scale


def damping(xp, L, theta, nu_a):
    d1, d2 = xp.exp(theta[L.sl['logD1']]), xp.exp(theta[L.sl['logD2']])
    d = d1 * nu_a + d2 * nu_a * xp.abs(nu_a)
    if L.xterms:
        ix = {dof: k for k, dof in enumerate(L.dofs)}
        dx = theta[L.sl['Dx']]
        u = nu_a[ix[0]]
        add = [xp.zeros(()) for _ in L.dofs]
        for c, (i, j) in enumerate(L.xterms):
            add[ix[i]] = add[ix[i]] + dx[c] * u * nu_a[ix[j]]
        d = d + xp.stack(add)
    return d


def accel(xp, L, theta, rpy, nu_a, tau6, b_a, Minv_a=None, M=None):
    """nu_dot on the active DOFs. ``tau6`` the actuator wrench (6,), ``b_a`` the disturbance on the active DOFs as an
    ACCELERATION (so the force scale stays a flat direction of the likelihood: multiplying masses, damping, restoring
    and thrust gains by one factor changes no prediction, and only priors / a bollard / a weighed mass set it)."""
    if M is None:
        M = mass_matrix(xp, L, theta)
    idx = np.array(L.dofs)
    nu = full_nu(xp, L, nu_a)
    rhs = (tau6 - coriolis(xp, M, nu) - restoring(xp, L, theta, rpy))[idx] - damping(xp, L, theta, nu_a)
    Ma = M[np.ix_(idx, idx)]
    return (xp.linalg.solve(Ma, rhs) if Minv_a is None else Minv_a @ rhs) + b_a


def euler_rates(xp, rpy, w):
    """Euler ZYX angle rates from body rates (p, q, r)."""
    ph, th = rpy[0], rpy[1]
    sph, cph, tth, cth = xp.sin(ph), xp.cos(ph), xp.tan(th), xp.cos(th)
    return xp.stack([w[0] + sph * tth * w[1] + cph * tth * w[2], cph * w[1] - sph * w[2], (sph * w[1] + cph * w[2]) / cth])


def rotation(xp, rpy):
    """R (body -> world NED), ZYX."""
    ph, th, ps = rpy[0], rpy[1], rpy[2]
    cph, sph, cth, sth, cps, sps = xp.cos(ph), xp.sin(ph), xp.cos(th), xp.sin(th), xp.cos(ps), xp.sin(ps)
    return xp.stack([
        xp.stack([cps * cth, -sps * cph + cps * sth * sph, sps * sph + cps * cph * sth]),
        xp.stack([sps * cth, cps * cph + sph * sth * sps, -cps * sph + sth * sps * cph]),
        xp.stack([-sth, cth * sph, cth * cph])])


def pose_full(xp, L, eta_a):
    """(pos (3,), rpy (3,)) from the active pose coordinates (surface: x, y, yaw)."""
    if len(L.dofs) == 6:
        return eta_a[:3], eta_a[3:]
    z = 0.0 * eta_a[0]
    return xp.stack([eta_a[0], eta_a[1], z]), xp.stack([z, z, eta_a[2]])


def eta_dot(xp, L, eta_a, nu_a):
    pos, rpy = pose_full(xp, L, eta_a)
    nu = full_nu(xp, L, nu_a)
    R = rotation(xp, rpy)
    pdot = R @ nu[:3]
    adot = euler_rates(xp, rpy, nu[3:])
    full = xp.concatenate([pdot, adot])
    return full[np.array(L.dofs)]


# ---------------------------------------------------------------------------------------- command pipeline
def effective_commands(xp, a_cmd, dt, delay, lag):
    """Delay (fractional samples, linear interpolation of the zero-order-held commands) then a first-order lag.
    a_cmd (N, n) on the uniform grid. Differentiable in delay and lag (jax)."""
    N = a_cmd.shape[0]
    s = delay / dt
    k = xp.floor(s)
    f = s - k
    idx = xp.arange(N) - k
    i0 = xp.clip(idx, 0, N - 1).astype(int)
    i1 = xp.clip(idx - 1, 0, N - 1).astype(int)
    ad = (1 - f) * a_cmd[i0] + f * a_cmd[i1]
    alpha = 1.0 - xp.exp(-dt / lag)
    if xp is np:
        out = np.empty_like(ad)
        y = ad[0]
        for t in range(N):
            y = y + alpha * (ad[t] - y)
            out[t] = y
        return out
    import jax

    def body(y, x):
        y = y + alpha * (x - y)
        return y, y
    _, out = jax.lax.scan(body, ad[0], ad)
    return out
