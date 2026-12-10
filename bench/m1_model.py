"""One numpy model form for the M1 readiness benchmark: every method's output (the product's planar Physical, a 6-DOF
hydroid.model.six.Card, a baseline's diagonal RLS / field-protocol model) is converted to ``M1Model`` so tuning,
feed-forward and free-run prediction are computed by the same code for every method.

    M nu_r_dot + C(nu_r) nu_r + D(nu_r) nu_r + g(eta) = tau(a_eff) + bias + Theta_x phi(nu_r)    (Fossen 2011 eq. 10.1)
    eta_dot = J(eta) nu

* dofs: active DOFs ((0, 1, 5) for a surface vessel, all six for a submerged one); inactive velocities stay 0.
* M: (6, 6) total (rigid + added) mass; C its Kirchhoff form (hydroid.model.six.coriolis).
* D: linear D1 + quadratic D2 |nu| per DOF (positive numbers).
* g: restoring with net weight Wn = W - B (N), moment coefficients (mx, my) and separate roll / pitch metacentric
  terms mzr, mzp (N m): K = -my c(th)c(ph) + mzr c(th)s(ph), M = mzp s(th) + mx c(th)c(ph) (six.restoring, mz
  split).
* tau: hydroid.model.actuators.Thrusters on the *logged* per-thruster command a = (pwm - 1500) / 400 (the PWMA
  convention every fit uses), after a pure delay and a per-thruster first-order lag.
* bias: constant body wrench (N, N m); Theta_x: the planar coupled-damping entries of an equation-error fit
  (hydroid.model.planar.BASIS on surge/sway/yaw rows); current: constant world water velocity (x, y) (nu_r = nu - nu_c).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from hydroid.model import planar as PL
from hydroid.model import six as SX
from hydroid.model.actuators import Thrusters

PLANAR_ROWS = (0, 1, 5)


@dataclass
class M1Model:
    name: str
    dofs: tuple
    M: np.ndarray                          # (6, 6)
    D1: np.ndarray                         # (6,)
    D2: np.ndarray                         # (6,)
    thr: Thrusters
    delay: float = 0.0
    lag: np.ndarray | float = 0.0          # s, scalar or (n,)
    rest: np.ndarray = field(default_factory=lambda: np.zeros(5))   # Wn, mx, my, mzr, mzp
    bias: np.ndarray = field(default_factory=lambda: np.zeros(6))
    theta_x: np.ndarray = None             # (3, planar.K) extra planar terms (force), or None
    current: np.ndarray = field(default_factory=lambda: np.zeros(2))
    info: dict = field(default_factory=dict)
    xterms: tuple = ()                     # six.Card speed terms ((row, col, Dx), ...): force += Dx u nu[col]
    strips: tuple = ()                     # oracle only: world cross-flow strips ((kind, k, xs (n,)), ...)
    wterms: tuple = ()                     # oracle only: world cross terms ((row, a, b, abs_b, value), ...) (force)

    def copy(self):
        return copy.deepcopy(self)

    # ---------------------------------------------------------------------------------------------- pieces
    @property
    def n_thr(self):
        return self.thr.n

    def wrench(self, a):
        """Realised body wrench (6,) or (N, 6) of (effective) per-thruster commands a (n,) / (N, n)."""
        a = np.asarray(a, float)
        T = self.thr.thrust(a)
        return T @ self.thr.A.T

    def restoring(self, rpy):
        Wn, mx, my, mzr, mzp = self.rest
        ph, th = rpy[0], rpy[1]
        sph, cph, sth, cth = np.sin(ph), np.cos(ph), np.sin(th), np.cos(th)
        return np.array([Wn * sth, -Wn * cth * sph, -Wn * cth * cph,
                         -my * cth * cph + mzr * cth * sph,
                         mzp * sth + mx * cth * cph,
                         -mx * cth * sph - my * sth])

    def damping(self, nu):
        d = self.D1 * nu + self.D2 * nu * np.abs(nu)
        for i, j, c in getattr(self, 'xterms', ()):
            d[i] = d[i] + c * nu[0] * nu[j]
        for kind, k, xs in getattr(self, 'strips', ()):          # world.plant cross-flow strips (oracle)
            if kind == 'lateral':
                ww = nu[1] + xs * nu[5]
                f = -k * ww * np.abs(ww)
                d[1] -= f.sum()
                d[5] -= (xs * f).sum()
            else:
                ww = nu[2] - xs * nu[4]
                f = -k * ww * np.abs(ww)
                d[2] -= f.sum()
                d[4] += (xs * f).sum()
        for r, a, b, ab, v in getattr(self, 'wterms', ()):       # world.plant coupled terms (oracle)
            d[r] -= v * nu[a] * (abs(nu[b]) if ab else nu[b])
        return d

    def extra(self, nu):
        out = np.zeros(6)
        if self.theta_x is not None:
            out[list(PLANAR_ROWS)] = self.theta_x @ PL.phi(nu[list(PLANAR_ROWS)])
        return out

    def nu_current(self, rpy):
        if not np.any(self.current):
            return np.zeros(6)
        R = SX.rotation(np, rpy)
        vc = R.T @ np.array([self.current[0], self.current[1], 0.0])
        out = np.zeros(6)
        out[:3] = vc
        return out

    def force_needed(self, rpy, nu, nu_dot, env=True):
        """The body wrench the model needs for (nu, nu_dot) at attitude rpy (inverse dynamics, feed-forward).
        ``env=False``: without the bias wrench and the water current (what bench.m1 feeds forward)."""
        nuc = self.nu_current(rpy) if env else np.zeros(6)
        nur = nu - nuc
        f = self.M @ nu_dot + SX.coriolis(np, self.M, nur) + self.damping(nur) + self.restoring(rpy) \
            - (self.bias if env else 0.0) - self.extra(nur)
        mask = np.zeros(6)
        mask[list(self.dofs)] = 1.0
        return f * mask

    def accel(self, rpy, nu, tau):
        idx = list(self.dofs)
        nuc = self.nu_current(rpy)
        nur = nu - nuc
        rhs = tau + self.bias + self.extra(nur) - SX.coriolis(np, self.M, nur) - self.damping(nur) - \
            self.restoring(rpy)
        out = np.zeros(6)
        out[idx] = np.linalg.solve(self.M[np.ix_(idx, idx)], rhs[idx])
        if np.any(nuc):                       # constant world current: d/dt of its body components
            w = nu[3:]
            out[:3] += -np.cross(w, nuc[:3])
            out[[i for i in range(6) if i not in idx]] = 0.0
        return out

    # ----------------------------------------------------------------------------------------- commands
    def effective(self, a_cmd, dt):
        """Delay (whole samples, rounded) then a per-thruster first-order lag on (N, n) commands."""
        a = np.asarray(a_cmd, float)
        k = int(round(max(self.delay, 0.0) / dt))
        if k:
            a = np.vstack([np.repeat(a[:1], k, 0), a[:len(a) - k]])
        lag = np.broadcast_to(np.asarray(self.lag, float), (a.shape[1],))
        if np.all(lag <= 1e-6):
            return a
        al = 1.0 - np.exp(-dt / np.maximum(lag, 1e-6))
        out = np.empty_like(a)
        y = a[0].copy()
        for i in range(len(a)):
            y = y + al * (a[i] - y)
            out[i] = y
        return out

    # ----------------------------------------------------------------------------------------- free run
    def simulate(self, a_cmd, dt, eta0, nu0, hold_until=0):
        """Free run (RK4, wrench held over a step) from eta0 = (x, y, z, roll, pitch, yaw) and body nu0 (6,) on
        commands a_cmd (N, n) sampled every dt. The first ``hold_until`` samples hold the state while the command
        pipeline warms up on the history. Returns (eta (N, 6), nu (N, 6)); NaN after a blow-up."""
        ae = self.effective(a_cmd, dt)
        tau = self.wrench(ae)
        idx = list(self.dofs)
        mask = np.zeros(6)
        mask[idx] = 1.0
        eta = np.asarray(eta0, float).copy()
        nu = np.asarray(nu0, float).copy() * mask
        if len(idx) == 3:                       # surface: z, roll, pitch frozen
            eta[2:5] = np.asarray(eta0, float)[2:5] * 0.0
        E = np.full((len(ae), 6), np.nan)
        U = np.full((len(ae), 6), np.nan)

        def f(e, n, t6):
            R = SX.rotation(np, e[3:])
            ed = np.concatenate([R @ n[:3], SX.euler_rates(np, e[3:], n[3:])]) * mask
            return ed, self.accel(e[3:], n, t6) * mask

        for k in range(len(ae)):
            E[k], U[k] = eta, nu
            if k < hold_until:
                continue
            t6 = tau[k]
            k1 = f(eta, nu, t6)
            k2 = f(eta + 0.5 * dt * k1[0], nu + 0.5 * dt * k1[1], t6)
            k3 = f(eta + 0.5 * dt * k2[0], nu + 0.5 * dt * k2[1], t6)
            k4 = f(eta + dt * k3[0], nu + dt * k3[1], t6)
            eta = eta + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            nu = nu + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            if not (np.all(np.isfinite(nu)) and np.abs(nu).max() < 50):
                break
        return E, U

    def summary(self):
        idx = list(self.dofs)
        out = dict(M=np.diag(self.M)[idx].round(3).tolist(), D1=self.D1[idx].round(3).tolist(),
                   D2=self.D2[idx].round(3).tolist(), kf=self.thr.kf.round(2).tolist(),
                   kr=self.thr.kr.round(2).tolist(), delay=round(float(self.delay), 3),
                   lag=np.round(np.atleast_1d(self.lag), 3).tolist(), rest=np.round(self.rest, 3).tolist())
        return out


# ================================================================================================= converters
def from_physical(ph, spec, current=(0.0, 0.0), name='physical'):
    """The product's Physical (planar + optional decoupled vertical channel) -> M1Model."""
    sub = bool(spec.submerged and ph.vertical is not None)
    dofs = SX.SUBMERGED if sub else SX.SURFACE
    M = np.eye(6)
    M[np.ix_(PLANAR_ROWS, PLANAR_ROWS)] = ph.M
    D1, D2 = np.zeros(6), np.zeros(6)
    D1[list(PLANAR_ROWS)] = ph.lin
    D2[list(PLANAR_ROWS)] = ph.quad
    rest = np.zeros(5)
    bias = np.zeros(6)
    bias[list(PLANAR_ROWS)] = ph.bias
    if sub:
        v = ph.vertical
        M[2, 2], M[3, 3], M[4, 4] = v.m_w, v.I_p, v.I_q
        D1[2], D2[2], D1[3], D1[4] = v.d1_w, v.d2_w, v.d1_p, v.d1_q
        rest = np.array([v.F_net, 0.0, 0.0, v.k_p, v.k_q])
        bias[3], bias[4] = v.L_0, v.M_0
    thx = None
    if ph.extra:
        thx = PL.theta_from_damping(np.zeros(3), np.zeros(3), ph.extra)
    thr = copy.deepcopy(ph.thr)
    return M1Model(name, tuple(dofs), M, D1, D2, thr, float(ph.delay), np.asarray(thr.lag, float).copy(), rest, bias,
                   thx, np.asarray(current, float).copy())


def from_card(card, spec, name='card'):
    """A hydroid.model.six.Card -> M1Model (thrust law a|a| outside the description deadband, as six.thrust)."""
    L, th = card.layout, np.asarray(card.theta, float)
    M = np.asarray(SX.mass_matrix(np, L, th), float)
    D1, D2 = np.zeros(6), np.zeros(6)
    idx = list(L.dofs)
    D1[idx] = np.exp(th[L.sl['logD1']])
    D2[idx] = np.exp(th[L.sl['logD2']])
    xt = tuple((int(i), int(j), float(c)) for (i, j), c in zip(getattr(L, 'xterms', ()), th[L.sl['Dx']])) \
        if getattr(L, 'xterms', ()) else ()
    rest = np.zeros(5)
    if L.restoring:
        Wn, mx, my, mz = th[L.sl['rest']]
        rest = np.array([Wn, mx, my, mz, mz])
    pos = np.array([t.pos for t in spec.thrusters], float)
    dirs = np.array([t.dir for t in spec.thrusters], float)
    A = np.asarray(SX.allocation(np, (pos, dirs), th, L), float)
    thr = Thrusters(A, np.exp(th[L.sl['logkf']]), np.exp(th[L.sl['logkr']]),
                    [t.deadband for t in spec.thrusters], None, tuple(t.name for t in spec.thrusters))
    delay = float(np.exp(th[L.sl['logdelay']][0]))
    lag = float(np.exp(th[L.sl['loglag']][0]))
    thr.lag[:] = lag
    return M1Model(name, tuple(L.dofs), M, D1, D2, thr, delay, lag, rest, xterms=xt)


def diagonal(spec, name, masses, d1, d2, dofs=None, rest=None, delay=0.0, lag=0.0, base=None, thr=None):
    """A diagonal model (RLS / field protocol): per-DOF total masses and damping (dicts dof -> value), thrusters
    ``thr`` (default the description's datasheet law), the rest from ``base`` (default the nominal prior)."""
    if base is None:
        from hydroid.model.physical import nominal
        base = from_physical(nominal(spec), spec)
    m = base.copy()
    m.name = name
    if dofs is not None:
        m.dofs = tuple(dofs)
    for i, v in masses.items():
        m.M[i, :] = 0.0
        m.M[:, i] = 0.0
        m.M[i, i] = v
    for i, v in d1.items():
        m.D1[i] = v
    for i, v in d2.items():
        m.D2[i] = v
    if rest is not None:
        m.rest = np.asarray(rest, float)
    m.thr = spec.actuators() if thr is None else thr
    m.delay = float(delay)
    m.lag = float(lag)
    m.thr.lag[:] = float(lag)
    m.bias = np.zeros(6)
    m.theta_x = None
    m.current = np.zeros(2)
    return m


def nominal_model(spec, name='nominal'):
    from hydroid.model.physical import nominal
    return from_physical(nominal(spec), spec, name=name)


def stack_thrusters(spec, pmap, n_grid=81):
    """The static thrust curve as the team's stack believes it (its datasheet law, inverted by the stack to PWM),
    expressed on the logged command a = (pwm - 1500) / 400: what a baseline that trusts the stack's law uses."""
    thr = spec.actuators()
    g = np.linspace(-1.0, 1.0, n_grid)
    tables = []
    for j in range(spec.n):
        P = np.full((n_grid, pmap.n), 1500.0)
        P[:, j] = 1500.0 + 400.0 * g
        a_st = np.clip(pmap.a(P)[:, j], -1.0, 1.0)
        shape = a_st * np.abs(a_st) if pmap.thrust_law == 'quadratic' else a_st
        shape = np.maximum.accumulate(shape)           # monotone (deadband plateau)
        tables.append((g, shape))
    thr.table = tuple(tables)
    thr.deadband[:] = 0.0
    return thr


# ================================================================================================= oracle (diagnostic)
def oracle_model(vehicle, pool, faults, seed, spec, volt=16.0, name='oracle'):
    """DIAGNOSTIC ONLY, never a method: the world's TRUE plant parameters for one session seed in the M1Model form
    (what an ideal identifier could at best return in this card). Rigid body + full added mass about the origin (CG
    fault included), diagonal linear / quadratic damping of the vehicle card (the world's cross-flow strips, wave
    resistance, inflow / cross-flow thrust loss and wall effects are not in the card), restoring from the true W, B,
    r_g, r_b (buoyancy fault included), per-thruster static thrust tables from the true T200 / pump law at ``volt``
    (installed factor, unit spread, derate, rotation faults, true deadband) on the logged command a = (pwm - 1500)/400,
    propeller reaction torque, delay = ESC dead time, lag = rotor lag (the ESC slew, the tether and the battery sag
    are not in the card)."""
    from world import plant as PT, thrusters as TH, vehicles as V
    veh = V.load(vehicle) if isinstance(vehicle, str) else vehicle
    P = PT.Plant(veh, pool, faults=faults, seed=seed)
    m, rg, I = float(P.mass), np.asarray(P.r_g, float), np.asarray(P.inertia, float)
    S = SX.skew(np, rg) if hasattr(SX, 'skew') else np.array([[0, -rg[2], rg[1]], [rg[2], 0, -rg[0]],
                                                                 [-rg[1], rg[0], 0]])
    MRB = np.zeros((6, 6))
    MRB[:3, :3] = m * np.eye(3)
    MRB[:3, 3:] = -m * S
    MRB[3:, :3] = m * S
    MRB[3:, 3:] = I - m * S @ S
    M = MRB + np.asarray(veh.added_mass, float)
    lin = np.asarray(veh.lin_damp, float)
    D1 = np.diag(lin).copy() if lin.ndim == 2 else lin.copy()
    D2 = np.asarray(veh.quad_damp, float).copy()
    rest = np.zeros(5)
    if not veh.surface:
        g = float(veh.gravity)
        W, B = m * g, 1000.0 * float(veh.volume) * float(faults.buoyancy_scale) * g
        rb = np.asarray(veh.r_b, float)
        mx, my, mz = rg[0] * W - rb[0] * B, rg[1] * W - rb[1] * B, rg[2] * W - rb[2] * B
        rest = np.array([W - B, mx, my, mz, mz])
    tp, cols = P.tp[:veh.n_thr], TH.TP
    c = {k: i for i, k in enumerate(cols)}
    grid = np.linspace(-1.0, 1.0, 401)
    tabs, kf, kr, dirs, pos = [], [], [], [], []
    for r in tp:
        pwm = 1500.0 + 400.0 * grid
        duty = TH.duty_of_pwm(pwm, r[c['db_lo']], r[c['db_hi']], r[c['pwm_min']], r[c['pwm_max']])
        w = TH.rotor_ss(duty, volt, r[c['ke']], r[c['a']])
        T = r[c['gain']] * r[c['sign']] * np.where(w >= 0, r[c['kTf']], r[c['kTr']]) * w * np.abs(w)
        f, b = float(T[-1]), float(-T[0])
        tabs.append((grid.copy(), np.where(T >= 0, T / max(f, 1e-9), T / max(b, 1e-9))))
        kf.append(f)
        kr.append(b)
        dirs.append(r[c['dx']:c['dz'] + 1])
        pos.append(r[c['px']:c['pz'] + 1])
    dirs, pos = np.array(dirs), np.array(pos)
    A = np.vstack([dirs.T, (np.cross(pos, dirs) + tp[:, c['qT']][:, None] * dirs).T])   # + propeller reaction torque
    thr = Thrusters(A, np.array(kf), np.array(kr), np.zeros(len(kf)), tp[:, c['tau']].copy(),
                    tuple(t.name for t in veh.thrusters), tuple(tabs))
    strips = []
    for row, key, (a, b) in ((0, 'lateral', (1, 5)), (1, 'vertical', (2, 4))):
        n = int(P.strips[row, 1])
        if n > 0:
            strips.append((key, float(P.strips[row, 0]), np.asarray(P.strips[row, 2:2 + n], float).copy()))
            D2[a] = D2[b] = 0.0                       # the strips replace the card's quadratic entries (world.plant)
    wterms = tuple((int(e['row']), int(e['a']), int(e['b']), e['type'] != 'ab', float(e['value']))
                   for e in veh.cross_terms)
    dofs = SX.SURFACE if veh.surface else SX.SUBMERGED
    return M1Model(name, tuple(dofs), M, D1, D2, thr, float(np.mean(tp[:, c['dead_time']])),
                   tp[:, c['tau']].copy(), rest, info=dict(oracle=True, volt=volt), strips=tuple(strips),
                   wterms=wterms)
