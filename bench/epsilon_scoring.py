"""6-DOF free-run prediction scoring for the Epsilon held-out check (bench only: the one place that reads the optical
reference as truth).

From an anchor instant t0 (a valid optical sample) a model gets the optical pose there, the causal optical velocity
estimate available at t0 (the corpus's 5-fix OLS slope, represented 0.2 s before t0: what the vehicle could know) and
the IMU gyro at t0, then predicts on the logged per-thruster PWM commands alone (2 s of command history warm the
delay/lag pipeline while the state is held). Errors at the valid optical sample nearest t0 + h (prediction
interpolated to that sample's time):
  pos_err_m    |p_pred - p_truth| (3-D)        horiz_err_m  horizontal part       depth_err_m  |z_pred - z_truth|
  yaw_err_rad, roll_err_rad, pitch_err_rad     |wrap(angle_pred - angle_truth)|

Models share one batched interface: ``run(a_hist (B, P+K, n), dt, P, eta0 (B, 6), nu0 (B, 6)) -> eta (B, K+1, 6)``
with eta = (x, y, z, roll, pitch, yaw) NED / ZYX Euler of the FRD body and nu = (u, v, w, p, q, r) body FRD; a_hist
holds P history samples before t0 and K after (zero-order held at dt).
"""
from __future__ import annotations

import numpy as np

from hydroid.model import planar as PL, six as SX

HORIZONS = (1.0, 3.0, 10.0)
METRICS = ('pos_err_m', 'horiz_err_m', 'depth_err_m', 'yaw_err_rad', 'roll_err_rad', 'pitch_err_rad')
VMAX_LIN, VMAX_ANG = 5.0, 6.0


def wrap(a):
    return (np.asarray(a, float) + np.pi) % (2 * np.pi) - np.pi


def _rot(rpy):
    """(B,3) -> (B,3,3) body-to-world ZYX."""
    ph, th, ps = rpy[:, 0], rpy[:, 1], rpy[:, 2]
    cph, sph, cth, sth, cps, sps = np.cos(ph), np.sin(ph), np.cos(th), np.sin(th), np.cos(ps), np.sin(ps)
    R = np.empty((len(ph), 3, 3))
    R[:, 0] = np.stack([cps * cth, -sps * cph + cps * sth * sph, sps * sph + cps * cph * sth], -1)
    R[:, 1] = np.stack([sps * cth, cps * cph + sph * sth * sps, -cps * sph + sth * sps * cph], -1)
    R[:, 2] = np.stack([-sth, cth * sph, cth * cph], -1)
    return R


def _eta_dot(eta, nu):
    """(B,6),(B,6) -> (B,6): world position rates and Euler rates."""
    rpy = eta[:, 3:]
    pd = np.einsum('bij,bj->bi', _rot(rpy), nu[:, :3])
    ph, th = rpy[:, 0], rpy[:, 1]
    p, q, r = nu[:, 3], nu[:, 4], nu[:, 5]
    sph, cph, tth, cth = np.sin(ph), np.cos(ph), np.tan(th), np.cos(th)
    ad = np.stack([p + sph * tth * q + cph * tth * r, cph * q - sph * r, (sph * q + cph * r) / cth], -1)
    return np.concatenate([pd, ad], axis=1)


# ------------------------------------------------------------------------------------------------ models
class Zero:
    name = 'zero'

    def run(self, a_hist, dt, P, eta0, nu0):
        K = a_hist.shape[1] - P
        return np.repeat(np.asarray(eta0, float)[:, None, :], K + 1, axis=1)


class ConstVel:
    """Constant body twist (u, v, w, p, q, r) from the initial estimate, full 6-DOF kinematics (RK4)."""
    name = 'const_vel'

    def run(self, a_hist, dt, P, eta0, nu0):
        K = a_hist.shape[1] - P
        eta, nu = np.array(eta0, float), np.array(nu0, float)
        out = np.empty((len(eta), K + 1, 6))
        out[:, 0] = eta
        for k in range(K):
            k1 = _eta_dot(eta, nu)
            k2 = _eta_dot(eta + 0.5 * dt * k1, nu)
            k3 = _eta_dot(eta + 0.5 * dt * k2, nu)
            k4 = _eta_dot(eta + dt * k3, nu)
            eta = eta + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            out[:, k + 1] = eta
        return out


class Card:
    """A hydroid.model.six.Card (6-DOF, the nominal prior or a PEM fit), batched with jax.vmap over the product's own
    functions (six.effective_commands, thrust, allocation, accel, eta_dot) with Heun substeps and the velocity bounds
    of hydroid.est.pem.simulate: the same free run, all windows at once. Disturbance b = 0 (as at prediction time)."""

    def __init__(self, card, spec, name):
        self.card, self.spec, self.name = card, spec, name
        self._fn = {}

    def _build(self, dt, P, K):
        from hydroid.est import pem as PEM
        jax, jnp = PEM._jax()
        card, L = self.card, self.card.layout
        if len(L.dofs) != 6:
            raise ValueError('6-DOF card expected')
        th = jnp.asarray(np.asarray(card.theta, float))
        delay = float(np.exp(card.theta[L.sl['logdelay']][0]))
        lag = float(np.exp(card.theta[L.sl['loglag']][0]))
        pos = jnp.asarray(np.array([t.pos for t in self.spec.thrusters], float))
        dirs = jnp.asarray(np.array([t.dir for t in self.spec.thrusters], float))
        db = jnp.asarray(np.array([t.deadband for t in self.spec.thrusters], float))
        A = SX.allocation(jnp, (pos, dirs), th, L)
        M = SX.mass_matrix(jnp, L, th)
        Minv = jnp.linalg.inv(M)
        ns = PEM.n_substeps(L, np.asarray(card.theta, float), dt)
        h = dt / ns
        vb = jnp.asarray(PEM.vbound(L.dofs))
        zb = jnp.zeros(6)

        def f(e, n, t6):
            return SX.eta_dot(jnp, L, e, n), SX.accel(jnp, L, th, e[3:], n, t6, zb, Minv_a=Minv, M=M)

        def one(a, e0, n0):
            ae = SX.effective_commands(jnp, a, dt, delay, lag)
            tau = SX.thrust(jnp, L, th, ae, db) @ A.T

            def stp(x, t6):
                e, n = x
                for _ in range(ns):
                    e1, n1 = f(e, n, t6)
                    e2, n2 = f(e + h * e1, n + h * n1, t6)
                    e, n = e + 0.5 * h * (e1 + e2), jnp.clip(n + 0.5 * h * (n1 + n2), -vb, vb)
                return (e, n), e
            _, E = jax.lax.scan(stp, (e0, n0), tau[P:P + K])
            return jnp.concatenate([e0[None], E], axis=0)
        return jax.jit(jax.vmap(one))

    def run(self, a_hist, dt, P, eta0, nu0):
        K = a_hist.shape[1] - P
        key = (dt, P, K)
        if key not in self._fn:
            self._fn[key] = self._build(dt, P, K)
        return np.asarray(self._fn[key](np.asarray(a_hist, float), np.asarray(eta0, float), np.asarray(nu0, float)))


class Physical6:
    """The product's planar + decoupled vertical model (hydroid.model.physical.Physical: what hydroid.est.fit fits) as
    the loopback plant integrates it: planar (u, v, r) with the fitted Theta, bias and world current; heave, roll and
    pitch each one DOF (hydroid.model.vertical: z' = w, roll' = p, pitch' = q); command delay, per-thruster
    first-order lag; RK4; no rising above the surface."""

    def __init__(self, ph, current=(0.0, 0.0), name='ee'):
        self.ph, self.name = ph, name
        self.cur = np.asarray(current, float)
        self.th = ph.theta()
        self.Minv = np.linalg.inv(ph.M)

    def _deriv(self, x, a):
        """x (B, 12): x, y, z, roll, pitch, yaw, u, v, w, p, q, r."""
        ph = self.ph
        W = ph.thr.thrust(a) @ ph.thr.A.T                      # (B, 6)
        psi = x[:, 5]
        c, s = np.cos(psi), np.sin(psi)
        nu_c = np.stack([c * self.cur[0] + s * self.cur[1], -s * self.cur[0] + c * self.cur[1], 0 * psi], -1)
        nu = x[:, [6, 7, 11]]
        nur = nu - nu_c
        f = PL.phi(nur) @ self.th.T + W[:, [0, 1, 5]] + ph.bias
        nud = f @ self.Minv.T
        r = nu[:, 2]
        nud = nud + np.stack([r * nu_c[:, 1], -r * nu_c[:, 0], 0 * r], -1)
        d = np.zeros_like(x)
        d[:, 0] = c * nu[:, 0] - s * nu[:, 1]
        d[:, 1] = s * nu[:, 0] + c * nu[:, 1]
        d[:, 5] = nu[:, 2]
        d[:, [6, 7, 11]] = nud
        v = ph.vertical
        if v is not None:
            w, p, q = x[:, 8], x[:, 9], x[:, 10]
            phi, th = x[:, 3], x[:, 4]
            d[:, 8] = (-v.d1_w * w - v.d2_w * w * np.abs(w) + v.F_net + W[:, 2]) / v.m_w
            d[:, 9] = (-v.d1_p * p - v.k_p * np.sin(phi) + v.L_0 + W[:, 3]) / v.I_p
            d[:, 10] = (-v.d1_q * q - v.k_q * np.sin(th) + v.M_0 + W[:, 4]) / v.I_q
            d[:, 2], d[:, 3], d[:, 4] = w, p, q
            d[:, 2] = np.where((x[:, 2] <= 0) & (d[:, 2] < 0), 0.0, d[:, 2])
        return d

    def run(self, a_hist, dt, P, eta0, nu0):
        ph = self.ph
        K = a_hist.shape[1] - P
        n = a_hist.shape[2]
        # delay (whole samples, zero-order hold) then per-thruster first-order lag, warmed on the history
        kd = int(round(ph.delay / dt))
        idx = np.clip(np.arange(P + K) - kd, 0, P + K - 1)
        ad = a_hist[:, idx]
        lag = np.broadcast_to(np.asarray(ph.thr.lag if ph.thr.lag is not None else 0.05, float), (n,))
        al = 1.0 - np.exp(-dt / np.maximum(lag, 1e-6))
        st = ad[:, 0].copy()
        A = np.empty_like(ad)
        for k in range(P + K):
            st = st + al * (ad[:, k] - st)
            A[:, k] = st
        x = np.concatenate([np.asarray(eta0, float), np.asarray(nu0, float)], axis=1)
        out = np.empty((len(x), K + 1, 6))
        out[:, 0] = x[:, :6]
        bad = np.zeros(len(x), bool)
        for k in range(K):
            a0 = A[:, P + k - 1] if P + k >= 1 else A[:, 0]
            a1 = A[:, P + k]
            am = 0.5 * (a0 + a1)
            k1 = self._deriv(x, a0)
            k2 = self._deriv(x + 0.5 * dt * k1, am)
            k3 = self._deriv(x + 0.5 * dt * k2, am)
            k4 = self._deriv(x + dt * k3, a1)
            x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            x[:, 2] = np.maximum(x[:, 2], 0.0)
            x[:, 6:9] = np.clip(x[:, 6:9], -VMAX_LIN, VMAX_LIN)
            x[:, 9:] = np.clip(x[:, 9:], -VMAX_ANG, VMAX_ANG)
            bad |= ~np.all(np.isfinite(x), axis=1)
            out[:, k + 1] = x[:, :6]
        out[bad] = np.nan
        return out


# ------------------------------------------------------------------------------------------------ anchors + score
def nearest_valid(t, valid, tq, tol):
    t = np.asarray(t, float)
    idx = np.flatnonzero(np.asarray(valid, bool))
    if idx.size == 0:
        return -1
    tv = t[idx]
    j = int(np.searchsorted(tv, tq))
    cand = [k for k in (j - 1, j) if 0 <= k < len(tv)]
    k = min(cand, key=lambda k: abs(tv[k] - tq))
    return int(idx[k]) if abs(tv[k] - tq) <= tol else -1


def anchors(log, truth, every=5.0, first=1.0, h_max=max(HORIZONS)):
    """Anchor times: valid optical samples with a causal velocity estimate, every ``every`` s from ``first`` s after
    the first such sample, leaving room for the longest horizon."""
    od = log['odom']
    ok = np.isfinite(od['lin_causal'][:, 0])
    if ok.sum() < 2:
        return []
    tv = od.t[ok]
    out, t = [], tv[0] + first
    while t <= tv[-1] - h_max:
        k = int(np.searchsorted(tv, t))
        if k < len(tv):
            out.append(float(tv[k]))
        t += every
    return sorted(set(out))


def initial_states(log, t0s):
    """(eta0 (B,6), nu0 (B,6)) at anchor times: optical pose + causal velocity (odom lin_causal) + IMU gyro (latest
    sample at or before t0)."""
    od, im = log['odom'], log['imu']
    k = np.searchsorted(od.t, t0s)
    k = np.clip(k, 0, len(od.t) - 1)
    eta = np.concatenate([od['pos'][k], od['rpy'][k]], axis=1)
    j = np.clip(np.searchsorted(im.t, t0s, side='right') - 1, 0, len(im.t) - 1)
    nu = np.concatenate([od['lin_causal'][k], im['gyro'][j]], axis=1)
    return eta, nu


def command_windows(log, t0s, dt, pre, K):
    """(B, P+K, n) zero-order-held thruster commands from t0 - pre to t0 + K dt."""
    th = log['thrusters']
    P = int(round(pre / dt))
    rel = dt * np.arange(-P, K)
    tq = np.asarray(t0s)[:, None] + rel[None, :]
    idx = np.clip(np.searchsorted(th.t, tq, side='right') - 1, 0, len(th.t) - 1)
    return np.asarray(th['a'], float)[idx], P


def errors(eta, t0s, dt, truth, horizons=HORIZONS, tol=0.06):
    """Per window and horizon: {metric: value} (NaN when no valid optical sample within ``tol`` of t0 + h)."""
    B, Kp1, _ = eta.shape
    tgrid = dt * np.arange(Kp1)
    out = []
    for b in range(B):
        row = {}
        for h in horizons:
            e = dict.fromkeys(METRICS, np.nan)
            k = nearest_valid(truth.t, truth['valid'], t0s[b] + h, tol)
            if k >= 0:
                s = truth.t[k] - t0s[b]
                if 0 <= s <= tgrid[-1]:
                    p = np.array([np.interp(s, tgrid, eta[b, :, j]) for j in range(6)])
                    if np.all(np.isfinite(p)):
                        d = p[:3] - truth['pos'][k]
                        a = wrap(p[3:] - truth['rpy'][k])
                        e.update(pos_err_m=float(np.linalg.norm(d)), horiz_err_m=float(np.hypot(d[0], d[1])),
                                 depth_err_m=float(abs(d[2])), roll_err_rad=float(abs(a[0])),
                                 pitch_err_rad=float(abs(a[1])), yaw_err_rad=float(abs(a[2])))
            row[h] = e
        out.append(row)
    return out


def score_trial(models, log, truth, every=5.0, dt=0.02, pre=2.0, horizons=HORIZONS, keep=False):
    """Rows {t0, model, horizon, metrics...} for every anchor of one trial (and trajectories when ``keep``)."""
    t0s = np.array(anchors(log, truth, every=every, h_max=max(horizons)))
    if t0s.size == 0:
        return ([], {}) if keep else []
    K = int(np.ceil((max(horizons) + 0.1) / dt))
    a, P = command_windows(log, t0s, dt, pre, K)
    eta0, nu0 = initial_states(log, t0s)
    rows, traj = [], {}
    for m in models:
        eta = m.run(a, dt, P, eta0, nu0)
        for b, r in enumerate(errors(eta, t0s, dt, truth, horizons)):
            for h, e in r.items():
                rows.append(dict(t0=float(t0s[b]), model=m.name, horizon=h, **e))
        if keep:
            traj[m.name] = (t0s, eta)
    return (rows, traj) if keep else rows
