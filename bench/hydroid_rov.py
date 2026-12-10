"""hydroid's own fits behind the two public BlueROV2 harnesses (bench/d2_protocol.py, bench/osl_protocol.py): shared
pieces for bench/hydroid_d2.py and bench/hydroid_osl.py.

* Vehicle descriptions as a team would write them: mass, CG and inertia from descriptions/bluerov2_heavy (no data
  used), thruster geometry from the dataset's own configuration (D2: the authors' PX4 geometry; OSL: the dataset's
  thrust allocation and motor-direction map), T200 datasheet thrust at 16 V (the description's), its deadband and lag.
* Body twist from pose alone (``pose_twist``): what the fits get instead of a velocity sensor.
* Two free-run simulators with one batched interface (``effective(U)``, ``tau(Aeff)``, ``step(Z, tau)``) on the
  12-state Z = [x y z phi theta psi u v w p q r] (world NED-like, body FRD, ZYX Euler):
    ProductSim  the product EE fit (hydroid.est.fit.Fit -> Physical): planar surge/sway/yaw model + the decoupled
                vertical channel (heave, roll, pitch), thrusters through the fitted Thrusters, delay and lag;
    CardSim     the 6-DOF card of hydroid.est.pem (Fossen form, same equations as hydroid.model.six, batched numpy).
  Both integrate with Heun (as hydroid.est.pem.simulate) at ``dt`` with ``nsub`` substeps, wrench held over a step.
* Harness adapters: ``D2Model`` (lift/step/out/prepare of bench.d2_protocol.endpoint_errors) and ``OslModel``
  (replay of bench.osl_protocol, real orientation fed in at every sample as strathe's README describes).
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from bench.d2_protocol import _J2, _R_b2n
from hydroid.describe import spec as S
from hydroid.est.fit import actuator_state
from hydroid.model import planar as P
from hydroid.model import six as SX

ROOT = Path(__file__).resolve().parents[1]
DESC = ROOT / 'descriptions' / 'bluerov2_heavy'


# ------------------------------------------------------------------------------------------------ descriptions
def _with_thrusters(base, name, pos, dirs, kf, kr):
    sp = copy.deepcopy(base)
    t0 = base.thrusters[0]
    sp.name = name
    sp.thrusters = [S.Thruster(f'T{j + 1}', np.asarray(p, float), np.asarray(d, float) / np.linalg.norm(d),
                               float(f), float(r), t0.deadband, t0.lag)
                    for j, (p, d, f, r) in enumerate(zip(pos, dirs, kf, kr))]
    sp.source = f'{base.source} + {name} thruster geometry (bench/hydroid_rov.py)'
    return sp


def d2_spec(base=None):
    """D2 BlueROV2 Heavy: the authors' PX4 geometry (lab/data/d2_marinarium.THRUSTERS_D2, FRD about the body origin,
    taken as the CG), PX4 actuator_motors in [-1, 1] as the per-thruster command; T200 at 16 V both ways."""
    from lab.data.d2_marinarium import THRUSTERS_D2
    base = base or S.load(DESC)
    kf, kr = base.thrusters[0].kf, base.thrusters[0].kr
    n = len(THRUSTERS_D2['pos'])
    return _with_thrusters(base, 'bluerov2_heavy_d2', THRUSTERS_D2['pos'], THRUSTERS_D2['dir'], [kf] * n, [kr] * n)


def osl_spec(base=None):
    """OSL BlueROV2 Heavy (8 thrusters; the README gives no geometry): lines of action from the dataset's own thrust ->
    wrench allocation, signs from its motor-direction map (lab.data.osl.thrusters_frd: pwm_virtual = 3000 - pwm on
    thrusters 1, 2, 5, 8), the raw PWM as the command a = (pwm - 1500) / 400; T200 at 16 V, the prop's forward side
    = kf for a direct motor and kr for a reversed one (a positive raw command spins a reversed motor backwards)."""
    from lab.data import osl
    base = base or S.load(DESC)
    kf0, kr0 = base.thrusters[0].kf, base.thrusters[0].kr
    th = osl.thrusters_frd()
    n = len(th['dir'])
    kf = [kr0 if j in osl.REVERSED else kf0 for j in range(n)]
    kr = [kf0 if j in osl.REVERSED else kr0 for j in range(n)]
    return _with_thrusters(base, 'bluerov2_heavy_osl', th['pos'], th['dir'], kf, kr)


# ------------------------------------------------------------------------------------------------ pose -> twist
def pose_twist(t, pos, rpy):
    """Body twist (N,3), (N,3) from pose alone: central differences of position and of the unwrapped ZYX angles,
    rotated into the body frame with the pose at each sample (no velocity sensor)."""
    t = np.asarray(t, float)
    eul = np.unwrap(np.asarray(rpy, float), axis=0)
    dp = np.gradient(np.asarray(pos, float), t, axis=0)
    de = np.gradient(eul, t, axis=0)
    lin = np.einsum('nji,nj->ni', _R_b2n(eul), dp)
    ang = np.linalg.solve(_J2(eul), de[..., None])[..., 0]
    return lin, ang


def kinematics(Z):
    """eta_dot (n, 6) of the 12-state."""
    eul, nu = Z[:, 3:6], Z[:, 6:]
    return np.hstack([np.einsum('nij,nj->ni', _R_b2n(eul), nu[:, :3]),
                      np.einsum('nij,nj->ni', _J2(eul), nu[:, 3:])])


# ------------------------------------------------------------------------------------------------ simulators
class _Sim:
    dt = 0.02
    nsub = 1
    lim = 50.0                      # |nu| beyond which a rollout is declared diverged (NaN)

    def accel(self, Z, tau):
        raise NotImplementedError

    def f(self, Z, tau):
        return np.hstack([kinematics(Z), self.accel(Z, tau)])

    def step(self, Z, tau):
        """One outer step dt = nsub substeps of Heun; tau (n, 6) or (n, nsub, 6)."""
        h = self.dt / self.nsub
        for s in range(self.nsub):
            ts = tau if tau.ndim == 2 else tau[:, s]
            k1 = self.f(Z, ts)
            k2 = self.f(Z + h * k1, ts)
            Z = Z + 0.5 * h * (k1 + k2)
        bad = ~np.all(np.isfinite(Z), axis=1) | (np.abs(Z[:, 6:]).max(axis=1) > self.lim)
        if bad.any():
            Z = Z.copy()
            Z[bad] = np.nan
        return Z


class ProductSim(_Sim):
    """The product fit (hydroid.est.fit.Fit) as a 6-DOF simulator: planar (u, v, r) model with its Theta, Coriolis
    entries, bias and world current; decoupled vertical channel (w, p, q); thrust from the fitted Thrusters (per-
    thruster gains, CG offset), command delay (whole samples) and first-order lag as in the fit."""

    def __init__(self, f, dt=0.02, nsub=1):
        ph = f.physical()
        self.ph, self.dt, self.nsub = ph, dt, nsub
        self.cur = np.asarray(f.current, float)
        self.th = ph.theta()
        self.Minv = np.linalg.inv(ph.M)
        self.delay, self.lag = float(f.delay), float(np.max(ph.thr.lag))
        self.v = ph.vertical

    def effective(self, U):
        h = self.dt / self.nsub
        Uf = np.repeat(np.asarray(U, float), self.nsub, axis=0)
        A = actuator_state(Uf, h, self.delay, self.lag)
        return A.reshape(len(U), self.nsub, -1) if self.nsub > 1 else A

    def tau(self, A):
        return self.ph.thr.thrust(A) @ self.ph.thr.A.T

    def accel(self, Z, tau):
        nu = Z[:, 6:]
        psi = Z[:, 5]
        c, s = np.cos(psi), np.sin(psi)
        nc = np.column_stack([c * self.cur[0] + s * self.cur[1], -s * self.cur[0] + c * self.cur[1]])
        u3 = nu[:, [0, 1, 5]]
        nur = u3 - np.column_stack([nc, np.zeros(len(Z))])
        fpl = P.phi(nur) @ self.th.T + tau[:, [0, 1, 5]] + self.ph.bias
        a3 = fpl @ self.Minv.T + np.column_stack([u3[:, 2] * nc[:, 1], -u3[:, 2] * nc[:, 0], np.zeros(len(Z))])
        out = np.zeros_like(nu)
        out[:, 0], out[:, 1], out[:, 5] = a3[:, 0], a3[:, 1], a3[:, 2]
        if self.v is not None:
            wd, pd, qd = self.v.accel(nu[:, 2], Z[:, 3], Z[:, 4], nu[:, 3], nu[:, 4], tau[:, 2], tau[:, 3], tau[:, 4])
            out[:, 2], out[:, 3], out[:, 4] = wd, pd, qd
        return out


class CardSim(_Sim):
    """A 6-DOF hydroid.model.six.Card (all six DOFs active), batched numpy; disturbance b (acceleration) constant."""

    def __init__(self, card, spec, dt=0.02, nsub=1, b=None):
        L = card.layout
        if tuple(L.dofs) != SX.SUBMERGED:
            raise ValueError('CardSim needs a 6-DOF card')
        th = np.asarray(card.theta, float)
        self.L, self.th, self.dt, self.nsub = L, th, dt, nsub
        self.M = SX.mass_matrix(np, L, th)
        self.Minv = np.linalg.inv(self.M)
        self.d1, self.d2 = np.exp(th[L.sl['logD1']]), np.exp(th[L.sl['logD2']])
        # speed-dependent manoeuvring terms (hydroid.model.six.damping: row i gets Dx * u * nu[j]); () on older cards
        self.xterms = tuple(getattr(L, 'xterms', ()) or ())
        self.dx = th[L.sl['Dx']] if self.xterms else np.zeros(0)
        self.rest = th[L.sl['rest']] if L.restoring else np.zeros(4)
        self.delay = float(np.exp(th[L.sl['logdelay']][0]))
        self.lag = float(np.exp(th[L.sl['loglag']][0]))
        self.pos = np.array([t.pos for t in spec.thrusters], float)
        self.dirs = np.array([t.dir for t in spec.thrusters], float)
        self.db = np.array([t.deadband for t in spec.thrusters], float)
        self.A = SX.allocation(np, (self.pos, self.dirs), th, L)
        self.b = np.zeros(6) if b is None else np.asarray(b, float)

    def effective(self, U):
        h = self.dt / self.nsub
        Uf = np.repeat(np.asarray(U, float), self.nsub, axis=0)
        A = SX.effective_commands(np, Uf, h, self.delay, self.lag)
        return A.reshape(len(U), self.nsub, -1) if self.nsub > 1 else A

    def tau(self, A):
        return SX.thrust(np, self.L, self.th, A, self.db, 1.0) @ self.A.T

    def accel(self, Z, tau):
        M = self.M
        nu = Z[:, 6:]
        v, w = nu[:, :3], nu[:, 3:]
        p1 = v @ M[:3, :3].T + w @ M[:3, 3:].T
        p2 = v @ M[3:, :3].T + w @ M[3:, 3:].T
        C = np.hstack([np.cross(w, p1), np.cross(v, p1) + np.cross(w, p2)])
        Wn, mx, my, mz = self.rest
        ph, tt = Z[:, 3], Z[:, 4]
        sph, cph, sth, cth = np.sin(ph), np.cos(ph), np.sin(tt), np.cos(tt)
        g = np.column_stack([Wn * sth, -Wn * cth * sph, -Wn * cth * cph, -my * cth * cph + mz * cth * sph,
                             mz * sth + mx * cth * cph, -mx * cth * sph - my * sth])
        D = self.d1 * nu + self.d2 * nu * np.abs(nu)
        for c, (i, j) in enumerate(self.xterms):
            D[:, i] = D[:, i] + self.dx[c] * nu[:, 0] * nu[:, j]
        rhs = tau - C - g - D
        return rhs @ self.Minv.T + self.b


# ------------------------------------------------------------------------------------------------ harness adapters
class D2Model:
    """bench.d2_protocol.endpoint_errors interface. ``prepare`` turns the test commands into the wrench sequence once
    (delay and lag run causally over the whole recorded command history, so rollout k starts with the actuator state
    the commands before k left); rollout k at step t uses the wrench of sample k + t."""

    def __init__(self, sim, name):
        self.sim, self.name = sim, name

    def fit(self, X, U):
        return self

    def prepare(self, U, H):
        self.tau_seq = self.sim.tau(self.sim.effective(U))
        self.n = len(U) - H

    def lift(self, X0):
        return np.array(X0, float)

    def step(self, Z, Ut, t):
        return self.sim.step(Z, self.tau_seq[t:t + self.n])

    def out(self, Z):
        return Z


class OslModel:
    """bench.osl_protocol replay interface: start from the logged pose and twist at i0, integrate on the logged
    per-thruster commands, the logged orientation written into the state at every sample (strathe: "whole runs are
    replayed with the real orientation fed in"). Returns body twist (n, 6)."""

    def __init__(self, sim, name, feed_orientation=True):
        self.sim, self.name, self.feed = sim, name, feed_orientation
        self._cache, self._win = {}, {}

    def fit(self, logs):
        return self

    def _tau(self, log):
        key = id(log)
        if key not in self._cache:
            self._cache = {key: self.sim.tau(self.sim.effective(log['thrusters']['a']))}
        return self._cache[key]

    def _windows(self, log, n):
        """All non-overlapping n-sample windows of a run (starts 0, n, 2n, ...: bench.osl_protocol.drift's), replayed
        together as one batch; the same per-window arithmetic as ``replay``."""
        key = (id(log), n)
        if self._win.get('key') != key:
            o = log['odom']
            tau = self._tau(log)
            starts = np.arange(0, len(o.t) - n, n)
            Z = np.hstack([o['pos'][starts], o['rpy'][starts], o['lin'][starts], o['ang'][starts]]).astype(float)
            out = np.empty((len(starts), n, 6))
            for k in range(n):
                if self.feed:
                    Z[:, 3:6] = o['rpy'][starts + k]
                out[:, k] = Z[:, 6:]
                if k < n - 1:
                    Z = self.sim.step(Z, tau[starts + k])
            self._win = {'key': key, 'starts': starts, 'out': out}
        return self._win

    def replay(self, log, i0, n):
        o = log['odom']
        if n < len(o.t) and i0 % n == 0 and i0 + n < len(o.t):
            w = self._windows(log, n)
            j = int(np.searchsorted(w['starts'], i0))
            if j < len(w['starts']) and w['starts'][j] == i0:
                return w['out'][j].copy()
        tau = self._tau(log)
        Z = np.hstack([o['pos'][i0], o['rpy'][i0], o['lin'][i0], o['ang'][i0]])[None].astype(float)
        out = np.empty((n, 6))
        for k in range(n):
            if self.feed:
                Z[0, 3:6] = o['rpy'][i0 + k]
            out[k] = Z[0, 6:]
            if k < n - 1:
                Z = self.sim.step(Z, tau[i0 + k][None])
                if not np.all(np.isfinite(Z)):
                    out[k + 1:] = np.nan
                    break
        return out


# ------------------------------------------------------------------------------------------------ PEM fit
def pem_fit(log, spec, segments, dt, chunk_s=20.0, use_imu=True, maxiter=150, verbose=True, multistep=None):
    """6-DOF prediction-error fit on ``segments`` after dropping the windows whose filter diverges at the prior.

    ``multistep`` given (e.g. dict(h=2.0)): the product's hydroid.est.pem.fit unchanged (alternating filter likelihood
    for the noise coordinates / free-run simulation error over h s for the dynamics, Laplace covariance) on the kept
    windows. Otherwise the one-step filter likelihood: hydroid.est.pem.fit's steps (build_grid, Card.prior,
    extend_layout, Model, L-BFGS-B from the prior) with two optimiser guards (below) and no covariance (2p more
    gradients; the scores do not use it). Returns (card, info dict)."""
    import time
    from scipy.optimize import minimize
    from hydroid.est import pem as PEM
    t0 = time.time()
    segments = list(segments)
    dropped = []
    while True:
        grid = PEM.build_grid(log, spec, segments, dofs=SX.SUBMERGED, dt=dt, chunk_s=chunk_s, use_imu=use_imu)
        card = SX.Card.prior(spec, dofs=SX.SUBMERGED)
        L = PEM.extend_layout(card.layout, grid, spec)
        model = PEM.Model(L, spec, grid)
        # a chunk whose filter diverges at the prior (a mocap glitch: 3-5 rad/s pose jumps under steady commands)
        # makes the whole objective NaN, and L-BFGS-B then stops at iteration 0 reporting convergence. Stand-in for
        # the quality labels (SYSTEM 3.2): drop the segments of such chunks, say so.
        nll = np.asarray(model.nll_chunks(L.mu))
        bad = sorted({int(grid.seg[c]) for c in np.flatnonzero(~np.isfinite(nll))})
        if not bad:
            break
        dropped += [segments[i] for i in bad]
        if verbose:
            print(f'  dropping {len(bad)} segment(s) with a non-finite filter likelihood at the prior: '
                  f'{[segments[i] for i in bad]}', flush=True)
        segments = [sg for i, sg in enumerate(segments) if i not in bad]
    if multistep:
        del model
        # the closing Laplace covariance can hit a NaN gradient (finite differences step into a diverging filter or
        # free run) and np.linalg.eigh then raises, losing the fitted theta (D2 stabilized). The scores do not use the
        # covariance: on failure it is returned as NaN instead.
        lap = PEM.laplace_cov

        def safe_laplace(*a, **k):
            try:
                return lap(*a, **k)
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                idx = k.get('idx', a[3] if len(a) > 3 else None)
                p = len(a[1]) if idx is None else len(idx)
                return np.full((p, p), np.nan)
        PEM.laplace_cov = safe_laplace
        try:
            fr = PEM.fit(log, spec, segments, dofs=SX.SUBMERGED, dt=dt, chunk_s=chunk_s, use_imu=use_imu,
                         maxiter=maxiter, verbose=verbose, multistep=dict(multistep))
        finally:
            PEM.laplace_cov = lap
        return fr.card, dict(seconds=time.time() - t0, iters=fr.iters, nfev=-1, nll=fr.nll, message=fr.message,
                             blocks=list(grid.y), dropped=dropped, used=segments, multistep=dict(multistep))
    # Optimised in prior-whitened coordinates z = (theta - mu) / sd (L-BFGS-B's first trial step has unit length:
    # in raw theta that moved log-damping/log-mass by ~1 and the filter's explicit Heun step went unstable), and a
    # non-finite likelihood is answered with a quadratic wall back to the best finite point (returning 1e12 with a
    # zero gradient, as hydroid.est.pem.fit does, makes the line search fail: 'ABNORMAL' at iteration 0).
    mu, sd = L.mu.copy(), L.sd.copy()
    nfev, best = [0], [np.zeros_like(mu), None]

    def fg(z):
        v, g = model.value_and_grad(mu + sd * z)
        nfev[0] += 1
        v, g = float(v), np.asarray(g, float) * sd
        if verbose and nfev[0] % 10 == 0:
            print(f'  eval {nfev[0]}: J = {v:.2f}  ({time.time() - t0:.0f} s)', flush=True)
        if not (np.isfinite(v) and np.all(np.isfinite(g))):
            if best[1] is None:
                raise FloatingPointError('non-finite likelihood at the prior')
            d = z - best[0]
            C = max(1e3, abs(best[1]))
            return best[1] + C * (1.0 + d @ d), 2 * C * d
        if best[1] is None or v < best[1]:
            best[0], best[1] = z.copy(), v
        return v, g

    res = minimize(fg, np.zeros_like(mu), jac=True, method='L-BFGS-B', options=dict(maxiter=maxiter, maxcor=30))
    zbest = res.x if (best[1] is None or res.fun <= best[1]) else best[0]
    res.x = mu + sd * zbest
    card.layout, card.theta, card.cov = L, res.x, None
    nll_best = float(best[1]) if best[1] is not None else float(res.fun)
    card.info = dict(dofs=L.dofs, dt=dt, chunks=int(grid.t.shape[0]), blocks=list(grid.y), nll=nll_best,
                     converged=bool(res.success), message=str(res.message))
    return card, dict(seconds=time.time() - t0, iters=int(res.nit), nfev=nfev[0], nll=nll_best,
                      message=str(res.message), blocks=list(grid.y), dropped=dropped, used=segments)
