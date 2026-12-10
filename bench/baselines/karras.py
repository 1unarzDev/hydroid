"""Karras, Marantos, Bechlioulis & Kyriakopoulos 2019, "Unsupervised Online System Identification for Underwater
Robotic Vehicles", IEEE JOE 44(3):642-663 — reimplemented from the paper for the M1 benchmark (bench/m1.py).

Four modules run on the vehicle at the control rate (world.online program hook ``ctx.od`` / ``ctx.events``):

1. State estimation (paper §II-B, eqs. 7-9): complementary filter. Position and attitude: the team odometry (the
   stack's EKF output; boat: lidar odometry + compass + IMU, ROV: mocap + compass + depth + IMU) stands in for the
   paper's ArUco position + AHRS attitude; the team odometry's velocity stands in for the optical-flow velocity
   (the paper's own fallback for other sensor suites, Remark 3: DVL/USBL). Raw IMU specific force at 100 Hz gives
   the acceleration: v_hat- = v_hat + dt (a_imu - b_hat + R^T g) (eq. 9, plus the -w x v term of body axes),
   v_hat += K_v (v_meas - v_hat-), b_hat -= K_b (v_meas - v_hat-) (eq. 7). Body acceleration estimate for the
   regressor: a_imu - b_hat + R^T g - w x v_hat (low-passed); yaw rate from the gyro (bias tracked against the
   odometry yaw rate), yaw acceleration a filtered derivative of it.
2. Collision avoidance (§II-C, eqs. 11-13, Remark 5 rectangular tank): repulsive potential outside a safe zone
   shrunk by eps, activated only when the velocity points outward (eq. 12), f = -alpha A grad V in the world frame,
   tau_CA = [R^T f; 0]. Coordinates normalised by the half sizes (wall at +-1) so one gain serves any pool.
3. Excitation (§II-E, Fig. 6-7, Algorithm 1): modes yaw -> surge -> sway -> heave -> total (planar boat: no heave),
   each cycling subMode0 (sums of sines, random amplitude/frequency) -> subMode1 (small random steps) -> subMode2
   (larger random steps); a mode ends when its summed covariance diagonal (eq. 18) falls below its threshold.
   During a single-DOF mode only that DOF's parameters are updated (the paper pauses the others); modeTotal updates
   all. Termination: trace(P) below the total threshold in modeTotal (or the pool budget).
4. Constrained RLS (§II-D, eqs. 14-17) on the 13-parameter 4-DOF regressor (eq. 14: masses m+X_udot, m+Y_vdot,
   m+Z_wdot, I_z+N_rdot; X_u, X_|u|u, Y_v, Y_|v|v, Z_w, Z_|w|w, N_r, N_|r|r; pi_g) or its 9-parameter planar
   restriction (surface vessel); projection: masses > 0, drag coefficients < 0. Thrust: a static thrust curve
   (here the team's datasheet law, which the stack also inverts), no thruster dynamics, no delay (Remark 2).

Deviations, stated: (i) the paper's thresholds (yaw 0.08, surge 0.25, sway 0.25, heave 0.5, total 0.3) are applied
to P of the parameters normalised by their description-prior magnitudes (P0 = I), since the paper gives neither its
parameter units nor P0 (0.25 over three parameters ~ 29 % relative sd each); (ii) pi_g is left unconstrained in sign
(the paper's text says pi_g = mg - B < 0, but with eq. 14's column signs pi_g = B - W, so the stated constraint would
force a heavy vehicle; we do not impose a buoyancy sign); (iii) parameters start at the description prior/10 rather
than zero (zero masses make the regressor's projection degenerate at start); (iv) the BlueROV2 Heavy's roll/pitch
are not in the 4-DOF model: the excitation commands zero roll/pitch moment and the model's free run holds them level
(the paper's passive-roll/pitch assumption); the controller retune uses the description's nominal roll/pitch terms.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from bench import m1_model as MM
from world import online as O
from world.describe import thrust_to_command
from world.sensors import rpy_to_R

G = 9.80665
MODES_SUB = ('yaw', 'surge', 'sway', 'heave', 'total')
MODES_SURF = ('yaw', 'surge', 'sway', 'total')


@dataclass
class Config:
    thr: dict = field(default_factory=lambda: dict(yaw=0.08, surge=0.25, sway=0.25, heave=0.5, total=0.3))
    thr_scale: float = 1.0           # multiplies every threshold (tuning knob)
    r_tau: float = 0.1               # equation noise sd per row, fraction of the axis' max wrench (R_tau)
    p0: float = 1.0                  # initial sd of each (prior-normalised) parameter
    sub_s: tuple = (15.0, 12.0, 12.0)   # subMode0 / 1 / 2 durations (s)
    sine_amp: tuple = (0.15, 0.45)   # fraction of max wrench
    sine_f: tuple = (0.05, 0.4)      # Hz
    small: tuple = (0.1, 0.3)
    large: tuple = (0.4, 0.75)
    dwell: tuple = (1.5, 4.0)        # s per random step
    apf_gain: float = 40.0           # A_gain in units of the max surge wrench (f = -alpha A grad V, grad in 1/m)
    apf_eps: float = 0.35            # safe zone = (1 - eps) of the half size
    depth_band: tuple = (0.5, 0.6)   # submerged: keep within [lo m, frac * depth]
    k_cam: float = 0.09              # paper's position gain (per odometry sample)
    k_v: float = 0.3                 # paper K_v (x, y); 0.06 for z
    k_b: float = 0.02                # accelerometer-bias gain
    acc_lp_hz: float = 2.0           # low-pass on the acceleration estimates fed to the regressor
    rls_hz: float = 20.0
    seed: int = 0


class Karras:
    """The online identifier as a world.online program (one Segment); ``model()`` returns an M1Model."""

    def __init__(self, public, cfg: Config, budget_s):
        self.pub, self.cfg, self.budget = public, cfg, budget_s
        self.spec = spec = public['spec']
        self.card = public['card']
        self.pmap = public['pmap']
        self.sub = not public['surface']
        self.rng = np.random.default_rng(cfg.seed)
        self.A = spec.allocation()
        self.W = np.maximum(spec.max_wrench(), 1e-6)
        self.rows = list(range(6)) if self.sub else [0, 1, 5]
        self.Ap = np.linalg.pinv(self.A[self.rows])
        self.law = self.pmap.thrust_law
        self.kf = np.array([t.kf for t in spec.thrusters])
        self.kr = np.array([t.kr for t in spec.thrusters])
        # parameters: masses then damping pairs then pi_g
        self.dof = [0, 1, 2, 5] if self.sub else [0, 1, 5]
        nom = MM.nominal_model(spec)
        self.nom = nom
        names, scale = [], []
        for i in self.dof:
            names.append(('m', i))
            scale.append(nom.M[i, i])
        for i in self.dof:
            names += [('d1', i), ('d2', i)]
            scale += [max(nom.D1[i], 1.0), max(nom.D2[i], 1.0)]
        if self.sub:
            names.append(('g', 2))
            scale.append(0.05 * spec.mass * G)
        self.names, self.scale = names, np.array(scale, float)
        p = len(names)
        # pi in physical units with eq. 14's signs: masses > 0, drag (X_u ...) < 0
        self.pi = np.array([s / 10 if k == 'm' else -s / 10 if k in ('d1', 'd2') else 0.0
                            for (k, _), s in zip(names, self.scale)])
        self.P = np.diag((cfg.p0 * self.scale) ** 2)
        self.idx = {i: [k for k, (_, d) in enumerate(names) if d == i] for i in self.dof}
        self.Rt = {i: (cfg.r_tau * self.W[i]) ** 2 for i in self.dof}
        self.modes = list(MODES_SUB if self.sub else MODES_SURF)
        self.mode_k = 0
        self.P0 = {m: self._psum(m) for m in self.modes}
        self.log_modes = []
        # state estimate
        self.v = np.zeros(3)
        self.b = np.zeros(3)
        self.p = None
        self.rpy = np.zeros(3)
        self.r_f = 0.0
        self.r_prev = None
        self.bg = 0.0
        self.acc_f = np.zeros(3)
        self.rd_f = 0.0
        self.last_imu_t = None
        self.last_od_t = None
        self.pending = []
        # excitation
        self.sub_i, self.sub_t0 = 0, 0.0
        self.sig = None
        self.tau_ex = np.zeros(6)
        self.last_rls = -1.0
        self.done_t = None
        self.t_prev = 0.0
        self.tau_applied = np.zeros(6)
        self.hist = []

    # ------------------------------------------------------------------------------------------- helpers
    def _psum(self, mode):
        d = np.diag(self.P) / self.scale ** 2               # prior-normalised units (see Deviations (i))
        if mode == 'total':
            return float(d.sum())
        i = {'surge': 0, 'sway': 1, 'heave': 2, 'yaw': 5}[mode]
        return float(d[self.idx[i]].sum())

    @property
    def mode(self):
        return self.modes[min(self.mode_k, len(self.modes) - 1)]

    def _regressor(self, nu, nud, rpy):
        """Y (len(dof), p) of eq. 14 (planar restriction for a surface vessel)."""
        u, v, w, p_, q, r = nu
        ud, vd, wd, _, _, rd = nud
        ph, th = rpy[0], rpy[1]
        Y = np.zeros((len(self.dof), len(self.names)))
        col = {nm: k for k, nm in enumerate(self.names)}
        for row, i in enumerate(self.dof):
            if i == 0:
                Y[row, col[('m', 0)]] = ud
                Y[row, col[('m', 1)]] = -v * r
                if self.sub:
                    Y[row, col[('m', 2)]] = q * w
                    Y[row, col[('g', 2)]] = -np.sin(th)
                Y[row, col[('d1', 0)]] = -u
                Y[row, col[('d2', 0)]] = -u * abs(u)
            elif i == 1:
                Y[row, col[('m', 0)]] = u * r
                Y[row, col[('m', 1)]] = vd
                if self.sub:
                    Y[row, col[('m', 2)]] = -p_ * w
                    Y[row, col[('g', 2)]] = np.sin(ph) * np.cos(th)
                Y[row, col[('d1', 1)]] = -v
                Y[row, col[('d2', 1)]] = -v * abs(v)
            elif i == 2:
                Y[row, col[('m', 0)]] = -u * q
                Y[row, col[('m', 1)]] = v * p_
                Y[row, col[('m', 2)]] = wd
                Y[row, col[('d1', 2)]] = -w
                Y[row, col[('d2', 2)]] = -w * abs(w)
                Y[row, col[('g', 2)]] = np.cos(ph) * np.cos(th)
            else:
                Y[row, col[('m', 0)]] = -u * v
                Y[row, col[('m', 1)]] = u * v
                Y[row, col[('m', 5)]] = rd
                Y[row, col[('d1', 5)]] = -r
                Y[row, col[('d2', 5)]] = -r * abs(r)
        return Y

    def _project(self):
        for k, (kind, _) in enumerate(self.names):
            if kind == 'm':
                self.pi[k] = max(self.pi[k], 1e-3 * self.scale[k])
            elif kind in ('d1', 'd2'):
                self.pi[k] = min(self.pi[k], 0.0)

    def rls(self, nu, nud, rpy, tau):
        Y = self._regressor(nu, nud, rpy)
        y = tau[self.dof]
        mode = self.mode
        if mode == 'total':
            S = np.arange(len(self.names))
            rows = list(range(len(self.dof)))
        else:
            i = {'surge': 0, 'sway': 1, 'heave': 2, 'yaw': 5}[mode]
            S = np.array(self.idx[i])
            rows = [self.dof.index(i)]
        Ys = Y[np.ix_(rows, S)]
        other = np.setdiff1d(np.arange(len(self.names)), S)
        yr = y[rows] - Y[np.ix_(rows, other)] @ self.pi[other]
        Pss = self.P[np.ix_(S, S)]
        Rt = np.diag([self.Rt[self.dof[r]] for r in rows])
        K = Pss @ Ys.T @ np.linalg.inv(Ys @ Pss @ Ys.T + Rt)                 # eq. 15
        self.P[np.ix_(S, S)] = Pss - K @ Ys @ Pss                             # eq. 16
        self.pi[S] = self.pi[S] + K @ (yr - Ys @ self.pi[S])                 # eq. 17
        self._project()

    # ----------------------------------------------------------------------------------- state estimation
    def estimate(self, ctx):
        """Process IMU samples and odometry received by ctx.tv; returns (nu (6), nud (6), pos, rpy) or None."""
        cfg = self.cfg
        tv = ctx.tv
        if ctx.events:
            self.pending.extend(ctx.events)
            ctx.events.clear()
        keep = []
        imu = []
        for e in self.pending:
            if e[0] <= tv:
                if e[2] == 'imu':
                    imu.append(e)
            else:
                keep.append(e)
        self.pending = keep
        imu.sort(key=lambda e: e[0])
        od = ctx.od
        if od is not None:
            self.rpy = np.asarray(od['rpy'], float)
        R = rpy_to_R(self.rpy)
        for _, _, _, smp in imu:
            ts = float(smp['t'][0])
            f = np.asarray(smp['acc'][0], float)
            gy = np.asarray(smp['gyro'][0], float)
            if self.last_imu_t is None:
                self.last_imu_t = ts
                continue
            dt = min(max(ts - self.last_imu_t, 0.0), 0.05)
            self.last_imu_t = ts
            a_b = f - self.b + R.T @ np.array([0.0, 0.0, G])
            w = gy.copy()
            w[2] -= self.bg
            a_b = a_b - np.cross(w, self.v)
            if not self.sub:
                a_b[2] = 0.0
            self.v = self.v + dt * a_b                                          # eq. 9
            al = 1 - np.exp(-2 * np.pi * cfg.acc_lp_hz * dt)
            self.acc_f = self.acc_f + al * (a_b - self.acc_f)
            r_new = self.r_f + al * (w[2] - self.r_f)
            self.rd_f = self.rd_f + al * ((r_new - self.r_f) / max(dt, 1e-4) - self.rd_f)
            self.r_f = r_new
            if self.p is not None:
                self.p = self.p + dt * (R @ self.v)
        if od is not None and (self.last_od_t is None or od['t'] > self.last_od_t):
            self.last_od_t = od['t']
            pm = np.asarray(od['pos'], float)
            vm = np.asarray(od['lin'], float)
            self.p = pm.copy() if self.p is None else self.p + cfg.k_cam * (pm - self.p)       # eq. 7
            Kv = np.array([cfg.k_v, cfg.k_v, cfg.k_v * 0.2])
            dv = vm - self.v
            self.v = self.v + Kv * dv
            self.b = self.b - cfg.k_b * dv
            if not self.sub:
                self.v[2] = 0.0
                self.b[2] = 0.0
            self.bg += 0.01 * ((self.r_f + self.bg) - float(od['ang'][2]) - self.bg)
        if self.p is None:
            return None
        nu = np.array([self.v[0], self.v[1], self.v[2], 0.0, 0.0, self.r_f])
        nud = np.array([self.acc_f[0], self.acc_f[1], self.acc_f[2], 0.0, 0.0, self.rd_f])
        return nu, nud, self.p.copy(), self.rpy.copy()

    # ----------------------------------------------------------------------------------- collision avoidance
    def apf(self, p, v_body, rpy):
        poly = np.asarray(self.pub['pool_odom'], float)
        lo, hi = poly.min(axis=0), poly.max(axis=0)
        c = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        R = rpy_to_R(rpy)
        vI = R @ v_body
        s = 1.0 - self.cfg.apf_eps
        grad = np.zeros(3)
        for k in range(2):
            xi = (p[k] - c[k]) / half[k]
            if abs(xi) > s:
                grad[k] = 4 * xi * (xi * xi - s * s) / half[k]
        if self.sub:
            zlo, zhi = self.cfg.depth_band[0], self.cfg.depth_band[1] * self.pub['depth']
            zc, zh = 0.5 * (zlo + zhi), 0.5 * (zhi - zlo) / s
            xi = (p[2] - zc) / zh
            if abs(xi) > s:
                grad[2] = 4 * xi * (xi * xi - s * s) / zh
        alpha = max(float(vI @ grad), 0.0)                                       # eq. 12
        f = -alpha * self.cfg.apf_gain * self.W[0] * grad                       # eq. 13
        tau = np.zeros(6)
        tau[:3] = R.T @ f
        if not self.sub:
            tau[2] = 0.0
        return tau

    # ----------------------------------------------------------------------------------------- excitation
    def _new_signal(self, t):
        cfg, g = self.cfg, self.rng
        dofs = self.dof if self.mode == 'total' else [{'surge': 0, 'sway': 1, 'heave': 2, 'yaw': 5}[self.mode]]
        if self.sub_i == 0:
            self.sig = dict(kind='sine', t0=t, comp=[(i, g.uniform(*cfg.sine_amp) * self.W[i], g.uniform(*cfg.sine_f),
                                                       g.uniform(0, 2 * np.pi)) for i in dofs for _ in range(2)])
        else:
            rng_ = cfg.small if self.sub_i == 1 else cfg.large
            self.sig = dict(kind='step', t0=t, next=t, dofs=dofs, rng=rng_, val=np.zeros(6))

    def excitation(self, t):
        cfg = self.cfg
        if self.sig is None or t - self.sub_t0 >= cfg.sub_s[self.sub_i]:
            if self.sig is not None:
                self.sub_i = (self.sub_i + 1) % 3
            self.sub_t0 = t
            self._new_signal(t)
        tau = np.zeros(6)
        s = self.sig
        if s['kind'] == 'sine':
            for i, A, f, ph in s['comp']:
                tau[i] += 0.5 * A * np.sin(2 * np.pi * f * (t - s['t0']) + ph)
        else:
            if t >= s['next']:
                for i in s['dofs']:
                    s['val'][i] = self.rng.choice([-1, 1]) * self.rng.uniform(*s['rng']) * self.W[i]
                s['next'] = t + self.rng.uniform(*cfg.dwell)
            tau = s['val'].copy()
        return tau

    # -------------------------------------------------------------------------------------------- command
    def command(self, tau):
        """Body wrench -> per-thruster commands through the description's allocation and the static thrust law;
        returns (a, tau actually requested after saturation, per the static curve)."""
        T = self.Ap @ tau[self.rows]
        a = thrust_to_command(T, self.spec, self.law)
        Treal = np.where(a >= 0, self.kf, self.kr) * (np.abs(a) if self.law == 'linear' else a * a) * np.sign(a)
        return a, self.A @ Treal

    def fn(self, t, ctx):
        ctx.want_events = True
        est = self.estimate(ctx)
        if est is None or self.done_t is not None:
            return O.Request(a=np.zeros(self.spec.n))
        nu, nud, p, rpy = est
        # RLS on the previous tick's applied wrench (the static curve's view of it)
        if t - self.last_rls >= 1.0 / self.cfg.rls_hz - 1e-9 and t > 3.0:
            self.last_rls = t
            self.rls(nu, nud, rpy, self.tau_applied)
            m = self.mode
            if self._psum(m) < self.cfg.thr_scale * self.cfg.thr[m]:
                self.log_modes.append((m, float(t)))
                if m == 'total':
                    self.done_t = t
                    ctx.stop = True
                    return O.Request(a=np.zeros(self.spec.n))
                self.mode_k += 1
                self.sub_i, self.sig = 0, None
            self.hist.append((float(t), self.mode, self.pi.copy(), float(np.trace(self.P))))
        tau = self.excitation(t) + self.apf(p, nu[:3], rpy)
        if self.sub:                      # roll/pitch are not in the 4-DOF model: no moment commanded on them
            tau[3] = tau[4] = 0.0
        tau = np.clip(tau, -self.W, self.W)
        a, self.tau_applied = self.command(tau)
        return O.Request(a=a)

    def model(self):
        val = {nm: v for nm, v in zip(self.names, self.pi)}
        masses = {i: val[('m', i)] for i in self.dof}
        d1 = {i: -val[('d1', i)] for i in self.dof}
        d2 = {i: -val[('d2', i)] for i in self.dof}
        rest = None
        if self.sub:
            rest = np.array([-val[('g', 2)], 0.0, 0.0, self.nom.rest[3], self.nom.rest[4]])
        m = MM.diagonal(self.spec, 'karras', masses, d1, d2, dofs=tuple(sorted(self.dof)), rest=rest, delay=0.0,
                        lag=0.0, base=self.nom,
                        thr=MM.stack_thrusters(self.spec, self.pmap))
        m.info.update(modes=self.log_modes, terminated=self.done_t is not None, t_end=self.done_t,
                      trace_rel=float(np.trace(self.P) / self.P0['total']))
        return m


def identify(pool, cfg: Config):
    """Run the online identifier in one pool session (it stops itself on trace(P) or at the budget)."""
    k = Karras(pool.public, cfg, pool.remaining)
    seg = O.Segment('karras', pool.remaining, k.fn, dict(kind='karras', closed=True))
    pool.run([seg], 'karras')
    m = k.model()
    m.info['pool_s'] = pool.used
    return m
