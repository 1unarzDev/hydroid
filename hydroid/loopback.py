"""In-process test plant: a simulated vehicle behind the same send/measure interface hydroid uses on a real one.

Not a simulator product (crane is the simulator); this exists so every plan, the TUI state machine and the estimator
can be tested end-to-end in pure Python, and so the validation matrix can inject faults cheaply. It has its own
"vehicle stack": body effort goes through a stand-in mixer (hydroid.model.actuators.Mixer) with an optional
decoupling matrix, exactly the layer hydroid's exported corrections act on.

Faults (``truth(spec, seed, faults=...)``): asym (per-thruster gain factors), dead (a thruster index), cg (FRD CG
offset, m), bias (body force/moment at zero command), current (world, m/s), sag (fractional thrust loss over the
run), level (log-spread of the random truth perturbation around the nominal model).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .model import planar as P
from .model.actuators import PLANAR, Thrusters, shift_steer
from .model.physical import Physical, nominal


def truth(spec, seed=0, level=0.3, asym=None, dead=None, cg=None, bias=None, buoyancy=None, trim=None,
          coupled=True, m26=None, speed=None):
    """A random 'true' vehicle around the nominal model plus explicit faults. ``speed``: the speed-dependent sway-yaw
    terms ({'Dx_Yuv': ..., ...}, Physical.speed_terms; none by default)."""
    rng = np.random.default_rng(seed)
    f = lambda n=None: np.exp(rng.uniform(-1, 1, n) * np.log1p(level))
    ph = nominal(spec)
    ph.M = np.diag(np.diag(ph.M) * f(3))
    ph.lin = ph.lin * f(3)
    ph.quad = ph.quad * f(3)
    if coupled:                                    # small coupled damping the 'diagonal' class does not contain
        u = [rng.uniform(0, 1) for _ in range(3)]  # three draws as before: later draws unchanged
        ph.extra = {(1, '|r|v'): -0.2 * ph.quad[1] * u[0], (2, '|v|r'): -0.2 * ph.quad[2] * u[1]}   # cross-flow drag
    if speed is not None:
        ph.speed_terms = speed
    A = spec.allocation()
    if cg is not None:                             # the true CG is offset: every moment arm changes
        d = np.asarray(cg, float)
        for j in range(A.shape[1]):
            A[3:, j] = np.cross(np.array([t.pos for t in spec.thrusters])[j] - d, A[:3, j])
    kf = np.array([t.kf for t in spec.thrusters]) * f(spec.n) ** 0.3
    kr = np.array([t.kr for t in spec.thrusters]) * f(spec.n) ** 0.3
    if asym is not None:
        kf, kr = kf * np.asarray(asym, float), kr * np.asarray(asym, float)
    if dead is not None:
        kf[dead] = kr[dead] = 0.0
    ph.thr = Thrusters(A, kf, kr, [t.deadband for t in spec.thrusters], np.full(spec.n, 0.05) * f(spec.n),
                       ph.thr.names, ph.thr.table, shift_steer(ph.thr.steer, cg))
    ph.delay = 0.05 * float(f())
    if ph.surf is not None:                        # lift and drag around the area rule; a CG offset moves the arms
        ph.surf.cL = ph.surf.cL * f(len(ph.surf.cL)) ** 0.5
        ph.surf.cD = ph.surf.cD * f(len(ph.surf.cD)) ** 0.5
        if cg is not None:
            ph.surf.pos = ph.surf.pos - np.asarray(cg, float)
    if bias is not None:
        ph.bias = np.asarray(bias, float)
    if getattr(spec, 'slender', False):            # sway-yaw added mass around the strip rule (or as given)
        from .model.physical import strip_m26
        mu, sd = strip_m26(spec)
        m26v = float(m26) if m26 is not None else mu + 0.5 * sd * rng.uniform(-1, 1)
        ph.M[1, 2] = ph.M[2, 1] = m26v
    if ph.vertical is not None:
        v = ph.vertical
        v.m_w *= f()
        v.d1_w *= f()
        v.d2_w *= f()
        v.F_net = 0.0 if buoyancy is None else float(buoyancy)
        if trim is not None:
            v.L_0, v.M_0 = trim
    return ph


@dataclass
class Sensors:
    pos: float = 0.02              # m (GPS/RTK-ish or acoustic)
    yaw: float = 0.005             # rad
    vel: float = 0.01              # m/s body
    rate: float = 0.005            # rad/s
    depth: float = 0.005           # m
    latency: float = 0.0           # s, measurement delay


class Plant:
    """A vehicle in a pool. ``send_body`` (6 efforts through the stand-in mixer) or ``send_thrusters`` (n commands),
    ``advance(dt)`` integrates, ``measure()`` returns noisy sensor readings (dict of stream -> fields)."""

    def __init__(self, spec, ph: Physical, current=(0.0, 0.0), sensors=None, mixer_C=None, seed=0, sag=0.0,
                 dt=0.01):
        self.spec, self.ph = spec, ph
        self.cur = np.asarray(current, float)
        self.sen = sensors or Sensors()
        self.rng = np.random.default_rng(seed + 1000)
        self.mixer = spec.mixer(mixer_C)
        self.dt, self.sag = dt, sag
        self.t = 0.0
        self.x = np.zeros(6)                       # x, y, psi, u, v, r
        self.vz = np.zeros(6)                      # z, phi, theta, w, p, q
        if ph.vertical is not None:
            self.vz[1:3] = ph.vertical.trim()
            self.vz[1:3] = np.nan_to_num(self.vz[1:3])
        if spec.submerged:                         # start at mid-depth, clear of the surface and the bottom
            self.vz[0] = 0.5 * float((spec.arena or {}).get('depth', 3.0))
        self.a = np.zeros(spec.n)                  # thruster states (after lag)
        self.cmd = np.zeros(spec.n)                # what the thrusters were last told
        self.n_steer = len(spec.steered)
        self.ang = np.zeros(self.n_steer)          # steered thrusters' angles (rate limited towards ang_cmd)
        self.ang_cmd = np.zeros(self.n_steer)
        self.steer_rate = 1.5                      # rad/s
        self.surf_nom = spec.surface_model()       # the stand-in stack's surface mixer uses the nominal geometry
        self.surf_axes = (5,) + ((4, 2) if spec.submerged else ())
        self.n_surf = 0 if self.surf_nom is None else len(self.surf_nom.cL)
        self.dl = np.zeros(self.n_surf)            # surface deflections (rate limited towards dl_cmd)
        self.dl_cmd = np.zeros(self.n_surf)
        self.surf_rate = 2.0                       # rad/s
        self.queue = deque()                       # (t_effective, cmd, steer angles or None)
        self.hist = deque()                        # measurement history for latency

    # -------------------------------------------------------------- inputs
    def send_thrusters(self, a, ang=None, dl=None):
        a = np.clip(np.asarray(a, float), -1, 1)
        self.queue.append((self.t + self.ph.delay, a, ang, dl))

    def send_body(self, e):
        dl = self.surf_nom.mix(np.asarray(e, float), self.surf_axes) if self.n_surf else None
        self.send_thrusters(*self.mix(e), dl=dl)

    def mix(self, e):
        """The stand-in mixer's output for body effort e: (thruster commands, steered angles or None)."""
        return self.mixer.mix(np.asarray(e, float))

    # -------------------------------------------------------------- dynamics
    def _wrench(self, a, nu_r=None):
        scale = 1.0 - self.sag * min(self.t / 1800.0, 1.0)
        st = {'thr': a}
        if self.n_steer:
            st['steer'] = self.ang
        if self.n_surf:
            w = self.ph.wrench(st, nu_r) * scale
            return w + self.ph.surf.wrench(self.dl, nu_r)   # surfaces do not sag with the battery
        return self.ph.wrench(st, nu_r) * scale

    def _deriv(self, x, vz, a):
        ph = self.ph
        nu = x[3:6]
        w = self._wrench(a, nu - P.body_current(x[2], self.cur) if self.n_surf else None)
        nud = P.accel(ph.M, ph.theta(), nu, x[2], w[list(PLANAR)], ph.bias, self.cur)
        c, s = np.cos(x[2]), np.sin(x[2])
        dx = np.concatenate([[c * nu[0] - s * nu[1], s * nu[0] + c * nu[1], nu[2]], nud])
        dvz = np.zeros(6)
        if ph.vertical is not None:
            wd, pd, qd = ph.vertical.accel(vz[3], vz[1], vz[2], vz[4], vz[5], w[2], w[3], w[4])
            dvz = np.array([vz[3], vz[4], vz[5], wd, pd, qd])
            if vz[0] <= 0 and dvz[0] < 0:          # at the surface: cannot rise further
                dvz[0] = 0.0
        return dx, dvz

    def advance(self, dt):
        end = self.t + dt
        while self.t < end - 1e-12:
            h = min(self.dt, end - self.t)
            while self.queue and self.queue[0][0] <= self.t:
                _, self.cmd, ang, dl = self.queue.popleft()
                if ang is not None:
                    self.ang_cmd = np.asarray(ang, float)
                if dl is not None:
                    self.dl_cmd = np.asarray(dl, float)
            if self.n_steer:
                self.ang = self.ang + np.clip(self.ang_cmd - self.ang, -self.steer_rate * h, self.steer_rate * h)
            if self.n_surf:
                self.dl = self.dl + np.clip(self.dl_cmd - self.dl, -self.surf_rate * h, self.surf_rate * h)
            lag = self.ph.thr.lag
            a0 = self.a
            a1 = self.cmd + (a0 - self.cmd) * np.exp(-h / lag)
            am = self.cmd + (a0 - self.cmd) * np.exp(-0.5 * h / lag)
            k1 = self._deriv(self.x, self.vz, a0)
            k2 = self._deriv(self.x + 0.5 * h * k1[0], self.vz + 0.5 * h * k1[1], am)
            k3 = self._deriv(self.x + 0.5 * h * k2[0], self.vz + 0.5 * h * k2[1], am)
            k4 = self._deriv(self.x + h * k3[0], self.vz + h * k3[1], a1)
            self.x = self.x + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            self.vz = self.vz + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            if self.vz[0] < 0:
                self.vz[0], self.vz[3] = 0.0, max(self.vz[3], 0.0)
            self.a = a1
            self.t += h
            self.hist.append((self.t, self.x.copy(), self.vz.copy(), self.cmd.copy(), self.ang.copy(),
                              self.dl.copy()))
            while self.hist and self.hist[0][0] < self.t - self.sen.latency - 0.5:
                self.hist.popleft()

    # -------------------------------------------------------------- outputs
    def measure(self):
        tq = self.t - self.sen.latency
        x, vz, cmd, ang, dl = self.x, self.vz, self.cmd, self.ang, self.dl
        for t, xx, vv, cc, aa, dd in self.hist:
            if t >= tq:
                x, vz, cmd, ang, dl = xx, vv, cc, aa, dd
                break
        n = self.rng.normal
        s = self.sen
        out = {'odom': dict(pos=np.array([x[0], x[1], vz[0]]) + n(0, s.pos, 3) * [1, 1, 0],
                            rpy=np.array([vz[1], vz[2], P.wrap(x[2] + n(0, s.yaw))]),
                            lin=np.array([x[3], x[4], vz[3]]) + n(0, s.vel, 3),
                            ang=np.array([vz[4], vz[5], x[5]]) + n(0, s.rate, 3)),
               'thrusters': dict(a=cmd.copy()),
               'battery': dict(v=np.array(16.0 - 1.0 * self.sag * min(self.t / 1800.0, 1.0)))}
        if self.spec.submerged:
            out['depth'] = dict(z=np.array(vz[0] + n(0, s.depth)))
        if self.n_steer:                           # the measured steer angles (io.steer)
            out['steer'] = dict(a=ang.copy())
        if self.n_surf:                            # the measured surface deflections (io.surfaces)
            out['surfaces'] = dict(a=dl.copy())
        return out

    def place(self, x=0.0, y=0.0, psi=0.0, z=None):
        self.x[:] = 0.0
        self.x[:3] = (x, y, psi)
        if z is not None:
            self.vz[0] = z


def faulty(spec, seed=0):
    """A loopback vehicle with typical random faults (thruster spread, CG offset, bias, current, buoyancy, trim):
    what ``--loopback`` drives, so trying hydroid without a robot still has something to find."""
    rng = np.random.default_rng(seed)
    f = dict(asym=np.exp(rng.normal(0, 0.08, spec.n)), cg=[rng.normal(0, 0.02), rng.normal(0, 0.03), 0.0],
             bias=[rng.normal(0, 0.02) * spec.mass, rng.normal(0, 0.02) * spec.mass,
                   rng.normal(0, 0.25) * spec.inertia[2, 2]])
    if spec.submerged:
        f['buoyancy'] = rng.normal(0, 0.01) * spec.mass * 9.81
        f['trim'] = (rng.normal(0, 0.01), rng.normal(0, 0.01))
    return Plant(spec, truth(spec, seed=seed, **f), current=tuple(rng.normal(0, 0.03, 2)), seed=seed)
