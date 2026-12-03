"""Output-error / prediction-error estimation without DVL (C3 estimation core; EST-OE).

Multiple shooting with a disturbance state, on the scale-free (identifiable) parameterisation of hydroid_research.est.mine:

    eta_dot = R(psi) nu,     nu_dot = C F(nu, e) + d_k        on segment k (length Ts, typically 2 s)
    F = [basis(nu) (13, planar.BASIS) | exo e (E) | exo_uu e' * u|u| (E2)]

C (3, F) is non-zero only on the identifier rows (``OESpec.rows``), so C = M^-1 [Theta, B k] in exactly the coordinates
of mine.Spec (for logsim vehicles) or of a wrench-input model (real logs: exo = body wrench from the thrust map at
gain 1, plus a constant). Everything is invariant to the force scale (theory §3), no anchor is needed.

Latent: the full state x = [x, y, psi, u, v, r] at each segment start (velocity is never measured), a per-segment
disturbance acceleration d_k with an AR(1) prior across segments (coloured-noise / random-walk force model), and a
gyro bias. Measured: position (x, y), heading, gyro z (position/attitude/IMU only). Segments are chained by soft
continuity constraints whose standard deviations are re-estimated (two passes, EM-like) together with the measurement
noise and the AR(1) disturbance model, so the estimator is a MAP smoother of a stochastic model rather than an
equation-error regression: it does not difference noisy data, and coloured disturbance enters as a state.

Physical consistency by reparameterisation (``OESpec.sign``): actuator gain coordinates (k/m_dd > 0 <=> M > 0 for a
positive thrust gain) and own-axis linear / quadratic damping (D/M >= 0, passive) are parameterised phi = s theta^2
with fixed sign s (the boundary phi = 0 is reachable at finite theta, unlike exp); if a class contains the full 3x3 linear damping block (``lin_full``), it is parameterised D = L L^T + S (S skew),
C_lin = -diag(g) D with g the row gains, which is passive (D + D^T >= 0) by construction.

Solver: Levenberg-Marquardt on the sparse problem; the Jacobian is obtained from one batched simulation (all
parameter / grouped state perturbations stacked along a batch axis). Parametric covariance = Gauss-Newton (FIM)
Schur block of (J^T J)^-1 scaled by the residual variance, mapped to C coordinates by the delta method.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from ..data.quality import gap_mask, sg_filter
from ..data.schema import Stream, VehicleLog
from .logsim import phi_np, thrust_shape, V_NOM

K = 13
ROWS = "uvr"
BASIS = ["u", "v", "r", "u|u|", "v|v|", "r|r|", "vr", "ur", "uv", "rr", "|v|r", "|r|v", "uu"]
ST = np.array([0, 1, 2, 5])            # measured state indices: x, y, psi, r (gyro)


# ============================================================================= model structure
@dataclass
class OESpec:
    rows: list                 # per row: feature indices into F
    names: list                # per row: feature names
    n_exo: int
    n_exo_uu: int = 0
    sign: dict = field(default_factory=dict)    # (d, j_local) -> +1 / -1
    gain_local: list = None    # per row: local index of the gain coordinate (k/m_dd), for lin_full
    lin_full: bool = False
    label: str = "mask"

    @property
    def p(self):
        return sum(len(r) for r in self.rows)

    @property
    def F(self):
        return K + self.n_exo + self.n_exo_uu

    @property
    def flat_names(self):
        return [f"{ROWS[d]}:{n}" for d in range(3) for n in self.names[d]]

    def offsets(self):
        o = np.cumsum([0] + [len(r) for r in self.rows])
        return o


def default_signs(rows, gain_feats):
    """Own-axis linear (basis d) and quadratic (basis d + 3) damping negative; actuator gain features positive."""
    s = {}
    for d, r in enumerate(rows):
        for j, f in enumerate(r):
            if f in (d, d + 3):
                s[(d, j)] = -1
            elif f in gain_feats.get(d, ()):
                s[(d, j)] = +1
    return s


def from_mine_spec(spec, extra=None, label="mask", lin_full_if_possible=True):
    """OESpec on the coordinates of a hydroid_research.est.mine.Spec (logsim vehicles). ``extra``: {row: [basis idx]} terms
    added to the identifier mask (structure classes for the ensemble / adequacy test)."""
    rows = [list(r) for r in spec.rows]
    if extra:
        for d, add in extra.items():
            nb = [k for k in rows[d] if k < K]
            na = [k for k in rows[d] if k >= K]
            nb = sorted(set(nb) | set(add))
            rows[d] = nb + na
    names = [[BASIS[k] if k < K else spec.names[d][spec.rows[d].index(k)] for k in rows[d]] for d in range(3)]
    if spec.kind == "thr":
        gains = {d: {K + 2 * d, K + 2 * d + 1} for d in range(3)}
        o = OESpec(rows, names, n_exo=6, n_exo_uu=0, label=label)
        o.gain_local = [rows[d].index(K + 2 * d) for d in range(3)]
    else:
        gains = {0: {K, K + 1}}
        o = OESpec(rows, names, n_exo=2, n_exo_uu=1, label=label)
    o.sign = default_signs(rows, gains)
    if lin_full_if_possible and spec.kind == "thr" and all({0, 1, 2} <= set(r) for r in rows):
        o.lin_full = True
    return o


def wrench_spec(extra=None, label="mask", lin_full_if_possible=True):
    """Wrench-input planar model for real logs: exo = [f_X, f_Y, f_N, 1] (thrust map at gain 1, constant for bias).
    Row d: basis {d, d+3} (+ extra) + f_d + 1. Coordinates: k/M_d (gain), D/M, Dq/M, b/M."""
    rows, names = [], []
    for d in range(3):
        b = sorted({d, d + 3} | set((extra or {}).get(d, [])))
        rows.append(b + [K + d, K + 3])
        names.append([BASIS[k] for k in b] + [f"f_{'XYN'[d]}", "1"])
    o = OESpec(rows, names, n_exo=4, n_exo_uu=0, label=label)
    o.sign = default_signs(rows, {d: {K + d} for d in range(3)})
    o.gain_local = [rows[d].index(K + d) for d in range(3)]
    if lin_full_if_possible and all({0, 1, 2} <= set(r) for r in rows):
        o.lin_full = True
    return o


LIN_CROSS = {0: [1, 2], 1: [0, 2], 2: [0, 1]}
QUAD_CROSS = {0: [9], 1: [10, 11], 2: [10, 11]}     # rr in surge; |v|r, |r|v in sway/yaw (Fossen cross-flow)


def class_extras(name, kind="thr"):
    """Plausible structure classes beyond the identifier mask (generic Fossen-class extensions)."""
    if name == "mask":
        return None
    lin = {d: list(v) for d, v in LIN_CROSS.items()}
    if kind == "fin":                                   # fin rows 1/2 already share a union basis; add linear
        lin = {0: [1, 2], 1: [1, 2], 2: [1, 2]}
    if name == "lin":
        return lin
    if name == "linquad":
        return {d: sorted(set(lin.get(d, [])) | set(QUAD_CROSS[d])) for d in range(3)}
    raise ValueError(name)


# ============================================================================= parameter map  theta <-> phi
class ParamMap:
    """phi (flat C coordinates) = g(theta). Signed coordinates: phi = s exp(theta). lin_full: 9 linear entries from
    D = L L^T + S (6 + 3 params) and the row gains."""

    def __init__(self, o: OESpec):
        self.o = o
        off = o.offsets()
        self.lin = None
        if o.lin_full:
            self.lin = np.array([[off[d] + o.rows[d].index(j) for j in range(3)] for d in range(3)])
        lin_set = set(self.lin.ravel().tolist()) if self.lin is not None else set()
        self.coords = [c for c in range(o.p) if c not in lin_set]          # directly parameterised
        self.sg = np.zeros(o.p)
        for (d, j), s in o.sign.items():
            self.sg[off[d] + j] = s
        self.n = len(self.coords) + (9 if self.lin is not None else 0)
        if self.lin is not None:
            self.gain = np.array([off[d] + o.gain_local[d] for d in range(3)])

    def phi(self, th):
        th = np.asarray(th, float)
        p = np.zeros(self.o.p)
        nc = len(self.coords)
        c = np.array(self.coords)
        s = self.sg[c]
        v = th[:nc]
        p[c] = np.where(s != 0, s * v * v, v)
        if self.lin is not None:
            q = th[nc:]
            L = np.array([[np.exp(q[0]), 0, 0], [q[1], np.exp(q[2]), 0], [q[3], q[4], np.exp(q[5])]])
            S = np.array([[0, q[6], q[7]], [-q[6], 0, q[8]], [-q[7], -q[8], 0]])
            D = L @ L.T + S
            g = p[self.gain]
            p[self.lin] = -g[:, None] * D
        return p

    def theta(self, phi0, scale=None):
        phi0 = np.asarray(phi0, float)
        sc = np.abs(phi0) if scale is None else scale
        th = np.zeros(self.n)
        for i, c in enumerate(self.coords):
            s = self.sg[c]
            if s != 0:
                th[i] = np.sqrt(max(s * phi0[c], 1e-2 * max(sc[c], 1e-6), 1e-8))
            else:
                th[i] = phi0[c]
        if self.lin is not None:
            g = np.maximum(np.array([self.sg[c] * phi0[c] for c in self.gain]), 1e-6)
            D0 = -phi0[self.lin] / g[:, None]
            Ds = 0.5 * (D0 + D0.T)
            ew, ev = np.linalg.eigh(Ds)
            ew = np.maximum(ew, 1e-3 * max(ew.max(), 1e-6))
            L = np.linalg.cholesky(ev @ np.diag(ew) @ ev.T)
            Sk = 0.5 * (D0 - D0.T)
            nc = len(self.coords)
            th[nc:] = [np.log(L[0, 0]), L[1, 0], np.log(L[1, 1]), L[2, 0], L[2, 1], np.log(L[2, 2]),
                       Sk[0, 1], Sk[0, 2], Sk[1, 2]]
        return th

    def jac(self, th, h=1e-6):
        p0 = self.phi(th)
        G = np.zeros((self.o.p, self.n))
        for i in range(self.n):
            e = np.zeros(self.n)
            e[i] = h
            G[:, i] = (self.phi(th + e) - self.phi(th - e)) / (2 * h)
        return G

    def C(self, phi):
        o = self.o
        Cm = np.zeros((3, o.F))
        off = o.offsets()
        for d in range(3):
            Cm[d, o.rows[d]] = phi[off[d]:off[d + 1]]
        return Cm


# ============================================================================= data
@dataclass
class OEData:
    t: np.ndarray              # (N,) uniform grid, step dt
    pos: np.ndarray            # (N, 2) world position (NaN = missing)
    psi: np.ndarray            # (N,) unwrapped heading (NaN = missing)
    gyro: np.ndarray           # (N,) gyro z (NaN = missing)
    exo: np.ndarray            # (N, E)
    exo_uu: np.ndarray         # (N, E2)
    w: np.ndarray              # (N,) bool usable
    vel0: np.ndarray = None    # (N, 3) rough velocity (initialisation only; pose-derived)
    meta: dict = field(default_factory=dict)
    inp: object = None         # InputModel (estimated delay / actuator lag) or None (fixed exo)
    kin: np.ndarray = None     # (N, 4) exogenous [roll, pitch, q, z_dot] for 3-D kinematics, None = planar
    iota0: np.ndarray = None

    @property
    def dt(self):
        return float(self.t[1] - self.t[0])


def derive_nodvl_log(log, pos_sd=0.002, yaw_sd=0.003, win=25, seed=0):
    """Copy of a log with NO velocity sensor: gt_pose gets measurement noise (pos_sd m, yaw_sd rad) and gt_vel is
    REPLACED by velocities differentiated (Savitzky-Golay, ``win`` samples) from that noisy pose: body velocity from
    position rotated by heading, yaw rate from heading. Samples whose window touches a pose gap are dropped. This is
    everything a pipeline without DVL can compute; qualification, the lag scan and the EE initialisation run on it."""
    rng = np.random.default_rng([7, int(seed)])
    g = log["gt_pose"]
    tg = g.t
    pk = "pos_ned" if "pos_ned" in g.data else "pos"
    pos = np.asarray(g[pk], float)[:, :2] + pos_sd * rng.standard_normal((len(tg), 2))
    yaw = np.unwrap(np.asarray(g["yaw"], float)) + yaw_sd * rng.standard_normal(len(tg))
    dt = float(np.median(np.diff(tg)))
    tu = np.arange(tg[0], tg[-1], dt)
    miss = gap_mask(tg, tu, 2.5 * dt)
    h = win // 2 + 1
    bad = np.convolve(miss.astype(float), np.ones(2 * h + 1), mode="same") > 0
    P = np.column_stack([np.interp(tu, tg, pos[:, 0]), np.interp(tu, tg, pos[:, 1]), np.interp(tu, tg, yaw)])
    Ps = sg_filter(P, win, 2, 0, dt)
    Pd = sg_filter(P, win, 2, 1, dt)
    c, s = np.cos(Ps[:, 2]), np.sin(Ps[:, 2])
    ub = c * Pd[:, 0] + s * Pd[:, 1]
    vb = -s * Pd[:, 0] + c * Pd[:, 1]
    keep = ~bad
    keep[:h] = False
    keep[-h:] = False
    tk = tu[keep]
    n = int(keep.sum())
    streams = dict(log.streams)
    streams["gt_pose"] = Stream(tg, {"pos": np.column_stack([pos, np.asarray(g[pk], float)[:, 2]]), "yaw": yaw})
    streams["gt_vel"] = Stream(tk, {"lin_body": np.column_stack([ub[keep], vb[keep], np.zeros(n)]),
                                    "ang_body": np.column_stack([np.zeros(n), np.zeros(n), Pd[keep, 2]])})
    meta = dict(log.meta)
    meta["velocity_source"] = f"pose-derived (SG {win}), pose noise {pos_sd} m / {yaw_sd} rad; no DVL"
    return VehicleLog(meta, streams)


def exo_logsim(spec, a, volt):
    """Actuator features of a mine.Spec at actuator commands a (N, n) and voltage (N,): exo (N, E), exo_uu (N, E2)."""
    a = np.nan_to_num(np.asarray(a, float))
    vs = np.ones(len(a)) if volt is None else (np.asarray(volt, float) / V_NOM) ** spec.gamma
    if spec.kind == "thr":
        s = thrust_shape(a, spec.db) * vs[:, None]
        cols = []
        for d in range(3):
            cols += [(s * (a >= 0)) @ spec.B[d], (s * (a < 0)) @ spec.B[d]]
        return np.column_stack(cols), np.zeros((len(a), 0))
    s0 = thrust_shape(a[:, :1], spec.db)[:, 0] * vs
    return np.column_stack([s0 * (a[:, 0] >= 0), s0 * (a[:, 0] < 0)]), a[:, 1:2].copy()


class InputModel:
    """Actuator input model estimated inside the OE: pure delay + first-order actuator lag (one time constant per
    actuator group) applied to the logged command, then the (bench) thrust law -> exo features, averaged over each
    integration step on a fine grid (exact switch times). iota = [delay_s, log tau_g ...]."""

    def __init__(self, t, dt, tc, cmd, volt, feat_fn, groups, nsub=10):
        self.t, self.dt, self.tc, self.cmd = t, dt, np.asarray(tc, float), np.nan_to_num(np.asarray(cmd, float))
        self.volt = None if volt is None else np.asarray(volt, float)
        self.feat_fn, self.groups, self.nsub = feat_fn, np.asarray(groups, int), nsub
        self.ng = int(self.groups.max()) + 1
        self.n = 1 + self.ng
        self._cache = {}

    def init(self, delay, tau=0.05):
        return np.concatenate([[delay], np.full(self.ng, np.log(tau))])

    def __call__(self, iota):
        key = tuple(np.round(np.asarray(iota, float), 12))
        if key in self._cache:
            return self._cache[key]
        from scipy.signal import lfilter
        N, ns = len(self.t), self.nsub
        h = self.dt / ns
        tf = (self.t[:, None] + np.arange(ns)[None, :] * h).ravel() - iota[0]       # fine-interval starts
        k = np.clip(np.searchsorted(self.tc, tf, side="right") - 1, 0, len(self.tc) - 1)
        k1 = np.minimum(k + 1, len(self.tc) - 1)
        f = np.clip((tf + h - self.tc[k1]) / h, 0.0, 1.0)[:, None] * (k1 > k)[:, None]
        c = self.cmd[k] * (1 - f) + self.cmd[k1] * f          # box average: continuous in the delay
        af = np.empty_like(c)
        for j in range(c.shape[1]):
            tau = float(np.exp(np.clip(iota[1 + self.groups[j]], -12, 3)))
            al = np.exp(-h / tau)
            af[:, j], _ = lfilter([1 - al], [1, -al], c[:, j], zi=[al * c[0, j]])
        vf = None if self.volt is None else np.repeat(self.volt, ns)
        e1, e2 = self.feat_fn(af, vf)
        out = (e1.reshape(N, ns, -1).mean(1), e2.reshape(N, ns, -1).mean(1))
        if len(self._cache) > 64:
            self._cache.clear()
        self._cache[key] = out
        return out


def oe_data_logsim(log_nd, spec, rep, lag, dt=0.025, weights=None, tau0=0.05):
    """OEData from a (no-DVL) log: offset-corrected onboard streams (qualification), command through the input model
    (delay initialised at ``lag``, actuator lag estimated), pose from gt_pose (with gaps), gyro from the IMU.
    ``weights`` overrides the qualification sample weights."""
    from .qualify import corrected_log
    t0, t1 = log_nd.t_span
    t = np.arange(t0 + 2.0, t1 - 2.0, dt)
    lc = corrected_log(log_nd, rep.summary)
    c = lc["cmd"]
    a = c["u"]
    a = (a - 1500.0) / 400.0 if lc.meta["cmd_kind"] == "pwm_us" else np.nan_to_num(a)
    volt = lc.interp("battery", "voltage", t) if "battery" in lc else None
    groups = np.zeros(a.shape[1], int) if spec.kind == "thr" else np.arange(a.shape[1])
    inp = InputModel(t, dt, c.t, a, volt, lambda af, vf: exo_logsim(spec, af, vf), groups)
    iota0 = inp.init(lag, tau0)
    exo, exu = inp(iota0)
    d = _pose_part(log_nd, lc, t, exo, exu, rep, weights, dict(lag=float(lag)))
    d.inp, d.iota0 = inp, iota0
    return d


def oe_data_wrench(log, rep, tmap, lag, dt=0.025, weights=None, tau0=0.05, kin3d=True, heading="att_fused",
                   nominal_v=16.0):
    """OEData for a real log with a bench thrust map (hydroid_research.data.t200 interface) and thruster geometry in meta:
    exo = [f_X, f_Y, f_N, 1] (thrust map at the logged voltage, gain 1: scale-free), through the input model
    (delay + first-order lag per thruster group). Pose from gt_pose (position) and heading from the onboard attitude
    fused to the position frame by a robust (rolling circular median) offset (heading="att_fused"; mocap yaw has
    glitches on D2 bag 10_30) or gt yaw ("gt"). kin3d: roll/pitch from attitude, q from the gyro, z_dot from the
    position z (SG) for the full horizontal kinematics. No velocity stream is used."""
    from ..data.t200 import allocation_matrix
    from .qualify import corrected_log
    t0, t1 = log.t_span
    t = np.arange(t0 + 2.0, t1 - 2.0, dt)
    lc = corrected_log(log, rep.summary)
    c = lc["cmd"]
    a = c["u"]
    a = (a - 1500.0) / 400.0 if lc.meta["cmd_kind"] == "pwm_us" else np.nan_to_num(a)
    volt = lc.interp("battery", "voltage", t) if "battery" in lc else np.full(len(t), nominal_v)
    Bm = allocation_matrix(log.meta["thrusters"])[[0, 1, 5]]

    def feat(af, vf):
        T = tmap.thrust_n(1500.0 + 400.0 * af, vf[:, None])
        Wr = T @ Bm.T
        return np.column_stack([Wr, np.ones(len(af))]), np.zeros((len(af), 0))
    inp = InputModel(t, dt, c.t, a, volt, feat, np.zeros(a.shape[1], int))
    iota0 = inp.init(lag, tau0)
    exo, exu = inp(iota0)
    d = _pose_part(log, lc, t, exo, exu, rep, weights, dict(lag=float(lag)), heading=heading)
    d.inp, d.iota0 = inp, iota0
    if kin3d and "attitude" in lc:
        att = lc.interp("attitude", "rpy", t, angle=True)
        q = lc.interp("imu", "gyro", t)[:, 1]
        g = log["gt_pose"]
        z = np.interp(t, g.t, g["pos_ned" if "pos_ned" in g.data else "pos"][:, 2])
        zd = sg_filter(z, int(round(0.5 / dt)) | 1, 2, 1, dt)
        d.kin = np.column_stack([att[:, 0], att[:, 1], q, zd])
    return d


def _pose_part(log_nd, lc, t, exo, exu, rep, weights, meta, heading="gt"):
    g = log_nd["gt_pose"]
    pk = "pos_ned" if "pos_ned" in g.data else "pos"          # D1: mocap world is z-up; NED copy provided
    miss = gap_mask(g.t, t, 0.1)
    pos = np.column_stack([np.interp(t, g.t, g[pk][:, j]) for j in range(2)])
    yaw = np.interp(t, g.t, np.unwrap(np.asarray(g["yaw"], float)))
    pos[miss] = np.nan
    if heading == "att_fused" and "attitude" in lc:
        ya = lc.interp("attitude", "rpy", t, angle=True)[:, 2]
        yg = np.interp(t, g.t, np.asarray(g["yaw"], float))
        dlt = np.angle(np.exp(1j * (yg - ya)))
        dlt[miss] = np.nan
        win = max(int(round(30.0 / (t[1] - t[0]))), 3)
        off = np.full(len(t), np.nan)
        for i0 in range(0, len(t), win // 3):
            sl = slice(max(0, i0 - win // 2), min(len(t), i0 + win // 2))
            v = dlt[sl][np.isfinite(dlt[sl])]
            if len(v) > 10:
                ref = np.angle(np.mean(np.exp(1j * v)))
                off[i0:i0 + win // 3] = ref + np.median(np.angle(np.exp(1j * (v - ref))))
        ok = np.isfinite(off)
        off = np.interp(np.arange(len(t)), np.flatnonzero(ok), np.unwrap(off[ok])) if ok.any() else np.zeros(len(t))
        yaw = ya + off
        meta = dict(meta, heading="attitude yaw + rolling circular-median offset to the position frame")
    else:
        yaw = np.where(miss, np.nan, yaw)
    gyro = lc.interp("imu", "gyro", t)[:, 2]
    w = (rep.sample_weights(t) if weights is None else np.asarray(weights, float)) > 0
    # initial-guess velocity from the pose itself (never a velocity stream): SG derivative rotated into the body
    dt = t[1] - t[0]
    ii = np.arange(len(t))
    okp = np.isfinite(pos[:, 0])
    pf = np.column_stack([np.interp(ii, ii[okp], pos[okp, j]) for j in range(2)]) if okp.any() else np.zeros((len(t), 2))
    okh = np.isfinite(yaw)
    hf = np.interp(ii, ii[okh], yaw[okh]) if okh.any() else np.zeros(len(t))
    win = int(round(0.5 / dt)) | 1
    dp = sg_filter(pf, win, 2, 1, dt)
    c, s_ = np.cos(hf), np.sin(hf)
    gz = np.nan_to_num(gyro)
    vel0 = np.column_stack([c * dp[:, 0] + s_ * dp[:, 1], -s_ * dp[:, 0] + c * dp[:, 1], gz])
    return OEData(t, pos, yaw, gyro, exo, exu, w, vel0, meta)


# ============================================================================= segments
@dataclass
class Segs:
    i0: np.ndarray             # (S,) start index into the data grid
    L: int                     # steps per segment
    nxt: np.ndarray            # (S,) index of the chained next segment or -1
    first: np.ndarray          # (S,) bool: first in its chain


def make_segments(data, seg_s=2.0, min_cov=0.3, mask=None):
    w = data.w if mask is None else (data.w & mask)
    L = int(round(seg_s / data.dt))
    ok_meas = np.isfinite(data.pos[:, 0])
    i0s = []
    edges = np.flatnonzero(np.diff(np.concatenate([[0], w.astype(int), [0]])))
    for a, b in zip(edges[::2], edges[1::2]):
        for s in range(a, b - L + 1, L):
            if s + L >= len(w):
                break
            i0s.append(s)
    i0s = np.array(i0s, int)
    keep = np.array([ok_meas[s:s + L].mean() >= min_cov for s in i0s], bool) if len(i0s) else np.zeros(0, bool)
    i0s = i0s[keep]
    S = len(i0s)
    nxt = -np.ones(S, int)
    for k in range(S - 1):
        if i0s[k + 1] == i0s[k] + L and w[i0s[k]:i0s[k] + L + 1].all():
            nxt[k] = k + 1
    first = np.ones(S, bool)
    first[nxt[nxt >= 0]] = False
    return Segs(i0s, L, nxt, first)


# ============================================================================= batched simulation
def simulate(Cb, X0, D, exo, exu, dt, kin=None):
    """Cb (B, 3, F); X0 (B, S, 6); D (B, S, nk, 3) disturbance knots (piecewise constant, nk per segment) or
    (B, S, 3); exo (S, L, E); exu (S, L, E2). RK4 with zero-order-hold inputs. Returns trajectories (B, S, L+1, 6).
    kin (S, L, 4) optional exogenous attitude [roll, pitch, pitch rate q, world vertical velocity z_dot (down)]:
    horizontal kinematics through the full rotation (w solved from z_dot) and psi_dot = (q sin phi + r cos phi) /
    cos theta; None = planar (roll = pitch = 0)."""
    B, S = X0.shape[:2]
    L = exo.shape[1]
    E = exo.shape[2]
    if D.ndim == 3:
        D = D[:, :, None, :]
    nk = D.shape[2]
    kidx = (np.arange(L) * nk) // L
    Cs = Cb[:, :, :K]                                       # (B, 3, 13)
    Ce = Cb[:, :, K:K + E]
    Cu = Cb[:, :, K + E:]
    U = np.einsum("sle,bde->bsld", exo, Ce) + D[:, :, kidx, :]      # state-independent part (B, S, L, 3)
    has_u = exu.shape[2] > 0
    traj = np.empty((B, S, L + 1, 6))
    traj[:, :, 0] = X0
    x = X0.copy()

    if kin is not None:
        cf_, sf_, ct_, st_ = np.cos(kin[..., 0]), np.sin(kin[..., 0]), np.cos(kin[..., 1]), np.sin(kin[..., 1])

    def f(x, j):
        psi = x[..., 2]
        nu = x[..., 3:6]
        c, s = np.cos(psi), np.sin(psi)
        out = np.empty_like(x)
        if kin is None:
            out[..., 0] = c * nu[..., 0] - s * nu[..., 1]
            out[..., 1] = s * nu[..., 0] + c * nu[..., 1]
            out[..., 2] = nu[..., 2]
        else:
            cf, sf, ct, st = cf_[:, j], sf_[:, j], ct_[:, j], st_[:, j]
            u, v, r = nu[..., 0], nu[..., 1], nu[..., 2]
            w = (kin[:, j, 3] + st * u - ct * sf * v) / (ct * cf)
            out[..., 0] = c * ct * u + (c * st * sf - s * cf) * v + (c * st * cf + s * sf) * w
            out[..., 1] = s * ct * u + (s * st * sf + c * cf) * v + (s * st * cf - c * sf) * w
            out[..., 2] = (kin[:, j, 2] * sf + r * cf) / ct
        nd = np.einsum("bsk,bdk->bsd", phi_np(nu), Cs) + U[:, :, j]
        if has_u:
            uu = nu[..., 0] * np.abs(nu[..., 0])
            nd = nd + np.einsum("bse,bde->bsd", exu[None, :, j, :] * uu[..., None], Cu)
        out[..., 3:6] = nd
        return out
    with np.errstate(all="ignore"):
        for j in range(L):
            k1 = f(x, j)
            k2 = f(x + 0.5 * dt * k1, j)
            k3 = f(x + 0.5 * dt * k2, j)
            k4 = f(x + dt * k3, j)
            x = x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            x[..., 3:6] = np.clip(x[..., 3:6], -50, 50)
            traj[:, :, j + 1] = x
    return traj


# ============================================================================= the estimator
@dataclass
class Noise:
    meas: np.ndarray = field(default_factory=lambda: np.array([0.002, 0.002, 0.003, 0.005]))   # x, y, psi, gyro
    cont: np.ndarray = field(default_factory=lambda: np.array([0.005, 0.005, 0.003, 0.02, 0.02, 0.02]))
    rho: np.ndarray = field(default_factory=lambda: np.full(3, 0.5))
    sw: np.ndarray = field(default_factory=lambda: np.full(3, 0.05))       # AR(1) innovation sd (accel units)

    @property
    def sstat(self):
        return self.sw / np.sqrt(np.maximum(1 - self.rho ** 2, 1e-3))

    def as_dict(self):
        return {k: getattr(self, k).tolist() for k in ("meas", "cont", "rho", "sw")}


class Problem:
    ST = ST                                   # measured state indices (subclasses may change them, e.g. est.oe_ss)

    def __init__(self, data: OEData, o: OESpec, segs: Segs, noise: Noise, meas_every=2, nk=4, est_input=True):
        self.d, self.o, self.sg, self.nz = data, o, segs, noise
        self.pm = ParamMap(o)
        S, L = len(segs.i0), segs.L
        self.S, self.L, self.nk = S, L, nk
        idx = segs.i0[:, None] + np.arange(L + 1)[None, :]
        self.idx = idx
        self.nio = data.inp.n if (est_input and data.inp is not None) else 0
        self._io = np.zeros(0)
        self.freeze = False
        self.exo = data.exo[idx[:, :L]]
        self.exu = data.exo_uu[idx[:, :L]]
        self.kin = None if data.kin is None else data.kin[idx[:, :L]]
        self.J = np.arange(0, L, meas_every)
        mi = idx[:, self.J]
        Y = np.stack([data.pos[mi, 0], data.pos[mi, 1], data.psi[mi], data.gyro[mi]], -1)   # (S, nJ, 4)
        self.M = np.isfinite(Y)
        self.Y = np.nan_to_num(Y)
        self.pairs = np.array([(k, segs.nxt[k]) for k in range(S) if segs.nxt[k] >= 0], int).reshape(-1, 2)
        # disturbance knot chain (flat knot index = k * nk + m)
        kp = [(k * nk + m, k * nk + m + 1) for k in range(S) for m in range(nk - 1)]
        kp += [(k * nk + nk - 1, k2 * nk) for k, k2 in self.pairs]
        self.kpairs = np.array(kp, int).reshape(-1, 2)
        self.kfirst = np.flatnonzero(segs.first) * nk
        self.Pt = self.pm.n + self.nio + 1            # + input model + gyro bias
        self.prior = None                             # optional Gaussian prior on phi: (mu (p,), U (q, p)), U^T U = P0
        self._th = None
        self.oD = self.Pt + 6 * S
        self.n = self.oD + 3 * nk * S

    # --- vector layout
    def split(self, x):
        S = self.S
        th = x[:self.Pt - 1]                          # [phi params | input params]
        b = x[self.Pt - 1]
        X0 = x[self.Pt:self.oD].reshape(S, 6)
        D = x[self.oD:].reshape(S, self.nk, 3)
        return th, b, X0, D

    def init_x(self, phi0):
        d, sg = self.d, self.sg
        th = self.pm.theta(phi0)
        if self.nio:
            th = np.concatenate([th, self.d.iota0])
        X0 = np.zeros((self.S, 6))
        tt = np.arange(len(d.t))
        okp = np.isfinite(d.pos[:, 0])
        for j in range(2):
            X0[:, j] = np.interp(sg.i0, tt[okp], d.pos[okp, j])
        okh = np.isfinite(d.psi)
        X0[:, 2] = np.interp(sg.i0, tt[okh], d.psi[okh])
        X0[:, 3:5] = d.vel0[sg.i0, :2]
        okg = np.isfinite(d.gyro)
        X0[:, 5] = np.interp(sg.i0, tt[okg], d.gyro[okg])
        return np.concatenate([th, [0.0], X0.ravel(), np.zeros(3 * self.nk * self.S)])

    def seg_exo(self, io):
        if not self.nio:
            return self.exo, self.exu
        e1, e2 = self.d.inp(io)
        L = self.L
        return e1[self.idx[:, :L]], e2[self.idx[:, :L]]

    def _traj(self, ths, X0s, Ds):
        npm = self.pm.n
        Cb = np.stack([self.pm.C(self.pm.phi(t[:npm])) for t in ths])
        ex, eu = self.seg_exo(ths[0][npm:])
        return simulate(Cb, X0s, Ds, ex, eu, self.d.dt, self.kin)

    def _resid_from(self, tr, b, X0, D):
        nz = self.nz
        pred = tr[:, self.J][:, :, self.ST]                                  # (S, nJ, 4)
        pred[..., 3] += b
        rm = (pred - self.Y) / nz.meas * self.M
        if len(self.pairs):
            k, k2 = self.pairs[:, 0], self.pairs[:, 1]
            rc = (tr[k, -1] - X0[k2]) / nz.cont
        else:
            rc = np.zeros((0, 6))
        Df = D.reshape(-1, 3)
        rp = (Df[self.kpairs[:, 1]] - nz.rho * Df[self.kpairs[:, 0]]) / nz.sw
        rf = Df[self.kfirst] / nz.sstat
        return np.concatenate([rm.ravel(), rc.ravel(), rp.ravel(), rf.ravel(), self._tau_prior(self._io),
                               self._phi_prior()])

    def _phi_prior(self):
        """MAP prior rows U (phi(theta) - mu) (est.core; empty without a prior or with frozen parameters)."""
        if self.prior is None or self.freeze or self._th is None:
            return np.zeros(0)
        mu, U = self.prior
        return U @ (self.pm.phi(self._th) - mu)

    TAU_PRIOR = (np.log(0.05), 2.0)          # weak prior on log actuator time constant (keeps it finite)

    def _tau_prior(self, io):
        if not self.nio:
            return np.zeros(0)
        return (np.asarray(io[1:]) - self.TAU_PRIOR[0]) / self.TAU_PRIOR[1]

    def resid(self, x):
        th, b, X0, D = self.split(x)
        self._io = th[self.pm.n:]
        self._th = th[:self.pm.n]
        tr = self._traj([th], X0[None], D[None])[0]
        return self._resid_from(tr, b, X0, D)

    def jac(self, x, h=1e-6):
        """Residual and sparse Jacobian at x from one batched simulation."""
        th, b, X0, D = self.split(x)
        S, nJ, nk = self.S, len(self.J), self.nk
        npar = len(th)
        npm = self.pm.n
        ths, X0s, Ds, hs = [th], [X0], [D], []
        nth = 0 if self.freeze else npm
        for i in range(nth):
            e = th.copy(); hi = h * (1 + abs(th[i])); e[i] += hi
            ths.append(e); X0s.append(X0); Ds.append(D); hs.append(hi)
        for q in range(6):
            Xq = X0.copy(); Xq[:, q] += h
            ths.append(th); X0s.append(Xq); Ds.append(D)
        for m in range(nk):
            for q in range(3):
                Dq = D.copy(); Dq[:, m, q] += h
                ths.append(th); X0s.append(X0); Ds.append(Dq)
        tr = self._traj(ths, np.stack(X0s), np.stack(Ds))
        base = tr[0]
        self._io = th[npm:]
        self._th = th[:npm]
        r = self._resid_from(base, b, X0, D)
        dth = (tr[1:1 + nth] - base) / np.array(hs)[:, None, None, None]          # (npm, S, L+1, 6)
        dX = (tr[1 + nth:7 + nth] - base) / h                                     # (6, S, L+1, 6)
        dD = (tr[7 + nth:] - base) / h                                            # (nk*3, S, L+1, 6)
        if self.freeze:                                                           # states / disturbances only
            dth = np.zeros((npar,) + base.shape)
        elif self.nio:                                                            # input model: separate sims
            C0 = self.pm.C(self.pm.phi(th[:npm]))[None]
            dio = []
            for i in range(self.nio):
                e = th.copy(); hi = 1e-3 if i == 0 else 1e-2; e[npm + i] += hi
                ex, eu = self.seg_exo(e[npm:])
                dio.append((simulate(C0, X0[None], D[None], ex, eu, self.d.dt, self.kin)[0] - base) / hi)
            dth = np.concatenate([dth, np.stack(dio)], 0)
        nz = self.nz
        rows, cols, vals = [], [], []
        Mf = self.M / nz.meas                                                     # (S, nJ, 4)
        ridx = np.arange(S * nJ * 4).reshape(S, nJ, 4)
        for i in range(npar):
            v = dth[i][:, self.J][:, :, self.ST] * Mf
            rows.append(ridx.ravel()); cols.append(np.full(ridx.size, i)); vals.append(v.ravel())
        rows.append(ridx[..., 3].ravel()); cols.append(np.full(S * nJ, npar)); vals.append(Mf[..., 3].ravel())
        segk = np.repeat(np.arange(S), nJ * 4).reshape(S, nJ, 4)
        for q in range(6):
            v = dX[q][:, self.J][:, :, self.ST] * Mf
            rows.append(ridx.ravel()); cols.append((self.Pt + 6 * segk + q).ravel()); vals.append(v.ravel())
        for g in range(3 * nk):
            m, q = divmod(g, 3)
            v = dD[g][:, self.J][:, :, self.ST] * Mf
            rows.append(ridx.ravel()); cols.append((self.oD + 3 * (nk * segk + m) + q).ravel()); vals.append(v.ravel())
        r0 = S * nJ * 4
        npair = len(self.pairs)
        if npair:
            k, k2 = self.pairs[:, 0], self.pairs[:, 1]
            cidx = r0 + np.arange(npair * 6).reshape(npair, 6)
            for i in range(npar):
                rows.append(cidx.ravel()); cols.append(np.full(cidx.size, i)); vals.append((dth[i][k, -1] / nz.cont).ravel())
            for q in range(6):
                rows.append(cidx.ravel()); cols.append(np.repeat(self.Pt + 6 * k + q, 6))
                vals.append((dX[q][k, -1] / nz.cont).ravel())
            for g in range(3 * nk):
                m, q = divmod(g, 3)
                rows.append(cidx.ravel()); cols.append(np.repeat(self.oD + 3 * (nk * k + m) + q, 6))
                vals.append((dD[g][k, -1] / nz.cont).ravel())
            rows.append(cidx.ravel()); cols.append((self.Pt + 6 * k2[:, None] + np.arange(6)[None]).ravel())
            vals.append(np.tile(-1.0 / nz.cont, npair))
        r1 = r0 + 6 * npair
        nkp = len(self.kpairs)
        pidx = r1 + np.arange(nkp * 3).reshape(nkp, 3)
        a, c = self.kpairs[:, 0], self.kpairs[:, 1]
        rows.append(pidx.ravel()); cols.append((self.oD + 3 * c[:, None] + np.arange(3)[None]).ravel())
        vals.append(np.tile(1.0 / nz.sw, nkp))
        rows.append(pidx.ravel()); cols.append((self.oD + 3 * a[:, None] + np.arange(3)[None]).ravel())
        vals.append(np.tile(-nz.rho / nz.sw, nkp))
        r2 = r1 + 3 * nkp
        fk = self.kfirst
        fidx = r2 + np.arange(len(fk) * 3).reshape(-1, 3)
        rows.append(fidx.ravel()); cols.append((self.oD + 3 * fk[:, None] + np.arange(3)[None]).ravel())
        vals.append(np.tile(1.0 / nz.sstat, len(fk)))
        if self.nio > 1:
            r3 = r2 + 3 * len(fk)
            rows.append(r3 + np.arange(self.nio - 1)); cols.append(npm + 1 + np.arange(self.nio - 1))
            vals.append(np.full(self.nio - 1, 1.0 / self.TAU_PRIOR[1]))
        if self.prior is not None and not self.freeze:
            r4 = r2 + 3 * len(fk) + (self.nio - 1 if self.nio else 0)
            Gp = self.prior[1] @ self.pm.jac(th[:npm])                           # (q, npm)
            ii, jj = np.nonzero(np.ones_like(Gp, bool))
            rows.append(r4 + ii); cols.append(jj); vals.append(Gp[ii, jj])
        rr = np.concatenate(rows); cc = np.concatenate(cols); vv = np.concatenate(vals)
        nzm = vv != 0
        Jm = sp.csr_matrix((vv[nzm], (rr[nzm], cc[nzm])), shape=(len(r), self.n))
        return r, Jm


def _band_perm(prob):
    """Variable order for a banded-plus-border factorisation: per segment [X0_k, D_k], then the parameters."""
    S, nk, Pt = prob.S, prob.nk, prob.Pt
    seg = [np.concatenate([Pt + 6 * k + np.arange(6), prob.oD + 3 * nk * k + np.arange(3 * nk)]) for k in range(S)]
    return np.concatenate(seg + [np.arange(Pt)]).astype(int)


class _Solver:
    """Sparse LU of a symmetric matrix in the band-plus-border order (natural column order: fill stays in the band
    and the dense parameter border)."""

    def __init__(self, A, perm):
        self.perm = perm
        Ap = A[perm][:, perm].tocsc()
        self.lu = splu(Ap, permc_spec="NATURAL", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))

    def solve(self, b):
        out = np.empty_like(b)
        out[self.perm] = self.lu.solve(b[self.perm])
        return out


def _lm(prob, x, maxit=40, tol=1e-7, lam=1e-3, verbose=False):
    r, J = prob.jac(x)
    cost = float(r @ r)
    hist = [cost]
    it = 0
    perm = _band_perm(prob)
    for it in range(maxit):
        A = (J.T @ J).tocsc()
        g = J.T @ r
        dA = A.diagonal()
        acc = False
        for _ in range(12):
            Mm = A + sp.diags(lam * (dA + 1e-9))
            try:
                dx = _Solver(Mm.tocsr(), perm).solve(-g)
            except RuntimeError:
                lam *= 10
                continue
            xn = x + dx
            rn = prob.resid(xn)
            cn = float(rn @ rn)
            if np.isfinite(cn) and cn < cost:
                acc = True
                break
            lam *= 6
        if not acc:
            break
        rel = (cost - cn) / max(cost, 1e-30)
        x, cost = xn, cn
        lam = max(lam / 4, 1e-9)
        hist.append(cost)
        if verbose:
            print(f"  it {it} cost {cost:.4g} lam {lam:.1e}", flush=True)
        r, J = prob.jac(x)
        if rel < tol:
            break
    return x, r, J, cost, it + 1, hist


def _update_noise(prob, x, r, nom):
    """EM-like re-estimation of measurement, continuity and AR(1) disturbance noise from the current solution."""
    nz = prob.nz
    S, nJ = prob.S, len(prob.J)
    rm = r[:S * nJ * 4].reshape(S, nJ, 4) * nz.meas
    meas = np.array([np.sqrt(np.sum(rm[..., c] ** 2 * prob.M[..., c]) / max(prob.M[..., c].sum(), 1)) for c in range(4)])
    meas = np.maximum(meas, 0.5 * nom.meas)
    npair = len(prob.pairs)
    th, b, X0, D = prob.split(x)
    cont = nz.cont
    if npair > 5:
        rc = r[S * nJ * 4:S * nJ * 4 + 6 * npair].reshape(npair, 6) * nz.cont
        cont = np.maximum(np.sqrt(np.mean(rc ** 2, 0)), np.array([5e-4, 5e-4, 5e-4, 1e-3, 1e-3, 1e-3]))
    Df = D.reshape(-1, 3)
    a, c = Df[prob.kpairs[:, 0]], Df[prob.kpairs[:, 1]]
    rho = np.clip(np.sum(a * c, 0) / np.maximum(np.sum(a * a, 0), 1e-12), 0.0, 0.98)
    sw = np.maximum(np.sqrt(np.mean((c - rho * a) ** 2, 0)), 1e-4)
    return Noise(meas, cont, rho, sw)


def fit_oe(data, o, phi0, seg_s=1.0, noise=None, n_pass=2, maxit=40, meas_every=4, mask=None, verbose=False,
           nk=4, est_input=True, iota0=None, delay_starts=(-0.05, -0.025, 0.0), start_iters=6, warm=None,
           prior=None, problem_cls=None):
    """Fit the OE / disturbance-state model. phi0: initial C coordinates (e.g. an equation-error fit; projected onto
    the constraints). Returns dict(phi, cov (FIM, C coords), theta, cov_theta, noise, x, prob, ...).
    ``prior`` (est.core): (mu, U) Gaussian prior on the C coordinates, U^T U = prior precision -> MAP.
    ``problem_cls``: Problem subclass (est.core weighted bootstrap); default Problem."""
    t0 = time.time()
    segs = make_segments(data, seg_s, mask=mask)
    if len(segs.i0) < 5:
        raise ValueError("too few segments for OE")
    nom = noise or Noise()
    nz = Noise(nom.meas.copy(), nom.cont.copy(), nom.rho.copy(), nom.sw.copy())
    prob = (problem_cls or Problem)(data, o, segs, nz, meas_every, nk, est_input)
    if prior is not None:
        prob.prior = (np.asarray(prior[0], float), np.atleast_2d(np.asarray(prior[1], float)))
    if iota0 is not None and prob.nio:
        data.iota0 = np.asarray(iota0, float)
    x = prob.init_x(phi0)
    if warm is not None and warm["X0"].shape == (prob.S, 6) and warm["D"].shape == (prob.S, prob.nk, 3):
        # warm start (e.g. a richer structure class from the identifier-class solution on the same segments)
        x[prob.Pt - 1] = warm["bias"]
        x[prob.Pt:prob.oD] = warm["X0"].ravel()
        x[prob.oD:] = warm["D"].ravel()
    hist_all, iters = [], 0
    if prob.nio and delay_starts:
        # the delay is a non-convex direction (local minima ~ one actuator lag apart): short multi-start
        npm = prob.pm.n
        best = None
        for ds in delay_starts:
            xs = x.copy()
            xs[npm] = max(x[npm] + ds, 0.0)
            xs, r, J, cost, it, hist = _lm(prob, xs, maxit=start_iters)
            iters += it
            if best is None or cost < best[1]:
                best = (xs, cost)
        x = best[0]
    for ps in range(n_pass):
        x, r, J, cost, it, hist = _lm(prob, x, maxit=maxit, verbose=verbose)
        iters += it
        hist_all.append(hist)
        if ps < n_pass - 1:
            prob.nz = _update_noise(prob, x, r, nom)
    th, b, X0, D = prob.split(x)
    m, n = len(r), prob.n
    s2 = float(r @ r) / max(m - n, 1)
    A = (J.T @ J).tocsc()
    Pt = prob.Pt
    try:
        lu = _Solver((A + sp.diags(1e-12 * (A.diagonal() + 1e-12))).tocsr(), _band_perm(prob))
        E = np.zeros((n, Pt))
        E[np.arange(Pt), np.arange(Pt)] = 1.0
        Z = lu.solve(E)
        cov_t = s2 * Z[:Pt]
    except RuntimeError:
        cov_t = np.full((Pt, Pt), np.nan)
    cov_t = 0.5 * (cov_t + cov_t.T)
    npm = prob.pm.n
    G = prob.pm.jac(th[:npm])
    phi = prob.pm.phi(th[:npm])
    cov = G @ cov_t[:npm, :npm] @ G.T
    iota = th[npm:]
    inp = {}
    if prob.nio:
        sd = np.sqrt(np.maximum(np.diag(cov_t)[npm:npm + prob.nio], 0))
        inp = dict(delay_s=float(iota[0]), delay_sd=float(sd[0]), tau_s=np.exp(iota[1:]).tolist(), iota=iota.tolist())
    return dict(phi=phi, cov=cov, theta=th, cov_theta=cov_t, input=inp, bias=float(b), X0=X0, D=D, noise=prob.nz, s2=s2,
                cost=float(r @ r), m=m, n=n, iters=iters, hist=hist_all, wall_s=time.time() - t0, segs=segs,
                prob=prob, x=x, r=r, names=o.flat_names, label=o.label)


# ============================================================================= convenience: residuals per channel
def segment_residuals(res):
    """Raw (unnormalised) measurement residuals (S, nJ, 4) and continuity defects (npair, 6) of a fit."""
    prob = res["prob"]
    r = res["r"]
    S, nJ = prob.S, len(prob.J)
    rm = r[:S * nJ * 4].reshape(S, nJ, 4) * prob.nz.meas
    npair = len(prob.pairs)
    rc = r[S * nJ * 4:S * nJ * 4 + 6 * npair].reshape(npair, 6) * prob.nz.cont
    return rm, prob.M, rc


def project_to_spec(phi_src, src_names, o: OESpec):
    """Map a coordinate vector (names 'row:feat') onto an OESpec's coordinates (missing -> 0)."""
    m = dict(zip(src_names, phi_src))
    return np.array([m.get(n, 0.0) for n in o.flat_names])


def smooth_frozen(res, data, mask=None, noise=None, maxit=25):
    """Held-out evaluation of a fitted model: the same OE problem on new data (or another split, ``mask``) with the
    parameters and input model FROZEN at the fit; only states, disturbance knots and gyro bias are estimated (a
    smoother). Returns dict(cost, per_segment cost, X0, D, traj velocities, prob). ``noise`` defaults to the fit's
    noise model. Deployable: uses only measured position / heading / gyro."""
    o = res["prob"].o
    nz = noise or res["prob"].nz
    segs = make_segments(data, res["prob"].L * data.dt, mask=mask)
    if len(segs.i0) < 2:
        return None
    prob = Problem(data, o, segs, Noise(nz.meas.copy(), nz.cont.copy(), nz.rho.copy(), nz.sw.copy()),
                   len(res["prob"].J) and int(res["prob"].J[1] - res["prob"].J[0]), res["prob"].nk,
                   est_input=res["prob"].nio > 0)
    prob.freeze = True
    prob.TAU_PRIOR = (0.0, 1e9)
    if prob.nio:
        data.iota0 = np.asarray(res["theta"][res["prob"].pm.n:], float)
    x = prob.init_x(res["phi"])
    npm = prob.pm.n
    x[:npm + prob.nio] = res["theta"]
    x, r, J, cost, it, hist = _lm(prob, x, maxit=maxit)
    th, b, X0, D = prob.split(x)
    tr = prob._traj([th], X0[None], D[None])[0]
    seg_cost = segment_costs(prob, r)
    return dict(cost=float(cost), seg_cost=seg_cost, X0=X0, D=D, traj=tr, prob=prob, x=x, r=r, iters=it)


def segment_costs(prob, r):
    """Split the penalised cost r.r into per-segment contributions (measurements, outgoing continuity, knot priors)."""
    S, nJ, nk = prob.S, len(prob.J), prob.nk
    c = np.zeros(S)
    n0 = S * nJ * 4
    c += (r[:n0].reshape(S, nJ * 4) ** 2).sum(1)
    npair = len(prob.pairs)
    rc = r[n0:n0 + 6 * npair].reshape(npair, 6)
    np.add.at(c, prob.pairs[:, 0], (rc ** 2).sum(1))
    n1 = n0 + 6 * npair
    nkp = len(prob.kpairs)
    rp = r[n1:n1 + 3 * nkp].reshape(nkp, 3)
    np.add.at(c, prob.kpairs[:, 1] // nk, (rp ** 2).sum(1))
    n2 = n1 + 3 * nkp
    nf = len(prob.kfirst)
    rf = r[n2:n2 + 3 * nf].reshape(nf, 3)
    np.add.at(c, prob.kfirst // nk, (rf ** 2).sum(1))
    return c
