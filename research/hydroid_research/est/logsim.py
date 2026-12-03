"""Mission-profile log generator on the planar truth (log pathway, MVE-Q5 / H4).

``simulate(v, profile, richness, seed, defects=...)`` runs a planar vehicle (hydroid_research.planar: bluerov2_heavy,
catamaran, torpedo; optionally a perturbed truth) through a mission profile and returns (VehicleLog, truth).

Truth integration: numpy twin of planar.rk4_lag (RK4, first-order actuator lag solved exactly inside the step, pure
command delay), dt = 0.02 s, control at 10 Hz (tasks.DT_C). Checked against planar.rk4_lag in tests/test_est.py.
Truth-side physics the identifier class does not know: unmasked coupling terms (planar truth), the T200-like
deadband and battery-voltage dependence of thrust, a body-frame disturbance (OU, 2 s correlation, sd 3 % of the summed
forward thrust by default), optional unmeasured tether.

Profiles (all logged with a "pilot" stream: joystick axes for manual, planner setpoints for autopilot runs):
  transit     LOS waypoint following at cruise speed with heading hold                 closed loop (autopilot)
  station     position + heading hold under disturbance                                closed loop
  lawnmower   survey legs + turns, speed per leg                                       closed loop
  manual      human driver model -> sticks -> static mixer (open loop at command level);
              skill = novice / intermediate / expert (reaction delay, gain, noise, smoothness);
              a share of time (20 s blocks) in assisted mode: yaw stick = heading-rate command, heading held by
              the autopilot (closed loop on yaw; the pilot stream still shows the stick)
  scripted    state-independent stick steps (classical open-loop excitation block)        open loop
Richness low / med / high scales setpoint variety, speed range and turn rate (and for manual the target spread).

Defects are drawn at the rates and magnitudes measured on D1/D2 (T4-DATA, EST-QUAL); see DEFECT_MODEL.
"""
from __future__ import annotations

import numpy as np

from ..data.schema import Stream, VehicleLog

DT = 0.02
SUB = 5
DT_C = DT * SUB
V_NOM = 16.0
GAMMA_V = 0.75            # thrust ~ (V / V_NOM)^GAMMA_V  (T200 public data: 0.86x at 13.3/16.3 V)
DEADBAND = {"rov": 0.07, "cat": 0.07, "torpedo": 0.0}   # T200 28 us of 400 us

# measured on D1/D2 (T4-DATA quality_report.csv, EST-QUAL real_qualification.csv)
DEFECT_MODEL = {
    "offset": dict(p=0.7, lo=-0.32, hi=0.58, note="D1 per-run onboard-vs-mocap offsets -0.32..+0.58 s; D2 ~0"),
    "bias": dict(p=1.0, lo=0.0015, hi=0.07, note="gyro z bias: D2 <= 0.0024, D1 0.014-0.069 rad/s"),
    "sag": dict(drain=(0.014, 0.15), sag=(0.6, 1.1), note="V/min drain; V per 100 N sag (all logs)"),
    "nan": dict(p=0.5, stop=True, disarm_frac=(0.08, 0.18), note="D2: NaN 5-28 %, all-NaN rows 8.6-18.5 %"),
    "tether": dict(p=0.3, only="rov", note="D1 limited cable: 52-82 N pulls; unmeasured here"),
    "gt_gaps": dict(n=(1, 6), dur=(0.5, 6.0), note="mocap gaps up to 6.5 s, coverage 59-97 %"),
}


# ----------------------------------------------------------------------------- truth dynamics (numpy twin)
def phi_np(nu):
    u, v, r = nu[..., 0], nu[..., 1], nu[..., 2]
    return np.stack([u, v, r, u * np.abs(u), v * np.abs(v), r * np.abs(r), v * r, u * r, u * v, r * r,
                     np.abs(v) * r, np.abs(r) * v, u * u], axis=-1)


def thrust_shape(a, db):
    """Deadband + quadratic law on the normalised actuator state: s = a_db |a_db|, a_db = sign(a)(|a|-db)+/(1-db)."""
    adb = np.sign(a) * np.maximum(np.abs(a) - db, 0.0) / (1.0 - db) if db > 0 else a
    return adb * np.abs(adb)


def tau_act(v, p, nu, a, volt, db):
    vs = (volt / V_NOM) ** GAMMA_V
    if v.kind == "thr":
        s = thrust_shape(a, db)
        k = np.where(a >= 0, p["kf"], p["kr"])
        return p["B"] @ (k * s) * vs
    s0 = thrust_shape(a[:1], db)[0]
    prop = s0 * (p["kf"][0] if a[0] >= 0 else p["kr"][0]) * vs
    u = nu[0]
    return np.array([prop, 0.0, 0.0]) + p["Gd"] * (u * abs(u)) * a[1]


def _deriv(v, p, Minv, x, a, volt, db, ext):
    psi, nu = x[2], x[3:6]
    c, s = np.cos(psi), np.sin(psi)
    eta_dot = np.array([c * nu[0] - s * nu[1], s * nu[0] + c * nu[1], nu[2]])
    rhs = p["Theta"] @ phi_np(nu) + tau_act(v, p, nu, a, volt, db) + ext
    return np.concatenate([eta_dot, Minv @ rhs])


def rk4_lag_np(v, p, Minv, x, a, c, dt, volt=V_NOM, db=0.0, ext=np.zeros(3)):
    lag = np.asarray(p["lag"], float)
    a = np.where(lag > 0, a, c)
    a_half = c + (a - c) * np.exp(-0.5 * dt / np.maximum(lag, 1e-9))
    a_full = c + (a - c) * np.exp(-dt / np.maximum(lag, 1e-9))
    k1 = _deriv(v, p, Minv, x, a, volt, db, ext)
    k2 = _deriv(v, p, Minv, x + 0.5 * dt * k1, a_half, volt, db, ext)
    k3 = _deriv(v, p, Minv, x + 0.5 * dt * k2, a_half, volt, db, ext)
    k4 = _deriv(v, p, Minv, x + dt * k3, a_full, volt, db, ext)
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4), a_full


# ----------------------------------------------------------------------------- controllers (vehicle autopilot)
def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Autopilot:
    """Velocity/heading autopilot using the nominal card model (what the vehicle's own firmware would have)."""

    def __init__(self, v, omega=None):
        self.v = v
        p = v.params
        self.M = np.diag(p["M"]).copy()
        self.w = omega or {"rov": 0.8, "cat": 0.5, "torpedo": 0.6}.get(v.name, 0.6)
        self.Dl = -np.array([p["Theta"][0, 0], p["Theta"][1, 1], p["Theta"][2, 2]])
        self.Dq = -np.array([p["Theta"][0, 3], p["Theta"][1, 4], p["Theta"][2, 5]])
        if v.kind == "thr":
            self.Bp = np.linalg.pinv(p["B"])
        self.I = np.zeros(3)

    def heading_tau(self, x, psi_ref):
        return self.M[2] * (self.w ** 2 * _wrap(psi_ref - x[2]) - 2 * 0.9 * self.w * x[5])

    def __call__(self, x, ref):
        """ref = (u_ref, v_ref, psi_ref). Returns normalised commands."""
        v, p = self.v, self.v.params
        nu, psi = x[3:6], x[2]
        e = np.array([ref[0] - nu[0], ref[1] - nu[1], _wrap(ref[2] - psi)])
        self.I = np.clip(self.I + e * DT_C, -2, 2)
        ff = self.Dl * np.array([ref[0], ref[1], 0]) + self.Dq * np.array([ref[0] * abs(ref[0]), ref[1] * abs(ref[1]), 0])
        tau = np.array([self.M[0] * (1.5 * self.w * e[0] + 0.3 * self.w * self.I[0]) + ff[0],
                        self.M[1] * (1.5 * self.w * e[1] + 0.3 * self.w * self.I[1]) + ff[1],
                        self.M[2] * (self.w ** 2 * e[2] - 2 * 0.9 * self.w * nu[2]) + 0.0])
        if v.kind == "thr":
            f = self.Bp @ tau
            k = np.where(f >= 0, p["kf"], p["kr"])
            return np.clip(np.sign(f) * np.sqrt(np.abs(f) / k), -1, 1)
        u = max(abs(nu[0]), 0.3)
        k0 = p["kf"][0] if tau[0] >= 0 else p["kr"][0]
        prop = np.sign(tau[0]) * np.sqrt(abs(tau[0]) / k0)
        delta = tau[2] / (p["Gd"][2] * u * u)
        return np.clip(np.array([prop, delta]), self.v.cmd_lo, self.v.cmd_hi)


def allocate(v, tau):
    """Nominal-card allocation of a body force/moment (X, Y, N) to normalised commands."""
    p = v.params
    if v.kind == "thr":
        f = np.linalg.pinv(p["B"]) @ tau
        k = np.where(f >= 0, p["kf"], p["kr"])
        return np.clip(np.sign(f) * np.sqrt(np.abs(f) / k), -1, 1)
    raise ValueError("fin vehicles allocate in Autopilot/mixer")


def stick_tau(v, sticks):
    """Static manual mixer, force form: sticks (forward, lateral, yaw) in [-1, 1] -> body tau (no feedback)."""
    p = v.params
    tmax = np.abs(p["B"]) @ p["kf"]
    return sticks * tmax * 0.6


def mixer(v, sticks):
    """Static manual mixer: sticks -> normalised commands."""
    if v.kind == "thr":
        return allocate(v, stick_tau(v, sticks))
    return np.clip(np.array([sticks[0], 0.35 * sticks[2]]), v.cmd_lo, v.cmd_hi)


SKILL = {"novice": dict(delay=0.5, gain=3.0, noise=0.25, smooth=0.0),
         "intermediate": dict(delay=0.3, gain=1.8, noise=0.10, smooth=0.5),
         "expert": dict(delay=0.15, gain=1.2, noise=0.03, smooth=0.8)}


# ----------------------------------------------------------------------------- profiles -> reference generator
def _ref_fn(v, profile, richness, rng, T):
    U = v.speeds["pool"]
    rich = {"low": 0.3, "med": 0.6, "high": 1.0}[richness]
    nseg = int(T / {"low": 30, "med": 15, "high": 8}[richness]) + 2
    t_seg = np.cumsum(rng.uniform(0.6, 1.4, nseg) * T / nseg)
    if profile == "transit":
        speeds = U * (1 + rich * rng.uniform(-0.6, 0.6, nseg))
        heads = np.cumsum(rng.uniform(-1, 1, nseg) * rich * 0.8)
        return lambda t, x: (speeds[min(np.searchsorted(t_seg, t), nseg - 1)], 0.0, heads[min(np.searchsorted(t_seg, t), nseg - 1)])
    if profile == "lawnmower":
        speeds = U * (1 + rich * rng.uniform(-0.5, 0.5, nseg))
        leg = {"low": 25, "med": 15, "high": 10}[richness]
        def f(t, x):
            k = int(t // leg)
            heading = 0.0 if k % 2 == 0 else np.pi
            in_turn = (t % leg) > leg - 4
            return (speeds[min(k, nseg - 1)] * (0.6 if in_turn else 1.0), 0.0, heading)
        return f
    if profile == "station":
        tgt = np.cumsum(rng.uniform(-1, 1, (nseg, 3)) * np.array([1.0, 1.0, 0.6]) * rich, axis=0)
        def f(t, x):
            g = tgt[min(np.searchsorted(t_seg, t), nseg - 1)]
            ex, ey = g[0] - x[0], g[1] - x[1]
            c, s = np.cos(x[2]), np.sin(x[2])
            ub, vb = 0.5 * (c * ex + s * ey), 0.5 * (-s * ex + c * ey)
            lim = 0.6 * U
            return (np.clip(ub, -lim, lim), np.clip(vb, -lim, lim) if v.kind == "thr" else 0.0, g[2])
        return f
    raise ValueError(profile)


def _manual_targets(v, richness, rng, T):
    U = v.speeds["pool"]
    rich = {"low": 0.3, "med": 0.6, "high": 1.0}[richness]
    nseg = int(T / {"low": 20, "med": 10, "high": 5}[richness]) + 2
    t_seg = np.cumsum(rng.uniform(0.5, 1.5, nseg) * T / nseg)
    us = U * rng.uniform(-0.3 * rich, 1.0 + 0.5 * rich, nseg)
    rs = rng.uniform(-1, 1, nseg) * 0.5 * rich * (1.0 if v.kind == "thr" else 0.3)
    vs = rng.uniform(-1, 1, nseg) * 0.3 * U * rich if v.kind == "thr" else np.zeros(nseg)
    return lambda t: (us[min(np.searchsorted(t_seg, t), nseg - 1)], vs[min(np.searchsorted(t_seg, t), nseg - 1)], rs[min(np.searchsorted(t_seg, t), nseg - 1)])


# ----------------------------------------------------------------------------- main generator
def draw_defects(v, rng, enable=True):
    if not enable:
        return dict(offset=0.0, bias=0.0, drain=0.0, sag=0.0, nan=False, tether=False, gt_gaps=0)
    D = DEFECT_MODEL
    return dict(offset=float(rng.uniform(D["offset"]["lo"], D["offset"]["hi"])) if rng.random() < D["offset"]["p"] else 0.0,
                bias=float(rng.choice([-1, 1]) * np.exp(rng.uniform(np.log(D["bias"]["lo"]), np.log(D["bias"]["hi"])))),
                drain=float(rng.uniform(*D["sag"]["drain"])), sag=float(rng.uniform(*D["sag"]["sag"])),
                nan=bool(rng.random() < D["nan"]["p"]),
                tether=bool(v.name == "rov" and rng.random() < D["tether"]["p"]),
                gt_gaps=int(rng.integers(*D["gt_gaps"]["n"])))


def simulate(v, profile="manual", richness="med", seed=0, T=600.0, skill="intermediate", defects=True,
             closed_share=None, truth_params=None, disturbance=0.03, truth=None, deadband=None):
    """Returns (VehicleLog, truth). ``defects``: True (draw from DEFECT_MODEL), False, or a dict like draw_defects.
    ``closed_share`` (manual only): fraction of time with assisted heading hold (default U(0.2, 0.6)).
    ``truth`` (EST-CORE): a hydroid_research.truth Truth object (e.g. factory("F1b", v)) whose step_np replaces the planar
    integrator (its own thrust law: no deadband / voltage law; hidden states carried); ``deadband`` overrides the
    family deadband of the planar integrator."""
    rng = np.random.default_rng(seed)
    p = {k: np.array(val, dtype=float, copy=True) for k, val in (truth_params or v.params).items()}
    Minv = np.linalg.inv(p["M"])
    n = v.n_act
    db = DEADBAND.get(v.name, 0.07) if deadband is None else float(deadband)
    if truth is not None:
        db = 0.0
    dfx = defects if isinstance(defects, dict) else draw_defects(v, rng, bool(defects))
    nC = int(T / DT_C)
    delay_sub = int(round(v.delay_s / DT))
    ap = Autopilot(v)
    if profile == "scripted":                                       # open-loop excitation, state-independent
        nseg = int(T / {"low": 8, "med": 4, "high": 2}[richness]) + 2
        steps = rng.uniform(-1, 1, (nseg, 3)) * {"low": 0.4, "med": 0.7, "high": 1.0}[richness]
        if v.kind != "thr":
            steps[:, 0] = np.abs(steps[:, 0])
    if profile == "manual":
        tgt = _manual_targets(v, richness, rng, T)
        sk = SKILL[skill]
        cs = rng.uniform(0.2, 0.6) if closed_share is None else closed_share
        hold_blocks = rng.random(int(T / 20) + 2) < cs            # 20 s blocks of assisted heading hold
    elif profile != "scripted":
        ref = _ref_fn(v, profile, richness, rng, T)
    # tether interval
    teth = None
    if dfx["tether"]:
        a0 = rng.uniform(0.1, 0.6) * T
        teth = (a0, a0 + rng.uniform(40, 120))
    disarm = []
    if dfx["nan"]:
        frac = rng.uniform(*DEFECT_MODEL["nan"]["disarm_frac"])
        for _ in range(2):
            d = frac * T / 2
            a0 = rng.uniform(0, T - d)
            disarm.append((a0, a0 + d))
    Fmax = float(np.abs(p["kf"]).sum()) if v.kind == "thr" else float(p["kf"][0])
    x = np.zeros(6)
    x[3] = 0.0
    a = np.zeros(n)
    issued = []
    ext_ou = np.zeros(3)
    tth = 0.0
    psi_hold = 0.0
    stick_buf = []
    stick = np.zeros(3)
    rec = {k: [] for k in ("tc", "cmd", "pilot", "closed", "fb_share", "volt", "disarmed")}
    sub = {k: [] for k in ("t", "x", "a", "nudot", "ext")}
    volt = V_NOM - rng.uniform(0, 0.5)
    tp_truth = truth.params() if truth is not None else None
    h9 = np.zeros(3)
    for kc in range(nC):
        t = kc * DT_C
        # ---- controller / driver
        closed = False
        if profile == "scripted":
            stick = steps[min(int(t // {"low": 8, "med": 4, "high": 2}[richness]), len(steps) - 1)]
            c = mixer(v, stick)
            pil = stick.copy()
        elif profile == "manual":
            ut, vt, rt = tgt(t)
            want = np.array([ut - x[3], vt - x[4], rt - x[5]])
            raw = np.clip(sk["gain"] * want / np.array([max(v.speeds["pool"], 0.2), max(v.speeds["pool"], 0.2), 0.5]), -1, 1)
            raw = raw + sk["noise"] * rng.standard_normal(3)
            if sk["noise"] > 0.2:                                   # novice: bang-bang tendency
                raw = np.where(np.abs(raw) > 0.4, np.sign(raw), raw)
            stick_buf.append(np.clip(raw, -1, 1))
            dl = int(sk["delay"] / DT_C)
            target_stick = stick_buf[-1 - dl] if len(stick_buf) > dl else np.zeros(3)
            stick = sk["smooth"] * stick + (1 - sk["smooth"]) * target_stick
            pil = stick.copy()
            if hold_blocks[int(t // 20)]:                         # assisted mode (ArduSub "stabilize"-like):
                closed = True                                       # yaw stick = heading-rate command, heading
                psi_hold += stick[2] * (0.5 if v.kind == "thr" else 0.15) * DT_C   # held by the autopilot
                if v.kind == "thr":
                    tau = stick_tau(v, np.array([stick[0], stick[1], 0.0]))
                    tau[2] = ap.heading_tau(x, psi_hold)
                    c = allocate(v, tau)
                else:
                    c = mixer(v, np.array([stick[0], 0.0, 0.0]))
                    c[1] = ap(x, (x[3], 0.0, psi_hold))[1]
            else:
                psi_hold = x[2]
                c = mixer(v, stick)
        else:
            rf = ref(t, x)
            c = ap(x, rf)
            closed = True
            pil = np.array([rf[0], rf[1], rf[2]])
        dis = any(a0 <= t < a1 for a0, a1 in disarm)
        c_applied = np.zeros(n) if dis else c
        rec["tc"].append(t); rec["cmd"].append(np.full(n, np.nan) if dis else c.copy()); rec["pilot"].append(pil)
        rec["closed"].append(closed and not dis); rec["volt"].append(volt); rec["disarmed"].append(dis)
        issued.append(c_applied)
        # ---- truth substeps
        for j in range(SUB):
            ts = t + j * DT
            idx = (kc * SUB + j - delay_sub) // SUB                  # pure command delay
            applied = issued[idx] if idx >= 0 else np.zeros(n)
            ext_ou += -ext_ou * DT / 2.0 + disturbance * Fmax * np.sqrt(DT) * rng.standard_normal(3) * np.array([1, 1, 0.2])
            ext = ext_ou.copy()
            if teth and teth[0] <= ts < teth[1]:
                tth += x[3] * DT
                ext[0] += -np.sign(tth) * min(0.6 * Fmax, 8.0 * Fmax * max(abs(tth) - 0.3, 0.0))
            else:
                tth = 0.0
            load = np.abs(tau_act(v, p, x[3:6], a, V_NOM, db)).sum() / 100.0
            volt_now = max(V_NOM - 0.5 - dfx["drain"] * ts / 60.0 - dfx["sag"] * load, 10.0)
            if truth is None:
                nudot = _deriv(v, p, Minv, x, a, volt_now, db, ext)[3:]
            else:
                nudot = np.full(3, np.nan)                          # not recorded for Truth objects
            sub["t"].append(ts); sub["x"].append(x.copy()); sub["a"].append(a.copy()); sub["nudot"].append(nudot)
            sub["ext"].append(ext)
            if truth is None:
                x, a = rk4_lag_np(v, p, Minv, x, a, applied, DT, volt_now, db, ext)
            else:
                X9 = np.concatenate([x, h9]) if kc or j else x
                X9, a = truth.step_np(X9, a, applied, np.zeros(2), DT, ext, tp=tp_truth)
                x, h9 = X9[:6].astype(float), X9[6:].astype(float)
                a = np.asarray(a, float)
            volt = volt_now
        if not np.all(np.isfinite(x)) or np.abs(x[3:]).max() > 20:
            raise FloatingPointError(f"truth diverged at t={t:.1f}")
    tc = np.array(rec["tc"]); ts = np.array(sub["t"]); X = np.array(sub["x"])
    off = dfx["offset"]
    nsub = len(ts)
    keep = np.ones(nsub, bool)
    for _ in range(dfx["gt_gaps"]):
        a0 = rng.uniform(0, T)
        keep &= ~((ts >= a0) & (ts < a0 + rng.uniform(*DEFECT_MODEL["gt_gaps"]["dur"])))
    gi = np.flatnonzero(keep)
    nz = lambda shape, s: s * rng.standard_normal(shape)
    gyro = X[:, 5] + dfx["bias"] + nz(nsub, 0.005)
    ib = np.arange(0, len(tc), 5)
    S = {"cmd": Stream(tc + off, {"u": np.array(rec["cmd"])}, {"u": "1 (normalized; NaN = stopped)"}),
         "pilot": Stream(tc + off, {"axes": np.array(rec["pilot"])}),
         "battery": Stream(tc[ib] + off, {"voltage": np.array(rec["volt"])[ib]}, {"voltage": "V"}),
         "imu": Stream(ts + off, {"gyro": np.column_stack([nz(nsub, 0.005), nz(nsub, 0.005), gyro]),
                                  "acc": np.column_stack([np.zeros(nsub), np.zeros(nsub), np.full(nsub, -9.81)])}),
         "attitude": Stream(ts + off, {"rpy": np.column_stack([np.zeros(nsub), np.zeros(nsub), X[:, 2] + 0.002 * ts / 60])}),
         "gt_vel": Stream(ts[gi], {"lin_body": np.column_stack([X[gi, 3] + nz(len(gi), 0.003), X[gi, 4] + nz(len(gi), 0.003),
                                                                np.zeros(len(gi))]),
                                   "ang_body": np.column_stack([np.zeros(len(gi)), np.zeros(len(gi)), X[gi, 5] + nz(len(gi), 0.003)])}),
         "gt_pose": Stream(ts[gi], {"pos": np.column_stack([X[gi, 0], X[gi, 1], np.zeros(len(gi))]), "yaw": X[gi, 2]})}
    if v.kind == "thr":
        B = p["B"]
        thr = {"pos": [[0.0, 0.0, 0.0]] * n, "dir": [[B[0, i], B[1, i], 0.0] for i in range(n)], "B3": B.tolist()}
        # positions reproducing the yaw arm: N = x*dy - y*dx  -> put the arm on a point perpendicular to dir
        pos = []
        for i in range(n):
            d = np.array([B[0, i], B[1, i]])
            d = d / np.linalg.norm(d)
            pos.append([-B[2, i] * d[1], B[2, i] * d[0], 0.0])
        thr["pos"] = pos
    else:
        thr = {"pos": [[0, 0, 0], [-1.0, 0, 0]], "dir": [[1, 0, 0], [0, 1, 0]], "note": "rudder as pseudo-thruster"}
    meta = {"dataset": "logsim", "run": f"{v.name}-{profile}-{richness}-{skill if profile == 'manual' else 'ap'}-s{seed}",
            "vehicle": v.name, "n_thrusters": n, "cmd_kind": "normalized", "thrusters": thr,
            "frames": {"body": "FRD-planar", "world": "NED-planar"}, "licence": "-", "source": "hydroid_research.est.logsim",
            "has_dvl": False, "tether_attached": bool(dfx["tether"]),
            "pilot_axes": ["forward", "lateral", "yaw"] if profile in ("manual", "scripted") else ["u_ref", "v_ref", "psi_ref"],
            "profile": profile, "richness": richness, "skill": skill}
    truth = {"defects": dfx, "tether": teth, "disarm": disarm, "closed": np.array(rec["closed"]), "tc": tc,
             "sub_t": ts, "sub_x": X, "sub_a": np.array(sub["a"]), "sub_nudot": np.array(sub["nudot"]),
             "volt": np.array(rec["volt"]), "deadband": db, "params": p}
    return VehicleLog(meta, S), truth


class QuadMap:
    """Bench thrust map for logsim vehicles in the hydroid_research.data.t200 interface: thrust_n(pwm, volt) with unit gain
    (scale-free), quadratic law, the T200-like deadband and the voltage law. Pseudo-thrusters for fins."""

    def __init__(self, db=0.07, gamma=GAMMA_V):
        self.db, self.gamma = db, gamma

    def thrust_n(self, pwm, volt):
        a = (np.asarray(pwm, float) - 1500.0) / 400.0
        return thrust_shape(a, self.db) * (np.asarray(volt, float) / V_NOM) ** self.gamma
