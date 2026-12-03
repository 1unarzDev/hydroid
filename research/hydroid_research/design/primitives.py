"""Bounded manoeuvre primitive library (theory.md §4, "Executable manoeuvre library"; owner D0015).

Every primitive is an open-loop command sequence at the control rate that starts at rest at the arena centre with a
start heading psi0 and ends with a coast (free decay) segment. Its **robust footprint** is the bounding box of the
trajectories under a prior robust parameter set (model.robust_set: aggressive/sluggish corners + 2-sd-clipped draws,
lag included), plus a braking distance from the end velocity, plus a margin m = fence/positioning error + 3 sd of the
start offset + vehicle half-length. A primitive is in the library for an arena only if its footprint fits for some
psi0 in {0, pi/2}. Staying inside the region is not a research question here: the margin is deliberately generous and
boundary incidents on the truth are logged as a guardrail metric only.

Water time of a primitive = setup (turn to psi0) + duration + reset (stop, return to centre, re-align, wake settle).
Decision latency is charged by the execution loop (run.py). Bollard pull is a tethered primitive with a fixed time cost
that returns direct reverse-gain measurements (load cell), available to every arm.

The library is generated from the vehicle description (allocation B and its null space, command limits, actuator
type) and is shared by every design arm.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..tasks import DT_C
from . import sim as S

FENCE_M = 0.6           # positioning / fence error (m)
START_SD = 0.2          # start-offset sd (m); 3 sd enter the margin
T_SETTLE = 5.0          # wake settling before the next primitive (s)
YAW_RESET = 0.3         # repositioning yaw rate (rad/s)
REACT = 0.5             # braking reaction time (s)
FORM_M = 0.10           # relative model-form inflation of the excursion (truth terms outside the class)
CUR_FP = 0.04           # current magnitude assumed by the footprints (2x the truth's residual current)
BOLLARD_SETUP = 120.0   # tether rig / untether (s)
BOLLARD_PER = 20.0      # per gain measured (s)
BOLLARD_SD = 0.03       # relative sd of a load-cell reverse-gain measurement


def steps(t):
    return int(round(t / DT_C))


@dataclass
class Prim:
    type: str
    params: dict
    cmds: np.ndarray            # (L, n)
    label: str
    psi0: float = 0.0
    box: tuple = None           # (xmin, xmax, ymin, ymax) of the robust footprint incl. margin, arena frame
    slack: float = None         # min distance from the footprint to the arena edge (m)
    bollard: bool = False
    extra: dict = field(default_factory=dict)

    @property
    def L(self):
        return len(self.cmds)

    @property
    def duration(self):
        return self.L * DT_C


# --------------------------------------------------------------------------------------------- command builders
def axis_max(v):
    """Max achievable body wrench per axis (N, N, Nm) with the nominal gains and |c| <= 1 (thr)."""
    B = v.params["B"]
    Bp = np.linalg.pinv(B)
    out = np.zeros(3)
    for i in range(3):
        f = Bp[:, i]
        k = np.where(f >= 0, v.params["kf"], v.params["kr"])
        out[i] = 1.0 / np.max(np.abs(f) / k)
    return out


def wrench_cmds(v, W, amp):
    """Commands for a normalised wrench signal W (L, 3) in [-1, 1] per axis; global scale so max |c| = amp."""
    W = np.atleast_2d(W)
    tau = W * axis_max(v)[None, :]
    f = tau @ np.linalg.pinv(v.params["B"]).T
    k = np.where(f >= 0, v.params["kf"], v.params["kr"])
    c = np.sign(f) * np.sqrt(np.abs(f) / k)
    m = np.max(np.abs(c))
    return c * (amp / m) if m > 0 else c


def null_space(v):
    B = v.params["B"]
    _, s, Vt = np.linalg.svd(B)
    r = int(np.sum(s > 1e-9 * s[0]))
    return Vt[r:].T                          # (n, n - r)


def orth_multisine(n_axes, dur, f_lo, f_hi, seed=0):
    """Morelli-style orthogonal multisines: harmonics of 1/dur in [f_lo, f_hi] dealt round-robin to the axes
    (mutually orthogonal over the record), Schroeder phases per axis (SIDPAC uses phase optimisation for the peak
    factor; Schroeder is the standard closed-form start), each axis normalised to peak 1."""
    L = steps(dur)
    t = np.arange(L) * DT_C
    f0 = 1.0 / dur
    ks = np.arange(max(1, int(np.ceil(f_lo / f0))), int(np.floor(f_hi / f0)) + 1)
    out = np.zeros((L, n_axes))
    for ax in range(n_axes):
        mine = ks[ax::n_axes]
        m = len(mine)
        ph = np.pi * np.arange(1, m + 1) ** 2 / max(m, 1) + 2 * np.pi * ax / n_axes
        sig = np.sum(np.sin(2 * np.pi * np.outer(t, mine * f0) + ph[None, :]), axis=1)
        out[:, ax] = sig / max(np.max(np.abs(sig)), 1e-9)
    return out


def _pad(c, n, t_coast):
    return np.concatenate([c, np.zeros((steps(t_coast), n))], 0)


UV_DIRS = False             # REV-WAVES R1c switch (library unchanged when False)


def thr_templates(v):
    n = v.n_act
    out = []
    dirs = {"+X": [1, 0, 0], "-X": [-1, 0, 0], "+Y": [0, 1, 0], "-Y": [0, -1, 0], "+N": [0, 0, 1], "-N": [0, 0, -1],
            "X+N": [1, 0, 0.7], "X-N": [1, 0, -0.7], "Y+N": [0, 1, 0.7], "Y-N": [0, 1, -0.7]}
    if UV_DIRS:                 # REV-WAVES R1c: combined surge + sway segments (u*v excitation); off by default
        dirs.update({"X+Y": [1, 1, 0], "X-Y": [1, -1, 0]})
    for dn, d in dirs.items():
        for amp in (0.35, 0.7, 1.0):
            for ton in (3.0, 8.0):
                c = wrench_cmds(v, np.tile(d, (steps(ton), 1)), amp)
                out.append(Prim("step", dict(dir=dn, amp=amp, t_on=ton, t_coast=10.0), _pad(c, n, 10.0),
                                f"step {dn} {amp:.0%} {ton:g}s"))
    for dn in ("+X", "+Y", "+N"):
        d = np.array(dirs[dn])
        for amp in (0.5, 1.0):
            for hp in (1.5, 4.0):
                W = np.concatenate([np.tile(d, (steps(hp), 1)), np.tile(-d, (steps(hp), 1))])
                out.append(Prim("doublet", dict(dir=dn, amp=amp, half_period=hp, t_coast=8.0),
                                _pad(wrench_cmds(v, W, amp), n, 8.0), f"doublet {dn} {amp:.0%} {hp:g}s"))
    for amp in (0.5, 1.0):
        for per in (6.0, 12.0):
            L = steps(3 * per)
            t = np.arange(L) * DT_C
            W = np.stack([np.full(L, 0.6), np.zeros(L), np.sign(np.sin(2 * np.pi * t / per) + 1e-9)], 1)
            out.append(Prim("zigzag", dict(amp=amp, period=per, cycles=3, t_coast=8.0),
                            _pad(wrench_cmds(v, W, amp), n, 8.0), f"zigzag {amp:.0%} T={per:g}s"))
    for sg in (+1, -1):
        for amp in (0.4, 1.0):
            for ton in (10.0, 25.0):
                c = wrench_cmds(v, np.tile([0, 0, sg], (steps(ton), 1)), amp)
                out.append(Prim("spin", dict(sign=sg, amp=amp, t_on=ton, t_coast=10.0), _pad(c, n, 10.0),
                                f"spin {'left' if sg > 0 else 'right'} {amp:.0%} {ton:g}s"))
    for amp in (0.4, 0.7, 1.0):
        for dur in (20.0, 40.0):
            for band, (lo, hi) in {"low": (0.05, 0.5), "high": (0.2, 1.5)}.items():
                W = orth_multisine(3, dur, lo, hi)
                out.append(Prim("multisine", dict(amp=amp, dur=dur, band=band, t_coast=5.0),
                                _pad(wrench_cmds(v, W, amp), n, 5.0), f"multisine {band} {amp:.0%} {dur:g}s"))
    for dn in ("+X", "-X", "+Y", "-Y", "+N", "-N"):
        for amp in (0.6, 1.0):
            c = wrench_cmds(v, np.tile(dirs[dn], (steps(6.0), 1)), amp)
            out.append(Prim("decay", dict(dir=dn, amp=amp, t_up=6.0, t_coast=15.0), _pad(c, n, 15.0),
                            f"free decay {dn} {amp:.0%}"))
    Nn = null_space(v)
    if Nn.shape[1] > 0:
        nv = Nn[:, 0]
        for amp in (0.5, 1.0):
            for per in (2.0, 6.0):
                L = steps(20.0)
                t = np.arange(L) * DT_C
                s = np.sign(np.sin(2 * np.pi * t / per) + 1e-9)
                f = np.outer(s, nv)
                k = np.where(f >= 0, v.params["kf"], v.params["kr"])
                c = np.sign(f) * np.sqrt(np.abs(f) / k)
                c = c * amp / np.max(np.abs(c))
                out.append(Prim("nullspace", dict(amp=amp, period=per, dur=20.0, t_coast=5.0), _pad(c, n, 5.0),
                                f"null-space pattern {amp:.0%} T={per:g}s"))
    out.append(Prim("bollard", dict(n_gains=n), np.zeros((1, n)), "bollard pull (all thrusters, reverse)",
                    bollard=True))
    return out


def fin_templates(v):
    out = []
    dmax = float(v.cmd_hi[1])
    TA = 8.0

    def acc(p):
        return np.tile([p, 0.0], (steps(TA), 1))
    for p in (0.25, 0.4, 0.7, 1.0):
        for ton in (8.0, 20.0):
            out.append(Prim("prop_step", dict(prop=p, t_on=ton, t_coast=15.0),
                            _pad(np.tile([p, 0.0], (steps(ton), 1)), 2, 15.0), f"prop step {p:.0%} {ton:g}s"))
    for p in (-0.5, -1.0):
        out.append(Prim("prop_step", dict(prop=p, t_on=8.0, t_coast=10.0),
                        _pad(np.tile([p, 0.0], (steps(8.0), 1)), 2, 10.0), f"prop reverse {abs(p):.0%} 8s"))
    for p in (0.3, 0.5, 1.0):
        for d in (0.15, -0.15, dmax, -dmax):
            c = np.concatenate([acc(p), np.tile([p, d], (steps(15.0), 1))])
            out.append(Prim("turn", dict(prop=p, rudder=d, t_turn=15.0, t_coast=10.0), _pad(c, 2, 10.0),
                            f"turn prop {p:.0%} rudder {np.rad2deg(d):+.0f} deg"))
    for p in (0.3, 0.5, 1.0):
        for d in (0.2, dmax):
            for hp in (3.0, 6.0):
                L = steps(6 * hp)
                t = np.arange(L) * DT_C
                c = np.concatenate([acc(p), np.stack([np.full(L, p), d * np.sign(np.sin(np.pi * t / hp) + 1e-9)], 1)])
                out.append(Prim("zigzag", dict(prop=p, rudder=d, half_period=hp, cycles=3, t_coast=10.0),
                                _pad(c, 2, 10.0), f"zigzag prop {p:.0%} +-{np.rad2deg(d):.0f} deg {hp:g}s"))
                c = np.concatenate([acc(p), np.tile([p, d], (steps(hp / 2), 1)), np.tile([p, -d], (steps(hp / 2), 1)),
                                    np.tile([p, 0.0], (steps(4.0), 1))])
                out.append(Prim("doublet", dict(prop=p, rudder=d, half_period=hp / 2, t_coast=10.0),
                                _pad(c, 2, 10.0), f"rudder doublet prop {p:.0%} {np.rad2deg(d):.0f} deg"))
    for p0 in (0.3, 0.5, 0.8):
        for da in (0.2, dmax):
            for dur in (20.0, 40.0):
                W = orth_multisine(2, dur, 0.05, 1.0)
                c = np.concatenate([acc(p0), np.stack([p0 + 0.3 * p0 * W[:, 0], da * W[:, 1]], 1)])
                out.append(Prim("multisine", dict(prop=p0, rudder=da, dur=dur, t_coast=5.0), _pad(c, 2, 5.0),
                                f"multisine prop {p0:.0%} rudder {np.rad2deg(da):.0f} deg {dur:g}s"))
    for p in (0.3, 0.5, 1.0):
        for d in (0.0, 0.3):
            c = np.concatenate([np.tile([p, 0.0], (steps(10.0), 1)), np.tile([0.0, d], (steps(15.0), 1))])
            out.append(Prim("decay", dict(prop=p, rudder=d, t_up=10.0, t_coast=15.0), c,
                            f"free decay from prop {p:.0%} rudder {np.rad2deg(d):.0f} deg"))
    out.append(Prim("bollard", dict(n_gains=1), np.zeros((1, 2)), "bollard pull (propeller, reverse)", bollard=True))
    return out


# --------------------------------------------------------------------------------------------- footprint / cost
def brake_model(card, ps):
    """Conservative surge braking over the robust set: half the max reverse thrust plus the smallest quadratic surge
    damping and the largest surge mass. Returns (T_rev, d2, m)."""
    v = card.v
    T_rev, d2, m = np.inf, np.inf, 0.0
    for p in ps:
        if v.kind == "thr":
            vv = type("V", (), {})()
            vv.params = p
            T_rev = min(T_rev, 0.5 * np.min(axis_max(vv)[:2]))
        else:
            T_rev = min(T_rev, 0.5 * p["kr"][0])
        d2 = min(d2, max(-p["Theta"][0, 2 + 1], 1e-6))      # -X_u|u| (BASIS index 3)
        m = max(m, np.max(np.diag(p["M"])[:2]))
    return T_rev, d2, m


def brake_dist(bm, u):
    """Distance to stop from speed u under reverse thrust T plus quadratic drag d2: m/(2 d2) ln(1 + d2 u^2 / T)."""
    T_rev, d2, m = bm
    return m / (2 * d2) * np.log1p(d2 * u * u / T_rev)


def brake_time(bm, u):
    T_rev, d2, m = bm
    return m / np.sqrt(T_rev * d2) * np.arctan(u * np.sqrt(d2 / T_rev))


def reset_time(card, end_xy, end_psi, end_speed, a_brake, speeds):
    """Stop + return to centre + re-align + settle (s)."""
    v = card.v
    vr = speeds["pool"]
    t = brake_time(a_brake, end_speed) + np.hypot(*end_xy) / vr + abs((end_psi + np.pi) % (2 * np.pi) - np.pi) / YAW_RESET
    if v.kind == "fin":
        t += np.pi * 3.0 / vr            # turn around on a 3 m radius to approach the centre
    return T_SETTLE + t


def setup_time(prim, speeds):
    """Move from the centre to the primitive's start pose (s)."""
    return abs(prim.psi0) / YAW_RESET + np.hypot(*prim.extra.get("start", (0.0, 0.0))) / speeds["pool"]


@dataclass
class Library:
    card: object
    arena: tuple
    prims: list                   # feasible primitives
    rejected: list
    cmds: np.ndarray              # (Nc, T_max, n) zero-padded
    Ls: np.ndarray
    psi0: np.ndarray
    margin: float
    a_brake: tuple                # brake model (T_rev, d2, m)
    T_max: int

    def __len__(self):
        return len(self.prims)


def footprint(card, arena, prims, robust):
    """Robust footprints for all prims (in place); returns (feasible, rejected, margin, a_brake)."""
    v = card.v
    Lx, Ly = arena[0] / 2, arena[1] / 2
    margin = FENCE_M + 3 * START_SD + card.half_len
    ab = brake_model(card, robust)
    moving = [p for p in prims if not p.bollard]
    T_max = int(np.ceil(max(p.L for p in moving) / 50.0) * 50)
    cm = np.zeros((len(moving), T_max, v.n_act))
    for i, p in enumerate(moving):
        cm[i, :p.L] = p.cmds
    _, _, grid = S.simulator(v.kind, v.n_act, T_max, S.PLAN_SUB, S.delay_sub(v, S.PLAN_SUB))
    # disturbance cases: none, a current of 2x the truth's residual current from four directions, and +-3 deg of
    # start-heading error (open-loop runs of directionally unstable hulls diverge from tiny perturbations)
    cases = [(0.0, 0.0, 0.0)] + [(CUR_FP * np.cos(t), CUR_FP * np.sin(t), 0.0) for t in np.arange(4) * np.pi / 2] + \
        [(0.0, 0.0, 0.05), (0.0, 0.0, -0.05)]
    pr_ = S.stack_params(robust)
    cmj = S.jnp.asarray(cm, S.jnp.float32)
    xs = []
    for cx, cy, dpsi in cases:
        x0 = S.jnp.asarray([0, 0, dpsi, 0, 0, 0], S.jnp.float32)
        # the current is given in the world frame of the simulation (start heading 0); rotations of the start pose
        # below cover the arena frame
        xs.append(np.asarray(grid(pr_, cmj, x0, S.jnp.asarray([cx, cy], S.jnp.float32))[0], float))
    xs = np.concatenate(xs, 0)                                    # (cases * R, Nc, T, 6)
    feas, rej = [], []
    for i, p in enumerate(moving):
        X = xs[:, i, :p.L]
        if not np.all(np.isfinite(X)):
            p.slack = -np.inf
            rej.append(p)
            continue
        best = None
        vel = X[:, -1, 3:5]                                    # body-frame end velocity per robust sample
        spd = np.hypot(vel[:, 0], vel[:, 1])
        db = spd * REACT + brake_dist(ab, spd)
        for psi0 in (0.0, np.pi / 2):
            c, s = np.cos(psi0), np.sin(psi0)
            wx = (1 + FORM_M) * (c * X[..., 0] - s * X[..., 1])          # model-form inflation about the start
            wy = (1 + FORM_M) * (s * X[..., 0] + c * X[..., 1])
            # braking: straight-line stopping point along the world-frame end velocity of each robust sample
            ps = X[:, -1, 2] + psi0
            vx = np.cos(ps) * vel[:, 0] - np.sin(ps) * vel[:, 1]
            vy = np.sin(ps) * vel[:, 0] + np.cos(ps) * vel[:, 1]
            sc = db / np.maximum(spd, 1e-9)
            bx = np.concatenate([wx.ravel(), wx[:, -1] + vx * sc])
            by = np.concatenate([wy.ravel(), wy[:, -1] + vy * sc])
            box = (bx.min() - margin, bx.max() + margin, by.min() - margin, by.max() + margin)
            start = (-(box[0] + box[1]) / 2, -(box[2] + box[3]) / 2)     # start pose centres the footprint
            slack = min(Lx - (box[1] - box[0]) / 2, Ly - (box[3] - box[2]) / 2)
            box = (box[0] + start[0], box[1] + start[0], box[2] + start[1], box[3] + start[1])
            if best is None or slack > best[0]:
                best = (slack, psi0, box, start)
        p.extra["start"] = np.array(best[3])
        best = best[:3]
        p.slack, p.psi0, p.box = best
        (feas if best[0] >= 0 else rej).append(p)
    for p in prims:
        if p.bollard:
            p.slack, p.psi0, p.box = min(Lx, Ly) - margin, 0.0, (0, 0, 0, 0)
            p.extra["start"] = np.zeros(2)
            feas.append(p)
    return feas, rej, margin, ab, T_max


def build_library(card, arena, robust=None, include=None):
    """Feasible bounded library for (vehicle card, arena). ``include``: optional set of primitive types."""
    from .model import robust_set
    robust = robust or robust_set(card)
    v = card.v
    prims = thr_templates(v) if v.kind == "thr" else fin_templates(v)
    if include is not None:
        prims = [p for p in prims if p.type in include]
    feas, rej, margin, ab, T_max = footprint(card, arena, prims, robust)
    cm = np.zeros((len(feas), T_max, v.n_act))
    for i, p in enumerate(feas):
        cm[i, :p.L] = p.cmds
    return Library(card=card, arena=tuple(arena), prims=feas, rejected=rej, cmds=cm,
                   Ls=np.array([p.L for p in feas]), psi0=np.array([p.psi0 for p in feas]), margin=margin,
                   a_brake=ab, T_max=T_max)


# --------------------------------------------------------------------------------------------- human instructions
def instruction(card, prim):
    """Human-executable instruction for a primitive (recommendation mode)."""
    v = card.v
    head = "facing the long axis of the pool" if prim.psi0 == 0 else "facing across the pool (90 deg to the long axis)"
    st = prim.extra.get("start", np.zeros(2))
    where = "the pool centre" if np.hypot(*st) < 0.5 else f"({st[0]:+.1f} m, {st[1]:+.1f} m) from the pool centre"
    pre = f"Hold at {where}, at rest, {head}. "
    q = prim.params
    if prim.bollard:
        return ("Tether the vehicle to the load cell at the pool wall. Run each thruster in reverse at 25/50/75/100 % "
                "for 5 s each and log the load-cell force.")
    if prim.box is not None:
        post = (f" Expected footprint (with margin) x {prim.box[0]:+.1f}..{prim.box[1]:+.1f} m, "
                f"y {prim.box[2]:+.1f}..{prim.box[3]:+.1f} m from the pool centre.")
    else:
        post = ""
    if v.kind == "thr":
        def dname(d):
            d = d[1:] if d.startswith("+") else d
            return {"X": "forward", "-X": "backward", "Y": "sway right", "-Y": "sway left", "N": "yaw left",
                    "-N": "yaw right", "X+N": "forward while yawing left", "X-N": "forward while yawing right",
                    "Y+N": "sway right while yawing left", "Y-N": "sway right while yawing right"}.get(d, d)
        t = prim.type
        if t == "step":
            body = (f"Push {dname(q['dir'])} at {q['amp']:.0%} for {q['t_on']:g} s, then release the sticks and let it "
                    f"coast for {q['t_coast']:g} s.")
        elif t == "decay":
            body = (f"Push {dname(q['dir'])} at {q['amp']:.0%} for {q['t_up']:g} s, then release and let it coast "
                    f"untouched for {q['t_coast']:g} s (free decay).")
        elif t == "doublet":
            body = (f"Push {dname(q['dir'])} at {q['amp']:.0%} for {q['half_period']:g} s, immediately reverse at the same "
                    f"level for {q['half_period']:g} s, then release for {q['t_coast']:g} s.")
        elif t == "zigzag":
            body = (f"Hold forward at {0.6 * q['amp']:.0%} while alternating full yaw left/right every {q['period'] / 2:g} s "
                    f"for {q['cycles']} cycles, then release for {q['t_coast']:g} s.")
        elif t == "spin":
            body = (f"Spin {'left' if q['sign'] > 0 else 'right'} at {q['amp']:.0%} yaw for {q['t_on']:g} s, then release "
                    f"for {q['t_coast']:g} s.")
        elif t == "multisine":
            body = (f"Autopilot only: play the {q['band']}-band multisine file at {q['amp']:.0%} for {q['dur']:g} s, then "
                    f"release for {q['t_coast']:g} s (not hand-flyable).")
        elif t == "nullspace":
            body = (f"Autopilot only: play the thruster null-space pattern (vehicle should barely move) at {q['amp']:.0%} "
                    f"switching every {q['period'] / 2:g} s for {q['dur']:g} s.")
        else:
            body = prim.label
    else:
        t = prim.type
        deg = lambda d: f"{np.rad2deg(abs(d)):.0f} deg {'port' if d > 0 else 'starboard'}"
        if t == "prop_step":
            body = (f"Set the propeller to {q['prop']:+.0%} for {q['t_on']:g} s, then cut it and coast "
                    f"{q['t_coast']:g} s.")
        elif t == "turn":
            body = (f"Accelerate at {q['prop']:.0%} propeller for 8 s, then hold rudder {deg(q['rudder'])} for "
                    f"{q['t_turn']:g} s; cut the propeller and coast {q['t_coast']:g} s.")
        elif t == "zigzag":
            body = (f"Accelerate at {q['prop']:.0%} for 8 s, then switch the rudder between +-{np.rad2deg(q['rudder']):.0f} "
                    f"deg every {q['half_period']:g} s for {q['cycles']} cycles; cut and coast {q['t_coast']:g} s.")
        elif t == "doublet":
            body = (f"Accelerate at {q['prop']:.0%} for 8 s, rudder {np.rad2deg(q['rudder']):.0f} deg one way for "
                    f"{q['half_period']:g} s then the other way for {q['half_period']:g} s, centre it, coast.")
        elif t == "multisine":
            body = (f"Autopilot only: accelerate at {q['prop']:.0%}, then play the prop/rudder multisine "
                    f"({np.rad2deg(q['rudder']):.0f} deg) for {q['dur']:g} s.")
        elif t == "decay":
            body = (f"Run at {q['prop']:.0%} propeller for {q['t_up']:g} s, then cut it with the rudder at "
                    f"{np.rad2deg(q['rudder']):.0f} deg and coast {q['t_coast']:g} s.")
        else:
            body = prim.label
    return pre + body + post
