"""GEN-X family-generic task suite (GENX-TASKS). Every task is scaled by ONE frozen rule from the vehicle's own
capability (no per-vehicle tuning):

  V_max    top speed: the lower of (i) the steady straight-ahead speed at full actuation on the card's planar
           dynamics and (ii) the generator's own top-speed metric U_max (pure-surge thrust against the vehicle's
           resistance curve, wave hump included for hulls; exported as speeds['deploy'] = 0.9 U_max), when the card
           comes from the generator. (The planar polynomial under-predicts hull resistance at high speed: named cat
           5.1 vs 2.3 m/s.)
  a_max    bollard surge thrust / weighed rigid-body mass m_RB
  r_max(u) steady turning-rate limit at surge speed u (full yaw actuation, no sway force)
  alpha(u) yaw-acceleration limit at speed u: yaw moment available at u / weighed yaw inertia Iz_RB
  V_omni   station-keeping speed limit: the smallest steady speed over 16 relative-flow directions at which the
           actuators can still hold the vehicle (thr only)

The capabilities come from the vehicle card the task generator is given (open-loop steady-state trials on the card's
planar dynamics; no identification involved). Frozen fractions (CAPS) turn them into tasks:

  gx_speed   : surge-speed steps u_lo = F_LOW V_max -> u_c = F_SPEED V_max -> u_lo, min-jerk, peak acceleration
               F_ACC a_max
  gx_turn    : +90 deg then -90 deg heading changes at cruise u_c, min-jerk heading, peak yaw rate F_YAW r_max(u_c)
  gx_eight   : constant-speed figure eight of two tangent circles, radius u_c / (F_YAW r_max(u_c)); yaw-rate
               reversals min-jerk with peak yaw acceleration F_ACC alpha(u_c)
  gx_station : hold pose; current steps (1 s ramp at t = 3 s) to F_CUR V_omni, direction drawn per variant
  gx_coupled : speed step u_lo -> u_c together with a +90 deg heading change (same start, same duration), then back,
               the turn's peak rate F_YAW r_max(u_mid), u_mid = (u_lo + u_c) / 2

Actuation classes and representations:
  thr_full  (rank(B) = 3, e.g. ROV layouts, multi x4, named cat): pose tracking (thr reference layout, tasks.py) of the
            path implied by the speed/heading profile; tasks gx_speed, gx_turn, gx_eight, gx_station, gx_coupled
  thr_under (rank(B) < 3: mono/multi twin, diff_bow; differential thrust): speed + heading tracking ("sh" mode,
            fin reference layout [psi_d, r_d, r_d_dot, u_d, u_d_dot, 0, 0, 0, 0]); tasks gx_speed, gx_turn, gx_eight,
            gx_coupled (no station: sway is not actuated)
  fin       (propeller + rudder, torpedo stern): speed + heading tracking (fin reference layout); tasks gx_speed,
            gx_turn, gx_eight, gx_coupled

Task names carry a gx_ prefix so they never collide with the four legacy names of tasks.py.

Disturbance: every task carries cur_mag = F_DIST V_max (tasks.variant draws magnitude x U(0.7, 1.3), direction and gust
phase); station additionally carries cur_shape (the step) and cur_mag = F_CUR V_omni.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
from scipy.optimize import brentq, fsolve, linprog

from . import planar as P
from .tasks import DT_C, _minjerk

# ----------------------------------------------------------------------------------------- frozen scaling rule
CAPS = dict(F_SPEED=0.8, F_LOW=0.3, F_ACC=0.5, F_YAW=0.6, F_CUR=0.5, F_DIST=0.05, DPSI_DEG=90.0,
            T_LEAD=2.0, HOLD_MIN=5.0, HOLD_X=2.0, T_TAIL=3.0, STATION_T=30.0, STATION_STEP_T=3.0)
TASKS = ("gx_speed", "gx_turn", "gx_eight", "gx_station", "gx_coupled")
APPLIES = {"thr_full": ("gx_speed", "gx_turn", "gx_eight", "gx_station", "gx_coupled"),
           "thr_under": ("gx_speed", "gx_turn", "gx_eight", "gx_coupled"),
           "fin": ("gx_speed", "gx_turn", "gx_eight", "gx_coupled")}


def rule_hash():
    """Hash of the frozen rule (CAPS + task list + applicability); recorded with every result."""
    return hashlib.sha256(json.dumps(dict(CAPS=CAPS, TASKS=TASKS, APPLIES=APPLIES), sort_keys=True).encode()
                          ).hexdigest()[:16]


def actuation_class(v):
    if v.kind == "fin":
        return "fin"
    B = np.asarray(v.params["B"], float)
    return "thr_full" if np.linalg.matrix_rank(B, tol=1e-6 * max(np.abs(B).max(), 1e-12)) >= 3 else "thr_under"


def is_generic(tname):
    return tname in TASKS


# ----------------------------------------------------------------------------------------- capabilities
def _phi(u, v, r):
    return P.phi_np(np.array([u, v, r], float))


def _thr_feasible(p, tau):
    """Is there a thruster force vector f, -kr <= f <= kf, with B f = tau (exact)?"""
    B = np.asarray(p["B"], float)
    kf, kr = np.asarray(p["kf"], float), np.asarray(p["kr"], float)
    res = linprog(np.zeros(B.shape[1]), A_eq=B, b_eq=tau, bounds=list(zip(-kr, kf)), method="highs")
    return res.status == 0


def _thr_max(p, row, fixed):
    """max (B f)[row] subject to (B f)[j] = fixed[j] for the other rows and thruster bounds; None if infeasible."""
    B = np.asarray(p["B"], float)
    kf, kr = np.asarray(p["kf"], float), np.asarray(p["kr"], float)
    others = [j for j in range(3) if j != row and j in fixed]
    res = linprog(-B[row], A_eq=B[others] if others else None, b_eq=[fixed[j] for j in others] if others else None,
                  bounds=list(zip(-kr, kf)), method="highs")
    return -res.fun if res.status == 0 else None


def _rows_of_B_in_null(p):
    B = np.asarray(p["B"], float)
    return [j for j in range(3) if np.abs(B[j]).max() < 1e-9]


def _sway_v(Th, u, r):
    """Steady sway velocity with zero sway force at (u, r)."""
    f = lambda vv: Th[1] @ _phi(u, float(np.ravel(vv)[0]), r)
    v0 = fsolve(f, 0.0, full_output=True)
    return float(v0[0][0]) if v0[2] == 1 else 0.0


def _bisect(ok, lo, hi, n=40):
    if not ok(lo):
        return lo
    while ok(hi) and hi < 1e3:
        lo, hi = hi, hi * 2
    for _ in range(n):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if ok(m) else (lo, m)
    return lo


def generator_vmax(v):
    """The generator's U_max metric for exported cards (hydroid.gen.export: speeds['deploy'] = 0.9 U_max); NaN for
    hand-written cards."""
    if "hydrogen card=" in (v.notes or "") and "deploy" in v.speeds:
        return float(v.speeds["deploy"]) / 0.9
    return float("nan")


def capabilities(v):
    """Capability card of a vehicle (dict of floats + r_max / alpha as callables of u)."""
    p = {k: np.asarray(x, float) for k, x in v.params.items()}
    Th, mrb = p["Theta"], np.asarray(v.mrb, float)
    cls = actuation_class(v)
    if v.kind == "thr":
        nul = _rows_of_B_in_null(p)

        def tau_need(u, vv, r):
            t = -Th @ _phi(u, vv, r)
            for j in nul:
                t[j] = 0.0
            return t
        F_surge = _thr_max(p, 0, {1: 0.0, 2: 0.0})
        V_max = _bisect(lambda u: _thr_feasible(p, tau_need(u, 0.0, 0.0)), 0.0, 0.5)

        def r_max(u):
            def ok(r):     # steady turn: sway velocity from zero sway force, then (X, 0, N) must be producible
                vv = _sway_v(Th, u, r)
                t = -Th @ _phi(u, vv, r)
                return _thr_feasible(p, np.array([t[0], 0.0, t[2]]))
            return _bisect(ok, 0.0, 0.05)

        def alpha(u):
            X = -Th[0] @ _phi(u, 0.0, 0.0)
            N = _thr_max(p, 2, {0: X, 1: 0.0} if 1 not in nul else {0: X})
            return (N or 0.0) / mrb[2, 2]
        if cls == "thr_full":
            dirs = np.linspace(0, 2 * np.pi, 16, endpoint=False)
            V_omni = min(_bisect(lambda c: _thr_feasible(p, -Th @ _phi(c * np.cos(a), c * np.sin(a), 0.0)), 0.0, 0.05)
                         for a in dirs)
        else:
            V_omni = float("nan")
    else:
        kf, kr = float(p["kf"][0]), float(p["kr"][0])
        dmax = float(v.cmd_hi[1])
        Gd = p["Gd"]
        F_surge = kf
        V_max = brentq(lambda u: kf + Th[0] @ _phi(u, 0.0, 0.0), 1e-6, 100.0)

        def r_max(u):
            g = lambda z: [Th[1] @ _phi(u, float(z[0]), float(z[1])) + Gd[1] * u * abs(u) * dmax,
                           Th[2] @ _phi(u, float(z[0]), float(z[1])) + Gd[2] * u * abs(u) * dmax]
            M = np.asarray(p["M"], float)
            sol, info, ier, _ = fsolve(g, [0.0, 0.1 * np.sign(Gd[2] * dmax)], full_output=True)
            return float(abs(sol[1])) if ier == 1 else float("nan")

        def alpha(u):
            return abs(Gd[2]) * u * u * dmax / mrb[2, 2]
        V_omni = float("nan")
    V_card = float(V_max)
    V_spec = generator_vmax(v)
    V_max = min(V_card, V_spec) if np.isfinite(V_spec) else V_card
    return dict(cls=cls, kind=v.kind, F_surge=float(F_surge), m_rb=float(mrb[0, 0]), Iz_rb=float(mrb[2, 2]),
                a_max=float(F_surge / mrb[0, 0]), V_max=float(V_max), V_card=V_card, V_spec=V_spec, V_omni=float(V_omni), r_max=r_max, alpha=alpha)


# ----------------------------------------------------------------------------------------- profiles -> tasks
def _ramp(t, t0, T, y0, y1):
    p, d, a = _minjerk(t, t0, T)
    return y0 + (y1 - y0) * p, (y1 - y0) * d, (y1 - y0) * a


def _seq(t, segs, y0):
    """Sum of min-jerk ramps segs = [(t0, T, dy)]; returns value, rate, accel."""
    y, yd, ydd = np.full_like(t, y0), np.zeros_like(t), np.zeros_like(t)
    for t0, T, dy in segs:
        a, b, c = _ramp(t, t0, T, 0.0, dy)
        y, yd, ydd = y + a, yd + b, ydd + c
    return y, yd, ydd


def _pose_ref(t, u, ud, psi, r, rd):
    """thr pose reference from a speed/heading profile (no sideslip): world-frame [x, y, psi, xd, yd, psid, xdd, ydd,
    psidd]; positions by trapezoidal integration of the velocity."""
    c, s = np.cos(psi), np.sin(psi)
    xd, yd = u * c, u * s
    xdd, ydd = ud * c - u * r * s, ud * s + u * r * c
    x = np.concatenate([[0.0], np.cumsum(0.5 * (xd[1:] + xd[:-1]) * DT_C)])
    y = np.concatenate([[0.0], np.cumsum(0.5 * (yd[1:] + yd[:-1]) * DT_C)])
    return np.stack([x, y, psi, xd, yd, r, xdd, ydd, rd], 1)


def _sh_ref(u, ud, psi, r, rd):
    z = np.zeros_like(u)
    return np.stack([psi, r, rd, u, ud, z, z, z, z], 1)


def _profiles(cap):
    c = CAPS
    V, a = cap["V_max"], cap["a_max"]
    u_c, u_lo = c["F_SPEED"] * V, c["F_LOW"] * V
    dpsi = np.deg2rad(c["DPSI_DEG"])
    T_acc = 1.875 * (u_c - u_lo) / (c["F_ACC"] * a)
    r_c = c["F_YAW"] * cap["r_max"](u_c)
    T_turn = 1.875 * dpsi / r_c
    hold = lambda T: max(c["HOLD_MIN"], c["HOLD_X"] * T)
    L0 = c["T_LEAD"]
    out = {}
    # speed_step
    h = hold(T_acc)
    tend = L0 + 2 * (T_acc + h)
    t = np.arange(0, tend, DT_C)
    u, ud, _ = _seq(t, [(L0, T_acc, u_c - u_lo), (L0 + T_acc + h, T_acc, u_lo - u_c)], u_lo)
    z = np.zeros_like(t)
    out["gx_speed"] = dict(t=t, u=u, ud=ud, psi=z, r=z, rd=z, rules=dict(u_lo=u_lo, u_c=u_c, T_acc=T_acc, hold=h))
    # turn at cruise
    h = hold(T_turn)
    tend = L0 + 2 * (T_turn + h)
    t = np.arange(0, tend, DT_C)
    psi, r, rd = _seq(t, [(L0, T_turn, dpsi), (L0 + T_turn + h, T_turn, -dpsi)], 0.0)
    out["gx_turn"] = dict(t=t, u=np.full_like(t, u_c), ud=np.zeros_like(t), psi=psi, r=r, rd=rd,
                       rules=dict(u_c=u_c, r_c=r_c, T_turn=T_turn, hold=h, radius=u_c / r_c))
    # eight: yaw-rate profile 0 -> +r_c, +r_c -> -r_c, -r_c -> 0 (min-jerk), each lobe turns 2 pi
    al = c["F_ACC"] * cap["alpha"](u_c)
    T_sw = 1.875 * r_c / al
    h1 = max(2 * np.pi / r_c - T_sw, 0.0)
    t1 = L0 + T_sw + h1
    t2 = t1 + 2 * T_sw + h1
    tend = t2 + T_sw + c["T_TAIL"]
    t = np.arange(0, tend, DT_C)
    r, rd, _ = _seq(t, [(L0, T_sw, r_c), (t1, 2 * T_sw, -2 * r_c), (t2, T_sw, r_c)], 0.0)
    psi = np.concatenate([[0.0], np.cumsum(0.5 * (r[1:] + r[:-1]) * DT_C)])
    out["gx_eight"] = dict(t=t, u=np.full_like(t, u_c), ud=np.zeros_like(t), psi=psi, r=r, rd=rd,
                        rules=dict(u_c=u_c, r_c=r_c, radius=u_c / r_c, alpha_cap=al, T_sw=T_sw, lobe_hold=h1))
    # coupled
    u_mid = 0.5 * (u_lo + u_c)
    r_m = c["F_YAW"] * cap["r_max"](u_mid)
    T_c = max(T_acc, 1.875 * dpsi / r_m)
    h = hold(T_c)
    tend = L0 + 2 * (T_c + h)
    t = np.arange(0, tend, DT_C)
    u, ud, _ = _seq(t, [(L0, T_c, u_c - u_lo), (L0 + T_c + h, T_c, u_lo - u_c)], u_lo)
    psi, r, rd = _seq(t, [(L0, T_c, dpsi), (L0 + T_c + h, T_c, -dpsi)], 0.0)
    out["gx_coupled"] = dict(t=t, u=u, ud=ud, psi=psi, r=r, rd=rd, rules=dict(u_lo=u_lo, u_c=u_c, u_mid=u_mid,
                                                                           r_mid=r_m, T=T_c, hold=h))
    return out


def generic_tasks(v, cap=None):
    """dict task name -> task dict (tasks.py conventions: ref (T, 9), cur, x0, env, cur_mag, sp, spsi[, su]) plus
    'mode' ('pose' | 'sh'), 'lqr_u0' (LQR linearisation speed = time-mean reference speed), 'cls', 'rules'."""
    from .tasks import _current
    cap = cap or capabilities(v)
    cls = cap["cls"]
    c = CAPS
    V = cap["V_max"]
    u_c = c["F_SPEED"] * V
    dist = c["F_DIST"] * V
    out = {}
    for name, pr in _profiles(cap).items():
        if name not in APPLIES[cls]:
            continue
        t = pr["t"]
        x0 = np.array([0.0, 0.0, 0.0, pr["u"][0], 0.0, pr["r"][0]])
        if cls == "thr_full":
            ref, mode = _pose_ref(t, pr["u"], pr["ud"], pr["psi"], pr["r"], pr["rd"]), "pose"
        else:
            ref, mode = _sh_ref(pr["u"], pr["ud"], pr["psi"], pr["r"], pr["rd"]), "sh"
        out[name] = dict(ref=ref, cur=_current(t, dist), x0=x0, env="in", cur_mag=dist, mode=mode,
                         lqr_u0=float(np.mean(pr["u"])), cls=cls, rules=pr["rules"])
    if "gx_station" in APPLIES[cls]:
        t = np.arange(0, c["STATION_T"], DT_C)
        shape = _ramp(t, c["STATION_STEP_T"], 1.0, 0.0, 1.0)[0]
        mag = c["F_CUR"] * cap["V_omni"]
        out["gx_station"] = dict(ref=np.zeros((len(t), 9)), cur=_current(t, mag) * shape[:, None], cur_shape=shape,
                              x0=np.zeros(6), env="in", cur_mag=mag, mode="pose", lqr_u0=0.0, cls=cls,
                              rules=dict(current=mag, V_omni=cap["V_omni"]))
    for k, tk in out.items():
        if tk["mode"] == "pose":
            tk["sp"], tk["spsi"] = 0.1 * max(u_c, 0.3), 0.1
        else:
            tk["sp"], tk["spsi"], tk["su"] = 0.2, np.deg2rad(5), 0.05 * u_c
        if cls == "thr_under":
            tk["sh"] = True
    return out


def capability_summary(v, cap=None):
    cap = cap or capabilities(v)
    V = cap["V_max"]
    u_c, u_lo = CAPS["F_SPEED"] * V, CAPS["F_LOW"] * V
    return {k: cap[k] for k in ("cls", "kind", "F_surge", "m_rb", "Iz_rb", "a_max", "V_max", "V_card", "V_spec",
                                "V_omni")} | dict(
        r_max_uc=float(cap["r_max"](u_c)), r_max_umid=float(cap["r_max"](0.5 * (u_c + u_lo))),
        alpha_uc=float(cap["alpha"](u_c)), card_speeds=dict(v.speeds))
