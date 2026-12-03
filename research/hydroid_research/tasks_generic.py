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
    """The generator's U_max metric for exported cards (hydroid_research.gen.export: speeds['deploy'] = 0.9 U_max); NaN for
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


def task_durations(cap):
    """Episode length (s) of each profile task implied by the capability card (inf / nan when degenerate), computed
    without building the profiles (rule v2 feasibility guard)."""
    c = CAPS
    V, a = cap["V_max"], cap["a_max"]
    u_c, u_lo = c["F_SPEED"] * V, c["F_LOW"] * V
    dpsi = np.deg2rad(c["DPSI_DEG"])
    hold = lambda T: max(c["HOLD_MIN"], c["HOLD_X"] * T)
    L0 = c["T_LEAD"]
    inv = lambda x: (1.0 / x) if (np.isfinite(x) and x > 0) else np.inf
    T_acc = 1.875 * (u_c - u_lo) * inv(c["F_ACC"] * a)
    r_c = c["F_YAW"] * cap["r_max"](u_c)
    T_turn = 1.875 * dpsi * inv(r_c)
    al = c["F_ACC"] * cap["alpha"](u_c)
    T_sw = 1.875 * r_c * inv(al)
    h1 = max(2 * np.pi * inv(r_c) - T_sw, 0.0) if np.isfinite(T_sw) else np.inf
    r_m = c["F_YAW"] * cap["r_max"](0.5 * (u_lo + u_c))
    T_c = max(T_acc, 1.875 * dpsi * inv(r_m))
    return dict(gx_speed=L0 + 2 * (T_acc + hold(T_acc)), gx_turn=L0 + 2 * (T_turn + hold(T_turn)),
                gx_eight=L0 + 4 * T_sw + 2 * h1 + c["T_TAIL"], gx_coupled=L0 + 2 * (T_c + hold(T_c)),
                gx_station=c["STATION_T"] if (np.isfinite(cap.get("V_omni", np.nan)) and cap["V_omni"] > 0) else np.inf)


def _profiles(cap, only=None):
    c = CAPS
    want = (lambda k: True) if only is None else (lambda k: k in only)
    V, a = cap["V_max"], cap["a_max"]
    u_c, u_lo = c["F_SPEED"] * V, c["F_LOW"] * V
    dpsi = np.deg2rad(c["DPSI_DEG"])
    hold = lambda T: max(c["HOLD_MIN"], c["HOLD_X"] * T)
    L0 = c["T_LEAD"]
    out = {}
    T_acc = 1.875 * (u_c - u_lo) / (c["F_ACC"] * a) if (want("gx_speed") or want("gx_coupled")) else None
    if want("gx_speed"):
        h = hold(T_acc)
        tend = L0 + 2 * (T_acc + h)
        t = np.arange(0, tend, DT_C)
        u, ud, _ = _seq(t, [(L0, T_acc, u_c - u_lo), (L0 + T_acc + h, T_acc, u_lo - u_c)], u_lo)
        z = np.zeros_like(t)
        out["gx_speed"] = dict(t=t, u=u, ud=ud, psi=z, r=z, rd=z, rules=dict(u_lo=u_lo, u_c=u_c, T_acc=T_acc, hold=h))
    if want("gx_turn") or want("gx_eight"):
        r_c = c["F_YAW"] * cap["r_max"](u_c)
    if want("gx_turn"):
        T_turn = 1.875 * dpsi / r_c
        h = hold(T_turn)
        tend = L0 + 2 * (T_turn + h)
        t = np.arange(0, tend, DT_C)
        psi, r, rd = _seq(t, [(L0, T_turn, dpsi), (L0 + T_turn + h, T_turn, -dpsi)], 0.0)
        out["gx_turn"] = dict(t=t, u=np.full_like(t, u_c), ud=np.zeros_like(t), psi=psi, r=r, rd=rd,
                              rules=dict(u_c=u_c, r_c=r_c, T_turn=T_turn, hold=h, radius=u_c / r_c))
    if want("gx_eight"):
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
    if want("gx_coupled"):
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


def generic_tasks(v, cap=None, only=None):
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
    for name, pr in _profiles(cap, only).items():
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
    if "gx_station" in APPLIES[cls] and (only is None or "gx_station" in only):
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


# ========================================================================================== task rule v2 (D0086)
# Capabilities MEASURED by a short fixed capability-trial protocol on the vehicle itself (the truth simulator in open
# water, wall images off, tether on as fitted), instead of computed from the card. The fixed fractions (CAPS) and the
# task profiles are unchanged; only the capability numbers that feed them change. The actuator map used to COMMAND the
# trials is the vehicle's nominal (prior-card) allocation, B / kf / kr / Gd / command bounds: geometry and thruster
# datasheet, never identified hydrodynamics. Every trial is a constant (or two-phase) open-loop command run of fixed
# length; quantities are steady-state means over the last TRIAL["avg_s"] seconds. The grid of runs is the same for
# every vehicle. Water used is reported per trial (path length and time of every run; and of the selected run).
#
#   a_max    load-cell bollard trial: surge force of the full pure-surge command at zero speed on the truth thrust
#            law (jet / Coanda losses included) / weighed m_RB (v1 definition, force now measured)
#   V_max    straight-line trial: full pure-surge command plus a fixed grid of yaw-trim (thr_under, fin) or yaw x sway
#            trims (thr_full); V_max = steady surge speed of the run with the smallest steady |r| L + |v| (L = length)
#   r_max(u) steady-turn trials: surge throttle grid x yaw-command grid (both signs); per yaw level the steady
#            (u_ss, |r_ss|) curve is interpolated at u; r_max(u) = max over yaw levels, min over the two turn
#            directions (both directions are flown by the tasks)
#   alpha(u) yaw-step trials: steady straight run at a throttle grid, then full yaw command for TRIAL["step_s"]; the
#            peak yaw acceleration (0.1 s finite differences) interpolated at the switch-time speed u; min over signs
#            (measured on the whole vehicle: includes added inertia, unlike v1's N / Iz_RB)
#   feasibility: a task whose episode would exceed TRIAL["t_task_max"] s (degenerate capability, e.g. r_max ~ 0) is
#            declared infeasible for that vehicle and not built (task_durations; rule v2)
#   V_omni   (thr_full) translation trials in 16 body directions at full thrust with a yaw-trim grid; V_omni = min
#            over directions of the steady speed of the run with the smallest |r|
TRIAL = dict(T_s=40.0, avg_s=5.0, drift_s=2.0, step_s=3.0, n_throttle=12, throttle_lo=0.1,
             yaw_levels=(0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0), trim=1.0, n_trim=17, n_trim_sway=9, n_fine=9,
             n_fine_sway=5, n_refine=4, n_dirs=16, n_alpha=12, settle_tol=0.02,
             t_task_max=900.0)


def rule_hash_v2():
    """Hash of task rule v2 = the v1 rule (CAPS, TASKS, APPLIES) + the trial protocol (TRIAL)."""
    return hashlib.sha256(json.dumps(dict(CAPS=CAPS, TASKS=TASKS, APPLIES=APPLIES, TRIAL=TRIAL, rule="v2"),
                                     sort_keys=True).encode()).hexdigest()[:16]


def _lp_dir(Bm, kf, kr, d, free_rows=None):
    """Thruster forces f in [-kr, kf] maximising t subject to B f = t d (rows with an all-zero B row are free)."""
    n = Bm.shape[1]
    rows = [j for j in range(3) if np.abs(Bm[j]).max() > 1e-9] if free_rows is None else free_rows
    A = np.hstack([Bm[rows], -np.asarray(d, float)[rows, None]])
    res = linprog(np.r_[np.zeros(n), -1.0], A_eq=A, b_eq=np.zeros(len(rows)),
                  bounds=list(zip(-kr, kf)) + [(0, None)], method="highs")
    if res.status != 0:
        return np.zeros(n)
    return res.x[:n]


def _f2c(f, kf, kr, lo, hi):
    k = np.where(f >= 0, kf, kr)
    return np.clip(np.sign(f) * np.sqrt(np.abs(f) / k), lo, hi)


def _interp_at(xs, ys, x):
    """Linear interpolation of y at x along the (x, y) points sorted by x; NaN if x is outside the range."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    ok = np.isfinite(xs) & np.isfinite(ys)
    xs, ys = xs[ok], ys[ok]
    if len(xs) < 2 or x < xs.min() or x > xs.max():
        return float("nan")
    o = np.argsort(xs)
    return float(np.interp(x, xs[o], ys[o]))


def capability_trials(truth, act, cls=None):
    """Task rule v2: measured capability card of the vehicle simulated by ``truth`` (a hydroid_research.truth.Truth).
    ``act``: the planar Vehicle whose nominal actuator map commands the trials (the prior card: B / kf / kr / Gd,
    cmd bounds, delay). Returns a dict like ``capabilities`` (r_max / alpha callables) plus 'trials' (raw data and
    water used) and 'rule' = 'v2'."""
    import jax.numpy as jnp
    from . import control as C
    from .truth import f1b as FB
    tr = TRIAL
    v = truth.v
    cls = cls or actuation_class(v)
    kind = v.kind
    n = v.n_act
    lo, hi = np.asarray(act.cmd_lo, float), np.asarray(act.cmd_hi, float)
    nT = int(round(tr["T_s"] / DT_C))
    nA = int(round(tr["avg_s"] / DT_C))
    nD = int(round(tr["drift_s"] / DT_C))
    nS = int(round(tr["step_s"] / DT_C))
    tp = truth.params({"env": "ex"})
    from .tasks import SUB
    _, many_T, _ = truth.simulator(n, nT, SUB, C.delay_substeps(v))
    _, many_S, _ = truth.simulator(n, nT + nS, SUB, C.delay_substeps(v))
    x0 = jnp.zeros(6)
    cur0 = jnp.zeros(2)
    water = {}

    def run_const(cmds):              # (B, n) constant commands -> steady (u, v, r), drift, path length
        cm = np.repeat(np.asarray(cmds, float)[:, None, :], nT, 1)
        x = np.asarray(many_T(tp, jnp.asarray(cm), x0, cur0)[0])
        ss = x[:, -nA:, 3:6].mean(1)
        sp = np.hypot(x[:, :, 3], x[:, :, 4])
        drift = np.abs(sp[:, -nD:].mean(1) - sp[:, -2 * nD:-nD].mean(1)) / np.maximum(sp[:, -nA:].mean(1), 1e-6)
        path = np.sum(np.hypot(np.diff(x[:, :, 0], axis=1), np.diff(x[:, :, 1], axis=1)), 1)
        fin = np.all(np.isfinite(x), axis=(1, 2))
        return ss, drift, path, fin

    def log_water(name, path, sel=None):
        water[name] = dict(n_runs=int(len(path)), time_s_each=float(tr["T_s"]),
                           path_m_total=float(np.nansum(path)), path_m_max=float(np.nanmax(path)),
                           path_m_selected=(float(path[sel]) if sel is not None else None))

    out = dict(rule="v2", cls=cls, kind=kind, m_rb=float(v.mrb[0, 0]), Iz_rb=float(v.mrb[2, 2]))
    if kind == "thr":
        Bm = np.asarray(act.params["B"], float)
        kf, kr = np.asarray(act.params["kf"], float), np.asarray(act.params["kr"], float)
        f_s = _lp_dir(Bm, kf, kr, [1.0, 0.0, 0.0])
        f_y = _lp_dir(Bm, kf, kr, [0.0, 0.0, 1.0])
        f_v = _lp_dir(Bm, kf, kr, [0.0, 1.0, 0.0]) if cls == "thr_full" else np.zeros(n)
        fb = lambda f: np.clip(f, -kr, kf)
        c_s = _f2c(f_s, kf, kr, lo, hi)
        # bollard (load cell): truth thrust law at zero relative velocity
        F_b = float(FB.tau_thr(truth.flags, tp, jnp.zeros(3), jnp.asarray(c_s))[0])
        # straight line: full surge + trims
        ks = np.linspace(-tr["trim"], tr["trim"], tr["n_trim"])
        kv = np.linspace(-tr["trim"], tr["trim"], tr["n_trim_sway"]) if cls == "thr_full" else np.zeros(1)
        trims = [(a, b) for a in ks for b in kv]
        cmds = np.array([_f2c(fb(f_s + a * f_y + b * f_v), kf, kr, lo, hi) for a, b in trims])
        mk_cmd = lambda s, a, b, y: _f2c(fb(s * f_s + a * s * f_y + b * s * f_v + y * f_y), kf, kr, lo, hi)
    else:
        kf0 = float(act.params["kf"][0])
        dmax = float(hi[1])
        c_s = np.array([hi[0], 0.0])
        F_b = float(FB.tau_fin(truth.flags, tp, jnp.zeros(3), jnp.asarray(c_s))[0])
        ks = np.linspace(-tr["trim"], tr["trim"], tr["n_trim"])
        trims = [(a, 0.0) for a in ks]
        cmds = np.array([[hi[0], np.clip(a * dmax, lo[1], hi[1])] for a, _ in trims])
        mk_cmd = lambda s, a, b, y: np.array([np.clip(s * hi[0], lo[0], hi[0]), np.clip((a + y) * dmax, lo[1], hi[1])])
    Lb = float(FB.geom_of(v)["length"])

    def pick(cmds):
        ss, drift, path, fin = run_const(cmds)
        score = np.where(fin, Lb * np.abs(ss[:, 2]) + np.abs(ss[:, 1]), np.inf)      # straightest run: |r| L + |v|
        return int(np.argmin(score)), ss, drift, path, fin
    i, ss, drift, path, fin = pick(cmds)
    # refinement stages around the current optimum, each with 1/4 of the previous step (fixed number of runs)
    dk = 2 * tr["trim"] / (tr["n_trim"] - 1)
    for _stage in range(tr["n_refine"]):
        dk = dk / 4
        a0, b0 = trims[i]
        fa = a0 + dk * (np.arange(tr["n_fine"]) - tr["n_fine"] // 2)
        fbv = (b0 + dk * (np.arange(tr["n_fine_sway"]) - tr["n_fine_sway"] // 2)) if kind == "thr" and cls == "thr_full" \
            else np.array([b0])
        trims2 = [(a, b) for a in fa for b in fbv]
        cmds2 = np.array([mk_cmd(1.0, a, b, 0.0) for a, b in trims2])
        j, ss2, drift2, path2_, fin2 = pick(cmds2)
        path = np.r_[path, path2_]
        trims, ss, drift, fin = trims + trims2, np.vstack([ss, ss2]), np.r_[drift, drift2], np.r_[fin, fin2]
        i = len(trims) - len(trims2) + j
    trim = trims[i]
    V_max = float(ss[i, 0])
    log_water("straight", path, i)
    out.update(F_surge=F_b, a_max=F_b / float(v.mrb[0, 0]), V_max=V_max, V_card=float("nan"), V_spec=float("nan"),
               trim=[float(trim[0]), float(trim[1])])
    straight = dict(V_max=V_max, r_ss=float(ss[i, 2]), v_ss=float(ss[i, 1]), drift=float(drift[i]),
                    settled=bool(drift[i] < tr["settle_tol"]), n_nonfinite=int((~fin).sum()))
    # steady turns: throttle grid x yaw levels x sign
    sg = np.linspace(tr["throttle_lo"], 1.0, tr["n_throttle"])
    lines = {}
    cm, keys = [], []
    for sgn in (1.0, -1.0):
        for y in tr["yaw_levels"]:
            for s in sg:
                cm.append(mk_cmd(s, trim[0], trim[1], sgn * y))
                keys.append((sgn, y, s))
    ss_t, dr_t, path_t, fin_t = run_const(np.array(cm))
    for (sgn, y, s), q, f_ in zip(keys, ss_t, fin_t):
        lines.setdefault((sgn, y), []).append((q[0] if f_ else np.nan, abs(q[2]) if f_ else np.nan))
    log_water("turns", path_t)

    flags = {}

    def r_max(u):
        per = []
        for sgn in (1.0, -1.0):
            vals = [_interp_at([a for a, _ in lines[(sgn, y)]], [b for _, b in lines[(sgn, y)]], u)
                    for y in tr["yaw_levels"]]
            vals = [x for x in vals if np.isfinite(x)]
            if not vals:           # u above every turning run's speed: the lowest yaw level at full throttle (flagged)
                l0 = lines[(sgn, tr["yaw_levels"][0])]
                vals = [float(l0[-1][1])]
                flags[f"r_max_extrapolated_u{u:.3f}"] = True
            per.append(max(vals))
        return float(min(per))
    # yaw steps
    sa = np.linspace(tr["throttle_lo"], 1.0, tr["n_alpha"])
    cm2, keys2 = [], []
    for sgn in (1.0, -1.0):
        for s in sa:
            c1 = mk_cmd(s, trim[0], trim[1], 0.0)
            c2 = mk_cmd(s, trim[0], trim[1], sgn * 1.0)
            cm2.append(np.vstack([np.repeat(c1[None], nT, 0), np.repeat(c2[None], nS, 0)]))
            keys2.append((sgn, s))
    x2 = np.asarray(many_S(tp, jnp.asarray(np.array(cm2)), x0, cur0)[0])
    u_sw = x2[:, nT - 1, 3]
    rd = np.diff(x2[:, nT - 1:, 5], axis=1) / DT_C
    pk = np.array([np.nanmax(np.abs(rd_)) if np.all(np.isfinite(rd_)) else np.nan for rd_ in rd])
    path2 = np.sum(np.hypot(np.diff(x2[:, :, 0], axis=1), np.diff(x2[:, :, 1], axis=1)), 1)
    water["yaw_steps"] = dict(n_runs=len(keys2), time_s_each=tr["T_s"] + tr["step_s"], path_m_total=float(np.nansum(path2)),
                              path_m_max=float(np.nanmax(path2)), path_m_selected=None)
    alines = {sgn: ([u for (s_, _), u in zip(keys2, u_sw) if s_ == sgn], [p for (s_, _), p in zip(keys2, pk) if s_ == sgn])
              for sgn in (1.0, -1.0)}

    def alpha(u):
        vals = []
        for sgn in (1.0, -1.0):
            us, ps = alines[sgn]
            a_ = _interp_at(us, ps, u)
            if not np.isfinite(a_):        # u outside the swept range: nearest run
                us_, ps_ = np.asarray(us, float), np.asarray(ps, float)
                ok = np.isfinite(us_) & np.isfinite(ps_)
                a_ = float(ps_[ok][np.argmin(np.abs(us_[ok] - u))]) if ok.any() else 0.0
            vals.append(max(a_, 0.0))
        return float(min(vals))
    # omni (thr_full)
    V_omni = float("nan")
    omni = None
    if kind == "thr" and cls == "thr_full":
        dirs = np.linspace(0, 2 * np.pi, tr["n_dirs"], endpoint=False)
        cm3, keys3 = [], []
        for a_ in dirs:
            f_d = _lp_dir(Bm, kf, kr, [np.cos(a_), np.sin(a_), 0.0])
            for k in ks:
                cm3.append(_f2c(fb(f_d + k * f_y), kf, kr, lo, hi))
                keys3.append(a_)
        ss3, dr3, path3, fin3 = run_const(np.array(cm3))
        keys3 = np.array(keys3)
        sp3 = []
        for a_ in dirs:
            m = keys3 == a_
            sc = np.where(fin3[m], np.abs(ss3[m, 2]), np.inf)
            j = int(np.argmin(sc))
            sp3.append(float(np.hypot(*ss3[m][j, :2])))
        V_omni = float(min(sp3))
        omni = dict(speeds=sp3, dirs_deg=np.rad2deg(dirs).tolist())
        log_water("omni", path3)
    out.update(V_omni=V_omni, r_max=r_max, alpha=alpha)
    out["trials"] = dict(straight=straight, omni=omni, water=water, flags=flags,
                         water_total_m=float(sum(w["path_m_total"] for w in water.values())),
                         water_selected_runs_m=float(sum((w["path_m_selected"] or w["path_m_max"]) for w in water.values())),
                         turn_lines={f"{int(s)}_{y}": l for (s, y), l in lines.items()},
                         yaw_steps=dict(u=u_sw.tolist(), peak_rdot=pk.tolist(), sign=[k[0] for k in keys2]))
    return out


def feasible_tasks(cap):
    """(applicable and feasible task names, durations) under rule v2: APPLIES[cls] with episode length <=
    TRIAL['t_task_max']."""
    d = task_durations(cap)
    ok = [k for k in APPLIES[cap["cls"]] if np.isfinite(d[k]) and d[k] <= TRIAL["t_task_max"]]
    return ok, d
