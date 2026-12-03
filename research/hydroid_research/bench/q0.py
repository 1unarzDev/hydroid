"""MVE-Q0 benchmark gate for the F1 3-DOF backend (hydroid_research.planar), docs/design/mve.md Q0 / sim_architecture §3c.

(a) crane marine6_ref (6-DOF Fossen reference, read-only) restricted to the planar invariant subspace, matched
    coefficients, thrusters through the same allocation geometry. Both RK4 at dt = 0.02 s.
(b) PythonVehicleSimulator (Fossen, git a93d193) REMUS100 and Otter. Their dynamics() code runs unmodified; only
    terms that cannot be expressed in the hydroid model class are neutralised (module-level helpers replaced,
    public attributes re-derived) and the list is written to diagnostics. PVS integrates with forward Euler; we
    run it at dt = 1e-3 and 5e-4 and Richardson-extrapolate (first order) to remove its integrator error.
(c) analytic 1-DOF surge acceleration and braking (closed forms) on each family's card.

Pass rules (mve.md, never loosened): trajectory RMS error <= 1 % of excursion; analytic <= 0.1 %.
Usage: python -m hydroid_research.bench.q0 OUTDIR [--quick]
"""
from __future__ import annotations

import csv
import hashlib
import importlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
import types

import jax
import jax.numpy as jnp
import numpy as np

from hydroid_research import planar as P

TRAJ_TOL = 0.01
ANALYTIC_TOL = 0.001
DT = 0.02           # production truth step (tasks.DT_C / SUB)
HOLD = 0.1          # command hold (control period)
MARINE6 = os.path.expanduser("~/crane_ml/engine/kernels/marine6_ref.py")


# ------------------------------------------------------------------------------------------------ hydroid side
def hyd_sim(v, cmds, cur, x0, dtype):
    """Integrate hydroid_research.planar with commands held per HOLD period (no delay). Returns (T+1, 6) at HOLD rate and
    the per-substep states (sub-sampled to HOLD)."""
    sub = int(round(HOLD / DT))
    ctx = jax.enable_x64(dtype == "float64")
    with ctx:
        f = jnp.float64 if dtype == "float64" else jnp.float32
        p = {k: jnp.asarray(np.asarray(val, float), dtype=f) for k, val in v.params.items()}
        cur = jnp.asarray(cur, dtype=f)

        @jax.jit
        def run(x0, cmds):
            def body(carry, c):
                x, a = carry
                for _ in range(sub):
                    x, a = P.rk4_lag(p, v.kind, x, a, c, cur, DT)
                return (x, a), x
            _, xs = jax.lax.scan(body, (x0, jnp.zeros(cmds.shape[1], f)), cmds)
            return xs
        xs = np.asarray(run(jnp.asarray(x0, f), jnp.asarray(cmds, f)), dtype=float)
    jax.clear_caches()            # each call jits a new closure; keep the shared machine's memory flat
    return np.vstack([np.asarray(x0, float)[None], xs])


def force_vehicle(name, M, mrb, theta_entries, notes=""):
    """Planar vehicle actuated by three unit 'thrusters' along surge/sway/yaw (B = I, k = 1): command
    a = sgn(tau) sqrt|tau| gives tau exactly. Used to inject a prescribed body force."""
    p = dict(M=np.asarray(M, float), Theta=P._theta(theta_entries), B=np.eye(3), kf=np.ones(3), kr=np.ones(3),
             lag=np.zeros(3))
    return P.Vehicle(name, "thr", p, cmd_lo=-np.full(3, 1e9), cmd_hi=np.full(3, 1e9), mrb=np.asarray(mrb, float),
                     mask=np.abs(p["Theta"]) > 0, notes=notes)


def tau_to_cmd(tau):
    return np.sign(tau) * np.sqrt(np.abs(tau))


def theta_entries(M, Dl, Dq, coriolis=True):
    th = {}
    nm = ["u", "v", "r"]
    for i in range(3):
        for j in range(3):
            if Dl[i][j] != 0:
                th[(i, nm[j])] = th.get((i, nm[j]), 0.0) - Dl[i][j]
    for i, b in enumerate(["u|u|", "v|v|", "r|r|"]):
        if Dq[i] != 0:
            th[(i, b)] = th.get((i, b), 0.0) - Dq[i]
    if coriolis:
        for k, val in P.coriolis_theta(np.asarray(M, float)).items():
            th[k] = th.get(k, 0.0) + val
    return th


def traj_errors(ref, hyd):
    """ref, hyd: (T, >=3) [x, y, psi, ...]. RMS position error / max position excursion; RMS heading error / max
    heading excursion; also velocity RMS / max speed."""
    dp = np.hypot(hyd[:, 0] - ref[:, 0], hyd[:, 1] - ref[:, 1])
    exc = np.max(np.hypot(ref[:, 0] - ref[0, 0], ref[:, 1] - ref[0, 1]))
    psi_r = np.unwrap(ref[:, 2])
    dpsi = np.angle(np.exp(1j * (hyd[:, 2] - ref[:, 2])))
    exc_psi = np.max(np.abs(psi_r - psi_r[0]))
    out = dict(pos_rms=float(np.sqrt(np.mean(dp ** 2))), pos_exc=float(exc),
               psi_rms=float(np.sqrt(np.mean(dpsi ** 2))), psi_exc=float(exc_psi))
    out["pos_ratio"] = out["pos_rms"] / out["pos_exc"]
    out["psi_ratio"] = out["psi_rms"] / out["psi_exc"]
    if ref.shape[1] >= 6 and hyd.shape[1] >= 6:
        dv = np.linalg.norm(hyd[:, 3:5] - ref[:, 3:5], axis=1)
        out["vel_ratio"] = float(np.sqrt(np.mean(dv ** 2)) / np.max(np.linalg.norm(ref[:, 3:5], axis=1)))
    out["pass"] = bool(out["pos_ratio"] <= TRAJ_TOL and out["psi_ratio"] <= TRAJ_TOL)
    return out


def piecewise(rng, n_hold, lo, hi, seg=20):
    """Random piecewise-constant levels, a new level every `seg` holds (2 s)."""
    n_seg = int(np.ceil(n_hold / seg))
    lv = rng.uniform(lo, hi, size=(n_seg, len(lo)))
    return np.repeat(lv, seg, axis=0)[:n_hold]


# ------------------------------------------------------------------------------------------------ (a) marine6
def load_marine6():
    spec = importlib.util.spec_from_file_location("marine6_ref_ro", MARINE6)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["marine6_ref_ro"] = mod
    spec.loader.exec_module(mod)
    return mod


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def marine6_cases():
    """Matched planar vehicles. Returns list of (name, hydroid Vehicle, marine6 kwargs, unmapped-term notes)."""
    cases = []
    # ROV: card minus the truth-only |v|r, |r|v coupling (marine6 damping is linear matrix + diagonal quadratic)
    rov = P.bluerov2_heavy()
    lay = [(0.1342, 0.098, 0.7431, -0.6691), (0.1342, -0.0973, 0.7431, 0.6691),
           (-0.1534, 0.0969, -0.6691, -0.7431), (-0.1534, -0.0963, -0.6691, 0.7431)]
    rov_dl = [[13.7, 0, 0], [0, 2.0, 0.4], [0, 0.4, 0.3]]
    rov_dq = [141.0, 217.0, 1.5]
    cases.append(("rov", rov, lay, rov_dl, rov_dq, "|v|r (sway) and |r|v (yaw) coupling dropped: not in marine6"))
    cat = P.catamaran()
    c45 = np.cos(np.pi / 4)
    lay = [(0.343, 0.266, c45, -c45), (0.343, -0.266, c45, c45), (-0.343, 0.266, c45, c45),
           (-0.343, -0.266, c45, -c45)]
    cases.append(("cat", cat, lay, [[6.0, 0, 0], [0, 15.05, 2.0], [0, 1.5, 9.98]], [18.0, 42.5, 19.53],
                  "|v|r and |r|v coupling dropped: not in marine6"))
    out = []
    for name, card, lay, dl, dq, note in cases:
        lay = [(x, y, dx / math.hypot(dx, dy), dy / math.hypot(dx, dy)) for x, y, dx, dy in lay]
        M = card.params["M"]
        v = P.fossen_vehicle(name + "_m6", M, dl, dq, B=P._alloc(lay), kf=card.params["kf"], kr=card.params["kr"],
                             lag=np.zeros(4), mrb=card.mrb)
        # the matched vehicle equals the card except the dropped entries
        diff = card.params["Theta"] - v.params["Theta"]
        dropped = {P.BASIS[k]: float(diff[d, k]) for d in range(3) for k in range(P.K) if abs(diff[d, k]) > 1e-12}
        out.append(dict(name=name, v=v, layout=lay, Dl=np.array(dl, float), Dq=np.array(dq, float),
                        note=note, dropped_vs_card=dropped, kind="thr"))
    # torpedo, Fossen form (card M incl. Y_rdot = N_vdot coupling; diagonal quadratic damping). The card's Prestero
    # maneuvering coefficients (body/fin lift Yuv, Nuv, Yur, Nur) and the fin actuator have no marine6 counterpart.
    tor = P.torpedo()
    out.append(dict(name="torpedo", v=None, M=tor.params["M"], mrb=tor.mrb, Dl=np.diag([2.0, 10.0, 2.0]),
                    Dq=np.array([1.62, 131.0, 94.0]), kind="force",
                    note="Fossen-form torpedo: card M and quadratic damping; Prestero lift terms and the rudder "
                         "actuator are not representable in marine6; body force injected via B = I"))
    return out


def run_marine6(seed, case, m6, dtypes, T_end=60.0):
    rng = np.random.default_rng(seed)
    n_hold = int(round(T_end / HOLD))
    cur = np.array([0.15, -0.1]) * rng.uniform(0.5, 1.5)
    if case["kind"] == "thr":
        v = case["v"]
        cmds = piecewise(rng, n_hold, -0.7 * np.ones(4), 0.7 * np.ones(4))
        M = v.params["M"]
        mrb = v.mrb
        thr = [m6.Thruster(position=[x, y, 0.0], direction=[dx, dy, 0.0], max_forward=kf, max_reverse=kr)
               for (x, y, dx, dy), kf, kr in zip(case["layout"], v.params["kf"], v.params["kr"])]
        kf, kr = v.params["kf"], v.params["kr"]
        fcmd = lambda c: np.where(c >= 0, kf, kr) * c * np.abs(c)
        tau_ext = lambda c: None
    else:
        M, mrb = case["M"], case["mrb"]
        v = force_vehicle("torpedo_m6", M, mrb, theta_entries(M, case["Dl"], case["Dq"]))
        tmax = np.array([8.0, 15.0, 6.0])
        taus = piecewise(rng, n_hold, -tmax, tmax)
        taus[:, 0] = np.abs(taus[:, 0])            # mostly forward
        cmds = tau_to_cmd(taus)
        thr = []
        fcmd = lambda c: None
        tau_ext = lambda c: np.array([c[0] * abs(c[0]), c[1] * abs(c[1]), 0, 0, 0, c[2] * abs(c[2])])
    # marine6 vehicle: planar block from M; other DOFs inert (decoupled in the planar subspace)
    m = mrb[0, 0]
    MA = np.zeros((6, 6))
    idx = [0, 1, 5]
    MA_pl = M - mrb
    for i in range(3):
        for j in range(3):
            MA[idx[i], idx[j]] = MA_pl[i, j]
    MA[2, 2] = MA[3, 3] = MA[4, 4] = 1.0
    Dl6 = np.diag([0, 0, 5.0, 1.0, 1.0, 0])
    for i in range(3):
        for j in range(3):
            Dl6[idx[i], idx[j]] = case["Dl"][i, j]
    Dq6 = np.zeros(6)
    Dq6[[0, 1, 5]] = case["Dq"]
    W = m * m6.G
    par = m6.VehicleParams(mass=m, inertia_cg=np.diag([1.0, 1.0, mrb[2, 2]]), r_g=np.zeros(3), r_b=np.zeros(3),
                           buoyancy=W, added_mass=MA, linear_damping=Dl6, quadratic_damping=Dq6)
    sim = m6.Simulator(par, current_n=[cur[0], cur[1], 0.0], thrusters=thr)
    x0 = np.array([0.0, 0.0, 0.3, 0.2, 0.0, 0.0])
    s = m6.State(np.zeros(3), m6.euler_to_quat(0, 0, x0[2]), np.array([x0[3], x0[4], 0, 0, 0, x0[5]]),
                 np.zeros(len(thr)))
    sub = int(round(HOLD / DT))
    ref = [np.r_[0, 0, x0[2], x0[3:]]]
    nonplanar = 0.0
    for k in range(n_hold):
        c = cmds[k]
        for _ in range(sub):
            s = sim.step(s, DT, tau_ext=tau_ext(c), f_cmd=fcmd(c) if thr else None)
        e = m6.quat_to_euler(s.q)
        nonplanar = max(nonplanar, abs(s.pos[2]), abs(e[0]), abs(e[1]), *np.abs(s.nu[2:5]))
        ref.append(np.r_[s.pos[0], s.pos[1], e[2], s.nu[0], s.nu[1], s.nu[5]])
    ref = np.array(ref)
    errs = {}
    for dtype in dtypes:
        err = traj_errors(ref, hyd_sim(v, cmds, cur, x0, dtype))
        err["nonplanar_max"] = float(nonplanar)
        errs[dtype] = err
    return errs, v


# ------------------------------------------------------------------------------------------------ (b) PVS
def _pvs_sha():
    spec = importlib.util.find_spec("python_vehicle_simulator.vehicles.otter")
    f = os.path.join(os.path.dirname(os.path.dirname(spec.origin)), "GIT_SHA")
    return open(f).read().strip() if os.path.exists(f) else "unknown"


def _math_shim(exp_one):
    sh = types.SimpleNamespace(**{k: getattr(math, k) for k in dir(math) if not k.startswith("_")})
    if exp_one:
        sh.exp = lambda x: 1.0
    return sh


def pvs_remus(Vc, beta_deg):
    """REMUS100 restricted to the planar subspace with mappable terms only. Returns (vehicle, hook, notes)."""
    from python_vehicle_simulator.lib import gnc
    R = importlib.import_module("python_vehicle_simulator.vehicles.remus100")
    veh = R.remus100(V_current=Vc, beta_current=beta_deg)
    zero6 = lambda *a, **k: np.zeros(6)
    R.crossFlowDrag = zero6
    R.forceLiftDrag = zero6
    R.math = _math_shim(exp_one=True)
    hook = {"tau": np.zeros(6)}
    R.gvect = lambda *a: gnc.gvect(*a) - hook["tau"]
    a, b = veh.L / 2, veh.diam / 2
    m = 4 / 3 * math.pi * veh.rho * a * b ** 2
    Ix, Iy = 2 / 5 * m * b ** 2, 1 / 5 * m * (a ** 2 + b ** 2)
    veh.r_bg = np.zeros(3)
    veh.MRB = np.diag([m, m, m, Ix, Iy, Iy])
    veh.M = veh.MRB + veh.MA
    veh.Minv = np.linalg.inv(veh.M)
    notes = ["crossFlowDrag -> 0 (strip integral of (v+xr)|v+xr| is not a finite combination of the basis)",
             "forceLiftDrag -> 0 (drag ~ U_r^2 = u^2+v^2 has a v^2 surge term; lift needs alpha)",
             "math.exp -> 1 in remus100 (linear surge/sway damping scaled by exp(-3 U_r), speed-dependent)",
             "r_bg z 0.02 -> 0 and M_RB rebuilt (CG offset couples sway/yaw into roll: not planar)",
             "propeller and fins off (advance-ratio thrust term, U_rh^2 rudder lift, delta^2 rudder drag, "
             "K_prop roll torque are outside the class); body force injected through the gvect hook"]
    # planar coefficients as PVS computes them: CRB = m2c(MRB, nu_r); CA Munk/coupling entries zeroed by PVS
    # (CA[0][5], CA[1][5], CA[5][0], CA[5][1] = 0) so the planar added-mass Coriolis vanishes; D diagonal.
    M = veh.M[np.ix_([0, 1, 5], [0, 1, 5])]
    mrb = veh.MRB[np.ix_([0, 1, 5], [0, 1, 5])]
    th = theta_entries(mrb, np.diag([veh.M[0, 0] / veh.T_surge, veh.M[1, 1] / veh.T_sway, veh.M[5, 5] / veh.T_yaw]),
                       [0, 0, 0], coriolis=True)
    v = force_vehicle("remus100_pvs", M, mrb, th)

    def restore():
        R.crossFlowDrag, R.forceLiftDrag, R.math, R.gvect = gnc.crossFlowDrag, gnc.forceLiftDrag, math, gnc.gvect
    return veh, hook, v, notes, restore


def pvs_otter(Vc, beta_deg):
    from python_vehicle_simulator.lib import gnc
    O = importlib.import_module("python_vehicle_simulator.vehicles.otter")
    veh = O.otter(V_current=Vc, beta_current=beta_deg)
    O.crossFlowDrag = lambda *a, **k: np.zeros(6)
    m, mp = 55.0, veh.mp
    rg_h = np.array([0.2, 0.0, 0.0])
    veh.rp = np.array([0.05, 0.0, 0.0])
    rg = (m * rg_h + mp * veh.rp) / (m + mp)
    veh.S_rg, veh.H_rg, veh.S_rp = gnc.Smtrx(rg), gnc.Hmtrx(rg), gnc.Smtrx(veh.rp)
    R44, R55, R66 = 0.4 * veh.B, 0.25 * veh.L, 0.25 * veh.L
    Ig_CG = m * np.diag([R44 ** 2, R55 ** 2, R66 ** 2])
    veh.Ig = Ig_CG - m * veh.S_rg @ veh.S_rg - mp * veh.S_rp @ veh.S_rp
    MRB_CG = np.zeros((6, 6))
    MRB_CG[0:3, 0:3] = (m + mp) * np.eye(3)
    MRB_CG[3:6, 3:6] = veh.Ig
    MRB = veh.H_rg.T @ MRB_CG @ veh.H_rg
    veh.MA = -np.diag([-0.1 * m, -1.5 * m, -1.0 * m, -0.2 * veh.Ig[0, 0], -0.8 * veh.Ig[1, 1], -1.7 * veh.Ig[2, 2]])
    veh.M = MRB + veh.MA
    veh.Minv = np.linalg.inv(veh.M)
    D = veh.D.copy()
    D[1, 1] = veh.M[1, 1] / 1.0
    D[5, 5] = veh.M[5, 5] / 1.0
    veh.D = D
    veh.mp = 0.0               # payload weight/moment g_0 -> 0 (its mass and inertia are kept in m_total, Ig)
    notes = ["crossFlowDrag -> 0 (strip integral, not in the basis)",
             "CG and payload z offsets -> 0 (rg_z, rp_z couple planar motion into roll/pitch); M_RB, Ig, M_A, D "
             "rebuilt with PVS formulas",
             "payload restoring g_0 -> 0 (mp = 0 after the inertia build; pitch moment from payload x offset)",
             "hydrostatics G eta vanishes identically in the planar subspace (z = phi = theta = 0)"]
    M = veh.M[np.ix_([0, 1, 5], [0, 1, 5])]
    mrb = MRB[np.ix_([0, 1, 5], [0, 1, 5])]
    th = theta_entries(M, np.diag([D[0, 0], D[1, 1], D[5, 5]]), [0, 0, 10 * D[5, 5]], coriolis=True)
    nmax, nmin = veh.n_max, veh.n_min
    B = np.array([[1.0, 1.0], [0.0, 0.0], [-veh.l1, -veh.l2]])
    p = dict(M=M, Theta=P._theta(th), B=B, kf=np.full(2, veh.k_pos * nmax ** 2), kr=np.full(2, veh.k_neg * nmax ** 2),
             lag=np.full(2, veh.T_n))
    v = P.Vehicle("otter_pvs", "thr", p, cmd_lo=np.full(2, nmin / nmax), cmd_hi=np.ones(2), mrb=mrb,
                  mask=np.abs(p["Theta"]) > 0)

    def restore():
        O.crossFlowDrag = gnc.crossFlowDrag
    return veh, v, notes, restore


def _pvs_integrate(veh, eta0, nu0, u0, ctrl_fn, hook, hook_fn, T_end, dt):
    from python_vehicle_simulator.lib.gnc import attitudeEuler
    eta, nu, ua = eta0.copy(), nu0.copy(), u0.copy()
    n_hold = int(round(T_end / HOLD))
    per = int(round(HOLD / dt))
    out = [np.r_[eta[0], eta[1], eta[5], nu[0], nu[1], nu[5]]]
    np_max = 0.0
    for k in range(n_hold):
        uc = ctrl_fn(k)
        if hook is not None:
            hook["tau"] = hook_fn(k)
        for _ in range(per):
            nu, ua = veh.dynamics(eta, nu.copy(), ua.copy(), uc, dt)
            eta = attitudeEuler(eta.copy(), nu, dt)
        np_max = max(np_max, abs(eta[2]), abs(eta[3]), abs(eta[4]), *np.abs(nu[2:5]))
        out.append(np.r_[eta[0], eta[1], eta[5], nu[0], nu[1], nu[5]])
    return np.array(out), np_max


def run_pvs(name, seed, dtypes, T_end=60.0, dts=(1e-3, 5e-4)):
    rng = np.random.default_rng(seed)
    Vc, beta = rng.uniform(0.1, 0.3), rng.uniform(0, 360)
    n_hold = int(round(T_end / HOLD))
    cur = Vc * np.array([math.cos(math.radians(beta)), math.sin(math.radians(beta))])
    if name == "remus100":
        veh, hook, v, notes, restore = pvs_remus(Vc, beta)
        tmax = np.array([20.0, 6.0, 3.0])
        taus = piecewise(rng, n_hold, -tmax, tmax)
        taus[:, 0] = np.abs(taus[:, 0])
        cmds = tau_to_cmd(taus)
        ctrl = lambda k: np.zeros(3)
        hook_fn = lambda k: np.array([taus[k, 0], taus[k, 1], 0, 0, 0, taus[k, 2]])
        u0 = np.zeros(3)
    else:
        veh, v, notes, restore = pvs_otter(Vc, beta)
        hook = None
        cmds = piecewise(rng, n_hold, np.full(2, 0.6 * veh.n_min / veh.n_max), np.full(2, 0.9))
        ctrl = lambda k: cmds[k] * veh.n_max
        hook_fn = None
        u0 = np.zeros(2)
    x0 = np.array([0.0, 0.0, 0.4, 0.5, 0.0, 0.0])
    eta0 = np.array([0, 0, 0, 0, 0, x0[2]], float)
    nu0 = np.array([x0[3], x0[4], 0, 0, 0, x0[5]], float)
    try:
        r1, np1 = _pvs_integrate(veh, eta0, nu0, u0, ctrl, hook, hook_fn, T_end, dts[0])
        r2, np2 = _pvs_integrate(veh, eta0, nu0, u0, ctrl, hook, hook_fn, T_end, dts[1])
    finally:
        restore()
    ref = 2 * r2 - r1                      # Richardson, first-order Euler
    errs = {}
    for dtype in dtypes:
        err = traj_errors(ref, hyd_sim(v, cmds, cur, x0, dtype))
        err["pvs_euler_richardson_gap"] = traj_errors(ref, r2)["pos_ratio"]
        err["nonplanar_max"] = float(max(np1, np2))
        errs[dtype] = err
    return errs, v, notes


# ------------------------------------------------------------------------------------------------ (c) analytic
def analytic_surge(m, d1, d2, T, t):
    """u(t), x(t) for m u' = T - d1 u - d2 u|u| from rest (T > 0, u >= 0)."""
    if d2 == 0:
        k = d1 / m
        return T / d1 * (1 - np.exp(-k * t)), T / d1 * (t - (1 - np.exp(-k * t)) / k)
    disc = math.sqrt(d1 * d1 + 4 * d2 * T)
    up, um = (-d1 + disc) / (2 * d2), (-d1 - disc) / (2 * d2)
    k = d2 * (up - um) / m
    c = -um / up
    q = c * np.exp(k * t)
    u = (q * up + um) / (1 + q)
    x = um * t + (up - um) / k * (np.log1p(c * np.exp(k * t)) - math.log1p(c))
    return u, x


def analytic_brake(m, d1, d2, u0, t):
    """u(t), x(t) for m u' = -d1 u - d2 u^2 from u0 > 0."""
    if d1 == 0:
        s = 1 + d2 * u0 * t / m
        return u0 / s, m / d2 * np.log(s)
    e = np.exp(-d1 * t / m)
    u = d1 * u0 * e / (d1 + d2 * u0 * (1 - e))
    x = m / d2 * np.log1p(d2 * u0 / d1 * (1 - e)) if d2 > 0 else m * u0 / d1 * (1 - e)
    return u, x


def run_analytic(fam, dtype):
    card = P.FAMILIES[fam]()
    m = card.params["M"][0, 0]
    d1 = -card.params["Theta"][0, P.IDX["u"]]
    d2 = -card.params["Theta"][0, P.IDX["u|u|"]]
    if card.kind == "thr":
        T = float(np.abs(card.params["B"][0]) @ np.where(card.params["B"][0] >= 0, card.params["kf"], card.params["kr"]))
    else:
        T = float(card.params["kf"][0])
    # surge-only vehicle on the card's full M and Theta (v = r = 0 is invariant without sway/yaw force)
    v = force_vehicle(fam + "_surge", card.params["M"], card.mrb,
                      {(d, P.BASIS[k]): card.params["Theta"][d, k] for d in range(3) for k in range(P.K)
                       if card.params["Theta"][d, k] != 0})
    Ufin = (-d1 + math.sqrt(d1 * d1 + 4 * d2 * T)) / (2 * d2) if d2 > 0 else T / d1
    tau_c = m / (d1 + 2 * d2 * Ufin)
    T_acc = round(8 * tau_c / HOLD) * HOLD
    n = int(round(T_acc / HOLD))
    cmds = np.tile(tau_to_cmd(np.array([T, 0.0, 0.0])), (n, 1))
    t = np.arange(n + 1) * HOLD
    hyd = hyd_sim(v, cmds, np.zeros(2), np.zeros(6), dtype)
    ua, xa = analytic_surge(m, d1, d2, T, t)
    res = []
    res.append(dict(case="accel", u_rel=float(np.sqrt(np.mean((hyd[:, 3] - ua) ** 2)) / np.max(ua)),
                    x_rel=float(abs(hyd[-1, 0] - xa[-1]) / xa[-1]),
                    x_rms_rel=float(np.sqrt(np.mean((hyd[:, 0] - xa) ** 2)) / xa[-1]),
                    lateral=float(np.abs(hyd[:, 1:3]).max() + np.abs(hyd[:, 4:6]).max()),
                    T=T, m=m, d1=d1, d2=d2, t_end=T_acc, x_end=float(xa[-1])))
    u0 = card.speeds["deploy"]
    nb = int(round(30.0 / HOLD))
    tb = np.arange(nb + 1) * HOLD
    hyd = hyd_sim(v, np.zeros((nb, 3)), np.zeros(2), np.array([0, 0, 0, u0, 0, 0.0]), dtype)
    ub, xb = analytic_brake(m, d1, d2, u0, tb)
    res.append(dict(case="brake", u_rel=float(np.sqrt(np.mean((hyd[:, 3] - ub) ** 2)) / u0),
                    x_rel=float(abs(hyd[-1, 0] - xb[-1]) / xb[-1]),
                    x_rms_rel=float(np.sqrt(np.mean((hyd[:, 0] - xb) ** 2)) / xb[-1]),
                    lateral=float(np.abs(hyd[:, 1:3]).max() + np.abs(hyd[:, 4:6]).max()),
                    T=0.0, m=m, d1=d1, d2=d2, t_end=30.0, x_end=float(xb[-1])))
    for r in res:
        r["pass"] = bool(max(r["u_rel"], r["x_rel"], r["x_rms_rel"]) <= ANALYTIC_TOL)
    return res


# ------------------------------------------------------------------------------------------------ main
def vehicle_hash(vs):
    h = hashlib.sha256()
    for v in sorted(vs, key=lambda v: v.name):
        h.update(v.name.encode())
        for k in sorted(v.params):
            h.update(k.encode())
            h.update(np.ascontiguousarray(np.asarray(v.params[k], float)).tobytes())
    return h.hexdigest()[:16]


def git_info():
    repo = os.path.expanduser("~/hydroid")
    sha = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", repo, "status", "--porcelain", "--", "hydroid", "tests"],
                                capture_output=True, text=True).stdout.strip())
    return sha, dirty


def main(outdir, quick=False):
    os.makedirs(outdir, exist_ok=True)
    t0, c0 = time.time(), time.process_time()
    seeds = [0, 1] if quick else [0, 1, 2]
    rows, vehicles, notes = [], {}, {}
    m6 = load_marine6()
    dtypes = ["float32", "float64"]
    for case in marine6_cases():
        for s in seeds:
            errs, v = run_marine6(s, case, m6, dtypes)
            vehicles[v.name] = v
            notes[f"marine6/{case['name']}"] = dict(unmapped=case["note"], dropped_vs_card=case.get("dropped_vs_card"))
            for dtype, err in errs.items():
                rows.append(dict(bench="marine6_planar", vehicle=case["name"], seed=s, dtype=dtype, **err))
                print(rows[-1], flush=True)
    for name in ["remus100", "otter"]:
        for s in seeds:
            errs, v, nts = run_pvs(name, s, dtypes, T_end=30.0 if quick else 60.0)
            vehicles[v.name] = v
            notes[f"pvs/{name}"] = nts
            for dtype, err in errs.items():
                rows.append(dict(bench="pvs", vehicle=name, seed=s, dtype=dtype, **err))
                print(rows[-1], flush=True)
    arows = []
    for dtype in ["float32", "float64"]:
        for fam in P.FAMILIES:
            for r in run_analytic(fam, dtype):
                arows.append(dict(bench="analytic_surge", vehicle=fam, dtype=dtype, **r))
                print(arows[-1], flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(os.path.join(outdir, "results_traj.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(outdir, "results_analytic.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(arows[0]))
        w.writeheader()
        w.writerows(arows)
    sha, dirty = git_info()
    traj_pass = all(r["pass"] for r in rows)
    an_pass = all(r["pass"] for r in arows)
    summary = dict(
        traj_worst_pos_ratio={d: max(r["pos_ratio"] for r in rows if r["dtype"] == d) for d in ("float32", "float64")},
        traj_worst_psi_ratio={d: max(r["psi_ratio"] for r in rows if r["dtype"] == d) for d in ("float32", "float64")},
        analytic_worst={d: max(max(r["u_rel"], r["x_rel"], r["x_rms_rel"]) for r in arows if r["dtype"] == d)
                        for d in ("float32", "float64")},
        traj_pass=traj_pass, analytic_pass=an_pass)
    prov = dict(experiment="MVE-Q0", git_sha=sha, dirty=dirty, truth_tier="external references (marine6_ref, "
                "PythonVehicleSimulator) + analytic; not a hydroid truth tier", fidelity_level="F1 (3-DOF) and F0 analytic",
                vehicle_set_hash=vehicle_hash(list(vehicles.values())), vehicles=sorted(vehicles),
                seeds=seeds, cost=dict(wall_s=round(time.time() - t0, 1), cpu_s=round(time.process_time() - c0, 1),
                                       usd=0.0, where="local CPU, nice 15"),
                references=dict(marine6_ref=dict(path=MARINE6, sha256_16=_sha(MARINE6)),
                                python_vehicle_simulator=dict(git=_pvs_sha(),
                                                              url="https://github.com/cybergalactic/PythonVehicleSimulator")),
                dt=DT, hold=HOLD, jax=jax.__version__, numpy=np.__version__, command=" ".join(sys.argv))
    json.dump(prov, open(os.path.join(outdir, "provenance.json"), "w"), indent=1)
    json.dump(dict(summary=summary, mapping_notes=notes), open(os.path.join(outdir, "q0_summary.json"), "w"), indent=1,
              default=str)
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    main(sys.argv[1], quick="--quick" in sys.argv)
