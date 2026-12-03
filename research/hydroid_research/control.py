"""Controller recipes synthesised from a model, and the closed-loop episode simulator.

Recipes (fixed before any method comparison; goal.md §2):
  ctpid : computed-torque PID with model feedforward (thr) / model-scheduled heading + speed loops (fin)
  lqr   : LQR with integral action on the model linearised at the task's nominal velocity, plus model feedforward
  mpc   : nonlinear shooting MPC on the model (lag + delay aware) with a disturbance estimate (offset-free)
  nomodel: PID whose gains are grid-tuned on the truth with no identified model (upper bound for autotuning)

The truth is simulated at dt = DT_C / SUB with RK4; the controller sees the exact state (MVE-0 isolates model error).
"""
from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg as sla

from . import planar as P
from .tasks import DT_C, SUB

LAM_U = 0.01      # effort weight in the episode cost
DEFAULT_RECIPE = "lqr"   # cheapest recipe that is model-sensitive on every family (MVE-Q1); mpc is ~100x costlier
H_MPC = 20        # MPC horizon (control steps)
IT_MPC = 30       # MPC iterations per step
MPC_BLOCK = 1     # move blocking for the LM solver (2 halves the cost but converges worse; MVE-Q1)
IT_LM = 40         # LM iterations per MPC step (default solver; MVE-Q1: max gap <= 1.2 % vs reference)
W_MAX = 3.0       # bound on the MPC decision variable (tanh(3) = 0.995)


def omega_for(v):
    return {"rov": 0.8, "cat": 0.5, "torpedo": 0.6}[v.name]


# --------------------------------------------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------------------------------------------- #
def _rt(psi):
    c, s = jnp.cos(psi), jnp.sin(psi)
    return jnp.array([[c, s], [-s, c]])


def allocate(mp, tau, lo, hi):
    f = mp["Bp"] @ tau
    k = jnp.where(f >= 0, mp["kf"], mp["kr"])
    c = jnp.sign(f) * jnp.sqrt(jnp.abs(f) / k)
    return jnp.clip(c, lo, hi)


def prop_cmd(mp, X, lo, hi):
    k = jnp.where(X >= 0, mp["kf"][0], mp["kr"][0])
    return jnp.clip(jnp.sign(X) * jnp.sqrt(jnp.abs(X) / k), lo, hi)


def _los_psi(x, ref):
    look = jnp.maximum(4.0 * ref[3], 2.0)
    return jnp.where(ref[6] > 0.5, jnp.arctan2(-(x[1] - ref[5]), look), ref[0])


# --------------------------------------------------------------------------------------------------------------- #
# recipes: each is f(mp, g, x, ref, cs) -> (c, cs)
# --------------------------------------------------------------------------------------------------------------- #
def ctpid_thr(mp, g, x, ref, cs, lo, hi):
    if "sh" in g:
        raise NotImplementedError("ctpid/nomodel thr recipes have no speed-heading (sh) mode (GENX-TASKS)")
    Rt = _rt(x[2])
    E = jnp.concatenate([Rt @ (ref[0:2] - x[0:2]), P.wrap(ref[2:3] - x[2:3])])
    nud = jnp.concatenate([Rt @ ref[3:5], ref[5:6]])
    nudd = jnp.concatenate([Rt @ ref[6:8], ref[8:9]])
    nu = x[3:6]
    integ = jnp.clip(cs["I"] + E * DT_C, -g["Ilim"], g["Ilim"])
    alpha = nudd + g["kd"] * (nud - nu) + g["kp"] * E + g["ki"] * integ
    tau = mp["M"] @ alpha - mp["Theta"] @ P.phi(nu)
    return allocate(mp, tau, lo, hi), dict(cs, I=integ)


def lqr_thr(mp, g, x, ref, cs, lo, hi):
    if "sh" in g:
        return _lqr_thr_sh(mp, g, x, ref, cs, lo, hi)
    Rt = _rt(x[2])
    E = jnp.concatenate([Rt @ (ref[0:2] - x[0:2]), P.wrap(ref[2:3] - x[2:3])])
    nud = jnp.concatenate([Rt @ ref[3:5], ref[5:6]])
    nudd = jnp.concatenate([Rt @ ref[6:8], ref[8:9]])
    nu = x[3:6]
    integ = jnp.clip(cs["I"] + E * DT_C, -g["Ilim"], g["Ilim"])
    z = jnp.concatenate([E, nud - nu, integ])
    tau = mp["M"] @ nudd - mp["Theta"] @ P.phi(nud) - g["K"] @ z
    return allocate(mp, tau, lo, hi), dict(cs, I=integ)


def _lqr_thr_sh(mp, g, x, ref, cs, lo, hi):
    """Speed + heading LQR for thruster vehicles (GENX-TASKS "sh" mode: underactuated differential-thrust layouts).
    ref uses the fin layout [psi_d, r_d, r_d_dot, u_d, u_d_dot, ...]. State z = [u - u_d, v, r - r_d, psi - psi_d,
    int(psi - psi_d), int(u - u_d)]; the gain acts on thruster forces directly (lqr_gain), feedforward = pinv(B) of
    the model's inverse dynamics along (u_d, 0, r_d)."""
    nu = x[3:6]
    e_psi = P.wrap(x[2] - ref[0])
    e_u = nu[0] - ref[3]
    integ = jnp.clip(cs["I"] + jnp.array([e_psi, e_u, 0.0]) * DT_C, -g["Ilim"], g["Ilim"])
    z = jnp.array([e_u, nu[1], nu[2] - ref[1], e_psi, integ[0], integ[1]])
    nud = jnp.array([ref[3], 0.0, ref[1]])
    tau_ff = mp["M"] @ jnp.array([ref[4], 0.0, ref[2]]) - mp["Theta"] @ P.phi(nud)
    f = mp["Bp"] @ tau_ff - g["K"] @ z
    k = jnp.where(f >= 0, mp["kf"], mp["kr"])
    c = jnp.clip(jnp.sign(f) * jnp.sqrt(jnp.abs(f) / k), lo, hi)
    return c, dict(cs, I=integ)


def _speed_loop(mp, g, x, ref, cs):
    nu = x[3:6]
    eu = ref[3] - nu[0]
    Iu = jnp.clip(cs["Iu"] + eu * DT_C, -g["Ilim_u"], g["Ilim_u"])
    a = ref[4] + g["ku"] * eu + g["kiu"] * Iu
    X = mp["M"][0, 0] * a - (mp["Theta"] @ P.phi(nu))[0]
    return X, Iu


def ctpid_fin(mp, g, x, ref, cs, lo, hi):
    nu = x[3:6]
    X, Iu = _speed_loop(mp, g, x, ref, cs)
    psid = _los_psi(x, ref)
    e = P.wrap(psid - x[2])
    Ip = jnp.clip(cs["I"][0] + e * DT_C, -g["Ilim_p"], g["Ilim_p"])
    rd = ref[1] * (1 - ref[6])
    alpha = ref[2] * (1 - ref[6]) + g["kd"] * (rd - nu[2]) + g["kp"] * e + g["ki"] * Ip
    Nreq = mp["M"][2, 2] * alpha - (mp["Theta"] @ P.phi(nu))[2]
    uu = nu[0] * jnp.abs(nu[0])
    delta = Nreq / (mp["Gd"][2] * jnp.where(jnp.abs(uu) < 0.05, 0.05, uu))
    c = jnp.array([prop_cmd(mp, X, lo[0], hi[0]), jnp.clip(delta, lo[1], hi[1])])
    return c, dict(cs, I=cs["I"].at[0].set(Ip), Iu=Iu)


def lqr_fin(mp, g, x, ref, cs, lo, hi):
    nu = x[3:6]
    X, Iu = _speed_loop(mp, g, x, ref, cs)
    psid = _los_psi(x, ref)
    e = P.wrap(x[2] - psid)
    Ip = jnp.clip(cs["I"][0] + e * DT_C, -g["Ilim_p"], g["Ilim_p"])
    z = jnp.array([nu[1], nu[2] - ref[1] * (1 - ref[6]), e, Ip])
    delta = -(g["K"] @ z)[0]
    c = jnp.array([prop_cmd(mp, X, lo[0], hi[0]), jnp.clip(delta, lo[1], hi[1])])
    return c, dict(cs, I=cs["I"].at[0].set(Ip), Iu=Iu)


def nomodel_thr(mp, g, x, ref, cs, lo, hi):
    """PID in force units: ctpid structure on the no-model card (nomodel_model: M = s * M_RB, Theta = 0, datasheet
    thrust gains), gains grid-tuned on the truth (tune_nomodel). In "sh" mode (GENX-G0) a speed + heading PID."""
    if "sh" in g:
        return _nomodel_thr_sh(mp, g, x, ref, cs, lo, hi)
    return ctpid_thr(mp, g, x, ref, cs, lo, hi)


def _nomodel_thr_sh(mp, g, x, ref, cs, lo, hi):
    """GENX-G0 no-model baseline for underactuated thruster vehicles (sh mode, fin reference layout): PI on surge speed
    and PID on heading in acceleration units, scaled to forces by the no-model card (M = s * M_RB, Theta = 0), plus the
    reference's acceleration feedforward; tau = (X, 0, N) allocated by pinv(B) of the datasheet thrusters. Gains from
    omega = omega_for(v) * a (nomodel_gains): speed kd-loop 2 omega, integral omega^2; heading kp omega^2, kd 2 omega,
    ki 0.3 omega^3 (the ctpid structure, so it shares the nomodel grid a = omega scale, b = mass scale)."""
    nu = x[3:6]
    eu = ref[3] - nu[0]
    e = P.wrap(ref[0] - x[2])
    Iu = jnp.clip(cs["Iu"] + eu * DT_C, -g["Ilim"][0], g["Ilim"][0])
    integ = jnp.clip(cs["I"] + jnp.array([0.0, 0.0, e]) * DT_C, -g["Ilim"], g["Ilim"])
    a_u = ref[4] + g["kd"][0] * eu + g["kp"][0] * Iu
    a_r = ref[2] + g["kd"][2] * (ref[1] - nu[2]) + g["kp"][2] * e + g["ki"][2] * integ[2]
    tau = mp["M"] @ jnp.array([a_u, 0.0, a_r])
    return allocate(mp, tau, lo, hi), dict(cs, I=integ, Iu=Iu)


def nomodel_fin(mp, g, x, ref, cs, lo, hi):
    nu = x[3:6]
    eu = ref[3] - nu[0]
    Iu = jnp.clip(cs["Iu"] + eu * DT_C, -g["Ilim_u"], g["Ilim_u"])
    X = g["s"] * (g["ku_f"] * eu + g["kiu_f"] * Iu) + g["xff"] * ref[3] * jnp.abs(ref[3])
    psid = _los_psi(x, ref)
    e = P.wrap(psid - x[2])
    Ip = jnp.clip(cs["I"][0] + e * DT_C, -g["Ilim_p"], g["Ilim_p"])
    delta = -g["s"] * (g["kp_f"] * e - g["kd_f"] * nu[2] + g["ki_f"] * Ip)
    c = jnp.array([prop_cmd(mp, X, lo[0], hi[0]), jnp.clip(delta, lo[1], hi[1])])
    return c, dict(cs, I=cs["I"].at[0].set(Ip), Iu=Iu)


# ---------------------------------------------------------------- MPC
def _model_step(mp, kind, x, a, c, dhat):
    """Model prediction over one control period; actuator lag solved exactly at the RK4 stage times."""
    a_h = c + (a - c) * jnp.exp(-0.5 * DT_C / mp["lag"])
    a_f = c + (a - c) * jnp.exp(-DT_C / mp["lag"])
    acc_d = jnp.linalg.solve(mp["M"], dhat)

    def der(xx, aa):
        return P.deriv(mp, kind, xx, aa, jnp.zeros(2)).at[3:6].add(acc_d)
    k1 = der(x, a); k2 = der(x + 0.5 * DT_C * k1, a_h); k3 = der(x + 0.5 * DT_C * k2, a_h); k4 = der(x + DT_C * k3, a_f)
    return x + DT_C / 6 * (k1 + 2 * k2 + 2 * k3 + k4), a_f


def _stage_cost(kind, g, x, ref):
    if kind == "thr" and "sh" in g:          # GENX-TASKS speed-heading mode (fin reference layout, no LOS)
        return (ref[3] - x[3]) ** 2 / g["su"] ** 2 + P.wrap(ref[0] - x[2]) ** 2 / g["spsi"] ** 2
    if kind == "thr":
        ep = ref[0:2] - x[0:2]
        return (ep @ ep) / g["sp"] ** 2 + P.wrap(ref[2] - x[2]) ** 2 / g["spsi"] ** 2
    eu = (ref[3] - x[3]) ** 2 / g["su"] ** 2
    head = P.wrap(ref[0] - x[2]) ** 2 / g["spsi"] ** 2
    lat = (x[1] - ref[5]) ** 2 / g["sp"] ** 2 + 0.05 * x[2] ** 2 / g["spsi"] ** 2
    return eu + jnp.where(ref[6] > 0.5, lat, head)


def _stage_res(kind, g, x, ref):
    """Residual vector whose squared norm is _stage_cost (used by the Gauss-Newton/LM MPC solver)."""
    if kind == "thr" and "sh" in g:
        return jnp.stack([(ref[3] - x[3]) / g["su"], P.wrap(ref[0] - x[2]) / g["spsi"], 0.0 * x[3]])
    if kind == "thr":
        ep = ref[0:2] - x[0:2]
        return jnp.concatenate([ep / g["sp"], P.wrap(ref[2:3] - x[2:3]) / g["spsi"]])
    los = ref[6] > 0.5
    eu = (ref[3] - x[3]) / g["su"]
    head = P.wrap(ref[0] - x[2]) / g["spsi"]
    lat = (x[1] - ref[5]) / g["sp"]
    return jnp.stack([eu, jnp.where(los, lat, head), jnp.where(los, jnp.sqrt(0.05) * x[2] / g["spsi"], 0.0)])


def stage_residual(kind, g, x, ref):
    """Public residual-vector form of the task stage cost: sum(r**2) == _stage_cost(kind, g, x, ref)
    (the effort term LAM_U * mean(c**2) is separate)."""
    return _stage_res(kind, g, x, ref)


def mpc_make(kind, lo, hi, delay_c, solver="lm", iters=None, block=None):
    """Shooting MPC. solver="lm": Levenberg-Marquardt on the stage residuals (default since 2026-12-01; the Adam
    solver with 30 iterations sat 30 %-1000 % above a 400-iteration reference, DIAG-0). solver="adam": the draft's
    first-order solver. ``iters`` defaults to IT_LM / IT_MPC. The effort weight inside the MPC objective is
    g["lam_mpc"] (task-cost effort weight LAM_U is separate)."""
    lo, hi = jnp.asarray(lo), jnp.asarray(hi)
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    # Quadratic-law channels (thrusters, fin propeller) have d(a|a|)/da = 0 at a = 0: started at w = 0 the gradient
    # was exactly zero and the MPC never left zero command (fixed 2026-12-01). Those channels use a smooth signed
    # square root of tanh(w) (thrust ~ linear in tanh(w)) and are nudged off the exact zero before each solve.
    quad = jnp.ones(lo.shape[0], bool) if kind == "thr" else jnp.arange(lo.shape[0]) == 0

    def to_cmd(w):
        t = jnp.tanh(w)
        sq = t / (t * t + 1e-6) ** 0.25
        return mid + half * jnp.where(quad, sq, t)

    n_u = lo.shape[0]
    blk = MPC_BLOCK if block is None else block      # move blocking: one decision per `blk` control periods
    nb = H_MPC // blk

    def expand(wf):
        return jnp.repeat(wf.reshape(nb, n_u), blk, axis=0)

    def residuals(wf, mp, g, x, a, buf, dhat, refs):
        cs_ = to_cmd(expand(wf))
        seq = jnp.concatenate([buf, cs_], 0)[:H_MPC] if delay_c > 0 else cs_

        def body(carry, inp):
            xx, aa = carry
            c, r = inp
            xx, aa = _model_step(mp, kind, xx, aa, c, dhat)
            return (xx, aa), _stage_res(kind, g, xx, r)
        _, rs = jax.lax.scan(body, (x, a), (seq, refs))
        return jnp.concatenate([rs.reshape(-1), jnp.sqrt(g["lam_mpc"] / n_u) * cs_.reshape(-1)])

    def rollout_cost(w, mp, g, x, a, buf, dhat, refs):
        """w: full (H_MPC, n) command parameters (block-constant when produced by the LM solver)."""
        r = residuals(w[::blk].reshape(-1), mp, g, x, a, buf, dhat, refs)
        return jnp.sum(r * r)

    grad = jax.grad(rollout_cost)
    jac = jax.jacfwd(residuals)
    n_it = iters if iters is not None else (IT_LM if solver == "lm" else IT_MPC)

    def lm_solve(w, mp, g, x, a, buf, dhat, refs):
        wf = w[::blk].reshape(-1)
        r0 = residuals(wf, mp, g, x, a, buf, dhat, refs)

        def it(carry, _):
            wf, r, mu = carry
            J = jac(wf, mp, g, x, a, buf, dhat, refs)
            JtJ = J.T @ J
            step = jnp.linalg.solve(JtJ + mu * (jnp.diag(jnp.diag(JtJ)) + 1e-6 * jnp.eye(JtJ.shape[0])), -J.T @ r)
            wn = jnp.clip(wf + step, -W_MAX, W_MAX)
            rn = residuals(wn, mp, g, x, a, buf, dhat, refs)
            ok = jnp.sum(rn * rn) < jnp.sum(r * r)
            return (jnp.where(ok, wn, wf), jnp.where(ok, rn, r), jnp.where(ok, mu / 3, mu * 4)), None
        (wf, _, _), _ = jax.lax.scan(it, (wf, r0, jnp.asarray(1e-2, wf.dtype)), None, length=n_it)
        return expand(wf)

    def ctrl(mp, g, x, refs, cs):
        # disturbance estimate (offset-free): compare measured nu with last one-step prediction
        dhat = jnp.clip(cs["dhat"] + g["gam"] * (mp["M"] @ (x[3:6] - cs["xpred"][3:6])) / DT_C, -g["dmax"], g["dmax"])
        dhat = jnp.where(cs["k"] > 0, dhat, cs["dhat"])
        w = jnp.concatenate([cs["w"][1:], cs["w"][-1:]], 0)
        # keep quadratic channels off the exact zero where the gradient vanishes (Adam then moves freely)
        w = jnp.where(quad & (jnp.abs(w) < 1e-3), 1e-3, w)
        if solver == "lm":
            w = lm_solve(w, mp, g, x, cs["a"], cs["buf"], dhat, refs)
        else:
            m = jnp.zeros_like(w); s = jnp.zeros_like(w)

            def it(carry, i):
                w, m, s = carry
                gr = grad(w, mp, g, x, cs["a"], cs["buf"], dhat, refs)
                m = 0.9 * m + 0.1 * gr
                s = 0.999 * s + 0.001 * gr * gr
                mh = m / (1 - 0.9 ** (i + 1)); sh = s / (1 - 0.999 ** (i + 1))
                # clip: a saturated tanh has ~zero gradient and a warm-started w deep in saturation never came back
                return (jnp.clip(w - g["lr"] * mh / (jnp.sqrt(sh) + 1e-8), -W_MAX, W_MAX), m, s), None
            (w, _, _), _ = jax.lax.scan(it, (w, m, s), jnp.arange(n_it))
        c = to_cmd(w[0])
        applied = cs["buf"][0] if delay_c > 0 else c
        xpred, a_next = _model_step(mp, kind, x, cs["a"], applied, dhat)
        buf = jnp.concatenate([cs["buf"][1:], c[None]], 0) if delay_c > 0 else cs["buf"]
        return c, dict(cs, w=w, dhat=dhat, xpred=xpred, a=a_next, buf=buf, k=cs["k"] + 1)
    ctrl.rollout_cost, ctrl.to_cmd, ctrl.grad, ctrl.lm_solve = rollout_cost, to_cmd, grad, lm_solve  # diagnostics
    return ctrl


# --------------------------------------------------------------------------------------------------------------- #
# gains
# --------------------------------------------------------------------------------------------------------------- #
def _care(A, B, Q, R):
    """LQR gain; returns NaN gains if the Riccati solve fails (the episode then reports non-finite)."""
    try:
        X = sla.solve_continuous_are(A, B, Q, R)
        return np.linalg.solve(R, B.T @ X)
    except (ValueError, np.linalg.LinAlgError):
        return np.full((B.shape[1], A.shape[0]), np.nan)


def lqr_gain(v, mp, task, tname, r_scale=1.0, vel_weight=1.0):
    U = v.speeds["pool"]
    if v.kind == "thr" and task.get("sh"):
        return _lqr_gain_thr_sh(v, mp, task, r_scale, vel_weight)
    if v.kind == "thr":
        # GENX-TASKS: generic tasks carry their linearisation speed; the four legacy names keep the fixed table
        u0 = task["lqr_u0"] if "lqr_u0" in task else \
            {"station": 0.0, "step": 0.3 * U, "eight": U, "line_fast": v.speeds["deploy"]}[tname]
        nu0 = jnp.array([u0, 0.0, 0.0])
        J = np.asarray(jax.jacfwd(lambda n: mp["Theta"] @ P.phi(n))(nu0))
        Minv = np.linalg.inv(np.asarray(mp["M"]))
        A = np.zeros((9, 9)); B = np.zeros((9, 3))
        A[0:3, 3:6] = np.eye(3); A[3:6, 3:6] = Minv @ J; A[6:9, 0:3] = np.eye(3)
        B[3:6] = Minv
        sp, spsi = task["sp"], task["spsi"]
        q = np.array([1 / sp**2, 1 / sp**2, 1 / spsi**2])
        Q = np.diag(np.concatenate([q, 0.2 * vel_weight * q / omega_for(v) ** 2, 0.05 * q * omega_for(v) ** 2]))
        tmax = np.abs(np.asarray(mp["B"])) @ np.asarray(mp["kr"])
        R = r_scale * np.diag(1.0 / (0.3 * tmax) ** 2)
        K = _care(A, -B, Q, R)          # z_dot = A z + (-M^-1) tau_fb  =>  tau_fb = -K z (fixed: draft had +K z)
        return dict(K=jnp.asarray(K))
    u0 = task["lqr_u0"] if "lqr_u0" in task else task["ref"][0, 3]     # GENX-TASKS: generic tasks carry u0
    nu0 = jnp.array([u0, 0.0, 0.0])
    J = np.asarray(jax.jacfwd(lambda n: mp["Theta"] @ P.phi(n))(nu0))
    Minv = np.linalg.inv(np.asarray(mp["M"]))
    Avr = (Minv @ J)[1:3, 1:3]
    Bvr = (Minv @ np.asarray(mp["Gd"]))[1:3] * u0 * abs(u0)
    A = np.zeros((4, 4)); B = np.zeros((4, 1))
    A[0:2, 0:2] = Avr; A[2, 1] = 1.0; A[3, 2] = 1.0
    B[0:2, 0] = Bvr
    spsi = task["spsi"]
    Q = np.diag([0.1 / u0**2, vel_weight, 1 / spsi**2, 0.05 / spsi**2])
    R = r_scale * np.array([[1 / 0.35**2]])
    return dict(K=jnp.asarray(_care(A, B, Q, R)))


def _lqr_gain_thr_sh(v, mp, task, r_scale=1.0, vel_weight=1.0):
    """Gain of _lqr_thr_sh: z = [e_u, v, e_r, e_psi, I_psi, I_u], input = thruster forces (n), linearised at
    (lqr_u0, 0, 0). Weights mirror the fin LQR (heading 1/spsi^2, its integral 0.05/spsi^2, yaw-rate error
    vel_weight, sway 0.1/u0^2) plus speed 1/su^2 and its integral 0.05/su^2; R = r_scale / (0.3 kr)^2 per thruster."""
    u0 = float(task["lqr_u0"])
    J = np.asarray(jax.jacfwd(lambda n: mp["Theta"] @ P.phi(n))(jnp.array([u0, 0.0, 0.0])))
    Minv = np.linalg.inv(np.asarray(mp["M"]))
    Bt = np.asarray(mp["B"])
    A = np.zeros((6, 6)); Bm = np.zeros((6, Bt.shape[1]))
    A[0:3, 0:3] = Minv @ J; A[3, 2] = 1.0; A[4, 3] = 1.0; A[5, 0] = 1.0
    Bm[0:3] = Minv @ Bt
    su, spsi = task["su"], task["spsi"]
    Q = np.diag([1 / su**2, 0.1 / max(u0, 0.1)**2, vel_weight, 1 / spsi**2, 0.05 / spsi**2, 0.05 / su**2])
    R = r_scale * np.diag(1.0 / (0.3 * np.asarray(mp["kr"])) ** 2)
    return dict(K=jnp.asarray(_care(A, Bm, Q, R)))


def base_gains(v, task):
    w = omega_for(v)
    g = dict(sp=task["sp"], spsi=task["spsi"], su=task.get("su", 0.05), gam=0.3, lr=0.15, lam_mpc=LAM_U * 10)
    if task.get("sh"):
        g["sh"] = 1.0                       # GENX-TASKS speed-heading mode marker (key presence is what matters)
    if v.kind == "thr":
        g.update(kp=jnp.full(3, w * w), kd=jnp.full(3, 2 * w), ki=jnp.full(3, 0.3 * w**3), Ilim=jnp.full(3, 2.0))
        tmax = np.abs(np.asarray(v.params["B"])) @ np.asarray(v.params["kf"])
        g["dmax"] = jnp.asarray(0.5 * tmax)
    else:
        g.update(kp=w * w, kd=2 * w, ki=0.3 * w**3, ku=1.0, kiu=0.3, Ilim_p=1.0, Ilim_u=2.0,
                 dmax=jnp.array([5.0, 20.0, 5.0]))
    return g


# --------------------------------------------------------------------------------------------------------------- #
# episode
# --------------------------------------------------------------------------------------------------------------- #
def delay_steps(v):
    """Command delay in control periods, as seen by the model-based recipes (MPC buffer)."""
    return int(round(v.delay_s / DT_C))


def delay_substeps(v):
    """Command delay of the truth in integration substeps. The draft rounded the truth delay to whole control
    periods, which silently dropped the 0.04 s delays of the ROV and torpedo (fixed 2026-12-01)."""
    return int(round(v.delay_s / (DT_C / SUB)))


def make_episode(v, recipe, traj=False, noisy=False):
    """Returns jit f(tp, mp, g, ref, cur, x0[, noise]) -> (mean stage cost, any_nonfinite[, xs (T,6), cmds (T,n)]).
    tp = truth params, mp = model params (prep_model / nomodel_model), g = gains. With ``noisy`` the controller sees
    x + noise[k] (noise (T, 6), e.g. tasks.variant); the cost is always on the true state."""
    kind, lo, hi = v.kind, jnp.asarray(v.cmd_lo), jnp.asarray(v.cmd_hi)
    dc = delay_steps(v)
    D = delay_substeps(v)
    dct, rem = D // SUB, D % SUB
    n = v.n_act
    if recipe == "mpc":
        ctrl_mpc = mpc_make(kind, lo, hi, dc)
    fn = {("thr", "ctpid"): ctpid_thr, ("thr", "lqr"): lqr_thr, ("thr", "nomodel"): nomodel_thr,
          ("fin", "ctpid"): ctpid_fin, ("fin", "lqr"): lqr_fin, ("fin", "nomodel"): nomodel_fin}.get((kind, recipe))
    if recipe != "mpc" and fn is None:
        raise ValueError(f"unknown recipe {recipe!r} for kind {kind!r}")

    def episode(tp, mp, g, ref, cur, x0, noise=None):
        T = ref.shape[0]
        noise = jnp.zeros((T, 6), x0.dtype) if noise is None else noise
        refpad = jnp.concatenate([ref, jnp.repeat(ref[-1:], H_MPC + 1, 0)], 0)
        cs = dict(I=jnp.zeros(3), Iu=0.0, w=jnp.zeros((H_MPC, n)), dhat=jnp.zeros(3), xpred=x0,
                  a=jnp.zeros(n), buf=jnp.zeros((max(dc, 1), n)), k=0)
        hist0 = jnp.zeros((dct + 1, n))          # last dct+1 commands, oldest first

        def step(carry, k):
            x, a, hist, cs = carry
            r = refpad[k]
            xm = x + noise[k]
            if recipe == "mpc":
                refs = jax.lax.dynamic_slice_in_dim(refpad, k + 1, H_MPC, 0)
                c, cs = ctrl_mpc(mp, g, xm, refs, cs)
            else:
                c, cs = fn(mp, g, xm, r, cs, lo, hi)
            full = jnp.concatenate([hist, c[None]], 0)       # (dct+2, n)
            for j in range(SUB):
                applied = full[-2 - dct] if j < rem else full[-1 - dct]
                x, a = P.rk4_lag(tp, kind, x, a, applied, cur[k], DT_C / SUB)
            hist = full[1:]
            stage = _stage_cost(kind, g, x, refpad[k + 1]) + LAM_U * jnp.sum(c ** 2) / n
            bad = ~jnp.all(jnp.isfinite(x))
            xo = x
            x = jnp.where(bad, x0, x)
            return (x, a, hist, cs), (jnp.where(bad, 1e4, jnp.minimum(stage, 1e4)), bad, xo, c)
        _, (st, bad, xs, cmds) = jax.lax.scan(step, (x0, jnp.zeros(n), hist0, cs), jnp.arange(T))
        if traj:
            return jnp.mean(st), jnp.any(bad), xs, cmds
        return jnp.mean(st), jnp.any(bad)
    if noisy:
        return jax.jit(episode)
    return jax.jit(lambda tp, mp, g, ref, cur, x0: episode(tp, mp, g, ref, cur, x0))


# --------------------------------------------------------------------------------------------------------------- #
# recipe hyperparameters (tuned once per vehicle x task with the ORACLE model, then frozen; MVE-Q1)
# --------------------------------------------------------------------------------------------------------------- #
HYPER = {  # two multiplicative hyperparameters per recipe and their log-grid ranges
    "ctpid": (("bandwidth", 0.1, 32.0), ("integral", 1e-3, 10.0)),
    "lqr": (("R_scale", 1e-6, 100.0), ("vel_weight", 1e-3, 1e4)),
    "mpc": (("effort", 1e-2, 1e3), ("dist_gain", 3e-3, 3.0)),
    "nomodel": (("bandwidth", 0.1, 128.0), ("force_scale", 0.1, 128.0)),
}


def hyper_grid(recipe, n):
    (_, a0, a1), (_, b0, b1) = HYPER[recipe]
    A = np.geomspace(a0, a1, n)
    B = np.geomspace(b0, b1, n)
    return [(a, b) for a in A for b in B]


def recipe_setup(v, mp, task, tname, recipe, h):
    """(model params for the controller, gains) for recipe with hyperparameters h = (h1, h2). For model-based
    recipes ``mp`` is the identified model M-hat (prep_model); nomodel ignores it."""
    h1, h2 = float(h[0]), float(h[1])
    if recipe == "nomodel":
        if v.kind == "thr":
            return nomodel_model(v, h2), nomodel_gains(v, task, h1)
        return nomodel_model(v), nomodel_gains(v, task, h1, h2)
    g = base_gains(v, task)
    w = omega_for(v) * (h1 if recipe == "ctpid" else 1.0)
    if recipe == "ctpid":
        if v.kind == "thr":
            g.update(kp=jnp.full(3, w * w), kd=jnp.full(3, 2 * w), ki=jnp.full(3, 0.3 * w**3 * h2))
        else:
            g.update(kp=w * w, kd=2 * w, ki=0.3 * w**3 * h2, ku=1.0 * h1, kiu=0.3 * h1 * h2)
    elif recipe == "lqr":
        g.update(lqr_gain(v, mp, task, tname, r_scale=h1, vel_weight=h2))
    elif recipe == "mpc":
        g.update(lam_mpc=LAM_U * 10 * h1, gam=min(0.3 * h2, 1.0))
    else:
        raise ValueError(recipe)
    return mp, g


def nomodel_model(v, s_mass=1.0):
    """The no-identified-model card: weighed M_RB (scaled), no hydrodynamic coefficients, datasheet actuator gains
    (taken as the card values; the actuator datasheet is not part of what identification estimates)."""
    p = {k: np.array(val, dtype=float, copy=True) for k, val in v.params.items()}
    p["M"] = s_mass * np.asarray(v.mrb, float)
    p["Theta"] = np.zeros_like(p["Theta"])
    return prep_model(v, p)


def nomodel_gains(v, task, s_omega=1.0, s_gain=1.0):
    """thr: base PID gains at omega * s_omega (force scale enters via nomodel_model's s_mass).
    fin: heading/speed PID in actuator units scaled by s_omega (heading) and s_gain (speed)."""
    g = base_gains(v, task)
    w = omega_for(v) * s_omega
    if v.kind == "thr":
        g.update(kp=jnp.full(3, w * w), kd=jnp.full(3, 2 * w), ki=jnp.full(3, 0.3 * w**3))
        return g
    g.update(s=1.0, kp_f=s_omega * 1.0, kd_f=s_omega * 1.0, ki_f=s_omega * 0.1,
             ku_f=s_gain * float(v.params["kf"][0]), kiu_f=s_gain * 0.3 * float(v.params["kf"][0]), xff=0.0)
    return g


NOMODEL_GRID = dict(a=(0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.5, 6.0), b=(0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0))


def tune_nomodel(v, task, tp, episode=None, grid=NOMODEL_GRID):
    """Grid-tune the no-model PID on the TRUTH (an upper bound for any autotuner). thr: a = omega scale, b = mass
    scale; fin: a = heading gain scale, b = speed gain scale. Returns (mp, g, cost, (a, b))."""
    ep = episode or make_episode(v, "nomodel")
    ref, cur, x0 = jnp.asarray(task["ref"]), jnp.asarray(task["cur"]), jnp.asarray(task["x0"])
    best = (np.inf, None, None, None)
    for a in grid["a"]:
        for b in grid["b"]:
            if v.kind == "thr":
                mp, g = nomodel_model(v, b), nomodel_gains(v, task, a)
            else:
                mp, g = nomodel_model(v), nomodel_gains(v, task, a, b)
            cost, bad = ep(tp, mp, g, ref, cur, x0)
            cost = float(cost)
            if not bool(bad) and cost < best[0]:
                best = (cost, mp, g, (a, b))
    return best[1], best[2], best[0], best[3]


def prep_model(v, p):
    mp = P.to_jax(p)
    if v.kind == "thr":
        mp["Bp"] = jnp.linalg.pinv(mp["B"])
    return mp
