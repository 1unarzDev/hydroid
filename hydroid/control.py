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
H_MPC = 20        # MPC horizon (control steps)
IT_MPC = 30       # MPC iterations per step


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
    Rt = _rt(x[2])
    E = jnp.concatenate([Rt @ (ref[0:2] - x[0:2]), P.wrap(ref[2:3] - x[2:3])])
    nud = jnp.concatenate([Rt @ ref[3:5], ref[5:6]])
    nudd = jnp.concatenate([Rt @ ref[6:8], ref[8:9]])
    nu = x[3:6]
    integ = jnp.clip(cs["I"] + E * DT_C, -g["Ilim"], g["Ilim"])
    z = jnp.concatenate([E, nud - nu, integ])
    tau = mp["M"] @ nudd - mp["Theta"] @ P.phi(nud) + g["K"] @ z
    return allocate(mp, tau, lo, hi), dict(cs, I=integ)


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
    """PID in force units with gains s * M_RB * (omega-scaled), no Theta, datasheet thrust gains."""
    return ctpid_thr(mp, g, x, ref, cs, lo, hi)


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
    a = P.lag_update(mp, a, c, DT_C)

    def der(xx):
        d = P.deriv(mp, kind, xx, a, jnp.zeros(2))
        return d.at[3:6].add(jnp.linalg.solve(mp["M"], dhat))
    k1 = der(x); k2 = der(x + 0.5 * DT_C * k1); k3 = der(x + 0.5 * DT_C * k2); k4 = der(x + DT_C * k3)
    return x + DT_C / 6 * (k1 + 2 * k2 + 2 * k3 + k4), a


def _stage_cost(kind, g, x, ref):
    if kind == "thr":
        ep = ref[0:2] - x[0:2]
        return (ep @ ep) / g["sp"] ** 2 + P.wrap(ref[2] - x[2]) ** 2 / g["spsi"] ** 2
    eu = (ref[3] - x[3]) ** 2 / g["su"] ** 2
    head = P.wrap(ref[0] - x[2]) ** 2 / g["spsi"] ** 2
    lat = (x[1] - ref[5]) ** 2 / g["sp"] ** 2 + 0.05 * x[2] ** 2 / g["spsi"] ** 2
    return eu + jnp.where(ref[6] > 0.5, lat, head)


def mpc_make(kind, lo, hi, delay_c):
    lo, hi = jnp.asarray(lo), jnp.asarray(hi)
    mid, half = (lo + hi) / 2, (hi - lo) / 2

    def rollout_cost(w, mp, g, x, a, buf, dhat, refs):
        cs_ = mid + half * jnp.tanh(w)
        seq = jnp.concatenate([buf, cs_], 0)[:H_MPC] if delay_c > 0 else cs_

        def body(carry, inp):
            xx, aa = carry
            c, r = inp
            xx, aa = _model_step(mp, kind, xx, aa, c, dhat)
            return (xx, aa), _stage_cost(kind, g, xx, r)
        _, sc = jax.lax.scan(body, (x, a), (seq, refs))
        return jnp.sum(sc) + LAM_U * 10 * jnp.sum(cs_ ** 2) / cs_.shape[1]

    grad = jax.grad(rollout_cost)

    def ctrl(mp, g, x, refs, cs):
        # disturbance estimate (offset-free): compare measured nu with last one-step prediction
        dhat = jnp.clip(cs["dhat"] + g["gam"] * (mp["M"] @ (x[3:6] - cs["xpred"][3:6])) / DT_C, -g["dmax"], g["dmax"])
        dhat = jnp.where(cs["k"] > 0, dhat, cs["dhat"])
        w = jnp.concatenate([cs["w"][1:], cs["w"][-1:]], 0)
        m = jnp.zeros_like(w); s = jnp.zeros_like(w)

        def it(carry, i):
            w, m, s = carry
            gr = grad(w, mp, g, x, cs["a"], cs["buf"], dhat, refs)
            m = 0.9 * m + 0.1 * gr
            s = 0.999 * s + 0.001 * gr * gr
            mh = m / (1 - 0.9 ** (i + 1)); sh = s / (1 - 0.999 ** (i + 1))
            return (w - g["lr"] * mh / (jnp.sqrt(sh) + 1e-8), m, s), None
        (w, _, _), _ = jax.lax.scan(it, (w, m, s), jnp.arange(IT_MPC))
        c = mid + half * jnp.tanh(w[0])
        applied = cs["buf"][0] if delay_c > 0 else c
        xpred, a_next = _model_step(mp, kind, x, cs["a"], applied, dhat)
        buf = jnp.concatenate([cs["buf"][1:], c[None]], 0) if delay_c > 0 else cs["buf"]
        return c, dict(cs, w=w, dhat=dhat, xpred=xpred, a=a_next, buf=buf, k=cs["k"] + 1)
    return ctrl


# --------------------------------------------------------------------------------------------------------------- #
# gains
# --------------------------------------------------------------------------------------------------------------- #
def _care(A, B, Q, R):
    X = sla.solve_continuous_are(A, B, Q, R)
    return np.linalg.solve(R, B.T @ X)


def lqr_gain(v, mp, task, tname):
    U = v.speeds["pool"]
    if v.kind == "thr":
        u0 = {"station": 0.0, "step": 0.3 * U, "eight": U, "line_fast": v.speeds["deploy"]}[tname]
        nu0 = jnp.array([u0, 0.0, 0.0])
        J = np.asarray(jax.jacfwd(lambda n: mp["Theta"] @ P.phi(n))(nu0))
        Minv = np.linalg.inv(np.asarray(mp["M"]))
        A = np.zeros((9, 9)); B = np.zeros((9, 3))
        A[0:3, 3:6] = np.eye(3); A[3:6, 3:6] = Minv @ J; A[6:9, 0:3] = np.eye(3)
        B[3:6] = Minv
        sp, spsi = task["sp"], task["spsi"]
        q = np.array([1 / sp**2, 1 / sp**2, 1 / spsi**2])
        Q = np.diag(np.concatenate([q, 0.2 * q / omega_for(v) ** 2, 0.05 * q * omega_for(v) ** 2]))
        tmax = np.abs(np.asarray(v.params["B"])) @ np.asarray(v.params["kr"])
        R = np.diag(1.0 / (0.3 * tmax) ** 2)
        K = _care(A, -B, Q, R)          # tau_fb = -K_lqr z with input -M^-1 => +K z in our sign
        return dict(K=jnp.asarray(K))
    u0 = task["ref"][0, 3]
    nu0 = jnp.array([u0, 0.0, 0.0])
    J = np.asarray(jax.jacfwd(lambda n: mp["Theta"] @ P.phi(n))(nu0))
    Minv = np.linalg.inv(np.asarray(mp["M"]))
    Avr = (Minv @ J)[1:3, 1:3]
    Bvr = (Minv @ np.asarray(mp["Gd"]))[1:3] * u0 * abs(u0)
    A = np.zeros((4, 4)); B = np.zeros((4, 1))
    A[0:2, 0:2] = Avr; A[2, 1] = 1.0; A[3, 2] = 1.0
    B[0:2, 0] = Bvr
    spsi = task["spsi"]
    Q = np.diag([0.1 / u0**2, 1.0, 1 / spsi**2, 0.05 / spsi**2])
    R = np.array([[1 / 0.35**2]])
    return dict(K=jnp.asarray(_care(A, B, Q, R)))


def base_gains(v, task):
    w = omega_for(v)
    g = dict(sp=task["sp"], spsi=task["spsi"], su=task.get("su", 0.05), gam=0.3, lr=0.15)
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
    return int(round(v.delay_s / DT_C))


def make_episode(v, recipe):
    kind, lo, hi = v.kind, jnp.asarray(v.cmd_lo), jnp.asarray(v.cmd_hi)
    dc = delay_steps(v)
    n = v.n_act
    if recipe == "mpc":
        ctrl_mpc = mpc_make(kind, lo, hi, dc)
    fn = {("thr", "ctpid"): ctpid_thr, ("thr", "lqr"): lqr_thr, ("thr", "nomodel"): nomodel_thr,
          ("fin", "ctpid"): ctpid_fin, ("fin", "lqr"): lqr_fin, ("fin", "nomodel"): nomodel_fin}.get((kind, recipe))

    def episode(tp, mp, g, ref, cur, x0):
        T = ref.shape[0]
        refpad = jnp.concatenate([ref, jnp.repeat(ref[-1:], H_MPC + 1, 0)], 0)
        cs = dict(I=jnp.zeros(3), Iu=0.0, w=jnp.zeros((H_MPC, n)), dhat=jnp.zeros(3), xpred=x0,
                  a=jnp.zeros(n), buf=jnp.zeros((max(dc, 1), n)), k=0)
        buf0 = jnp.zeros((max(dc, 1), n))

        def step(carry, k):
            x, a, buf, cs = carry
            r = refpad[k]
            if recipe == "mpc":
                refs = jax.lax.dynamic_slice_in_dim(refpad, k + 1, H_MPC, 0)
                c, cs = ctrl_mpc(mp, g, x, refs, cs)
            else:
                c, cs = fn(mp, g, x, r, cs, lo, hi)
            if dc > 0:
                applied = buf[0]
                buf = jnp.concatenate([buf[1:], c[None]], 0)
            else:
                applied = c
            for _ in range(SUB):
                a = P.lag_update(tp, a, applied, DT_C / SUB)
                x = P.rk4(tp, kind, x, a, cur[k], DT_C / SUB)
            stage = _stage_cost(kind, g, x, refpad[k + 1]) + LAM_U * jnp.sum(c ** 2) / n
            bad = ~jnp.all(jnp.isfinite(x))
            x = jnp.where(bad, x0, x)
            return (x, a, buf, cs), (jnp.where(bad, 1e4, jnp.minimum(stage, 1e4)), bad)
        _, (st, bad) = jax.lax.scan(step, (x0, jnp.zeros(n), buf0, cs), jnp.arange(T))
        return jnp.mean(st), jnp.any(bad)
    return jax.jit(episode)


def prep_model(v, p):
    mp = P.to_jax(p)
    if v.kind == "thr":
        mp["Bp"] = jnp.linalg.pinv(mp["B"])
    return mp
