"""Open-loop simulation of primitives, measurements and the regressor rows they yield.

* ``simulator`` returns jitted (single, batched-over-commands, batched-over-params-and-commands) open-loop simulators
  with RK4 + exact actuator lag (planar.rk4_lag), command delay at substep resolution, samples at the control rate.
* ``execute`` runs a primitive on the truth (dt = DT_C / SUB, true lag, delay, a small unknown current, a start
  offset from imperfect positioning) and returns noisy measurements (Case P: velocity + IMU accelerations).
* ``rows`` builds the equation-error regressor of the identifier class (fit.regressor, bollard anchor) from measured
  or predicted samples; the actuator state is reconstructed from the commands with the card's nominal lag and delay
  (the estimator never sees the truth lag).
* ``lag_extra_var`` is the force variance that an uncertain lag adds to each row (vehicle-description input for C2).
"""
from __future__ import annotations

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from .. import fit as F
from .. import planar as P
from ..tasks import DT_C, SUB

PLAN_SUB = 2        # planning-model substeps (dt = 0.05 s); truth uses SUB = 5


@lru_cache(maxsize=None)
def simulator(kind, n, T, sub, delay_sub):
    dt = DT_C / sub

    def sim(p, cmds, x0, cur):
        cs = jnp.repeat(cmds, sub, axis=0)
        if delay_sub:
            cs = jnp.concatenate([jnp.zeros((delay_sub, n), cs.dtype), cs], 0)[:T * sub]
        cs = cs.reshape(T, sub, n)

        def outer(carry, blk):
            x, a = carry
            for j in range(sub):
                x, a = P.rk4_lag(p, kind, x, a, blk[j], cur, dt)
            nd = P.body_accel(p, kind, x[3:6], x[2], a, cur)
            return (x, a), (x, a, nd, blk[-1])
        _, out = jax.lax.scan(outer, (x0, jnp.zeros(n, x0.dtype)), cs)
        return out
    one = jax.jit(sim)
    many = jax.jit(jax.vmap(sim, in_axes=(None, 0, None, None)))
    grid = jax.jit(jax.vmap(jax.vmap(sim, in_axes=(None, 0, None, None)), in_axes=(0, None, None, None)))
    return one, many, grid


def jparams(p):
    return {k: jnp.asarray(np.asarray(val, float), jnp.float32) for k, val in p.items()}


def stack_params(ps):
    return {k: jnp.asarray(np.stack([np.asarray(p[k], float) for p in ps]), jnp.float32) for k in ps[0]}


def delay_sub(v, sub):
    return int(round(v.delay_s / (DT_C / sub)))


def reconstruct_actuator(v, lag, cmds, sub=SUB):
    """Actuator state at the control samples from the commands, given a lag vector and the vehicle's delay
    (zero-order hold at the substep rate, exact first-order lag)."""
    L, n = cmds.shape
    D = delay_sub(v, sub)
    cs = np.repeat(cmds, sub, axis=0)
    cs = np.concatenate([np.zeros((D, n)), cs], 0)[:L * sub]
    alpha = np.exp(-(DT_C / sub) / np.asarray(lag, float))
    from scipy.signal import lfilter
    full = np.zeros((L * sub, n))
    for i in range(n):              # a[m] = alpha a[m-1] + (1 - alpha) c[m]  (exact for zero-order-held c)
        full[:, i] = lfilter([1 - alpha[i]], [1, -alpha[i]], cs[:, i])
    out = full[sub - 1::sub]
    applied = cs.reshape(L, sub, n)[:, -1]
    return out, applied


def execute(truth_v, cmds, psi0, rng, start_sd=0.2, cur_mag=0.02, start=(0.0, 0.0)):
    """Run a primitive on the truth from the start pose (arena frame) plus a positioning offset. Returns dict(xs (L,6)
    true states in the arena frame, nu / nudot noisy measurements, a_true, x0, cur)."""
    L, n = cmds.shape
    one, _, _ = simulator(truth_v.kind, n, L, SUB, delay_sub(truth_v, SUB))
    off = rng.normal(size=2) * start_sd
    ang = rng.uniform(0, 2 * np.pi)
    cur = cur_mag * np.array([np.cos(ang), np.sin(ang)])
    x0 = np.array([start[0] + off[0], start[1] + off[1], psi0, 0, 0, 0], float)
    xs, a, nd, _ = one(jparams(truth_v.params), jnp.asarray(cmds, jnp.float32), jnp.asarray(x0, jnp.float32),
                       jnp.asarray(cur, jnp.float32))
    xs, nd = np.asarray(xs, float), np.asarray(nd, float)
    from .model import SIG_A, SIG_V
    nu_m = xs[:, 3:6] + rng.normal(size=(L, 3)) * SIG_V
    nd_m = nd + rng.normal(size=(L, 3)) * SIG_A
    return dict(xs=xs, nu=nu_m, nudot=nd_m, nudot_true=nd, a_true=np.asarray(a, float), x0=x0, cur=cur)


def rows(v_anchor, card, nu, nudot, cmds, eiv=False, lag=None):
    """Regressor rows (free columns), right side and actuator reconstruction (card's nominal lag and delay) for
    measured samples. ``v_anchor`` supplies the calibrated anchor values (bollard). With ``eiv`` also returns the
    errors-in-variables corrections at constant weights. Returns (A, b, a_est, applied, corr or None)."""
    from .model import row_weights
    a_est, applied = reconstruct_actuator(card.v, card.v.params["lag"] if lag is None else lag, cmds)
    Af, bf, *_ = F.regressor(v_anchor, nu, a_est, P.phi_np(nu), nudot, "bollard")
    corr = eiv_corr(v_anchor, card, nu, nudot, a_est, row_weights(card, len(nu))) if eiv else None
    return Af, bf, a_est, applied, corr


def eiv_corr(v_anchor, card, nu, nudot, a_est, w):
    """Errors-in-variables corrections of the weighted normal equations (bias-compensated LS with the sensor card's
    known noise variances; Söderström 2007): C_AA = sum_j s_j^2 dA_j^T W dA_j, C_Ab = sum_j s_j^2 dA_j^T W db_j,
    with dA_j, db_j the per-row derivatives wrt measurement channel j (u, v, r, u', v', r') by central differences
    of fit.regressor (each row depends only on its own sample)."""
    from .model import SIG_A, SIG_V

    def reg(nu_, nd_):
        Af, bf, *_ = F.regressor(v_anchor, nu_, a_est, P.phi_np(nu_), nd_, "bollard")
        return Af, bf
    p = None
    sig = np.concatenate([SIG_V, SIG_A])
    for j in range(6):
        h = 1e-4
        e = np.zeros(3)
        e[j % 3] = h
        if j < 3:
            (Ap, bp), (Am, bm) = reg(nu + e, nudot), reg(nu - e, nudot)
        else:
            (Ap, bp), (Am, bm) = reg(nu, nudot + e), reg(nu, nudot - e)
        dA, db = (Ap - Am) / (2 * h), (bp - bm) / (2 * h)
        if p is None:
            p = dA.shape[1]
            C_AA, C_Ab = np.zeros((p, p)), np.zeros(p)
        C_AA += sig[j] ** 2 * (dA * w[:, None]).T @ dA
        C_Ab += sig[j] ** 2 * (dA * w[:, None]).T @ db
    return dict(C_AA=C_AA, C_Ab=C_Ab)


def lag_extra_var(card, p, nu, a, applied, rel=None):
    """Per-row force variance from actuator-lag uncertainty: delta a ~ rel * (c - a) for a first-order lag,
    mapped through d tau / d a. Returns (N, 3)."""
    from .model import REL_SD
    rel = REL_SD["LAG"] if rel is None else rel
    v = card.v
    da = rel * (applied - a)                                    # (N, n)
    if v.kind == "thr":
        k = np.where(a >= 0, p["kf"], p["kr"])
        dt_da = 2 * k * np.abs(a)                               # (N, n)
        contrib = (dt_da * da)[:, None, :] * np.asarray(p["B"])[None, :, :]   # (N, 3, n)
    else:
        k0 = np.where(a[:, 0] >= 0, p["kf"][0], p["kr"][0])
        u = nu[:, 0]
        contrib = np.zeros((len(a), 3, 2))
        contrib[:, 0, 0] = 2 * k0 * np.abs(a[:, 0]) * da[:, 0]
        contrib[:, :, 1] = np.asarray(p["Gd"])[None, :] * (u * np.abs(u) * da[:, 1])[:, None]
    return np.sum(contrib ** 2, axis=2)
