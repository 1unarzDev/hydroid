"""MPC whose prediction model is a truth object (oracle-dynamics reference for regret floors).

Identical to control.mpc_make (LM solver, H_MPC, move blocking, smooth signed-sqrt command map, offset-free
disturbance estimate) except that the one-control-period prediction is the truth's own augmented RK4 step (dt =
DT_C, exact lag) with the disturbance estimate added as a body force, and the hidden memory state is tracked by an
observer driven by the measured velocity (zero current assumed, as in the model-based MPC).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .. import control as C
from ..tasks import DT_C


def mpc_true_make(truth, lo, hi, delay_c, iters=None, block=None):
    kind = truth.kind
    lo, hi = jnp.asarray(lo), jnp.asarray(hi)
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    quad = jnp.ones(lo.shape[0], bool) if kind == "thr" else jnp.arange(lo.shape[0]) == 0
    step = truth.step
    mem = truth.flags["memory"]

    def to_cmd(w):
        t = jnp.tanh(w)
        sq = t / (t * t + 1e-6) ** 0.25
        return mid + half * jnp.where(quad, sq, t)
    n_u = lo.shape[0]
    blk = C.MPC_BLOCK if block is None else block
    H = C.H_MPC
    nb = H // blk

    def expand(wf):
        return jnp.repeat(wf.reshape(nb, n_u), blk, axis=0)

    def mstep(tp, X, a, c, dhat):
        return step(tp, X, a, c, jnp.zeros(2, X.dtype), DT_C, dhat)

    def residuals(wf, tp, g, X, a, buf, dhat, refs):
        cs_ = to_cmd(expand(wf))
        seq = jnp.concatenate([buf, cs_], 0)[:H] if delay_c > 0 else cs_

        def body(carry, inp):
            XX, aa = carry
            c, r = inp
            XX, aa = mstep(tp, XX, aa, c, dhat)
            return (XX, aa), C._stage_res(kind, g, XX[:6], r)
        _, rs = jax.lax.scan(body, (X, a), (seq, refs))
        return jnp.concatenate([rs.reshape(-1), jnp.sqrt(g["lam_mpc"] / n_u) * cs_.reshape(-1)])

    jac = jax.jacfwd(residuals)
    n_it = iters if iters is not None else C.IT_LM

    def lm_solve(w, tp, g, X, a, buf, dhat, refs):
        wf = w[::blk].reshape(-1)
        r0 = residuals(wf, tp, g, X, a, buf, dhat, refs)

        def it(carry, _):
            wf, r, mu = carry
            J = jac(wf, tp, g, X, a, buf, dhat, refs)
            JtJ = J.T @ J
            stp = jnp.linalg.solve(JtJ + mu * (jnp.diag(jnp.diag(JtJ)) + 1e-6 * jnp.eye(JtJ.shape[0])), -J.T @ r)
            wn = jnp.clip(wf + stp, -C.W_MAX, C.W_MAX)
            rn = residuals(wn, tp, g, X, a, buf, dhat, refs)
            ok = jnp.sum(rn * rn) < jnp.sum(r * r)
            return (jnp.where(ok, wn, wf), jnp.where(ok, rn, r), jnp.where(ok, mu / 3, mu * 4)), None
        (wf, _, _), _ = jax.lax.scan(it, (wf, r0, jnp.asarray(1e-2, wf.dtype)), None, length=n_it)
        return expand(wf)

    def ctrl(tp, g, x, refs, cs):
        nu = x[3:6]
        if mem:
            al = jnp.exp(-DT_C * tp["mem_beta"])
            hf = nu + (cs["hf"] - nu) * al
        else:
            hf = nu
        X = jnp.concatenate([x, hf])
        Mm = tp["M_hi"]
        dhat = jnp.clip(cs["dhat"] + g["gam"] * (Mm @ (nu - cs["xpred"][3:6])) / DT_C, -g["dmax"], g["dmax"])
        dhat = jnp.where(cs["k"] > 0, dhat, cs["dhat"])
        w = jnp.concatenate([cs["w"][1:], cs["w"][-1:]], 0)
        w = jnp.where(quad & (jnp.abs(w) < 1e-3), 1e-3, w)
        w = lm_solve(w, tp, g, X, cs["a"], cs["buf"], dhat, refs)
        c = to_cmd(w[0])
        applied = cs["buf"][0] if delay_c > 0 else c
        Xp, a_next = mstep(tp, X, cs["a"], applied, dhat)
        buf = jnp.concatenate([cs["buf"][1:], c[None]], 0) if delay_c > 0 else cs["buf"]
        return c, dict(cs, w=w, dhat=dhat, xpred=Xp, a=a_next, buf=buf, k=cs["k"] + 1, hf=hf)
    return ctrl
