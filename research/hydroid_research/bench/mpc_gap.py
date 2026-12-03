"""MPC solver convergence: cost of the warm-started per-step solve vs a long reference solve from the same warm start,
at states along real closed-loop MPC trajectories; plus per-decision compute time.
Usage: python -m hydroid_research.bench.mpc_gap OUT.csv [solver iters ...]"""
from __future__ import annotations

import csv
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from hydroid_research import control as C
from hydroid_research import planar as P
from hydroid_research import tasks as T


def gaps(v, tname, solver, iters, n_steps=60, probe=(5, 15, 30, 45, 59)):
    tk = T.tasks_for(v)[tname]
    tp = C.prep_model(v, v.params)
    g = C.base_gains(v, tk)
    dc = C.delay_steps(v)
    ctrl = C.mpc_make(v.kind, v.cmd_lo, v.cmd_hi, dc, solver=solver, iters=iters)
    ref_ctrl = C.mpc_make(v.kind, v.cmd_lo, v.cmd_hi, dc, solver="lm", iters=60)
    cj = jax.jit(ctrl)
    refpad = np.concatenate([tk["ref"], np.repeat(tk["ref"][-1:], C.H_MPC + 1, 0)])
    n = v.n_act
    x = jnp.asarray(tk["x0"])
    cs = dict(I=jnp.zeros(3), Iu=0.0, w=jnp.zeros((C.H_MPC, n)), dhat=jnp.zeros(3), xpred=x, a=jnp.zeros(n),
              buf=jnp.zeros((max(dc, 1), n)), k=0)
    a = jnp.zeros(n)
    hist = jnp.zeros((dc + 1, n))
    J = jax.jit(lambda w, cs, x, refs, dhat: ctrl.rollout_cost(w, tp, g, x, cs["a"], cs["buf"], dhat, refs))
    lm_ref = jax.jit(lambda w, cs, x, refs, dhat: ref_ctrl.lm_solve(w, tp, g, x, cs["a"], cs["buf"], dhat, refs))
    out, times = [], []
    for k in range(n_steps):
        refs = jnp.asarray(refpad[k + 1:k + 1 + C.H_MPC])
        cs_prev = cs
        t0 = time.perf_counter()
        c, cs = cj(tp, g, x, refs, cs)
        c.block_until_ready()
        times.append(time.perf_counter() - t0)
        if k in probe:
            dhat = cs["dhat"]
            w0 = jnp.concatenate([cs_prev["w"][1:], cs_prev["w"][-1:]], 0)
            w0 = jnp.where(jnp.abs(w0) < 1e-3, 1e-3, w0)
            j_solve = float(J(cs["w"], cs_prev, x, refs, dhat))
            w_ref = lm_ref(w0, cs_prev, x, refs, dhat)
            j_ref = min(float(J(w_ref, cs_prev, x, refs, dhat)), j_solve)
            out.append((k, j_solve, j_ref, (j_solve - j_ref) / max(j_ref, 1e-12)))
        full = jnp.concatenate([hist, c[None]], 0)
        for _ in range(T.SUB):
            x, a = P.rk4_lag(tp, v.kind, x, a, full[-1 - dc] if dc else c, jnp.asarray(tk["cur"][k]), T.DT_C / T.SUB)
        hist = full[1:]
    return out, float(np.median(times[3:]))


if __name__ == "__main__":
    outp = sys.argv[1]
    configs = [(s.split(":")[0], int(s.split(":")[1])) for s in sys.argv[2:]] or [("adam", 30), ("lm", 8)]
    rows = []
    for solver, iters in configs:
        for fam, tname in [("rov", "step"), ("cat", "step"), ("torpedo", "heading"), ("rov", "eight")]:
            v = P.FAMILIES[fam]()
            res, tmed = gaps(v, tname, solver, iters)
            for k, js, jr, gap in res:
                rows.append(dict(solver=solver, iters=iters, family=fam, task=tname, step=k, j_solve=js, j_ref=jr,
                                 gap=gap, ms_per_decision=1e3 * tmed))
            print(solver, iters, fam, tname, "max gap %.3g median gap %.3g  %.1f ms/decision" %
                  (max(r[3] for r in res), np.median([r[3] for r in res]), 1e3 * tmed), flush=True)
            jax.clear_caches()
    with open(outp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
