"""Predicted information of every library primitive under a planning model, and the greedy design criteria.

``predict`` simulates all primitives at once (vmapped) under a planning parameter set, builds the identifier-class
regressor rows (fit.regressor, bollard anchor) and returns per-primitive information matrices in prior-sd-normalised
coordinates, together with the predicted water-time cost (setup + duration + reset + charged decision latency).

Criteria (all per unit predicted water time):
  "D"    : log det(L + F_c) - log det(L)
  "A_HR" : tr(H_R L^-1) - tr(H_R (L + F_c)^-1)        (expected control-regret reduction, theory.md §4)
with L the current precision either including the prior (Bayesian) or data-only plus a small ridge (classical).
"""
from __future__ import annotations

import numpy as np

from .. import fit as F
from .. import planar as P
from . import model as M
from . import primitives as PR
from . import sim as S


def plan_params(card, phi=None, lag=None):
    """Planning parameter dict: posterior/prior mean in the identifier class, nominal lag unless given."""
    v = card.v
    p = M.assemble(v, card, card.mu0 if phi is None else phi)
    p = M.sanitize(card, p)
    p["lag"] = np.asarray(v.params["lag"] if lag is None else lag, float)
    return p


def predict(lib, card, p, lag_rel=None, v_anchor=None, latency=0.0):
    """Returns dict(F (Nc,p,p) psi-information, cost (Nc,) s, end (Nc,3) end pose, ok (Nc,) bool).
    lag_rel None: no lag-uncertainty inflation; scalar or (n,) relative lag sd otherwise."""
    v = card.v
    va = v_anchor or v
    n = v.n_act
    Nc = len(lib)
    Fs = np.zeros((Nc, card.p, card.p))
    q = len(card.extras)
    Cs = np.zeros((Nc, card.p, q))
    cost = np.zeros(Nc)
    end = np.zeros((Nc, 3))
    ok = np.ones(Nc, bool)
    mov = [i for i, pr in enumerate(lib.prims) if not pr.bollard]
    _, many, _ = S.simulator(v.kind, n, lib.T_max, S.PLAN_SUB, S.delay_sub(v, S.PLAN_SUB))
    xs, As, nds, app = many(S.jparams(p), S.jnp.asarray(lib.cmds[mov], S.jnp.float32), S.jnp.zeros(6, S.jnp.float32),
                            S.jnp.zeros(2, S.jnp.float32))
    xs, As, nds, app = (np.asarray(z, float) for z in (xs, As, nds, app))
    vmax = 3.0 * v.speeds["deploy"]
    for k, i in enumerate(mov):
        pr = lib.prims[i]
        L = pr.L
        x, a, nd, ap = xs[k, :L], As[k, :L], nds[k, :L], app[k, :L]
        if not np.all(np.isfinite(x)) or np.max(np.abs(x[:, 3:5])) > vmax:
            ok[i] = False
            cost[i] = np.inf
            continue
        Af, _, _, _, _, _ = F.regressor(va, x[:, 3:6], a, P.phi_np(x[:, 3:6]), nd, "bollard")
        extra = None if lag_rel is None else S.lag_extra_var(card, p, x[:, 3:6], a, ap, lag_rel)
        w = M.row_weights(card, L, extra, base_var=M.eff_var(card, p, x[:, 3:6], a))
        Fs[i] = M.info_psi(card, Af, w)
        if q:
            Cs[i] = ((Af * card.sd0[None, :]) * w[:, None]).T @ M.extra_cols(card, x[:, 3:6])
        c, s = np.cos(pr.psi0), np.sin(pr.psi0)
        st = pr.extra.get("start", np.zeros(2))
        ex, ey = st[0] + c * x[-1, 0] - s * x[-1, 1], st[1] + s * x[-1, 0] + c * x[-1, 1]
        end[i] = (ex, ey, x[-1, 2] + pr.psi0)
        spd = float(np.hypot(x[-1, 3], x[-1, 4]))
        cost[i] = (PR.setup_time(pr, v.speeds) + pr.duration +
                   PR.reset_time(card, (ex, ey), end[i, 2], spd, lib.a_brake, v.speeds) + latency)
    for i, pr in enumerate(lib.prims):
        if pr.bollard:
            Fs[i] = bollard_info(card, p)
            cost[i] = bollard_cost(card) + latency
    return dict(F=Fs, C=Cs, cost=cost, end=end, ok=ok)


def kr_index(card):
    return [k for k, nm in enumerate(card.free_names) if nm[0] == "KR"]


def bollard_cost(card):
    return PR.BOLLARD_SETUP + PR.BOLLARD_PER * len(kr_index(card))


def bollard_info(card, p):
    Fb = np.zeros((card.p, card.p))
    for k in kr_index(card):
        i = card.free_names[k][1]
        sd = PR.BOLLARD_SD * abs(p["kr"][i])
        Fb[k, k] = card.sd0[k] ** 2 / sd ** 2
    return Fb


def gains(card, L, Fs, crit):
    """Criterion gain of adding each F_c to precision L (psi coordinates)."""
    Lc = L[None] + Fs
    if crit == "D":
        return np.linalg.slogdet(Lc)[1] - np.linalg.slogdet(L)[1]
    if crit == "A_HR":
        H = M.H_psi(card)
        base = np.trace(np.linalg.solve(L, H))
        return base - np.trace(np.linalg.solve(Lc, np.broadcast_to(H, Lc.shape)), axis1=1, axis2=2)
    raise ValueError(crit)


def bias_gains(card, L, C, pred, structs):
    """Reduction of the expected model-form term by each candidate (model.bias_cost)."""
    now = M.bias_cost(card, L, C, structs)
    new = M.bias_cost(card, L[None] + pred["F"], C[None] + pred["C"], structs)
    return now - new


def greedy_pick(card, L, pred, remaining, crit, mask=None, bias=None):
    """Index maximising gain / cost among primitives that fit in the remaining water time (None if none).
    ``bias`` = (weight, C, structs) adds the model-form term reduction to the gain."""
    ok = pred["ok"] & (pred["cost"] <= remaining)
    if mask is not None:
        ok &= mask
    if not np.any(ok):
        return None, None
    g = gains(card, L, pred["F"], crit)
    if bias is not None and bias[0] > 0:
        g = g + bias[0] * bias_gains(card, L, bias[1], pred, bias[2])
    score = np.where(ok, g / np.where(ok, pred["cost"], 1.0), -np.inf)
    i = int(np.argmax(score))
    return i, score
