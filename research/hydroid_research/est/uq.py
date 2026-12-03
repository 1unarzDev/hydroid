"""Parameter + model-form uncertainty for the OE core (C3; EST-OE item 2; H5, K9).

Three layers, all computed from data a team would have (position / heading / gyro, no DVL):
  1. parametric: Gauss-Newton (FIM) covariance of the fitted structure, propagated by sampling the C coordinates
     ~ N(phi_hat, Sigma) (projected onto the sign constraints) through the model, optionally with the model's own process noise (the fitted AR(1) disturbance knots and
     the continuity jitter): the model's full self-assessed predictive distribution;
  2. structure ensemble: the same OE fit for several plausible structure classes (oe.class_extras: identifier mask,
     + full linear coupling, + Fossen cross-flow quadratic coupling); pseudo-BMA weights from the held-out
     (calibration split) penalised OE cost with frozen parameters, i.e. a deployable predictive likelihood;
  3. conformal: split-conformal (CQR-style, scale-normalised) correction of the band at each horizon and DOF, scores
     computed on held-out calibration windows whose initial state and target velocities come from the frozen-parameter
     smoother on the calibration split (deployable; no ground-truth velocity).
Band = per-horizon (alpha/2, 1 - alpha/2) quantiles of predictive draws of the body velocity (u, v, r).
"""
from __future__ import annotations

import numpy as np

from . import oe as OE


# ----------------------------------------------------------------------------- predictive draws
def predictive_draws(res, data, starts, L, X0, n_draw=200, rng=None, param=True, process=True, chunk=None, keep=None):
    """Velocity draws (B, S, L + 1, 3) for windows starting at grid indices ``starts`` with initial states X0 (S, 6)
    under the fitted model ``res`` (oe.fit_oe output). Inputs come from the fit's input model (estimated delay/lag).
    param: sample theta from the FIM covariance; process: add the fitted AR(1) disturbance knots and continuity
    jitter (velocity) at the fit's segment boundaries. keep: step indices to return (memory), default all."""
    rng = np.random.default_rng(0) if rng is None else rng
    prob = res["prob"]
    pm, nz = prob.pm, prob.nz
    npm = pm.n
    th = res["theta"][:npm]
    B = n_draw
    phi = pm.phi(th)
    if param:
        # sample in C coordinates (delta-method covariance) and project onto the sign constraints: sampling theta
        # directly explodes when a squared-sign coordinate sits at its boundary (d phi / d theta = 0 there)
        C = 0.5 * (res["cov"] + res["cov"].T)
        ew, ev = np.linalg.eigh(C)
        ew = np.clip(ew, 0, None)
        Z = rng.standard_normal((B, len(phi)))
        phis = phi[None] + (Z * np.sqrt(ew)) @ ev.T
        sg = pm.sg
        phis = np.where(sg[None] != 0, sg[None] * np.maximum(sg[None] * phis, 0.0), phis)
    else:
        phis = np.repeat(phi[None], B, 0)
    Cb = np.stack([pm.C(p_) for p_ in phis])
    io = res["theta"][npm:]
    if data.inp is not None and len(io):
        e1, e2 = data.inp(io)
    else:
        e1, e2 = data.exo, data.exo_uu
    starts = np.asarray(starts, int)
    S = len(starts)
    idx = starts[:, None] + np.arange(L)[None, :]
    exo, exu = e1[idx], e2[idx]
    kin = None if data.kin is None else data.kin[idx]
    Lc = prob.L if chunk is None else chunk                      # fit's segment length
    nk = prob.nk
    x = np.repeat(np.asarray(X0, float)[None], B, 0)
    kp = np.arange(L + 1) if keep is None else np.asarray(keep, int)
    out = np.empty((B, S, len(kp), 3))
    out[:, :, kp == 0] = x[..., None, 3:6]
    sstat = nz.sstat
    d = rng.standard_normal((B, S, 3)) * sstat if process else np.zeros((B, S, 3))
    j = 0
    while j < L:
        n = min(Lc, L - j)
        nkc = max(1, int(round(nk * n / Lc)))
        D = np.zeros((B, S, nkc, 3))
        for m in range(nkc):
            if process:
                if j > 0 or m > 0:
                    d = nz.rho * d + rng.standard_normal((B, S, 3)) * nz.sw
                D[:, :, m] = d
        tr = OE.simulate(Cb, x, D, exo[:, j:j + n], exu[:, j:j + n], data.dt,
                         None if kin is None else kin[:, j:j + n])
        sel = (kp > j) & (kp <= j + n)
        out[:, :, sel] = tr[:, :, kp[sel] - j, 3:6]
        x = tr[:, :, -1].copy()
        if process:
            x[..., 3:6] += rng.standard_normal((B, S, 3)) * nz.cont[3:6]
        j += n
    return out


def band(draws, alpha=0.05, weights=None):
    """Pointwise (alpha/2, 1-alpha/2) quantiles over draws (axis 0). weights: per-draw weights (mixtures)."""
    if weights is None:
        lo, hi = np.nanquantile(draws, [alpha / 2, 1 - alpha / 2], axis=0)
        return lo, hi
    w = np.asarray(weights, float)
    o = np.argsort(draws, axis=0)
    ds = np.take_along_axis(draws, o, 0)
    ws = w[o]
    cw = np.cumsum(ws, 0) / ws.sum(0)
    def q(p):
        k = (cw < p).sum(0)
        k = np.clip(k, 0, len(w) - 1)
        return np.take_along_axis(ds, k[None], 0)[0]
    return q(alpha / 2), q(1 - alpha / 2)


def mixture(draw_list, wts, n_total=300, rng=None):
    """Concatenate class draws in proportion to the weights (resampled)."""
    rng = np.random.default_rng(1) if rng is None else rng
    parts = []
    for D, w in zip(draw_list, wts):
        n = int(round(w * n_total))
        if n == 0:
            continue
        parts.append(D[rng.integers(0, len(D), n)])
    return np.concatenate(parts, 0)


def coverage(lo, hi, y, hidx):
    """Coverage per horizon index (list) pooled over windows and DOF; y (S, L+1, 3)."""
    out = {}
    for h in hidx:
        inside = (y[:, h] >= lo[:, h]) & (y[:, h] <= hi[:, h])
        out[int(h)] = float(np.mean(inside))
    return out


def width(lo, hi, hidx, scale):
    return {int(h): float(np.mean((hi[:, h] - lo[:, h]) / scale[None, :])) for h in hidx}


# ----------------------------------------------------------------------------- conformal
def conformal_q(lo, hi, y, hidx, alpha=0.05):
    """Scale-normalised CQR scores s = max(lo - y, y - hi) / (hi - lo) on calibration windows; returns q[h][dof]."""
    q = {}
    for h in hidx:
        wd = np.maximum(hi[:, h] - lo[:, h], 1e-9)
        s = np.maximum(lo[:, h] - y[:, h], y[:, h] - hi[:, h]) / wd          # (S, 3)
        n = s.shape[0]
        lev = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
        q[int(h)] = np.quantile(s, lev, axis=0, method="higher")
    return q


def apply_conformal(lo, hi, q):
    lo2, hi2 = lo.copy(), hi.copy()
    for h, qq in q.items():
        wd = hi[:, h] - lo[:, h]
        lo2[:, h] = lo[:, h] - qq[None, :] * wd
        hi2[:, h] = hi[:, h] + qq[None, :] * wd
    return lo2, hi2


# ----------------------------------------------------------------------------- windows
def window_starts(data, L, stride, mask=None):
    """Start indices whose window [i, i+L] lies inside data.w (and mask)."""
    w = data.w if mask is None else (data.w & mask)
    c = np.concatenate([[0], np.cumsum(w.astype(int))])
    ok = np.flatnonzero((c[L + 1:] - c[:-L - 1]) == L + 1)
    if len(ok) == 0:
        return ok
    sel = [ok[0]]
    for i in ok[1:]:
        if i - sel[-1] >= stride:
            sel.append(i)
    return np.array(sel, int)


def smoother_windows(sm, data, L, stride):
    """Calibration windows from a frozen-parameter smoother: start index, initial state and target velocities taken
    from the smoothed trajectories (concatenated over chained segments)."""
    prob = sm["prob"]
    tr = sm["traj"]                                   # (S, Ls+1, 6)
    i0 = prob.sg.i0
    Ls = prob.L
    N = len(data.t)
    vel = np.full((N, 6), np.nan)
    for k in range(prob.S):
        vel[i0[k]:i0[k] + Ls] = tr[k, :Ls]
    ok = np.isfinite(vel[:, 0])
    c = np.concatenate([[0], np.cumsum(ok.astype(int))])
    good = np.flatnonzero((c[L + 1:] - c[:-L - 1]) == L + 1)
    sel = []
    for i in good:
        if not sel or i - sel[-1] >= stride:
            sel.append(i)
    sel = np.array(sel, int)
    if len(sel) == 0:
        return sel, None, None
    X0 = vel[sel]
    Y = np.stack([vel[s:s + L + 1, 3:6] for s in sel])
    return sel, X0, Y


def pseudo_bma(costs):
    c = np.asarray(costs, float)
    if not np.isfinite(c).any():
        return np.full(len(c), 1.0 / len(c))
    z = -(c - np.nanmin(c)) / 2.0
    w = np.exp(np.where(np.isfinite(z), z, -np.inf))
    return w / w.sum()
