"""Identifiable reparameterisation under thrust-scale ambiguity (theory.md §3, "Scale ambiguity"; §5 Schur complement).

Model, linear in parameters per DOF block i:   k_i f_i(t) = Phi_i(t) theta_i + Xi_i(t) xi_i + e
  f_i     nominal force/moment from command through the thrust map (gain 1), Phi_i e.g. [v', v, v|v|],
  theta_i physical parameters (M, D1, D2 ...), xi_i nuisances (bias ...), k_i thrust gain (installed / bench).
(theta, xi, k) -> c (theta, xi, k) leaves every prediction unchanged: the output-sensitivity Jacobian has one null
direction per independent gain (one in total if the DOFs share k; see sensitivity_jacobian). Identifiable without an anchor: phi = theta / k (estimated by regressing f on
[Phi, Xi]), equivalently the ratios to the mass k/M, D/M (what a controller needs: B T / M and M^-1 D).
A scale anchor fixes c: a known gain (bollard/bench pull) or a known parameter (weighed mass + added-mass prior).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Block:
    name: str
    Phi: np.ndarray            # (N, p) physical regressors
    f: np.ndarray              # (N,) nominal thrust force (gain 1)
    names: list                # p physical parameter names
    Xi: np.ndarray = None      # (N, q) nuisance regressors
    xi_names: list = field(default_factory=list)
    w: np.ndarray = None       # (N,) sample weights

    def __post_init__(self):
        self.Phi = np.atleast_2d(np.asarray(self.Phi, float))
        n = self.Phi.shape[0]
        self.f = np.asarray(self.f, float)
        self.Xi = np.zeros((n, 0)) if self.Xi is None else np.atleast_2d(np.asarray(self.Xi, float))
        self.w = np.ones(n) if self.w is None else np.asarray(self.w, float)


# ----------------------------------------------------------------------------- structural / practical identifiability
def sensitivity_jacobian(blocks, fits, shared_gain=True, k=1.0):
    """Output-sensitivity Jacobian J = d a_hat / d vartheta of the predicted acceleration
        a_hat_i = (k_i f_i - sum_{j>=1} theta_ij Phi_ij - Xi_i xi_i) / theta_i0
    at vartheta = (theta, xi, k) with theta = k * phi (phi from fit_scale_free; k = 1 is the bench normalisation).
    The FIM is F = J^T W J / sigma^2. a_hat is homogeneous of degree 0 in (theta_i, xi_i, k_i), so J vartheta = 0
    exactly: the scale direction is structurally unidentifiable without an anchor."""
    cols, names = [], []
    N = sum(b.Phi.shape[0] for b in blocks)
    kcols = {}
    r0 = 0
    for b, f in zip(blocks, fits):
        n = b.Phi.shape[0]
        p = len(b.names)
        beta = np.asarray(f["phi"]) * k
        th, xi = beta[:p], beta[p:]
        sw = np.sqrt(b.w)
        a_hat = (k * b.f - b.Phi[:, 1:] @ th[1:] - b.Xi @ xi) / th[0]
        def col(v):
            c = np.zeros(N)
            c[r0:r0 + n] = v * sw
            return c
        cols.append(col(-a_hat / th[0])); names.append(f"{b.name}:{b.names[0]}")
        for j in range(1, p):
            cols.append(col(-b.Phi[:, j] / th[0])); names.append(f"{b.name}:{b.names[j]}")
        for j in range(b.Xi.shape[1]):
            cols.append(col(-b.Xi[:, j] / th[0])); names.append(f"{b.name}:{b.xi_names[j]}")
        kc = col(b.f / th[0])
        if shared_gain:
            kcols["k"] = kcols.get("k", 0) + kc
        else:
            kcols[f"k_{b.name}"] = kc
        r0 += n
    for kn, kc in kcols.items():
        cols.append(kc); names.append(kn)
    return np.column_stack(cols), names


def identifiability(A, names, struct_tol=1e-9, prac_tol=1e-3, top=3):
    """SVD of the column-normalised sensitivity Jacobian (= normalised FIM eigen-structure, F = J^T J / sigma^2).
    Returns singular values and, for each structurally null (s/s_max < struct_tol) and practically weak
    (< prac_tol) direction, its dominant named loadings."""
    sc = np.linalg.norm(A, axis=0)
    sc[sc == 0] = 1.0
    U, s, Vt = np.linalg.svd(A / sc, full_matrices=False)
    rel = s / s[0]
    def describe(v):
        idx = np.argsort(-np.abs(v))[:top]
        return " ".join(f"{v[i]:+.2f}*{names[i]}" for i in idx)
    null = [describe(Vt[i]) for i in range(len(s)) if rel[i] < struct_tol]
    weak = [(float(rel[i]), describe(Vt[i])) for i in range(len(s)) if struct_tol <= rel[i] < prac_tol]
    return {"names": names, "rel_singular_values": rel.tolist(), "rank": int((rel >= struct_tol).sum()),
            "n_params": len(names), "null_directions": null, "weak_directions": weak,
            "cond_identifiable": float(s[0] / s[(rel >= struct_tol).sum() - 1])}


def anchored_identifiability(A, names, anchors, **kw):
    """Same report after fixing the anchored parameters (columns removed: their value is known)."""
    keep = [i for i, n in enumerate(names) if n not in anchors]
    return identifiability(A[:, keep], [names[i] for i in keep], **kw)


# ----------------------------------------------------------------------------- scale-free estimation
def _eff_n(res, w):
    """Effective sample size from the lag-1 autocorrelation of weighted residuals (AR(1) approximation)."""
    r = res * np.sqrt(w)
    if len(r) < 10:
        return len(r)
    rho = float(np.clip(np.corrcoef(r[:-1], r[1:])[0, 1], 0, 0.999))
    return max(len(r) * (1 - rho) / (1 + rho), 5.0)


def fit_scale_free(block):
    """Weighted LS of f on [Phi, Xi]: phi = theta/k and nuisance/k, covariance inflated for serial correlation.
    Also returns the ratio set (k/M, D_j/M) with delta-method covariance, M = first physical parameter."""
    X = np.column_stack([block.Phi, block.Xi])
    w = block.w
    m = w > 0
    X, y, w = X[m], block.f[m], w[m]
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    res = y - X @ beta
    dof = max(len(y) - X.shape[1], 1)
    s2 = float(np.sum(w * res ** 2) / np.sum(w) * len(y) / dof)
    XtWX = (X * w[:, None]).T @ X
    cov = s2 * np.linalg.pinv(XtWX) * (len(y) / _eff_n(res, w))
    names = [f"{n}/k" for n in block.names] + [f"{n}/k" for n in block.xi_names]
    r2 = 1 - np.sum(w * res ** 2) / np.sum(w * (y - np.average(y, weights=w)) ** 2)
    p = len(block.names)
    phi, C = beta[:p], cov[:p, :p]
    # ratios to the first parameter (mass): k/M = 1/phi_0, D_j/M = phi_j/phi_0
    g = np.zeros((p, p))
    ratios = np.empty(p)
    ratios[0] = 1 / phi[0]
    g[0, 0] = -1 / phi[0] ** 2
    for j in range(1, p):
        ratios[j] = phi[j] / phi[0]
        g[j, 0] = -phi[j] / phi[0] ** 2
        g[j, j] = 1 / phi[0]
    rnames = [f"k/{block.names[0]}"] + [f"{n}/{block.names[0]}" for n in block.names[1:]]
    return {"block": block.name, "names": names, "phi": beta, "cov": cov, "r2": float(r2), "n": int(len(y)),
            "ratio_names": rnames, "ratios": ratios, "ratio_cov": g @ C @ g.T, "phys_names": list(block.names)}


def apply_anchor(fit, anchor, n_mc=4000, seed=0):
    """Inject a scale anchor and return absolute parameters (Monte Carlo propagation).
    anchor = {"type": "gain", "value": (mean, sd)}                  bollard / bench thrust calibration (k)
           | {"type": "param", "name": "M_u", "value": (mean, sd)}  e.g. weighed mass + added-mass prior
    """
    rng = np.random.default_rng(seed)
    p = len(fit["phys_names"])
    phi = rng.multivariate_normal(fit["phi"][:p], fit["cov"][:p, :p], n_mc)
    mu, sd = anchor["value"]
    a = rng.normal(mu, sd, n_mc)
    if anchor["type"] == "gain":
        k = a
    else:
        j = fit["phys_names"].index(anchor["name"])
        k = a / phi[:, j]
    theta = phi * k[:, None]
    out = {"k": (float(np.mean(k)), float(np.std(k)))}
    for j, n in enumerate(fit["phys_names"]):
        out[n] = (float(np.mean(theta[:, j])), float(np.std(theta[:, j])))
    return out


def schur_info_loss(block):
    """Variance inflation of each phi_j caused by estimating the nuisances (theory §5: F_phiphi - F_phixi F_xixi^-1
    F_xiphi). 1.0 = nuisance costs nothing."""
    if block.Xi.shape[1] == 0:
        return {n: 1.0 for n in block.names}
    w = block.w
    P, Q = block.Phi, block.Xi
    Fpp = (P * w[:, None]).T @ P
    Fpq = (P * w[:, None]).T @ Q
    Fqq = (Q * w[:, None]).T @ Q
    Feff = Fpp - Fpq @ np.linalg.pinv(Fqq) @ Fpq.T
    v_with = np.diag(np.linalg.pinv(Feff))
    v_without = np.diag(np.linalg.pinv(Fpp))
    return {n: float(v_with[j] / v_without[j]) for j, n in enumerate(block.names)}


# ----------------------------------------------------------------------------- surge / yaw blocks from a log
def surge_yaw_blocks(log, tmap, t, weights=None, lags=(0.0, 0.0), sg_win=25, bias=True, volt_override=None,
                     smooth_f=False):
    """Blocks for decoupled surge and yaw: f_X = M_u u' + D_u u + D_uu u|u| (+ b), f_N = M_r r' + D_r r + D_rr r|r|
    (+ b), with f from the command via the thrust map at the logged voltage (shifted by the input lags)."""
    from ..data.quality import sg_filter
    from ..data.t200 import body_wrench
    from .qualify import _yaw_rate_gt
    dt = t[1] - t[0]
    u = log.interp("gt_vel", "lin_body", t)[:, 0]
    r = _yaw_rate_gt(log, t)
    us, au = sg_filter(u, sg_win, 2, 0, dt), sg_filter(u, sg_win, 2, 1, dt)
    rs, ar = sg_filter(r, sg_win, 2, 0, dt), sg_filter(r, sg_win, 2, 1, dt)
    fX = body_wrench(log, tmap, t - lags[0], volt_override)[:, 0]
    fN = body_wrench(log, tmap, t - lags[1], volt_override)[:, 5]
    w = np.ones(len(t)) if weights is None else weights
    w = np.where(np.isfinite(fX) & np.isfinite(fN), w, 0.0)
    fX, fN = np.nan_to_num(fX), np.nan_to_num(fN)
    if smooth_f:                                   # same SG smoother as the velocity side (consistent filtering)
        fX, fN = sg_filter(fX, sg_win, 2, 0, dt), sg_filter(fN, sg_win, 2, 0, dt)
    one = np.ones((len(t), 1)) if bias else None
    bx = Block("surge", np.column_stack([au, us, us * np.abs(us)]), fX, ["M_u", "D_u", "D_uu"],
               one, ["b_X"] if bias else [], w)
    by = Block("yaw", np.column_stack([ar, rs, rs * np.abs(rs)]), fN, ["M_r", "D_r", "D_rr"],
               one, ["b_N"] if bias else [], w)
    return bx, by


def blocks_from_log(log, tmap, rep=None, dt=0.02, sg_win=25, naive=False):
    """Surge/yaw blocks on a log. Qualified (rep given): offset-corrected log, NaN decoded as stop, input lags from
    the report, segment weights, logged voltage. Naive: raw timestamps, NaN commands forward-filled, zero lag,
    nominal 16 V, every sample with ground truth. Both drop samples whose smoothing window touches a gt gap."""
    from ..data.quality import gap_mask
    from .qualify import corrected_log, decode_cmd, _with_cmd
    t = np.arange(log.t_span[0] + 2, log.t_span[1] - 2, dt)
    ok = ~gap_mask(log["gt_vel"].t, t, 0.1)
    if "gt_heading_markers" in log and "ang_body" not in log["gt_vel"].data:
        ok &= ~gap_mask(log["gt_heading_markers"].t, t, 0.1)
    h = sg_win // 2 + 1
    ok &= ~(np.convolve((~ok).astype(float), np.ones(2 * h + 1), mode="same") > 0)
    if naive:
        u = log["cmd"]["u"].copy()
        for j in range(u.shape[1]):                       # forward-fill NaN (what a naive merge does)
            col = u[:, j]
            idx = np.where(~np.isnan(col), np.arange(len(col)), 0)
            np.maximum.accumulate(idx, out=idx)
            u[:, j] = col[idx]
        lg = _with_cmd(log, decode_cmd(_with_cmd(log, u)) if log.meta["cmd_kind"] != "pwm_us" else np.nan_to_num(u, nan=1500.0))
        return surge_yaw_blocks(lg, tmap, t, ok.astype(float), (0.0, 0.0), sg_win, volt_override=16.0), t
    lc = corrected_log(log, rep.summary)
    lags = (rep.summary.get("lag_surge_s", 0.0) or 0.0, rep.summary.get("lag_yaw_s", 0.0) or 0.0)
    w = rep.sample_weights(t) * ok
    return surge_yaw_blocks(lc, tmap, t, w, lags, sg_win), t
