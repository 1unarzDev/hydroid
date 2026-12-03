"""Exploratory equation-error LS fit of surge and yaw for BlueROV2-class logs (checks the data are usable; not an
identifier). Model per DOF (Fossen form, decoupled, magnitudes positive):
    surge:  X_thr(t - L) = M_u u' + D_u u + D_uu u|u| + k_vr v r + b
    yaw:    N_thr(t - L) = M_r r' + D_r r + D_rr r|r| + b
X_thr, N_thr are *estimated* from command through the T200 bench map and the thruster geometry; L is the input lag
found by the equation-error lag scan (hydroid_research.data.quality.lag_scan), which also absorbs clock offsets.
Velocities from mocap are smoothed and differentiated with a Savitzky-Golay filter.

Published BlueROV2 Heavy sets used for ratios (verified against the sources, 2026-12-01):
  VB  von Benzon, Sorensen, Uth, Jouffroy, Liniger, Pedersen, J. Mar. Sci. Eng. 10(12):1898 (2022), Table A1:
      m 13.5, X_u' 6.36, I_z 0.37, N_r' 0.222 (added mass: Eidsvik empirical), X_u 13.7, X_u|u| 141, N_r 0,
      N_r|r| 1.5 (damping: own pool tests).
  WU  Wu, C.-J., "6-DoF Modelling and Control of a Remotely Operated Vehicle", M.Eng. thesis, Flinders University
      (2018), Tables 5.1-5.3: m 11.5, X_u' 5.5, I_z 0.16, N_r' 0.12, X_u 4.03, X_u|u| 18.18, N_r 0.07, N_r|r| 1.55.
      Not identified: the thesis states the planned experiments could not be run and values were taken from
      earlier BlueROV (Sandoy) data.
"""
from __future__ import annotations

import numpy as np

from .quality import body_rates_gt, gap_mask, lag_scan, open_loop_mask, sg_filter
from .t200 import body_wrench

PUBLISHED = {
    "VB2022": {"M_u": 13.5 + 6.36, "D_u": 13.7, "D_uu": 141.0, "M_r": 0.37 + 0.222, "D_r": 0.0, "D_rr": 1.5},
    "WU2018": {"M_u": 11.5 + 5.5, "D_u": 4.03, "D_uu": 18.18, "M_r": 0.16 + 0.12, "D_r": 0.07, "D_rr": 1.55},
}


def segment_data(log, tmap, dt=0.02, sg_win=25, lags=None, require_open_loop=True):
    t0, t1 = log.t_span
    t = np.arange(t0 + 2, t1 - 2, dt)
    ok = ~gap_mask(log["gt_vel"].t, t, 0.1)
    if "gt_heading_markers" in log:
        ok &= ~gap_mask(log["gt_heading_markers"].t, t, 0.1)
    # erode by the filter half-window so smoothed derivatives never straddle a gap
    h = sg_win // 2 + 1
    bad = np.convolve((~ok).astype(float), np.ones(2 * h + 1), mode="same") > 0
    ok = ~bad
    u, v, r = body_rates_gt(log, t)
    d = {"t": t, "u": sg_filter(u, sg_win, 2, 0, dt), "v": sg_filter(v, sg_win, 2, 0, dt),
         "r": sg_filter(r, sg_win, 2, 0, dt), "au": sg_filter(u, sg_win, 2, 1, dt), "ar": sg_filter(r, sg_win, 2, 1, dt)}
    tau0 = body_wrench(log, tmap, t)
    if lags is None:
        grid = np.arange(-1.0, 1.0 + 1e-9, dt)
        w = ok.astype(float)
        Ls, r2s, _ = lag_scan(tau0[:, 0] * w, d["au"] * w, d["u"] * w, dt, grid)
        Ly, r2y, _ = lag_scan(tau0[:, 5] * w, d["ar"] * w, d["r"] * w, dt, grid)
        lags = (float(Ls[np.argmax(r2s)]), float(Ly[np.argmax(r2y)]))
    d["X"] = body_wrench(log, tmap, t - lags[0])[:, 0]
    d["N"] = body_wrench(log, tmap, t - lags[1])[:, 5]
    if require_open_loop:
        ok &= open_loop_mask(log, t)
    d["ok"] = ok
    d["lags"] = lags
    return d


def _design(d, dof):
    if dof == "surge":
        A = np.column_stack([d["au"], d["u"], d["u"] * np.abs(d["u"]), d["v"] * d["r"], np.ones_like(d["u"])])
        return A, d["X"], ["M_u", "D_u", "D_uu", "k_vr", "bias_X"]
    A = np.column_stack([d["ar"], d["r"], d["r"] * np.abs(d["r"]), np.ones_like(d["r"])])
    return A, d["N"], ["M_r", "D_r", "D_rr", "bias_N"]


def fit(segments, dof, n_boot=200, block_s=5.0, seed=0):
    """Pooled OLS over segments with moving-block bootstrap SEs and a held-out R2 (alternate 30 s blocks)."""
    As, ys, ts = [], [], []
    for k, d in enumerate(segments):
        A, y, names = _design(d, dof)
        m = d["ok"]
        As.append(A[m]); ys.append(y[m]); ts.append(d["t"][m] + 1e5 * k)
    A, y, t = np.vstack(As), np.concatenate(ys), np.concatenate(ts)
    if len(y) < 50:
        return None
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    r2 = 1 - np.sum((y - A @ c) ** 2) / np.sum((y - y.mean()) ** 2)
    blk = np.floor(t / block_s).astype(np.int64)
    ub = np.unique(blk)
    rng = np.random.default_rng(seed)
    idx_of = {b: np.flatnonzero(blk == b) for b in ub}
    boots = []
    for _ in range(n_boot):
        sel = np.concatenate([idx_of[b] for b in rng.choice(ub, len(ub))])
        cb, *_ = np.linalg.lstsq(A[sel], y[sel], rcond=None)
        boots.append(cb)
    se = np.std(boots, axis=0)
    half = (np.floor(t / 30.0).astype(np.int64) % 2) == 0
    ch, *_ = np.linalg.lstsq(A[half], y[half], rcond=None)
    yo = y[~half]
    r2_ho = 1 - np.sum((yo - A[~half] @ ch) ** 2) / np.sum((yo - yo.mean()) ** 2)
    return {"names": names, "coef": c, "se": se, "r2": float(r2), "r2_holdout": float(r2_ho), "n": int(len(y))}


def compare(res, dof):
    rows = []
    keys = ("M_u", "D_u", "D_uu") if dof == "surge" else ("M_r", "D_r", "D_rr")
    est = dict(zip(res["names"], res["coef"]))
    se = dict(zip(res["names"], res["se"]))
    for n in res["names"]:
        row = {"dof": dof, "param": n, "estimate": est[n], "se_boot": se[n], "n": res["n"], "r2": res["r2"],
               "r2_holdout": res["r2_holdout"]}
        for src, P in PUBLISHED.items():
            row[f"pub_{src}"] = P.get(n, np.nan)
            row[f"ratio_{src}"] = est[n] / P[n] if n in P and P[n] != 0 else np.nan
        rows.append(row)
    # scale-free quantities: thrust-map / allocation scale errors cancel in D/M
    M = est[keys[0]]
    for n in keys[1:]:
        row = {"dof": dof, "param": f"{n}/{keys[0]}", "estimate": est[n] / M, "se_boot": np.nan, "n": res["n"],
               "r2": res["r2"], "r2_holdout": res["r2_holdout"]}
        for src, P in PUBLISHED.items():
            pv = P[n] / P[keys[0]]
            row[f"pub_{src}"] = pv
            row[f"ratio_{src}"] = (est[n] / M) / pv if pv != 0 else np.nan
        rows.append(row)
    return rows
