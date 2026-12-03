"""Structure-adequacy tests for the OE core (H9 seed; RQ6). Two deployable tests (position / heading / gyro only):

1. Disturbance-score test (``disturbance_score``). Under an adequate structure the OE disturbance knots d_k (the
   coloured-noise force state) are noise: they must not be predictable from functions of the estimated state that the
   class leaves out. Per row d, regress the knot disturbances on [1, in-class features of row d, candidate off-class
   basis terms] (knot-averaged along the fitted trajectories) and Wald-test the candidate block with a Newey-West
   (HAC) covariance over the knot sequence; rows combined by Bonferroni. Flags "inadequate" at level alpha.
2. Held-out predictive test (``predictive_test``). Fit the identifier class A and a richer class B on the training
   split; evaluate both on the calibration split with parameters frozen (oe.smooth_frozen, common noise model) and
   compare per-block penalised costs with a one-sided paired t-test (blocks of ``block`` segments). Flags when B
   predicts held-out data significantly better.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from .oe import K, BASIS, phi_np


def _knot_features(res):
    """Knot-averaged basis features (S*nk, 13) and exo features (S*nk, E+E2) along the fitted trajectories."""
    prob = res["prob"]
    th, b, X0, D = prob.split(res["x"])
    tr = prob._traj([th], X0[None], D[None])[0]          # (S, L+1, 6)
    L, nk = prob.L, prob.nk
    nu = tr[:, :L, 3:6]
    ph = phi_np(nu)                                      # (S, L, 13)
    ex, eu = prob.seg_exo(th[prob.pm.n:])
    uu = nu[..., 0] * np.abs(nu[..., 0])
    ef = np.concatenate([ex, eu * uu[..., None]], -1)
    kidx = (np.arange(L) * nk) // L
    S = prob.S
    Fb = np.zeros((S, nk, K))
    Fe = np.zeros((S, nk, ef.shape[-1]))
    for m in range(nk):
        sel = kidx == m
        Fb[:, m] = ph[:, sel].mean(1)
        Fe[:, m] = ef[:, sel].mean(1)
    return Fb.reshape(S * nk, K), Fe.reshape(S * nk, -1), D.reshape(S * nk, 3)


def _hac_wald(X, y, test_cols, lags):
    n, p = X.shape
    XtX = X.T @ X
    try:
        Xi = np.linalg.pinv(XtX)
    except np.linalg.LinAlgError:
        return np.nan, 0
    b = Xi @ X.T @ y
    e = y - X @ b
    g = X * e[:, None]
    Sm = g.T @ g
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        G = g[l:].T @ g[:-l]
        Sm += w * (G + G.T)
    V = Xi @ Sm @ Xi
    bt = b[test_cols]
    Vt = V[np.ix_(test_cols, test_cols)]
    ev, U = np.linalg.eigh(Vt)
    keep = ev > 1e-10 * max(ev.max(), 1e-300)
    W = float(np.sum((U[:, keep].T @ bt) ** 2 / ev[keep]))
    return W, int(keep.sum())


def disturbance_score(res, alpha=0.05, lag_s=2.0, candidates=None, predictive=True):
    """Returns dict(p_rows, p, flag, stat). candidates: {row: [basis idx]} (default: every basis term outside the
    row's class). predictive=True (default): Granger form, regress d_k on [1, d_{k-1}, features of knot k-1] over
    chained knot pairs, so the disturbance's own push on the state (d_k -> x_k) cannot leak into the test; the
    contemporaneous form (predictive=False) false-alarms on adequate structures (EST-OE pilot) and is kept only as a
    documented negative variant."""
    prob = res["prob"]
    o = prob.o
    Fb, Fe, Dk = _knot_features(res)
    knot_s = prob.L * prob.d.dt / prob.nk
    lags = max(1, int(round(lag_s / knot_s)))
    if predictive:
        a, c = prob.kpairs[:, 0], prob.kpairs[:, 1]
        Fb, Fe, Dlag, Dk = Fb[a], Fe[a], Dk[a], Dk[c]
        lags = 2
    # knots are contiguous only within chains; HAC across chain breaks is a slight approximation
    pr, st = [], []
    for d in range(3):
        incl_b = [k for k in o.rows[d] if k < K]
        incl_e = [k - K for k in o.rows[d] if k >= K]
        cand = candidates[d] if candidates else [k for k in range(K) if k not in incl_b]
        lagcol = [Dlag[:, d]] if predictive else []
        X = np.column_stack([np.ones(len(Dk))] + lagcol + [Fb[:, incl_b], Fe[:, incl_e], Fb[:, cand]])
        sd = X.std(0)
        sd[0] = 1.0
        keep = sd > 1e-9
        Xs = X[:, keep] / sd[keep]
        nc = len(cand)
        test = [j for j in range(Xs.shape[1]) if j >= Xs.shape[1] - int(keep[-nc:].sum())]
        W, dof = _hac_wald(Xs, Dk[:, d], test, lags)
        p = float(stats.chi2.sf(W, dof)) if dof > 0 and np.isfinite(W) else 1.0
        pr.append(p)
        st.append(W)
    pmin = min(1.0, 3 * min(pr))
    return dict(p_rows=pr, p=pmin, flag=bool(pmin < alpha), stat=st, lags=lags)


def predictive_test(sm_a, sm_b, block=5, alpha=0.05):
    """One-sided paired test that class B has lower held-out penalised cost than class A (both frozen-parameter
    smoothers on the same calibration data and noise model). Returns dict(p, flag, mean_diff, n_blocks)."""
    if sm_a is None or sm_b is None:
        return dict(p=np.nan, flag=False, mean_diff=np.nan, n_blocks=0)
    ca, cb = sm_a["seg_cost"], sm_b["seg_cost"]
    if len(ca) != len(cb):
        n = min(len(ca), len(cb))
        ca, cb = ca[:n], cb[:n]
    nb = len(ca) // block
    if nb < 3:
        return dict(p=np.nan, flag=False, mean_diff=np.nan, n_blocks=nb)
    da = ca[:nb * block].reshape(nb, block).sum(1)
    db = cb[:nb * block].reshape(nb, block).sum(1)
    diff = da - db
    t = diff.mean() / (diff.std(ddof=1) / np.sqrt(nb) + 1e-300)
    p = float(stats.t.sf(t, nb - 1))
    return dict(p=p, flag=bool(p < alpha), mean_diff=float(diff.mean()), n_blocks=int(nb),
                rel_gain=float(diff.sum() / max(da.sum(), 1e-12)))
