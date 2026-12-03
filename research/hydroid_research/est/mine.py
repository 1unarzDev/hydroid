"""Fisher-scored segment mining on the identifiable (scale-free) parameterisation, closed-loop checks, and the
completion hook for the design worker (C2/C3; H4).

Identifiable coordinates (planar identifier class, thrust known only from command):
    nu_dot = C psi(nu, a, V),   C = M^-1 [Theta, B diag(kf), B diag(kr)]  (thr)
                                C = M^-1 [Theta, kf e_x, kr e_x, Gd]       (fin; rudder feature u|u| delta)
restricted per row to the identifier mask (Theta) and to the actuators that act on that row. C is invariant to the
force-scale direction (M, Theta, k) -> c (M, Theta, k) (theory §3, fit.py K8), so it needs no anchor; it is the
controller-relevant set (M^-1 D, M^-1 B T). Rows are fitted by weighted LS of nu_dot on psi_d. The reference value
phi* is the oracle-data model of the identifier class (fit.fit_oracle) mapped to C.

Mining: every qualified segment s contributes F_s = blockdiag_d(Psi_ds^T W Psi_ds / sigma_d^2). Greedy selection
minimises tr(W_R Sigma) in normalised coordinates (z = phi / scale), i.e. the expected control-relevant regret
E R = 1/2 tr(H_R Sigma) when W_R = H_R (any PSD weight matrix is accepted; default identity). A residual screen
removes segments whose RMS residual under the all-usable fit exceeds ``screen`` x the median (model-form outliers).

COMPLETION INTERFACE (consumed by the design-c2 worker)
-------------------------------------------------------
``target = completion_target(fit, W=None, m=5)`` returns a CompletionTarget with
    names      list[str]   identifiable coordinates "row:feature" (row in u|v|r; feature = basis name, "kf", "kr"
                           (= gain / m_dd), "kf_prop", "kr_prop", "rud"); the coordinate order of everything below
    phi        (p,)        posterior mean in raw identifiable units
    cov        (p, p)      posterior covariance (raw units)
    scale      (p,)        normalisation z = phi / scale used for W and the directions
    W          (p, p)      weight used (normalised coords; H_R if the caller passed one)
    directions (p, m)      most uncertain weighted directions (eigvecs of W^1/2 Sigma_z W^1/2), normalised coords
    dir_var    (m,)        weighted variance along each direction (their sum ~ 2 E[R] remaining)
    W_target   (p, p)      PSD target weight = W^1/2 (sum_i dir_var_i v_i v_i^T) W^1/2: what new data should inform
    sigma      (3,)        equation-error noise sd per row (to scale candidate information)
The design worker scores a candidate manoeuvre by computing its information in the same coordinates with
``candidate_information(spec, nu, a, volt)`` (planned trajectory nu (N,3), actuator states a (N,n), voltage) and
``completion_gain(target, F_candidate)`` = tr(W Sigma_z) - tr(W (Sigma_z^-1 + S F S)^-1), the reduction in expected
weighted regret. Both functions are pure numpy; ``target.to_json()`` serialises it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from ..data.quality import gap_mask, sg_filter
from .logsim import GAMMA_V, V_NOM, phi_np, thrust_shape

BASIS = ["u", "v", "r", "u|u|", "v|v|", "r|r|", "vr", "ur", "uv", "rr", "|v|r", "|r|v", "uu"]
ROWS = "uvr"


# ----------------------------------------------------------------------------- identifiable structure
@dataclass
class Spec:
    kind: str
    n_act: int
    rows: list            # per row: list of feature indices into psi
    names: list           # per row: names
    db: float = 0.0       # bench deadband known to the qualified pipeline
    gamma: float = GAMMA_V
    B: np.ndarray = None  # thr allocation (3, n)

    @property
    def p(self):
        return sum(len(r) for r in self.rows)

    @property
    def flat_names(self):
        return [f"{ROWS[d]}:{n}" for d in range(3) for n in self.names[d]]


def make_spec(v, db=0.07, gamma=GAMMA_V):
    """Identifier structure in identifiable coordinates. Thrusters are taken as identical (one forward and one
    reverse gain, T200-type builds), so row d has two actuator features sum_i B_di s_i^+ and sum_i B_di s_i^-
    with coefficients kf/m_dd and kr/m_dd (diagonal M)."""
    K = len(BASIS)
    mask = v.mask
    if v.kind == "thr":
        n = v.n_act
        rows, names = [], []
        for d in range(3):
            idx = [k for k in range(K) if mask[d, k]] + [K + 2 * d, K + 2 * d + 1]
            rows.append(idx)
            names.append([BASIS[k] for k in idx[:-2]] + ["kf", "kr"])
        spec = Spec("thr", n, rows, names, db, gamma)
        spec.B = np.asarray(v.params["B"], float)
        return spec
    rows, names = [], []
    idx0 = [k for k in range(K) if mask[0, k]] + [K, K + 1]
    rows.append(idx0)
    names.append([BASIS[k] for k in idx0[:-2]] + ["kf_prop", "kr_prop"])
    u12 = sorted(set(k for k in range(K) if mask[1, k] or mask[2, k]))
    for d in (1, 2):
        rows.append(u12 + [K + 2])
        names.append([BASIS[k] for k in u12] + ["rud"])
    return Spec("fin", 2, rows, names, 0.0, gamma)


def psi_full(spec, nu, a, volt=None, bench=True):
    """Full feature matrix (N, K + 2n) thr / (N, K + 3) fin. bench=True: deadband + voltage law of the bench map
    (qualified pipeline); bench=False: plain a|a| (naive)."""
    nu = np.asarray(nu, float)
    a = np.nan_to_num(np.asarray(a, float))
    ph = phi_np(nu)
    vs = np.ones(len(nu)) if (volt is None or not bench) else (np.asarray(volt, float) / V_NOM) ** spec.gamma
    if spec.kind == "thr":
        s = thrust_shape(a, spec.db) if bench else a * np.abs(a)
        s = s * vs[:, None]
        B = spec.B
        cols = []
        for d in range(3):
            cols += [(s * (a >= 0)) @ B[d], (s * (a < 0)) @ B[d]]
        return np.hstack([ph, np.column_stack(cols)])
    s0 = (thrust_shape(a[:, :1], spec.db) if bench else a[:, :1] * np.abs(a[:, :1]))[:, 0] * vs
    rud = nu[:, 0] * np.abs(nu[:, 0]) * a[:, 1]
    return np.column_stack([ph, s0 * (a[:, 0] >= 0), s0 * (a[:, 0] < 0), rud])


def oracle_phi(v, spec, params):
    """Identifiable coordinates of a parameter dict (e.g. fit.fit_oracle output or the truth)."""
    M, Th = params["M"], params["Theta"]
    if spec.kind == "thr":
        kf, kr = float(np.mean(params["kf"])), float(np.mean(params["kr"]))
        Mi = np.linalg.inv(M)
        C = np.hstack([Mi @ Th, np.zeros((3, 6))])
        for d in range(3):
            C[d, len(BASIS) + 2 * d] = kf / M[d, d]
            C[d, len(BASIS) + 2 * d + 1] = kr / M[d, d]
        return np.concatenate([C[d, spec.rows[d]] for d in range(3)])
    else:
        G = np.column_stack([[params["kf"][0], 0, 0], [params["kr"][0], 0, 0], params["Gd"]])
    C = np.linalg.solve(M, np.hstack([Th, G]))
    return np.concatenate([C[d, spec.rows[d]] for d in range(3)])


# ----------------------------------------------------------------------------- data -> per-sample features
def log_features(log, spec, t, rep=None, naive=False, sg_win=25, lag=None):
    """nu, nu_dot from ground truth (SG-smoothed); actuator from the command (NaN = stopped), shifted by the input lag
    from the qualification report (qualified) or not at all (naive: NaN forward-filled, no voltage law/deadband,
    raw timestamps). Returns dict(t, nu, nudot, psi, ok)."""
    from .qualify import corrected_log
    dt = t[1] - t[0]
    ok = ~gap_mask(log["gt_vel"].t, t, 0.1)
    h = sg_win // 2 + 1
    ok &= ~(np.convolve((~ok).astype(float), np.ones(2 * h + 1), mode="same") > 0)
    g = log["gt_vel"]
    raw = np.column_stack([log.interp("gt_vel", "lin_body", t)[:, :2], log.interp("gt_vel", "ang_body", t)[:, 2]])
    nu = sg_filter(raw, sg_win, 2, 0, dt)
    nudot = sg_filter(raw, sg_win, 2, 1, dt)
    if naive:
        u = log["cmd"]["u"].copy()
        for j in range(u.shape[1]):
            col = u[:, j]
            idx = np.where(~np.isnan(col), np.arange(len(col)), 0)
            np.maximum.accumulate(idx, out=idx)
            u[:, j] = col[idx]
        tc = log["cmd"].t
        k = np.clip(np.searchsorted(tc, t, side="right") - 1, 0, len(tc) - 1)
        a = np.nan_to_num(u[k])
        P = psi_full(spec, nu, a, None, bench=False)
    else:
        lc = corrected_log(log, rep.summary) if rep is not None else log
        c = lc["cmd"]
        a = c["u"]
        a = (a - 1500.0) / 400.0 if lc.meta["cmd_kind"] == "pwm_us" else np.nan_to_num(a)
        volt = lc.interp("battery", "voltage", t) if "battery" in lc else None
        K = len(BASIS)
        def build(L):
            k = np.clip(np.searchsorted(c.t, t - L, side="right") - 1, 0, len(c.t) - 1)
            Pl = psi_full(spec, nu, a[k], volt, bench=True)
            Pl[:, K:] = sg_filter(Pl[:, K:], sg_win, 2, 0, dt)
            return Pl
        if lag is None or lag == "scan":
            # input delay by an equation-error scan on the identifier regression itself (all rows; usable data)
            w0 = (rep.sample_weights(t) if rep is not None else np.ones(len(t))) * ok
            best = (np.inf, 0.0)
            for L in np.arange(-0.3, 0.6 + 1e-9, 0.02):
                Pl = build(L)
                cost = 0.0
                for d in range(3):
                    m = w0 > 0
                    X, y = Pl[m][:, spec.rows[d]], nudot[m, d]
                    b_, *_ = np.linalg.lstsq(X, y, rcond=None)
                    cost += np.mean((y - X @ b_) ** 2) / (np.var(y) + 1e-12)
                if cost < best[0]:
                    best = (cost, float(L))
            L = best[1]
        else:
            L = float(lag)
        return dict(t=t, nu=nu, nudot=nudot, psi=build(L), ok=ok, lag=L)
    # filter the actuator features with the same SG smoother as nu / nu_dot (consistent filtering; otherwise the
    # smoothed nu_dot against raw zero-order-hold commands attenuates the actuator coefficients)
    K = len(BASIS)
    P[:, K:] = sg_filter(P[:, K:], sg_win, 2, 0, dt)
    return dict(t=t, nu=nu, nudot=nudot, psi=P, ok=ok)


# ----------------------------------------------------------------------------- fitting
def fit_rows(spec, feats, w):
    """Weighted LS per row; returns dict(phi, cov, sigma, names, n)."""
    phis, covs, sig = [], [], []
    for d in range(3):
        m = w > 0
        X = feats["psi"][m][:, spec.rows[d]]
        y = feats["nudot"][m, d]
        ww = w[m]
        sw = np.sqrt(ww)
        b, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
        res = y - X @ b
        s2 = float(np.sum(ww * res ** 2) / max(np.sum(ww) - X.shape[1], 1.0))
        r = res * sw
        rho = float(np.clip(np.corrcoef(r[:-1], r[1:])[0, 1], 0, 0.999)) if len(r) > 10 else 0.0
        infl = (1 + rho) / (1 - rho)
        covs.append(s2 * infl * np.linalg.pinv((X * ww[:, None]).T @ X))
        phis.append(b)
        sig.append(np.sqrt(s2))
    p = spec.p
    C = np.zeros((p, p))
    o = 0
    for c in covs:
        C[o:o + len(c), o:o + len(c)] = c
        o += len(c)
    return dict(phi=np.concatenate(phis), cov=C, sigma=np.array(sig), names=spec.flat_names, n=int((w > 0).sum()))


def segment_information(spec, feats, w, segments, sigma):
    """Fisher matrices (raw coords) per segment: list of (index mask, F_s)."""
    out = []
    for s in segments:
        m = (feats["t"] >= s["t0"]) & (feats["t"] < s["t1"]) & (w > 0)
        F = np.zeros((spec.p, spec.p))
        o = 0
        for d in range(3):
            X = feats["psi"][m][:, spec.rows[d]]
            k = len(spec.rows[d])
            F[o:o + k, o:o + k] = (X * w[m][:, None]).T @ X / sigma[d] ** 2
            o += k
        out.append((m, F))
    return out


def normaliser(phi, spec, floor=0.05):
    sc = np.abs(phi).astype(float)
    o = 0
    for d in range(3):
        k = len(spec.rows[d])
        mx = sc[o:o + k].max() if k else 1.0
        sc[o:o + k] = np.maximum(sc[o:o + k], floor * max(mx, 1e-9))
        o += k
    return sc


def mine(spec, feats, w, segments, fit_all, W=None, target_ratio=1.25, screen=3.0, prior=1e-6):
    """Greedy Fisher mining. Returns dict(selected (list of segment idx), weights (N,), curve, J_all, screened)."""
    sc = normaliser(fit_all["phi"], spec)
    S = np.diag(sc)
    p = spec.p
    W = np.eye(p) if W is None else np.asarray(W, float)
    info = segment_information(spec, feats, w, segments, fit_all["sigma"])
    # residual screen (model-form outliers)
    rms = []
    for m, _ in info:
        if m.sum() < 10:
            rms.append(np.nan)
            continue
        e = []
        o = 0
        for d in range(3):
            k = len(spec.rows[d])
            pred = feats["psi"][m][:, spec.rows[d]] @ fit_all["phi"][o:o + k]
            e.append((feats["nudot"][m, d] - pred) / fit_all["sigma"][d])
            o += k
        rms.append(float(np.sqrt(np.mean(np.square(e)))))
    rms = np.array(rms)
    med = np.nanmedian(rms) if np.isfinite(rms).any() else 1.0
    screened = [i for i, r in enumerate(rms) if np.isfinite(r) and r > screen * med]
    cand = [i for i, (m, _) in enumerate(info) if m.sum() >= 10 and i not in screened]
    Fz = {i: S @ info[i][1] @ S for i in cand}
    P0 = prior * np.eye(p)
    J = lambda F: float(np.trace(W @ np.linalg.pinv(F)))
    F_all = P0 + sum(Fz.values()) if cand else P0
    J_all = J(F_all)
    sel, F_sel, curve = [], P0.copy(), []
    remaining = list(cand)
    while remaining:
        gains = [J(F_sel) - J(F_sel + Fz[i]) for i in remaining]
        b = remaining[int(np.argmax(gains))]
        sel.append(b)
        F_sel = F_sel + Fz[b]
        remaining.remove(b)
        curve.append(J(F_sel))
        if curve[-1] <= target_ratio * J_all:
            break
    wsel = np.zeros_like(w)
    for i in sel:
        wsel[info[i][0]] = w[info[i][0]]
    return dict(selected=sel, weights=wsel, curve=curve, J_all=J_all, screened=screened, rms=rms.tolist(),
                n_candidates=len(cand))


# ----------------------------------------------------------------------------- evaluation
def phi_error(phi_hat, phi_star, spec):
    sc = normaliser(phi_star, spec)
    e = (phi_hat - phi_star) / sc
    return dict(median_abs=float(np.median(np.abs(e))), rms=float(np.sqrt(np.mean(e ** 2))), vec=e)


def one_step_nrmse(spec, phi, nu, a, volt, nudot_true, bench=True):
    P = psi_full(spec, nu, a, volt, bench)
    out = []
    o = 0
    for d in range(3):
        k = len(spec.rows[d])
        pred = P[:, spec.rows[d]] @ phi[o:o + k]
        out.append(float(np.sqrt(np.mean((pred - nudot_true[:, d]) ** 2)) / (np.std(nudot_true[:, d]) + 1e-12)))
        o += k
    return out


def simulate_model(spec, phi, nu0, a, volt, dt, bench=True):
    """Integrate nu_dot = C psi(nu, a, V) (RK2) from nu0 over the given actuator/voltage sequence."""
    nu = np.zeros((len(a), 3))
    nu[0] = nu0
    Cs = []
    o = 0
    for d in range(3):
        k = len(spec.rows[d])
        Cs.append((spec.rows[d], phi[o:o + k]))
        o += k
    def f(x, ai, vi):
        P = psi_full(spec, x[None], ai[None], None if vi is None else np.array([vi]), bench)[0]
        return np.array([P[idx] @ c for idx, c in Cs])
    for i in range(len(a) - 1):
        vi = None if volt is None else volt[i]
        k1 = f(nu[i], a[i], vi)
        k2 = f(nu[i] + dt * k1, a[i], vi)
        nu[i + 1] = nu[i] + 0.5 * dt * (k1 + k2)
        if not np.all(np.isfinite(nu[i + 1])) or np.abs(nu[i + 1]).max() > 50:
            nu[i + 1:] = np.nan
            break
    return nu


def multi_step_nrmse(spec, phi, truth, H=5.0, n_win=30, bench=True, seed=0):
    """Hold-out multi-step: windows of H s on the truth trajectory (true actuator states, voltage) simulated with
    the fitted model from the true initial velocity. NRMSE per DOF (normalised by the hold-out velocity sd)."""
    rng = np.random.default_rng(seed)
    t, X, A = truth["sub_t"], truth["sub_x"], truth["sub_a"]
    dt = t[1] - t[0]
    volt = np.interp(t, truth["tc"], truth["volt"])
    nH = int(H / dt)
    sd = X[:, 3:6].std(0) + 1e-12
    errs = []
    for _ in range(n_win):
        i0 = rng.integers(0, len(t) - nH - 1)
        sim = simulate_model(spec, phi, X[i0, 3:6], A[i0:i0 + nH], volt[i0:i0 + nH], dt, bench)
        if np.isnan(sim).any():
            errs.append([10.0] * 3)
            continue
        errs.append(np.sqrt(np.mean((sim - X[i0:i0 + nH, 3:6]) ** 2, 0)) / sd)
    return np.median(np.array(errs), 0).tolist()


# ----------------------------------------------------------------------------- closed-loop: excitation (IV) test
def hausman_iv(spec, feats, w, pilot, row=2):
    """Excitation-based closed-loop test (Durbin-Wu-Hausman) for one row: LS vs IV with instruments built from the
    external signal (pilot / reference axes: P, P|P|) plus the velocity features. Under open loop (actuator features
    driven by the external signal) LS and IV agree; feedback makes the actuator features correlate with the
    equation error and the two diverge. Returns (H, dof, p-value approx, first-stage F-min)."""
    m = w > 0
    X = feats["psi"][m][:, spec.rows[row]]
    y = feats["nudot"][m, row]
    K = len(BASIS)
    act = [j for j, idx in enumerate(spec.rows[row]) if idx >= K]
    exo = [j for j, idx in enumerate(spec.rows[row]) if idx < K]
    Pm = pilot[m]
    Z = np.column_stack([np.ones(m.sum()), Pm, Pm * np.abs(Pm), X[:, exo]])
    # first stage
    G, *_ = np.linalg.lstsq(Z, X[:, act], rcond=None)
    Xa_hat = Z @ G
    r2 = 1 - ((X[:, act] - Xa_hat) ** 2).sum(0) / np.maximum(((X[:, act] - X[:, act].mean(0)) ** 2).sum(0), 1e-12)
    Xiv = X.copy()
    Xiv[:, act] = Xa_hat
    b_iv, *_ = np.linalg.lstsq(Xiv, y, rcond=None)
    b_ls, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ b_ls
    s2 = float(res @ res / max(len(y) - X.shape[1], 1))
    r = res
    rho = float(np.clip(np.corrcoef(r[:-1], r[1:])[0, 1], 0, 0.999)) if len(r) > 10 else 0.0
    infl = (1 + rho) / (1 - rho)
    V_ls = s2 * infl * np.linalg.pinv(X.T @ X)
    V_iv = s2 * infl * np.linalg.pinv(Xiv.T @ Xiv)
    d = (b_iv - b_ls)[act]
    Vd = (V_iv - V_ls)[np.ix_(act, act)]
    ev, U = np.linalg.eigh(Vd)
    keep = ev > 1e-12 * max(ev.max(), 1e-30)
    Hs = float(np.sum((U[:, keep].T @ d) ** 2 / ev[keep]))
    k = int(keep.sum())
    # Wilson-Hilferty chi2 tail approximation (no scipy dependency)
    from math import erf, sqrt
    if k == 0:
        return 0.0, 0, 1.0, float(r2.min())
    z = ((Hs / k) ** (1 / 3) - (1 - 2 / (9 * k))) / sqrt(2 / (9 * k))
    pval = 0.5 * (1 - erf(z / sqrt(2)))
    return Hs, k, float(pval), float(r2.min())


# ----------------------------------------------------------------------------- completion hook
@dataclass
class CompletionTarget:
    names: list
    phi: np.ndarray
    cov: np.ndarray
    scale: np.ndarray
    W: np.ndarray
    directions: np.ndarray
    dir_var: np.ndarray
    W_target: np.ndarray
    sigma: np.ndarray

    def to_json(self):
        return json.dumps({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.__dict__.items()})


def completion_target(spec, fit, W=None, m=5):
    sc = normaliser(fit["phi"], spec)
    Si = np.diag(1 / sc)
    Sz = Si @ fit["cov"] @ Si
    p = spec.p
    W = np.eye(p) if W is None else np.asarray(W, float)
    ew, Ew = np.linalg.eigh(W)
    Wh = Ew @ np.diag(np.sqrt(np.maximum(ew, 0))) @ Ew.T
    lam, V = np.linalg.eigh(Wh @ Sz @ Wh)
    order = np.argsort(lam)[::-1][:m]
    D = V[:, order]
    Wt = Wh @ (D * lam[order]) @ D.T @ Wh
    return CompletionTarget(spec.flat_names, fit["phi"], fit["cov"], sc, W, D, lam[order], Wt, fit["sigma"])


def candidate_information(spec, nu, a, volt=None, sigma=None):
    """Fisher information (raw identifiable coords) of a planned trajectory (nu (N,3), actuator states a (N,n))."""
    P = psi_full(spec, nu, a, volt, bench=True)
    sigma = np.ones(3) if sigma is None else sigma
    F = np.zeros((spec.p, spec.p))
    o = 0
    for d in range(3):
        X = P[:, spec.rows[d]]
        k = len(spec.rows[d])
        F[o:o + k, o:o + k] = X.T @ X / sigma[d] ** 2
        o += k
    return F


def completion_gain(target, F_candidate):
    S = np.diag(target.scale)
    Si = np.diag(1 / target.scale)
    Sz = Si @ target.cov @ Si
    post = np.linalg.pinv(np.linalg.pinv(Sz) + S @ F_candidate @ S)
    return float(np.trace(target.W @ Sz) - np.trace(target.W @ post))
