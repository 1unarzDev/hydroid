"""Identifier-class models: oracle-data fit (unlimited noise-free truth data) and controlled perturbations.

The identifier class is (M_A free: diagonal, plus the sway-yaw off-diagonal for fin vehicles; masked Theta; actuator
gains). The rigid-body mass matrix M_RB is known (weighed).

Scale anchor (theory §3, K8): a weighed M_RB is NOT an anchor while M_A and the gains are free, because
(M_A + c M, (1+c) Theta, (1+c) gains) satisfies the same equation exactly (fixed 2026-12-01; the draft claimed
otherwise and lstsq returned the min-norm member of the null space). ``anchor`` fixes the force scale:
  "bollard" (default): thr -> all forward thrust gains kf known (bench/bollard calibration);
                       fin -> propeller kf known + sway added mass M_A[1,1] from a prior (slender-body). The fin
                       sway/yaw rows have their own scale direction (the rudder gains are free), hence the second anchor.
  "none": no anchor; returns the min-norm solution and the null-space dimension (K8 positive control).
Scale-equivalent models give identical closed-loop control for every recipe here (allocation inverts the gains).
"""
from __future__ import annotations

import numpy as np

from . import planar as P


def _thr_force_columns(v, a):
    """Per-sample actuator regressors for thr vehicles: tau = sum_i B_i * s_i * (kf_i [a>=0] + kr_i [a<0])."""
    B = v.params["B"]
    shape = a * np.abs(a)                        # (N, n)
    pos = (a >= 0).astype(float)
    cols = []
    for i in range(v.n_act):
        cols.append(B[:, i][None, :] * (shape[:, i] * pos[:, i])[:, None])        # kf_i
        cols.append(B[:, i][None, :] * (shape[:, i] * (1 - pos[:, i]))[:, None])  # kr_i
    return np.stack(cols, axis=-1)               # (N, 3, 2n)


def truth_samples(v, n=20000, seed=0, envelope=None):
    """Noise-free (nu, a, phi(nu), nudot) samples from the truth. ``envelope``: None (default box up to 1.3 x deploy
    speed), a dict {"u": (lo, hi), "v": (lo, hi), "r": (lo, hi)[, "a_frac": f]} of uniform ranges, or an array of
    nu samples (m, 3) to resample from (e.g. states visited by task trajectories)."""
    rng = np.random.default_rng(seed)
    U = v.speeds["deploy"] * 1.3
    if envelope is None:
        nu = np.stack([rng.uniform(-0.5 * U, U, n), rng.uniform(-0.5 * U, 0.5 * U, n),
                       rng.uniform(-1.0, 1.0, n) * (1.5 if v.kind == "thr" else 0.5)], 1)
        af = 1.0
    elif isinstance(envelope, dict):
        nu = np.stack([rng.uniform(*envelope[k], n) for k in ("u", "v", "r")], 1)
        af = envelope.get("a_frac", 1.0)
    else:
        env = np.asarray(envelope, float)
        nu = env[rng.integers(len(env), size=n)]
        af = 1.0
    a = rng.uniform(af * v.cmd_lo, af * v.cmd_hi, size=(n, v.n_act))
    p = v.params
    ph = P.phi_np(nu)
    tau = _tau_np(v, nu, a)
    rhs = ph @ p["Theta"].T + tau
    nudot = np.linalg.solve(p["M"], rhs.T).T
    return nu, a, ph, nudot


def _tau_np(v, nu, a):
    p = v.params
    if v.kind == "thr":
        k = np.where(a >= 0, p["kf"], p["kr"])
        return (k * a * np.abs(a)) @ p["B"].T
    prop = a[:, 0] * np.abs(a[:, 0]) * np.where(a[:, 0] >= 0, p["kf"][0], p["kr"][0])
    u = nu[:, 0]
    out = np.zeros((len(nu), 3))
    out[:, 0] = prop
    out += p["Gd"][None, :] * (u * np.abs(u) * a[:, 1])[:, None]
    return out


def fit_oracle(v, n=20000, seed=0, anchor="bollard", return_info=False, cls="mask", envelope=None):
    """Least squares on unlimited noise-free truth data. Returns (params dict, names) or, with ``return_info``,
    (params, names, info) where info has the rank deficiency of the regressor.

    cls="mask": the identifier class (v.mask, diagonal M_A [+ fin sway-yaw]). cls="rich": every basis entry free in
    every row and a full symmetric M_A (fin: M_A diagonal + sway-yaw) (goal.md: M* = best model in a RICH class; in F1 this class contains the truth,
    so M*_rich reproduces it). ``envelope``: see truth_samples."""
    nu, a, ph, nudot = truth_samples(v, n, seed, envelope)
    if cls == "rich":
        return fit_ls(rich_view(v), nu, a, ph, nudot, anchor=anchor, return_info=return_info)
    return fit_ls(v, nu, a, ph, nudot, anchor=anchor, return_info=return_info)


def rich_view(v):
    """Shallow copy of the vehicle whose identifier class is the full basis and a full symmetric M_A."""
    import copy
    w = copy.copy(v)
    w.mask = np.ones((3, P.K), bool)
    w.full_ma = True
    return w


def known_names(v, anchor):
    if anchor == "none":
        return []
    if anchor != "bollard":
        raise ValueError(anchor)
    if v.kind == "thr":
        return [("KF", i, 0) for i in range(v.n_act)]
    if getattr(v, "full_ma", False):
        # rich fin class: with every basis term free in the sway and yaw rows and a single rudder input, the
        # sway-yaw added-mass block is collinear with the basis (2 more null directions); the oracle anchors it
        return [("KF", 0, 0), ("MA", 1, 1), ("MA", 1, 2), ("MA", 2, 2)]
    return [("KF", 0, 0), ("MA", 1, 1)]


def _true_value(v, nm):
    p = v.params
    if nm[0] == "KF":
        return p["kf"][nm[1]]
    if nm[0] == "MA":
        return (p["M"] - v.mrb)[nm[1], nm[2]]
    raise ValueError(nm)


def fit_ls(v, nu, a, ph, nudot, anchor="bollard", return_info=False, weights=None):
    """Equation-error least squares of the identifier class on given samples (nu, a, phi(nu_r), nudot).
    Anchored entries are taken from the vehicle card (their 'calibrated' values) and moved to the right side."""
    Af, bf, names, known, free, sol_known = regressor(v, nu, a, ph, nudot, anchor)
    N = len(nu)
    if weights is not None:
        w = np.repeat(np.asarray(weights, float), 3)
        Af, bf = Af * w[:, None], bf * w
    sol_f, _, rank, sv = np.linalg.lstsq(Af, bf, rcond=None)
    sol = np.zeros(len(names))
    sol[free] = sol_f
    for nm, val in zip(known, sol_known):
        sol[names.index(nm)] = val
    p = _assemble(v, names, sol)
    if return_info:
        return p, names, dict(n_free=len(free), rank=int(rank), null_dim=len(free) - int(rank),
                              cond=float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf"), known=known)
    return p, names


def regressor(v, nu, a, ph, nudot, anchor="bollard"):
    """Equation-error regressor of the identifier class. Returns (A_free (3N, p), b (3N,), names, known names,
    free column indices into names, known values). Rows are sample-major: [s0 surge, s0 sway, s0 yaw, s1 ...]."""
    ph = np.asarray(ph, dtype=float)
    N = len(nu)
    mask = v.mask
    # unknown vector layout
    names = []
    for d in range(3):
        names.append(("MA", d, d))
    if getattr(v, "full_ma", False) and v.kind == "thr":
        names += [("MA", 0, 1), ("MA", 0, 2), ("MA", 1, 2)]
    elif getattr(v, "full_ma", False):
        # fin: surge-sway/yaw M_A couplings are collinear with the free surge-row basis in equation error (the
        # rudder term enters both sway and yaw accelerations), so the rich fin class keeps M_A[1,2] only
        names.append(("MA", 1, 2))
    elif v.kind == "fin":
        names.append(("MA", 1, 2))
    for d in range(3):
        for k in range(P.K):
            if mask[d, k]:
                names.append(("TH", d, k))
    if v.kind == "thr":
        for i in range(v.n_act):
            names += [("KF", i, 0), ("KR", i, 0)]
        act_cols = _thr_force_columns(v, a)
    else:
        names += [("KF", 0, 0), ("KR", 0, 0), ("GD", 1, 0), ("GD", 2, 0)]
    A = np.zeros((N, 3, len(names)))
    for j, nm in enumerate(names):
        if nm[0] == "MA":
            _, r, c = nm
            A[:, r, j] += nudot[:, c]
            if r != c:
                A[:, c, j] += nudot[:, r]
        elif nm[0] == "TH":
            _, d, k = nm
            A[:, d, j] = -ph[:, k]
        elif nm[0] in ("KF", "KR") and v.kind == "thr":
            i = nm[1]
            A[:, :, j] = -act_cols[:, :, 2 * i + (0 if nm[0] == "KF" else 1)]
        elif nm[0] == "KF":
            A[:, 0, j] = -(a[:, 0] * np.abs(a[:, 0]) * (a[:, 0] >= 0))
        elif nm[0] == "KR":
            A[:, 0, j] = -(a[:, 0] * np.abs(a[:, 0]) * (a[:, 0] < 0))
        elif nm[0] == "GD":
            d = nm[1]
            A[:, d, j] = -(nu[:, 0] * np.abs(nu[:, 0]) * a[:, 1])
    b = -(nudot @ v.mrb.T)
    known = [nm for nm in known_names(v, anchor) if nm in names]
    free = [j for j, nm in enumerate(names) if nm not in known]
    for nm in known:
        j = names.index(nm)
        b = b - A[:, :, j] * _true_value(v, nm)
    Af = A[:, :, free].reshape(N * 3, -1)
    bf = b.reshape(-1)
    return Af, bf, names, known, free, [_true_value(v, nm) for nm in known]


def _assemble(v, names, sol):
    p = {k: np.array(val, dtype=float, copy=True) for k, val in v.params.items()}
    MA = np.zeros((3, 3))
    Th = np.zeros((3, P.K))
    for nm, s in zip(names, sol):
        if nm[0] == "MA":
            MA[nm[1], nm[2]] = s
            MA[nm[2], nm[1]] = s
        elif nm[0] == "TH":
            Th[nm[1], nm[2]] = s
        elif nm[0] == "KF":
            p["kf"][nm[1]] = s
        elif nm[0] == "KR":
            p["kr"][nm[1]] = s
        elif nm[0] == "GD":
            p["Gd"][nm[1]] = s
    p["M"] = v.mrb + MA
    p["Theta"] = Th
    return p


def coriolis_consistent(v, p):
    """For thr vehicles re-derive the Coriolis/Munk Theta entries from the (diagonal) M."""
    if v.kind != "thr":
        return p
    m11, m22 = p["M"][0, 0], p["M"][1, 1]
    p["Theta"][0, P.IDX["vr"]] = m22
    p["Theta"][1, P.IDX["ur"]] = -m11
    p["Theta"][2, P.IDX["uv"]] = -(m22 - m11)
    return p


def perturb(v, p0, level, rng):
    """Multiply every free physical scalar by (1+level)^s, s ~ U(-1, 1): added mass, free damping/lift entries,
    actuator gains, lags. Coriolis entries of thr vehicles stay consistent with the perturbed M."""
    p = {k: np.array(val, dtype=float, copy=True) for k, val in p0.items()}
    f = lambda: (1.0 + level) ** rng.uniform(-1, 1)
    MA = p["M"] - v.mrb
    for i in range(3):
        MA[i, i] *= f()
    if v.kind == "fin":
        s = f()
        MA[1, 2] *= s
        MA[2, 1] *= s
    p["M"] = v.mrb + MA
    cor = {(0, P.IDX["vr"]), (1, P.IDX["ur"]), (2, P.IDX["uv"])} if v.kind == "thr" else set()
    for d in range(3):
        for k in range(P.K):
            if v.mask[d, k] and (d, k) not in cor:
                p["Theta"][d, k] *= f()
    p["kf"] = p["kf"] * np.array([f() for _ in p["kf"]])
    p["kr"] = p["kr"] * np.array([f() for _ in p["kr"]])
    if "Gd" in p:
        p["Gd"] = p["Gd"] * np.array([f() for _ in p["Gd"]])
    p["lag"] = p["lag"] * np.array([f() for _ in p["lag"]])
    return coriolis_consistent(v, p)


def perturb_direction(v, p0, level, rng):
    """Controlled model error of size `level` in a random direction of the identifiable parameterisation (MVE-Q1).

    Every free physical scalar (total effective mass per DOF M_ii, free non-Coriolis Theta entries, actuator gains
    kf/kr or Gd, lags) is multiplied by (1+level)^s_i with Rademacher signs s_i = +-1. The common force scale (all of
    M, Theta and gains multiplied together) leaves every recipe's closed loop unchanged (theory §3), so the mean of
    the M_ii log-factors is removed from all log-factors: the perturbation is orthogonal to the unidentifiable scale.
    Coriolis entries of thr vehicles follow the perturbed M; the fin sway-yaw M off-diagonal takes the geometric mean
    of its two diagonal factors."""
    p = {k: np.array(val, dtype=float, copy=True) for k, val in p0.items()}
    L = np.log1p(level)
    s_m = rng.choice([-1.0, 1.0], 3) * L
    shift = s_m.mean()
    f = lambda: np.exp(rng.choice([-1.0, 1.0]) * L - shift)
    fm = np.exp(s_m - shift)
    M = p["M"].copy()
    for i in range(3):
        M[i, i] *= fm[i]
    M[1, 2] *= np.sqrt(fm[1] * fm[2])
    M[2, 1] = M[1, 2]
    p["M"] = M
    cor = {(0, P.IDX["vr"]), (1, P.IDX["ur"]), (2, P.IDX["uv"]), (0, P.IDX["rr"]), (2, P.IDX["ur"])} \
        if v.kind == "thr" else set()
    for d in range(3):
        for k in range(P.K):
            if v.mask[d, k] and (d, k) not in cor and p["Theta"][d, k] != 0:
                p["Theta"][d, k] *= f()
    p["kf"] = p["kf"] * np.array([f() for _ in p["kf"]])
    p["kr"] = p["kr"] * np.array([f() for _ in p["kr"]])
    if "Gd" in p and p["Gd"] is not None:
        p["Gd"] = p["Gd"] * np.array([f() for _ in p["Gd"]])
    p["lag"] = p["lag"] * np.exp(rng.choice([-1.0, 1.0], len(p["lag"])) * L)   # time constants: no force scale
    return coriolis_consistent(v, p)
