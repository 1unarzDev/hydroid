"""Scale-free identifiable targets (EST-QUAL: k/M, D/M are what data identify; M by the bollard/weighed anchor).

Per mode d in (u surge, v sway, r yaw), on the planar export (truth chain = hydroid_research.gen truth L0L1+P):
  am_d : log(M_dd / m) for u, v and log(M_66 / (m L^2)) for r   (added-mass/inertia ratio; m weighed, L envelope)
  dl_d : log(max(D_lin,d / M_dd, 0) + FLOOR)                     (linear damping rate, 1/s; thr vehicles only: the
                                                                  fin identifier class has no linear damping)
  dq_d : log(max(D_quad,d / M_dd, 0) + FLOOR)                    (quadratic damping, 1/m or 1/rad)
  k_d  : log(authority_d / M_dd), authority_d = sum_i |B_di| (kf_i + kr_i)/2 (thr); fin: prop kf (u), |Gd_v|, |Gd_r|
         (rudder force per u|u| delta). NaN when the mode has no actuation.
FLOOR = 0.01 makes near-zero truth damping (mono surge linear = 0; ROV yaw quadratic sometimes < 0 in the truth's
least-squares projection, which trades it against the linear term) finite; such coefficients are below what a pool
session resolves, so the floor does not change any identifiability statement.

The physics PRIOR chain's predictive for the same targets is Monte Carlo over its stated log-normal group sd
(hydroid_research.gen.prior SIGMA/SIGMA_FAMILY), summarised as a Gaussian (mean, sd) in target space.
"""
from __future__ import annotations

import numpy as np

from hydroid_research.gen import prior as PRI
from hydroid_research.gen.grammar import CATALOG
from hydroid_research.planar import IDX

MODES = ("u", "v", "r")
KINDS = ("am", "dl", "dq", "k")
NAMES = [f"{k}_{m}" for k in KINDS for m in MODES]
T = len(NAMES)
FLOOR = 0.01
LIN = (IDX["u"], IDX["v"], IDX["r"])
QUAD = (IDX["u|u|"], IDX["v|v|"], IDX["r|r|"])
KFLOOR = 1e-6


def _authority(v):
    p = v.params
    if v.kind == "thr":
        k = 0.5 * (np.asarray(p["kf"], float) + np.asarray(p["kr"], float))
        return np.abs(np.asarray(p["B"], float)) @ k
    Gd = np.asarray(p["Gd"], float)
    return np.array([0.5 * (p["kf"][0] + p["kr"][0]), abs(Gd[1]), abs(Gd[2])])


def raw_values(v, m, L, M=None, lin=None, quad=None, auth=None):
    """Untransformed scale-free quantities -> transformed target vector (T,), NaN where not applicable."""
    M = np.diag(np.asarray(v.params["M"], float)) if M is None else M
    th = np.asarray(v.params["Theta"], float)
    lin = np.array([-th[d, LIN[d]] for d in range(3)]) if lin is None else lin
    quad = np.array([-th[d, QUAD[d]] for d in range(3)]) if quad is None else quad
    auth = _authority(v) if auth is None else auth
    y = np.full(T, np.nan)
    norm = np.array([m, m, m * L * L])
    y[0:3] = np.log(M / norm)
    if v.kind == "thr":
        y[3:6] = np.log(np.maximum(lin / M, 0.0) + FLOOR)
    y[6:9] = np.log(np.maximum(quad / M, 0.0) + FLOOR)
    g = auth / M
    y[9:12] = np.where(g > KFLOOR, np.log(np.maximum(g, KFLOOR)), np.nan)
    return y


def truth_targets(it):
    v = it["vehicle"]
    m = float(v.mrb[0, 0])
    return raw_values(v, m, float(it["meta"]["length"]))


def prior_predictive(it, design, n=4000, seed=0):
    """Physics prior (PRIOR chain + its stated sd) -> (mean (T,), sd (T,)) in target space, plus the point value."""
    pv = it["prior_vehicle"]
    sig = PRI.coefficients(design, CATALOG)["sigma"]
    m = float(pv.mrb[0, 0])
    L = float(it["meta"]["length"])
    M0 = np.diag(np.asarray(pv.params["M"], float))
    mrb = np.diag(np.asarray(pv.mrb, float))
    A0 = M0 - mrb
    th = np.asarray(pv.params["Theta"], float)
    lin0 = np.array([-th[d, LIN[d]] for d in range(3)])
    quad0 = np.array([-th[d, QUAD[d]] for d in range(3)])
    auth0 = _authority(pv)
    point = raw_values(pv, m, L)
    rng = np.random.default_rng([int(it["meta"]["seed"]), 77, seed])
    z = lambda *s: rng.standard_normal(s)
    sMa = np.array([sig["Ma_t"], sig["Ma_t"], sig["Ma_r"]])
    I_s = mrb[2] * np.exp(sig["I"] * z(n))
    A_s = A0[None, :] * np.exp(sMa[None, :] * z(n, 3))
    Mrb_s = np.tile(mrb, (n, 1))
    Mrb_s[:, 2] = I_s
    M_s = Mrb_s + A_s
    lin_s = lin0[None, :] * np.exp(sig["Dl"] * z(n, 3))
    quad_s = quad0[None, :] * np.exp(sig["Dq"] * z(n, 3))
    if pv.kind == "thr":
        auth_s = auth0[None, :] * np.exp(sig["thrust"] * z(n))[:, None]
    else:
        auth_s = np.stack([auth0[0] * np.exp(sig["thrust"] * z(n)), auth0[1] * np.exp(sig["lift"] * z(n)),
                           auth0[2] * np.exp(sig["lift"] * z(n))], 1)
    Y = np.stack([raw_values(pv, m, L, M=M_s[i], lin=lin_s[i], quad=quad_s[i], auth=auth_s[i]) for i in range(n)])
    with np.errstate(all="ignore"):
        mu = np.nanmean(Y, 0)
        sd = np.nanstd(Y, 0)
    mu[~np.isfinite(point)] = np.nan
    sd[~np.isfinite(point)] = np.nan
    return mu, np.maximum(sd, 1e-3), point


def mode_of(name):
    return name.split("_")[1]


def kind_of(name):
    return name.split("_")[0]
