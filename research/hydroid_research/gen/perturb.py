"""Truth-only perturbation layer (GEN-V0b): per-vehicle multiplicative factors on added mass, linear and quadratic
damping and lift, anchored to the documented spread of published coefficient sets. The prior chain never sees them.

    f = factors(design)                  # deterministic from (family, seed); dict of arrays
    raw_t = apply(raw_truth, f)          # new truth raw dict (Ma, Dl, Dq, lift, Gd scaled); planar rows scaled later

log f = mu + sigma (sqrt(rho) z_vehicle + sqrt(1 - rho) z_coef), rho = 0.5: one shared "how draggy is this build"
draw per vehicle plus independent per-coefficient draws.

Anchors (sigma chosen so +/- 2 sigma spans the cited disagreement; mu documents a deliberate shift):
  * Added mass, open frames: BlueROV2 Heavy von Benzon 2022 vs Wu 2018 differ by up to ~1.8x translational
    (Y_vdot 7.12 vs 12.7), ~1.6-1.9x rotational -> sigma_t = ln 2 / 2 = 0.35, sigma_r = 0.45.
    Hull-type bodies (potential flow is good): sigma_t = 0.15 (torpedo), 0.25 (ASV).
  * Quadratic damping, open frames: the two BlueROV2 sets differ by up to ~8x (X_uu 141 vs 18.2, Y_vv 217 vs 21.7)
    -> sigma = ln 8 / 4 = 0.52. Rotational: both published sets sit ~5x above the component build-up -> mu = ln 2
    (half the gap, to avoid tuning to one vehicle), sigma = 0.6.
  * Quadratic damping, hulls: sigma = 0.3 (torpedo), 0.35 (ASV surge/sway); ASV yaw: Fossen-style N_|r|r = 10 N_r
    (Otter) is ~4x a cross-flow integral -> mu = ln 1.5, sigma = 0.7.
  * Linear damping: published linear terms (von Benzon X_u 13.7, Wu 4.03; Otter X_u from top speed) are 3-10x the
    laminar/low-Re estimate -> mu = ln 3, sigma = 0.6 (ROV), 0.8 (ASV), 0.6 (torpedo).
  * Lift and fin effectiveness (Y_uv, N_uv, Y_ur, N_ur, rudder): REMUS fin/lift terms differ 1.4-2.9x between
    Prestero's semi-empirical set and lifting-surface estimates -> sigma = 0.25 (torpedo), 0.3 (ASV).
With l2=True (BEM added mass) the added-mass sigmas are halved.
Because the BlueROV2 and Otter sets anchor these widths, those two vehicles are no longer independent support tests;
REMUS 100, CyberShip II and the owner's catamaran are.
"""
from __future__ import annotations

import numpy as np

RHO_CORR = 0.5
SPEC = {
    "rov": dict(ma=(0.0, 0.35, 0.45), dq=(0.0, 0.52), dq_rot=(np.log(2.0), 0.6), dl=(np.log(3.0), 0.6), lift=(0.0, 0.3)),
    "torpedo": dict(ma=(0.0, 0.15, 0.25), dq=(0.0, 0.30), dq_rot=(0.0, 0.30), dl=(np.log(3.0), 0.6), lift=(0.0, 0.25)),
    "mono": dict(ma=(0.0, 0.25, 0.35), dq=(0.0, 0.35), dq_rot=(np.log(1.5), 0.7), dl=(np.log(3.0), 0.8), lift=(0.0, 0.3)),
    "multi": dict(ma=(0.0, 0.25, 0.35), dq=(0.0, 0.35), dq_rot=(np.log(1.5), 0.7), dl=(np.log(3.0), 0.8), lift=(0.0, 0.3)),
}
LIFT_KEYS = [(1, "uv"), (1, "ur"), (2, "uv"), (2, "ur")]


def factors(d, enabled=True, l2=False):
    if not enabled:
        return dict(ma=np.ones(6), dl=np.ones(6), dq=np.ones(6), lift=np.ones(4), gd=1.0, z_vehicle=0.0)
    from hydroid_research.gen.grammar import FAMILY_CODE
    rng = np.random.default_rng([FAMILY_CODE[d.family], int(d.seed), 77])
    from hydroid_research.gen.geom import gtype
    sp = SPEC.get(d.family, SPEC[{"parts": "rov", "rev": "torpedo", "hull": "mono"}[gtype(d)]])
    zv = rng.standard_normal()
    z = lambda n: np.sqrt(RHO_CORR) * zv + np.sqrt(1 - RHO_CORR) * rng.standard_normal(n)
    mu_ma, s_t, s_r = sp["ma"]
    if l2:        # BEM added mass: potential-flow spread only (mesh/BEM error ~5 %, viscous/porosity effects)
        s_t, s_r = 0.5 * s_t, 0.5 * s_r
    ma = np.exp(mu_ma + np.r_[s_t * z(3), s_r * z(3)])
    dq = np.exp(np.r_[sp["dq"][0] + sp["dq"][1] * z(3), sp["dq_rot"][0] + sp["dq_rot"][1] * z(3)])
    dl = np.exp(sp["dl"][0] + sp["dl"][1] * z(6))
    lift = np.exp(sp["lift"][0] + sp["lift"][1] * z(4))
    gd = float(np.exp(sp["lift"][1] * z(1)[0]))
    return dict(ma=ma, dl=dl, dq=dq, lift=lift, gd=gd, z_vehicle=float(zv))


def apply(raw, f):
    out = dict(raw)
    s = np.sqrt(f["ma"])
    out["Ma"] = (s[:, None] * np.asarray(raw["Ma"]) * s[None, :])        # congruence keeps symmetry and PSD
    out["Dl"] = np.asarray(raw["Dl"]) * f["dl"]
    out["Dq"] = np.asarray(raw["Dq"]) * f["dq"]
    out["lift"] = {k: v * f["lift"][LIFT_KEYS.index(k)] for k, v in (raw.get("lift") or {}).items()}
    if raw.get("Gd") is not None:
        out["Gd"] = np.asarray(raw["Gd"]) * f["gd"]
    out["perturb"] = f
    return out


# --------------------------------------------------------------------------------------------------------------- #
# P2b stress layer: truth-only damping shifts (the prior chain never sees them)
# --------------------------------------------------------------------------------------------------------------- #
DOF_KEYS = {"surge": 0, "sway": 1, "heave": 2, "roll": 3, "pitch": 4, "yaw": 5}
# sampled default, anchored to the recurring deficits seen in GEN-V0b/L2: yaw damping 3-10x low (REMUS printed
# N_r|r|, owner catamaran), surge 3-5x low against Fossen-style Otter / top-speed-calibrated sets
SAMPLED_DEFAULT = {"surge": (1.0, 5.0), "yaw": (1.0, 10.0)}


def shift_factors(d, damping_shift):
    """6-vector of multipliers on truth damping (linear and quadratic) of each DOF.
    damping_shift: None | {"yaw": 3, "surge": 3, ...} (fixed) | {"yaw": (lo, hi), ...} (log-uniform per vehicle,
    deterministic from (family, seed)) | "sample" (SAMPLED_DEFAULT)."""
    s = np.ones(6)
    if damping_shift is None:
        return s
    spec = SAMPLED_DEFAULT if damping_shift == "sample" else damping_shift
    from hydroid_research.gen.grammar import FAMILY_CODE
    rng = np.random.default_rng([FAMILY_CODE[d.family], int(d.seed), 91])
    for k, v in sorted(spec.items()):
        if isinstance(v, (tuple, list)):
            v = float(np.exp(rng.uniform(np.log(v[0]), np.log(v[1]))))
        s[DOF_KEYS[k]] *= float(v)
    return s


def with_shift(f, shift):
    out = dict(f)
    out["dl"] = np.asarray(f["dl"]) * shift
    out["dq"] = np.asarray(f["dq"]) * shift
    out["shift"] = shift
    return out


PLANAR_ROWS = {"surge": 0, "sway": 1, "yaw": 2}
PLANAR_DAMP_BASES = ["u", "v", "r", "u|u|", "v|v|", "r|r|", "|v|r", "|r|v"]


def shift_vehicle(v, damping_shift, seed=0):
    """Copy of a hydroid_research.planar.Vehicle with truth damping columns of each planar force row multiplied (lift and
    Coriolis entries untouched). For named/handwritten vehicles used by the Q1/Q2 runners. Sampled specs use
    ``seed``."""
    import copy
    from hydroid_research.planar import IDX
    spec = SAMPLED_DEFAULT if damping_shift == "sample" else damping_shift
    rng = np.random.default_rng([99, int(seed)])
    out = copy.deepcopy(v)
    th = np.array(out.params["Theta"], float)
    cols = [IDX[b] for b in PLANAR_DAMP_BASES]
    applied = {}
    for k, val in sorted(spec.items()):
        if k not in PLANAR_ROWS:
            continue
        if isinstance(val, (tuple, list)):
            val = float(np.exp(rng.uniform(np.log(val[0]), np.log(val[1]))))
        th[PLANAR_ROWS[k], cols] *= float(val)
        applied[k] = float(val)
    out.params = dict(out.params, Theta=th)
    out.notes = (out.notes + f" | damping_shift={applied}").strip(" |")
    return out

