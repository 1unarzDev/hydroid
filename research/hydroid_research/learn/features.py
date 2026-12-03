"""Fixed-length morphology descriptor from what a user can supply: geometry envelope, weighed mass and displacement,
thruster poses/types/datasheet facts and configured limits, fins, hull form, sensors. These are the PRIOR chain's
inputs. Never read: thruster health (truth-only), any truth-chain coefficient, the family label (only the coarse
geometry type a user would state: open frame / body of revolution / hull).

    x, names = descriptor(design, prior_vehicle)
    z, znames = prior_features(prior_mean_targets)       # physics-prior predictions (hybrid arm inputs)
"""
from __future__ import annotations

import numpy as np

from hydroid_research.gen import prior as PRI
from hydroid_research.gen.geom import gtype
from hydroid_research.gen.grammar import CATALOG

G = 9.81
GTYPES = ("parts", "rev", "hull")


def _lg(x, floor=1e-6):
    return float(np.log(max(float(x), floor)))


def _datasheet_thrust(d):
    """Momentum-theory rated thrust per thruster from datasheet power, configured limit (no health): the prior
    chain's own thrust input. Returns fmax (n,)."""
    fmax, fmin, tc = PRI._momentum_thrust(d, CATALOG)
    return fmax, fmin, tc


def descriptor(d, pv):
    """d: hydroid_research.gen.geom.Design; pv: the PRIOR-chain planar Vehicle (only its allocation geometry B is used,
    which is a function of thruster poses and the weighed CG). Returns (x (F,), names)."""
    f = {}
    gt = gtype(d)
    for g in GTYPES:
        f[f"gt_{g}"] = float(gt == g)
    m, V = PRI._weighed(d)
    lo = np.min([np.asarray(p.pos) - p.extents() / 2 for p in d.prims], 0)
    hi = np.max([np.asarray(p.pos) + p.extents() / 2 for p in d.prims], 0)
    L = float(hi[0] - lo[0])
    env = PRI._envelope(d)
    if not np.all(np.isfinite(env)) or np.any(env <= 0):     # no prim flagged wet (some revolution bodies)
        env = hi - lo
    Lx, Ly, Lz = (float(e) for e in env)
    f.update(log_m=_lg(m), log_V=_lg(V), log_Lx=_lg(Lx), log_Ly=_lg(Ly), log_Lz=_lg(Lz), log_L=_lg(L),
             ar_y=_lg(Ly / Lx), ar_z=_lg(Lz / Lx), log_fill=_lg(V / (Lx * Ly * Lz)),
             log_rel_density=_lg(m / (d.rho * V)), log_nprims=_lg(len(d.prims)), log_voltage=_lg(d.voltage))
    cg = sum(p.mass * np.asarray(p.pos, float) for p in d.prims) / m
    cb = sum(p.disp * np.asarray(p.pos, float) for p in d.prims) / V
    f["bg_z"] = float((cg[2] - cb[2]) / L)
    f["cg_x"] = float(cg[0] / L)
    # thrusters (datasheet + poses; health NOT read)
    fmax, fmin, tc = _datasheet_thrust(d)
    n_thr = len(d.thrusters)
    f["n_thr"] = float(n_thr)
    f["log_TW"] = _lg(fmax.sum() / (m * G), 1e-4) if n_thr else np.log(1e-4)
    f["thr_tau"] = float(np.mean(tc)) if n_thr else 0.0
    f["thr_logD"] = float(np.mean([np.log(t.prop_d or CATALOG[t.model]["D"]) for t in d.thrusters])) if n_thr else 0.0
    f["thr_limit"] = float(np.mean([t.limit for t in d.thrusters])) if n_thr else 0.0
    f["thr_rev"] = float(np.mean([CATALOG[t.model]["rev_ratio_sheet"] for t in d.thrusters])) if n_thr else 0.0
    if pv.kind == "thr":
        from hydroid_research.gen import geom
        T6 = geom.allocation6(d.thrusters, cg)
        B3, keep = geom.planar_alloc(T6)
        fk = fmax[keep]
        auth = np.abs(B3) @ fk
        f["n_thr_planar"] = float(B3.shape[1])
    else:
        auth = np.array([fmax[0] if n_thr else 0.0, 0.0, 0.0])
        f["n_thr_planar"] = float(min(n_thr, 1))
    f["log_auth_u"] = _lg(auth[0] / m, 1e-4)
    f["log_auth_v"] = _lg(auth[1] / m, 1e-4)
    f["log_auth_r"] = _lg(auth[2] / (m * L * L), 1e-4)
    # fins
    fins = list(d.fins)
    f["n_fins"] = float(len(fins))
    area = sum(fi.span * fi.chord for fi in fins)
    f["log_fin_area"] = _lg(area / (L * L), 1e-5)
    f["fin_AR"] = float(np.mean([fi.span / fi.chord for fi in fins])) if fins else 0.0
    f["fin_movable"] = float(np.mean([fi.movable for fi in fins])) if fins else 0.0
    f["fin_x"] = float(np.mean([fi.pos[0] for fi in fins]) / L) if fins else 0.0
    # hull form
    if gt == "rev":
        h = d.hull
        f["rev_logLD"] = _lg((h["a"] + h["b"] + h["c"]) / h["d"])
    else:
        f["rev_logLD"] = 0.0
    if gt == "hull":
        hs = d.hull["hulls"]
        Lh = max(x["L"] for x in hs)
        span = max(abs(x["y"]) + x["B"] / 2 for x in hs) * 2
        f["n_hulls"] = float(len(hs))
        f["hull_logLB"] = float(np.mean([np.log(x["L"] / x["B"]) for x in hs]))
        f["hull_logBT"] = float(np.mean([np.log(x["B"] / x["T"]) for x in hs]))
        f["hull_CB"] = float(V / sum(x["L"] * x["B"] * x["T"] for x in hs))
        f["hull_logspan"] = _lg(span / Lh)
        f["log_Fn_rated"] = 0.0
    else:
        f.update(n_hulls=0.0, hull_logLB=0.0, hull_logBT=0.0, hull_CB=0.0, hull_logspan=0.0, log_Fn_rated=0.0)
    # sensors (user-supplied; included for completeness)
    types = [s["type"] for s in d.sensors]
    f["n_sensors"] = float(len(types))
    f["has_dvl"] = float("dvl" in types)
    f["imu_tactical"] = float("imu_tactical" in types)
    names = list(f)
    return np.array([f[k] for k in names], float), names


def prior_features(mu_prior, names_targets):
    """Physics-prior predicted targets as hybrid-arm inputs; NaN (target not applicable) -> 0 plus a flag."""
    mu = np.asarray(mu_prior, float)
    z = np.where(np.isfinite(mu), mu, 0.0)
    return z, [f"prior_{n}" for n in names_targets]
