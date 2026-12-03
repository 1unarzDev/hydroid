"""GENX-CFD (GEN-X stage G4): T3 RANS anchors for generator-drawn shapes (hydroid_research.gen.grammar), same pipeline as
CFD-LEAN (hydroid_research.cfd.cases / runner / report).

Bodies (pre-registered in docs/experiments/GENX-CFD/analysis_plan.json; first eligible seed of the stated range):
  gen_mono_11002     monohull ASV, double-body (free surface replaced by a symmetry plane: no wave making, valid at
                     low Froude number only); case matrix = the CFD-LEAN catamaran matrix with surge on a Fn ladder
  gen_torpedo_11001  generator torpedo (L/D 11.2, cruciform), REMUS case matrix
  gen_sphere_20000   held-out family (first G5 seed); ROV case matrix; anchors only, never fitted against / evaluated

    T, info = geometry(name);  conds = matrix(name);  Fn(name, U)
"""
from __future__ import annotations

import math

from . import geometry as G

GRAV = 9.81

# basis = hydroid_research.cfd.anchors.BASES key used for the fit (same structure as the CFD-LEAN vehicle it mirrors)
GEN = {
    "gen_mono_11002": dict(family="mono", seed=11002, basis="cat", kind_hint="hull", surf_level=2, feat_level=3,
                           N0=24.0, heldout=False),
    "gen_torpedo_11001": dict(family="torpedo", seed=11001, basis="torpedo", kind_hint="hull", surf_level=3,
                              feat_level=4, N0=24.0, U_nom=1.0, heldout=False),
    "gen_sphere_20000": dict(family="sphere", seed=20000, basis="rov", kind_hint="frame", surf_level=2, feat_level=3,
                             N0=24.0, U_nom=0.5, heldout=True),
}
MONO_FN_NOM = 0.15                         # manoeuvring cases at Fn 0.15; surge ladder Fn 0.05..0.30
MONO_FN_SURGE = (0.05, 0.10, 0.15, 0.20, 0.30)
FN_VALID = 0.20                            # double-body validity bound used for the X fit (pre-registered)


def design(name):
    from hydroid_research.gen import grammar
    g = GEN[name]
    return grammar.generate(g["family"], g["seed"])


def geometry(name):
    return G.from_design(design(name), name)


def L_ref(name):
    return float(geometry(name)[1]["L_ref"])


def u_nom(name):
    g = GEN[name]
    if g["family"] == "mono":
        return MONO_FN_NOM * math.sqrt(GRAV * L_ref(name))
    return g["U_nom"]


def Fn(name, U):
    return float(U / math.sqrt(GRAV * L_ref(name)))


def bodies():
    out = {}
    for n, g in GEN.items():
        d = design(n)
        out[n] = dict(U_nom=u_nom(n), nu=1.0e-6, rho=float(d.rho), N0=g["N0"], surf_level=g["surf_level"],
                      feat_level=g["feat_level"], kind_hint=g["kind_hint"])
    return out


def matrix(name):
    from .cases import _arm, _drift, _spin
    g = GEN[name]
    L = L_ref(name)
    U = u_nom(name)
    if g["family"] == "mono":            # CFD-LEAN roboboat_cat matrix, speeds scaled by U_nom (cat: 0.6 m/s)
        sq = math.sqrt(GRAV * L)
        return ([dict(_drift(f * sq, 0.0), tag="surge") for f in MONO_FN_SURGE] +
                [dict(_drift(U, b), tag="drift") for b in (4, 8, 12, 20, 30)] +
                [dict(_drift(k * U, 90.0), tag="sway") for k in (0.25, 0.5)] +
                [dict(_arm(U, rp, L), tag="arm") for rp in (0.1, 0.2, 0.3, 0.5)] +
                [dict(_spin(r), tag="spin") for r in (0.25, 0.5)] +
                [dict(_arm(U, rp, L, b), tag="combined") for b, rp in ((8, 0.2), (8, -0.2), (20, 0.3))])
    if g["family"] == "torpedo":         # CFD-LEAN remus100 matrix
        return ([dict(_drift(k * U, 0.0), tag="surge") for k in (0.5, 1.0, 2.0)] +
                [dict(_drift(U, b), tag="drift") for b in (2, 4, 8, 12, 16, 20)] +
                [dict(_arm(U, rp, L), tag="arm") for rp in (0.1, 0.2, 0.3, 0.4, 0.5)] +
                [dict(_arm(U, rp, L, b), tag="combined") for b, rp in ((4, 0.2), (4, -0.2), (8, 0.3), (8, -0.3))])
    if g["family"] == "sphere":          # CFD-LEAN bluerov2_heavy matrix
        return ([dict(_drift(k * U, 0.0), tag="surge") for k in (0.5, 1.0, 2.0)] +
                [dict(_drift(k * U, 180.0), tag="surge_rev") for k in (0.5, 1.0, 2.0)] +
                [dict(_drift(k * U, 90.0), tag="sway") for k in (0.5, 1.0)] +
                [dict(_drift(U, b), tag="oblique") for b in (15, 30, 45, 60)] +
                [dict(_spin(r), tag="spin") for r in (0.25, 0.5, 1.0)] +
                [dict(_spin(0.5, u=U), tag="combined"), dict(_spin(0.5, v=0.5 * U), tag="combined")])
    raise KeyError(name)


# mesh-sensitivity conditions (coarse + fine), as CFD-LEAN: one straight-line drift/oblique + one rotating case
MESH_IDX = {"gen_mono_11002": (6, 14), "gen_torpedo_11001": (5, 11), "gen_sphere_20000": (9, 13)}
