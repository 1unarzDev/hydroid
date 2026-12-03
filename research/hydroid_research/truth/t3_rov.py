"""T3 ROV truth (P3-T3): CFD-anchored BlueROV2 hydrodynamics inside the F1b structure.

    from hydroid_research.truth import t3_rov
    v = t3_rov.draw("rov", np.random.default_rng([seed, 1, 13]))     # per-seed T3 vehicle card
    T = hydroid_research.truth.factory("F1b", v, crossflow=0)                  # = cell keys source=SOURCE, truth=TRUTH

Construction of one seed (rng = default_rng([seed, FAM_ID["rov"]=1, 13]), the same stream as the F1b cells):
1. Non-hydrodynamic unit-to-unit variation (added-mass diagonal, thruster gains kf/kr, actuator lag) is drawn exactly
   as on F1b: ``genprior.draw_truth("rov", rng)`` (steady RANS does not measure these). Its Theta draw is DISCARDED.
2. Hydrodynamic Theta starts from the GEN-V1 truth-chain nominal (``genprior.truth_base("rov")``, no per-seed Theta
   perturbation), Coriolis entries shifted to the drawn mass matrix (``genprior.shift_coriolis``).
3. Every anchored entry (CFD-LEAN anchors.json, rows X/Y/N, the row's ``replace_bases``) is replaced by
   Theta_RB + c, with the hydrodynamic coefficient drawn from the CFD uncertainty
       c = (mu + sd * z) * (1 + MF_row * w),  z ~ U(-1, 1) (independent per coefficient: uniform over the +-1 sigma
                                               fit/mesh band of anchors.json),
                                               w ~ U(-1, 1), ONE per row (model-form band, 30 % for the ROV: a
                                               systematic error of the RANS force in that row scales all its terms)
   Replaced bases without an anchor value (Y r, Y |v|r, N v, N |r|v) are set to their rigid-body value (zero
   hydrodynamic part), as hydroid_research.cfd.anchors.t3_vehicle does.
4. Dissipativity guard (as genprior.draw_truth): diagonal damping entries X u, X u|u|, Y v, Y v|v|, N r, N r|r| > 0
   are clamped to 0 (the anchors X u = 0.04 +- 0.33, Y v|v| = +5 +- 17, N r = -0.01 +- 0.25 straddle zero). The +-1 sigma
   band keeps N r|r| in [-2.9, -0.48] (a N(0,1) draw clipped at 2 sigma could reach N r|r| >= 0 with N r = 0, i.e. no
   yaw damping and runaway spins, which no physical frame ROV has).
5. The truth object is the F1b tier with knob crossflow=0 (TRUTH). Reason: on the F1b ROV the strip cross-flow effect
   was never active (the guard clamps the GEN N_r|r| = +0.07 to 0, so the strip calibration has no positive yaw
   quadratic; verified 0/60 seeds 0-19, 100-119, 200-219), so the F1b ROV effect set is {advance, xflow, jet, coanda,
   wall, memory, tether}. crossflow=0 keeps exactly that set; letting the strip calibrate to the CFD terms instead
   (Y v|v| ~ 0) would add a 2-15 m effective strip and change the structure, not only the hydrodynamics.
Everything the identifier sees (prior card, library, H_R, frozen recipe hyperparameters) is unchanged: the prior is
the GEN prior chain, independent of the CFD chain.
"""
from __future__ import annotations

import json
import os

import numpy as np

from .. import planar as P

HERE = os.path.dirname(os.path.abspath(__file__))
ANCHORS = os.path.join(HERE, "t3_rov_anchors.json")
ROWS = ("X", "Y", "N")
SOURCE = "factory:hydroid_research.truth.t3_rov:draw"
TRUTH = "F1b:crossflow=0"
GUARD = ((0, "u"), (0, "u|u|"), (1, "v"), (1, "v|v|"), (2, "r"), (2, "r|r|"))


def anchors():
    with open(ANCHORS) as f:
        return json.load(f)


def theta_rb(m):
    th = np.zeros((3, P.K))
    th[0, P.IDX["vr"]] = m
    th[1, P.IDX["ur"]] = -m
    return th


def _assemble(v_draw, coeffs):
    """Vehicle card: v_draw's M / thrusters / lag; GEN-nominal Theta (Coriolis shifted to v_draw's M) with the anchored
    rows replaced by Theta_RB + coeffs[(row, basis)]; dissipativity guard."""
    from ..design import genprior as G
    A = anchors()
    base = G.truth_base("rov")
    M_new = np.asarray(v_draw.params["M"], float)
    th = G.shift_coriolis(np.asarray(base.params["Theta"], float), np.asarray(base.params["M"], float), M_new)
    rb = theta_rb(float(np.asarray(v_draw.mrb)[0, 0]))
    for row in ROWS:
        j = ROWS.index(row)
        for b in A["replace_bases"][row]:
            th[j, P.IDX[b]] = rb[j, P.IDX[b]]
        for b in A["theta_hydro"][row]:
            th[j, P.IDX[b]] = rb[j, P.IDX[b]] + coeffs[(row, b)]
    guard = []
    for d, b in GUARD:
        k = P.IDX[b]
        if th[d, k] > 0:
            guard.append((d, b, float(th[d, k])))
            th[d, k] = 0.0
    v = v_draw
    v.params = dict(v.params)
    v.params["Theta"] = th
    v.name = "rov"                     # family key of the F1b geometry / tasks (kept as in the F1b cells)
    v.notes = (getattr(v, "notes", "") or "").split(" dissipativity_guard=")[0] + \
        "; T3 CFD-LEAN anchored hydrodynamics (held out)" + (f" t3_guard={guard}" if guard else "")
    v.guard = guard
    v.t3_coeffs = {f"{r}:{b}": float(c) for (r, b), c in coeffs.items()}
    return v


def draw(cls, rng):
    """Per-seed T3 ROV vehicle (module docstring). Signature of run.Cell's factory source: (cls, rng)."""
    if cls != "rov":
        raise ValueError("T3 truth implemented for the ROV only (the only confirmatory TTR family)")
    from ..design import genprior as G
    v = G.draw_truth("rov", rng)                       # step 1 (its Theta is replaced below)
    A = anchors()
    coeffs = {}
    for row in ROWS:
        mf = float(A["model_form_rel"][row])
        w = rng.uniform(-1.0, 1.0)
        for b, e in A["theta_hydro"][row].items():
            z = float(rng.uniform(-1.0, 1.0))
            coeffs[(row, b)] = (e["value"] + e["sd"] * z) * (1.0 + mf * w)
    return _assemble(v, coeffs)


def nominal(cls="rov"):
    """T3 vehicle at the anchor means on the GEN nominal vehicle (no unit-to-unit draw)."""
    from ..design import genprior as G
    v = G.truth_base(cls)
    A = anchors()
    coeffs = {(row, b): e["value"] for row in ROWS for b, e in A["theta_hydro"][row].items()}
    return _assemble(v, coeffs)
