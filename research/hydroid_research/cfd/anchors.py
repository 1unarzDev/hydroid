"""T3 anchors: steady RANS forces -> planar hydrodynamic coefficients, comparisons with F1b / GEN truth / PRIOR,
and a loader that turns docs/experiments/CFD-LEAN/anchors.json into a held-out T3 vehicle card.

Conventions (identical to hydroid_research.planar): FRD body axes, origin at the vehicle CG (the planar card origin), forces on
the right-hand side, ``Theta @ phi(nu)`` = hydrodynamic force + rigid-body Coriolis moved to the right-hand side
(-C_RB(nu) nu = [m v r, -m u r, 0] for x_g = 0). A steady captive RANS case measures the HYDRODYNAMIC force only
(viscous + pressure, which includes the added-mass Munk / Coriolis terms of steady motion), so

    Theta_card_equiv = Theta_hydro + Theta_RB,   Theta_RB = {X:vr: m, Y:ur: -m}.

Loader (does not edit hydroid/truth):

    from hydroid_research.cfd.anchors import t3_vehicle
    vT3 = t3_vehicle("torpedo")                  # planar card with the CFD-anchored hydrodynamic Theta rows
    T = hydroid_research.truth.factory("F1b", vT3)        # F1b effects on top (strip calibrates to the anchored terms)

Mass matrix, actuators and every Theta entry the anchors do not list are kept from the F1/F1b card (added mass is
not measured by steady RANS; T3 pairs these anchors with Capytaine added mass where available).
"""
from __future__ import annotations

import copy
import json
import os

import numpy as np

from hydroid_research import planar as P

HERE = os.path.dirname(os.path.abspath(__file__))
ANCHORS = os.path.normpath(os.path.join(HERE, "..", "..", "docs", "experiments", "CFD-LEAN", "anchors.json"))
FAMILY = {"remus100": "torpedo", "roboboat_cat": "cat", "bluerov2_heavy": "rov"}
ROWS = ("X", "Y", "N")

# fitted bases per family and row (hydrodynamic part only). Chosen from the card structure + what the steady case
# matrix can separate: torpedo cases are at one forward speed, so u-scaled lift terms (uv, ur) are used; the cat and
# the ROV have pure sway / pure yaw at u = 0, so linear v, r and their u-scaled Munk/lift parts separate.
BASES = {
    "torpedo": {"X": ["u|u|"], "Y": ["uv", "v|v|", "ur", "r|r|"], "N": ["uv", "v|v|", "ur", "r|r|"]},
    "cat": {"X": ["u", "u|u|"], "Y": ["v|v|", "uv", "ur", "r|r|"], "N": ["r|r|", "ur", "uv", "v|v|"]},
    "rov": {"X": ["u", "u|u|", "uu"], "Y": ["v", "v|v|", "uv", "ur"], "N": ["r", "r|r|", "uv", "ur"]},
}
# X rows are fitted on the straight-ahead states only (the basis has no even v^2 / r^2 surge terms except rr, and
# the anchors do not claim X_vv / X_vr); Y and N use every state (drift, sway, arm, spin, combined).


def theta_rb(m):
    th = np.zeros((3, P.K))
    th[0, P.IDX["vr"]] = m
    th[1, P.IDX["ur"]] = -m
    return th


def hydro_card(theta, m, nu):
    """Hydrodynamic force of a planar card at states nu (n, 3): Theta phi - Theta_RB phi."""
    ph = P.phi_np(nu)
    return ph @ (np.asarray(theta) - theta_rb(m)).T


def hydro_f1b(v, nu):
    """Steady open-water hydrodynamic force of the F1b truth (card Theta with the strip cross-flow model replacing
    the quadratic cross-flow entries). Thruster / wall / tether / memory effects do not act in a captive case."""
    from hydroid_research.truth import f1b as B
    flags, tp, _ = B.build(v)
    F = hydro_card(tp["Theta"], float(v.mrb[0, 0]), nu)
    if flags["crossflow"]:
        x, k = np.asarray(tp["strip_x"]), float(tp["strip_k"])
        w = nu[:, 1:2] + x[None, :] * nu[:, 2:3]
        f = -k * w * np.abs(w)
        F[:, 1] += f.sum(1)
        F[:, 2] += (x[None, :] * f).sum(1)
    return F


def gen_cards(name):
    from hydroid_research.gen import coeffs, named
    d = named.design(name)
    card = coeffs.vehicle_card(d, perturbed=False)
    out = {}
    for chain in ("truth", "prior"):
        pl = card[chain]["planar"]
        out[chain] = (np.asarray(pl["Theta"]), float(np.asarray(pl["mrb"])[0, 0]))
    return out


def fit(nu, F, sd, fam, ridge=1e-9):
    """Weighted least squares of each row on BASES[fam][row]. sd: (n, 3) force uncertainty (1 sigma).
    Returns {row: {basis: (value, se)}} with se from the weighted normal equations scaled by max(1, chi2/dof)."""
    ph = P.phi_np(nu)
    out = {}
    straight = (np.abs(nu[:, 1]) < 1e-6) & (np.abs(nu[:, 2]) < 1e-9)
    for j, row in enumerate(ROWS):
        bs = BASES[fam][row]
        sel = straight if row == "X" else np.ones(len(nu), bool)
        A = ph[sel][:, [P.IDX[b] for b in bs]]
        w = 1.0 / np.maximum(sd[sel, j], 1e-9)
        Aw, yw = A * w[:, None], F[sel, j] * w
        G = Aw.T @ Aw + ridge * np.eye(len(bs))
        c = np.linalg.solve(G, Aw.T @ yw)
        res = yw - Aw @ c
        dof = max(1, len(yw) - len(bs))
        s2 = max(1.0, float(res @ res) / dof)
        cov = np.linalg.inv(G) * s2
        out[row] = {b: (float(c[i]), float(np.sqrt(max(cov[i, i], 0.0)))) for i, b in enumerate(bs)}
        out[row]["_rms_rel"] = float(np.sqrt(np.mean((F[sel, j] - A @ c) ** 2)) / (np.sqrt(np.mean(F[sel, j] ** 2)) + 1e-12))
    return out


def card_value(theta, m, row, basis):
    """Hydrodynamic coefficient of a card entry (rigid-body Coriolis removed)."""
    j = ROWS.index(row)
    return float((np.asarray(theta) - theta_rb(m))[j, P.IDX[basis]])


def t3_vehicle(family, path=ANCHORS):
    """F1/F1b planar card of ``family`` with the anchored hydrodynamic Theta entries (held-out T3 override)."""
    A = json.load(open(path))
    ent = next(e for e in A["vehicles"].values() if e["family"] == family)
    v = P.FAMILIES[family]()
    v = copy.deepcopy(v)
    th = np.array(v.params["Theta"], float, copy=True)
    m = float(v.mrb[0, 0])
    rb = theta_rb(m)
    for row, terms in ent["theta_hydro"].items():
        j = ROWS.index(row)
        for b in ent["replace_bases"][row]:                 # drop the card's hydrodynamic part of the replaced rows
            th[j, P.IDX[b]] = rb[j, P.IDX[b]]
        for b, val in terms.items():
            th[j, P.IDX[b]] = rb[j, P.IDX[b]] + val["value"]
    v.params["Theta"] = th
    v.name = v.name + "_T3"
    v.notes = (v.notes or "") + "; T3 CFD-LEAN anchored hydrodynamic Theta (held-out, never for training)"
    return v
