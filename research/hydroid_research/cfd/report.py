"""Collect RANS results -> validation table (SUBOFF vs DTRC), mesh uncertainty (3-mesh GCI), anchors.json and the
comparison with F1b / GEN truth / PRIOR chains.

    python -m hydroid_research.cfd.report --results DIR [DIR ...] --out docs/experiments/CFD-LEAN
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os

import numpy as np

from . import anchors as A

R_GRID = 2 ** 0.5
# DTRC (Roddy 1990) bare hull, as tabulated by Zheku et al. 2023 JMSE 11:2325 Table 6; Y' = Y/(0.5 rho L^2 V^2),
# N' = N/(0.5 rho L^3 V^2), L = 4.261 m (LPP), V = 3.34 m/s. Magnitudes (sign convention of the source).
DTRC_BH = {4: (4.49e-4, 9.96e-4), 6: (8.86e-4, 13.85e-4), 18: (73.55e-4, 29.86e-4)}
# Liu & Huang (1998) DTRC towing-tank bare-hull resistance (as tabulated by Mushtaque et al. 2025 JEAS 72:151)
EFD_DRAG = {3.05: 87.4}
# expected RANS model-form error (relative, not in sd): hulls from the SUBOFF validation on the medium mesh (drag 4 %,
# Y 1-12 %, N 1-10 % up to 18 deg; pool Re is lower and fully turbulent SST is assumed -> widened to 5-20 %);
# open frame: cfd_plan.txt 15-30 % (no frame validation case).
MODEL_FORM = {"torpedo": dict(X=0.10, Y=0.15, N=0.10, basis="SUBOFF validation, widened for pool Re"),
              "cat": dict(X=0.20, Y=0.15, N=0.15, basis="SUBOFF validation + double-body (Fn 0.18) + no appendages"),
              "rov": dict(X=0.30, Y=0.30, N=0.30, basis="cfd_plan.txt open-frame band 15-30 %; no validation case")}


def load(dirs):
    out = []
    for d in dirs:
        for p in glob.glob(os.path.join(d, "**", "result*.json"), recursive=True):
            try:
                r = json.load(open(p))
            except Exception:
                continue
            if "forces" in r:
                out.append(r)
    seen = {}
    for r in out:                                     # one result per case id (latest wins)
        seen[r["id"]] = r
    return list(seen.values())


def gci(f1, f2, f3, r=R_GRID):
    """f1 fine, f2 medium, f3 coarse. Returns dict p, f_ext, U_medium (expanded ~95 %), U_fine, kind."""
    e21, e32 = f2 - f1, f3 - f2
    if abs(e21) < 1e-12 and abs(e32) < 1e-12:
        return dict(p=float("nan"), f_ext=f1, U_medium=0.0, U_fine=0.0, kind="exact")
    if e21 * e32 > 0 and abs(e21) > 1e-14:
        p_raw = abs(math.log(abs(e32 / e21))) / math.log(r)
        p = min(max(p_raw, 0.5), 2.0)
        f_ext = f1 - e21 / (r ** p - 1)
        Fs = 1.25 if 0.5 <= p_raw <= 3.0 else 3.0
        return dict(p=p_raw, f_ext=f_ext, U_medium=Fs * abs(f2 - f_ext), U_fine=Fs * abs(f1 - f_ext), kind="monotone")
    U = 1.5 * max(abs(e21), abs(e32))
    return dict(p=float("nan"), f_ext=f1, U_medium=U, U_fine=U, kind="oscillatory")


def _by(results, body, level=None, tag=None):
    return [r for r in results if r["body"] == body and (level is None or r["level"] == level)
            and (tag is None or r["cond"].get("tag") == tag)]


def _key(r):
    c = r["cond"]
    return (c["kind"], round(c["u"], 4), round(c["v"], 4), round(c.get("r", 0.0), 5))


def mesh_study(results, body):
    """Per condition with all three meshes: GCI of X, Y, N. Returns list of rows and the max relative U per row."""
    lv = {}
    for r in _by(results, body):
        lv.setdefault(_key(r), {})[r["level"]] = r
    rows, rel = [], {"X": [], "Y": [], "N": []}
    for k, d in lv.items():
        three = all(l in d for l in ("coarse", "medium", "fine"))
        two = "coarse" in d and "medium" in d
        if not (three or two):
            continue
        row = dict(cond=d["medium"]["cond"], cells={l: d[l]["cells"] for l in d}, grids=3 if three else 2)
        for q in ("X", "Y", "N"):
            if three:
                f = [d[l]["forces"][q] for l in ("fine", "medium", "coarse")]
                g = gci(*f)
            else:              # two-grid GCI (Roache): assumed p = 2, Fs = 3 -> U_medium = 3 |f_m - f_c| / (r^2 - 1)
                f = [float("nan"), d["medium"]["forces"][q], d["coarse"]["forces"][q]]
                g = dict(p=2.0, f_ext=f[1], U_medium=3.0 * abs(f[1] - f[2]) / (R_GRID ** 2 - 1), U_fine=float("nan"),
                         kind="two-grid")
            row[q] = dict(fine=f[0], medium=f[1], coarse=f[2], **g)
            scale = max(abs(f[1]), 1e-9)
            Lr = d["medium"].get("L_ref", 1.0)
            big = max(abs(d["medium"]["forces"]["X"]), abs(d["medium"]["forces"]["Y"]), abs(d["medium"]["forces"]["N"]) / Lr)
            if abs(f[1]) / (Lr if q == "N" else 1.0) >= 0.3 * big:     # only rows that carry the condition
                rel[q].append(g["U_medium"] / scale)
                row[q]["U_rel"] = g["U_medium"] / scale
        rows.append(row)
    return rows, {q: (max(v) if v else None) for q, v in rel.items()}


def mesh_study_best(results, body):
    rows, rel = mesh_study(results, body)
    if any(r["grids"] == 3 for r in rows):
        rows = [r for r in rows if r["grids"] == 3]
        rel = {q: max([r[q]["U_rel"] for r in rows if "U_rel" in r[q]] or [0.0]) or None for q in ("X", "Y", "N")}
    return rows, rel


def validation(results):
    out = dict(drag={}, drift={}, mesh=None)
    rows, rel = mesh_study_best(results, "suboff")
    out["mesh"] = dict(rows=rows, U_rel_max=rel)
    L, V = 4.261, 3.34
    for lvl in ("coarse", "medium", "fine"):
        for r in _by(results, "suboff", lvl, "drag"):
            out["drag"][lvl] = dict(X=-r["forces"]["X"], Xp=-r["forces"]["Xp"], Xv=-r["forces"]["Xv"],
                                    efd=EFD_DRAG[3.05], err=(-r["forces"]["X"] - EFD_DRAG[3.05]) / EFD_DRAG[3.05],
                                    yplus=r.get("yplus"), cells=r["cells"])
        for r in _by(results, "suboff", lvl, "drift"):
            q = 0.5 * r["rho"] * V ** 2
            b = int(round(r["cond"]["beta"]))
            Yp, Np = abs(r["forces"]["Y"]) / (q * L ** 2), abs(r["forces"]["N"]) / (q * L ** 3)
            Xp = r["forces"]["X"] / (q * L ** 2)
            e = DTRC_BH.get(b)
            out["drift"].setdefault(lvl, {})[b] = dict(Xp=Xp, Yp=Yp, Np=Np, sY=float(np.sign(r["forces"]["Y"])),
                                                       sN=float(np.sign(r["forces"]["N"])),
                                                       Yp_dtrc=e[0] if e else None, Np_dtrc=e[1] if e else None,
                                                       errY=(Yp - e[0]) / e[0] if e else None,
                                                       errN=(Np - e[1]) / e[1] if e else None)
    # linear slopes from beta <= 6 deg (least squares through 0), medium mesh
    for lvl, d in out["drift"].items():
        bs = sorted(b for b in d if b <= 6)
        if bs:
            br = np.radians(bs)
            out.setdefault("slopes", {})[lvl] = dict(
                Yv=float(np.dot(br, [d[b]["Yp"] for b in bs]) / np.dot(br, br)),
                Nv=float(np.dot(br, [d[b]["Np"] for b in bs]) / np.dot(br, br)))
    br = np.radians([4, 6])
    out["slopes_dtrc"] = dict(Yv=float(np.dot(br, [DTRC_BH[4][0], DTRC_BH[6][0]]) / np.dot(br, br)),
                              Nv=float(np.dot(br, [DTRC_BH[4][1], DTRC_BH[6][1]]) / np.dot(br, br)))
    return out


def vehicle(results, name, level="medium", floor_rel=0.02):
    fam = A.FAMILY[name]
    rs = _by(results, name, level)
    if not rs:
        return None
    rows, rel = mesh_study(results, name)        # 3-grid GCI where the fine mesh exists, else 2-grid (labelled)
    nu = np.array([[r["cond"]["u"], r["cond"]["v"], r["cond"].get("r", 0.0)] for r in rs])
    F = np.array([[r["forces"]["X"], r["forces"]["Y"], r["forces"]["N"]] for r in rs])
    osc = np.array([[r["forces"]["X_osc"], r["forces"]["Y_osc"], r["forces"]["N_osc"]] for r in rs])
    Urel = np.array([rel[q] if rel[q] is not None else 0.10 for q in ("X", "Y", "N")])
    scale = np.maximum(np.abs(F), 0.05 * np.abs(F).max(0, keepdims=True))
    sd = np.sqrt((0.5 * Urel * scale) ** 2 + osc ** 2 + (floor_rel * scale) ** 2)
    fitres = A.fit(nu, F, sd, fam)
    v = A.P.FAMILIES[fam]()
    m = float(v.mrb[0, 0])
    gc = A.gen_cards(name)
    pred = dict(F1b=A.hydro_f1b(v, nu), GEN_truth=A.hydro_card(*gc["truth"], nu), PRIOR=A.hydro_card(*gc["prior"], nu))
    coef = {}
    for row, terms in fitres.items():
        for b, val in terms.items():
            if b.startswith("_"):
                continue
            c = dict(cfd=val[0], se=val[1], F1b=A.card_value(v.params["Theta"], m, row, b),
                     GEN_truth=A.card_value(gc["truth"][0], gc["truth"][1], row, b),
                     PRIOR=A.card_value(gc["prior"][0], gc["prior"][1], row, b))
            for k in ("F1b", "GEN_truth", "PRIOR"):
                c[f"ratio_cfd_over_{k}"] = (val[0] / c[k]) if abs(c[k]) > 1e-9 else None
            coef[f"{row}:{b}"] = c
    states = []
    for i, r in enumerate(rs):
        s = dict(tag=r["cond"].get("tag"), u=nu[i, 0], v=nu[i, 1], r=nu[i, 2], beta=r["cond"].get("beta"),
                 rp=r["cond"].get("rp"), cfd=F[i].tolist(), sd=sd[i].tolist(), cells=r["cells"],
                 n_iter=r["forces"]["n_iter"], yplus=r.get("yplus"))
        for k, P_ in pred.items():
            s[k] = P_[i].tolist()
        states.append(s)
    return dict(name=name, family=fam, level=level, mesh_U_rel=dict(zip("XYN", Urel.tolist())), mesh_rows=rows,
                fit=fitres, coef=coef, states=states, m_rb=m)


def anchors_json(vehs, val, path):
    out = dict(schema="hydroid-T3-anchors/1", tier="T3", heldout=True,
               note=("Steady RANS (OpenFOAM v2412 simpleFoam / SRFSimpleFoam, k-omega SST, wall functions) captive "
                     "cases on the hydroid/gen geometry. HELD-OUT anchors: never used to train or correct priors "
                     "(goal.md §6). theta_hydro = hydrodynamic part only (FRD, CG origin, planar BASIS); the card "
                     "value is theta_hydro + rigid-body Coriolis (X:vr = m, Y:ur = -m). Load with "
                     "hydroid_research.cfd.anchors.t3_vehicle(family). sd = 1 sigma (fit + mesh GCI + iterative)."),
               basis=A.P.BASIS, validation=dict(suboff_drag_err=val.get("drag", {}).get("medium", {}).get("err"),
                                                 suboff_slopes=val.get("slopes", {}).get("medium"),
                                                 suboff_slopes_dtrc=val.get("slopes_dtrc")),
               vehicles={})
    for v in vehs:
        if v is None:
            continue
        th = {row: {b: dict(value=val[0], sd=val[1]) for b, val in terms.items() if not b.startswith("_")}
              for row, terms in v["fit"].items()}
        rep = {row: sorted(set(A.BASES[v["family"]][row]) | _card_hydro_bases(v["family"], row)) for row in "XYN"}
        mf = MODEL_FORM.get(v["family"])
        out["vehicles"][v["name"]] = dict(
            family=v["family"], theta_hydro=th, replace_bases=rep, mesh_U_rel=v["mesh_U_rel"], model_form_rel=mf,
            fit_rms_rel={row: v["fit"][row]["_rms_rel"] for row in "XYN"},
            force_table=[dict(u=s["u"], v=s["v"], r=s["r"], X=s["cfd"][0], Y=s["cfd"][1], N=s["cfd"][2], sd=s["sd"],
                              tag=s["tag"]) for s in v["states"]])
    json.dump(out, open(path, "w"), indent=1, default=float)
    return out


def _card_hydro_bases(fam, row):
    """Damping / lift bases the F1 card carries in this row (they are replaced when the row is anchored)."""
    v = A.P.FAMILIES[fam]()
    j = "XYN".index(row)
    th = np.asarray(v.params["Theta"]) - A.theta_rb(float(v.mrb[0, 0]))
    cand = ["u", "v", "r", "u|u|", "v|v|", "r|r|", "|v|r", "|r|v", "uv", "ur", "uu"]
    if row == "X":
        cand = ["u", "u|u|", "uu"]
    return {b for b in cand if abs(th[j, A.P.IDX[b]]) > 0 and not (row == "N" and b == "uv" and fam != "torpedo"
                                                                   and False)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vehicles", default="remus100,roboboat_cat,bluerov2_heavy")
    a = ap.parse_args(argv)
    res = load(a.results)
    os.makedirs(a.out, exist_ok=True)
    val = validation(res)
    json.dump(val, open(os.path.join(a.out, "validation.json"), "w"), indent=1, default=float)
    vehs = [vehicle(res, n) for n in a.vehicles.split(",") if n]
    vehs = [v for v in vehs if v is not None]
    json.dump(vehs, open(os.path.join(a.out, "comparison.json"), "w"), indent=1, default=float)
    if vehs:
        anchors_json(vehs, val, os.path.join(a.out, "anchors.json"))
    print(json.dumps(dict(drag=val["drag"], slopes=val.get("slopes"), dtrc=val["slopes_dtrc"],
                          drift={l: {b: (round(d["Yp"] * 1e4, 2), round(d["Np"] * 1e4, 2), d["errY"], d["errN"])
                                     for b, d in dd.items()} for l, dd in val["drift"].items()},
                          mesh=val["mesh"]["U_rel_max"]), indent=1, default=float))


if __name__ == "__main__":
    main()
