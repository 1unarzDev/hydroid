"""GENX-CFD collector: RANS results of the generator bodies -> force tables, mesh sensitivity (GCI), convergence,
fitted anchors (same schema as CFD-LEAN anchors.json), comparisons with the GEN truth / PRIOR planar cards (core
families only; the held-out sphere is NEVER compared or evaluated), Froude numbers, acceptance checks.

    python -m hydroid_research.cfd.genx_report --results DIR [DIR ...] --out docs/experiments/GENX-CFD
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np

from . import anchors as A
from . import genx as X
from . import report as Rp

MODEL_FORM = {
    "mono": dict(X=0.25, Y=0.20, N=0.20, basis="SUBOFF validation + double-body (no wave making; Fn <= 0.20 only) "
                                             "+ bare hull (no skeg/appendages); cat band widened for the X wave term"),
    "torpedo": dict(X=0.10, Y=0.15, N=0.10, basis="SUBOFF validation (same Myring/cruciform class as REMUS)"),
    "sphere": dict(X=0.30, Y=0.30, N=0.30, basis="bluff body with pods, steady RANS tail mean; no validation case"),
}
ACCEPT = dict(min_complete=0.8, gci_hull=0.20, gci_bluff=0.30, fit_rms_hull=0.25, fit_rms_bluff=0.40,
              osc_hull=0.02, osc_bluff=0.20)


def _ittc_friction(rho, nu, U, L, S):
    Re = U * L / nu
    return 0.5 * rho * U * U * S * 0.075 / (math.log10(Re) - 2) ** 2


def wet_area(name):
    T, info = X.geometry(name)
    T = np.asarray(T)
    A_ = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    if info.get("double_body"):
        return float(A_[T.mean(1)[:, 2] > 0].sum())
    return float(A_.sum())


def _key3(c):
    return (round(c["u"], 4), round(c["v"], 4), round(c.get("r", 0.0), 5))


def variant(results, name, wf=None, antisym=False, drop_unconverged=False):
    """Result records of one pipeline variant. wf: None = frozen nutkWallFunction, else the nut_wf string.
    antisym: pair (v, r) with (-v, -r) (mirror cases) and replace forces by X_s = mean, Y_s/N_s = half difference
    (exact for a port-starboard symmetric hull); straight-ahead cases get Y = N = 0. drop_unconverged: remove cases
    whose tail oscillation fails the pre-registered iterative bound (case-level exclusion; deviation)."""
    import copy
    rs = [r for r in results if r["body"] == name and r["cond"].get("nut_wf") == wf]
    base = [r for r in rs if not r["cond"].get("mirror")]
    if antisym:
        mir = {(r["level"],) + _key3(r["cond"]): r for r in rs if r["cond"].get("mirror")}
        out = []
        for r in base:
            c = r["cond"]
            q = copy.deepcopy(r)
            f = q["forces"]
            straight = abs(c["v"]) < 1e-9 and abs(c.get("r", 0.0)) < 1e-12
            m = mir.get((r["level"], round(c["u"], 4), round(-c["v"], 4), round(-c.get("r", 0.0), 5)))
            if straight:
                f["Y_asym"], f["N_asym"] = f["Y"], f["N"]
                f["Y"], f["N"] = 0.0, 0.0
            elif m is not None:
                g = m["forces"]
                f["Y_asym"], f["N_asym"] = 0.5 * (f["Y"] + g["Y"]), 0.5 * (f["N"] + g["N"])
                f["X"], f["Y"], f["N"] = 0.5 * (f["X"] + g["X"]), 0.5 * (f["Y"] - g["Y"]), 0.5 * (f["N"] - g["N"])
                for k in ("X_osc", "Y_osc", "N_osc"):
                    f[k] = max(f[k], g[k])
            elif r["level"] == "medium":
                continue                                   # unpaired medium case: not used in the antisym variant
            q["antisym"] = True
            out.append(q)
        base = out
    if drop_unconverged:
        bluff = GEN_FAM(name) == "sphere"
        lim = ACCEPT["osc_bluff" if bluff else "osc_hull"]
        med = [r for r in base if r["level"] == "medium"]
        if med:
            F = np.array([[r["forces"][q] for q in "XYN"] for r in med])
            big = np.abs(F).max(0)
            keep = []
            for r in base:
                if r["level"] == "medium":
                    rel = max(r["forces"][q + "_osc"] / max(abs(r["forces"][q]), 0.3 * big[j]) for j, q in enumerate("XYN"))
                    if rel > lim:
                        continue
                keep.append(r)
            base = keep
    return base


def GEN_FAM(name):
    return X.GEN[name]["family"]


def body_report(results, name, level="medium", floor_rel=0.02, mesh_results=None):
    g = X.GEN[name]
    fam, basis = g["family"], g["basis"]
    conds = X.matrix(name)
    results = [r for r in results if r["body"] == name]
    rs = Rp._by(results, name, level)
    out = dict(name=name, family=fam, seed=g["seed"], heldout=g["heldout"], basis_family=basis,
               n_matrix=len(conds), n_done=len(rs))
    if not rs:
        return out
    rows, rel = Rp.mesh_study(mesh_results if mesh_results is not None else results, name)
    nu = np.array([[r["cond"]["u"], r["cond"]["v"], r["cond"].get("r", 0.0)] for r in rs])
    F = np.array([[r["forces"]["X"], r["forces"]["Y"], r["forces"]["N"]] for r in rs])
    osc = np.array([[r["forces"]["X_osc"], r["forces"]["Y_osc"], r["forces"]["N_osc"]] for r in rs])
    Urel = np.array([rel[q] if rel[q] is not None else 0.10 for q in ("X", "Y", "N")])
    scale = np.maximum(np.abs(F), 0.05 * np.abs(F).max(0, keepdims=True))
    sd = np.sqrt((0.5 * Urel * scale) ** 2 + osc ** 2 + (floor_rel * scale) ** 2)
    L = X.L_ref(name)
    fn = np.array([X.Fn(name, math.hypot(a, b)) for a, b in nu[:, :2]])
    fitres = A.fit(nu, F, sd, basis)
    if fam == "mono":                     # X anchors from the double-body validity range only (pre-registered)
        keep = fn <= X.FN_VALID + 1e-9
        fx = A.fit(nu[keep], F[keep], sd[keep], basis)
        fitres["X"] = fx["X"]
    out.update(L_ref=L, level=level, mesh_U_rel=dict(zip("XYN", Urel.tolist())), mesh_rows=rows, fit=fitres)
    # comparisons (core families only)
    pred = {}
    coef = {}
    if not g["heldout"]:
        from hydroid_research.gen import coeffs
        card = coeffs.vehicle_card(X.design(name), perturbed=False)
        cards = {}
        for chain in ("truth", "prior"):
            pl = card[chain]["planar"]
            cards[chain] = (np.asarray(pl["Theta"]), float(np.asarray(pl["mrb"])[0, 0]))
        pred = dict(GEN_truth=A.hydro_card(*cards["truth"], nu), PRIOR=A.hydro_card(*cards["prior"], nu))
        for row, terms in fitres.items():
            for b, val in terms.items():
                if b.startswith("_"):
                    continue
                c = dict(cfd=val[0], se=val[1])
                for k, ch in (("GEN_truth", "truth"), ("PRIOR", "prior")):
                    c[k] = A.card_value(cards[ch][0], cards[ch][1], row, b)
                    c[f"ratio_cfd_over_{k}"] = (val[0] / c[k]) if abs(c[k]) > 1e-9 else None
                coef[f"{row}:{b}"] = c
        out["replace_bases"] = {row: sorted(set(A.BASES[basis][row]) | _hydro_bases(cards["truth"], row))
                                for row in "XYN"}
        out["m_rb"] = cards["truth"][1]
    else:
        out["replace_bases"] = {row: list(A.BASES[basis][row]) for row in "XYN"}
    out["coef"] = coef
    states = []
    for i, r in enumerate(rs):
        c = r.get("convergence") or {}
        s = dict(tag=r["cond"].get("tag"), u=nu[i, 0], v=nu[i, 1], r=nu[i, 2], beta=r["cond"].get("beta"),
                 rp=r["cond"].get("rp"), Fn=float(fn[i]), cfd=F[i].tolist(), sd=sd[i].tolist(), osc=osc[i].tolist(),
                 cells=r["cells"], mesh_ok=r["mesh_ok"], n_iter=r["forces"]["n_iter"], converged=c.get("converged"),
                 change=c.get("change"), yplus=r.get("yplus"), error=r.get("error"), solve_s=r.get("solve_s"))
        for k, P_ in pred.items():
            s[k] = P_[i].tolist()
        states.append(s)
    out["states"] = sorted(states, key=lambda s: (s["tag"], s["u"], s["v"], s["r"]))
    # analytic plausibility of straight-ahead resistance: ITTC-57 friction x (1 + k)
    S = wet_area(name)
    out["S_wet"] = S
    rho, nuv = rs[0]["rho"], rs[0]["nu"]
    out["drag_check"] = [dict(U=float(n[0]), Fn=X.Fn(name, n[0]), X_cfd=float(f[0]),
                              ittc_friction=_ittc_friction(rho, nuv, n[0], L, S),
                              form_factor_implied=float(-f[0] / _ittc_friction(rho, nuv, n[0], L, S)))
                         for n, f in zip(nu, F) if abs(n[1]) < 1e-9 and abs(n[2]) < 1e-12 and n[0] > 0]
    return out


def _hydro_bases(card, row):
    th, m = card
    j = "XYN".index(row)
    h = np.asarray(th) - A.theta_rb(m)
    cand = ["u", "u|u|", "uu"] if row == "X" else ["u", "v", "r", "u|u|", "v|v|", "r|r|", "|v|r", "|r|v", "uv", "ur", "uu"]
    return {b for b in cand if abs(h[j, A.P.IDX[b]]) > 0}


def checks(b):
    """Pre-registered acceptance checks (analysis_plan.json 'acceptance')."""
    bluff = b["family"] == "sphere"
    st = b.get("states", [])
    c = {}
    c["complete_frac"] = b["n_done"] / b["n_matrix"]
    c["complete_ok"] = c["complete_frac"] >= ACCEPT["min_complete"]
    c["mesh_ok_all"] = all(s["mesh_ok"] for s in st) if st else False
    if not st:
        return c
    F = np.array([s["cfd"] for s in st])
    osc = np.array([s["osc"] for s in st])
    big = np.abs(F).max(0)
    lim = ACCEPT["osc_bluff" if bluff else "osc_hull"]
    rel_osc = [float(np.max(osc[:, j] / np.maximum(np.maximum(np.abs(F[:, j]), 0.3 * big[j]), 1e-9))) for j in range(3)]
    c["iter_osc_rel_max"] = dict(zip("XYN", rel_osc))
    c["iter_ok"] = max(rel_osc) <= lim
    c["n_converged_flag"] = sum(bool(s["converged"]) for s in st)
    g = [v for v in b["mesh_U_rel"].values() if v is not None]
    c["gci_max"] = max(g) if g else None
    c["gci_ok"] = bool(g) and max(g) <= ACCEPT["gci_bluff" if bluff else "gci_hull"]
    c["n_mesh_rows"] = len(b.get("mesh_rows", []))
    rms = {r: b["fit"][r]["_rms_rel"] for r in "XYN"}
    c["fit_rms_rel"] = rms
    c["fit_ok"] = max(rms.values()) <= ACCEPT["fit_rms_bluff" if bluff else "fit_rms_hull"]
    sgn = {}
    surge = [s for s in st if s["tag"] == "surge"]
    sgn["X_surge_negative"] = all(s["cfd"][0] < 0 for s in surge)
    sway = [s for s in st if s["tag"] in ("sway", "drift", "oblique") and s["v"] > 0]
    sgn["Y_opposes_sway"] = all(s["cfd"][1] < 0 for s in sway)
    spin = [s for s in st if s["tag"] in ("spin",) and s["r"] > 0]
    sgn["N_opposes_spin"] = all(s["cfd"][2] < 0 for s in spin) if spin else None
    c["signs"] = sgn
    c["signs_ok"] = all(v for v in sgn.values() if v is not None)
    ff = [d["form_factor_implied"] for d in b.get("drag_check", []) if d["Fn"] <= X.FN_VALID + 1e-9 or b["family"] != "mono"]
    c["form_factor_implied"] = ff
    if not bluff:
        c["drag_plausible"] = bool(ff) and all(1.0 <= f <= 1.6 for f in ff)
    c["accept"] = bool(c["complete_ok"] and c["mesh_ok_all"] and c["iter_ok"] and c["signs_ok"]
                       and c.get("drag_plausible", True))
    c["confidence"] = ("standard" if c["accept"] and c["gci_ok"] and c["fit_ok"] else
                       "lower" if c["accept"] else "not anchored")
    return c


def _entry(b):
    th = {row: {k: dict(value=v[0], sd=v[1]) for k, v in terms.items() if not k.startswith("_")}
          for row, terms in b["fit"].items()}
    return dict(
        family=b["family"], basis_family=b["basis_family"], generator=dict(family=b["family"], seed=b["seed"]),
        heldout_family=b["heldout"], confidence=b["checks"]["confidence"], variant=b.get("variant"), theta_hydro=th,
        replace_bases=b["replace_bases"], mesh_U_rel=b["mesh_U_rel"], model_form_rel=MODEL_FORM[b["family"]],
        fit_rms_rel={row: b["fit"][row]["_rms_rel"] for row in "XYN"}, L_ref=b["L_ref"],
        validity=(dict(Fn_max=X.FN_VALID, note="double-body: no wave-making resistance or sinkage/trim")
                  if b["family"] == "mono" else None),
        force_table=[dict(u=s["u"], v=s["v"], r=s["r"], X=s["cfd"][0], Y=s["cfd"][1], N=s["cfd"][2], sd=s["sd"],
                          tag=s["tag"], Fn=s["Fn"]) for s in b["states"]])


def anchors_json(bodies, path, deviations=()):
    out = dict(schema="hydroid-T3-anchors/1", tier="T3", heldout=True, experiment="GENX-CFD",
               note=("Steady RANS (OpenFOAM v2412 simpleFoam, whole-domain MRF for yaw, k-omega SST, wall functions) "
                     "captive cases on hydroid_research.gen.grammar draws, same pipeline as CFD-LEAN. HELD-OUT anchors: never "
                     "used to train or correct priors. theta_hydro = hydrodynamic part only (FRD, CG origin, planar "
                     "BASIS); card value = theta_hydro + rigid-body Coriolis (X:vr = m, Y:ur = -m). Monohull: "
                     "double-body (no wave making), valid at Fn <= 0.20 only. Sphere (held-out family, first G5 seed): "
                     "anchors only, reserved for G5 -- no fit/evaluation against any model before G5. "
                     "Generator vehicle = hydroid_research.gen.grammar.generate(generator.family, generator.seed)."),
               basis=A.P.BASIS, validation="inherited from CFD-LEAN (SUBOFF PASS); see GENX-CFD/results.json",
               vehicles={})
    for b in bodies:
        if "fit" not in b or b["checks"]["confidence"] == "not anchored":
            continue
        out["vehicles"][b["name"]] = _entry(b)
    out["deviation_candidates"] = {}
    out["deviation_note"] = ("NOT pre-registered: post-hoc variants (deviation_plan.json) offered to the orchestrator; "
                             "use only if a decision adopts them. Same schema as 'vehicles'.")
    for b in deviations:                    # all variants listed with their confidence label (incl. 'not anchored')
        if "fit" not in b:
            continue
        out["deviation_candidates"][b["name"] + " | " + b["variant"]] = _entry(b)
    json.dump(out, open(path, "w"), indent=1, default=float)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = Rp.load(a.results)
    bodies = []
    for n in X.GEN:
        b = body_report(variant(res, n), n)
        b["variant"] = "primary (frozen plan)"
        if "fit" in b:
            b["checks"] = checks(b)
        bodies.append(b)
    devs = []
    specs = [("gen_mono_11002", dict(antisym=True), "D1 mono nutk antisymmetrised (mirror pairs)"),
             ("gen_mono_11002", dict(wf="nutUSpaldingWallFunction"), "D2 mono Spalding wall function"),
             ("gen_mono_11002", dict(wf="nutUSpaldingWallFunction", antisym=True), "D3 mono Spalding + antisymmetrised"),
             ("gen_torpedo_11001", dict(drop_unconverged=True), "D4 torpedo case-level iterative exclusion"),
             ("gen_sphere_20000", dict(drop_unconverged=True), "D5 sphere case-level iterative exclusion")]
    for n, kw, label in specs:
        rs = variant(res, n, **kw)
        if not [r for r in rs if r["level"] == "medium"]:
            continue
        mr = variant(res, n, wf=kw.get("wf")) if kw.get("antisym") else None   # GCI on the raw variant
        b = body_report(rs, n, mesh_results=mr)
        b["variant"] = label
        b["variant_kw"] = kw
        if "fit" in b:
            b["checks"] = checks(b)
        devs.append(b)
    json.dump(dict(primary=bodies, deviations=devs), open(os.path.join(a.out, "results.json"), "w"), indent=1,
              default=float)
    anchors_json([b for b in bodies if "checks" in b], os.path.join(a.out, "anchors_genx.json"),
                 deviations=[b for b in devs if "checks" in b])
    for b in bodies + devs:
        print(b["name"], b["variant"], b["n_done"], "/", b["n_matrix"], json.dumps(b.get("checks"), default=float)[:700])


if __name__ == "__main__":
    main()
