"""EST-CORE item 2 analysis: in-class coverage of phi_pseudo-true per covariance option.
Run: cd ~/hydroid && python3 -I docs/experiments/EST-CORE/analyze.py  (numpy only; reads cluster artifacts)."""
import csv
import glob
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CL = Path(os.path.expanduser("~/.cache/marine-runs/2026-12/hydroid/cluster"))
CAMP = os.environ.get("CAMP", "hydroid-estcore-cov-1")


def load():
    cov, pt_core = [], {}
    for f in glob.glob(str(CL / CAMP / "results" / "*" / "artifacts" / "*.json")):
        if os.path.basename(f) == "metrics.json":
            continue
        d = json.load(open(f))
        for r in d.get("rows", []):
            if r.get("kind") == "pseudo_true_core":
                pt_core[r["vehicle"]] = r
            elif "covs" in r:
                cov.append(r)
    pt_oe = {}
    for f in glob.glob(str(CL / "hydroid-estoe-uq-4" / "results" / "*" / "artifacts" / "pt_*_rows.csv")):
        r = list(csv.DictReader(open(f)))[0]
        if r["tier"] == "in":
            pt_oe[r["vehicle"]] = dict(phi=json.loads(r["phi"]), sd=json.loads(r["sd"]))
    return cov, pt_core, pt_oe


def main():
    cov, pt_core, pt_oe = load()
    opts = sorted({k for r in cov for k in r["covs"]})
    rows, per_run = [], []
    refs = {"pt_EST-OE": lambda r: pt_oe.get(r["vehicle"]), "pt_core": lambda r: (
        dict(phi=pt_core[r["vehicle"]]["phi"], sd=pt_core[r["vehicle"]]["sd_fim"]) if r["vehicle"] in pt_core else None),
            "truth": lambda r: None if r["phi_true"] is None else dict(phi=r["phi_true"], sd=[0.0] * len(r["phi"]))}
    for ref, get in refs.items():
        for r in cov:
            R = get(r)
            if R is None:
                continue
            phi, pp, psd = np.array(r["phi"]), np.array(R["phi"]), np.array(R["sd"])
            for k in opts + ["boot_percentile"]:
                if k == "boot_percentile":
                    if not r.get("boot_draws"):
                        continue
                    D = np.array(r["boot_draws"])
                    # basic (reflected) percentile interval around the estimate
                    lo, hi = 2 * phi - np.quantile(D, 0.975, 0), 2 * phi - np.quantile(D, 0.025, 0)
                    hit = (pp >= lo) & (pp <= hi)
                    z = np.full(len(phi), np.nan)
                    hit_adj = hit
                else:
                    sd = np.sqrt(np.maximum(np.diag(np.array(r["covs"][k])), 1e-300))
                    z = (phi - pp) / sd
                    hit = np.abs(z) < 1.96
                    hit_adj = np.abs(phi - pp) / np.sqrt(sd ** 2 + psd ** 2) < 1.96   # reference sampling noise
                per_run.append(dict(ref=ref, option=k, vehicle=r["vehicle"], sd=r["sd"], cov95=float(hit.mean()),
                                    cov95_refadj=float(hit_adj.mean()),
                                    z_absmed=float(np.nanmedian(np.abs(z))) if np.isfinite(z).any() else np.nan))
    for ref in refs:
        for k in opts + ["boot_percentile"]:
            for vn in ("rov", "cat", "torpedo", "all"):
                rs = [p for p in per_run if p["ref"] == ref and p["option"] == k and (vn == "all" or p["vehicle"] == vn)]
                if not rs:
                    continue
                rows.append(dict(ref=ref, option=k, vehicle=vn, n_runs=len(rs),
                                 cov95=float(np.mean([p["cov95"] for p in rs])),
                                 cov95_refadj=float(np.mean([p["cov95_refadj"] for p in rs])),
                                 cov95_min_run=float(np.min([p["cov95"] for p in rs])),
                                 z_absmed=float(np.nanmedian([p["z_absmed"] for p in rs]))))
    # sd ratios to FIM
    ratio = {}
    for k in opts:
        rr = [np.median(np.sqrt(np.diag(np.array(r["covs"][k])) / np.diag(np.array(r["covs"]["fim"])))) for r in cov]
        ratio[k] = float(np.median(rr))
    with open(HERE / "coverage.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})
    with open(HERE / "coverage_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(per_run[0]))
        w.writeheader()
        for r in per_run:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})
    # pseudo-true agreement (core rerun vs EST-OE)
    ptd = {}
    for vn in pt_core:
        if vn in pt_oe:
            a, b, s = np.array(pt_core[vn]["phi"]), np.array(pt_oe[vn]["phi"]), np.array(pt_oe[vn]["sd"])
            ptd[vn] = float(np.median(np.abs(a - b) / s))
    out = dict(n_runs=len(cov), options=opts, sd_ratio_to_fim_median=ratio, pt_core_vs_estoe_absz_median=ptd,
               wall_s_median=float(np.median([r["wall_s"] for r in cov])) if cov else None,
               boot_mean_iters=float(np.mean([r["boot_info"]["mean_iters"] for r in cov if r.get("boot_info")])) if cov else None)
    tab = {(r["ref"], r["option"], r["vehicle"]): r for r in rows}
    out["coverage_all"] = {ref: {k: tab[(ref, k, "all")]["cov95"] for k in opts + ["boot_percentile"]
                                 if (ref, k, "all") in tab} for ref in refs}
    out["coverage_all_refadj"] = {ref: {k: tab[(ref, k, "all")]["cov95_refadj"] for k in opts
                                        if (ref, k, "all") in tab} for ref in refs}
    out["coverage_by_vehicle_pt_EST-OE"] = {vn: {k: tab[("pt_EST-OE", k, vn)]["cov95"] for k in
                                                 ["fim", "sandwich", "bootstrap", "boot_percentile"] if ("pt_EST-OE", k, vn) in tab}
                                           for vn in ("rov", "cat", "torpedo")}
    json.dump(out, open(HERE / "coverage_summary.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
