"""MVE-2-PRIOR step 5 (EXPLORATORY) aggregator. The runs execute on the research cluster through the cell runner
hydroid.learn.downstream (campaign hydroid-learn-downstream-2; -1 failed: canary read list cells, OOM, non-finite design posteriors: all 300 DEV vehicles x priors {physics, learned
H_gp_cal cv5/lofo, Pcal cv5/lofo} x design arms {protocol, c2}, 360 s in an 18x12 pool, shared H_R).

Run: cd ~/hydroid && PYTHONPATH=. ~/.cache/hydroid-venv/bin/python docs/experiments/MVE-2-PRIOR/downstream.py
Writes downstream.csv (one row per vehicle x prior x design) and downstream_summary.json (paired log ratios of
posterior H_R error, vehicle bootstrap 95 % CIs, overall and per family).
"""
from __future__ import annotations

import csv
import glob
import json
import os
import pathlib

import numpy as np

OUT = pathlib.Path(__file__).resolve().parent
RES = os.path.expanduser("~/.cache/marine-runs/2026-12/hydroid/cluster/hydroid-learn-downstream-2/results")
TIMES = (0, 120, 240, 360)


def boot(x, n=4000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(len(x), size=(n, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main():
    rows = []
    for f in sorted(glob.glob(f"{RES}/*/artifacts/downstream_*.json")):
        rows += json.load(open(f))
    errors = [r for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]
    seen = {}
    for r in rows:
        seen[(r["seed"], r["prior"], r["design"])] = r
    rows = list(seen.values())
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("family", "seed", "prior", "design"), k))
    with open(OUT / "downstream.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["seed"], r["prior"], r["design"])):
            w.writerow(r)
    idx = {(r["seed"], r["prior"], r["design"]): r for r in rows}
    seeds = sorted({r["seed"] for r in rows})
    fam = {r["seed"]: r["family"] for r in rows}
    summ = {}
    for split in ("cv5", "lofo"):
        for lead, ref in ((f"learned_{split}", "physics"), (f"pcal_{split}", "physics"), (f"learned_{split}", f"pcal_{split}")):
            for design in ("protocol", "c2"):
                for metric, t in [(m, t) for m in ("hr_err", "perrP") for t in TIMES]:
                    for fsel in ("all", "rov", "torpedo", "mono", "multi"):
                        lr = []
                        for s in seeds:
                            if fsel != "all" and fam[s] != fsel:
                                continue
                            a, b = idx.get((s, lead, design)), idx.get((s, ref, design))
                            if a and b:
                                va, vb = a[f"{metric}_{t}"], b[f"{metric}_{t}"]
                                if np.isfinite(va) and np.isfinite(vb):
                                    lr.append(np.log(max(va, 1e-12) / max(vb, 1e-12)))
                        if lr:
                            summ[f"{metric}|{lead}/{ref}|{design}|t{t}|{fsel}"] = dict(
                                n=len(lr), mean_log_ratio=boot(lr), median_log_ratio=float(np.median(lr)),
                                frac_lead_better=float(np.mean(np.array(lr) < 0)))
    (OUT / "downstream_summary.json").write_text(json.dumps(dict(
        label="EXPLORATORY", campaign="hydroid-learn-downstream-2", n_vehicles=len(seeds), n_rows=len(rows),
        n_error_rows=len(errors), errors=errors[:20],
        n_vehicles_hr_finite=len({r["seed"] for r in rows if r.get("hr_finite")}),
        metric="log(lead/ref) of hr_err (1/2 d^T H_R d; NaN-H_R vehicles drop out) or perrP (RMS d in physics-card sd "
               "units, all vehicles) at water time t (s); negative = lead better",
        summary=summ), indent=1))
    for k, v in summ.items():
        if k.endswith("|all") and ("|t0|" in k or "|t360|" in k):
            print(k, v["n"], np.round(v["mean_log_ratio"], 2), round(v["frac_lead_better"], 2))


if __name__ == "__main__":
    main()
