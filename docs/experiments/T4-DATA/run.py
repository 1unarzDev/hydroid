"""T4-DATA driver: convert D1/D2 to the common schema, write quality_report.csv and fit_results.csv.
Run:  OMP_NUM_THREADS=4 nice -n 15 python -I docs/experiments/T4-DATA/run.py   (from ~/hydroid)
Downloaded data are only read (never executed)."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
import numpy as np  # noqa: E402

from hydroid.data import d1_dfki, d2_marinarium, quality, sanity_fit  # noqa: E402
from hydroid.data.t200 import T200Map  # noqa: E402

CACHE = Path.home() / ".cache/marine-runs/2026-12/hydroid/t4"
D1_ROOT = CACHE / "d1_dfki_genoa/raw/extracted/rov_tether_dataset_v1.2"
D2_ROOT = CACHE / "d2_marinarium/raw/repo/rosbags"
T200_XLSX = D2_ROOT / "T200/T200-Public-Performance-Data-10-20V-September-2019.xlsx"


def main():
    tmap = T200Map.from_xlsx(T200_XLSX)
    qrows, segs = [], {"D1_limited": [], "D1_unlimited": [], "D2_manual": [], "D2_stabilized": []}
    per_run = {}
    for rd in d1_dfki.list_runs(D1_ROOT):
        log = d1_dfki.load_run(rd, D1_ROOT)
        log.save(CACHE / "d1_dfki_genoa/converted" / (log.meta["run"].replace("/", "__").replace(" ", "_") + ".npz"))
        qrows += quality.report(log, tmap)
        s = sanity_fit.segment_data(log, tmap)
        grp = "D1_limited" if "limited cable" in log.meta["run"] and "unlimited" not in log.meta["run"] else "D1_unlimited"
        segs[grp].append(s)
        if grp == "D1_unlimited":
            per_run["D1_" + log.meta["run"].split("/")[-1]] = [s]
        qrows.append({"dataset": log.meta["dataset"], "run": log.meta["run"], "check": "fit_lags_surge_yaw",
                      "stream": "cmd->gt", "value": f"{s['lags'][0]:.2f}/{s['lags'][1]:.2f}", "unit": "s",
                      "flag": "", "note": f"open-loop usable fraction {s['ok'].mean():.2f}"})
        print("D1", log.meta["run"], "lags", s["lags"], "ok", round(float(s["ok"].mean()), 2), flush=True)
    for bp in d2_marinarium.list_bags(D2_ROOT):
        log = d2_marinarium.load_bag(bp)
        log.save(CACHE / "d2_marinarium/converted" / (log.meta["run"] + ".npz"))
        qrows += quality.report(log, tmap)
        stab = "stabilized" in log.meta["run"]
        s = sanity_fit.segment_data(log, tmap, require_open_loop=not stab)
        segs["D2_stabilized" if stab else "D2_manual"].append(s)
        per_run["D2_" + log.meta["run"]] = [s]
        qrows.append({"dataset": log.meta["dataset"], "run": log.meta["run"], "check": "fit_lags_surge_yaw",
                      "stream": "cmd->gt", "value": f"{s['lags'][0]:.2f}/{s['lags'][1]:.2f}", "unit": "s",
                      "flag": "", "note": f"usable fraction {s['ok'].mean():.2f} (open-loop required: {not stab})"})
        print("D2", log.meta["run"], "lags", s["lags"], "ok", round(float(s["ok"].mean()), 2), flush=True)

    cols = ["dataset", "run", "check", "stream", "value", "unit", "flag", "note"]
    with open(HERE / "quality_report.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(qrows)

    frows = []
    for name, ss in list(segs.items()) + list(per_run.items()):
        for dof in ("surge", "yaw"):
            res = sanity_fit.fit(ss, dof)
            if res is None:
                continue
            for r in sanity_fit.compare(res, dof):
                r["group"] = name
                r["closed_loop"] = "stabilized" in name
                frows.append(r)
    fcols = ["group", "closed_loop", "dof", "param", "estimate", "se_boot", "pub_VB2022", "ratio_VB2022",
             "pub_WU2018", "ratio_WU2018", "n", "r2", "r2_holdout"]
    with open(HERE / "fit_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fcols)
        w.writeheader()
        for r in frows:
            w.writerow({k: (f"{r[k]:.4g}" if isinstance(r[k], (float, np.floating)) else r[k]) for k in fcols})
    print("wrote", len(qrows), "quality rows,", len(frows), "fit rows")


if __name__ == "__main__":
    main()
