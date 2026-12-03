"""Target 6: CORE-TTR perr900 medians and final regrets from raw cluster artifacts hydroid-corettr-4 (chunked)."""
import csv
import numpy as np
from common import *

B = 900.0
arts = load_artifacts("hydroid-corettr-4", "design_*.json")
runs = {}
for f, d in arts:
    for e in ("ls", "ee", "oe"):
        for c, p in zip(d["regret"][e], d["perr"][e]):
            runs.setdefault((d["design"], d["seed"], e), {})
            k = c["k"]
            if k in runs[(d["design"], d["seed"], e)]:
                runs[(d["design"], d["seed"], e)][k]["dup"] += 1
            else:
                runs[(d["design"], d["seed"], e)][k] = dict(t=c["t"], lqr=c["lqr"], perr=p, dup=0)
# completeness: expected n checkpoints = n_steps_total + 1 per design/seed
nst = {(d["design"], d["seed"]): d["n_steps_total"] for _, d in arts}
out = {"n_artifacts": len(arts), "incomplete": [], "duplicates": 0, "per": {}}
for (des, s, e), m in runs.items():
    out["duplicates"] += sum(v["dup"] for v in m.values())
    if sorted(m) != list(range(nst[(des, s)] + 1)):
        out["incomplete"].append([des, s, e, len(m), nst[(des, s)] + 1])
for des in ("protocol_ls", "multisine"):
    for e in ("ls", "ee", "oe"):
        fr, pe, seeds = [], [], []
        for (d_, s, e_), m in sorted(runs.items()):
            if d_ != des or e_ != e or [des, s, e, len(m), nst[(des, s)] + 1] in out["incomplete"]:
                continue
            cp = [m[k] for k in sorted(m) if m[k]["t"] <= B + 1e-9]
            fr.append(cp[-1]["lqr"]); pe.append(cp[-1]["perr"]); seeds.append(s)
        out["per"][f"{des}/{e}"] = {"n": len(seeds), "perr900_median": float(np.median(pe)),
            "final_regret_mean": boot_mean(fr), "final_regret_median": float(np.median(fr))}
# cross-check our assembled regrets vs stored regret_runs.csv
st = {}
for r in csv.DictReader(open(os.path.join(EXP, "CORE-TTR/regret_runs.csv"))):
    if r["pathway"] == "design":
        st[(r["design"], int(r["seed"]), r["estimator"], int(r["k"]))] = float(r["lqr"])
diff = [abs(runs[(d, s, e)][k]["lqr"] - v) for (d, s, e, k), v in st.items() if (d, s, e) in runs and k in runs[(d, s, e)]]
out["vs_regret_runs_csv"] = {"n_matched": len(diff), "n_stored": len(st), "max_abs": max(diff)}
# multisine on the 19 seeds complete for all three estimators (CORE-TTR drops seed 606)
for e in ("ls", "ee"):
    fr, pe = [], []
    for (d_, s, e_), m in sorted(runs.items()):
        if d_ == "multisine" and e_ == e and s != 606:
            cp = [m[k] for k in sorted(m) if m[k]["t"] <= B + 1e-9]
            fr.append(cp[-1]["lqr"]); pe.append(cp[-1]["perr"])
    out["per"][f"multisine/{e}/19seeds"] = {"n": len(fr), "perr900_median": float(np.median(pe)), "final_regret_mean": float(np.mean(fr))}
dump("t6_corettr.json", out)
print(json.dumps(out, indent=1, default=float))
