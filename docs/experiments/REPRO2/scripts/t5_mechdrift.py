"""Target 5: MECH-DRIFT not-worse fractions and pooled median Spearman rho from raw/rerun_*.json."""
import numpy as np
from common import *

R = {}
for f in sorted(glob.glob(os.path.join(EXP, "MECH-DRIFT/raw/rerun_s*_*.json"))):
    d = json.load(open(f))
    R[(d["seed"], d["arm"])] = d
out = {"n_runs": len(R), "seeds": sorted({s for s, _ in R})}

def segs_over(rs, k1, thr):
    """indices k > k1 that lie in a stretch of >= 2 consecutive checkpoints with regret > thr."""
    idx, n = set(), len(rs)
    k = k1 + 1
    while k < n:
        if rs[k] > thr:
            j = k
            while j + 1 < n and rs[j + 1] > thr:
                j += 1
            if j - k + 1 >= 2:
                idx.update(range(k, j + 1))
            k = j + 1
        else:
            k += 1
    return sorted(idx)

for B in (1e9, 900.0):
    tag = "all_ckpts" if B > 1e8 else "B900"
    for eps in (0.1, 0.2):
        ev = []
        crossed = 0
        for (s, arm), d in R.items():
            rows = [r for r in d["rows"] if r["t"] <= B]
            rs = [r["lqr"] for r in rows]
            k1 = next((i for i, r in enumerate(rs) if r <= eps), None)
            if k1 is None:
                continue
            crossed += 1
            st = segs_over(rs, k1, 1.5 * eps)
            if not st:
                continue
            kp = max(st, key=lambda i: (rs[i], -i))
            dv = rows[kp]["pred_vel_nrmse"] - rows[k1]["pred_vel_nrmse"]
            da = rows[kp]["pred_acc_nrmse"] - rows[k1]["pred_acc_nrmse"]
            ev.append(dict(seed=s, arm=arm, k1=k1, kp=kp, d_vel=dv, d_acc=da))
        n = len(ev)
        kv = sum(e["d_vel"] <= 0 for e in ev)
        ka = sum(e["d_acc"] <= 0 for e in ev)
        out[f"{tag}_eps{eps}"] = {"crossed": crossed, "drift_runs": n,
            "by_arm": {a: sum(e["arm"] == a for e in ev) for a in ("ceiling_ttr", "protocol_ls")},
            "not_worse_openloop": [kv, n, kv / n if n else None, wilson(kv, n)],
            "not_worse_onestep": [ka, n, ka / n if n else None, wilson(ka, n)],
            "median_d_vel": float(np.median([e["d_vel"] for e in ev])) if n else None, "events": ev}

# Spearman within run over all checkpoints
for key in ("pred_vel_nrmse", "pred_acc_nrmse"):
    rho, excl = {}, 0
    for (s, arm), d in R.items():
        rows = d["rows"]
        if len(rows) < 5:
            excl += 1; continue
        r = spearman([x["lqr"] for x in rows], [x[key] for x in rows])
        if r is None:
            excl += 1; continue
        rho[(s, arm)] = r
    seeds = sorted({s for s, _ in rho})
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(10000):
        pick = rng.choice(seeds, len(seeds), replace=True)
        bs.append(np.median([rho[(s, a)] for s in pick for a in ("ceiling_ttr", "protocol_ls") if (s, a) in rho]))
    out["spearman_" + key] = {"n_used": len(rho), "excluded": excl,
        "pooled_median": float(np.median(list(rho.values()))), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
        "ceiling_median": float(np.median([v for (s, a), v in rho.items() if a == "ceiling_ttr"])),
        "protocol_ls_median": float(np.median([v for (s, a), v in rho.items() if a == "protocol_ls"]))}
out["max_rel_diff_vs_stored"] = max(d["max_rel_diff"] for d in R.values())
dump("t5_mechdrift.json", out)
print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk != "events"} if isinstance(v, dict) else v) for k, v in out.items()}, indent=1, default=float))
