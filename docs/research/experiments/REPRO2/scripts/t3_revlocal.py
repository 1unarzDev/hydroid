"""Targets 3-4: REV-LOCAL §1 pooled drift counts at eps 0.1 (with sigma from raw/refs.jsonl) and §3b P1 under the
sanitized-M* reference (rescore stored per-task regrets against refs.jsonl reference costs)."""
import csv, itertools
import numpy as np
from common import *

CAP = 1000.0
refs = {x["seed"]: x for x in map(json.loads, open(os.path.join(EXP, "REV-LOCAL/raw/refs.jsonl")))}
SRC = {"F1b_0_19": "Q2-F1B/results_regret.csv", "F1b_200_219": "Q2-F1B/c2b/results_regret.csv",
       "T3_400_419": "P3-T3/exploratory/results_regret.csv"}

def load(rel):
    runs = {}
    for r in csv.DictReader(open(os.path.join(EXP, rel))):
        runs.setdefault((int(r["seed"]), r["arm"]), []).append(r)
    for k in runs:
        runs[k].sort(key=lambda r: int(r["k"]))
    return runs
data = {s: load(p) for s, p in SRC.items()}
out = {}

# ---- sigma: SD of the 3-variant clipped regret of the phi* card over all 3-of-12 variant subsets ----
sd = {}
for s, x in refs.items():
    if not x.get("noise_costs"):
        continue
    cards = dict(zip(x["noise_cards"], x["noise_costs"]))
    ph, ms = np.array(cards["phi_star_mask"]), np.array(cards["mstar_raw"])  # [task][12]
    vals, vals_s = [], []
    for c in itertools.combinations(range(12), 3):
        c = list(c)
        rel = ph[:, c].mean(1) / ms[:, c].mean(1) - 1
        vals.append(np.maximum(rel, 0).mean()); vals_s.append(rel.mean())
    sd[s] = {"clipped": float(np.std(vals, ddof=1)), "signed": float(np.std(vals_s, ddof=1))}
out["sigma_per_seed"] = sd
out["sigma_clipped_median_max"] = [float(np.median([v["clipped"] for v in sd.values()])), max(v["clipped"] for v in sd.values())]
SIG = 0.023

# ---- §1 drift counts ----
def counts(runs, arm, eps, B):
    tot = dict(crossed=0, single=0, hyst=0, noise=0, final_ready=0)
    for (s, a), rows in runs.items():
        if a != arm:
            continue
        d = drift([float(r["t"]) for r in rows], [float(r["lqr"]) for r in rows], eps, B, SIG)
        for k in tot:
            tot[k] += int(bool(d[k]))
    return tot
for B in (900.0, 1e9):
    tag = "B900" if B == 900 else "all_ckpts"
    for arm in ("ceiling_ttr", "protocol_ls"):
        for eps in (0.1, 0.2):
            per = {s: counts(r, arm, eps, B) for s, r in data.items()}
            pooled = {k: sum(p[k] for p in per.values()) for k in per["F1b_0_19"]}
            out[f"drift_{tag}_{arm}_eps{eps}"] = {"per_set": per, "pooled": pooled}

# ---- §3b sanitized-M* rescoring ----
def rescore(row, s, which):
    x = refs[s]
    Jraw = np.array(x["J_mstar_raw"]).mean(1)
    Jnew = np.array(x["J_mstar_" + which]).mean(1)
    r = np.array([float(row["lqr@step"]), float(row["lqr@eight"])])
    J = np.where(r >= CAP, np.inf, (1 + r) * Jraw)
    rel = np.clip(J / Jnew - 1, -CAP, CAP)
    return float(np.maximum(rel, 0).mean())
res3 = {}
chk = []
for setname in ("F1b_0_19", "F1b_200_219"):
    runs = data[setname]
    seeds = sorted({s for s, _ in runs})
    T = {}
    for arm in ("protocol_ls", "ceiling_ttr"):
        T[arm] = {}
        for which in ("raw", "san"):
            tt, rd = [], 0
            for s in seeds:
                rows = runs[(s, arm)]
                ts = [float(r["t"]) for r in rows]
                rs = [rescore(r, s, which) for r in rows]
                if which == "raw":
                    chk.append(max(abs(a - float(r["lqr"])) for a, r in zip(rs, rows)))
                t, ok = ttr(ts, rs, 0.1, 900.0)
                tt.append(t); rd += ok
            T[arm][which] = (tt, rd)
    res3[setname] = {w: {"P1_eps0.1": boot_ratio(T["protocol_ls"][w][0], T["ceiling_ttr"][w][0]),
                         "ready_ls": T["protocol_ls"][w][1] / len(seeds), "ready_ceiling": T["ceiling_ttr"][w][1] / len(seeds)}
                     for w in ("raw", "san")}
res3["raw_rescore_max_abs_vs_stored_lqr"] = max(chk)
# J* consistency: stored star (phi*) regret vs refs-derived (variants 0-2)
out["sanitized_mstar"] = res3
dump("t3_revlocal.json", out)
print(json.dumps({k: (v if not k.startswith("drift") else v["pooled"]) for k, v in out.items()}, indent=1, default=float))
