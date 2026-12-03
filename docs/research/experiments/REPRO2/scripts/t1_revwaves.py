"""Targets 1-2: REV-WAVES R1a (F1b 500-519) and R2 (F1b 0-19) from raw cluster artifacts hydroid-revwaves-a-1."""
import collections, sys
import numpy as np
from common import *

arts = load_artifacts("hydroid-revwaves-a-1", "arm_*.json")
runs, dup = {}, []
for f, d in arts:
    key = (d["seed"], d["arm"], d.get("card_sanitize", "prior"))
    if key in runs:
        dup.append(key)
    runs[key] = d
def series(d, which="regret"):
    return [c["t"] for c in d[which]], [c["lqr"] for c in d[which]]

out = {"n_artifacts": len(arts), "duplicates": [list(k) for k in dup]}
# ---------- R1a ----------
S = list(range(500, 520))
r1 = {}
pl = {B: [final_reg(*series(runs[(s, "protocol_ls", "prior")]), B) for s in S] for B in (900, 1800, 3600)}
r1["protocol_ls_budget"] = sorted({runs[(s, "protocol_ls", "prior")]["budget"] for s in S})
r1["protocol_ls_mean_final"] = {B: boot_mean(pl[B]) for B in pl}
d = np.array(pl[3600]) - np.array(pl[1800])
r1["protocol_ls_paired_3600_minus_1800"] = boot_mean(d)
r1["protocol_ls_paired_n_improved_worse"] = [int((d < 0).sum()), int((d > 0).sum())]
ce = {s: series(runs[(s, "ceiling_ttr", "prior")]) for s in S}
r1["ceiling_budget"] = sorted({runs[(s, "ceiling_ttr", "prior")]["budget"] for s in S})
r1["ceiling_max_t"] = max(max(t) for t, _ in ce.values())
for B in (900, 1800):
    k = sum(ttr(*ce[s], 0.1, B)[1] for s in S)
    r1[f"ceiling_ready_eps0.1_by_{B}"] = [k, 20, k / 20, wilson(k, 20)]
    fr = sum(final_reg(*ce[s], B) <= 0.1 for s in S)
    r1[f"ceiling_final_ready_eps0.1_at_{B}"] = [int(fr), 20]
for eps in (0.1, 0.2):
    dr = [drift(*ce[s], eps, 1800) for s in S]
    r1[f"ceiling_drift_eps{eps}_B1800"] = {k: int(sum(x[k] for x in dr)) for k in ("crossed", "single", "hyst", "final_ready")}
r1["ceiling_mean_final"] = {B: float(np.mean([final_reg(*ce[s], B) for s in S])) for B in (900, 1800)}
pls = {s: series(runs[(s, "protocol_ls", "prior")]) for s in S}
r1["protocol_ls_ready_eps0.1_any"] = {B: int(sum(ttr(*pls[s], 0.1, B)[1] for s in S)) for B in (900, 1800, 3600)}
r1["protocol_ls_final_ready_eps0.1"] = {B: int(sum(final_reg(*pls[s], B) <= 0.1 for s in S)) for B in (900, 1800, 3600)}
out["R1a"] = r1

# ---------- R2 ----------
S = list(range(20))
r2 = {}
for v in ("raw", "min", "prior"):
    ls = [series(runs[(s, "protocol_ls", "prior")], "regret_" + v) for s in S]
    ce_v = [series(runs[(s, "ceiling_ttr", v)], "regret_" + v) for s in S]
    # check the ceiling's own 'regret' equals its variant-matched eval
    same = all(np.allclose(series(runs[(s, "ceiling_ttr", v)])[1], series(runs[(s, "ceiling_ttr", v)], "regret_" + v)[1]) for s in S)
    a = [ttr(*x, 0.1, 900)[0] for x in ls]
    b = [ttr(*x, 0.1, 900)[0] for x in ce_v]
    r2[v] = {"P1_eps0.1": boot_ratio(a, b), "ls_censored": int(sum(not ttr(*x, 0.1, 900)[1] for x in ls)),
             "ceiling_ready": int(sum(ttr(*x, 0.1, 900)[1] for x in ce_v)),
             "ceiling_own_regret_equals_eval_" + v: bool(same),
             "ls_median_final": float(np.median([final_reg(*x, 900) for x in ls])),
             "ceiling_median_final": float(np.median([final_reg(*x, 900) for x in ce_v]))}
    dr = [drift(*x, 0.1, 900) for x in ce_v]
    c = sum(x["crossed"] for x in dr)
    r2[v]["ceiling_hyst_eps0.1"] = [int(sum(x["hyst"] for x in dr)), int(c)]
# clamp binding fractions (prior run of protocol_ls / c2; clamp record per checkpoint)
for arm in ("protocol_ls", "c2"):
    cl = [c for s in S for c in runs[(s, arm, "prior")]["clamp"]]
    cl1 = [c for s in S for c in runs[(s, arm, "prior")]["clamp"][1:]]
    r2[f"clamp_{arm}"] = {
        "n_ckpt_all": len(cl), "kr_active_all": float(np.mean([c["kr_clamp"] > 0 for c in cl])),
        "kr_neg_all": float(np.mean([c["kr_neg"] > 0 for c in cl])),
        "M_active_all": float(np.mean([c["M_clamp"] > 0 for c in cl])),
        "mean_kr_clamped_when_active": float(np.mean([c["kr_clamp"] for c in cl if c["kr_clamp"] > 0])),
        "n_ckpt_excl_t0": len(cl1), "kr_active_excl_t0": float(np.mean([c["kr_clamp"] > 0 for c in cl1])),
        "M_active_excl_t0": float(np.mean([c["M_clamp"] > 0 for c in cl1]))}
out["R2"] = r2
dump("t1_revwaves.json", out)
print(json.dumps(out, indent=1, default=float)[:6000])
