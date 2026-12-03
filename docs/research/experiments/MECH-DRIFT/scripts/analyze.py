"""MECH-DRIFT analysis exactly per analysis_plan.json. Usage: analyze.py RESULTS_DIR OUT_DIR"""
import glob, json, math, os, sys
import numpy as np
from scipy.stats import spearmanr

res, out = sys.argv[1], sys.argv[2]
recs = {}
for f in glob.glob(os.path.join(res, "**", "rerun_*.json"), recursive=True):
    d = json.load(open(f)); recs[(d["seed"], d["arm"])] = d
ARMS = ("ceiling_ttr", "protocol_ls"); SEEDS = list(range(20)); EPS = (0.1, 0.2)


def wilson(k, n, z=1.96):
    if n == 0: return None
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [p, max(0, c - h), min(1, c + h)]


def drift(reg, eps):
    reg = np.asarray(reg)
    k1 = next((k for k, r in enumerate(reg) if r <= eps), None)
    if k1 is None: return None
    hi = reg > 1.5 * eps; inst = set()
    for k in range(k1 + 1, len(reg) - 1):
        if hi[k] and hi[k + 1]: inst.update((k, k + 1))
    if not inst: return dict(k1=k1, kp=None)
    kp = max(sorted(inst), key=lambda k: (reg[k], -k))
    return dict(k1=k1, kp=kp)


missing = [(s, a) for s in SEEDS for a in ARMS if (s, a) not in recs]
R = {}
repro = []
for (s, a), d in sorted(recs.items()):
    rows = d["rows"]
    reg = [r["lqr"] for r in rows]; regs = [r["stored_lqr"] for r in rows]
    rel = [abs(x - y) / max(abs(y), 1e-9) for x, y in zip(reg, regs) if y is not None]
    absd = [abs(x - y) for x, y in zip(reg, regs) if y is not None]
    repro.append(dict(seed=s, arm=a, n_ckpt=len(rows), n_stored=d["n_stored"], max_abs=max(absd), max_rel=max(rel),
                      max_rel_where_stored_gt_0p05=max([abs(x-y)/abs(y) for x, y in zip(reg, regs) if y is not None and abs(y) > 0.05] or [0])))
    R[(s, a)] = dict(reg=reg, reg_stored=regs, vel=[r["pred_vel_nrmse"] for r in rows],
                     acc=[r["pred_acc_nrmse"] for r in rows], t=[r["t"] for r in rows])

results = dict(n_runs=len(recs), missing=missing, primary={}, secondary={}, exploratory={})
for eps in EPS:
    ev = []
    for (s, a), r in R.items():
        for src in ("rerun", "stored"):
            reg = r["reg"] if src == "rerun" else r["reg_stored"]
            if any(x is None for x in reg): continue
            dr = drift(reg, eps)
            if dr and dr["kp"] is not None:
                k1, kp = dr["k1"], dr["kp"]
                ev.append(dict(src=src, seed=s, arm=a, k1=k1, kp=kp, t1=r["t"][k1], tp=r["t"][kp],
                               reg1=reg[k1], regp=reg[kp], vel1=r["vel"][k1], velp=r["vel"][kp],
                               d_vel=r["vel"][kp] - r["vel"][k1], acc1=r["acc"][k1], accp=r["acc"][kp],
                               d_acc=r["acc"][kp] - r["acc"][k1],
                               min_vel_after_k1=min(r["vel"][k1:]), vel_final=r["vel"][-1]))
    crossed = sum(1 for r in R.values() if drift(r["reg"], eps))
    pe = {}
    for src in ("rerun", "stored"):
        e = [x for x in ev if x["src"] == src]
        blk = dict(n_crossed=crossed if src == "rerun" else None, n_drift=len(e),
                   frac_vel_not_worse=wilson(sum(x["d_vel"] <= 0 for x in e), len(e)),
                   frac_acc_not_worse=wilson(sum(x["d_acc"] <= 0 for x in e), len(e)),
                   median_d_vel=float(np.median([x["d_vel"] for x in e])) if e else None,
                   per_arm={a: dict(n=sum(x["arm"] == a for x in e),
                                    frac_vel_not_worse=wilson(sum(x["d_vel"] <= 0 for x in e if x["arm"] == a),
                                                              sum(x["arm"] == a for x in e))) for a in ARMS},
                   events=e)
        pe[src] = blk
    results["primary"][f"eps_{eps}"] = pe

rng = np.random.default_rng(0)
for key in ("vel", "acc"):
    rho = {}; excl = 0
    for (s, a), r in R.items():
        x, y = np.asarray(r["reg"]), np.asarray(r[key])
        if len(x) < 5 or np.ptp(x) == 0 or np.ptp(y) == 0: excl += 1; continue
        rho[(s, a)] = float(spearmanr(x, y).statistic)
    vals = list(rho.values())
    seeds_present = sorted({s for s, _ in rho})
    bs = []
    for _ in range(10000):
        ss = rng.choice(seeds_present, size=len(seeds_present), replace=True)
        v = [rho[(s, a)] for s in ss for a in ARMS if (s, a) in rho]
        bs.append(np.median(v))
    blk = dict(n_runs=len(vals), excluded=excl, median=float(np.median(vals)),
               ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
               frac_positive=float(np.mean(np.asarray(vals) > 0)),
               per_arm={a: dict(n=sum(1 for (s, aa) in rho if aa == a),
                                median=float(np.median([v for (s, aa), v in rho.items() if aa == a])))
                        for a in ARMS},
               per_run={f"{s}|{a}": v for (s, a), v in sorted(rho.items())})
    results["secondary"][f"spearman_regret_{key}"] = blk

# exploratory: rho on k >= k1 in drift runs
for eps in EPS:
    rr = []
    for x in results["primary"][f"eps_{eps}"]["rerun"]["events"]:
        r = R[(x["seed"], x["arm"])]; reg = np.asarray(r["reg"][x["k1"]:]); v = np.asarray(r["vel"][x["k1"]:])
        if len(reg) >= 5 and np.ptp(reg) > 0 and np.ptp(v) > 0: rr.append(float(spearmanr(reg, v).statistic))
    results["exploratory"][f"rho_post_k1_vel_eps_{eps}"] = dict(n=len(rr), median=float(np.median(rr)) if rr else None,
                                                                 values=rr)
fl = [(d["pred_mstar_rich"], d["pred_phi_star_mask"]) for d in recs.values()]
results["exploratory"]["floors_median"] = dict(mstar_rich_acc_vel=np.median([f[0] for f in fl], 0).tolist(),
                                               phi_star_mask_acc_vel=np.median([f[1] for f in fl], 0).tolist())
fin = [r["vel"][-1] for r in R.values()]; ini = [r["vel"][0] for r in R.values()]
results["exploratory"]["vel_nrmse_median_t0_final"] = [float(np.median(ini)), float(np.median(fin))]


def label(eps):
    p = results["primary"][f"eps_{eps}"]["rerun"]; rho = results["secondary"]["spearman_regret_vel"]["median"]
    if p["n_drift"] < 5: return "inconclusive_insufficient_events"
    f = p["frac_vel_not_worse"][0]
    if f >= 0.6 and rho < 0.3: return "supported"
    if f <= 0.3 and rho > 0.5: return "contradicted"
    return "inconclusive"


labs = {e: label(e) for e in EPS}
a, b = labs[0.1], labs[0.2]
if a == b: overall = a
elif a == "inconclusive_insufficient_events": overall = b
elif b == "inconclusive_insufficient_events": overall = a
else: overall = "inconclusive (eps-dependent)"
if overall == "inconclusive_insufficient_events": overall = "inconclusive"
results["decision"] = dict(per_eps={str(k): v for k, v in labs.items()}, overall=overall)
mr = max(x["max_rel_where_stored_gt_0p05"] for x in repro) if repro else None
bad1 = [x for x in repro if x["max_rel_where_stored_gt_0p05"] > 0.01]
bad5 = [x for x in repro if x["max_rel_where_stored_gt_0p05"] > 0.05]
diag = dict(n_runs=len(recs), missing=missing, reproduction=repro, n_runs_over_1pct=len(bad1), n_runs_over_5pct=len(bad5),
            ckpt_count_mismatch=[(x["seed"], x["arm"], x["n_ckpt"], x["n_stored"]) for x in repro if x["n_ckpt"] != x["n_stored"]],
            nonfinite_regret=[k for k, r in R.items() if not np.all(np.isfinite(r["reg"]))],
            invalid=bool(missing) or len(bad5) > 4)
json.dump(results, open(os.path.join(out, "results.json"), "w"), indent=1, default=str)
json.dump(diag, open(os.path.join(out, "diagnostics.json"), "w"), indent=1, default=str)
print(json.dumps(results["decision"]), "n", len(recs), "over1%", len(bad1), "over5%", len(bad5))
