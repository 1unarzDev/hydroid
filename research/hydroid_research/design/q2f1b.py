"""Q2-F1B (D0045): the decisive C2 test on the gate truth, retargeted to ROV only (step + eight, LQR recipe).

  python -m hydroid_research.design.q2f1b cells-tune   --out /tmp/q2f1b/tune_cells.json
  python -m hydroid_research.design.q2f1b cells-report --best-dopt <arm> --out /tmp/q2f1b/report_cells.json
  python -m hydroid_research.design.q2f1b submit --cells C --campaign hydroid-q2f1b-tune-1 --est S --mem-gb 3 --purpose P [--go]

Vehicles: genprior.truth_base("rov") with per-seed genprior.draw_truth (set hash b8d2f124c9c31274), truth "F1b";
suite = frozen Q1-F1B ROV TTR tasks (step, eight); regret recipe LQR only (MPC is not a confirmatory cell on F1b and is
not free: it doubles the regret evaluations); estimator est.core. Equal tuning: 6 configs x DEV seeds 1000-1002 on
the report arena (pool18x12) per arm, one objective (frozen tune objective on LQR suite regret at 600/900 s).
"""
from __future__ import annotations

import argparse
import json
import os
import time

SUITE = ["step", "eight"]
RECIPES = ["lqr"]
DEV_SEEDS = [1000, 1001, 1002]
REPORT_SEEDS = list(range(20))
ARENA = "pool18x12"
TUNE_ARMS = ["c2", "c2_bias", "protocol_ls", "multisine", "ljung_D", "ljung_HR", "rhD", "rhD_HR"]
DOPT = ["ljung_D", "ljung_HR", "rhD", "rhD_HR"]
COMMON = dict(fam="rov", truth="F1b", tasks=SUITE, recipes=RECIPES, estimator="core")


def cells_tune(out):
    from . import baselines as BL
    cells = [dict(mode="tune", arm=a, h_index=i, h=h, dev_seeds=DEV_SEEDS, arenas=[ARENA], **COMMON)
             for a in TUNE_ARMS for i, h in enumerate(BL.HYPER_GRIDS[a])]
    json.dump(cells, open(out, "w"), indent=1)
    return len(cells)


C2B_SEEDS = list(range(200, 220))          # fresh confirmation seeds (C2B task; never used before)


def cells_tune_c2b(out):
    """C2b equal tuning: its 6-config grid x the same DEV runs as every other arm (DEV 1000-1002, pool18x12)."""
    from .c2b import C2B_GRID
    cells = [dict(mode="tune", arm="c2b", h_index=i, h=h, dev_seeds=DEV_SEEDS, arenas=[ARENA], **COMMON)
             for i, h in enumerate(C2B_GRID)]
    json.dump(cells, open(out, "w"), indent=1)
    return len(cells)


def cells_report_c2b(out, tuning_f1b, tuning_c2b):
    """Fresh seeds 200-219: ceiling_ttr (first: prior file), c2b (frozen DEV-best), protocol_ls and c2 (Q2-F1B DEV-best
    configs, unchanged)."""
    tj = json.load(open(tuning_f1b))["rov"]
    tb = json.load(open(tuning_c2b))["rov"]
    hs = {"ceiling_ttr": None, "c2b": tb["c2b"]["best"], "protocol_ls": tj["protocol_ls"]["best"], "c2": tj["c2"]["best"]}
    cells = []
    for s in C2B_SEEDS:
        for i, a in enumerate(hs):
            cells.append(dict(mode="report", arena=ARENA, seed=s, arm=a, h=hs[a], with_prior=(i == 0), suite=SUITE,
                              est=5400 if a == "ceiling_ttr" else (1800 if a == "c2b" else 600), **COMMON))
    json.dump(cells, open(out, "w"), indent=1)
    return len(cells)


def cells_report(out, tuning, best_dopt, arms=None):
    """ceiling_ttr first (its job also writes the prior-only file); tuned arms take the DEV-best config."""
    tj = json.load(open(tuning))["rov"]
    arms = arms or ["ceiling_ttr", "c2", "c2_bias", best_dopt, "protocol_ls", "multisine"]
    cells = []
    for s in REPORT_SEEDS:
        for i, a in enumerate(arms):
            h = tj[a]["best"] if a in tj else None
            cells.append(dict(mode="report", arena=ARENA, seed=s, arm=a, h=h, with_prior=(i == 0), suite=SUITE,
                              est=5400 if a.startswith("ceiling") else 600, **COMMON))
    json.dump(cells, open(out, "w"), indent=1)
    return len(cells)


def submit(cells_path, campaign, est, mem_gb, purpose, go=False):
    """hydroid_research.cluster.submit --dry-run, add needs.mem_gb (submit.py has no flag), then bundle push + submit."""
    from hydroid_research.cluster import submit as S
    S.main(["--runner", "hydroid_research.design.cluster_runner", "--cells", cells_path, "--campaign", campaign, "--est",
            str(est), "--rented-only", "--purpose", purpose, "--dry-run"])
    base = os.path.join(S.ROOT, campaign)
    jp = os.path.join(base, "jobs.json")
    J = json.load(open(jp))
    cells = json.load(open(cells_path))
    for j in J["jobs"]:
        j["needs"]["mem_gb"] = 1.0 if j["job_id"].endswith(".canary") else float(mem_gb)
        if not j["job_id"].endswith(".canary"):
            c = cells[int(j["job_id"].rsplit(".", 1)[1])]
            if "est" in c:
                j["est_seconds"] = int(c["est"])
    json.dump(J, open(jp, "w"), indent=1)
    print(f"{len(J['jobs'])} jobs, needs.mem_gb={mem_gb} -> {jp}")
    if not go:
        print("dry run (no --go)")
        return 0
    meta = json.load(open(os.path.join(base, "campaign.json")))
    name = "hydroid_" + campaign.replace("-", "_").replace(".", "_")
    r = S.sh([S.RESEARCH, "bundle", "push", "-p", S.PROJECT, name, meta["push"], meta["push_sha"]], timeout=900)
    if r.returncode:
        raise SystemExit("bundle push failed: " + (r.stderr or r.stdout)[-400:])
    r = S.sh([S.RESEARCH, "submit", "-p", S.PROJECT, jp], timeout=900)
    out = (r.stdout or "") + (r.stderr or "")
    if r.returncode or any(w in out.lower() for w in ("refused", "rejected", "invalid", "error")):
        raise SystemExit(f"submit refused (exit {r.returncode}):\n{out[-2000:]}")
    print(out[-800:])
    json.dump(dict(meta, submitted=time.time()), open(os.path.join(base, "submitted.json"), "w"), indent=1)
    return 0


EPS = (0.05, 0.1, 0.2, 0.3)
B = 900.0
FIXED = ["protocol", "protocol_ls", "multisine", "random", "ljung_D", "ljung_HR"]
BASE = ["protocol", "protocol_ls", "multisine", "random", "ljung_D", "ljung_HR", "rhD", "rhD_HR"]


def _boot(fn, n, Bn=4000, seed=7):
    import numpy as np
    rng = np.random.default_rng(seed)
    v = [fn(rng.integers(0, n, n)) for _ in range(Bn)]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def analyze(exp):
    """Pre-registered analysis (analysis_plan.json): RMST-at-B TTR ratios with censoring flags, KM fraction-ready
    curves, fixed-budget regret, ablation, guardrails. Inputs: results_regret.csv / results_prior.csv /
    results_steps.csv written by r2_collect.report."""
    import numpy as np
    from collections import defaultdict
    from . import analyze as A
    regs = A.load(os.path.join(exp, "results_regret.csv"))
    runs = defaultdict(list)
    for r in regs:
        runs[(r["arm"], int(r["seed"]))].append((float(r["t"]), float(r["lqr"]), float(r.get("lqr_clipfrac") or 0)))
    for r in A.load(os.path.join(exp, "results_prior.csv")):
        runs[("prior", int(r["seed"]))] = [(0.0, float(r["prior_lqr"]), np.nan)]
        runs[("phi_star_mask", int(r["seed"]))] = [(0.0, float(r["star_lqr"]), np.nan)]
    for k in runs:
        runs[k].sort()
    arms = sorted({a for a, _ in runs})
    seeds = {a: sorted(s for b, s in runs if b == a) for a in arms}

    def at(a, s, t):
        rr = runs[(a, s)]
        k = max(i for i, x in enumerate(rr) if x[0] <= t + 1e-9)
        return rr[k]

    def ttr(a, s, e):
        for t, v, _ in runs[(a, s)]:
            if t > B + 1e-9:
                break
            if v <= e:
                return t
        return np.inf

    rm = lambda x: np.maximum(np.minimum(np.asarray(x, float), B), 1.0)
    out = dict(arms=arms, n_seeds={a: len(seeds[a]) for a in arms}, per_arm={}, km={}, ratios={})
    for a in arms:
        d = {}
        for e in EPS:
            T = np.array([ttr(a, s, e) for s in seeds[a]])
            lo, hi = _boot(lambda ii: rm(T)[ii].mean(), len(T))
            d[f"eps{e}"] = dict(rmst=float(rm(T).mean()), ci=[lo, hi], frac_ready=float(np.mean(np.isfinite(T))),
                                median=float(np.median(T)))
            out["km"].setdefault(str(e), {})[a] = [float(np.mean(T <= t)) for t in np.arange(0, B + 1, 30.0)]
        for t in (0.0, 300.0, 600.0, 900.0):
            x = np.array([at(a, s, t)[1] for s in seeds[a]])
            lo, hi = _boot(lambda ii: x[ii].mean(), len(x))
            d[f"regret{int(t)}"] = dict(mean=float(x.mean()), median=float(np.median(x)), ci=[lo, hi])
        cf = [at(a, s, B)[2] for s in seeds[a]]
        d["clipfrac900"] = float(np.nanmean(cf)) if np.any(np.isfinite(cf)) else None
        out["per_arm"][a] = d
    tj = json.load(open(os.path.join(exp, "tuning.json")))["rov"]
    c2a = min(("c2", "c2_bias"), key=lambda a: tj[a]["best_objective"])
    # verdict picks fixed on DEV before the report wave (analysis_plan.json fixed_picks_amendment)
    dev_base = min((a for a in BASE if a in tj and a in arms), key=lambda a: tj[a]["best_objective"])
    dev_fixed = min((a for a in FIXED if a in tj and a in arms), key=lambda a: tj[a]["best_objective"])
    out["dev_picks"] = dict(c2_variant=c2a, best_base=dev_base, best_fixed=dev_fixed)
    key = lambda a, e: (out["per_arm"][a][f"eps{e}"]["rmst"], out["per_arm"][a]["regret900"]["mean"])

    def ratio(num, den, e):
        ss = sorted(set(seeds[num]) & set(seeds[den]))
        Tn = rm([ttr(num, s, e) for s in ss])
        Td = rm([ttr(den, s, e) for s in ss])
        lo, hi = _boot(lambda ii: Tn[ii].mean() / Td[ii].mean(), len(ss))
        cn = np.mean(Tn >= B) > 0.5 and np.mean(Td >= B) > 0.5
        res = dict(num=num, den=den, n=len(ss), ratio=float(Tn.mean() / Td.mean()), ci=[lo, hi],
                   censoring_dominated=bool(cn), cens_frac=[float(np.mean(Tn >= B)), float(np.mean(Td >= B))])
        for t in (300.0, 600.0, 900.0):
            xn = np.array([at(num, s, t)[1] for s in ss])
            xd = np.array([at(den, s, t)[1] for s in ss])
            l2, h2 = _boot(lambda ii: (xn[ii].mean() + 1e-9) / (xd[ii].mean() + 1e-9), len(ss))
            res[f"regret_ratio{int(t)}"] = dict(ratio=float((xn.mean() + 1e-9) / (xd.mean() + 1e-9)), ci=[l2, h2])
        return res

    for e in EPS:
        fx = [a for a in FIXED if a in arms and len(seeds[a]) >= 5]
        bs = [a for a in BASE if a in arms and len(seeds[a]) >= 5]
        bf = min(fx, key=lambda a: key(a, e))
        bb = min(bs, key=lambda a: key(a, e))
        r = dict(best_fixed=dev_fixed, best_base=dev_base, c2_variant=c2a, posthoc_best_fixed=bf, posthoc_best_base=bb)
        if "ceiling_ttr" in arms:
            r["P1"] = ratio(dev_fixed, "ceiling_ttr", e)
            r["P1_posthoc_pick"] = ratio(bf, "ceiling_ttr", e)
            r["P1_prior_vs_ceiling"] = ratio("prior", "ceiling_ttr", e)
        r["C2"] = ratio(dev_base, c2a, e)
        r["C2_posthoc_pick"] = ratio(bb, c2a, e)
        r["C2_other_variant"] = ratio(dev_base, "c2_bias" if c2a == "c2" else "c2", e)
        for o in BASE:
            if o in arms:
                r[f"C2_vs_{o}"] = ratio(o, c2a, e)
        r["bias_ablation_c2_over_c2bias"] = ratio("c2", "c2_bias", e)
        out["ratios"][str(e)] = r
    p1, c2 = out["ratios"]["0.1"].get("P1"), out["ratios"]["0.1"]["C2"]
    out["seeds"] = dict(
        P1=dict(threshold=1.3, value=p1 and p1["ratio"], ci=p1 and p1["ci"], passed=bool(p1 and p1["ratio"] >= 1.3),
                confirmed=bool(p1 and p1["ci"][0] >= 1.3)),
        C2=dict(threshold=1.2, value=c2["ratio"], ci=c2["ci"], passed=bool(c2["ratio"] >= 1.2),
                confirmed=bool(c2["ci"][0] >= 1.2), H3_kill_lt_1_1=bool(c2["ratio"] < 1.1)))
    # guardrails
    st = A.load(os.path.join(exp, "results_steps.csv"))
    inc = defaultdict(float)
    for r in st:
        inc[(r["arm"], int(r["seed"]))] = max(inc[(r["arm"], int(r["seed"]))], float(r["incidents"]))
    out["boundary_incidents_by_arm"] = {a: int(sum(v for (b, _), v in inc.items() if b == a)) for a in arms}
    json.dump(out, open(os.path.join(exp, "analysis.json"), "w"), indent=1, default=float)
    rows = [dict(arm=a, eps=e, t=float(t), frac_ready=out["km"][str(e)][a][i])
            for e in EPS for a in arms for i, t in enumerate(np.arange(0, B + 1, 30.0))]
    A.write_csv(os.path.join(exp, "readiness_curves.csv"), rows)
    return out


def analyze_c2b(exp):
    """analysis_plan_c2b.json: C2b vs protocol_ls (C2 rule), headroom share captured, P1 replication, references,
    and the drift / re-exceedance evidence (C4) for every arm."""
    import numpy as np
    from collections import defaultdict
    from . import analyze as A
    runs = defaultdict(list)
    for r in A.load(os.path.join(exp, "results_regret.csv")):
        runs[(r["arm"], int(r["seed"]))].append((float(r["t"]), float(r["lqr"])))
    for r in A.load(os.path.join(exp, "results_prior.csv")):
        runs[("prior", int(r["seed"]))] = [(0.0, float(r["prior_lqr"]))]
    for k in runs:
        runs[k] = sorted(x for x in runs[k] if x[0] <= B + 1e-9)
    arms = sorted({a for a, _ in runs})
    seeds = {a: sorted(s for b, s in runs if b == a) for a in arms}
    rm = lambda x: np.maximum(np.minimum(np.asarray(x, float), B), 1.0)

    def ttr(a, s, e):
        return next((t for t, v in runs[(a, s)] if v <= e), np.inf)

    def at(a, s, t):
        return [v for tt, v in runs[(a, s)] if tt <= t + 1e-9][-1]

    out = dict(arms=arms, n_seeds={a: len(seeds[a]) for a in arms}, per_arm={}, km={}, comparisons={}, drift={})
    for a in arms:
        d = {}
        for e in EPS:
            T = np.array([ttr(a, s, e) for s in seeds[a]])
            lo, hi = _boot(lambda ii: rm(T)[ii].mean(), len(T))
            d[f"eps{e}"] = dict(rmst=float(rm(T).mean()), ci=[lo, hi], frac_ready=float(np.mean(np.isfinite(T))))
            out["km"].setdefault(str(e), {})[a] = [float(np.mean(T <= t)) for t in np.arange(0, B + 1, 30.0)]
        for t in (0.0, 300.0, 600.0, 900.0):
            x = np.array([at(a, s, t) for s in seeds[a]])
            lo, hi = _boot(lambda ii: x[ii].mean(), len(x))
            d[f"regret{int(t)}"] = dict(mean=float(x.mean()), median=float(np.median(x)), ci=[lo, hi])
        out["per_arm"][a] = d
        if a == "prior":
            continue
        dr = {}
        for e in EPS:
            crossed, reex, dt = 0, 0, []
            for s in seeds[a]:
                rr = runs[(a, s)]
                k = next((i for i, (t, v) in enumerate(rr) if v <= e), None)
                if k is None:
                    continue
                crossed += 1
                j = next((i for i in range(k + 1, len(rr)) if rr[i][1] > e), None)
                if j is not None:
                    reex += 1
                    dt.append(rr[j][0] - rr[k][0])
            n = len(seeds[a])
            dr[str(e)] = dict(n_crossed=crossed, n_reexceed=reex, frac_reexceed_of_crossed=reex / crossed if crossed
                              else None, frac_reexceed_all=reex / n, median_s_to_reexceed=float(np.median(dt))
                              if dt else None)
        out["drift"][a] = dr

    def ratio(num, den, e):
        ss = sorted(set(seeds[num]) & set(seeds[den]))
        Tn, Td = rm([ttr(num, s, e) for s in ss]), rm([ttr(den, s, e) for s in ss])
        lo, hi = _boot(lambda ii: Tn[ii].mean() / Td[ii].mean(), len(ss))
        res = dict(num=num, den=den, n=len(ss), ratio=float(Tn.mean() / Td.mean()), ci=[lo, hi],
                   censoring_dominated=bool(np.mean(Tn >= B) > 0.5 and np.mean(Td >= B) > 0.5),
                   cens_frac=[float(np.mean(Tn >= B)), float(np.mean(Td >= B))])
        for t in (300.0, 600.0, 900.0):
            xn = np.array([at(num, s, t) for s in ss])
            xd = np.array([at(den, s, t) for s in ss])
            l2, h2 = _boot(lambda ii: (xn[ii].mean() + 1e-9) / (xd[ii].mean() + 1e-9), len(ss))
            res[f"regret_ratio{int(t)}"] = dict(ratio=float((xn.mean() + 1e-9) / (xd.mean() + 1e-9)), ci=[l2, h2])
        return res

    def share(e):
        ss = sorted(set(seeds["protocol_ls"]) & set(seeds["c2b"]) & set(seeds["ceiling_ttr"]))
        P_, C_, O_ = (rm([ttr(a, s, e) for s in ss]) for a in ("protocol_ls", "c2b", "ceiling_ttr"))
        f = lambda ii: (P_[ii].mean() - C_[ii].mean()) / (P_[ii].mean() - O_[ii].mean() + 1e-9)
        lo, hi = _boot(f, len(ss))
        return dict(share=float(f(np.arange(len(ss)))), ci=[lo, hi], n=len(ss),
                    gap_s=float(P_.mean() - O_.mean()))

    for e in EPS:
        out["comparisons"][str(e)] = dict(
            C2b_vs_protocol_ls=ratio("protocol_ls", "c2b", e), headroom_share=share(e),
            c2b_over_ceiling=ratio("c2b", "ceiling_ttr", e), P1_replication=ratio("protocol_ls", "ceiling_ttr", e),
            protocol_ls_vs_c2=ratio("protocol_ls", "c2", e), c2_over_c2b=ratio("c2", "c2b", e),
            prior_vs_ceiling=ratio("prior", "ceiling_ttr", e))
    c = out["comparisons"]["0.1"]
    out["seeds"] = dict(
        C2b=dict(threshold=1.2, value=c["C2b_vs_protocol_ls"]["ratio"], ci=c["C2b_vs_protocol_ls"]["ci"],
                 passed=c["C2b_vs_protocol_ls"]["ratio"] >= 1.2, confirmed=c["C2b_vs_protocol_ls"]["ci"][0] >= 1.2,
                 H3_kill_lt_1_1=c["C2b_vs_protocol_ls"]["ratio"] < 1.1),
        P1_replication=dict(threshold=1.3, value=c["P1_replication"]["ratio"], ci=c["P1_replication"]["ci"],
                            passed=c["P1_replication"]["ratio"] >= 1.3, confirmed=c["P1_replication"]["ci"][0] >= 1.3),
        headroom_share=c["headroom_share"])
    st = A.load(os.path.join(exp, "results_steps.csv"))
    inc = defaultdict(float)
    for r in st:
        inc[(r["arm"], int(r["seed"]))] = max(inc[(r["arm"], int(r["seed"]))], float(r["incidents"]))
    out["boundary_incidents_by_arm"] = {a: int(sum(v for (b, _), v in inc.items() if b == a)) for a in arms}
    json.dump(out, open(os.path.join(exp, "analysis_c2b.json"), "w"), indent=1, default=float)
    rows = [dict(arm=a, eps=e, t=float(t), frac_ready=out["km"][str(e)][a][i])
            for e in EPS for a in arms for i, t in enumerate(np.arange(0, B + 1, 30.0))]
    A.write_csv(os.path.join(exp, "readiness_curves.csv"), rows)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cells-tune", "cells-report", "submit", "analyze", "cells-tune-c2b",
                                     "cells-report-c2b", "analyze-c2b"])
    ap.add_argument("--tuning-c2b")
    ap.add_argument("--exp", default=os.path.expanduser("~/hydroid/docs/experiments/Q2-F1B"))
    ap.add_argument("--out")
    ap.add_argument("--tuning", default=os.path.expanduser("~/hydroid/docs/experiments/Q2-F1B/tuning.json"))
    ap.add_argument("--best-dopt")
    ap.add_argument("--arms", nargs="+")
    ap.add_argument("--cells")
    ap.add_argument("--campaign")
    ap.add_argument("--est", type=int)
    ap.add_argument("--mem-gb", type=float, default=3.0)
    ap.add_argument("--purpose")
    ap.add_argument("--go", action="store_true")
    a = ap.parse_args()
    if a.mode == "cells-tune":
        print(cells_tune(a.out))
    elif a.mode == "cells-report":
        print(cells_report(a.out, a.tuning, a.best_dopt, a.arms))
    elif a.mode == "cells-tune-c2b":
        print(cells_tune_c2b(a.out))
    elif a.mode == "cells-report-c2b":
        print(cells_report_c2b(a.out, a.tuning, a.tuning_c2b))
    elif a.mode == "analyze-c2b":
        o = analyze_c2b(a.exp)
        print(json.dumps(o["seeds"], indent=1, default=float))
    elif a.mode == "analyze":
        o = analyze(a.exp)
        print(json.dumps(o["seeds"], indent=1))
    else:
        return submit(a.cells, a.campaign, a.est, a.mem_gb, a.purpose, a.go)


if __name__ == "__main__":
    raise SystemExit(main())
