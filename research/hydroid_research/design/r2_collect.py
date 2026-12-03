"""Q2-R2: build cluster wave cells and aggregate cluster artifacts into docs/experiments/Q2-R2.

  F1b re-run (after truth-f1b's K9 acceptance): the identical waves with --truth F1b and --exp .../Q2-R2/F1b:
  python -m hydroid_research.design.r2_collect cells-hyper  --truth F1b --out /tmp/q2r2/hyper_f1b.json   (then: hyper --campaign)
  python -m hydroid_research.design.r2_collect cells-tune   --out /tmp/q2r2/tune_cells.json
  python -m hydroid_research.design.r2_collect tuning       --campaign hydroid-q2r2-tune-1 --exp docs/experiments/Q2-R2
  python -m hydroid_research.design.r2_collect cells-report --exp docs/experiments/Q2-R2 --out /tmp/q2r2/report_cells.json
  python -m hydroid_research.design.r2_collect report       --campaign hydroid-q2r2-report-1 --exp docs/experiments/Q2-R2
  python -m hydroid_research.design.r2_collect analyze      --exp docs/experiments/Q2-R2
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

ROOT = os.path.expanduser("~/.cache/marine-runs/2026-12/hydroid/cluster")
FAMS = ["rov", "cat", "torpedo"]
ARENAS = ["pool18x12", "pool25x12", "basin40x25"]
TUNED = ["protocol", "protocol_ls", "multisine", "random", "ljung_D", "ljung_HR", "rhD", "rhD_HR", "c2", "c2_bias"]
H12_TUNED_FROM = {"c2_bias_Hlqr": "c2_bias", "c2_bias_Hmpc": "c2_bias"}    # H12 arms reuse c2_bias's tuned h
UNTUNED = ["oracle", "ceiling", "ceiling_ttr"]
EXTRA = list(H12_TUNED_FROM)
BASE = ["protocol", "protocol_ls", "multisine", "random", "ljung_D", "ljung_HR", "rhD", "rhD_HR"]
EPS_SET = (0.05, 0.1, 0.2, 0.3)
DEV_SEEDS = [1000, 1001, 1002]
REPORT_SEEDS = list(range(20))
REG_T = (150.0, 300.0, 450.0, 600.0, 750.0, 900.0)


def _artifacts(campaign, name):
    return sorted(glob.glob(os.path.join(ROOT, campaign, "results", "*", "artifacts", name)))


def _truth_tag(truth):
    """Cell truth key for a tier (None / "gen" / "F1" = legacy planar generator truth, cells unchanged)."""
    return None if truth in (None, "gen", "F1") else truth


def cells_hyper(out, truth=None, grid_n=6, all_tasks=False):
    """MVE-Q1 recipe-hyperparameter cells (fam x frozen suite task x primary recipe), optionally on a truth tier;
    ``all_tasks``: every task of the vehicle (suite-independent)."""
    from . import q1regret as Q
    from . import genprior as G
    from .. import tasks as T
    cells = []
    for fam in FAMS:
        for task in (list(T.tasks_for(G.truth_base(fam))) if all_tasks else Q.suite(fam)):
            for r in Q.PRIMARY:
                c = dict(mode="hyper", fam=fam, task=task, recipe=r, grid_n=grid_n)
                if _truth_tag(truth):
                    c["truth"] = truth
                cells.append(c)
    json.dump(cells, open(out, "w"), indent=1)
    return len(cells)


def hyper(campaign, truth=None):
    """Aggregate a hyper wave into the package file the runners load (q1regret.hyper_path(tier))."""
    from . import q1regret as Q
    out = {}
    for f in _artifacts(campaign, "hyper.json"):
        d = json.load(open(f))
        c = d["cell"]
        out.setdefault(c["fam"], {}).setdefault(c["task"], {})[c["recipe"]] = d["h"]
    tier = (_truth_tag(truth) or "F1").split(":")[0]
    path = Q.hyper_path(tier)
    json.dump(out, open(path, "w"), indent=1)
    print(path, {f: sorted(v) for f, v in out.items()})
    return out


def cells_tune(out, truth=None, arms=None, all_tasks=False):
    from . import baselines as BL
    cells = []
    for fam in FAMS:
        for arm in (arms or TUNED):
            grid = BL.FIN_MULTISINE if (arm == "multisine" and fam == "torpedo") else BL.HYPER_GRIDS[arm]
            for i, h in enumerate(grid):
                c = dict(mode="tune", fam=fam, arm=arm, h_index=i, h=h, dev_seeds=DEV_SEEDS,
                         arenas=["pool18x12", "basin40x25"])
                if _truth_tag(truth):
                    c["truth"] = truth
                if all_tasks:
                    c["tasks"] = "all"
                cells.append(c)
    json.dump(cells, open(out, "w"), indent=1)
    return len(cells)


def _suite_objective(rows, tasks):
    """Tuning objective re-aggregated on a suite from per-task regrets ("<recipe>@<task>_<t>", signed, capped)."""
    vals = []
    for r in rows:
        prim = [np.mean([np.mean([max(r[f"{rc}@{k}_{t}"], 0.0) for k in tasks]) for rc in ("lqr", "mpc")])
                for t in (600, 900)]
        vals.append(np.log1p(0.5 * (prim[0] + prim[1])))
    return float(np.mean(vals))


def tuning(campaign, exp, suite=None):
    """Best config per (family, arm). ``suite``: JSON file {fam: [tasks]} (e.g. Q1-F1B suite_result) to re-aggregate
    suite-independent (tasks="all") tune runs on that suite."""
    su = None
    if suite:
        su = json.load(open(suite))
        su = su.get("suites", su)
    ev = defaultdict(list)
    for f in _artifacts(campaign, "tune.json"):
        d = json.load(open(f))
        c = d["cell"]
        obj = d["objective"] if su is None else _suite_objective(d["rows"], su[c["fam"]])
        ev[(c["fam"], c["arm"])].append(dict(h_index=c["h_index"], h=c["h"], objective=obj,
                                            rows=d["rows"]))
    out = {}
    for (fam, arm), lst in sorted(ev.items()):
        lst.sort(key=lambda e: e["h_index"])
        best = min(lst, key=lambda e: e["objective"])
        out.setdefault(fam, {})[arm] = dict(evaluations=lst, best=best["h"], best_objective=best["objective"],
                                           n_configs=len(lst), n_dev_runs=len(lst[0]["rows"]), dev_seeds=DEV_SEEDS,
                                           campaign=campaign)
    os.makedirs(exp, exist_ok=True)
    json.dump(out, open(os.path.join(exp, "tuning.json"), "w"), indent=1)
    for fam, d in out.items():
        print(fam, {a: (v["best"], round(v["best_objective"], 3), v["n_configs"]) for a, v in d.items()})
    return out


def load_suite(path):
    """{fam: [tasks]} from a suite file: {fam: [...]}, {"suites": {...}} or {"families": {fam: {"in_envelope": [...]}}}."""
    d = json.load(open(path))
    d = d.get("suites", d.get("families", d))
    return {f: list(v.get("in_envelope", v.get("tasks", []))) if isinstance(v, dict) else list(v)
            for f, v in d.items() if f in FAMS}


def cells_report(exp, out, seeds=REPORT_SEEDS, arms=None, truth="gen", fams=None, arenas=None, suite=None,
                 all_tasks=False, estimator=None):
    """One job per (family, arena, seed, arm); the first arm of each (family, arena, seed) also writes the prior."""
    arms = arms or (TUNED + UNTUNED)
    tp = os.path.join(exp, "tuning.json")
    tj = json.load(open(tp)) if any(H12_TUNED_FROM.get(a, a) in TUNED for a in arms) else {}
    cells = []
    for fam in (fams or FAMS):
        if any(H12_TUNED_FROM.get(a, a) in TUNED for a in arms):
            src = {H12_TUNED_FROM.get(a, a) for a in arms if H12_TUNED_FROM.get(a, a) in TUNED}
            n = {tj[fam][a]["n_configs"] for a in src}
            assert src <= set(tj[fam]) and n == {6}, f"tuning incomplete for {fam}: {n}"
        su = load_suite(suite) if suite else None
        if su is not None and not su.get(fam):
            print(f"{fam}: empty suite on this tier -> no cells")
            continue
        for an in (arenas or ARENAS):
            for s in seeds:
                for i, a in enumerate(arms):
                    src = H12_TUNED_FROM.get(a, a)
                    h = tj[fam][src]["best"] if src in TUNED else None
                    c = dict(mode="report", fam=fam, arena=an, seed=s, arm=a, h=h, truth=truth, with_prior=(i == 0))
                    if su is not None:
                        c["suite"] = su[fam]
                    if all_tasks:
                        c["tasks"] = "all"
                    if estimator:
                        c["estimator"] = estimator
                    cells.append(c)
    json.dump(cells, open(out, "w"), indent=1)
    return len(cells)


def report(campaigns, exp):
    from .run import write_csv
    grid, steps, dec, regs, prior = [], [], [], [], []
    files = [f for c in campaigns.split(",") for f in _artifacts(c, "arm_*.json")]
    pfiles = [f for c in campaigns.split(",") for f in _artifacts(c, "prior_*.json")]
    for f in files:
        d = json.load(open(f))
        key = dict(fam=d["fam"], arena=d["arena"], seed=d["seed"], arm=d["arm"])
        for r in d["log"]:
            steps.append(dict(key, **r))
        for g in d["grid"]:
            grid.append(dict(key, **g))
        for r in d["regret"]:
            regs.append(dict(key, **r))
        for x in d["dec_s"]:
            dec.append(dict(key, dec_s=x))
    for f in pfiles:
        d = json.load(open(f))
        fam, rest = os.path.basename(f)[6:-5].split("_", 1)
        an, s = rest.rsplit("_s", 1)
        prior.append(dict(fam=fam, arena=an, seed=int(s), **{f"prior_{k}": v for k, v in d["prior"].items()},
                          **{f"star_{k}": v for k, v in d["phi_star_mask"].items()}, guard=str(d.get("guard"))))
    write_csv(os.path.join(exp, "results_steps.csv"), steps)
    write_csv(os.path.join(exp, "results_grid.csv"), grid)
    write_csv(os.path.join(exp, "results_regret.csv"), regs)
    write_csv(os.path.join(exp, "results_prior.csv"), prior)
    write_csv(os.path.join(exp, "decision_times.csv"), dec)
    print(len(steps), len(grid), len(regs), len(prior), len(dec))


def _boot_mean(x, B=2000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def _ratio_ci(xb, xo, B=2000, seed=1):
    rng = np.random.default_rng(seed)
    rat = []
    for _ in range(B):
        ii = rng.integers(0, len(xb), len(xb))
        rat.append((xb[ii].mean() + 1e-9) / (xo[ii].mean() + 1e-9))
    return float((xb.mean() + 1e-9) / (xo.mean() + 1e-9)), float(np.percentile(rat, 2.5)), float(np.percentile(rat, 97.5))


def _step_at(ts, vals, t):
    """Value of a step function (completion times ts, ascending, ts[0] = 0) at time t."""
    k = int(np.searchsorted(ts, t + 1e-9, side="right") - 1)
    return vals[max(k, 0)]


def analyze(exp):
    """Regret primary (frozen Q1) on per-primitive completions: summaries at fixed times, two-sided regret and the
    clipped fraction, readiness curves and TTR over eps in EPS_SET, paired ratios vs the best tuned baseline, and
    headroom (TTR and regret-area ratios) for the ceiling and C2."""
    from . import analyze as A
    regs = A.load(os.path.join(exp, "results_regret.csv"))
    prior = A.load(os.path.join(exp, "results_prior.csv"))
    runs = defaultdict(list)
    for r in regs:
        runs[(r["fam"], r["arena"], r["arm"], int(r["seed"]))].append(r)
    for k in runs:
        runs[k].sort(key=lambda r: r["t"])
    pri = {(r["fam"], r["arena"], int(r["seed"])): r for r in prior}
    cells = sorted({(k[0], k[1]) for k in runs})
    arms = [a for a in TUNED + UNTUNED + EXTRA if any(k[2] == a for k in runs)]
    T_FIX = (150.0, 300.0, 450.0, 600.0, 750.0, 900.0)
    T_CURVE = np.arange(0.0, 900.0 + 1e-9, 30.0)
    summ, paired, ttr, curves, head = [], [], [], [], []
    for fam, an in cells:
        seeds = sorted({k[3] for k in runs if k[0] == fam and k[1] == an})
        for metric in ("primary", "lqr", "mpc"):
            val = {}
            for arm in arms:
                for s in seeds:
                    rr = runs.get((fam, an, arm, s))
                    if rr:
                        val[(arm, s)] = (np.array([r["t"] for r in rr]), np.array([r[metric] for r in rr]),
                                         np.array([r.get(metric + "_signed", np.nan) for r in rr]),
                                         np.array([r.get(metric + "_clipfrac", np.nan) for r in rr]))
            for lab, col in (("prior", f"prior_{metric}"), ("phi_star_mask", f"star_{metric}")):
                x = [pri[(fam, an, s)][col] for s in seeds if (fam, an, s) in pri]
                if x:
                    m, lo, hi = _boot_mean(x)
                    summ.append(dict(fam=fam, arena=an, metric=metric, arm=lab, t=0.0, n=len(x), mean=m, lo=lo, hi=hi,
                                     median=float(np.median(x))))
            for arm in arms:
                ss = [s for s in seeds if (arm, s) in val]
                if not ss:
                    continue
                for t in T_FIX:
                    x = [_step_at(val[(arm, s)][0], val[(arm, s)][1], t) for s in ss]
                    xs = [_step_at(val[(arm, s)][0], val[(arm, s)][2], t) for s in ss]
                    xc = [_step_at(val[(arm, s)][0], val[(arm, s)][3], t) for s in ss]
                    m, lo, hi = _boot_mean(x)
                    summ.append(dict(fam=fam, arena=an, metric=metric, arm=arm, t=t, n=len(x), mean=m, lo=lo, hi=hi,
                                     median=float(np.median(x)), signed_mean=float(np.mean(xs)),
                                     clipfrac=float(np.mean(xc)),
                                     **{f"ready_{e}": float(np.mean(np.array(x) <= e)) for e in EPS_SET}))
                for e in EPS_SET:
                    Ts = []
                    for s in ss:
                        tt, vv = val[(arm, s)][0], val[(arm, s)][1]
                        ok = np.flatnonzero((vv <= e) & (tt <= 900.0 + 1e-9))
                        Ts.append(float(tt[ok[0]]) if len(ok) else np.inf)
                    Ts = np.array(Ts)
                    ttr.append(dict(fam=fam, arena=an, metric=metric, arm=arm, eps=e, T_median=float(np.median(Ts)),
                                    T_rmean900=float(np.mean(np.minimum(Ts, 900.0))),
                                    frac_ready_900=float(np.mean(np.isfinite(Ts))), n=len(Ts)))
                    for t in T_CURVE:
                        curves.append(dict(fam=fam, arena=an, metric=metric, arm=arm, eps=e, t=float(t),
                                           frac_ready=float(np.mean(Ts <= t))))
            # paired ratios and headroom vs the best tuned baseline (by mean regret at 900 s / regret area)
            pres = [a for a in BASE if any((a, s) in val for s in seeds)]
            seeds = [s for s in seeds if all((a, s) in val for a in pres)]      # common seeds of present baselines
            area = {}
            for arm in arms:
                for s in seeds:
                    if (arm, s) in val:
                        area[(arm, s)] = float(np.mean([_step_at(val[(arm, s)][0], val[(arm, s)][1], t)
                                                        for t in T_CURVE]))
            base = [a for a in BASE if all((a, s) in val for s in seeds)]
            if not base:
                continue
            for t in T_FIX:
                means = {a: np.mean([_step_at(val[(a, s)][0], val[(a, s)][1], t) for s in seeds]) for a in base}
                bb = min(means, key=means.get)
                for o in ("c2", "c2_bias", "oracle", "ceiling"):
                    ss = [s for s in seeds if (o, s) in val and (bb, s) in val]
                    if not ss:
                        continue
                    xb = np.array([_step_at(val[(bb, s)][0], val[(bb, s)][1], t) for s in ss])
                    xo = np.array([_step_at(val[(o, s)][0], val[(o, s)][1], t) for s in ss])
                    r, lo, hi = _ratio_ci(xb, xo)
                    paired.append(dict(fam=fam, arena=an, metric=metric, t=t, best_baseline=bb, vs=o,
                                       base_mean=float(xb.mean()), ours_mean=float(xo.mean()), ratio=r, lo=lo, hi=hi,
                                       n=len(ss)))
            ab = {a: np.mean([area[(a, s)] for s in seeds]) for a in base}
            bba = min(ab, key=ab.get)
            for o in ("c2", "c2_bias", "oracle", "ceiling"):
                ss = [s for s in seeds if (o, s) in area and (bba, s) in area]
                if not ss:
                    continue
                xb = np.array([area[(bba, s)] for s in ss])
                xo = np.array([area[(o, s)] for s in ss])
                r, lo, hi = _ratio_ci(xb, xo)
                row = dict(fam=fam, arena=an, metric=metric, best_baseline_area=bba, vs=o, area_ratio=r, lo=lo, hi=hi,
                           n=len(ss))
                for e in EPS_SET:
                    tb = [x for x in ttr if x["fam"] == fam and x["arena"] == an and x["metric"] == metric
                          and x["eps"] == e]
                    tbase = min((x for x in tb if x["arm"] in base), key=lambda x: (x["T_rmean900"]))
                    to = next(x for x in tb if x["arm"] == o)
                    row[f"ttr_ratio_rmean_{e}"] = tbase["T_rmean900"] / max(to["T_rmean900"], 1e-9)
                    row[f"best_baseline_ttr_{e}"] = tbase["arm"]
                head.append(row)
    A.write_csv(os.path.join(exp, "summary.csv"), summ)
    A.write_csv(os.path.join(exp, "paired.csv"), paired)
    A.write_csv(os.path.join(exp, "ttr.csv"), ttr)
    A.write_csv(os.path.join(exp, "readiness_curves.csv"), curves)
    A.write_csv(os.path.join(exp, "headroom.csv"), head)
    print("summary", len(summ), "paired", len(paired), "ttr", len(ttr), "curves", len(curves), "headroom", len(head))


MIN_N = 5             # family-level P1 uses ceiling_ttr where it ran (>= MIN_N seeds), else the regret ceiling
FIXED = ["protocol", "protocol_ls", "multisine", "random", "ljung_D", "ljung_HR"]   # non-adaptive (fixed before wet)
H12_ARMS = ["c2_bias_Hlqr", "c2_bias_Hmpc"]
B_T = 900.0


def _ttr_table(exp, metric="primary"):
    """{(fam, arena, arm, seed): {eps: TTR (inf if not ready by the budget)}} from results_regret.csv."""
    from . import analyze as A
    regs = A.load(os.path.join(exp, "results_regret.csv"))
    runs = defaultdict(list)
    for r in regs:
        runs[(r["fam"], r["arena"], r["arm"], int(r["seed"]))].append((float(r["t"]), float(r[metric])))
    # prior-only arm: the prior's regret (with_prior files) held for the whole budget (TTR 0 if ready, else never)
    pp = os.path.join(exp, "results_prior.csv")
    if os.path.exists(pp):
        for r in A.load(pp):
            if f"prior_{metric}" in r and r[f"prior_{metric}"] != "":
                runs[(r["fam"], r["arena"], "prior", int(r["seed"]))] = [(0.0, float(r[f"prior_{metric}"]))]
    out, final = {}, {}
    for k, rr in runs.items():
        rr.sort()
        t = np.array([x[0] for x in rr])
        v = np.array([x[1] for x in rr])
        d = {}
        for e in EPS_SET:
            ok = np.flatnonzero((v <= e) & (t <= B_T + 1e-9))
            d[e] = float(t[ok[0]]) if len(ok) else np.inf
        out[k] = d
        final[k] = {tt: float(_step_at(t, v, tt)) for tt in REG_T}
    return out, final


def _paired_ratio(num, den, B=4000, seed=7):
    """Ratio of means (restricted at the budget) with a seed-level (paired) bootstrap; num/den: (n,) arrays, the n
    units being vehicle draws (seeds). Returns (ratio, lo, hi, p_ge) where p_ge = bootstrap P(ratio >= 1)."""
    num, den = np.minimum(np.asarray(num, float), B_T), np.minimum(np.asarray(den, float), B_T)
    num, den = np.maximum(num, 1.0), np.maximum(den, 1.0)         # TTR 0 (prior already ready) -> 1 s floor
    rng = np.random.default_rng(seed)
    n = len(num)
    rs = []
    for _ in range(B):
        ii = rng.integers(0, n, n)
        rs.append(num[ii].mean() / den[ii].mean())
    rs = np.array(rs)
    return float(num.mean() / den.mean()), float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))


def seeds_analysis(exp, metric="primary", c2_choice=None):
    """Pre-registered seeds (hypotheses.md P1; D0029 C2 kill test) and ablations, TTR restricted at 900 s.
    P1 headroom = TTR(best fixed protocol) / TTR(regret ceiling); C2 = TTR(best non-oracle baseline) / TTR(C2).
    Best arms are picked per (family, arena) on the point estimate (restricted-mean TTR, ties by regret at 900 s),
    then held fixed inside the seed bootstrap. Family level: per seed, TTRs averaged over the 3 arenas (seed =
    vehicle draw = the bootstrap unit)."""
    ttr, fin = _ttr_table(exp, metric)
    tj_path = os.path.join(exp, "tuning.json")
    tj = json.load(open(tj_path)) if os.path.exists(tj_path) else {}
    rows_h, rows_c, rows_a = [], [], []
    verdict = {}
    for fam in FAMS:
        # C2 variant fixed per family BEFORE looking at reported seeds: lower DEV tuning objective of c2 / c2_bias
        if c2_choice:
            c2a = c2_choice
        elif fam in tj and "c2" in tj[fam] and "c2_bias" in tj[fam]:
            c2a = min(("c2", "c2_bias"), key=lambda a: tj[fam][a]["best_objective"])
        else:
            c2a = "c2_bias"
        for e in EPS_SET:
            fam_num_h, fam_den_h, fam_num_c, fam_den_c = defaultdict(list), defaultdict(list), defaultdict(list), \
                defaultdict(list)
            for an in ARENAS:
                avail = defaultdict(set)
                for k in ttr:
                    if k[0] == fam and k[1] == an:
                        avail[k[2]].add(k[3])
                vec = lambda a, ss: np.array([ttr[(fam, an, a, s_)][e] for s_ in ss])
                # candidates: arms with >= MIN_N seeds; best = lowest restricted-mean TTR on its own seeds (ties: mean
                # regret at 900 s); the paired comparison then uses the seeds both arms ran (cancelled jobs vary)
                key = lambda a: (np.mean(np.minimum(vec(a, sorted(avail[a])), B_T)),
                                 np.mean([fin[(fam, an, a, s_)][B_T] for s_ in avail[a]]))
                fixed = [a for a in FIXED if len(avail[a]) >= MIN_N]
                base = [a for a in BASE if len(avail[a]) >= MIN_N]
                if not fixed:
                    continue
                bf, bb = min(fixed, key=key), min(base, key=key)
                pair = lambda a, b: sorted(avail[a] & avail[b])
                row = dict(fam=fam, arena=an, metric=metric, eps=e, best_fixed=bf, n_best_fixed=len(avail[bf]),
                           fixed_arms_present="|".join(fixed), base_arms_present="|".join(base),
                           T_best_fixed=float(np.mean(np.minimum(vec(bf, sorted(avail[bf])), B_T))),
                           ready_best_fixed=float(np.mean(np.isfinite(vec(bf, sorted(avail[bf]))))))
                for o in ("ceiling", "ceiling_ttr", "oracle", "prior"):
                    ss = pair(bf, o)
                    if len(ss) >= MIN_N:
                        r, lo, hi = _paired_ratio(vec(bf, ss), vec(o, ss))
                        row.update({f"n_{o}": len(ss), f"T_{o}": float(np.mean(np.minimum(vec(o, ss), B_T))),
                                    f"ready_{o}": float(np.mean(np.isfinite(vec(o, ss)))),
                                    f"headroom_{o}": r, f"headroom_{o}_lo": lo, f"headroom_{o}_hi": hi})
                        p1c = "ceiling_ttr" if len(avail["ceiling_ttr"]) >= MIN_N else "ceiling"
                        if o == p1c:
                            row["p1_ceiling"] = p1c
                            for s_, x, y in zip(ss, vec(bf, ss), vec(o, ss)):
                                fam_num_h[s_].append(x)
                                fam_den_h[s_].append(y)
                rows_h.append(row)
                for o in ("c2", "c2_bias") + tuple(H12_ARMS):
                    ss = pair(bb, o)
                    if len(ss) < MIN_N:
                        continue
                    r, lo, hi = _paired_ratio(vec(bb, ss), vec(o, ss))
                    rows_c.append(dict(fam=fam, arena=an, metric=metric, eps=e, n=len(ss), best_base=bb, vs=o,
                                       c2_primary=(o == c2a), T_base=float(np.mean(np.minimum(vec(bb, ss), B_T))),
                                       T_vs=float(np.mean(np.minimum(vec(o, ss), B_T))),
                                       ready_base=float(np.mean(np.isfinite(vec(bb, ss)))),
                                       ready_vs=float(np.mean(np.isfinite(vec(o, ss)))), ratio=r, lo=lo, hi=hi))
                    if o == c2a:
                        for s_, x, y in zip(ss, vec(bb, ss), vec(o, ss)):
                            fam_num_c[s_].append(x)
                            fam_den_c[s_].append(y)
                for num_a, den_a, lab in (("c2", "c2_bias", "bias: TTR(c2 no bias)/TTR(c2_bias)"),
                                          ("c2_bias_Hmpc", "c2_bias_Hlqr", "H12: TTR(H_mpc)/TTR(H_lqr)"),
                                          ("c2_bias", "c2_bias_Hlqr", "H12: TTR(H_mean)/TTR(H_lqr)"),
                                          ("c2_bias", "c2_bias_Hmpc", "H12: TTR(H_mean)/TTR(H_mpc)")):
                    ss = pair(num_a, den_a)
                    if len(ss) >= 3:
                        r, lo, hi = _paired_ratio(vec(num_a, ss), vec(den_a, ss))
                        f9 = lambda a: float(np.mean([fin[(fam, an, a, s_)][B_T] for s_ in ss]))
                        rows_a.append(dict(fam=fam, arena=an, metric=metric, eps=e, ablation=lab, ratio=r, lo=lo,
                                           hi=hi, n=len(ss), regret900_num=f9(num_a), regret900_den=f9(den_a)))
            ss = sorted(s_ for s_ in fam_num_h if len(fam_num_h[s_]) == len(ARENAS))
            if ss:
                num = [np.mean(np.minimum(fam_num_h[s], B_T)) for s in ss]
                den = [np.mean(np.minimum(fam_den_h[s], B_T)) for s in ss]
                r, lo, hi = _paired_ratio(num, den)
                rows_h.append(dict(fam=fam, arena="ALL", metric=metric, eps=e, n=len(ss), best_fixed="per-arena",
                                   headroom_ceiling=r, headroom_ceiling_lo=lo, headroom_ceiling_hi=hi))
                verdict.setdefault(fam, {})[f"P1_headroom_eps{e}"] = (r, lo, hi)
            ss = sorted(s_ for s_ in fam_num_c if len(fam_num_c[s_]) == len(ARENAS))
            if ss:
                num = [np.mean(np.minimum(fam_num_c[s], B_T)) for s in ss]
                den = [np.mean(np.minimum(fam_den_c[s], B_T)) for s in ss]
                r, lo, hi = _paired_ratio(num, den)
                rows_c.append(dict(fam=fam, arena="ALL", metric=metric, eps=e, n=len(ss), best_base="per-arena",
                                   vs=c2a, c2_primary=True, ratio=r, lo=lo, hi=hi))
                verdict.setdefault(fam, {})[f"C2_vs_base_eps{e}"] = (r, lo, hi)
        verdict.setdefault(fam, {})["c2_variant"] = c2a
    from . import analyze as A
    sfx = "" if metric == "primary" else f"_{metric}"
    A.write_csv(os.path.join(exp, f"headroom_p1{sfx}.csv"), rows_h)
    A.write_csv(os.path.join(exp, f"c2_vs_base{sfx}.csv"), rows_c)
    A.write_csv(os.path.join(exp, f"ablations{sfx}.csv"), rows_a)
    return verdict, rows_h, rows_c, rows_a


def _git(repo):
    import subprocess
    sha = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    st = subprocess.run(["git", "-C", repo, "status", "--porcelain", "hydroid"], capture_output=True,
                        text=True).stdout
    return sha, bool(st.strip())


def diagnostics(exp):
    """Invariants of the aggregated report: equal budget / grid, credited-by-completion, incidents, decision
    latency vs the charged L_dec, regret finiteness and clipped mass, run completeness."""
    from . import analyze as A
    from . import run as R
    steps = A.load(os.path.join(exp, "results_steps.csv"))
    regs = A.load(os.path.join(exp, "results_regret.csv"))
    dec = A.load(os.path.join(exp, "decision_times.csv"))
    grid = A.load(os.path.join(exp, "results_grid.csv"))
    runs = defaultdict(list)
    for r in steps:
        runs[(r["fam"], r["arena"], int(r["seed"]), r["arm"])].append(r)
    gruns = defaultdict(list)
    for r in grid:
        gruns[(r["fam"], r["arena"], int(r["seed"]), r["arm"])].append(r)
    cred_ok, grids = True, set()
    for k, gg in gruns.items():
        st = sorted(runs[k], key=lambda r: r["step"])
        grids.add(tuple(sorted(float(g["t"]) for g in gg)))
        for g in gg:
            if st[int(g["k"])]["t"] > float(g["t"]) + 1e-9:
                cred_ok = False
    inc = {k: max(float(r["incidents"]) for r in v) for k, v in runs.items()}
    arms = sorted({k[3] for k in runs})
    expect = {a: len(FAMS) * len(ARENAS) * len(REPORT_SEEDS) for a in arms}
    have = {a: sum(1 for k in runs if k[3] == a) for a in arms}
    per = defaultdict(list)
    for r in dec:
        per[r["arm"]].append(float(r["dec_s"]))
    v = np.array([float(r["primary"]) for r in regs])
    cap = np.mean(v >= 999.0) if len(v) else np.nan
    out = dict(
        runs_per_arm=have, runs_expected_per_arm=expect,
        missing_runs={a: expect[a] - have[a] for a in arms if have[a] < expect[a]},
        equal_water_time_budget=dict(budget_s=R.BUDGET, identical_grid_all_runs=len(grids) == 1,
                                     credited_only_completed_by_grid_time=cred_ok),
        boundary_incidents_total=int(sum(inc.values())),
        boundary_incidents_by_arm={a: int(sum(x for k, x in inc.items() if k[3] == a)) for a in arms},
        decision_latency=dict(charged_s=R.L_DEC, **{a: dict(p50=float(np.median(x)), p99=float(np.percentile(x, 99)),
                                                            n=len(x), exceeds_charge_p99=bool(np.percentile(x, 99) > R.L_DEC))
                                                     for a, x in per.items() if x}),
        regret=dict(rows=len(v), nonfinite=int(np.sum(~np.isfinite(v))), frac_at_cap_1e3=float(cap),
                    by_family_frac_rel_regret_gt_1={f: float(np.mean([float(r["primary"]) > 1 for r in regs
                                                                      if r["fam"] == f])) for f in FAMS}),
    )
    return out


def finalize(exp, campaigns, cost_usd=None, notes=None):
    """provenance.json + diagnostics.json for an aggregated Q2-R2 report directory."""
    from . import genprior as G, run as R, q1regret as Q
    import jax
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sha, dirty = _git(repo)
    tj = json.load(open(os.path.join(exp, "tuning.json")))
    prov = dict(
        experiment="Q2-R2", label="exploratory; F1 truth = T0-like per D0029 (not headline-eligible)",
        git_sha=sha, dirty_hydroid=dirty, campaigns=campaigns.split(","),
        truth_tier="F1 generator truth chain (GEN-V1 named vehicles + per-seed perturbation, dissipativity guard); "
                   "identifier prior from the independent PRIOR chain (weighed M_RB, DEV300-calibrated sd)",
        vehicle_set_hash=R.vehicle_hash([G.truth_base(f) for f in FAMS]), families=FAMS, arenas=ARENAS,
        reported_seeds=REPORT_SEEDS, dev_seeds_tuning=DEV_SEEDS, tuning_arenas=["pool18x12", "basin40x25"],
        tuning_budget={f: {a: dict(n_configs=v["n_configs"], n_dev_runs=v["n_dev_runs"], best=v["best"],
                                   best_objective=v["best_objective"]) for a, v in d.items()} for f, d in tj.items()},
        budget_s=R.BUDGET, L_dec_s=R.L_DEC, eps_frozen=Q.eps(), eps_set=list(EPS_SET), recipes=list(Q.PRIMARY),
        H_R="mean(H_lqr, H_mpc) from wave hydroid-q2r2-card-1 (H12 arms: single-recipe H_R)",
        regret="frozen MVE-Q1 relative regret, primary = mean(lqr, mpc), 3 paired variants, cap 1e3, at every "
               "primitive completion; TTR = first completion with regret <= eps (restricted at 900 s)",
        cost_usd=cost_usd, jax=jax.__version__, numpy=np.__version__, notes=notes or [])
    json.dump(prov, open(os.path.join(exp, "provenance.json"), "w"), indent=1, default=str)
    diag = diagnostics(exp)
    json.dump(diag, open(os.path.join(exp, "diagnostics.json"), "w"), indent=1, default=str)
    return prov, diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cells-hyper", "hyper", "cells-tune", "tuning", "cells-report", "report",
                                     "analyze", "finalize"])
    ap.add_argument("--cost", type=float)
    ap.add_argument("--out")
    ap.add_argument("--exp", default=os.path.expanduser("~/hydroid/docs/experiments/Q2-R2"))
    ap.add_argument("--campaign")
    ap.add_argument("--arms", nargs="+")
    ap.add_argument("--truth", default="gen")
    ap.add_argument("--fams", nargs="+")
    ap.add_argument("--suite")
    ap.add_argument("--arenas", nargs="+")
    ap.add_argument("--estimator", choices=["core"])
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--all-tasks", action="store_true")
    a = ap.parse_args()
    if a.mode == "cells-hyper":
        print(cells_hyper(a.out, a.truth, all_tasks=a.all_tasks))
    elif a.mode == "hyper":
        hyper(a.campaign, a.truth)
    elif a.mode == "cells-tune":
        print(cells_tune(a.out, a.truth, arms=a.arms, all_tasks=a.all_tasks))
    elif a.mode == "tuning":
        tuning(a.campaign, a.exp, a.suite)
    elif a.mode == "cells-report":
        print(cells_report(a.exp, a.out, seeds=a.seeds or REPORT_SEEDS, arms=a.arms, truth=a.truth, fams=a.fams,
                           arenas=a.arenas, suite=a.suite, all_tasks=a.all_tasks, estimator=a.estimator))
    elif a.mode == "report":
        report(a.campaign, a.exp)    # comma-separated campaigns
    elif a.mode == "finalize":
        prov, diag = finalize(a.exp, a.campaign, a.cost)
        print(json.dumps(diag, default=str)[:3000])
    else:
        analyze(a.exp)
        for m in ("primary", "lqr", "mpc"):
            v, *_ = seeds_analysis(a.exp, m)
            print(m, json.dumps(v, default=float)[:2000])


if __name__ == "__main__":
    main()
