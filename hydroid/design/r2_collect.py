"""Q2-R2: build cluster wave cells and aggregate cluster artifacts into docs/experiments/Q2-R2.

  python -m hydroid.design.r2_collect cells-tune   --out /tmp/q2r2/tune_cells.json
  python -m hydroid.design.r2_collect tuning       --campaign hydroid-q2r2-tune-1 --exp docs/experiments/Q2-R2
  python -m hydroid.design.r2_collect cells-report --exp docs/experiments/Q2-R2 --out /tmp/q2r2/report_cells.json
  python -m hydroid.design.r2_collect report       --campaign hydroid-q2r2-report-1 --exp docs/experiments/Q2-R2
  python -m hydroid.design.r2_collect analyze      --exp docs/experiments/Q2-R2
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
TUNED = ["protocol", "multisine", "random", "ljung_D", "ljung_HR", "rhD", "rhD_HR", "c2", "c2_bias"]
UNTUNED = ["oracle", "ceiling"]
BASE = ["protocol", "multisine", "random", "ljung_D", "ljung_HR", "rhD", "rhD_HR"]
DEV_SEEDS = [1000, 1001, 1002]
REPORT_SEEDS = list(range(20))
REG_T = (150.0, 300.0, 450.0, 600.0, 750.0, 900.0)


def _artifacts(campaign, name):
    return sorted(glob.glob(os.path.join(ROOT, campaign, "results", "*", "artifacts", name)))


def cells_tune(out):
    from . import baselines as BL
    cells = []
    for fam in FAMS:
        for arm in TUNED:
            grid = BL.FIN_MULTISINE if (arm == "multisine" and fam == "torpedo") else BL.HYPER_GRIDS[arm]
            for i, h in enumerate(grid):
                cells.append(dict(mode="tune", fam=fam, arm=arm, h_index=i, h=h, dev_seeds=DEV_SEEDS,
                                  arenas=["pool18x12", "basin40x25"]))
    json.dump(cells, open(out, "w"), indent=1)
    return len(cells)


def tuning(campaign, exp):
    ev = defaultdict(list)
    for f in _artifacts(campaign, "tune.json"):
        d = json.load(open(f))
        c = d["cell"]
        ev[(c["fam"], c["arm"])].append(dict(h_index=c["h_index"], h=c["h"], objective=d["objective"],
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


def cells_report(exp, out, seeds=REPORT_SEEDS):
    tj = json.load(open(os.path.join(exp, "tuning.json")))
    cells = []
    for fam in FAMS:
        arms = {a: tj[fam][a]["best"] for a in TUNED}
        arms.update({a: None for a in UNTUNED})
        for an in ARENAS:
            for s in seeds:
                cells.append(dict(mode="report", fam=fam, arena=an, seed=s, arms=arms))
    json.dump(cells, open(out, "w"), indent=1)
    return len(cells)


def report(campaign, exp):
    from .run import write_csv
    grid, steps, dec, regs, prior = [], [], [], [], []
    for f in _artifacts(campaign, "arm_*.json"):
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
    for f in _artifacts(campaign, "prior_*.json"):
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


def analyze(exp):
    from . import analyze as A
    from .q1regret import eps as q1eps
    EPS = q1eps()
    regs = A.load(os.path.join(exp, "results_regret.csv"))
    prior = A.load(os.path.join(exp, "results_prior.csv"))
    by = defaultdict(dict)
    for r in regs:
        by[(r["fam"], r["arena"], r["arm"], r["t"])][int(r["seed"])] = r
    pri = defaultdict(dict)
    for r in prior:
        pri[(r["fam"], r["arena"])][int(r["seed"])] = r
    cells = sorted({(r["fam"], r["arena"]) for r in regs})
    arms = [a for a in TUNED + UNTUNED if any(k[2] == a for k in by)]
    summ, paired, ttr = [], [], []
    for fam, an in cells:
        P0 = pri[(fam, an)]
        for metric in ("primary", "lqr", "mpc"):
            for lab, col in (("prior", f"prior_{metric}"), ("phi_star_mask", f"star_{metric}")):
                x = [P0[s][col] for s in sorted(P0)]
                m, lo, hi = _boot_mean(x)
                summ.append(dict(fam=fam, arena=an, metric=metric, arm=lab, t=0.0, n=len(x), mean=m, lo=lo, hi=hi,
                                 median=float(np.median(x)), frac_ready=float(np.mean(np.array(x) <= EPS))))
            for t in REG_T:
                for arm in arms:
                    d = by.get((fam, an, arm, t), {})
                    if not d:
                        continue
                    x = [d[s][metric] for s in sorted(d)]
                    m, lo, hi = _boot_mean(x)
                    summ.append(dict(fam=fam, arena=an, metric=metric, arm=arm, t=t, n=len(x), mean=m, lo=lo, hi=hi,
                                     median=float(np.median(x)), frac_ready=float(np.mean(np.array(x) <= EPS))))
                base = [a for a in BASE if (fam, an, a, t) in by]
                if not base:
                    continue
                means = {a: np.mean([by[(fam, an, a, t)][s][metric] for s in by[(fam, an, a, t)]]) for a in base}
                bb = min(means, key=means.get)
                for o in ("c2", "c2_bias", "oracle", "ceiling"):
                    if (fam, an, o, t) not in by:
                        continue
                    ss = sorted(set(by[(fam, an, o, t)]) & set(by[(fam, an, bb, t)]))
                    xb = np.array([by[(fam, an, bb, t)][s][metric] for s in ss])
                    xo = np.array([by[(fam, an, o, t)][s][metric] for s in ss])
                    r, lo, hi = _ratio_ci(xb, xo)
                    paired.append(dict(fam=fam, arena=an, metric=metric, t=t, best_baseline=bb, vs=o,
                                       base_mean=float(xb.mean()), ours_mean=float(xo.mean()), ratio=r, lo=lo, hi=hi,
                                       n=len(ss)))
            # time to readiness at eps (150 s grid; inf = not ready within the budget); median over seeds
            for arm in arms:
                T_ = []
                for s in sorted(P0):
                    if P0[s][f"prior_{metric}"] <= EPS:
                        T_.append(0.0)
                        continue
                    hit = [t for t in REG_T if s in by.get((fam, an, arm, t), {})
                           and by[(fam, an, arm, t)][s][metric] <= EPS]
                    T_.append(min(hit) if hit else np.inf)
                T_ = np.array(T_)
                ttr.append(dict(fam=fam, arena=an, metric=metric, arm=arm, eps=EPS, T_median=float(np.median(T_)),
                                frac_ready_by_900=float(np.mean(np.isfinite(T_))), n=len(T_)))
    A.write_csv(os.path.join(exp, "summary.csv"), summ)
    A.write_csv(os.path.join(exp, "paired.csv"), paired)
    A.write_csv(os.path.join(exp, "ttr.csv"), ttr)
    print("summary rows", len(summ), "paired", len(paired), "ttr", len(ttr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cells-tune", "tuning", "cells-report", "report", "analyze"])
    ap.add_argument("--out")
    ap.add_argument("--exp", default=os.path.expanduser("~/hydroid/docs/experiments/Q2-R2"))
    ap.add_argument("--campaign")
    a = ap.parse_args()
    if a.mode == "cells-tune":
        print(cells_tune(a.out))
    elif a.mode == "tuning":
        tuning(a.campaign, a.exp)
    elif a.mode == "cells-report":
        print(cells_report(a.exp, a.out))
    elif a.mode == "report":
        report(a.campaign, a.exp)
    else:
        analyze(a.exp)


if __name__ == "__main__":
    main()
