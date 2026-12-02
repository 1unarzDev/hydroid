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
TUNED = ["protocol", "protocol_ls", "multisine", "random", "ljung_D", "ljung_HR", "rhD", "rhD_HR", "c2", "c2_bias"]
UNTUNED = ["oracle", "ceiling"]
BASE = ["protocol", "protocol_ls", "multisine", "random", "ljung_D", "ljung_HR", "rhD", "rhD_HR"]
EPS_SET = (0.05, 0.1, 0.2, 0.3)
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


def cells_report(exp, out, seeds=REPORT_SEEDS, arms=None, truth="gen"):
    """One job per (family, arena, seed, arm); the first arm of each (family, arena, seed) also writes the prior."""
    arms = arms or (TUNED + UNTUNED)
    tp = os.path.join(exp, "tuning.json")
    tj = json.load(open(tp)) if any(a in TUNED for a in arms) else {}
    cells = []
    for fam in FAMS:
        for an in ARENAS:
            for s in seeds:
                for i, a in enumerate(arms):
                    h = tj[fam][a]["best"] if a in TUNED else None
                    cells.append(dict(mode="report", fam=fam, arena=an, seed=s, arm=a, h=h, truth=truth,
                                      with_prior=(i == 0)))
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
    arms = [a for a in TUNED + UNTUNED if any(k[2] == a for k in runs)]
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
                    ss = [s for s in seeds if (o, s) in val]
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
                ss = [s for s in seeds if (o, s) in area]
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cells-tune", "tuning", "cells-report", "report", "analyze"])
    ap.add_argument("--out")
    ap.add_argument("--exp", default=os.path.expanduser("~/hydroid/docs/experiments/Q2-R2"))
    ap.add_argument("--campaign")
    ap.add_argument("--arms", nargs="+")
    ap.add_argument("--truth", default="gen")
    a = ap.parse_args()
    if a.mode == "cells-tune":
        print(cells_tune(a.out))
    elif a.mode == "tuning":
        tuning(a.campaign, a.exp)
    elif a.mode == "cells-report":
        print(cells_report(a.exp, a.out, arms=a.arms, truth=a.truth))
    elif a.mode == "report":
        report(a.campaign, a.exp)    # comma-separated campaigns
    else:
        analyze(a.exp)


if __name__ == "__main__":
    main()
