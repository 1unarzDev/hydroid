"""MPC-WAVE (owner item 6, scope test): one MPC design wave on the F1b ROV, protocol_ls vs the clairvoyant ceiling_ttr.

Pre-registered plan: docs/experiments/MPC-WAVE/analysis_plan.json (frozen before any non-DEV run).

  python -m hydroid_research.design.mpcwave cells --out /tmp/mpcwave/cells.json [--seeds 640-659]
  python -m hydroid_research.design.q2f1b submit --cells C --campaign hydroid-mpcwave-1 --est S --mem-gb G --purpose P --go
  python -m hydroid_research.design.mpcwave collect --res RESULTS_DIR      # -> docs/experiments/MPC-WAVE/runs.json
  python -m hydroid_research.design.mpcwave analyze                          # -> results.json

Same runner (cluster_runner report) and arms as Q2-F1B / REV-WAVES; switches only: recipe_hyper (the Q1-F1B frozen
M* MPC hyperparameters, mpcwave_recipe_hyper_F1b.json), regret recipes ["mpc", "lqr"] (MPC = primary, LQR =
secondary on the same estimated cards), ceiling_ttr h = {"recipes": ["mpc"]} (its selection objective is MPC regret).
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from .revwaves import wilson, boot, boot_ratio, ttr, hyst, single_reex

HYD = os.path.expanduser("~/hydroid")
EXP = os.path.join(HYD, "docs", "experiments", "MPC-WAVE")
SEEDS = list(range(640, 660))
DEV_SEED = 1000
ARENA = "pool18x12"
B = 900.0
EPS = (0.05, 0.1, 0.2, 0.3)
H = {"ceiling_ttr": {"recipes": ["mpc"]},
     "protocol_ls": {"amp_scale": 0.6, "t_on": 3.0, "rotations": True}}     # Q2-F1B DEV-best, not re-tuned
COMMON = dict(fam="rov", truth="F1b", tasks=["step", "eight"], suite=["step", "eight"], recipes=["mpc", "lqr"],
              estimator="core", recipe_hyper="mpcwave_recipe_hyper_F1b.json", budget=B)


def cells(out, seeds=SEEDS, est_ceiling=3600, est_ls=900):
    cs = []
    for s in seeds:
        for i, a in enumerate(("ceiling_ttr", "protocol_ls")):
            cs.append(dict(mode="report", arena=ARENA, seed=s, arm=a, h=H[a], with_prior=(i == 0),
                           est=est_ceiling if a == "ceiling_ttr" else est_ls, **COMMON))
    json.dump(cs, open(out, "w"), indent=1)
    return len(cs)


def collect(res_dirs, out=None):
    runs, prior = {}, {}
    for rd in res_dirs:
        for f in glob.glob(os.path.join(rd, "**", "arm_*.json"), recursive=True):
            d = json.load(open(f))
            runs[f'{d["arm"]}|{d["seed"]}'] = dict(
                arm=d["arm"], seed=d["seed"], t=[x["t"] for x in d["regret"]], mpc=[x["mpc"] for x in d["regret"]],
                lqr=[x["lqr"] for x in d["regret"]], mpc_clipfrac=[x.get("mpc_clipfrac") for x in d["regret"]],
                wall_s=d["wall_s"], n_prims=len(d["log"]) - 1, incidents=len(d.get("incidents") or []),
                dec_p99=float(np.percentile(d["dec_s"], 99)) if d.get("dec_s") else None,
                hyper_source=d.get("hyper_source"), truth=d.get("truth"),
                nonfinite=int(sum(1 for x in d["regret"] for k in ("mpc", "lqr") if x.get(k) is None)))
        for f in glob.glob(os.path.join(rd, "**", "prior_*.json"), recursive=True):
            d = json.load(open(f))
            s = int(os.path.basename(f).split("_s")[-1].split(".")[0])
            prior[str(s)] = dict(prior_mpc=d["prior"].get("mpc"), prior_lqr=d["prior"].get("lqr"),
                                 star_mpc=d["phi_star_mask"].get("mpc"), star_lqr=d["phi_star_mask"].get("lqr"))
    o = dict(runs=runs, prior=prior)
    json.dump(o, open(out or os.path.join(EXP, "runs.json"), "w"))
    return o


def _tv(r, key):
    t, v = np.asarray(r["t"], float), np.asarray([np.inf if x is None else x for x in r[key]], float)
    m = t <= B + 1e-9
    return t[m], v[m]


def _at(t, v, tt):
    k = np.flatnonzero(t <= tt + 1e-9)
    return float(v[k[-1]])


def arm_block(trajs):
    n = len(trajs)
    out = dict(n=n)
    for e in EPS:
        T = np.array([ttr(t, v, e) for t, v in trajs])
        rm = np.maximum(np.minimum(T, B), 1.0)
        fin = np.array([v[-1] for t, v in trajs])
        hy = [hyst(t, v, e) for t, v in trajs]
        sr = [single_reex(t, v, e) for t, v in trajs]
        nc = sum(h is not None for h in hy)
        out[f"eps{e}"] = dict(ready_by_900=wilson(int(np.isfinite(T).sum()), n), rmst=boot(rm),
                              ready_at_end=wilson(int(np.sum(fin <= e)), n), n_crossed=nc,
                              hyst_reexceed_of_crossed=wilson(sum(bool(h) for h in hy if h is not None), nc),
                              single_reexceed_of_crossed=wilson(sum(bool(h) for h in sr if h is not None), nc),
                              median_ttr=float(np.median(T)))
    for tt in (0.0, 300.0, 600.0, 900.0):
        x = np.array([_at(t, v, tt) for t, v in trajs])
        out[f"regret{int(tt)}"] = dict(mean=boot(x), median=float(np.median(x)))
    fin = np.array([v[-1] for t, v in trajs])
    out["final_regret"] = dict(mean=boot(fin), median=boot(fin, np.median), max=float(np.max(fin)))
    return out


def analyze(exp=EXP):
    D = json.load(open(os.path.join(exp, "runs.json")))
    by = {}
    for r in D["runs"].values():
        by.setdefault(r["arm"], {})[r["seed"]] = r
    arms = ("protocol_ls", "ceiling_ttr")
    seeds = sorted(set.intersection(*[set(by.get(a, {})) for a in arms]))
    res = dict(plan_sha=open(os.path.join(exp, "plan_freeze.sha256")).read().split()[0], seeds=seeds, n=len(seeds),
               primary_recipe="mpc", per_arm={}, per_arm_lqr_secondary={}, contrasts={})
    for a in arms:
        res["per_arm"][a] = arm_block([_tv(by[a][s], "mpc") for s in seeds])
        res["per_arm_lqr_secondary"][a] = arm_block([_tv(by[a][s], "lqr") for s in seeds])
    pr = [D["prior"][str(s)] for s in seeds if str(s) in D["prior"]]
    if pr:
        res["prior"] = {k: boot([p[k] for p in pr]) for k in ("prior_mpc", "prior_lqr", "star_mpc", "star_lqr")}
    for key in ("mpc", "lqr"):
        cs = {}
        for e in EPS:
            Tn = [min(max(ttr(*_tv(by["protocol_ls"][s], key), e), 1.0), B) for s in seeds]
            Td = [min(max(ttr(*_tv(by["ceiling_ttr"][s], key), e), 1.0), B) for s in seeds]
            cs[f"P1@eps{e}"] = dict(rmst_ratio=boot_ratio(Tn, Td), cens=[float(np.mean(np.array(Tn) >= B)),
                                                                          float(np.mean(np.array(Td) >= B))],
                                    censoring_dominated=bool(np.mean(np.array(Tn) >= B) > 0.5 and
                                                             np.mean(np.array(Td) >= B) > 0.5))
        fn = np.array([_tv(by["protocol_ls"][s], key)[1][-1] for s in seeds])
        fd = np.array([_tv(by["ceiling_ttr"][s], key)[1][-1] for s in seeds])
        cs["final_regret_ratio_ls_over_ceiling"] = boot_ratio(fn + 1e-9, fd + 1e-9)
        cs["final_regret_diff_ls_minus_ceiling"] = boot(fn - fd)
        res["contrasts"][key] = cs
    # protocol_ls plateau: paired change in final regret 900 - 600 s (MPC)
    d = np.array([_tv(by["protocol_ls"][s], "mpc")[1][-1] - _at(*_tv(by["protocol_ls"][s], "mpc"), 600.0)
                  for s in seeds])
    res["protocol_ls_plateau_900_minus_600"] = dict(mean=boot(d), n_better=int(np.sum(d < 0)), n_worse=int(np.sum(d > 0)))
    res["comparison_rules"] = rules(res)
    json.dump(res, open(os.path.join(exp, "results.json"), "w"), indent=1, default=float)
    return res


def rules(res):
    """Pre-registered LQR-vs-MPC reading per metric (analysis_plan.json "comparison_rules")."""
    pl, ce = res["per_arm"]["protocol_ls"], res["per_arm"]["ceiling_ttr"]
    p1 = res["contrasts"]["mpc"]["P1@eps0.1"]["rmst_ratio"]
    fr = pl["final_regret"]["mean"]
    pc = res["protocol_ls_plateau_900_minus_600"]["mean"]
    out = {}
    out["plateau"] = dict(
        mpc_protocol_ls_final_regret=fr, mpc_ready_at_end_eps0p1=pl["eps0.1"]["ready_at_end"][0], paired_900_600=pc,
        holds=bool(fr[0] > 0.1 and pl["eps0.1"]["ready_at_end"][0] <= 0.30 and pc[1] <= 0.02),
        same_level_as_lqr_0p19=bool(fr[1] <= 0.19 <= fr[2]))
    r, h = ce["eps0.1"]["ready_by_900"][0], ce["eps0.1"]["hyst_reexceed_of_crossed"][0]
    out["ceiling_reaches_then_loses"] = dict(ready_by_900=r, hyst_of_crossed=h,
                                             ready_at_end=ce["eps0.1"]["ready_at_end"][0],
                                             holds=bool(r >= 0.5 and h == h and h >= 0.5))
    out["headroom"] = dict(P1=p1, holds_point_ge_1p3=bool(p1[0] >= 1.3), confirmed_lb_ge_1p3=bool(p1[1] >= 1.3),
                           overlaps_lqr_ci_1p19_1p81=bool(p1[1] <= 1.81 and p1[2] >= 1.19),
                           no_headroom_ci_includes_1=bool(p1[1] <= 1.0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cells", "collect", "analyze"])
    ap.add_argument("--out")
    ap.add_argument("--seeds")
    ap.add_argument("--est-ceiling", type=int, default=3600)
    ap.add_argument("--res", nargs="+")
    a = ap.parse_args()
    if a.mode == "cells":
        sd = SEEDS
        if a.seeds:
            lo, hi = map(int, a.seeds.split("-"))
            sd = list(range(lo, hi + 1))
        print(cells(a.out, sd, a.est_ceiling))
    elif a.mode == "collect":
        o = collect(a.res)
        print(len(o["runs"]), "runs", len(o["prior"]), "prior")
    else:
        print(json.dumps(analyze()["comparison_rules"], indent=1, default=float))


if __name__ == "__main__":
    raise SystemExit(main())
