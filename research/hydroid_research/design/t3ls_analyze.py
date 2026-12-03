"""T3-LS analysis (docs/experiments/T3-LS/analysis_plan.json, frozen). Writes results.json + diagnostics.json."""
from __future__ import annotations

import glob
import json
import os

import numpy as np

from .structsel import _boot, _wilson
from .t3ls import BUDGETS, CLASSES, DESIGNS, EPS, ESTS, EXP, R1C, SEEDS


def load(res):
    runs = {}
    for f in glob.glob(os.path.join(res, "**", "t3ls_s*.json"), recursive=True):
        r = json.load(open(f))
        runs[(r["seed"], r["design"], float(r["budget"]))] = r
    return runs


def load_oe():
    oe = {}
    for f in glob.glob(os.path.join(R1C, "structsel_s*_uv*.json")):
        r = json.load(open(f))
        oe[(r["seed"], float(r["info"]["budget"]))] = r
    return oe


def analyze(res, exp=EXP):
    runs, oe = load(res), load_oe()
    arms, paired_aug, ls_oe, sec = {}, {}, {}, {}
    best = None
    for e in ESTS:
        for c in CLASSES:
            for d in DESIGNS:
                for b in BUDGETS:
                    ss = [s for s in SEEDS if (s, d, b) in runs]
                    if not ss:
                        continue
                    x = np.array([runs[(s, d, b)]["final"][f"{e}/{c}"] for s in ss])
                    anyr = {eps: int(sum(min(p["regret"] for p in runs[(s, d, b)]["traj"][f"{e}/{c}"]) <= eps
                                         for s in ss)) for eps in EPS}
                    k = f"{e}/{c}/{d}/{int(b)}"
                    arms[k] = dict(n=len(ss), **{f"P_ready_end_eps{eps}": _wilson(int(np.sum(x <= eps)), len(ss))
                                                 for eps in EPS},
                                   **{f"P_ready_any_eps{eps}": _wilson(anyr[eps], len(ss)) for eps in EPS},
                                   mean_final=_boot(x), median_final=_boot(x, np.median),
                                   per_seed={str(s): float(v) for s, v in zip(ss, x)})
                    if best is None or arms[k]["mean_final"][0] < arms[best]["mean_final"][0]:
                        best = k
    for e in ESTS:
        for d in DESIGNS:
            for b in BUDGETS:
                ss = [s for s in SEEDS if (s, d, b) in runs]
                dd = np.array([runs[(s, d, b)]["final"][f"{e}/aug"] - runs[(s, d, b)]["final"][f"{e}/base"] for s in ss])
                paired_aug[f"{e}/{d}/{int(b)}"] = dict(n=len(ss), mean=_boot(dd), median=_boot(dd, np.median),
                                                      n_aug_better=int(np.sum(dd < 0)), n_aug_worse=int(np.sum(dd > 0)))
    oe_ready = {}
    for c in CLASSES:
        for b in BUDGETS:
            ss = [s for s in SEEDS if (s, "uv", b) in runs and (s, b) in oe and c in oe[(s, b)]["regret"]]
            o = np.array([oe[(s, b)]["regret"][c] for s in ss])
            oe_ready[f"{c}/{int(b)}"] = dict(n=len(ss), mean=_boot(o),
                                            **{f"P_ready_eps{eps}": _wilson(int(np.sum(o <= eps)), len(ss)) for eps in EPS})
            for e in ESTS:
                x = np.array([runs[(s, "uv", b)]["final"][f"{e}/{c}"] for s in ss])
                dd = x - o
                ls_oe[f"{e}-oe/{c}/uv/{int(b)}"] = dict(n=len(ss), mean=_boot(dd), median=_boot(dd, np.median),
                                                        n_est_better=int(np.sum(dd < 0)), n_oe_better=int(np.sum(dd > 0)))
    # secondary: 1800 - 900, ls - ee, uv - protocol_ls (paired, end of budget)
    for e in ESTS:
        for c in CLASSES:
            for d in DESIGNS:
                ss = [s for s in SEEDS if (s, d, 900.0) in runs and (s, d, 1800.0) in runs]
                dd = np.array([runs[(s, d, 1800.0)]["final"][f"{e}/{c}"] - runs[(s, d, 900.0)]["final"][f"{e}/{c}"]
                               for s in ss])
                sec[f"1800-900/{e}/{c}/{d}"] = dict(n=len(ss), mean=_boot(dd))
            for b in BUDGETS:
                ss = [s for s in SEEDS if (s, "uv", b) in runs and (s, "protocol_ls", b) in runs]
                dd = np.array([runs[(s, "uv", b)]["final"][f"{e}/{c}"] - runs[(s, "protocol_ls", b)]["final"][f"{e}/{c}"]
                               for s in ss])
                sec[f"uv-protocol_ls/{e}/{c}/{int(b)}"] = dict(n=len(ss), mean=_boot(dd))
    for c in CLASSES:
        for d in DESIGNS:
            for b in BUDGETS:
                ss = [s for s in SEEDS if (s, d, b) in runs]
                dd = np.array([runs[(s, d, b)]["final"][f"ls/{c}"] - runs[(s, d, b)]["final"][f"ee/{c}"] for s in ss])
                sec[f"ls-ee/{c}/{d}/{int(b)}"] = dict(n=len(ss), mean=_boot(dd), n_ls_better=int(np.sum(dd < 0)))
    th = {}
    for e in ESTS:
        for d in DESIGNS:
            for b in BUDGETS:
                ss = [s for s in SEEDS if (s, d, b) in runs]
                y = np.array([runs[(s, d, b)]["theta_aug"][e]["Y_uv"] for s in ss])
                nr = np.array([runs[(s, d, b)]["theta_aug"][e]["N_ur"] for s in ss])
                if len(ss):
                    th[f"{e}/{d}/{int(b)}"] = dict(Y_uv_median=float(np.median(y)), Y_uv_range=[float(y.min()), float(y.max())],
                                                  N_ur_median=float(np.median(nr)))
    reach = {k: v["P_ready_end_eps0.2"][0] for k, v in arms.items()}
    kmax = max(reach, key=reach.get)
    lowest = arms[best]["mean_final"][0]
    if reach[kmax] >= 0.25:
        verdict = "estimator-limited"
    elif lowest >= 0.40:
        verdict = "model-form/data-limited even with LS"
    else:
        verdict = "inconclusive"
    rule = dict(max_P_ready_end_eps02=reach[kmax], arm_max=kmax, lowest_mean_final=lowest, arm_lowest=best,
                max_P_ready_any_eps02=max(v["P_ready_any_eps0.2"][0] for v in arms.values()), verdict=verdict)
    out = dict(n_cells=len(runs), arms=arms, paired_aug_minus_base=paired_aug, est_minus_oe=ls_oe, oe_r1c=oe_ready,
               secondary=sec, theta_aug=th, rule=rule)
    os.makedirs(exp, exist_ok=True)
    json.dump(out, open(os.path.join(exp, "results.json"), "w"), indent=1, default=float)
    # diagnostics (plan invariants)
    own = max((r["own_ls_max_absdiff"] for r in runs.values()), default=np.nan)
    match = []
    for (s, d, b), r in runs.items():
        if d == "uv" and (s, b) in oe:
            o = oe[(s, b)]["info"]
            match.append(dict(seed=s, budget=b, water_diff=abs(r["water_s"] - o["water_s"]),
                              nprim_equal=r["n_steps"] - sum("bollard" in p for p in r["prims"]) == o["n_prims"]))
    fin = all(np.isfinite(v) for r in runs.values() for v in r["final"].values())
    missing = [f"{s}/{d}/{int(b)}" for s in SEEDS for d in DESIGNS for b in BUDGETS if (s, d, b) not in runs]
    diag = dict(n_cells=len(runs), missing=missing, own_ls_max_absdiff=own, own_ls_ok=bool(own <= 1e-8),
                uv_data_match_r1c=dict(n=len(match), max_water_diff=max((m["water_diff"] for m in match), default=None),
                                       all_water_equal=bool(all(m["water_diff"] < 1e-6 for m in match)),
                                       nprim_equal_all=bool(all(m["nprim_equal"] for m in match)), rows=match),
                regret_finite=bool(fin),
                hyper_sources=sorted({r["hyper_source"] for r in runs.values()}),
                wall_s=dict(mean=float(np.mean([r["wall"]["total"] for r in runs.values()])) if runs else None,
                            max=float(np.max([r["wall"]["total"] for r in runs.values()])) if runs else None))
    diag["all_pass"] = bool(not missing and diag["own_ls_ok"] and diag["uv_data_match_r1c"]["all_water_equal"] and fin)
    json.dump(diag, open(os.path.join(exp, "diagnostics.json"), "w"), indent=1, default=float)
    return dict(rule=rule, diagnostics_pass=diag["all_pass"])
