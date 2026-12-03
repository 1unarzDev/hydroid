"""GENX-G0 analysis (pre-registered rule, docs/experiments/GENX-G0/analysis_plan.json).

  python -m hydroid_research.bench.genx_g0_analyze RESULTS_DIR [RESULTS_DIR ...] OUT.json

RESULTS_DIR: collected job results (any depth) holding draw_*.json and ep_*.csv files. Per draw (unit) and task x
recipe: J_m = mean cost over the eval variants; relative differences per draw against the same draw's M* cost
  d_m = (J_m - J_oracle) / J_oracle              (m = oracle_mask, phistar, prior)
  g   = (J_nomodel - J_oracle,b) / J_oracle,b    (b = primary recipe with the lowest cell-mean M* cost on the task)
Over the cell's valid draws (n <= 8): mean and two-sided 95 % t-interval. Frozen Q1 rule (D0028 + D0029):
  prior     lo95(d_prior) >= 3 eps = 0.3               (Holm over task x recipe within the cell, alpha_FW 0.05)
  no-model  lo95(g) > eps = 0.1                        (Holm over the same keys)
  floor     oracle_mask regret = max(mean d_mask, 0) <= eps / 3 (point estimate, frozen); CI reported
  qualifies = Holm-prior AND Holm-no-model AND floor
Marginal (reproducibility guard): any of |floor - eps/3|, |lo95 prior - 0.3|, |lo95 gap - 0.1| within 10 % of its
threshold. Cells with fewer than MIN_DRAWS valid draws are 'insufficient' (not qualified).
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

from hydroid_research.bench.q1b_analyze import holm, p_above, tci

EPS = 0.10
MIN_DRAWS = 4
PRIMARY = ("lqr",)
SECONDARY = ("mpc",)
CELLS = [("rov", l) for l in ("vectored6", "heavy8", "eps6", "simple4", "red10")] + \
    [("torpedo", "stern"), ("mono", "twin"), ("mono", "diff_bow"), ("multi", "x4"), ("multi", "twin")]


def load(dirs):
    """Draw records and episode costs. Every job builds its draw independently; a job whose draw record (bollard force,
    V_max) differs from the draw's LQR-job record evaluated a different vehicle (cross-process generator
    nondeterminism, GENX-G0 diagnostics) and its episode rows are dropped (listed in load.mismatched)."""
    jobs = []
    for d in dirs:
        for jd in sorted(glob.glob(os.path.join(d, "*", "artifacts"))):
            recs = [json.load(open(f)) for f in glob.glob(os.path.join(jd, "draw_*.json"))]
            eps = glob.glob(os.path.join(jd, "ep_*.csv"))
            if recs or eps:
                jobs.append((jd, recs, eps))
    fp = lambda x: None if x.get("excluded") or not x.get("capabilities") else \
        (round(x["capabilities"]["F_surge"], 6), round(x["capabilities"]["V_max"], 6))
    ref = {}
    for jd, recs, eps in jobs:            # reference = the LQR (+nomodel) job of the draw
        for x in recs:
            if "lqr" in (x.get("cell", {}).get("recipes") or []):
                ref[(x["family"], x["layout"], int(x["seed"]))] = fp(x)
    draws, rows, load.mismatched = {}, [], []
    for jd, recs, eps in jobs:
        bad = False
        for x in recs:
            k = (x["family"], x["layout"], int(x["seed"]))
            if k in ref and fp(x) != ref[k]:
                bad = True
                load.mismatched.append(dict(job=os.path.basename(os.path.dirname(jd)), draw="/".join(map(str, k)),
                                            part=x.get("cell", {}).get("part"), fingerprint=fp(x), lqr_job=ref[k]))
                continue
            prev = draws.get(k)
            if prev is None or ("lqr" in (x.get("cell", {}).get("recipes") or []) and
                                "lqr" not in (prev.get("cell", {}).get("recipes") or [])):
                units = dict(prev.get("units", {})) if prev else {}
                draws[k] = dict(x)
                draws[k]["units"] = dict(units, **x.get("units", {}))
            else:                                    # several parts (jobs) of one draw: merge units
                prev.setdefault("units", {}).update(x.get("units", {}))
        if bad:
            continue
        for f in eps:
            rows += list(csv.DictReader(open(f)))
    J = defaultdict(dict)        # (fam, lay, seed, task, recipe, model) -> {eval seed: cost}
    nf = defaultdict(int)
    for r in rows:
        k = (r["family"], r["layout"], int(r["seed_draw"]), r["task"], r["recipe"], r["model"])
        J[k][int(r["seed"])] = float(r["cost"])
        nf[k] += r["nonfinite"] in ("True", "true", "1")
    return draws, J, nf


def _mean(J, k):
    v = J.get(k)
    return float(np.mean(list(v.values()))) if v else np.nan


def stats(x):
    x = np.asarray([y for y in x if np.isfinite(y)], float)
    if len(x) < 2:
        return dict(mean=float(x.mean()) if len(x) else np.nan, lo=np.nan, hi=np.nan, n=int(len(x)))
    m, lo, hi = tci(x)
    return dict(mean=m, lo=lo, hi=hi, n=int(len(x)))


def near(val, thr):
    return bool(np.isfinite(val) and abs(val - thr) <= 0.1 * thr)


def analyze(draws, J, nf):
    out = dict(cells={}, exclusions=[], matrix=[])
    for fam, lay in CELLS:
        ds = sorted(s for (f, l, s) in draws if (f, l) == (fam, lay))
        excl = [s for s in ds if draws[(fam, lay, s)].get("excluded")]
        valid = [s for s in ds if s not in excl]
        out["exclusions"] += [dict(family=fam, layout=lay, seed=s, check=draws[(fam, lay, s)]["top_speed_check"])
                              for s in excl]
        tasks = sorted({k[3] for k in J if k[:2] == (fam, lay)})
        recs = [r for r in PRIMARY + SECONDARY if any(k[:2] == (fam, lay) and k[4] == r for k in J)]
        cls = sorted({draws[(fam, lay, s)]["capabilities"]["cls"] for s in valid}) if valid else []
        cell = dict(family=fam, layout=lay, draws=ds, excluded=excl, valid=valid, n_valid=len(valid), cls=cls,
                    tasks={}, insufficient=len(valid) < MIN_DRAWS)
        # per task: best primary recipe by cell-mean M* cost (for the no-model gap)
        unit = {}
        for t in tasks:
            # draws that ran the task (infeasible-task draws are left out of the task's statistics)
            dt = [s for s in valid if np.isfinite(_mean(J, (fam, lay, s, t, "lqr", "oracle")))]
            prim = [r for r in recs if dt and all(np.isfinite(_mean(J, (fam, lay, s, t, r, "oracle"))) for s in dt)]
            best = min(prim, key=lambda r: np.mean([_mean(J, (fam, lay, s, t, r, "oracle")) for s in dt])) \
                if prim else None
            gvec = []
            for s in dt:
                jn = _mean(J, (fam, lay, s, t, "nomodel", "nomodel"))
                jb = _mean(J, (fam, lay, s, t, best, "oracle")) if best else np.nan
                gvec.append((jn - jb) / jb)
            gs = stats(gvec)
            gs["p"] = p_above(np.asarray([x for x in gvec if np.isfinite(x)]), EPS) if gs["n"] > 1 else 1.0
            gs["best"] = best
            for r in recs:
                d = {}
                for m in ("oracle_mask", "phistar", "prior"):
                    vec = []
                    for s in valid:
                        jo = _mean(J, (fam, lay, s, t, r, "oracle"))
                        jm = _mean(J, (fam, lay, s, t, r, m))
                        vec.append((jm - jo) / jo)
                    d[m] = stats(vec)
                    d[m]["per_draw"] = [float(x) for x in vec]
                    d[m]["n_nonfinite_eps"] = int(sum(nf[(fam, lay, s, t, r, m)] for s in valid))
                pr = np.asarray([x for x in d["prior"]["per_draw"] if np.isfinite(x)])
                d["prior"]["p3"] = p_above(pr, 3 * EPS) if len(pr) > 1 else 1.0
                unit[(t, r)] = dict(d=d, gap=gs)
        # Holm within the cell over task x recipe (primary and secondary recipes together, as Q1 did over lqr x mpc)
        pa = {k: u["d"]["prior"]["p3"] for k, u in unit.items()}
        pb = {k: u["gap"]["p"] for k, u in unit.items()}
        ra, aa = holm(pa) if pa else ({}, {})
        rb, ab = holm(pb) if pb else ({}, {})
        for (t, r), u in unit.items():
            d, gs = u["d"], u["gap"]
            floor = max(d["oracle_mask"]["mean"], 0.0) if np.isfinite(d["oracle_mask"]["mean"]) else np.inf
            if d["oracle_mask"]["n_nonfinite_eps"]:
                floor = np.inf
            prior_ok_unc = bool(np.isfinite(d["prior"]["lo"]) and d["prior"]["lo"] >= 3 * EPS)
            gap_ok_unc = bool(np.isfinite(gs["lo"]) and gs["lo"] > EPS)
            floor_ok = bool(floor <= EPS / 3)
            q = bool(ra.get((t, r)) and rb.get((t, r)) and floor_ok and not cell["insufficient"] and d["prior"]["n"] >= MIN_DRAWS)
            marg = dict(floor=near(floor, EPS / 3), prior=near(d["prior"]["lo"], 3 * EPS), gap=near(gs["lo"], EPS))
            row = dict(family=fam, layout=lay, task=t, recipe=r, role="primary" if r in PRIMARY else "secondary",
                       n_draws=d["prior"]["n"], floor=floor, floor_ci=[d["oracle_mask"]["lo"], d["oracle_mask"]["hi"]],
                       phistar_regret=max(d["phistar"]["mean"], 0.0) if np.isfinite(d["phistar"]["mean"]) else np.nan,
                       phistar_ci=[d["phistar"]["lo"], d["phistar"]["hi"]],
                       prior_regret=d["prior"]["mean"], prior_ci=[d["prior"]["lo"], d["prior"]["hi"]],
                       nomodel_gap=gs["mean"], gap_ci=[gs["lo"], gs["hi"]], gap_vs=gs["best"],
                       p_prior_holm=aa.get((t, r)), p_gap_holm=ab.get((t, r)),
                       prior_ok=bool(ra.get((t, r))), gap_ok=bool(rb.get((t, r))), floor_ok=floor_ok,
                       prior_ok_uncorrected=prior_ok_unc, gap_ok_uncorrected=gap_ok_unc,
                       qualifies=q, marginal=bool(any(marg.values())), marginal_which=[k for k, v in marg.items() if v],
                       nonfinite_eps={m: d[m]["n_nonfinite_eps"] for m in d},
                       per_draw=dict(prior=d["prior"]["per_draw"], oracle_mask=d["oracle_mask"]["per_draw"],
                                     phistar=d["phistar"]["per_draw"]))
            out["matrix"].append(row)
            cell["tasks"].setdefault(t, {})[r] = row
        cell["infeasible"] = {s: draws[(fam, lay, s)].get("infeasible_tasks", []) for s in valid
                              if draws[(fam, lay, s)].get("infeasible_tasks")}
        cell["qualified_tasks_lqr"] = sorted(t for t, rr in cell["tasks"].items() if rr.get("lqr", {}).get("qualifies"))
        cell["qualified_tasks_mpc"] = sorted(t for t, rr in cell["tasks"].items() if rr.get("mpc", {}).get("qualifies"))
        cell["qualifies"] = bool(cell["qualified_tasks_lqr"] or cell["qualified_tasks_mpc"])
        cell["marginal_tasks"] = sorted({(t) for t, rr in cell["tasks"].items() for r, x in rr.items()
                                         if x["qualifies"] and x["marginal"]})
        out["cells"][f"{fam}/{lay}"] = cell
    return out


def main(argv=None):
    a = argv or sys.argv[1:]
    draws, J, nf = load(a[:-1])
    res = analyze(draws, J, nf)
    res["g1_proposal"] = g1_proposal(res, draws)
    json.dump(res, open(a[-1], "w"), indent=1, default=float)
    for k, c in res["cells"].items():
        print(k, "n", c["n_valid"], "excl", c["excluded"], "LQR", c["qualified_tasks_lqr"], "MPC",
              c["qualified_tasks_mpc"], "marginal", c["marginal_tasks"])




# ------------------------------------------------------------------------------------------------ G1 proposal
REVWAVES_ARM_JOB_H = 40.04545692920685 / 220      # REV-WAVES wave A: protocol_ls / c2b at 3600 s, mean job-hours
USD_PER_CORE_H = 2.4 / 1000
BOX_FIXED_USD = 0.05                               # per rented box (RECIPE: 0.03-0.07)


def g1_proposal(res, draws, n_draws=20, budgets=(900, 1800, 3600), arms=("LS", "EE"), jobs_per_box=64):
    """Qualified cells (any task qualifying with lqr, or with mpc as secondary) and the G1 cost: per qualified cell
    n_draws x len(budgets) x len(arms) characterization runs. Per run: arm time = REV-WAVES 3600-s mean job time x
    budget / 3600; per draw once: the G0-measured setup (trials + fits) + per-model regret eval of the qualified
    tasks (G0-measured LQR eval seconds per model, x 3 budgets x 2 arms models)."""
    out = dict(cells=[], assumptions=dict(revwaves_arm_job_h_3600=REVWAVES_ARM_JOB_H, usd_per_core_h=USD_PER_CORE_H,
                                          box_fixed_usd=BOX_FIXED_USD, jobs_per_box=jobs_per_box, n_draws=n_draws,
                                          budgets=list(budgets), arms=list(arms)))
    tot_h = 0.0
    for key, c in res["cells"].items():
        tq = sorted(set(c["qualified_tasks_lqr"]) | set(c["qualified_tasks_mpc"]))
        if not tq:
            continue
        setup, ev = [], []
        for s in c["valid"]:
            d = draws[(c["family"], c["layout"], s)]
            setup.append(d.get("t_setup_s", np.nan))
            for t in tq:
                u = d.get("units", {}).get(f"{t}/lqr")
                if u:
                    ev.append(u["t_eval_s"] / 4.0)          # 4 models evaluated per unit
        setup_h = float(np.nanmean(setup)) / 3600
        ev_h = float(np.nansum(ev) / max(len(c["valid"]), 1)) / 3600          # per draw, all qualified tasks, 1 model
        arm_h = sum(REVWAVES_ARM_JOB_H * b / 3600 for b in budgets) * len(arms)
        per_draw_h = setup_h + arm_h + ev_h * len(budgets) * len(arms)
        h = n_draws * per_draw_h
        tot_h += h
        out["cells"].append(dict(cell=key, tasks=tq, lqr_tasks=c["qualified_tasks_lqr"], mpc_only_tasks=sorted(
            set(c["qualified_tasks_mpc"]) - set(c["qualified_tasks_lqr"])), marginal=c["marginal_tasks"],
            core_h=h, setup_h_per_draw=setup_h, arm_h_per_draw=arm_h, eval_h_per_model_per_draw=ev_h))
    n_jobs = sum(n_draws * len(budgets) * len(arms) for _ in out["cells"])
    out["total_core_h"] = tot_h
    out["n_jobs"] = n_jobs
    out["cost_usd"] = tot_h * USD_PER_CORE_H + BOX_FIXED_USD * max(1, int(np.ceil(n_jobs / jobs_per_box)))
    return out


if __name__ == "__main__":
    main()
