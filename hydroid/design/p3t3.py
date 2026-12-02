"""P3-T3 (D0038 realism test, D0048 wave 8): Q2-F1B / C2B key comparison on the CFD-anchored T3 ROV truth.

  python -m hydroid.design.p3t3 cells-q1 --out /tmp/p3t3/q1_cells.json          # Q1 frozen-rule membership on T3
  python -m hydroid.design.p3t3 cells-report --out /tmp/p3t3/report_cells.json  # arms x seeds 400-419
  python -m hydroid.design.p3t3 q1 --res RESULTS_DIR --exp docs/experiments/P3-T3
  python -m hydroid.design.p3t3 analyze --exp docs/experiments/P3-T3            # D0046 analysis + P3 tau
Cluster runner for the Q1 cells: python -m hydroid.design.p3t3 --job J --cells C --out DIR (main(argv) contract);
report cells run on hydroid.design.cluster_runner (cell key "source" = the T3 truth factory).

Truth: hydroid.truth.t3_rov (source factory:hydroid.truth.t3_rov:draw, tier F1b:crossflow=0). Nothing is re-tuned:
Q1 hyperparameters = Q1-F1B frozen (suite_result.json "hyperparameters", stress 0, rov, lqr / nomodel); design arms =
Q2-F1B / C2B DEV-best configs; regret recipe hyperparameters = q2r2_recipe_hyper_F1b.json (as on F1b).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

SEEDS = list(range(400, 420))
ARENA = "pool18x12"
SUITE = ["step", "eight"]
ARMS = ["ceiling_ttr", "c2b", "protocol_ls", "c2"]          # + prior-only (with_prior on the first arm)
Q1_HYPER = {"step": {"lqr": [12.915496650148826, 1.291549665014884], "nomodel": [5.323873907182787, 1.085767046637963],
                     "mpc": [278.2559402207126, 16.87023975571047]},
            "eight": {"lqr": [1.6681005372000557, 0.03593813663804628],
                      "nomodel": [5.323873907182787, 1.085767046637963],
                      "mpc": [5.994842503189409, 1.3924766500838337]}}
HYD = os.path.expanduser("~/hydroid")
EXP = os.path.join(HYD, "docs", "experiments", "P3-T3")


def _common():
    from ..truth import t3_rov as T3
    return dict(fam="rov", source=T3.SOURCE, truth=T3.TRUTH, tasks=SUITE, recipes=["lqr"], estimator="core")


# ------------------------------------------------------------------------------------------------ Q1 membership
def cells_q1(out, seeds=SEEDS, chunk=2):
    cells = [dict(kind="q1_t3", tasks=SUITE, seeds=seeds[i:i + chunk], tag=f"q1t3_s{seeds[i]}")
             for i in range(0, len(seeds), chunk)]
    json.dump(cells, open(out, "w"), indent=1)
    return len(cells)


def seed_models_t3(fam, seed, dirs=0):
    """bench.q1_cell.seed_models with the T3 truth: M*_rich / oracle_mask fitted on the T3 truth object (n = 20000,
    as Q1-F1B), prior = GEN prior chain with the weighed M_RB (unchanged)."""
    import numpy as np
    from .. import truth as TR
    from ..bench import q1_cell as QC
    from ..truth import t3_rov as T3
    from . import genprior as G
    from .run import FAM_ID, parse_truth
    key = ("seed", fam, seed, dirs)
    if key in QC._CACHE:
        return QC._CACHE[key]
    v = T3.draw(fam, np.random.default_rng([int(seed), FAM_ID[fam], 13]))
    tier, knobs = parse_truth(T3.TRUTH)
    TT = TR.factory(tier, v, **knobs)
    p_star, p_mask = QC._cached_fits(TT, f"t3_{fam}_{int(seed)}")
    pv, _ = G.prior_vehicle(fam)
    models = {"oracle": p_star, "oracle_mask": p_mask,
              "prior": {k: np.array(x, float, copy=True) for k, x in pv.params.items()}}
    QC._CACHE[key] = (v, TT, models)
    return QC._CACHE[key]


def run_q1(c, out):
    """One task x seed chunk: LQR (oracle, oracle_mask, prior) and the no-model arm, Q1-F1B frozen hyperparameters,
    paired disturbance/noise variant = seed (bench.q1_cell.eval_seedtruth verbatim, T3 seed models)."""
    from .. import tasks as T
    from .. import truth as TR
    from ..bench import q1_cell as QC
    from ..truth import t3_rov as T3
    from .run import parse_truth
    import tempfile
    # fits are paid once per seed (on-disk cache shared by both tasks and both recipes; eval_seedtruth drops the
    # in-memory cache after each seed)
    os.environ.setdefault("HYDROID_Q1_FITCACHE", os.path.join(tempfile.gettempdir(), "p3t3_fitcache"))
    QC.seed_models = lambda fam, s, dirs=0: seed_models_t3(fam, s, dirs)
    v0 = T3.nominal("rov")
    tier, knobs = parse_truth(T3.TRUTH)
    TT0 = TR.factory(tier, v0, **knobs)
    res = {}
    for tname in c["tasks"]:
        task = T.tasks_for(v0)[tname]
        for recipe in ("lqr", "nomodel", "mpc"):
            cell = dict(truth="T3-rov", kind="eval_seedtruth", family="rov", task=tname, recipe=recipe,
                        hyper=Q1_HYPER[tname][recipe], seeds=c["seeds"], dirs=0,
                        models=["oracle", "oracle_mask", "prior"])
            info = dict(cell=cell, tag=f"eval_{c['tag']}_{tname}_{recipe}")
            t0 = time.time()
            QC.eval_seedtruth(cell, out, lambda m: print(m, flush=True), v0, TT0, task, tname, recipe, recipe,
                              1 if recipe == "mpc" else 4, info, t0)
            res[f"{tname}_{recipe}"] = info.get("wall_s", 0.0)
    return {f"wall_{k}": v for k, v in res.items()}


def q1_rule(res_dir, exp):
    """Frozen rule (bench.q1b_analyze.evaluate, primary lqr + mpc, Holm over task x recipe, no-model gap vs the best
    primary M* recipe) on T3; a task is a TTR task for the ROV claims iff its LQR recipe qualifies (the ROV TTR cells
    are LQR, D0045) and LQR oracle_mask regret vs M* <= eps/3."""
    import csv
    import glob
    import numpy as np
    from collections import defaultdict
    from ..bench import q1b_analyze as QA
    J, nf, env = defaultdict(dict), defaultdict(int), {}
    rows = []
    for f in glob.glob(os.path.join(res_dir, "**", "eval_q1t3_*.csv"), recursive=True):
        for r in csv.DictReader(open(f)):
            rows.append(r)
            k = (0, "rov", r["task"], r["recipe"], r["model"])
            J[k][int(r["seed"])] = float(r["cost"])
            nf[k] += r["nonfinite"] == "True"
            env[("rov", r["task"])] = r["env"]
    reg, nm, suite, regd, nmd = QA.evaluate(J, nf, env, 0, primary=("lqr", "mpc"))
    seeds = sorted(set.intersection(*[set(v) for v in J.values()])) if J else []
    out = dict(truth="T3 ROV (hydroid.truth.t3_rov; F1b:crossflow=0)", eps=QA.EPS, recipe="primary lqr + mpc; TTR claim recipe lqr",
               n_seeds=len(seeds), seeds=seeds, hyperparameters=Q1_HYPER,
               note="Q1-F1B frozen hyperparameters (stress 0) for lqr, mpc and nomodel; no re-tuning on T3; perturbation "
                    "models not run (not part of the rule).",
               suite=json.loads(json.dumps(suite, default=float)),
               regret={f"{k[1]}/{k[2]}/{k[3]}": v for k, v in regd.items()},
               nomodel={f"{k[0]}/{k[1]}": v for k, v in nmd.items()})
    fam = suite.get("rov", {})
    # oracle-floor with non-finite episodes: bench.q1b_analyze expects clipped costs for blow-ups; here a non-finite
    # oracle_mask episode returns NaN, which makes the mean NaN and the "> eps/3" test silently False. A NaN episode
    # is a failed controller (cost = +inf), so any NaN seed makes the identifier-class floor exceed eps/3; the
    # finite-seed floor (t-interval) is reported alongside.
    floor = {}
    for t in SUITE:
        for r in ("lqr", "mpc"):
            km, ko = (0, "rov", t, r, "oracle_mask"), (0, "rov", t, r, "oracle")
            if km not in J:
                continue
            ss = sorted(set(J[km]) & set(J[ko]))
            a = np.array([J[km][i] for i in ss])
            b = np.array([J[ko][i] for i in ss])
            fin = np.isfinite(a)
            d = (a[fin] - b[fin]) / b.mean()
            m, lo, hi = QA.tci(d) if fin.sum() > 1 else (np.nan, np.nan, np.nan)
            floor[f"{t}/{r}"] = dict(n=len(ss), n_nonfinite=int((~fin).sum()), finite_mean=m, finite_ci=[lo, hi],
                                     finite_median=float(np.median(d)) if fin.any() else None,
                                     floor_limited=bool((~fin).any() or m > QA.EPS / 3))
    out["oracle_floor_nan_aware"] = floor
    tasks_ok = []
    for t in SUITE:
        d = fam.get("detail", {}).get(t, {})
        r = (d.get("recipes") or {}).get("lqr") or {}
        fl = floor.get(f"{t}/lqr", {}).get("floor_limited", True)
        ok = bool(r.get("qualifies") and not r.get("floor_limited") and not fl)
        if ok:
            tasks_ok.append(t)
    out["ttr_tasks"] = tasks_ok
    out["rov_qualifies"] = bool(tasks_ok)
    json.dump(out, open(os.path.join(exp, "q1_t3.json"), "w"), indent=1, default=float)
    with open(os.path.join(exp, "q1_t3_regret.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(reg[0]))
        w.writeheader()
        w.writerows(reg)
    return out


# ------------------------------------------------------------------------------------------------ report wave
def cells_report(out, tuning_f1b, tuning_c2b, seeds=SEEDS, tasks=None):
    """Arms with their frozen DEV-best configs (Q2-F1B tuning.json; C2B tuning.json for c2b); ceiling_ttr first
    (its job also writes the prior-only file). ``tasks``: the Q1-on-T3 surviving TTR suite (default step + eight)."""
    tj = json.load(open(tuning_f1b))["rov"]
    tb = json.load(open(tuning_c2b))["rov"]
    hs = {"ceiling_ttr": None, "c2b": tb["c2b"]["best"], "protocol_ls": tj["protocol_ls"]["best"], "c2": tj["c2"]["best"]}
    com = _common()
    if tasks:
        com["tasks"] = list(tasks)
    cells = []
    for s in seeds:
        for i, a in enumerate(ARMS):
            cells.append(dict(mode="report", arena=ARENA, seed=s, arm=a, h=hs[a], with_prior=(i == 0),
                              suite=com["tasks"], est=5400 if a == "ceiling_ttr" else (1800 if a == "c2b" else 600),
                              **com))
    json.dump(cells, open(out, "w"), indent=1)
    return len(cells)


def _runs(exp):
    import numpy as np
    from collections import defaultdict
    from . import analyze as A
    runs = defaultdict(list)
    for r in A.load(os.path.join(exp, "results_regret.csv")):
        runs[(r["arm"], int(r["seed"]))].append((float(r["t"]), float(r["lqr"])))
    for r in A.load(os.path.join(exp, "results_prior.csv")):
        runs[("prior", int(r["seed"]))] = [(0.0, float(r["prior_lqr"]))]
    for k in runs:
        runs[k] = sorted(x for x in runs[k] if x[0] <= 900.0 + 1e-9)
    return runs


def tau_rankings(f1b, t3, arms):
    """Kendall tau-b between the F1b and T3 arm orderings (lower is better) for RMST(eps 0.1) and final mean regret;
    bootstrap over T3 seeds is done by the caller."""
    from scipy.stats import kendalltau
    a = [f1b[x] for x in arms]
    b = [t3[x] for x in arms]
    t, _ = kendalltau(a, b)
    return float(t) if t == t else 0.0


def analyze(exp, ref):
    """D0046 analysis on T3 (q2f1b.analyze_c2b, verbatim) + P3: Kendall tau-b of the arm rankings F1b (C2B seeds
    200-219, analysis_c2b.json) vs T3 by RMST at eps 0.1 and by final (900 s) mean regret; seed-bootstrap CI of the
    T3-side tau (F1b ranking held fixed)."""
    import numpy as np
    from . import q2f1b as Q
    o = Q.analyze_c2b(exp)
    R = json.load(open(os.path.join(ref, "analysis_c2b.json")))
    arms = ["ceiling_ttr", "c2b", "protocol_ls", "c2", "prior"]
    f_rm = {a: R["per_arm"][a]["eps0.1"]["rmst"] for a in arms}
    f_rg = {a: R["per_arm"][a]["regret900"]["mean"] for a in arms}
    t_rm = {a: o["per_arm"][a]["eps0.1"]["rmst"] for a in arms}
    t_rg = {a: o["per_arm"][a]["regret900"]["mean"] for a in arms}
    runs = _runs(exp)
    seeds = sorted(set.intersection(*[{s for (b, s) in runs if b == a} for a in arms]))
    B = 900.0

    def ttr(a, s, e=0.1):
        return next((t for t, v in runs[(a, s)] if v <= e), np.inf)

    def fin(a, s):
        return runs[(a, s)][-1][1]
    TT = {a: np.maximum(np.minimum(np.array([ttr(a, s) for s in seeds]), B), 1.0) for a in arms}
    FF = {a: np.array([fin(a, s) for s in seeds]) for a in arms}
    rng = np.random.default_rng(11)
    bt_rm, bt_rg = [], []
    for _ in range(4000):
        ii = rng.integers(0, len(seeds), len(seeds))
        bt_rm.append(tau_rankings(f_rm, {a: TT[a][ii].mean() for a in arms}, arms))
        bt_rg.append(tau_rankings(f_rg, {a: FF[a][ii].mean() for a in arms}, arms))
    rank = lambda d: sorted(arms, key=lambda a: d[a])
    p3 = dict(
        reference="F1b C2B fresh seeds 200-219 (docs/experiments/Q2-F1B/c2b/analysis_c2b.json)", arms=arms,
        n_seeds_t3=len(seeds), rule="P3 pass iff Kendall tau-b >= 0.6 (D0038), for each ranking",
        rmst=dict(f1b=f_rm, t3=t_rm, f1b_order=rank(f_rm), t3_order=rank(t_rm), tau=tau_rankings(f_rm, t_rm, arms),
                  tau_ci=[float(np.percentile(bt_rm, 2.5)), float(np.percentile(bt_rm, 97.5))]),
        final_regret=dict(f1b=f_rg, t3=t_rg, f1b_order=rank(f_rg), t3_order=rank(t_rg),
                          tau=tau_rankings(f_rg, t_rg, arms),
                          tau_ci=[float(np.percentile(bt_rg, 2.5)), float(np.percentile(bt_rg, 97.5))]))
    p3["pass_rmst"] = p3["rmst"]["tau"] >= 0.6
    p3["pass_final_regret"] = p3["final_regret"]["tau"] >= 0.6
    p3["pass"] = bool(p3["pass_rmst"] and p3["pass_final_regret"])
    json.dump(p3, open(os.path.join(exp, "p3_tau.json"), "w"), indent=1, default=float)
    return o, p3


# ------------------------------------------------------------------------------------------------ submit
def submit(cells_path, campaign, runner, est, mem_gb, purpose, go=False):
    """q2f1b.submit with a selectable runner (hydroid.design.p3t3 for Q1 cells, hydroid.design.cluster_runner for
    report cells): --dry-run, add needs.mem_gb and per-cell est, then (with go) bundle push + submit."""
    from hydroid.cluster import submit as S
    S.main(["--runner", runner, "--cells", cells_path, "--campaign", campaign, "--est", str(est), "--rented-only",
            "--purpose", purpose, "--dry-run"])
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


# ------------------------------------------------------------------------------------------------ cluster runner
def run_job(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int, required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    n = os.environ.get("HYDROID_THREADS")
    if n:
        os.environ.setdefault("OMP_NUM_THREADS", n)
    raw = json.load(open(a.cells))
    cells = raw.get("jobs") if isinstance(raw, dict) else raw
    c = cells[a.job]
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    m = run_q1(c, a.out)
    m["wall_s"] = time.time() - t0
    json.dump(m, open(os.path.join(a.out, "metrics.json"), "w"))
    print(json.dumps(m))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if any(x == "--job" or x.startswith("--job=") for x in argv):
        return run_job(argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cells-q1", "cells-report", "q1", "analyze", "submit"])
    ap.add_argument("--cells")
    ap.add_argument("--campaign")
    ap.add_argument("--runner", default="hydroid.design.p3t3")
    ap.add_argument("--est", type=int, default=1200)
    ap.add_argument("--mem-gb", type=float, default=3.0)
    ap.add_argument("--purpose", default="hydroid P3-T3")
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--res")
    ap.add_argument("--exp", default=EXP)
    ap.add_argument("--ref", default=os.path.join(HYD, "docs", "experiments", "Q2-F1B", "c2b"))
    ap.add_argument("--tuning", default=os.path.join(HYD, "docs", "experiments", "Q2-F1B", "tuning.json"))
    ap.add_argument("--tuning-c2b", default=os.path.join(HYD, "docs", "experiments", "Q2-F1B", "c2b", "tuning.json"))
    ap.add_argument("--tasks", nargs="+")
    a = ap.parse_args(argv)
    if a.mode == "cells-q1":
        print(cells_q1(a.out))
    elif a.mode == "cells-report":
        print(cells_report(a.out, a.tuning, a.tuning_c2b, tasks=a.tasks))
    elif a.mode == "submit":
        return submit(a.cells, a.campaign, a.runner, a.est, a.mem_gb, a.purpose, a.go)
    elif a.mode == "q1":
        o = q1_rule(a.res, a.exp)
        print(json.dumps(dict(ttr_tasks=o["ttr_tasks"], rov_qualifies=o["rov_qualifies"]), indent=1))
    else:
        o, p3 = analyze(a.exp, a.ref)
        print(json.dumps(dict(seeds=o["seeds"], p3=p3), indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
