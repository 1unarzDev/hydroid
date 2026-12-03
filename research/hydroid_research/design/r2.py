"""Q2-R2 driver (round 2): generator priors (independent chains), structure-ensemble bias term, equal logged tuning
budget on DEV seeds, regret-aware rollout ceiling. Exploratory until Q1 freezes the task suite.

python -m hydroid_research.design.r2 tune   --out docs/experiments/Q2-R2
python -m hydroid_research.design.r2 report --out docs/experiments/Q2-R2 [--seeds 0..9]
python -m hydroid_research.design.r2 analyze --out docs/experiments/Q2-R2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

from . import run as R

FAMS = ["rov", "cat", "torpedo"]
TUNED = ["protocol", "multisine", "random", "ljung_D", "ljung_HR", "rhD", "rhD_HR", "c2", "c2_bias"]
UNTUNED = ["oracle", "ceiling"]
DEV_SEEDS = [1000, 1001, 1002]
SOURCE = "gen"
REG_T = (150.0, 300.0, 450.0, 600.0, 750.0, 900.0)     # report regret grid (TTR resolution 150 s)


def grid_for(arm, card):
    from . import baselines as BL
    if arm == "multisine" and card.v.kind == "fin":
        return BL.FIN_MULTISINE
    return BL.HYPER_GRIDS[arm]


def objective(regrets):
    """Tuning objective: mean over runs of log(1 + mean regret at 600 and 900 s) (robust to single blow-ups)."""
    return float(np.mean(np.log1p(regrets)))


def _eval(cell, arm_name, h, budget):
    from . import baselines as BL
    arm = BL.make_arm(arm_name, cell.truth, cell.card, h)
    log, phis, dec = R.run_arm(cell, arm, budget)
    ks = R.on_grid(log, np.array([600.0, 900.0]))
    reg = [R.regret(cell, phis[k])[0] for k in ks]
    return float(np.mean(reg)), log, phis, dec


def tune_job(args):
    fam, arm_name, budget = args
    out = []
    t0 = time.time()
    cells = [R.Cell(fam, an, s, source=SOURCE) for an in R.ARENAS for s in DEV_SEEDS]
    grid = grid_for(arm_name, cells[0].card)
    for h in grid:
        regs = [_eval(c, arm_name, h, budget)[0] for c in cells]
        out.append(dict(h=h, regrets=regs, objective=objective(regs)))
    best = min(range(len(out)), key=lambda i: out[i]["objective"])
    print(f"tuned {fam} {arm_name}: best {out[best]['h']} obj {out[best]['objective']:.3f} "
          f"({len(grid)} configs x {len(cells)} DEV runs, {time.time() - t0:.0f}s)", flush=True)
    return fam, arm_name, dict(evaluations=out, best=out[best]["h"], n_configs=len(grid), n_dev_runs=len(cells),
                               dev_seeds=DEV_SEEDS, wall_s=time.time() - t0)


def report_job(args):
    fam, an, seeds, tuned, budget, arms = args
    steps, grid, dec_rows = [], [], []
    for seed in seeds:
        cell = R.Cell(fam, an, seed, source=SOURCE)
        r0, d0, _ = R.regret(cell, cell.card.mu0)
        m0 = R._prior_metrics(cell)
        grid.append(dict(fam=fam, arena=an, seed=seed, arm="prior", t=0.0, n_prims=0,
                         **dict(zip(("logdet", "a_hr", "perr", "hr_err"), m0)), regret=r0, dJ_raw=d0, incidents=0))
        rs, _, _ = R.regret(cell, cell.phi_star)
        grid.append(dict(fam=fam, arena=an, seed=seed, arm="phi_star_mask", t=0.0, n_prims=0, logdet=np.nan,
                         a_hr=np.nan, perr=0.0, hr_err=0.0, regret=rs, dJ_raw=np.nan, incidents=0))
        for arm_name in arms:
            from . import baselines as BL
            t0 = time.time()
            arm = BL.make_arm(arm_name, cell.truth, cell.card, tuned.get(fam, {}).get(arm_name))
            log, phis, dec = R.run_arm(cell, arm, budget)
            for r in log:
                steps.append(dict(fam=fam, arena=an, seed=seed, arm=arm_name, **r))
            for tg, k in zip(R.GRID, R.on_grid(log, R.GRID)):
                row = dict(fam=fam, arena=an, seed=seed, arm=arm_name, t=tg, n_prims=k,
                           **{m: log[k][m] for m in ("logdet", "a_hr", "perr", "hr_err")}, regret=np.nan,
                           dJ_raw=np.nan, incidents=log[k]["incidents"])
                if tg in REG_T:
                    row["regret"], row["dJ_raw"], _ = R.regret(cell, phis[k])
                grid.append(row)
            for d in dec:
                dec_rows.append(dict(fam=fam, arena=an, seed=seed, arm=arm_name, dec_s=d))
            print(f"{fam} {an} s{seed} {arm_name:9s} n={len(log) - 1:3d} t={log[-1]['t']:5.0f} "
                  f"regret900={grid[-1]['regret']:.3g} hr={log[-1]['hr_err']:.3g} inc={log[-1]['incidents']} "
                  f"wall={time.time() - t0:.1f}s", flush=True)
    return steps, grid, dec_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tune", "report", "analyze"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--fams", nargs="+", default=FAMS)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    ap.add_argument("--arms", nargs="+", default=TUNED + UNTUNED)
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--budget", type=float, default=R.BUDGET)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ctx = get_context("spawn")
    t0 = time.time()
    if a.mode == "tune":
        jobs = [(f, arm, a.budget) for f in a.fams for arm in TUNED if arm in a.arms]
        with ctx.Pool(a.procs) as pool:
            res = pool.map(tune_job, jobs, chunksize=1)
        tun = {}
        for fam, arm, d in res:
            tun.setdefault(fam, {})[arm] = d
        path = os.path.join(a.out, "tuning.json")
        old = json.load(open(path)) if os.path.exists(path) else {}
        for fam, d in tun.items():
            old.setdefault(fam, {}).update(d)
        json.dump(dict(old), open(path, "w"), indent=1, default=float)
        print("tuning done", round(time.time() - t0), "s")
        return
    if a.mode == "report":
        tj = json.load(open(os.path.join(a.out, "tuning.json")))
        tuned = {f: {arm: d["best"] for arm, d in v.items()} for f, v in tj.items()}
        jobs = [(f, an, [s], tuned, a.budget, a.arms) for f in a.fams for an in R.ARENAS for s in a.seeds]
        with ctx.Pool(a.procs) as pool:
            res = pool.map(report_job, jobs, chunksize=1)
        steps, grid, dec = [], [], []
        for s, g, d in res:
            steps += s; grid += g; dec += d
        R.write_csv(os.path.join(a.out, "results_steps.csv"), steps)
        R.write_csv(os.path.join(a.out, "results_grid.csv"), grid)
        R.write_csv(os.path.join(a.out, "decision_times.csv"), dec)
        from . import genprior as G
        from .. import planar as P
        repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        sha, dirty = R.git_info(repo)
        import jax
        tbud = {f: {arm: dict(n_configs=d["n_configs"], n_dev_runs=d["n_dev_runs"],
                              evaluations=d["n_configs"] * d["n_dev_runs"], best=d["best"]) for arm, d in v.items()}
                for f, v in tj.items()}
        prov = dict(experiment="Q2-R2", label="exploratory (current tasks; Q1 task suite not frozen)", git_sha=sha,
                    dirty=dirty,
                    truth_tier="F1-planar with GEN-V1 chains: truth = generator TRUTH chain (L0/L1 + truth perturbation "
                    "layer, full Theta) + per-seed unit perturbation; prior = generator PRIOR chain (independent "
                    "implementation) with DEV300-calibrated sd. Not T1/T2.",
                    vehicle_set_hash=R.vehicle_hash([G.truth_base(f) for f in a.fams]),
                    vehicles={f: G.NAMED[f] for f in a.fams}, arenas=R.ARENAS, seeds=a.seeds, dev_seeds=DEV_SEEDS,
                    arms=a.arms, tuned_arms=TUNED, untuned_arms=UNTUNED, tuning_budget=tbud,
                    tuning_objective="mean over 6 DEV runs (3 seeds x 2 arenas) of log1p(mean regret at 600, 900 s)",
                    budget_s=a.budget, L_dec_s=R.L_DEC, grid_s=R.GRID.tolist(), regret_grid_s=list(REG_T), ceiling_objective_grid_s=list(R.REGRET_GRID),
                    regret="J(K(M_hat); truth) - J(K(M*_rich); truth), clipped per task, ctpid base gains, "
                    "in-envelope tasks of tasks.tasks_for, equal weights; M*_rich = fit_oracle(cls='rich')",
                    estimator="shared: MAP with prior, effective-variance + lag-uncertainty weights, EIV bias "
                    "compensation, actuator lag profiled over scales " + str(list(R._imports()[2].LAG_SCALES)),
                    cost_usd=0.0, cost=dict(wall_s_report=round(time.time() - t0, 1), where="local CPU, nice 15"),
                    jax=jax.__version__, numpy=np.__version__, command=" ".join(sys.argv),
                    dev_calibration={f: G.summary_json(f) for f in a.fams})
        json.dump(prov, open(os.path.join(a.out, "provenance.json"), "w"), indent=1, default=float)
        print("report done", round(time.time() - t0), "s")
        return
    if a.mode == "analyze":
        analyze(a.out)


def _boot(x, fn=np.mean, B=2000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    bs = [fn(x[rng.integers(0, len(x), len(x))]) for _ in range(B)]
    return float(fn(x)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def analyze(out):
    from collections import defaultdict
    from . import analyze as A
    grid = A.load(os.path.join(out, "results_grid.csv"))
    steps = A.load(os.path.join(out, "results_steps.csv"))
    dec = A.load(os.path.join(out, "decision_times.csv"))
    prov = json.load(open(os.path.join(out, "provenance.json")))
    by = defaultdict(dict)
    for r in grid:
        by[(r["fam"], r["arena"], r["arm"], r["t"])][int(r["seed"])] = r
    cells = sorted({(r["fam"], r["arena"]) for r in grid})
    arms = [a for a in TUNED + UNTUNED if any(k[2] == a for k in by)]
    summ, paired, ttr = [], [], []
    for fam, an in cells:
        prior = by[(fam, an, "prior", 0.0)]
        star = by[(fam, an, "phi_star_mask", 0.0)]
        eps = max(2 * float(np.median([star[s]["regret"] for s in star])), 1.0)
        summ.append(dict(fam=fam, arena=an, arm="prior", t=0.0, n=len(prior),
                         **dict(zip(("regret_mean", "regret_lo", "regret_hi"),
                                    _boot([prior[s]["regret"] for s in sorted(prior)]))),
                         regret_median=float(np.median([prior[s]["regret"] for s in prior]))))
        summ.append(dict(fam=fam, arena=an, arm="phi_star_mask", t=0.0, n=len(star),
                         **dict(zip(("regret_mean", "regret_lo", "regret_hi"),
                                    _boot([star[s]["regret"] for s in sorted(star)]))),
                         regret_median=float(np.median([star[s]["regret"] for s in star]))))
        for t in REG_T:
            for arm in arms:
                d = by.get((fam, an, arm, t), {})
                if not d:
                    continue
                ss = sorted(d)
                reg = [d[s]["regret"] for s in ss]
                row = dict(fam=fam, arena=an, arm=arm, t=t, n=len(ss))
                row.update(zip(("regret_mean", "regret_lo", "regret_hi"), _boot(reg)))
                row["regret_median"] = float(np.median(reg))
                row["frac_ready"] = float(np.mean(np.array(reg) <= eps))
                for m in ("hr_err", "a_hr", "perr"):
                    row[f"{m}_geo"] = float(np.exp(np.mean(np.log(np.maximum([d[s][m] for s in ss], 1e-12)))))
                summ.append(row)
            # paired: best tuned non-C2 baseline (by mean regret) vs c2, c2_bias, oracle, ceiling
            base = [a for a in ("protocol", "multisine", "random", "ljung_D", "ljung_HR", "rhD", "rhD_HR")
                    if (fam, an, a, t) in by]
            if not base:
                continue
            means = {a: np.mean([by[(fam, an, a, t)][s]["regret"] for s in by[(fam, an, a, t)]]) for a in base}
            bb = min(means, key=means.get)
            for o in ("c2", "c2_bias", "oracle", "ceiling"):
                if (fam, an, o, t) not in by:
                    continue
                ss = sorted(set(by[(fam, an, o, t)]) & set(by[(fam, an, bb, t)]))
                xb = np.array([by[(fam, an, bb, t)][s]["regret"] for s in ss])
                xo = np.array([by[(fam, an, o, t)][s]["regret"] for s in ss])
                rng = np.random.default_rng(1)
                rat = []
                for _ in range(2000):
                    ii = rng.integers(0, len(ss), len(ss))
                    rat.append((xb[ii].mean() + 1e-9) / (xo[ii].mean() + 1e-9))
                paired.append(dict(fam=fam, arena=an, t=t, best_baseline=bb, vs=o, base_mean=float(xb.mean()),
                                   ours_mean=float(xo.mean()), ratio=float((xb.mean() + 1e-9) / (xo.mean() + 1e-9)),
                                   lo=float(np.percentile(rat, 2.5)), hi=float(np.percentile(rat, 97.5)), n=len(ss)))
        # time to readiness (exploratory epsilon) on the 150 s regret grid
        for arm in arms:
            T_ = []
            for s in sorted(prior):
                hit = [t for t in REG_T if s in by.get((fam, an, arm, t), {}) and by[(fam, an, arm, t)][s]["regret"] <= eps]
                T_.append(min(hit) if hit else np.inf)
            ttr.append(dict(fam=fam, arena=an, arm=arm, eps=eps, T_median=float(np.median(T_)),
                            n_ready=int(np.sum(np.isfinite(T_))), n=len(T_)))
    A.write_csv(os.path.join(out, "summary.csv"), summ)
    A.write_csv(os.path.join(out, "paired.csv"), paired)
    A.write_csv(os.path.join(out, "ttr.csv"), ttr)
    tj = json.load(open(os.path.join(out, "tuning.json")))
    checks = [("rov", "pool18x12", 1, "c2_bias", tj["rov"]["c2_bias"]["best"]),
              ("cat", "basin40x25", 2, "random", tj["cat"]["random"]["best"]),
              ("torpedo", "basin40x25", 0, "ljung_HR", tj["torpedo"]["ljung_HR"]["best"])]
    diag = A.invariants(out, steps, grid, dec, prov, source=SOURCE, checks=checks)
    tb = prov["tuning_budget"]
    diag["equal_tuning_budget"] = dict(
        evaluations_per_arm={f"{f}/{a}": v["evaluations"] for f, d in tb.items() for a, v in d.items()},
        all_equal=len({v["evaluations"] for d in tb.values() for v in d.values()}) == 1,
        dev_seeds_disjoint_from_reported=not (set(prov["dev_seeds"]) & set(prov["seeds"])))
    json.dump(diag, open(os.path.join(out, "diagnostics.json"), "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in diag.items() if k not in ("decision_latency",)}, indent=1, default=float))


if __name__ == "__main__":
    main()
