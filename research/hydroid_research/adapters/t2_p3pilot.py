"""P3 pilot (exploratory): do method rankings on T1 (F1b HydroTruth) agree with T2 (Stonefish)?

  python -m hydroid_research.adapters.t2_p3pilot OUTDIR [--viscous ittc] [--grid 5] [--seeds 5] [--cells torpedo:speed,...]

Per cell (family x task) and tier (F1b, T2):
  * oracle M*_tier = rich-class fit on that tier's noise-free samples over the pool envelope (both tiers, same
    envelope; the default truth_samples box is outside where Stonefish's Newtonian cross-flow drag is sane);
  * recipe hyperparameters tuned per tier with that tier's own M* (control.hyper_grid, tuning seeds 1000/1001),
    exactly as MVE-Q1, then frozen;
  * a shared model set evaluated on both tiers with paired seeds (tasks.variant 100..): F1 card, HydroGen prior,
    M*_F1b, M*_T2, and +-25/50 % perturbations of M*_F1b (fit.perturb_direction, 3 directions each, rng 7);
  * the no-model arm (tuned on each tier's truth through the same grid).
Outputs episodes.csv, tuning.json, summary.json (Kendall tau of model and recipe rankings, readiness-verdict agreement).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

import jax.numpy as jnp
import numpy as np
from scipy.stats import kendalltau

from hydroid_research import control as C
from hydroid_research import fit as F
from hydroid_research import planar as P
from hydroid_research import tasks as TK
from hydroid_research import truth
from hydroid_research.bench.q1 import prior_params
from hydroid_research.adapters import t2_stonefish as S
from hydroid_research.adapters.t2_bench import POOL_ENV

TUNE_SEEDS = (1000, 1001)
RECIPES = ("ctpid", "lqr", "nomodel")
EPS = 0.1


def run_ep(ep, tp, mp, g, task, var, is_t2):
    ref, cur, x0, nz = task["ref"], var["cur"], task["x0"], var["noise"]
    if is_t2:
        c, b = ep(tp, mp, g, ref, cur, x0, nz)
    else:
        c, b = ep(tp, mp, g, jnp.asarray(ref), jnp.asarray(cur), jnp.asarray(x0), jnp.asarray(nz))
    c, b = float(c), bool(b)
    return (np.inf if b else c), b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--viscous", default="ittc")
    ap.add_argument("--grid", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n_oracle", type=int, default=20000)
    ap.add_argument("--cells", default="torpedo:speed,torpedo:heading,rov:step")
    ap.add_argument("--rate", type=float, default=500.0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tag = f"p3_{args.viscous}{args.tag}"
    logf = open(os.path.join(args.out, f"log_{tag}.txt"), "a")

    def log(m):
        print(m, flush=True)
        logf.write(time.strftime("%H:%M:%S ") + m + "\n")
        logf.flush()
    t0 = time.time()
    cells = [c.split(":") for c in args.cells.split(",")]
    rows, tunelog = [], {}
    eval_seeds = [100 + s for s in range(args.seeds)]
    for fam in dict.fromkeys(f for f, _ in cells):
        v = P.FAMILIES[fam]()
        env = POOL_ENV[fam]
        tiers = {"F1b": truth.factory("F1b", v), "T2": S.factory(fam, args.viscous, args.rate)}
        t1 = time.time()
        mstar = {k: T.fit_oracle(n=args.n_oracle, cls="rich", envelope=env)[0] for k, T in tiers.items()}
        log(f"{fam}: oracles {time.time() - t1:.0f}s; M* diag F1b {np.round(np.diag(mstar['F1b']['M']), 2)} "
            f"T2 {np.round(np.diag(mstar['T2']['M']), 2)}")
        rng = np.random.default_rng(7)
        vr = F.rich_view(v)
        models = [("F1card", v.params), ("prior", prior_params(v)), ("Mstar_F1b", mstar["F1b"]),
                  ("Mstar_T2", mstar["T2"])]
        for L in (0.25, 0.5):
            for d in range(3):
                models.append((f"pert{int(L * 100)}_{d}", F.perturb_direction(vr, mstar["F1b"], L, rng)))
        for f_, tname in cells:
            if f_ != fam:
                continue
            task = TK.tasks_for(v)[tname]
            evars = [TK.variant(task, s) for s in eval_seeds]
            tvars = [TK.variant(task, s) for s in TUNE_SEEDS]
            for tier_name, T in tiers.items():
                is_t2 = tier_name == "T2"
                tp = T.params(task)
                for recipe in RECIPES:
                    t1 = time.time()
                    ep = T.make_episode(recipe, noisy=True)
                    own = C.prep_model(v, mstar[tier_name])
                    grid = C.hyper_grid(recipe, args.grid)
                    gc = []
                    for h in grid:
                        mp, g = C.recipe_setup(v, own, task, tname, recipe, h)
                        gc.append(np.mean([run_ep(ep, tp, mp, g, task, var, is_t2)[0] for var in tvars]))
                    k = int(np.argmin(gc))
                    h = grid[k]
                    ia, ib = divmod(k, args.grid)
                    edge = [i in (0, args.grid - 1) for i in (ia, ib)]
                    tunelog[f"{fam}/{tname}/{tier_name}/{recipe}"] = dict(h=list(map(float, h)), cost=float(gc[k]),
                                                                          edge=edge, n=len(grid) * len(tvars))
                    t_tune = time.time() - t1
                    mlist = [("nomodel", None)] if recipe == "nomodel" else models + [("oracle_own", mstar[tier_name])]
                    for mname, p in mlist:
                        mp = None if p is None else C.prep_model(v, p)
                        mp_, g = C.recipe_setup(v, mp, task, tname, recipe, h)
                        for var in evars:
                            c, b = run_ep(ep, tp, mp_, g, task, var, is_t2)
                            rows.append(dict(family=fam, task=tname, tier=tier_name, recipe=recipe, model=mname,
                                             seed=var["seed"], cost=c, nonfinite=b))
                    log(f"{fam} {tname} {tier_name} {recipe}: h={np.round(h, 4).tolist()} edge={edge} "
                        f"tune {t_tune:.0f}s eval {time.time() - t1 - t_tune:.0f}s")
                    with open(os.path.join(args.out, f"episodes_{tag}.csv"), "w", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=list(rows[0]))
                        w.writeheader()
                        w.writerows(rows)
                    json.dump(tunelog, open(os.path.join(args.out, f"tuning_{tag}.json"), "w"), indent=1)
        tiers["T2"].close()
    summary = analyse(rows)
    summary["wall_s"] = round(time.time() - t0, 1)
    summary["args"] = vars(args)
    json.dump(summary, open(os.path.join(args.out, f"summary_{tag}.json"), "w"), indent=1, default=float)
    log(json.dumps({k: summary[k] for k in ("model_tau", "recipe_tau", "verdict_agreement")}, default=float))


def analyse(rows):
    import collections
    J = collections.defaultdict(list)
    for r in rows:
        J[(r["family"], r["task"], r["tier"], r["recipe"], r["model"])].append(r["cost"])
    mJ = {k: float(np.mean(v)) for k, v in J.items()}
    cells = sorted({(k[0], k[1]) for k in mJ})
    model_tau, recipe_tau, verdict, regrets = {}, {}, [], {}
    for fam, task in cells:
        for recipe in ("ctpid", "lqr"):
            names = sorted({k[4] for k in mJ if k[:2] == (fam, task) and k[3] == recipe and k[4] != "oracle_own"})
            a = [mJ[(fam, task, "F1b", recipe, m)] for m in names]
            b = [mJ[(fam, task, "T2", recipe, m)] for m in names]
            tau = kendalltau(a, b).statistic
            model_tau[f"{fam}/{task}/{recipe}"] = float(tau)
            for m in names:
                ra = max(0.0, mJ[(fam, task, "F1b", recipe, m)] / mJ[(fam, task, "F1b", recipe, "oracle_own")] - 1)
                rb = max(0.0, mJ[(fam, task, "T2", recipe, m)] / mJ[(fam, task, "T2", recipe, "oracle_own")] - 1)
                regrets[f"{fam}/{task}/{recipe}/{m}"] = (ra, rb)
                verdict.append((ra <= EPS) == (rb <= EPS))
        for which in ("oracle_own", "prior", "Mstar_F1b"):
            items = []
            for tier in ("F1b", "T2"):
                vals = [mJ[(fam, task, tier, rc, which)] for rc in ("ctpid", "lqr")] + \
                       [mJ[(fam, task, tier, "nomodel", "nomodel")]]
                items.append(vals)
            recipe_tau[f"{fam}/{task}/{which}"] = dict(tau=float(kendalltau(items[0], items[1]).statistic),
                                                       F1b=items[0], T2=items[1])
    return dict(model_tau=model_tau, recipe_tau={k: v["tau"] for k, v in recipe_tau.items()},
                recipe_detail=recipe_tau, verdict_agreement=float(np.mean(verdict)), n_verdict=len(verdict),
                regrets=regrets, meanJ={"/".join(k): v for k, v in mJ.items()})


if __name__ == "__main__":
    main()
