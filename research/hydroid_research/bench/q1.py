"""MVE-Q1 (premise P4): does control readiness have dynamic range?

Per family x in-envelope task x recipe: regret of the oracle-data model M*, +-25/50/100 % perturbations (10 random
directions each, identifiable parameterisation: fit.perturb_direction), a prior proxy (HydroGen PRIOR chain for the
named vehicle), the truth model (diagnostic reference) and the no-model arm.

Fairness: each recipe's two hyperparameters (control.HYPER) are tuned once per vehicle x task with the ORACLE model
controlling the truth, on tuning seeds disjoint from the evaluation seeds, then frozen for every other model. The
no-model arm gets the same number of truth evaluations (grid n x n x tuning seeds). Budgets are logged.

Regret (goal.md): R = sum_tau w_tau [J_tau(K(M)) - J_tau(K(M*))]^+ with w_tau = 1 / (|T_in| J_tau(K(M*))), i.e. the
mean relative cost increase over the in-envelope suite (per recipe). Paired over evaluation seeds (same current and
sensor-noise realisation for every model).

Usage: python -m hydroid_research.bench.q1 OUTDIR [--recipes ctpid,lqr,nomodel] [--families rov,cat,torpedo] [--grid 6]
       [--seeds 5] [--dirs 10] [--chunk 16]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import resource
import subprocess
import time

import jax
import jax.numpy as jnp
import numpy as np

from hydroid_research import control as C
from hydroid_research import fit as F
from hydroid_research import planar as P
from hydroid_research import tasks as T

NAMED = {"rov": "bluerov2_heavy", "cat": "roboboat_cat", "torpedo": "remus100"}
LEVELS = (0.25, 0.5, 1.0)
TUNE_SEEDS = (1000, 1001)


def prior_params(v):
    """Prior proxy: HydroGen PRIOR chain planar card for the named vehicle (hydroid/gen, read-only). Mapping into the
    harness card: M, Theta, thrust gains (per-thruster mean of the prior's healthy-thruster maxima), lags and rudder
    gains come from the prior; the allocation geometry B and the command bounds stay those of the harness card (a user
    measures where the thrusters are)."""
    from hydroid_research.gen import coeffs, named
    card = coeffs.vehicle_card(named.design(NAMED[v.name]))
    pr = card["prior"]["planar"]
    p = {k: np.array(val, dtype=float, copy=True) for k, val in v.params.items()}
    p["M"] = np.asarray(pr["M"], float)
    p["Theta"] = np.asarray(pr["Theta"], float)
    if v.kind == "thr":
        p["kf"] = np.full(v.n_act, float(np.mean(pr["kf"])))
        p["kr"] = np.full(v.n_act, float(np.mean(pr["kr"])))
        p["lag"] = np.full(v.n_act, float(np.mean(pr["lag"])))
    else:
        p["kf"] = np.asarray(pr["kf"], float)[:1]
        p["kr"] = np.asarray(pr["kr"], float)[:1]
        p["lag"] = np.asarray(pr["lag"], float)[:2]
        p["Gd"] = np.asarray(pr["Gd"], float)
    return p


def stack(trees):
    return jax.tree_util.tree_map(lambda *xs: jnp.stack([jnp.asarray(x) for x in xs]), *trees)


class Runner:
    """Batched episode evaluation for one vehicle x task x recipe (vmapped, chunked to bound memory)."""

    def __init__(self, v, recipe, chunk):
        self.v, self.recipe, self.chunk = v, recipe, chunk
        ep = C.make_episode(v, recipe, noisy=True)
        self.f = jax.jit(jax.vmap(lambda tp, mp, g, ref, cur, x0, nz: ep(tp, mp, g, ref, cur, x0, nz),
                                  in_axes=(None, 0, 0, None, 0, None, 0)))
        self.n_eval = 0

    def __call__(self, tp, items, task):
        """items: list of (mp, g, variant). Returns (costs (N,), nonfinite (N,))."""
        out_c, out_b = [], []
        ref, x0 = jnp.asarray(task["ref"]), jnp.asarray(task["x0"])
        for i in range(0, len(items), self.chunk):
            part = items[i:i + self.chunk]
            pad = self.chunk - len(part)
            part = part + [part[-1]] * pad            # fixed batch shape -> one compilation
            mps = stack([it[0] for it in part])
            gs = stack([it[1] for it in part])
            cur = jnp.asarray(np.stack([it[2]["cur"] for it in part]))
            nz = jnp.asarray(np.stack([it[2]["noise"] for it in part]))
            c, b = self.f(tp, mps, gs, ref, cur, x0, nz)
            c, b = np.asarray(c), np.asarray(b)
            out_c.append(c[:len(c) - pad])
            out_b.append(b[:len(b) - pad])
        self.n_eval += len(items)
        return np.concatenate(out_c), np.concatenate(out_b)


def tune(v, recipe, runner, tp, mp_star, task, tname, grid_n):
    grid = C.hyper_grid(recipe, grid_n)
    variants = [T.variant(task, s) for s in TUNE_SEEDS]
    items, keys = [], []
    for h in grid:
        mp, g = C.recipe_setup(v, mp_star, task, tname, recipe, h)
        for var in variants:
            items.append((mp, g, var))
            keys.append(h)
    costs, bad = runner(tp, items, task)
    costs = np.where(bad, np.inf, costs)
    mean = costs.reshape(len(grid), len(variants)).mean(1)
    k = int(np.argmin(mean))
    ia, ib = divmod(k, grid_n)
    edge = [name for name, i in ((C.HYPER[recipe][0][0], ia), (C.HYPER[recipe][1][0], ib)) if i in (0, grid_n - 1)]
    return grid[k], dict(budget_truth_evals=len(items), best_cost=float(mean[k]), edge=edge,
                         grid=[list(map(float, g)) for g in grid], grid_cost=mean.tolist())


def tci(x, level=0.95):
    from scipy.stats import t
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return float(x.mean()), float("nan"), float("nan")
    h = t.ppf(0.5 + level / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def run_cell(v, tname, task, recipes, args, models, tp, mp_star, log):
    seeds = list(range(args.seeds))
    variants = [T.variant(task, s) for s in seeds]
    rows, tunelog = [], {}
    for recipe in recipes:
        t0 = time.time()
        runner = Runner(v, recipe, args.chunk)
        h, tinfo = tune(v, recipe, runner, tp, mp_star, task, tname, args.grid)
        tunelog[recipe] = dict(h=list(map(float, h)), **tinfo, hyper=[x[0] for x in C.HYPER[recipe]])
        t_tune = time.time() - t0
        mlist = [("nomodel", None)] if recipe == "nomodel" else models
        items, meta = [], []
        for mname, p in mlist:
            mp = None if p is None else C.prep_model(v, p)
            mp_, g = C.recipe_setup(v, mp, task, tname, recipe, h)
            for var in variants:
                items.append((mp_, g, var))
                meta.append((mname, var["seed"]))
        costs, bad = runner(tp, items, task)
        for (mname, s), c, b in zip(meta, costs, bad):
            rows.append(dict(family=v.name, task=tname, env=task["env"], recipe=recipe, model=mname, seed=s,
                             cost=float(c), nonfinite=bool(b), h1=float(h[0]), h2=float(h[1])))
        tunelog[recipe]["wall_s_tune"] = round(t_tune, 1)
        tunelog[recipe]["wall_s_eval"] = round(time.time() - t0 - t_tune, 1)
        tunelog[recipe]["eval_episodes"] = len(items)
        log(f"{v.name} {tname} {recipe}: h={np.round(h, 3).tolist()} edge={tinfo['edge']} "
            f"tune {t_tune:.0f}s eval {time.time() - t0 - t_tune:.0f}s")
        jax.clear_caches()
    return rows, tunelog


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--recipes", default="ctpid,lqr,nomodel")
    ap.add_argument("--families", default="rov,cat,torpedo")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--grid", type=int, default=6)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--dirs", type=int, default=10)
    ap.add_argument("--chunk", type=int, default=72)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tag = args.tag or args.recipes.replace(",", "-")
    res_path = os.path.join(args.out, f"episodes_{tag}.csv")
    logf = open(os.path.join(args.out, f"log_{tag}.txt"), "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(time.strftime("%H:%M:%S ") + msg + "\n")
        logf.flush()
    t0, c0 = time.time(), time.process_time()
    recipes = args.recipes.split(",")
    all_tune = {}
    first = not os.path.exists(res_path)
    for fam in args.families.split(","):
        v = P.FAMILIES[fam]()
        tp = C.prep_model(v, v.params)
        # M* = oracle-data model in the RICH class (goal.md §2; orchestrator 2026-12-01): all basis entries free,
        # unlimited noise-free data. In F1 it reproduces the truth card. The identifier-class oracle is kept as
        # "oracle_mask" for the dJ < 0 comparison.
        p_star, _ = F.fit_oracle(v, n=20000, cls="rich")
        p_mask, _ = F.fit_oracle(v, n=20000, cls="mask")
        mp_star = C.prep_model(v, p_star)
        rng = np.random.default_rng(7)
        models = [("truth", v.params), ("oracle", p_star), ("oracle_mask", p_mask), ("prior", prior_params(v))]
        vr = F.rich_view(v)
        for L in LEVELS:
            for d in range(args.dirs):
                models.append((f"pert{int(L * 100)}_{d}", F.perturb_direction(vr, p_star, L, rng)))
        for tname, task in T.tasks_for(v).items():
            if args.tasks and tname not in args.tasks.split(","):
                continue
            if tname in T.ENVELOPE_INFEASIBLE.get(fam, []):
                log(f"skip {fam} {tname}: envelope-infeasible")
                continue
            rows, tl = run_cell(v, tname, task, recipes, args, models, tp, mp_star, log)
            all_tune[f"{fam}/{tname}"] = tl
            with open(res_path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                if first:
                    w.writeheader()
                    first = False
                w.writerows(rows)
            json.dump(all_tune, open(os.path.join(args.out, f"tuning_{tag}.json"), "w"), indent=1)
    sha = subprocess.run(["git", "-C", os.path.expanduser("~/hydroid"), "rev-parse", "HEAD"], capture_output=True,
                         text=True).stdout.strip()
    json.dump(dict(tag=tag, args=vars(args), wall_s=round(time.time() - t0, 1),
                   cpu_s=round(time.process_time() - c0, 1), git_sha=sha,
                   peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
              open(os.path.join(args.out, f"run_{tag}.json"), "w"), indent=1)
    log(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
