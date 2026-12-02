"""MVE-Q1b cluster cell runner: one job = one (family, task, recipe, model-set, seed-chunk) slice of the Q1 grid.

  python -m hydroid.bench.q1_cell --job J --cells cells.json --out DIR

Cell keys (cells.json is a list of dicts, one per job; a cell may hold several "parts" run in sequence):
  kind    : "tune" | "eval"
  family  : rov | cat | torpedo;  task: task name;  recipe: ctpid | lqr | mpc | nomodel
  stress  : 0 | 1   (1 = truth damping shifted, hydroid.gen.perturb.shift_vehicle(v, {'yaw': 3, 'surge': 3}, 0);
                     prior unchanged; M* and the perturbation set are refit/redrawn around the shifted truth)
  tune    : grid (n), idx (list of flat grid indices, default all), seeds (default 1000/1001)
  eval    : hyper [h1, h2] (frozen) or "inline" (tune on the full grid with M* on truth, tune seeds only, then
            evaluate; used for the cheap recipes), grid (inline only), models (list of names, or "all"),
            seeds (eval seeds, paired)
Writes DIR/<tag>.csv (episodes or tuning rows, appended per chunk; rows already present are skipped on restart),
DIR/<tag>.json (cell, timings, inline tuning info) and DIR/metrics.json. Threads: $HYDROID_THREADS (XLA flags).
Model set and order are those of hydroid.bench.q1 (rng 7): truth, oracle (= M*, rich class), oracle_mask, prior,
pert{25,50,100}_{0..9}.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

STRESS_SPEC = {"yaw": 3.0, "surge": 3.0}


_LOCKS = []


def _threads():
    """Bound the thread count BEFORE jax is imported. XLA sizes its CPU client and compile pools by the schedulable
    CPU count (env NPROC overrides the client pool), so on a many-core box each job spawned hundreds of threads and
    concurrent jobs hit the pids limit ("LLVM ERROR: pthread_create failed", hydroid-q1b-tune-1, incident 176).
    Fix: NPROC = threads, and pin the process to `threads` cores claimed through per-core flock files in the
    directory shared by the box's jobs (the venv dir: /workspace or the XDG cache). Local pilot: 142 -> 9 threads."""
    import fcntl
    n = int(os.environ.get("HYDROID_THREADS") or 1)
    os.environ.setdefault("XLA_FLAGS", f"--xla_cpu_multi_thread_eigen={'true' if n > 1 else 'false'} "
                                       f"intra_op_parallelism_threads={n}")
    os.environ.setdefault("OMP_NUM_THREADS", str(n))
    os.environ["NPROC"] = str(n)
    try:
        cpus = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return None
    if len(cpus) <= n:
        return cpus
    W = "/workspace" if os.path.isdir("/workspace") and os.access("/workspace", os.W_OK) else \
        os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "hydroid-cluster")
    d = os.path.join(W, "hydroid-cores")
    got = []
    try:
        os.makedirs(d, exist_ok=True)
        for c in cpus:
            fd = os.open(os.path.join(d, f"cpu{c}.lock"), os.O_CREAT | os.O_RDWR, 0o644)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                os.close(fd)
                continue
            _LOCKS.append(fd)
            got.append(c)
            if len(got) == n:
                break
    except OSError:
        pass
    if len(got) < n:   # every core claimed: share, spread by pid
        got = [cpus[(os.getpid() + i) % len(cpus)] for i in range(n)]
    try:
        os.sched_setaffinity(0, got)
    except OSError:
        pass
    return got


_CACHE = {}


def vehicle_and_models(fam, stress, dirs=10):
    """(truth vehicle, truth params prepped, M* prepped, ordered dict name -> model params). Deterministic."""
    key = (fam, stress)
    if key in _CACHE:
        return _CACHE[key]
    import numpy as np
    from hydroid import control as C
    from hydroid import fit as F
    from hydroid import planar as P
    from hydroid.bench.q1 import LEVELS, prior_params
    v = P.FAMILIES[fam]()
    prior = prior_params(v)                       # prior from the UNSHIFTED card (prior unchanged under stress)
    if stress:
        from hydroid.gen.perturb import shift_vehicle
        v = shift_vehicle(v, STRESS_SPEC, 0)
    tp = C.prep_model(v, v.params)
    p_star, _ = F.fit_oracle(v, n=20000, cls="rich")
    p_mask, _ = F.fit_oracle(v, n=20000, cls="mask")
    rng = np.random.default_rng(7)
    models = {"truth": v.params, "oracle": p_star, "oracle_mask": p_mask, "prior": prior}
    vr = F.rich_view(v)
    for L in LEVELS:
        for d in range(dirs):
            models[f"pert{int(L * 100)}_{d}"] = F.perturb_direction(vr, p_star, L, rng)
    out = (v, tp, C.prep_model(v, p_star), models)
    _CACHE[key] = out
    return out


def _done(path, keyf):
    if not os.path.exists(path):
        return set()
    return {keyf(r) for r in csv.DictReader(open(path))}


def _append(path, rows):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


def tune_grid(v, recipe, runner, tp, mp_star, task, tname, grid, n):
    """hydroid.bench.q1.tune on an explicit n x n grid (row-major over h1, h2)."""
    import numpy as np
    from hydroid import control as C
    from hydroid import tasks as T
    from hydroid.bench.q1 import TUNE_SEEDS
    variants = [T.variant(task, s) for s in TUNE_SEEDS]
    items = []
    for hh in grid:
        mp, g = C.recipe_setup(v, mp_star, task, tname, recipe, hh)
        items += [(mp, g, var) for var in variants]
    costs, bad = runner(tp, items, task)
    mean = np.where(bad, np.inf, costs).reshape(len(grid), len(variants)).mean(1)
    k = int(np.argmin(mean))
    ia, ib = divmod(k, n)
    edge = [nm for nm, i in ((C.HYPER[recipe][0][0], ia), (C.HYPER[recipe][1][0], ib)) if i in (0, n - 1)]
    return grid[k], dict(budget_truth_evals=len(items), best_cost=float(mean[k]), edge=edge,
                         grid_lo=list(map(float, grid[0])), grid_hi=list(map(float, grid[-1])))


def run_part(cell, out, log):
    import numpy as np
    from hydroid import control as C
    from hydroid import tasks as T
    from hydroid.bench.q1 import Runner, TUNE_SEEDS
    fam, tname, recipe, stress = cell["family"], cell["task"], cell["recipe"], int(cell.get("stress", 0))
    v, tp, mp_star, models = vehicle_and_models(fam, stress)
    task = T.tasks_for(v)[tname]
    chunk = int(cell.get("chunk", 10 if recipe == "mpc" else 100))  # MPC chunk 25 peaked at ~6 GB RSS (local); 10: ~0.8 GB
    runner = Runner(v, recipe, chunk)
    tag = cell.get("tag") or f"{cell['kind']}_{fam}_{tname}_{recipe}_s{stress}"
    info = dict(cell=cell, tag=tag)
    t0 = time.time()
    if cell["kind"] == "tune":
        n = int(cell["grid"])
        if cell.get("points"):          # explicit extension points beyond an edge optimum (gidx = 10000 + k)
            grid = {10000 + k: tuple(map(float, pt)) for k, pt in enumerate(cell["points"])}
            idx = sorted(grid)
        else:
            grid = C.hyper_grid(recipe, n)
            idx = cell.get("idx") or list(range(len(grid)))
        seeds = cell.get("seeds") or list(TUNE_SEEDS)
        path = os.path.join(out, tag + ".csv")
        done = _done(path, lambda r: (int(r["gidx"]), int(r["seed"])))
        todo = [(i, s) for i in idx for s in seeds if (i, s) not in done]
        for j in range(0, len(todo), chunk):
            part = todo[j:j + chunk]
            items = []
            for i, s in part:
                mp, g = C.recipe_setup(v, mp_star, task, tname, recipe, grid[i])
                items.append((mp, g, T.variant(task, s)))
            c, b = runner(tp, items, task)
            _append(path, [dict(family=fam, task=tname, recipe=recipe, stress=stress, grid=n, gidx=i,
                                h1=float(grid[i][0]), h2=float(grid[i][1]), seed=s, cost=float(cc), nonfinite=bool(bb))
                           for (i, s), cc, bb in zip(part, c, b)])
            log(f"{tag}: {j + len(part)}/{len(todo)} {time.time() - t0:.0f}s")
        info.update(n_eval=len(todo), wall_s=time.time() - t0)
        return info
    # eval
    h = cell["hyper"]
    label_sfx = ""
    if h in ("inline", "wide"):
        # inline: tune with M* on (this tier's) truth, tune seeds only. "wide" = grid widened by one decade beyond
        # each end of control.HYPER (orchestrator 2026-12-01: step beyond edge optima), n = 16 per axis.
        if h == "wide":
            (_, a0, a1), (_, b0, b1) = C.HYPER[recipe]
            nw = int(cell.get("grid_wide", 16))
            grid = [(a, b) for a in np.geomspace(a0 / 10, a1 * 10, nw) for b in np.geomspace(b0 / 10, b1 * 10, nw)]
            n = nw
        else:
            n = int(cell.get("grid", 10))
            grid = C.hyper_grid(recipe, n)
        ht, tinfo = tune_grid(v, recipe, runner, tp, mp_star, task, tname, grid, n)
        info["inline_tune"] = dict(h=list(map(float, ht)), **tinfo, wall_s=time.time() - t0)
        if h == "wide":
            label_sfx = "_wide" if cell.get("label_wide", True) else ""
        h = [float(ht[0]), float(ht[1])]
    names = [m for m in models] if cell.get("models", "all") == "all" else list(cell["models"])
    hm = {}
    if h == "per_model":
        # SECONDARY variant (D0029 item 5): the recipe's two hyperparameters re-tuned with each model M-hat
        # controlling the truth (same grid and tune seeds), instead of frozen at the M* optimum. Rows are labelled
        # recipe "<recipe>_retune".
        from hydroid.bench.q1 import tune
        n = int(cell.get("grid", 10))
        info["per_model_tune"] = {}
        for m in names:
            ht, tinfo = tune(v, recipe, runner, tp, C.prep_model(v, models[m]), task, tname, n)
            hm[m] = [float(ht[0]), float(ht[1])]
            info["per_model_tune"][m] = dict(h=hm[m], budget=tinfo["budget_truth_evals"], edge=tinfo["edge"])
        label = recipe + "_retune"
    else:
        info["hyper"] = list(map(float, h))
        label = recipe + label_sfx
    if recipe == "nomodel":
        names = ["nomodel"]
    seeds = cell.get("seeds") or list(range(100, 120))   # D0029: eval seeds 100-119
    path = os.path.join(out, tag + ".csv")
    done = _done(path, lambda r: (r["model"], int(r["seed"])))
    todo = [(m, s) for m in names for s in seeds if (m, s) not in done]
    variants = {s: T.variant(task, s) for s in seeds}
    prepped = {}
    t1 = time.time()
    for j in range(0, len(todo), chunk):
        part = todo[j:j + chunk]
        items = []
        for m, s in part:
            if m not in prepped:
                mp = None if m == "nomodel" else C.prep_model(v, models[m])
                prepped[m] = C.recipe_setup(v, mp, task, tname, recipe, hm.get(m, h))
            items.append((*prepped[m], variants[s]))
        c, b = runner(tp, items, task)
        _append(path, [dict(family=fam, task=tname, env=task["env"], recipe=label, stress=stress, model=m, seed=s,
                            cost=float(cc), nonfinite=bool(bb), h1=float(hm.get(m, h)[0]), h2=float(hm.get(m, h)[1]))
                       for (m, s), cc, bb in zip(part, c, b)])
        log(f"{tag}: {j + len(part)}/{len(todo)} {time.time() - t1:.0f}s")
    info.update(n_eval=len(todo), wall_s=time.time() - t0, wall_s_eval=time.time() - t1)
    return info


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int, required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    _threads()
    t0 = time.time()
    raw = json.load(open(a.cells))
    cells = raw.get("jobs") if isinstance(raw, dict) else raw
    job = cells[a.job]
    parts = job.get("parts", [job])
    os.makedirs(a.out, exist_ok=True)

    def log(msg):
        print(time.strftime("%H:%M:%S ") + msg, flush=True)
    import jax
    infos = []
    for p in parts:
        infos.append(run_part(p, a.out, log))
        jax.clear_caches()
    commit = open("COMMIT").read().strip() if os.path.exists("COMMIT") else None
    json.dump(dict(job=a.job, parts=infos, wall_s=time.time() - t0, commit=commit),
              open(os.path.join(a.out, f"job_{a.job:04d}.json"), "w"), indent=1)
    json.dump(dict(q1b_parts=float(len(infos)), q1b_wall_s=time.time() - t0,
                   q1b_n_eval=float(sum(i["n_eval"] for i in infos))),
              open(os.path.join(a.out, "metrics.json"), "w"))


if __name__ == "__main__":
    main()
