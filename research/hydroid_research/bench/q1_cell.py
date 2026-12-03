"""MVE-Q1b cluster cell runner: one job = one (family, task, recipe, model-set, seed-chunk) slice of the Q1 grid.

  python -m hydroid_research.bench.q1_cell --job J --cells cells.json --out DIR

Cell keys (cells.json is a list of dicts, one per job; a cell may hold several "parts" run in sequence):
  kind    : "tune" | "eval"
  family  : rov | cat | torpedo;  task: task name;  recipe: ctpid | lqr | mpc | nomodel
  stress  : 0 | 1   (1 = truth damping shifted, hydroid_research.gen.perturb.shift_vehicle(v, {'yaw': 3, 'surge': 3}, 0);
                     prior unchanged; M* and the perturbation set are refit/redrawn around the shifted truth)
  tune    : grid (n), idx (list of flat grid indices, default all), seeds (default 1000/1001)
  eval    : hyper [h1, h2] (frozen) or "inline" (tune on the full grid with M* on truth, tune seeds only, then
            evaluate; used for the cheap recipes), grid (inline only), models (list of names, or "all"),
            seeds (eval seeds, paired)
Writes DIR/<tag>.csv (episodes or tuning rows, appended per chunk; rows already present are skipped on restart),
DIR/<tag>.json (cell, timings, inline tuning info) and DIR/metrics.json. Threads: $HYDROID_THREADS (XLA flags).
Model set and order are those of hydroid_research.bench.q1 (rng 7): truth, oracle (= M*, rich class), oracle_mask, prior,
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


def vehicle_and_models(fam, stress, dirs=10, truth="F1"):
    """(truth vehicle, truth params prepped, M* prepped, ordered dict name -> model params). Deterministic.
    truth="F1b" (Q1-F1B, D0034): returns (v, None, M*, models, T) with T = hydroid_research.truth.factory("F1b", v); the
    truth params are task dependent (T.params(task)); M* / oracle_mask are fitted on F1b samples; no "truth" model
    (F1b is outside the model class)."""
    if truth in ("F1b", "F1b-gen"):
        return _f1b_models(fam, dirs, gen=truth == "F1b-gen")
    key = (fam, stress)
    if key in _CACHE:
        return _CACHE[key]
    import numpy as np
    from hydroid_research import control as C
    from hydroid_research import fit as F
    from hydroid_research import planar as P
    from hydroid_research.bench.q1 import LEVELS, prior_params
    v = P.FAMILIES[fam]()
    prior = prior_params(v)                       # prior from the UNSHIFTED card (prior unchanged under stress)
    if stress:
        from hydroid_research.gen.perturb import shift_vehicle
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


def gen_vehicle(fam):
    """The GEN-V1 truth-chain vehicle the design module (Q2) uses (D0041): hydroid_research.design.genprior.truth_base with
    the same dissipativity guard as genprior.draw_truth (positive diagonal damping clamped to 0), no per-seed
    perturbation. Prior proxy = genprior.prior_vehicle (prior chain + the truth's weighed M_RB)."""
    from hydroid_research import planar as P
    from hydroid_research.design import genprior as G
    import numpy as np
    v = G.truth_base(fam)
    th = np.array(v.params["Theta"], float)
    for d, b in ((0, "u"), (0, "u|u|"), (1, "v"), (1, "v|v|"), (2, "r"), (2, "r|r|")):
        if th[d, P.IDX[b]] > 0:
            th[d, P.IDX[b]] = 0.0
    v.params = dict(v.params, Theta=th)
    pv, _ = G.prior_vehicle(fam)
    return v, {k: np.array(x, float, copy=True) for k, x in pv.params.items()}


def _f1b_models(fam, dirs=10, gen=False):
    key = ("F1b", fam, gen)
    if key in _CACHE:
        return _CACHE[key]
    import numpy as np
    from hydroid_research import control as C
    from hydroid_research import fit as F
    from hydroid_research import planar as P
    from hydroid_research import truth as TR
    from hydroid_research.bench.q1 import LEVELS, prior_params
    if gen:
        v, prior = gen_vehicle(fam)
    else:
        v = P.FAMILIES[fam]()
        prior = prior_params(v)
    TT = TR.factory("F1b", v)
    p_star, p_mask = _cached_fits(TT, f"base{'gen' if gen else ''}_{fam}")
    rng = np.random.default_rng(7)
    models = {"oracle": p_star, "oracle_mask": p_mask, "prior": prior}
    vr = F.rich_view(v)
    for L in LEVELS:
        for d in range(dirs):
            models[f"pert{int(L * 100)}_{d}"] = F.perturb_direction(vr, p_star, L, rng)
    out = (v, None, C.prep_model(v, p_star), models, TT)
    _CACHE[key] = out
    return out


class EpRunner:
    """hydroid_research.bench.q1.Runner on an arbitrary noisy episode function (F1b truth)."""

    def __init__(self, ep, chunk):
        import jax
        self.chunk = chunk
        self.f = jax.jit(jax.vmap(lambda tp, mp, g, ref, cur, x0, nz: ep(tp, mp, g, ref, cur, x0, nz),
                                  in_axes=(None, 0, 0, None, 0, None, 0)))
        self.n_eval = 0

    def __call__(self, tp, items, task):
        import jax.numpy as jnp
        import numpy as np
        from hydroid_research.bench.q1 import stack
        out_c, out_b = [], []
        ref, x0 = jnp.asarray(task["ref"]), jnp.asarray(task["x0"])
        for i in range(0, len(items), self.chunk):
            part = items[i:i + self.chunk]
            pad = self.chunk - len(part)
            part = part + [part[-1]] * pad
            c, b = self.f(tp, stack([it[0] for it in part]), stack([it[1] for it in part]), ref,
                          jnp.asarray(np.stack([it[2]["cur"] for it in part])), x0,
                          jnp.asarray(np.stack([it[2]["noise"] for it in part])))
            c, b = np.asarray(c), np.asarray(b)
            out_c.append(c[:len(c) - pad])
            out_b.append(b[:len(b) - pad])
        self.n_eval += len(items)
        return np.concatenate(out_c), np.concatenate(out_b)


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
    """hydroid_research.bench.q1.tune on an explicit n x n grid (row-major over h1, h2)."""
    import numpy as np
    from hydroid_research import control as C
    from hydroid_research import tasks as T
    from hydroid_research.bench.q1 import TUNE_SEEDS
    variants = [T.variant(task, s) for s in TUNE_SEEDS]
    items = []
    rs = "mpc" if recipe == "mpc_true" else recipe
    for hh in grid:
        mp, g = C.recipe_setup(v, mp_star, task, tname, rs, hh)
        items += [(mp, g, var) for var in variants]
    costs, bad = runner(tp, items, task)
    mean = np.where(bad, np.inf, costs).reshape(len(grid), len(variants)).mean(1)
    k = int(np.argmin(mean))
    ia, ib = divmod(k, n)
    edge = [nm for nm, i in ((C.HYPER[rs][0][0], ia), (C.HYPER[rs][1][0], ib)) if i in (0, n - 1)]
    return grid[k], dict(budget_truth_evals=len(items), best_cost=float(mean[k]), edge=edge,
                         grid_lo=list(map(float, grid[0])), grid_hi=list(map(float, grid[-1])))


FAM_ID = {"rov": 1, "cat": 2, "torpedo": 3}


def _chunk_accel(TT, size=2000):
    """Evaluate TT.batch_accel in chunks of ``size`` samples (instance-level wrapper; identical per-sample numerics).
    The one-shot 20000-sample x64 vmap peaked at ~4.5 GB RSS on the GEN-V1 vehicles (local earlyoom kills)."""
    import numpy as np
    if getattr(TT, "_q1_chunked", False):
        return
    orig = TT.batch_accel

    def chunked(X, a, cur=(0.0, 0.0), tp=None):
        X, a = np.asarray(X), np.asarray(a)
        if len(X) <= size:
            return orig(X, a, cur, tp)
        outs = []
        for i in range(0, len(X), size):
            Xi, ai = X[i:i + size], a[i:i + size]
            pad = size - len(Xi)
            if pad:                       # fixed shape -> one compilation
                Xi = np.concatenate([Xi, np.repeat(Xi[-1:], pad, 0)])
                ai = np.concatenate([ai, np.repeat(ai[-1:], pad, 0)])
            outs.append(orig(Xi, ai, cur, tp)[:size - pad])
        return np.concatenate(outs)
    TT.batch_accel = chunked
    TT._q1_chunked = True


def _cached_fits(TT, key):
    """(M*_rich, oracle_mask) of a truth object; optional on-disk cache in $HYDROID_Q1_FITCACHE (local runs: the
    F1b sample generation peaks at several GB, so fits are precomputed once and loaded by the episode jobs)."""
    import pickle
    cdir = os.environ.get("HYDROID_Q1_FITCACHE")
    cpath = os.path.join(cdir, f"fit_{key}.pkl") if cdir else None
    if cpath and os.path.exists(cpath):
        return pickle.load(open(cpath, "rb"))
    _chunk_accel(TT)
    p_star, _ = TT.fit_oracle(n=20000, cls="rich")
    p_mask, _ = TT.fit_oracle(n=20000, cls="mask")
    if cpath:
        os.makedirs(cdir, exist_ok=True)
        pickle.dump((p_star, p_mask), open(cpath + ".tmp", "wb"))
        os.replace(cpath + ".tmp", cpath)
    return p_star, p_mask


def seed_models(fam, seed, dirs=5):
    """Per-seed truth of the design module (HANDOFF UPDATE 2): genprior.draw_truth(fam, rng([seed, FAM_ID, 13]))
    under F1b; M* / oracle_mask fitted on that truth; perturbations around that M* (rng 7); prior = prior chain."""
    key = ("seed", fam, seed, dirs)
    if key in _CACHE:
        return _CACHE[key]
    import numpy as np
    from hydroid_research import fit as F
    from hydroid_research import truth as TR
    from hydroid_research.bench.q1 import LEVELS
    from hydroid_research.design import genprior as G
    v = G.draw_truth(fam, np.random.default_rng([int(seed), FAM_ID[fam], 13]))
    TT = TR.factory("F1b", v)
    p_star, p_mask = _cached_fits(TT, f"seed_{fam}_{int(seed)}")
    pv, _ = G.prior_vehicle(fam)
    rng = np.random.default_rng(7)
    models = {"oracle": p_star, "oracle_mask": p_mask,
              "prior": {k: np.array(x, float, copy=True) for k, x in pv.params.items()}}
    vr = F.rich_view(v)
    for L in LEVELS:
        for d in range(dirs):
            models[f"pert{int(L * 100)}_{d}"] = F.perturb_direction(vr, p_star, L, rng)
    _CACHE[key] = (v, TT, models)
    return _CACHE[key]


def eval_seedtruth(cell, out, log, v0, TT0, task, tname, rs, recipe, chunk, info, t0):
    """Q1-F1B eval with a different truth vehicle per eval seed (paired: seed s = truth draw s + disturbance/noise
    variant s). Hyperparameters are the ones tuned on the base vehicle. One job = (task, recipe, seed chunk) x all
    models, so each seed's oracle fits are paid once."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from hydroid_research import control as C
    from hydroid_research import tasks as T
    from hydroid_research.bench.q1 import stack
    fam, h = cell["family"], cell["hyper"]
    ep = TT0.make_episode(recipe, noisy=True)
    f = jax.jit(jax.vmap(lambda tp, mp, g, ref, cur, x0, nz: ep(tp, mp, g, ref, cur, x0, nz),
                         in_axes=(0, 0, 0, None, 0, None, 0)))
    ref, x0 = jnp.asarray(task["ref"]), jnp.asarray(task["x0"])
    path = os.path.join(out, info["tag"] + ".csv")
    done = _done(path, lambda r: (r["model"], int(r["seed"])))
    dirs = int(cell.get("dirs", 5))
    n_ev = 0
    for s in cell["seeds"]:
        v, TT, models = seed_models(fam, s, dirs)
        tp = TT.params(task)
        names = {"nomodel": ["nomodel"], "mpc_true": ["mpc_true"]}.get(recipe) or \
            [m for m in (cell.get("models") or list(models)) if m in models]
        names = [m for m in names if (m, s) not in done]
        if not names:
            continue
        var = T.variant(task, s)
        mp_star = C.prep_model(v, models["oracle"])
        items = []
        for m in names:
            mp = None if m == "nomodel" else (mp_star if m == "mpc_true" else C.prep_model(v, models[m]))
            items.append(C.recipe_setup(v, mp, task, tname, rs, h))
        rows = []
        for i in range(0, len(items), chunk):
            part = items[i:i + chunk]
            pad = chunk - len(part)
            part = part + [part[-1]] * pad
            k = len(part)
            c, b = f(stack([tp] * k), stack([it[0] for it in part]), stack([it[1] for it in part]), ref,
                     jnp.asarray(np.repeat(var["cur"][None], k, 0)), x0,
                     jnp.asarray(np.repeat(var["noise"][None], k, 0)))
            c, b = np.asarray(c)[:k - pad], np.asarray(b)[:k - pad]
            for m, cc, bb in zip(names[i:i + chunk], c, b):
                rows.append(dict(truth=cell.get("truth"), family=fam, task=tname, env=task["env"], recipe=recipe,
                                 stress=0, model=m, seed=s, cost=float(cc), nonfinite=bool(bb), h1=float(h[0]),
                                 h2=float(h[1])))
        _append(path, rows)
        n_ev += len(rows)
        log(f"{info['tag']}: seed {s} ({len(rows)} episodes) {time.time() - t0:.0f}s")
        _CACHE.pop(("seed", fam, s, dirs), None)
    info.update(n_eval=n_ev, wall_s=time.time() - t0, seed_truth=True)
    return info


def run_part(cell, out, log):
    import numpy as np
    from hydroid_research import control as C
    from hydroid_research import tasks as T
    from hydroid_research.bench.q1 import Runner, TUNE_SEEDS
    fam, tname, recipe, stress = cell["family"], cell["task"], cell["recipe"], int(cell.get("stress", 0))
    truth = cell.get("truth", "F1")
    rs = "mpc" if recipe == "mpc_true" else recipe      # recipe whose gains/hyperparameters the controller uses
    chunk = int(cell.get("chunk", 10 if rs == "mpc" else 100))  # MPC chunk 25 peaked at ~6 GB RSS (local); 10: ~0.8 GB
    if truth in ("F1b", "F1b-gen"):
        v, _, mp_star, models, TT = vehicle_and_models(fam, stress, truth=truth)
        task = T.get_task(v, tname)
        tp = TT.params(task)
        runner = EpRunner(TT.make_episode(recipe, noisy=True), chunk)
    else:
        v, tp, mp_star, models = vehicle_and_models(fam, stress)
        task = T.get_task(v, tname)
        runner = Runner(v, recipe, chunk)
    tag = cell.get("tag") or f"{cell['kind']}_{fam}_{tname}_{recipe}_s{stress}"
    info = dict(cell=cell, tag=tag)
    t0 = time.time()
    if cell["kind"] == "eval_seedtruth":
        return eval_seedtruth(cell, out, log, v, TT, task, tname, rs, recipe, chunk, info, t0)
    if cell["kind"] == "tune":
        n = int(cell["grid"])
        if cell.get("points"):          # explicit extension points beyond an edge optimum (gidx = 10000 + k)
            grid = {10000 + k: tuple(map(float, pt)) for k, pt in enumerate(cell["points"])}
            idx = sorted(grid)
        else:
            grid = C.hyper_grid(rs, n)
            idx = cell.get("idx") or list(range(len(grid)))
        seeds = cell.get("seeds") or list(TUNE_SEEDS)
        path = os.path.join(out, tag + ".csv")
        done = _done(path, lambda r: (int(r["gidx"]), int(r["seed"])))
        todo = [(i, s) for i in idx for s in seeds if (i, s) not in done]
        for j in range(0, len(todo), chunk):
            part = todo[j:j + chunk]
            items = []
            for i, s in part:
                mp, g = C.recipe_setup(v, mp_star, task, tname, rs, grid[i])
                items.append((mp, g, T.variant(task, s)))
            c, b = runner(tp, items, task)
            _append(path, [dict(truth=truth, family=fam, task=tname, recipe=recipe, stress=stress, grid=n, gidx=i,
                                h1=float(grid[i][0]), h2=float(grid[i][1]), seed=s, cost=float(cc), nonfinite=bool(bb))
                           for (i, s), cc, bb in zip(part, c, b)])
            log(f"{tag}: {j + len(part)}/{len(todo)} {time.time() - t0:.0f}s")
        info.update(n_eval=len(todo), wall_s=time.time() - t0)
        return info
    # eval
    h = cell["hyper"]
    label_sfx = ""
    if h == "adapt":
        # Q1-F1B: tune with M* on the truth (tune seeds) on the protocol grid (n = grid); if the optimum is on an
        # edge, also tune on the grid widened one decade past both ends (n = grid_wide) and keep the best of both.
        n = int(cell.get("grid", 10))
        ht, tinfo = tune_grid(v, recipe, runner, tp, mp_star, task, tname, C.hyper_grid(rs, n), n)
        info["inline_tune"] = dict(h=list(map(float, ht)), **tinfo, widened=False)
        if tinfo["edge"]:
            (_, a0, a1), (_, b0, b1) = C.HYPER[rs]
            nw = int(cell.get("grid_wide", 16))
            gw = [(a, b) for a in np.geomspace(a0 / 10, a1 * 10, nw) for b in np.geomspace(b0 / 10, b1 * 10, nw)]
            hw, tw = tune_grid(v, recipe, runner, tp, mp_star, task, tname, gw, nw)
            info["inline_tune_wide"] = dict(h=list(map(float, hw)), **tw)
            if tw["best_cost"] <= tinfo["best_cost"]:
                ht = hw
            info["inline_tune"].update(h=list(map(float, ht)), widened=True, edge_after=tw["edge"],
                                       budget_total=tinfo["budget_truth_evals"] + tw["budget_truth_evals"])
        h = [float(ht[0]), float(ht[1])]
    elif h in ("inline", "wide"):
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
        from hydroid_research.bench.q1 import tune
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
    if recipe == "mpc_true":
        names = ["mpc_true"]          # MPC on the true F1b dynamics: the model argument is ignored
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
                mp = None if m == "nomodel" else (mp_star if m == "mpc_true" else C.prep_model(v, models[m]))
                prepped[m] = C.recipe_setup(v, mp, task, tname, rs, hm.get(m, h))
            items.append((*prepped[m], variants[s]))
        c, b = runner(tp, items, task)
        _append(path, [dict(truth=truth, family=fam, task=tname, env=task["env"], recipe=label, stress=stress, model=m, seed=s,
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
