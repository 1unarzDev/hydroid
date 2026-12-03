"""Cluster cell runner for Q2-R2 (hydroid/cluster/RECIPE.txt).

  python -m hydroid_research.design.cluster_runner --job J --cells cells.json --out DIR

Cell modes:
  Every mode takes an optional "truth" key: a hydroid_research.truth.factory tier ("F1", "F1b", "F1b:wall=0,...") or the
  legacy source name "gen" (default, planar generator truth). The same cells with truth="F1b" re-run a wave on F1b.
  hyper  : {"mode":"hyper","fam","task","recipe","grid_n"}  MVE-Q1 recipe-hyperparameter tuning (bench.q1.tune) on
           the generator truth chain of the named vehicle with M*_rich, tuning variants 1000/1001.
  tune   : {"mode":"tune","fam","arm","h_index","h","dev_seeds","arenas"}  one design-arm hyperparameter config on the
           DEV truth seeds x arenas; regret (frozen Q1, lqr+mpc) at 600 and 900 s.
  report : {"mode":"report","fam","arena","seed","arms":{name:h}}  reported seeds; per arm: steps log, info proxies on
           the 60 s grid, frozen-Q1 regret (lqr, mpc) on the 150 s grid, decision times. Each arm is written to its own
           file as it completes and skipped on restart (checkpointing for interruptible boxes).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np


def _threads():
    n = os.environ.get("HYDROID_THREADS")
    if n:
        os.environ.setdefault("OMP_NUM_THREADS", n)


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def _tier(c):
    """Truth tier of a cell (hydroid_research.truth.factory key) or None for the legacy planar generator truth."""
    from .run import resolve_truth
    return resolve_truth("gen", c.get("truth"))[1]


def _estimator_ctx(c):
    """{"estimator": "core"}: run every arm on the shared est.core estimator (hydroid_research.est.design_adapter, D0037;
    equivalent to the design estimator to < 1e-8); default: the design package's own estimator."""
    import contextlib
    if c.get("estimator") == "core":
        from ..est.design_adapter import patched_design
        return patched_design()
    return contextlib.nullcontext()


def run_hyper(c, out):
    from ..bench import q1 as Q1
    from .. import control as C, fit as F, planar as P, tasks as T
    from . import genprior as G
    v = G.truth_base(c["fam"])
    task = T.get_task(v, c["task"])
    runner = Q1.Runner(v, c["recipe"], 8)
    tier = _tier(c)
    if tier is None:
        p_star, _ = F.fit_oracle(v, anchor="bollard", cls="rich")
        tp = P.to_jax(v.params)
    else:                       # the same Q1 rule on another truth tier: M*_rich of THAT truth controls it
        import jax
        from . import run as R
        from .. import truth as TR
        name, knobs = R.parse_truth(tier)
        Tr = TR.factory(name, v, **knobs)
        p_star, _ = Tr.fit_oracle(anchor="bollard", cls="rich")
        tp = Tr.params(task)
        ep = Tr.make_episode(c["recipe"], noisy=True)
        runner.f = jax.jit(jax.vmap(lambda tp_, mp, g, ref, cur, x0, nz: ep(tp_, mp, g, ref, cur, x0, nz),
                                    in_axes=(None, 0, 0, None, 0, None, 0)))
    h, info = Q1.tune(v, c["recipe"], runner, tp, C.prep_model(v, p_star), task, c["task"],
                      int(c.get("grid_n", 6)))
    res = dict(cell=c, h=[float(x) for x in h], info=info, truth=tier or "F1")
    json.dump(_jsonable(res), open(os.path.join(out, "hyper.json"), "w"), indent=1)
    return dict(best_cost=info["best_cost"], n_evals=info["budget_truth_evals"], edge=float(len(info["edge"])))


def run_card(c, out):
    """Design artifacts of a generator card: H_R for the primary recipes (lqr, mpc) and the task projection."""
    from . import genprior as G, model as M
    fam = c["fam"]
    card = G.make_card(fam)
    M.setup_structures(card, lambda cd, terms: G.extra_scale(fam, cd, terms))
    res = dict(fam=fam)
    for r in ("lqr", "mpc"):
        t0 = time.time()
        res[f"H_{r}"] = M.compute_HR(card, recipe=r).tolist()
        res[f"hr_info_{r}"] = dict(card.hr_info, wall_s=time.time() - t0)
    res["P_task"] = M.task_projection(card, recipe="lqr").tolist()
    res["extras"] = [list(map(int, e)) for e in card.extras]
    res["sd0"] = card.sd0.tolist()
    json.dump(_jsonable(res), open(os.path.join(out, f"card_{fam}.json"), "w"), indent=1)
    return dict(tr_lqr=float(np.trace(np.asarray(res["H_lqr"]))), tr_mpc=float(np.trace(np.asarray(res["H_mpc"]))))


def _tasks(c):
    """Cell "tasks": None | "all" | list of task names (JSON list -> tuple, hashable for the RegretEval cache)."""
    t = c.get("tasks")
    return tuple(t) if isinstance(t, list) else t


def _recipes(c):
    """Cell "recipes": None (frozen primary lqr+mpc) or a list, e.g. ["lqr"] (Q2-F1B: LQR-only suite, D0045)."""
    r = c.get("recipes")
    return tuple(r) if r else None


def run_tune(c, out):
    from . import run as R, baselines as BL
    rows = []
    for an in c["arenas"]:
        for s in c["dev_seeds"]:
            cell = R.Cell(c["fam"], an, s, source=c.get("source", "gen"), truth=c.get("truth"))
            arm = BL.make_arm(c["arm"], cell.truth, cell.card, c["h"])
            with _estimator_ctx(c):
                log, phis, dec = R.run_arm(cell, arm)
            ks = R.on_grid(log, np.array([600.0, 900.0]))
            reg = R.regret_q1(cell, [phis[k] for k in ks], tasks=_tasks(c), recipes=_recipes(c))
            rows.append(dict(arena=an, seed=s, n_prims=len(log) - 1, t_end=log[-1]["t"],
                             incidents=log[-1]["incidents"], **{f"{r}_{t}": float(reg[r][i])
                                                                for r in reg if r.startswith(("lqr", "mpc", "primary"))
                                                                for i, t in enumerate((600, 900))}))
    obj = float(np.mean([np.log1p(0.5 * (r["primary_600"] + r["primary_900"])) for r in rows]))
    json.dump(_jsonable(dict(cell=c, rows=rows, objective=obj, truth=_tier(c) or "F1")), open(os.path.join(out, "tune.json"), "w"), indent=1)
    return dict(objective=obj, incidents=float(sum(r["incidents"] for r in rows)))


def run_report(c, out):
    """One (family, arena, seed, arm) per cell; regret (frozen Q1, lqr + mpc, clipped/signed/clip fraction) at EVERY
    primitive completion (TTR resolution = per primitive) plus t = 0; info proxies on the 60 s grid."""
    from . import run as R, baselines as BL
    # REV-WAVES keys (absent = previous behaviour): "budget" water-time budget (s); "card_sanitize" the card handed to
    # the controller during the run (ceiling objective + main regret; run.SANITIZE); "eval_sanitize" list of extra
    # variants whose regret is recomputed on the same phis (regret_<variant>, prior_<variant>)
    budget = float(c.get("budget", R.BUDGET))
    R.SANITIZE = c.get("card_sanitize", "prior")
    cell = R.Cell(c["fam"], c["arena"], c["seed"], source=c.get("source", "gen"), truth=c.get("truth"))
    cell.suite = c.get("suite")          # tier suite (Q1-F1B): the ceiling's objective and the default regret use it
    if c.get("recipe_hyper"):            # MPC-WAVE: recipe hyperparameter file shipped in hydroid/design/ (absent = tier default)
        cell.hyper_override = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), c["recipe_hyper"])))
    tag = f'{c["fam"]}_{c["arena"]}_s{c["seed"]}'
    if c.get("with_prior"):
        pfile = os.path.join(out, f"prior_{tag}.json")
        reg = R.regret_q1(cell, [cell.card.mu0, cell.phi_star], recipes=_recipes(c))
        m0 = R._prior_metrics(cell)
        json.dump(_jsonable(dict(prior={r: float(reg[r][0]) for r in reg}, phi_star_mask={r: float(reg[r][1]) for r in reg},
                                 prior_metrics=dict(zip(("logdet", "a_hr", "perr", "hr_err"), m0)),
                                 guard=getattr(cell.truth, "guard", []), truth=_tier(c) or "F1")),
                  open(pfile, "w"), indent=1)
    name, h = c["arm"], c.get("h")
    f = os.path.join(out, f"arm_{tag}_{name}.json")
    t0 = time.time()
    arm = BL.make_arm(name, cell.truth, cell.card, h)
    with _estimator_ctx(c):
        log, phis, dec = R.run_arm(cell, arm, budget)
    kg = R.on_grid(log, R.GRID)
    reg = R.regret_q1(cell, phis, tasks=_tasks(c), recipes=_recipes(c))
    extra = {}
    run_san = R.SANITIZE
    for v in c.get("eval_sanitize") or []:
        R.SANITIZE = v
        rv = R.regret_q1(cell, phis, tasks=_tasks(c), recipes=_recipes(c))
        extra[f"regret_{v}"] = [dict(t=float(log[k]["t"]), k=k, **{r: float(rv[r][k]) for r in rv})
                                for k in range(len(log))]
        if c.get("with_prior"):
            pv = R.regret_q1(cell, [cell.card.mu0, cell.phi_star], recipes=_recipes(c))
            extra[f"prior_{v}"] = {r: float(pv[r][0]) for r in pv}
            extra[f"phi_star_mask_{v}"] = {r: float(pv[r][1]) for r in pv}
    R.SANITIZE = run_san
    if c.get("eval_sanitize"):              # how often the prior clamps bind on the estimated cards (R2)
        from . import model as MD
        v = cell.card.v
        cl = []
        for ph in phis:
            p = MD.assemble(cell.truth, cell.card, ph)
            kr = np.asarray(p["kr"], float)
            cl.append(dict(kr_neg=int(np.sum(kr < 0)), kr_clamp=int(np.sum(kr < 0.2 * np.asarray(v.params["kr"]))),
                           M_clamp=int(sum(p["M"][i, i] < 0.5 * v.mrb[i, i] for i in range(3))),
                           M_notpd=bool(np.linalg.eigvalsh(0.5 * (p["M"] + p["M"].T)).min() <= 0)))
        extra["clamp"] = cl
    res = dict(fam=c["fam"], arena=c["arena"], seed=c["seed"], arm=name, h=h, truth=_tier(c) or "F1",
               estimator=c.get("estimator", "design"),
               hyper_source=next(iter(cell._reval.values())).hyper_source, log=log,
               grid=[dict(t=float(t), k=int(k), **{m: log[k][m] for m in ("logdet", "a_hr", "perr", "hr_err")})
                     for t, k in zip(R.GRID, kg)],
               regret=[dict(t=float(log[k]["t"]), k=k, **{r: float(reg[r][k]) for r in reg}) for k in range(len(log))],
               dec_s=dec, incidents=R.run_arm.last_incidents, wall_s=time.time() - t0, budget=budget,
               card_sanitize=run_san, **extra)
    json.dump(_jsonable(res), open(f, "w"))
    fin = [k for k in range(len(log)) if log[k]["t"] <= budget + 1e-9][-1]
    return dict(regret_final=float(reg["primary"][fin]), n_prims=float(len(log) - 1),
                incidents=float(len(R.run_arm.last_incidents)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int, required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    _threads()
    raw = json.load(open(a.cells))
    cells = raw.get("jobs") if isinstance(raw, dict) else raw
    c = cells[a.job]
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    m = {"hyper": run_hyper, "card": run_card, "tune": run_tune, "report": run_report}[c["mode"]](c, a.out)
    m["wall_s"] = time.time() - t0
    json.dump({k: float(v) for k, v in m.items() if np.isfinite(v)}, open(os.path.join(a.out, "metrics.json"), "w"))
    print(json.dumps(m))


if __name__ == "__main__":
    main()
