"""REFSCORE-ALL (owner priority 3) cell runner: regret references on every stored vehicle set.

Cell modes (one cell per job; cells.json list of dicts):
  refs     {seed, kind: f1b|t3}            LQR per-variant costs (variants 0-2) of M*_rich raw, sanitize(card, M*_rich)
                                           and the prior card mu0 (t = 0 check) + RegretEval J* check   [reference (a)]
  true     {seed, kind, task}              per-variant costs of mpc_true (truth-model MPC, frozen Q1-F1B mpc_true hyper)
                                           and MPC(M*_rich raw) (frozen Q1-F1B mpc hyper)                [reference (b)]
  coreeval {seed, phis: {est: [[k, t, phi], ...]}}  per-task LQR regret of stored CORE-TTR phis via run.regret_q1
Usage: python -m hydroid_research.design.refall_runner --job J --cells cells.json --out DIR
"""
import argparse
import json
import os
import sys
import time

import numpy as np

def _q1f1b_mpc():
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "refall_q1f1b_hyper.json")
    d = json.load(open(p))
    return {t: tuple(v["h"]) for t, v in d["mpc"]["rov"].items()}, {t: tuple(v["h"]) for t, v in d["mpc_true"]["rov"].items()}


def _cell(seed, kind, suite):
    from . import run as R
    if kind == "t3":
        from ..truth import t3_rov as T3
        c = R.Cell("rov", "pool18x12", int(seed), source=T3.SOURCE, truth=T3.TRUTH)
    else:
        c = R.Cell("rov", "pool18x12", int(seed), source="gen", truth="F1b")
    c.suite = list(suite)
    return c


def _suite(kind):
    return ("step",) if kind == "t3" else ("step", "eight")


def per_variant(ev, tname, plist, recipe, h):
    """(n_models, n_var) costs on task tname; same code path as RegretEval._J without the variant mean. chunk = ev.chunk."""
    import jax
    import jax.numpy as jnp
    from .. import control as C
    task, vs = ev.tasks[tname], ev.vars[tname]
    f = ev._fn(recipe)
    ref, x0 = jnp.asarray(task["ref"]), jnp.asarray(task["x0"])
    tp = ev.T.params(task)
    out = np.zeros((len(plist), len(vs)))
    for mi, p in enumerate(plist):
        mp = C.prep_model(ev.v, p)
        mp_, g = C.recipe_setup(ev.v, mp, task, tname, "mpc" if recipe == "mpc_true" else recipe, h)
        items = [(mp_, g, var) for var in vs]
        for i in range(0, len(items), ev.chunk):
            part = items[i:i + ev.chunk]
            pad = ev.chunk - len(part)
            part = part + [part[-1]] * pad
            st = lambda xs: jax.tree_util.tree_map(lambda *a: jnp.stack([jnp.asarray(x) for x in a]), *xs)
            c, b = f(tp, st([it[0] for it in part]), st([it[1] for it in part]), ref,
                     jnp.asarray(np.stack([it[2]["cur"] for it in part])), x0,
                     jnp.asarray(np.stack([it[2]["noise"] for it in part])))
            c = np.where(np.asarray(b), np.inf, np.asarray(c))[:len(part) - pad]
            out[mi, i:i + len(c)] = c
    return out


def do_refs(c):
    from . import q1regret as Q, model as M, run as R
    t0 = time.time()
    kind, suite = c["kind"], _suite(c["kind"])
    cell = _cell(c["seed"], kind, suite)
    p_raw = cell.p_rich
    p_san = M.sanitize(cell.card, p_raw)
    p_prior = R.model_params(cell, cell.card.mu0)
    ev = Q.RegretEval("rov", cell.truth, p_raw, recipes=("lqr",), n_var=3, truth_obj=cell.T_eval, tasks=suite)
    J = {k: per_variant(ev, k, [p_raw, p_san, p_prior], "lqr", ev.h("lqr", k)) for k in ev.tasks}
    reg_prior = R.regret_q1(cell, [cell.card.mu0], tasks=suite, recipes=("lqr",))
    diff = {k: float(np.max(np.abs(np.asarray(p_san[k], float) - np.asarray(p_raw[k], float)))) for k in p_raw if k in p_san}
    return dict(mode="refs", seed=int(c["seed"]), kind=kind, tasks=list(ev.tasks),
                J_mstar_raw=[J[k][0].tolist() for k in ev.tasks], J_mstar_san=[J[k][1].tolist() for k in ev.tasks],
                J_prior=[J[k][2].tolist() for k in ev.tasks], J_star_check=[float(ev.J_star["lqr"][k]) for k in ev.tasks],
                prior_regret_lqr=float(reg_prior["lqr"][0]), prior_regret_signed=float(reg_prior["lqr_signed"][0]),
                h_lqr={k: list(ev.h("lqr", k)) for k in ev.tasks}, hyper_source=ev.hyper_source,
                sanitize_maxabs_change=diff, kr_mstar=np.asarray(p_raw.get("kr", []), float).tolist(),
                kr_card=np.asarray(cell.card.v.params["kr"], float).tolist(), wall_s=time.time() - t0)


def do_true(c):
    from . import q1regret as Q
    t0 = time.time()
    kind, task = c["kind"], c["task"]
    cell = _cell(c["seed"], kind, _suite(kind))
    h_mpc, h_true = _q1f1b_mpc()
    ev = Q.RegretEval("rov", cell.truth, cell.p_rich, recipes=(), n_var=int(c.get("n_var", 3)), truth_obj=cell.T_eval,
                      tasks=(task,), chunk=int(c.get("chunk", 1)))
    out = dict(mode="true", seed=int(c["seed"]), kind=kind, task=task, h_mpc_true=list(h_true[task]), h_mpc=list(h_mpc[task]))
    t1 = time.time()
    out["J_mpc_true"] = per_variant(ev, task, [cell.p_rich], "mpc_true", h_true[task])[0].tolist()
    out["wall_mpc_true_s"] = time.time() - t1
    if c.get("with_mpc", True):
        t1 = time.time()
        out["J_mpc_mstar"] = per_variant(ev, task, [cell.p_rich], "mpc", h_mpc[task])[0].tolist()
        out["wall_mpc_s"] = time.time() - t1
    out["wall_s"] = time.time() - t0
    return out


def do_coreeval(c):
    from . import run as R
    t0 = time.time()
    cell = _cell(c["seed"], "f1b", ("step", "eight"))
    rows = []
    for est, lst in c["phis"].items():
        if not lst:
            continue
        reg = R.regret_q1(cell, [np.asarray(x[2]) for x in lst], tasks=("step", "eight"), recipes=("lqr",))
        for q, (k, t, _) in enumerate(lst):
            rows.append(dict(est=est, k=int(k), t=float(t), lqr=float(reg["lqr"][q]), lqr_signed=float(reg["lqr_signed"][q]),
                             step=float(reg["lqr@step"][q]), eight=float(reg["lqr@eight"][q])))
    return dict(mode="coreeval", seed=int(c["seed"]), rows=rows, wall_s=time.time() - t0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int, required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    sys.path.insert(0, os.getcwd())
    os.makedirs(a.out, exist_ok=True)
    c = json.load(open(a.cells))[a.job]
    fns = {"refs": do_refs, "true": do_true, "coreeval": do_coreeval}
    met = {}
    for i, sc in enumerate(c["sub"] if c["mode"] == "multi" else [c]):
        tag = f'{sc["mode"]}_{sc.get("kind", "f1b")}_s{sc["seed"]}' + (f'_{sc["task"]}' if "task" in sc else "")
        path = os.path.join(a.out, f"{tag}.json")
        if os.path.exists(path):          # checkpoint: interrupted box resumes at the next sub-cell
            continue
        res = fns[sc["mode"]](sc)
        json.dump(res, open(path, "w"))
        met[f"wall_s_{i}"] = float(res["wall_s"])
        for k in ("J_mpc_true", "J_mpc_mstar"):
            if k in res:
                met[f"{k}_mean_{i}"] = float(np.mean(res[k])) if np.all(np.isfinite(res[k])) else -1.0
        print(f"{tag}: {res['wall_s']:.0f}s", flush=True)
    json.dump(met, open(os.path.join(a.out, "metrics.json"), "w"))


if __name__ == "__main__":
    main()
