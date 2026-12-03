"""GENX-G0 qualification gate: cell runner (one job = one generator draw x recipes [x tasks]).

  python -m hydroid_research.bench.genx_g0 --job J --cells cells.json --out DIR

Pre-registered in docs/experiments/GENX-G0/analysis_plan.json (sha256 in plan_freeze.sha256). Per draw
(family, layout, seed): GENX-TRUTH top-speed exclusion check -> task rule v2 capability trials on the F1b truth
(tasks_generic.capability_trials, commanded through the prior card's actuator map) -> generic tasks (v1 fractions) ->
models {oracle = M* (rich class, F1b fit), oracle_mask (identifier class), phistar (card assembly of the bollard-anchored
identifier-class fit, sanitized as in design.run), prior (prior chain + weighed M_RB)} -> per task x recipe: hyper
tuned with M* on the truth (tune variants 1000/1001, 10 x 10 control.HYPER grid, widened 16 x 16 one decade past
both ends when the optimum is on an edge; Q1-F1B "adapt") then every model on eval variants 100..104.
nomodel = the no-model PID tuned on the truth with the same budget (thr_full: ctpid structure; fin: nomodel_fin;
thr_under: control._nomodel_thr_sh speed + heading PID).

Cell keys: family, layout, seed, recipes (list of lqr | mpc | nomodel), tasks (optional subset), eval_seeds,
tune_seeds, grid, grid_wide, chunk. Writes DIR/draw_<fam>_<lay>_<seed>.json (exclusion check, capabilities, task
rules, timings), DIR/ep_<tag>.csv (episode rows; appended per task x recipe, skipped on restart), DIR/metrics.json.
"""
from __future__ import annotations

import argparse
import json
import os
import time

from hydroid_research.bench.q1_cell import _append, _chunk_accel, _done, _threads, EpRunner, tune_grid

EVAL_SEEDS = (100, 101, 102, 103, 104)
TUNE_SEEDS = (1000, 1001)
MODELS = ("oracle", "oracle_mask", "phistar", "prior")
MPC_MODELS = ("oracle", "oracle_mask", "prior")      # secondary recipe: no phistar arm
MPC_GRID = 3                                         # secondary recipe: 3 x 3 tuning grid, no widening
MPC_T_MAX = 250.0                                    # secondary recipe: tasks longer than this (s) are not run


# ------------------------------------------------------------------------------------------------ exclusion check
def surge_cmd(v):
    """GENX-TRUTH pure-surge command (validate.surge_cmd): pinv allocation of a unit surge force, max |c| = 1."""
    import numpy as np
    if v.kind == "fin":
        return np.array([1.0, 0.0])
    Bm = np.asarray(v.params["B"])
    f = np.linalg.pinv(Bm) @ np.array([1.0, 0.0, 0.0])
    kk = np.where(f >= 0, v.params["kf"], v.params["kr"])
    c = np.sign(f) * np.sqrt(np.abs(f) / kk)
    return c / np.max(np.abs(c))


def ustraight(T, v, c, tier):
    """GENX-TRUTH straight-line top speed (post.ustraight): surge balance at v = r = 0 under command c."""
    import jax.numpy as jnp
    import numpy as np
    from scipy.optimize import brentq
    from hydroid_research import planar as P
    from hydroid_research.truth import f1b as B
    th = np.asarray(v.params["Theta"])
    tp = T.params({"env": "ex"})

    def f(u):
        nu = np.array([u, 0.0, 0.0])
        if tier == "F1":
            X = float(P.tau_act({k: jnp.asarray(x) for k, x in v.params.items()}, v.kind, jnp.asarray(nu),
                                jnp.asarray(c))[0])
        else:
            X = float((B.tau_thr if v.kind == "thr" else B.tau_fin)(T.flags, tp, jnp.asarray(nu), jnp.asarray(c))[0])
            if T.flags["crossflow"]:
                X += float(B.strip_force(tp, jnp.asarray(nu))[0])
        th_ = T.tp_np["Theta"] if tier == "F1b" else th
        return X + float(th_[0] @ P.phi_np(nu[None])[0])
    if f(1e-6) <= 0:              # no forward thrust surplus even at rest: straight-line top speed 0 (fails the check)
        return 0.0
    hi = 0.05
    while f(hi) > 0 and hi < 20:
        hi *= 1.5
    return brentq(f, 1e-6, hi) if f(hi) <= 0 else np.inf


def top_speed_check(g):
    """GENX-TRUTH frozen (revised) max_speed check: straight-line F1 top speed within 0.4-1.25 x card U_max and
    F1b / F1 straight-line top speed in 0.5-1.0. Returns (passes, details)."""
    from hydroid_research import truth as TR
    v = g.vehicle
    c = surge_cmd(v)
    U1 = ustraight(TR.factory("F1", v), v, c, "F1")
    Ub = ustraight(g.truth, v, c, "F1b")
    Uc = float(g.meta["metrics"]["U_max"])
    r1 = U1 / Uc
    rb = Ub / U1 if U1 > 0 else float("nan")
    ok = bool(0.4 <= r1 <= 1.25 and 0.5 <= rb <= 1.0)
    return ok, dict(U_straight_F1=float(U1), U_straight_F1b=float(Ub), U_card=Uc, F1_over_card=float(r1),
                    F1b_over_F1=float(rb), passes=ok)


# ------------------------------------------------------------------------------------------------ draw setup
_CACHE = {}


def setup_draw(family, layout, seed):
    """(g, prior vehicle, capability card, tasks, models dict, info)."""
    key = (family, layout, int(seed))
    if key in _CACHE:
        return _CACHE[key]
    import numpy as np
    from hydroid_research.design import genprior as GP
    from hydroid_research.design import model as M
    from hydroid_research.gen import genx
    from hydroid_research import tasks_generic as TG
    t0 = time.time()
    g = genx.draw(family, layout, int(seed))
    _, _, ex = genx.design_card(family, layout, int(seed))
    pv, _ = GP.prior_from_export(ex)
    info = dict(family=family, layout=layout, seed=int(seed), cls_ctrl=g.cls)
    ok, chk = top_speed_check(g)
    info["top_speed_check"] = chk
    info["excluded"] = not ok
    if not ok:
        out = (g, pv, None, None, None, info)
        _CACHE[key] = out
        return out
    t1 = time.time()
    cap = TG.capability_trials(g.truth, pv)
    info["t_trials_s"] = time.time() - t1
    feas, dur = TG.feasible_tasks(cap)
    info["task_durations_s"] = {k: float(x) for k, x in dur.items()}
    info["infeasible_tasks"] = [k for k in TG.APPLIES[cap["cls"]] if k not in feas]
    tasks = TG.generic_tasks(g.vehicle, cap, only=feas)
    info["capabilities"] = dict({k: cap[k] for k in ("cls", "kind", "F_surge", "m_rb", "Iz_rb", "a_max", "V_max",
                                                      "V_omni", "trim")},
                                r_max_uc=cap["r_max"](0.8 * cap["V_max"]),
                                r_max_umid=cap["r_max"](0.55 * cap["V_max"]),
                                alpha_uc=cap["alpha"](0.8 * cap["V_max"]))
    info["trials"] = cap["trials"]
    info["task_rules"] = {k: {kk: float(vv) for kk, vv in t["rules"].items()} | dict(T_s=len(t["ref"]) * 0.1,
                                                                                   mode=t["mode"])
                          for k, t in tasks.items()}
    info["rule_hash_v2"] = TG.rule_hash_v2()
    try:
        c1 = TG.capability_summary(g.vehicle)
        info["capabilities_v1_card"] = {k: c1[k] for k in ("a_max", "V_max", "V_omni", "r_max_uc", "alpha_uc")}
    except Exception as e:                                   # diagnostic only
        info["capabilities_v1_card"] = repr(e)
    # models
    t1 = time.time()
    TT = g.truth
    _chunk_accel(TT)
    p_star, _ = TT.fit_oracle(n=20000, cls="rich")
    p_mask, _ = TT.fit_oracle(n=20000, cls="mask")
    card = g.card
    phi_star = M.phi_of(g.vehicle, p_mask, card.names, card.free)
    p_phi = M.sanitize(card, M.assemble(g.vehicle, card, phi_star))
    models = {"oracle": p_star, "oracle_mask": p_mask, "phistar": p_phi,
              "prior": {k: np.array(x, float, copy=True) for k, x in pv.params.items()}}
    info["t_fits_s"] = time.time() - t1
    info["t_setup_s"] = time.time() - t0
    out = (g, pv, cap, tasks, models, info)
    _CACHE[key] = out
    return out


# ------------------------------------------------------------------------------------------------ one task x recipe
def run_task_recipe(cell, g, tasks, models, tname, recipe, out, log, info):
    import numpy as np
    from hydroid_research import control as C
    from hydroid_research import tasks as T
    v, TT = g.vehicle, g.truth
    task = tasks[tname]
    tag = f"{cell['family']}_{cell['layout']}_{cell['seed']}"
    path = os.path.join(out, f"ep_{tag}.csv")
    done = _done(path, lambda r: (r["task"], r["recipe"], r["model"], int(r["seed"])))
    names = ["nomodel"] if recipe == "nomodel" else list(MPC_MODELS if recipe == "mpc" else MODELS)
    if recipe == "mpc" and len(task["ref"]) * 0.1 > float(cell.get("mpc_t_max", MPC_T_MAX)):
        info.setdefault("mpc_skipped_long", []).append(dict(task=tname, T_s=len(task["ref"]) * 0.1))
        return None
    seeds = list(cell.get("eval_seeds") or EVAL_SEEDS)
    if all((tname, recipe, m, s) in done for m in names for s in seeds):
        return None
    chunk = int(cell.get("chunk", 10 if recipe == "mpc" else 100))
    tp = TT.params(task)
    runner = EpRunner(TT.make_episode(recipe, noisy=True), chunk)
    mp_star = C.prep_model(v, models["oracle"])
    t0 = time.time()
    n = int(cell.get("grid", MPC_GRID if recipe == "mpc" else 10))
    import hydroid_research.bench.q1 as Q1
    Q1.TUNE_SEEDS = tuple(cell.get("tune_seeds") or TUNE_SEEDS)
    ht, tinfo = tune_grid(v, recipe, runner, tp, mp_star, task, tname, C.hyper_grid(recipe, n), n)
    tun = dict(h=list(map(float, ht)), **tinfo, widened=False)
    if tinfo["edge"] and recipe != "mpc":
        (_, a0, a1), (_, b0, b1) = C.HYPER[recipe]
        nw = int(cell.get("grid_wide", 16))
        gw = [(a, b) for a in np.geomspace(a0 / 10, a1 * 10, nw) for b in np.geomspace(b0 / 10, b1 * 10, nw)]
        hw, tw = tune_grid(v, recipe, runner, tp, mp_star, task, tname, gw, nw)
        if tw["best_cost"] <= tinfo["best_cost"]:
            ht = hw
        tun.update(h=list(map(float, ht)), widened=True, edge_after=tw["edge"], best_cost_wide=tw["best_cost"],
                   budget_total=tinfo["budget_truth_evals"] + tw["budget_truth_evals"])
    t_tune = time.time() - t0
    h = [float(ht[0]), float(ht[1])]
    items, keys, failed = [], [], {}
    for m in names:
        try:                 # a model whose controller cannot be synthesised (e.g. singular M) = failed episodes
            mp = None if m == "nomodel" else C.prep_model(v, models[m])
            mp_, gg = C.recipe_setup(v, mp, task, tname, recipe, h)
            if not all(np.all(np.isfinite(np.asarray(x))) for x in gg.values() if hasattr(x, "shape")):
                raise FloatingPointError("non-finite controller gains")
        except (np.linalg.LinAlgError, FloatingPointError, ValueError) as e:
            failed[m] = repr(e)
            continue
        for s in seeds:
            items.append((mp_, gg, T.variant(task, s)))
            keys.append((m, s))
    t1 = time.time()
    c, b = runner(tp, items, task) if items else (np.zeros(0), np.zeros(0, bool))
    for m in failed:         # recorded as non-finite episodes at the episode cap (1e4), as a blown-up episode
        keys += [(m, s) for s in seeds]
        c = np.r_[c, np.full(len(seeds), 1e4)]
        b = np.r_[b, np.ones(len(seeds), bool)]
    t_eval = time.time() - t1
    _append(path, [dict(family=cell["family"], layout=cell["layout"], seed_draw=cell["seed"], cls=task["cls"],
                        task=tname, recipe=recipe, model=m, seed=s, cost=float(cc), nonfinite=bool(bb), h1=h[0],
                        h2=h[1]) for (m, s), cc, bb in zip(keys, c, b)])
    rec = dict(tune=tun, t_tune_s=t_tune, t_eval_s=t_eval, n_tune_evals=tun.get("budget_total",
                                                                                tinfo["budget_truth_evals"]),
               n_eval_eps=len(items), synthesis_failed=failed)
    info.setdefault("units", {})[f"{tname}/{recipe}"] = rec
    log(f"{tag} {tname}/{recipe}: tune {t_tune:.0f}s eval {t_eval:.0f}s h={h} edge={tinfo['edge']}")
    return rec


def run_cell(cell, out, log):
    fam, lay, seed = cell["family"], cell["layout"], int(cell["seed"])
    t0 = time.time()
    g, pv, cap, tasks, models, info = setup_draw(fam, lay, seed)
    tag = f"{fam}_{lay}_{seed}"
    jpath = os.path.join(out, f"draw_{tag}" + (f"_{cell['part']}" if cell.get("part") else "") + ".json")
    info = dict(info, cell=cell)
    if info["excluded"]:
        log(f"{tag}: EXCLUDED by the top-speed check {info['top_speed_check']}")
        json.dump(info, open(jpath, "w"), indent=1, default=float)
        return info
    tl = [t for t in (cell.get("tasks") or list(tasks)) if t in tasks]
    for rec in cell.get("recipes", ["lqr", "nomodel"]):
        for tn in tl:
            run_task_recipe(cell, g, tasks, models, tn, rec, out, log, info)
            json.dump(info, open(jpath, "w"), indent=1, default=float)
    info["t_cell_s"] = time.time() - t0
    json.dump(info, open(jpath, "w"), indent=1, default=float)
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
        try:
            infos.append(run_cell(p, a.out, log))
        except Exception as e:            # recorded (draw json + metrics g0_errors), never hidden; the job stays valid
            import traceback
            tb = traceback.format_exc()
            log(f"ERROR {p.get('family')}/{p.get('layout')}/{p.get('seed')}: {e!r}\n{tb}")
            err = dict(family=p.get("family"), layout=p.get("layout"), seed=p.get("seed"), cell=p, error=repr(e),
                       traceback=tb[-3000:], excluded=None)
            json.dump(err, open(os.path.join(a.out, f"error_{p.get('family')}_{p.get('layout')}_{p.get('seed')}"
                                                    f"{'_' + p['part'] if p.get('part') else ''}.json"), "w"), indent=1)
            infos.append(dict(error=repr(e)))
        jax.clear_caches()
    commit = open("COMMIT").read().strip() if os.path.exists("COMMIT") else None
    json.dump(dict(job=a.job, wall_s=time.time() - t0, commit=commit, n_parts=len(parts)),
              open(os.path.join(a.out, f"job_{a.job:04d}.json"), "w"), indent=1)
    json.dump(dict(g0_parts=float(len(parts)), g0_wall_s=time.time() - t0,
                   g0_excluded=float(sum(bool(i.get("excluded")) for i in infos)),
                   g0_errors=float(sum("error" in i for i in infos))),
              open(os.path.join(a.out, "metrics.json"), "w"))


if __name__ == "__main__":
    main()


def submit(cells_path, campaign, mem_gb, purpose, go=False, default_est=1200):
    """hydroid_research.cluster.submit --dry-run, then needs.mem_gb + per-cell est_seconds, then bundle push + submit
    (core_ttr.submit pattern)."""
    from hydroid_research.cluster import submit as S
    S.main(["--runner", "hydroid_research.bench.genx_g0", "--cells", cells_path, "--campaign", campaign, "--est",
            str(default_est), "--rented-only", "--purpose", purpose, "--max-jobs", "400", "--dry-run"])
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
            j["expect"] = dict(owner="hydroid-genx-g0", metrics=["g0_wall_s", "g0_parts"],
                               stop="every listed recipe x applicable task of the draw tuned and evaluated (or the "
                                    "draw excluded by the top-speed check); metrics.json written at the end")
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
    json.dump(dict(meta, submitted=time.time()), open(os.path.join(base, "submitted.json"), "w"), indent=1)
    print(out[-600:])
    return 0
