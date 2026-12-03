"""Shared execution loop for every design arm and the Q2-BUILD exploratory pilot driver.

Accounting (identical for every arm; experiment_design.md §3 "Fairness accounting"):
  water time = sum over executed primitives of [charged decision latency (adaptive arms: L_DEC per decision; the
  vehicle holds station while planning) + setup (turn/move to the start pose) + duration + reset (stop, return to
  centre, re-align, wake settle)], bollard pull = fixed rig time. Metrics at time t use only primitives completed by
  t, on a common grid, so a primitive that overruns the budget is never credited. The charged latency is a fixed
  deterministic number (determinism); the measured per-decision wall time is logged and checked against it.

Run:  python -m hydroid_research.design.run --out docs/experiments/Q2-BUILD [--fams rov cat torpedo] [--seeds 0 1 2 3 4]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
import zlib
from multiprocessing import get_context

import numpy as np

ARENAS = {"pool18x12": (18.0, 12.0), "pool25x12": (25.0, 12.0), "basin40x25": (40.0, 25.0)}
FAM_ID = {"rov": 1, "cat": 2, "torpedo": 3}
ARENA_ID = {"pool18x12": 1, "basin40x25": 2, "pool25x12": 3}
ARMS = ["protocol", "multisine", "random", "ljung_D", "ljung_HR", "rhD", "rhD_HR", "c2", "c2_noHR", "c2_nolag",
        "oracle", "c2_la"]
ARM_ID = {a: i + 1 for i, a in enumerate(ARMS)}
BUDGET = 900.0              # water-time budget per run (s)
L_DEC = 1.0                 # charged decision latency for adaptive arms (s); checked against measured p99
LAG_PROFILE = True          # shared estimator profiles the actuator lag (round 2)
GRID = np.arange(60.0, BUDGET + 1e-9, 60.0)
REGRET_GRID = (300.0, 600.0, 900.0)


def _imports():
    from . import baselines as BL, info as I, model as M, primitives as PR, sim as S
    from .. import control as C, fit as F, planar as P, tasks as T
    return BL, I, M, PR, S, C, F, P, T


CARD_ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "q2r2_cards.json")


def _card_artifacts():
    if os.path.exists(CARD_ART):
        with open(CARD_ART) as f:
            return json.load(f)
    return {}


def parse_truth(spec):
    """Truth key "F1" | "F1b" | "F1b:wall=0,memory=2.0" -> (tier, knobs)."""
    tier, _, rest = str(spec).partition(":")
    knobs = {}
    for kv in filter(None, rest.split(",")):
        k, v = kv.split("=")
        knobs[k.strip()] = float(v)
    return tier, knobs


def resolve_truth(source, truth):
    """Back-compatible cell keys: a "truth" value that is a source name (gen / nominal / factory:...) is a source;
    a tier name (F1, F1b[:knobs]) selects hydroid_research.truth.factory on top of the generator draw (source gen)."""
    if truth is not None and str(truth).split(":")[0] in ("F1", "F1b"):
        return ("gen" if source in (None, "nominal", "gen") else source), str(truth)
    if truth is not None:
        return truth, None
    return source, None


class Cell:
    """Vehicle family x arena x seed: card (with H_R), library, truth, pseudo-true phi*, prior prediction."""
    _cards, _libs = {}, {}

    def __init__(self, fam, arena_name, seed, recipe="lqr", source="nominal", truth=None):
        BL, I, M, PR, S, C, F, P, T = _imports()
        source, truth = resolve_truth(source, truth)
        card_src = "gen" if source.startswith("factory:") else source
        key = (fam, recipe, card_src)
        if key not in Cell._cards:
            if card_src == "gen":
                from . import genprior as G
                card = G.make_card(fam)
                M.setup_structures(card, lambda c, terms: G.extra_scale(fam, c, terms))
            else:
                card = M.make_card(fam)
                M.setup_structures(card)
            art = _card_artifacts().get(fam) if card_src == "gen" else None
            if art is not None:       # precomputed H_R (lqr + mpc, wave hydroid-q2r2-card) and P_task
                card.H_R = 0.5 * (np.asarray(art["H_lqr"]) + np.asarray(art["H_mpc"]))
                card.H_by_recipe = {r: np.asarray(art[f"H_{r}"]) for r in ("lqr", "mpc")}
                card.P_task = np.asarray(art["P_task"])
                card.hr_info = dict(recipe="mean(lqr, mpc)", **{k: art[k] for k in ("hr_info_lqr", "hr_info_mpc")})
            else:
                M.compute_HR(card, recipe=recipe)
                M.task_projection(card, recipe=recipe)
            Cell._cards[key] = card
        self.card = card = Cell._cards[key]
        self.source = source
        lk = (fam, arena_name, card_src)
        if lk not in Cell._libs:
            Cell._libs[lk] = PR.build_library(card, ARENAS[arena_name])
        self.lib = Cell._libs[lk]
        self.fam, self.arena_name, self.seed = fam, arena_name, seed
        if source.startswith("factory:"):
            # truth factory "factory:<module>:<function>(cls, rng)", e.g. the out-of-class F1b truth; the card stays
            # the generator prior card
            import importlib
            _, mod, fn = source.split(":")
            self.truth = getattr(importlib.import_module(mod), fn)(fam, np.random.default_rng([seed, FAM_ID[fam], 13]))
        elif source == "gen":
            from . import genprior as G
            self.truth = G.draw_truth(fam, np.random.default_rng([seed, FAM_ID[fam], 13]))
        else:
            self.truth = M.draw_truth(fam, np.random.default_rng([seed, FAM_ID[fam], 11]))
        # truth tier (hydroid_research.truth.factory): the drawn vehicle stays the template (anchors, assembly, oracle planning
        # model); execution, M* and the closed-loop regret use the tier's Truth object. Two objects: T_exec has the
        # walls of the CHARACTERIZATION arena (primitives), T_eval the walls of the vehicle's own task arena (the frozen
        # MVE-Q1 control tasks are defined there). truth None = the legacy planar path (bit-identical).
        self.truth_tier = truth
        self.T_exec = self.T_eval = None
        if truth is not None:
            tier, knobs = parse_truth(truth)
            from .. import truth as TR
            self.T_exec = TR.factory(tier, self.truth, pool=ARENAS[arena_name], **knobs)
            self.T_eval = TR.factory(tier, self.truth, **knobs)
            self.p_rich, _ = self.T_eval.fit_oracle(anchor="bollard", cls="rich")
            p_star, _ = self.T_eval.fit_oracle(anchor="bollard")
        else:
            self.p_rich, _ = F.fit_oracle(self.truth, anchor="bollard", cls="rich")      # M* of the regret (rich class)
            p_star, _ = F.fit_oracle(self.truth, anchor="bollard")
        self.p_star = p_star
        self.phi_star = M.phi_of(self.truth, p_star, card.names, card.free)
        self.w_params = I.plan_params(card)          # linearisation point of the estimator's weights (prior mean)
        self.prior_pred = {lat: I.predict(self.lib, card, I.plan_params(card), latency=lat) for lat in (0.0, L_DEC)}


def metrics(cell, post):
    card = cell.card
    phi = post.mean()
    d = phi - cell.phi_star
    return dict(logdet=post.logdet(True), a_hr=post.a_hr(True), perr=float(np.sqrt(np.mean((d / card.sd0) ** 2))),
                hr_err=float(0.5 * d @ card.H_R @ d)), phi


def _prior_metrics(cell):
    BL, I, M, PR, S, C, F, P, T = _imports()
    m, _ = metrics(cell, M.Posterior(cell.card))
    return m["logdet"], m["a_hr"], m["perr"], m["hr_err"]


def run_arm(cell, arm, budget=BUDGET):
    BL, I, M, PR, S, C, F, P, T = _imports()
    card, lib, truth = cell.card, cell.lib, cell.truth
    if getattr(arm, "estimator", "core") == "ls":
        post = M.PlainLSPosterior(card)
    else:
        post = M.LagProfilePosterior(card) if LAG_PROFILE else M.Posterior(card)
    lat = L_DEC if arm.adaptive else 0.0
    arm_seed = [cell.seed, FAM_ID[cell.fam], ARENA_ID[cell.arena_name], ARM_ID.get(arm.name, zlib.crc32(arm.name.encode()) % 100000)]
    ctx = dict(card=card, lib=lib, post=post, v_anchor=truth, budget=budget, prior_pred=cell.prior_pred[lat],
               latency=lat, arm_seed=arm_seed + [2], w_params=cell.w_params, cell=cell)
    rng = np.random.default_rng(arm_seed + [1])
    ctx["rng"] = rng
    arm.prepare(ctx)
    t, incidents, dec, inc_log = 0.0, 0, [], []
    m0, phi0 = metrics(cell, post)
    log = [dict(step=0, t=0.0, prim="", type="", **m0, incidents=0)]
    phis = [phi0]
    while True:
        rem = budget - t
        tic = time.perf_counter()
        i = arm.choose(ctx, rem)
        if arm.adaptive:
            dec.append(time.perf_counter() - tic)
        if i is None:
            break
        # arms with charge_measured (c2b) pay max(L_DEC, measured decision time) as water time; others L_DEC
        lat_i = max(lat, dec[-1]) if getattr(arm, "charge_measured", False) else lat
        pr = lib.prims[i]
        used, over = do_step(cell, ctx, pr, rng)
        if over is not None and over > 0:
            incidents += 1
            inc_log.append(dict(prim=pr.label, over_m=float(over), t=t))
        t += lat_i + used
        m, phi = metrics(cell, post)
        log.append(dict(step=len(log), t=t, prim=pr.label, type=pr.type, **m, incidents=incidents))
        phis.append(phi)
    run_arm.last_incidents = inc_log
    return log, phis, dec


def do_step(cell, ctx, pr, rng, post=None):
    """Execute one primitive on the truth and credit it to the posterior. Returns (water time used, overshoot m)."""
    BL, I, M, PR, S, C, F, P, T = _imports()
    card, lib, truth = cell.card, cell.lib, cell.truth
    post = ctx["post"] if post is None else post
    if pr.bollard:
        idx = I.kr_index(card)
        vals = [truth.params["kr"][card.free_names[k][1]] * (1 + PR.BOLLARD_SD * rng.normal()) for k in idx]
        post.add_direct(idx, vals, [PR.BOLLARD_SD * abs(vv) for vv in vals])
        return I.bollard_cost(card), None
    Lx, Ly = lib.arena[0] / 2 - card.half_len, lib.arena[1] / 2 - card.half_len
    st = pr.extra.get("start", np.zeros(2))
    if cell.T_exec is not None:
        ex = cell.T_exec.execute(pr.cmds, pr.psi0, rng, start_sd=PR.START_SD, start=st)
    else:
        ex = S.execute(truth, pr.cmds, pr.psi0, rng, start_sd=PR.START_SD, start=st)
    xs = ex["xs"]
    over = max(np.max(np.abs(xs[:, 0])) - Lx, np.max(np.abs(xs[:, 1])) - Ly)
    arm_credit(dict(ctx, post=post), pr.cmds, ex)
    spd = float(np.hypot(xs[-1, 3], xs[-1, 4]))
    used = (PR.setup_time(pr, card.v.speeds) + pr.duration +
            PR.reset_time(card, xs[-1, :2], xs[-1, 2], spd, lib.a_brake, card.v.speeds))
    return used, float(over)


def arm_credit(ctx, cmds, ex):
    from .c2 import C2Planner
    C2Planner.credit(ctx, cmds, ex)


def on_grid(log, grid):
    ts = np.array([r["t"] for r in log])
    out = []
    for tg in grid:
        k = int(np.max(np.flatnonzero(ts <= tg + 1e-9)))
        out.append(k)
    return out


SANITIZE = "prior"          # card handed to the controller: "prior" (M.sanitize clamps, default), "min" (minimal
                            # admissibility projection, p3t3.project_min), "raw" (none); REV-WAVES R2 ablation


def model_params(cell, phi):
    BL, I, M, PR, S, C, F, P, T = _imports()
    p = M.assemble(cell.truth, cell.card, phi)
    if SANITIZE == "prior":
        return M.sanitize(cell.card, p)
    if SANITIZE == "min":
        from .p3t3 import project_min
        return project_min(p, cell.card.v.params["kr"], cell.truth.mrb)
    if SANITIZE == "raw":
        return p
    raise ValueError(SANITIZE)


def regret_q1(cell, phis, recipes=None, n_var=3, tasks=None, chunk=None):
    """MVE-Q1 frozen relative regret for a list of phi (dict recipe -> array, 'primary' = mean of lqr, mpc).
    tasks="all": every task of the vehicle (per-task values under "<recipe>@<task>")."""
    from . import q1regret as Q
    if tasks is None and getattr(cell, "suite", None):          # tier-specific suite (e.g. Q1-F1B) for this cell
        tasks = tuple(cell.suite)
    key = ("q1", n_var) if tasks is None else ("q1", n_var, tasks)
    if chunk is not None:                 # MPC-WAVE: vmap chunk size (default 8 pads a 1-variant call 8x); opt-in
        key = key + ("chunk", int(chunk))
    if not hasattr(cell, "_reval"):
        cell._reval = {}
    if key not in cell._reval:
        cell._reval[key] = Q.RegretEval(cell.fam, cell.truth, cell.p_rich, n_var=n_var,
                                        truth_obj=getattr(cell, "T_eval", None), tasks=tasks,
                                        hyper=getattr(cell, "hyper_override", None),
                                        **({} if chunk is None else dict(chunk=int(chunk))))
    ev = cell._reval[key]
    return ev.regret([model_params(cell, ph) for ph in phis], recipes)


def regret_fast(cell, phi):
    """Cheap regret for the rollout ceiling's objective: frozen relative regret, LQR only, one variant."""
    return float(regret_q1(cell, [phi], recipes=("lqr",), n_var=1)["lqr"][0])


def regret(cell, phi, recipe="ctpid", _cache={}):
    BL, I, M, PR, S, C, F, P, T = _imports()
    import jax.numpy as jnp
    v = cell.truth
    key = (cell.fam, cell.seed, recipe)
    tasks = {k: tt for k, tt in T.tasks_for(v).items() if tt["env"] == "in"}
    ek = ("ep", cell.fam, recipe, cell.source)
    if ek not in _cache:
        _cache[ek] = C.make_episode(v, recipe)
    ep = _cache[ek]
    tp = P.to_jax(v.params)

    def J(p):
        mp = C.prep_model(v, p)
        out = {}
        for tn, task in tasks.items():
            g = C.base_gains(v, task)
            if recipe == "lqr":
                g.update(C.lqr_gain(v, mp, task, tn))
            c, bad = ep(tp, mp, g, jnp.asarray(task["ref"]), jnp.asarray(task["cur"]), jnp.asarray(task["x0"]))
            out[tn] = float(c) if not bool(bad) else 1e4
        return out
    key = key + (cell.source, cell.seed)
    if key not in _cache:
        _cache[key] = J(cell.p_rich)
    Js = _cache[key]
    p_hat = M.sanitize(cell.card, M.assemble(v, cell.card, phi))
    Jh = J(p_hat)
    w = 1.0 / len(tasks)
    return (float(sum(w * max(Jh[k] - Js[k], 0.0) for k in tasks)), float(sum(w * (Jh[k] - Js[k]) for k in tasks)),
            {k: Jh[k] - Js[k] for k in tasks})


# ------------------------------------------------------------------------------------------------ pilot driver
def run_family(args):
    fam, seeds, arms, budget, do_regret = args
    BL, I, M, PR, S, C, F, P, T = _imports()
    steps_rows, grid_rows, dec_rows, lib_rows = [], [], [], []
    for an in ARENAS:
        for seed in seeds:
            cell = Cell(fam, an, seed)
            if seed == seeds[0]:
                from collections import Counter
                lib_rows.append(dict(fam=fam, arena=an, n_feasible=len(cell.lib), n_rejected=len(cell.lib.rejected),
                                     types=dict(Counter(p.type for p in cell.lib.prims)), margin=cell.lib.margin,
                                     tr_HR_prior=float(np.trace(M.H_psi(cell.card))),
                                     hr_info=cell.card.hr_info))
            if do_regret:
                r0, d0, _ = regret(cell, cell.card.mu0)
                grid_rows.append(dict(fam=fam, arena=an, seed=seed, arm="prior", t=0.0, n_prims=0,
                                      **{m: v0 for m, v0 in zip(("logdet", "a_hr", "perr", "hr_err"),
                                                               _prior_metrics(cell))}, regret=r0, dJ_raw=d0,
                                      incidents=0))
            for an_arm, arm in BL.make_arms(cell.truth, cell.card, arms).items():
                t0 = time.time()
                log, phis, dec = run_arm(cell, arm, budget)
                for r in log:
                    steps_rows.append(dict(fam=fam, arena=an, seed=seed, arm=an_arm, **r))
                ks = on_grid(log, GRID)
                for tg, k in zip(GRID, ks):
                    row = dict(fam=fam, arena=an, seed=seed, arm=an_arm, t=tg, n_prims=k,
                               **{m: log[k][m] for m in ("logdet", "a_hr", "perr", "hr_err")}, regret=np.nan,
                               dJ_raw=np.nan, incidents=log[k]["incidents"])
                    if do_regret and tg in REGRET_GRID:
                        row["regret"], row["dJ_raw"], _ = regret(cell, phis[k])
                    grid_rows.append(row)
                for d in dec:
                    dec_rows.append(dict(fam=fam, arena=an, seed=seed, arm=an_arm, dec_s=d))
                print(f"{fam} {an} s{seed} {an_arm:9s} n={len(log) - 1:3d} t_end={log[-1]['t']:6.0f} "
                      f"hr_err={log[-1]['hr_err']:.3g} perr={log[-1]['perr']:.3f} inc={log[-1]['incidents']} "
                      f"wall={time.time() - t0:.1f}s", flush=True)
    return fam, steps_rows, grid_rows, dec_rows, lib_rows


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    seen = set(keys)
    for r in rows:                      # union of keys (per-task regret columns differ between families)
        for k in r:
            if k not in seen:
                keys.append(k)
                seen.add(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def git_info(repo):
    sha = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", repo, "status", "--porcelain"], capture_output=True,
                                text=True).stdout.strip())
    return sha, dirty


def vehicle_hash(vs):
    h = hashlib.sha256()
    for v in sorted(vs, key=lambda v: v.name):
        h.update(v.name.encode())
        for k in sorted(v.params):
            h.update(k.encode())
            h.update(np.ascontiguousarray(np.asarray(v.params[k], float)).tobytes())
    return h.hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--fams", nargs="+", default=["rov", "cat", "torpedo"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--budget", type=float, default=BUDGET)
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--no-regret", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0, c0 = time.time(), time.process_time()
    jobs = [(f, a.seeds, a.arms, a.budget, not a.no_regret) for f in a.fams]
    if a.procs > 1:
        with get_context("spawn").Pool(min(a.procs, len(jobs))) as pool:
            res = pool.map(run_family, jobs)
    else:
        res = [run_family(j) for j in jobs]
    steps, grid, dec, libs = [], [], [], []
    for _, s, g, d, l in res:
        steps += s; grid += g; dec += d; libs += l
    write_csv(os.path.join(a.out, "results_steps.csv"), steps)
    write_csv(os.path.join(a.out, "results_grid.csv"), grid)
    write_csv(os.path.join(a.out, "decision_times.csv"), dec)
    with open(os.path.join(a.out, "libraries.json"), "w") as f:
        json.dump(libs, f, indent=1, default=float)
    from .. import planar as P
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sha, dirty = git_info(repo)
    import jax
    prov = dict(experiment="Q2-BUILD", label="exploratory (pilot; not the frozen Q2 task suite)", git_sha=sha,
                dirty=dirty, truth_tier="F1-planar: hydroid_research.planar truth with truth-only Theta terms, perturbed lag, "
                "small unknown current; prior and truth drawn from the same nominal card (NOT goal.md §6 "
                "independent; not T1)", vehicle_set_hash=vehicle_hash([P.FAMILIES[f]() for f in a.fams]),
                vehicles=a.fams, arenas=ARENAS, seeds=a.seeds, arms=a.arms, budget_s=a.budget, L_dec_s=L_DEC,
                grid_s=GRID.tolist(), regret_grid_s=list(REGRET_GRID), recipe_HR="ctpid",
                cost_usd=0.0, cost=dict(wall_s=round(time.time() - t0, 1),
                                         cpu_s_parent=round(time.process_time() - c0, 1), where="local CPU, nice 15"),
                jax=jax.__version__, numpy=np.__version__, command=" ".join(sys.argv))
    with open(os.path.join(a.out, "provenance.json"), "w") as f:
        json.dump(prov, f, indent=1)
    print("done", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
