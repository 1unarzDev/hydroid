"""C4B: validation-based stopping (D0050). Readiness is measured directly instead of inferred from parameter
uncertainty: at checkpoints the controller is synthesized from the CURRENT model card and flown on the TRUE vehicle
in the pool over a short segment of the frozen suite task; the measured closed-loop task cost is charged as water time.

Rule (model-free reference; J(K(M*)) is unknown in the pool):
  checkpoint every ``every`` primitives; V_c = mean over the validation tasks of the measured cost (frozen stage cost on
  the logged navigation state = true state + sensor noise, + effort term) over the first ``frac`` of each task;
  B_c = min_{j <= c} V_j (running best; its card is the BEST-VALIDATED card).
  "sufficient"  iff  c > m  and  B_{c-m} - B_c <= delta * B_{c-m}   (no relative improvement > delta over the last m
                checkpoints)  and  B_c <= bound * (1 - margin)       (absolute task-cost bound calibrated on DEV only).
  At a sufficient stop or at the end of the budget the BEST-VALIDATED card is deployed (never the latest: readiness
  drifts away under model-form error, D0049). No validation done -> latest card.
Water time: design time (run.run_arm accounting) + n_validations x sum over tasks (segment length + OVERHEAD_S).
Validation data are NOT fed back to the estimator, so the arm's trajectory is unchanged and the rule is applied offline
to every recorded primitive (the arm is not re-planned for the budget the validations consume; limitation).

  python -m hydroid_research.stop.validate cells   --seeds 1000 1001 1002 --n-rep 8 --out /tmp/c4b/dev_cells.json
  python -m hydroid_research.stop.validate submit  --cells C --campaign hydroid-c4b-dev-1 --est 900 --mem-gb 3 [--go]
  python -m hydroid_research.stop.validate tune    --raw DEVRAW --out docs/experiments/C4B
  python -m hydroid_research.stop.validate analyze --raw RAW --plan docs/experiments/C4B/analysis_plan_c4b.json --out DIR
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import math
import os
from dataclasses import dataclass, asdict, field

import numpy as np

EPS = 0.10
SUITE = ("step", "eight")
RECIPE = "lqr"
OVERHEAD_S = 10.0           # per validation segment: reposition to the task start pose, run-up, settle (charged)
VAL_SEED = 910_000          # validation flight noise/current realisations: default_rng([VAL_SEED, seed, k, rep])
ARMS_H = {"protocol_ls": {"amp_scale": 0.6, "t_on": 3.0, "rotations": True},     # Q2-F1B DEV-best, unchanged
          "c2": {"lag_rel": 0.0, "lookahead": 0}}
DEV_SEEDS = (1000, 1001, 1002)
CONF_SEEDS = tuple(range(300, 320))
BUDGET = 900.0
STAR_K = 99_999            # checkpoint index used for the M* validation realisations (diagnostic only)


# ------------------------------------------------------------------------------------------- validation flights
def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def measured_stage(g, xm, ref_next, cmds, n_act, lam_u):
    """Frozen thr stage cost (control._stage_cost + effort) evaluated on the MEASURED state (what the pool team logs).
    xm (..., T, 6), ref_next (T, 9), cmds (..., T, n)."""
    ep = ref_next[..., 0:2] - xm[..., 0:2]
    return (np.sum(ep ** 2, -1) / float(g["sp"]) ** 2 + _wrap(ref_next[..., 2] - xm[..., 2]) ** 2 / float(g["spsi"]) ** 2
            + lam_u * np.sum(cmds ** 2, -1) / n_act)


class Validator:
    """Closed-loop validation flights of model cards on the cell's POOL truth (cell.T_exec, pool walls), frozen recipe
    hyperparameters of the regret, fresh disturbance + sensor-noise realisation per (checkpoint, replicate)."""

    def __init__(self, cell, tasks=SUITE, recipe=RECIPE, chunk=8):
        import jax
        from .. import tasks as T, control as C
        from ..design import q1regret as Q
        if cell.T_exec is None or cell.truth.kind != "thr":
            raise ValueError("C4B validation: truth-tier thr cells only")
        self.cell, self.v, self.recipe, self.chunk = cell, cell.truth, recipe, chunk
        allt = T.tasks_for(self.v)
        self.tasks = {k: allt[k] for k in tasks}
        hp = Q.hyper_path(cell.T_exec.tier)
        self.hyper = Q.load_hyper(hp if os.path.exists(hp) else Q.HYPER_PATH)
        self.TX = cell.T_exec
        ep = self.TX.make_episode(recipe, traj=True, noisy=True)
        self.f = jax.jit(jax.vmap(ep, in_axes=(None, 0, 0, None, 0, None, 0)))
        self.C, self.T = C, T

    def h(self, tname):
        return tuple(self.hyper.get(self.cell.fam, {}).get(tname, {}).get(self.recipe, (1.0, 1.0)))

    def seconds(self, tname, frac=1.0):
        n = len(self.tasks[tname]["ref"])
        return int(math.ceil(frac * n)) * self.T.DT_C

    def fly(self, params_list, seeds):
        """params_list: model params dicts (len M); seeds: list (len M) of lists of variant seeds (len R each).
        Returns {task: (stage (M, R, T) float32, bad (M, R) bool)}."""
        import jax
        import jax.numpy as jnp
        C, T = self.C, self.T
        out = {}
        tp = self.TX.params()
        for tn, task in self.tasks.items():
            ref = np.asarray(task["ref"])
            ref_next = np.concatenate([ref[1:], ref[-1:]], 0)
            items, keys = [], []
            for i, p in enumerate(params_list):
                mp = C.prep_model(self.v, p)
                mp_, g = C.recipe_setup(self.v, mp, task, tn, self.recipe, self.h(tn))
                for j, sd in enumerate(seeds[i]):
                    items.append((mp_, g, T.variant(task, sd)))
                    keys.append((i, j))
            st_all = np.zeros((len(params_list), len(seeds[0]), len(ref)), np.float32)
            bad_all = np.zeros((len(params_list), len(seeds[0])), bool)
            stack = lambda xs: jax.tree_util.tree_map(lambda *a: jnp.stack([jnp.asarray(x) for x in a]), *xs)
            for s0 in range(0, len(items), self.chunk):
                part = items[s0:s0 + self.chunk]
                pad = self.chunk - len(part)
                part = part + [part[-1]] * pad
                _, bad, xs, cmds = self.f(tp, stack([it[0] for it in part]), stack([it[1] for it in part]),
                                          jnp.asarray(ref), jnp.asarray(np.stack([it[2]["cur"] for it in part])),
                                          jnp.asarray(task["x0"]), jnp.asarray(np.stack([it[2]["noise"] for it in part])))
                xs, cmds, bad = np.asarray(xs, float), np.asarray(cmds, float), np.asarray(bad)
                nz = np.stack([it[2]["noise"] for it in part])
                # logged navigation state after step k = true state + the sensor noise the controller sees at k + 1
                nz_next = np.concatenate([nz[:, 1:], nz[:, :1]], 1)
                g0 = part[0][1]
                st = measured_stage(g0, xs + nz_next, ref_next, cmds, self.v.n_act, C.LAM_U)
                st = np.where(np.isfinite(st), np.minimum(st, 1e4), 1e4)
                for q in range(len(part) - pad):
                    i, j = keys[s0 + q]
                    st_all[i, j] = st[q]
                    bad_all[i, j] = bool(bad[q]) or not np.all(np.isfinite(xs[q]))
            st_all[bad_all] = 1e4
            out[tn] = (st_all, bad_all)
        return out


def val_seeds(seed, k, n_rep):
    return [[VAL_SEED, int(seed), int(k), r] for r in range(n_rep)]


def val_job(c, out):
    """Cluster cell {"mode": "c4b", fam, seed, arm, h, tasks, recipes, n_rep}: the C4-STOP design run (calib.run_job:
    posterior snapshots + TRUE regret at every primitive + per-primitive models) followed by validation flights of the
    deployed card at EVERY primitive (n_rep independent realisations), and of M* (diagnostic only, never used by the
    rule)."""
    import time
    from . import calib as CB
    from ..design import run as R
    tag = f'{c["fam"]}_s{c["seed"]}_{c["arm"]}'
    fr = os.path.join(out, f"run_{tag}.json")
    t0 = time.time()
    r = json.load(open(fr)) if os.path.exists(fr) else CB.run_job(
        c["fam"], c["seed"], c["arm"], out, ls_regret=True, tasks=c.get("tasks"), recipes=c.get("recipes"), h=c.get("h"))
    fv = os.path.join(out, f"val_{tag}.npz")
    if not os.path.exists(fv):
        cell = R.Cell(c["fam"], CB.ARENA, c["seed"], source="gen", truth=CB.TRUTH)
        V = Validator(cell, tasks=tuple(c.get("tasks") or SUITE))
        n_rep = int(c.get("n_rep", 4))
        phis = np.asarray(r["phis"])
        params = [R.model_params(cell, ph) for ph in phis]
        res = V.fly(params, [val_seeds(c["seed"], k, n_rep) for k in range(len(params))])
        star = V.fly([cell.p_rich], [val_seeds(c["seed"], STAR_K, n_rep)])
        arrs = {}
        for tn, (st, bad) in res.items():
            arrs[f"stage_{tn}"] = st
            arrs[f"bad_{tn}"] = bad
            arrs[f"star_{tn}"] = star[tn][0][0]
            arrs[f"sec_{tn}"] = np.array(V.seconds(tn))
        np.savez_compressed(fv, tasks=np.array(list(res)), **arrs)
    z = np.load(fv)
    reg = np.asarray(r["regret"]["primary"], float)
    return dict(n_prims=float(len(r["t"]) - 1), regret_final=float(np.nan_to_num(reg[-1], nan=-1)),
                regret_min=float(np.nanmin(reg)), val_final=float(np.mean([z[f"stage_{t}"][-1, 0].mean() for t in
                                                                           z["tasks"]])), wall_c4b_s=time.time() - t0)


# ------------------------------------------------------------------------------------------- offline rule
@dataclass
class ValConfig:
    every: int = 2                 # checkpoint every k primitives (first at primitive k)
    m: int = 2                     # plateau window (checkpoints)
    delta: float = 0.05            # relative improvement threshold
    frac: float = 1.0              # validation length: fraction of each validation task (prefix)
    tasks: tuple = SUITE           # validation tasks
    bound: float = float("inf")    # absolute bound on the validated cost (DEV-calibrated)
    margin: float = 0.0            # conservative margin: stop only if best <= bound * (1 - margin)
    overhead_s: float = OVERHEAD_S
    budget: float = BUDGET
    deploy: str = "best"           # best | latest (ablation: no drift guard)


def load_run(raw, fam, seed, arm):
    tag = f"{fam}_s{seed}_{arm}"
    r = json.load(open(os.path.join(raw, f"run_{tag}.json")))
    z = np.load(os.path.join(raw, f"val_{tag}.npz"))
    tasks = [str(t) for t in z["tasks"]]
    return dict(fam=fam, seed=seed, arm=arm, t=np.asarray(r["t"], float),
                regret=np.asarray(r["regret"]["primary"], float), regret_prior=r["regret_prior"],
                stage={t: z[f"stage_{t}"] for t in tasks}, star={t: z[f"star_{t}"] for t in tasks},
                sec={t: float(z[f"sec_{t}"]) for t in tasks}, run=r)


def scores(run, frac, tasks, overhead=OVERHEAD_S):
    """(n_prims + 1, n_rep) validated cost V and the water seconds of one validation."""
    V, sec = 0.0, 0.0
    for tn in tasks:
        st = run["stage"][tn]
        n = int(math.ceil(frac * st.shape[-1]))
        V = V + st[..., :n].mean(-1)
        sec += n * 0.1 + overhead
    return V / len(tasks), sec


def star_score(run, frac, tasks):
    out = 0.0
    for tn in tasks:
        st = run["star"][tn]
        n = int(math.ceil(frac * st.shape[-1]))
        out = out + st[..., :n].mean(-1)
    return out / len(tasks)


def apply_validation(t, regret, V, vsec, cfg):
    """Online rule over one recorded trajectory. t, regret: (n+1,) per primitive (index 0 = prior); V: (n+1,) validated
    cost of the card after primitive k (one realisation); vsec: water seconds per validation."""
    vt = vsec
    nval, best, kbest, hist = 0, np.inf, None, []
    last_k, tw_last = 0, 0.0
    decision, t_used, k_stop = "budget", None, None
    for k in range(1, len(t)):
        tw = t[k] + nval * vt
        if tw > cfg.budget + 1e-9:
            break
        last_k, tw_last = k, tw
        if k % cfg.every:
            continue
        if tw + vt > cfg.budget + 1e-9:          # cannot afford this validation flight
            break
        nval += 1
        tw_last = tw + vt
        if V[k] < best:
            best, kbest = float(V[k]), k
        hist.append(best)
        c = len(hist)
        plateau = c > cfg.m and (hist[-1 - cfg.m] - hist[-1]) <= cfg.delta * hist[-1 - cfg.m]
        if plateau and best <= cfg.bound * (1 - cfg.margin):
            decision, k_stop, t_used = "sufficient", k, tw + vt
            break
    if t_used is None:
        t_used = tw_last
        k_stop = last_k
    if cfg.deploy == "latest" or kbest is None:
        kdep = k_stop
    else:
        kdep = kbest
    return dict(decision=decision, k_stop=int(k_stop), k_deployed=int(kdep), t_used=float(t_used), n_val=nval,
                regret_deployed=float(regret[kdep]), best_V=float(best) if np.isfinite(best) else np.nan,
                ready=bool(regret[kdep] <= EPS), false_sufficient=bool(decision == "sufficient" and regret[kdep] > EPS),
                t_val=float(nval * vt))


def run_policy(run, cfg, rep=0):
    V, vsec = scores(run, cfg.frac, cfg.tasks, cfg.overhead_s)
    return apply_validation(run["t"], run["regret"], V[:, rep], vsec, cfg)


def budget_latest(run, budget=BUDGET):
    k = int(np.flatnonzero(run["t"] <= budget + 1e-9).max())
    return dict(decision="budget", k_stop=k, k_deployed=k, t_used=float(run["t"][k]), n_val=0,
                regret_deployed=float(run["regret"][k]), ready=bool(run["regret"][k] <= EPS), false_sufficient=False,
                t_val=0.0)


# ------------------------------------------------------------------------------------------- DEV calibration
def calibrate_bound(runs, frac, tasks, exclude_seed=None):
    """b* = smallest validated cost of any NOT-ready card (true regret > eps, primitive >= 1) over the DEV runs and all
    validation realisations: every DEV card validated at or below b* was ready."""
    vals = []
    for r in runs:
        if r["seed"] == exclude_seed:
            continue
        V, _ = scores(r, frac, tasks)
        bad = r["regret"] > EPS
        vals.append(V[bad].ravel())
    v = np.concatenate(vals) if vals else np.array([np.inf])
    return float(np.min(v)) if v.size else float("inf")


def dev_loss(res):
    """DEV objective (dimensionless, lower is better), mean over (run, realisation) of
    [water time used / 900 s + 1{deployed card not ready} + 1{false 'sufficient'}] + mean log(1 + true regret of the
    deployed card). The regret term credits a better deployed card when eps is rarely reached (DEV: readiness at
    eps = 0.10 is rare under F1b)."""
    return float(np.mean([o["t_used"] / BUDGET + (not o["ready"]) + o["false_sufficient"] for o in res])
                 + np.mean([np.log1p(o["regret_deployed"]) for o in res]))


GRID = dict(every=(1, 2, 3, 4), m=(1, 2, 3), delta=(0.02, 0.05, 0.10), frac=(0.33, 0.5, 1.0),
            tasks=(("step", "eight"), ("step",), ("eight",)))
MARGINS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)


def tune(raw, out=None):
    runs = [load_run(raw, "rov", s, a) for s in DEV_SEEDS for a in ARMS_H
            if os.path.exists(os.path.join(raw, f"run_rov_s{s}_{a}.json"))]
    n_rep = runs[0]["stage"][SUITE[0]].shape[1]
    rows = []
    bounds = {}
    for frac, tasks in itertools.product(GRID["frac"], GRID["tasks"]):
        b = calibrate_bound(runs, frac, tasks)
        lovo = {s: calibrate_bound(runs, frac, tasks, exclude_seed=s) for s in DEV_SEEDS}
        bounds[(frac, tasks)] = (b, lovo)
        for every, m, delta in itertools.product(GRID["every"], GRID["m"], GRID["delta"]):
            # margin: smallest value whose leave-one-DEV-vehicle-out bound gives zero false-sufficient stops on the
            # held-out vehicle (all realisations); none -> the config is infeasible
            margin = None
            for mg in MARGINS:
                fs = 0
                for r in runs:
                    cfg = ValConfig(every=every, m=m, delta=delta, frac=frac, tasks=tasks, bound=lovo[r["seed"]],
                                    margin=mg)
                    fs += sum(run_policy(r, cfg, rep)["false_sufficient"] for rep in range(n_rep))
                if fs == 0:
                    margin = mg
                    break
            if margin is None:
                rows.append(dict(every=every, m=m, delta=delta, frac=frac, tasks=list(tasks), bound=b, margin=None,
                                 loss=np.inf))
                continue
            cfg = ValConfig(every=every, m=m, delta=delta, frac=frac, tasks=tasks, bound=b, margin=margin)
            res = [run_policy(r, cfg, rep) for r in runs for rep in range(n_rep)]
            rows.append(dict(every=every, m=m, delta=delta, frac=frac, tasks=list(tasks), bound=b, margin=margin,
                             loss=dev_loss(res), n_suff=int(sum(o["decision"] == "sufficient" for o in res)),
                             n_fs=int(sum(o["false_sufficient"] for o in res)),
                             ready=float(np.mean([o["ready"] for o in res])),
                             t_used=float(np.mean([o["t_used"] for o in res])),
                             lovo_bounds={str(k): v for k, v in lovo.items()}))
    # ties (common: the bound binds and m / delta never matter on DEV) -> the most conservative margin, then the
    # pre-declared defaults m = 2, delta = 0.05, then the shorter validation
    rows.sort(key=lambda r: (round(r["loss"], 4), -(r["margin"] or 0), abs(r["m"] - 2), abs(r["delta"] - 0.05),
                             r["frac"] * len(r["tasks"])))
    # reference policies on DEV (same loss)
    ref = {"budget_latest": dev_loss([budget_latest(r) for r in runs]),
           "oracle_best_card_any_time": float(np.mean([np.min(r["regret"][r["t"] <= BUDGET]) for r in runs]))}
    diag = {f"{r['arm']}_s{r['seed']}": dict(
        regret=np.round(r["regret"], 3).tolist(), t=np.round(r["t"], 1).tolist(),
        V_full_both=np.round(scores(r, 1.0, SUITE)[0].mean(1), 3).tolist(),
        V_star_full_both=float(np.mean(star_score(r, 1.0, SUITE)))) for r in runs}
    best = rows[0]
    res = dict(best=best, top=rows[:15], n_configs=len(rows), n_feasible=int(sum(np.isfinite(r["loss"]) for r in rows)),
               reference=ref, dev_runs=diag, n_rep=n_rep, grid={k: [list(x) if isinstance(x, tuple) else x for x in v]
                                                               for k, v in GRID.items()}, margins=list(MARGINS))
    if out:
        json.dump(res, open(os.path.join(out, "tuning_c4b.json"), "w"), indent=1, default=float)
    return res


# ------------------------------------------------------------------------------------------- confirmation analysis
def wilson(k, n, z=1.96):
    if n == 0:
        return [np.nan, np.nan, np.nan]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [p, max(0.0, c - h), min(1.0, c + h)]


def boot_ci(x, fn=np.median, B=4000, seed=7):
    x = np.asarray(x, float)
    if not len(x):
        return [np.nan, np.nan, np.nan]
    rng = np.random.default_rng(seed)
    bs = [fn(x[rng.integers(0, len(x), len(x))]) for _ in range(B)]
    return [float(fn(x)), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]


def fim_expected_outcomes(raw, hr_path):
    """C4-STOP 'fim_expected' (plug-in 1/2 tr(H Sigma) <= eps), unchanged (analyze.apply_rule, suite H_R from C4-STOP
    hr_suite.json, as in C4-STOP). Views: deployed (the arm's own posterior) and shadow_core (protocol_ls only)."""
    from . import analyze as AN, hr as HR, rule as RU
    hrs = HR.load(hr_path)
    out = {}
    for tr in AN.trajectories(raw):
        if tr["fam"] in hrs:
            tr["H"] = HR.H_psi(hrs[tr["fam"]])
        o = AN.apply_rule(tr, RU.StopConfig.variant("fim_expected", eps=EPS, T_max=tr["budget"]))
        k = o["k_stop"]
        out[(tr["seed"], tr["arm"], tr["view"])] = dict(
            decision="sufficient" if o["decision"] == "sufficient" else ("budget" if o["decision"] == "budget"
                                                                          else o["decision"]),
            k_stop=k, k_deployed=k, t_used=float(tr["t"][k]) if o["decision"] != "budget" else
            float(tr["t"][tr["t"] <= tr["budget"] + 1e-9][-1]),
            regret_deployed=float(tr["regret"][k]), ready=bool(tr["regret"][k] <= EPS),
            false_sufficient=bool(o["decision"] == "sufficient" and tr["regret"][k] > EPS), n_val=0, t_val=0.0)
    return out


def summarize(outs, n_rep_used=1):
    n = len(outs)
    suff = [o for o in outs if o["decision"] == "sufficient"]
    fs = [o for o in suff if o["false_sufficient"]]
    return dict(n_runs=n, n_sufficient=len(suff), n_false_sufficient=len(fs),
                fs_rate_of_stops=wilson(len(fs), len(suff)), fs_rate_per_run=wilson(len(fs), n),
                frac_ready=wilson(sum(o["ready"] for o in outs), n),
                regret_deployed_median=boot_ci([o["regret_deployed"] for o in outs]),
                regret_deployed_mean=boot_ci([o["regret_deployed"] for o in outs], fn=np.mean),
                water_s_median=boot_ci([o["t_used"] for o in outs]),
                water_s_mean=boot_ci([o["t_used"] for o in outs], fn=np.mean),
                validation_s_mean=float(np.mean([o.get("t_val", 0.0) for o in outs])) if outs else np.nan)


def analyze(raw, plan_path, out, hr_path):
    plan = json.load(open(plan_path))
    fz = plan["frozen_rule"]
    cfg = ValConfig(every=fz["every"], m=fz["m"], delta=fz["delta"], frac=fz["frac"], tasks=tuple(fz["tasks"]),
                    bound=fz["bound"], margin=fz["margin"])
    seeds, arms = plan["seeds"], plan["arms"]
    fim = fim_expected_outcomes(raw, hr_path)
    rows, summ = [], {}
    for arm in arms:
        runs = [load_run(raw, "rov", s, arm) for s in seeds
                if os.path.exists(os.path.join(raw, f"run_rov_s{s}_{arm}.json"))]
        n_rep = runs[0]["stage"][cfg.tasks[0]].shape[1] if runs else 0
        pol = {"validation_best": lambda r, rep: run_policy(r, cfg, rep),
               "validation_latest": lambda r, rep: run_policy(r, ValConfig(**{**asdict(cfg), "deploy": "latest"}), rep),
               "validation_plateau_only": lambda r, rep: run_policy(r, ValConfig(**{**asdict(cfg),
                                                                                     "bound": float("inf")}), rep),
               "fixed900_latest": lambda r, rep: budget_latest(r)}
        for name, fn in pol.items():
            outs = []
            for r in runs:
                o = fn(r, 0)
                o.update(seed=r["seed"], arm=arm, policy=name, regret_min_900=float(np.min(r["regret"][r["t"] <= BUDGET])),
                         regret_prior=float(r["regret_prior"]))
                outs.append(o)
                rows.append(o)
            summ[f"{arm}|{name}"] = summarize(outs)
            if name.startswith("validation"):
                allrep = [fn(r, rep) for r in runs for rep in range(n_rep)]
                s2 = summarize(allrep)
                summ[f"{arm}|{name}"]["all_realisations"] = dict(
                    n=len(allrep), fs_rate_of_stops=s2["fs_rate_of_stops"], frac_ready=s2["frac_ready"][0],
                    n_sufficient=s2["n_sufficient"], water_s_mean=s2["water_s_mean"][0],
                    note="secondary: every recorded validation realisation (n_rep per run; not independent runs)")
        for view in (("deployed", "shadow_core") if arm == "protocol_ls" else ("deployed",)):
            outs = []
            for r in runs:
                o = fim.get((r["seed"], arm, view))
                if o is None:
                    continue
                o = dict(o, seed=r["seed"], arm=arm, policy=f"fim_expected_{view}")
                outs.append(o)
                rows.append(o)
            summ[f"{arm}|fim_expected_{view}"] = summarize(outs)
    # paired seed-bootstrap differences of the deployed card's true regret (mean; negative = first policy better)
    paired = {}
    for arm in arms:
        by = {}
        for o in rows:
            if o["arm"] == arm:
                by.setdefault(o["policy"], {})[o["seed"]] = o["regret_deployed"]
        for p1, p2 in (("validation_best", "fixed900_latest"), ("validation_best", "validation_latest"),
                       ("validation_best", "fim_expected_deployed")):
            if p1 in by and p2 in by:
                ss = sorted(set(by[p1]) & set(by[p2]))
                d = np.array([by[p1][x] - by[p2][x] for x in ss])
                paired[f"{arm}|{p1}-{p2}"] = dict(n=len(ss), mean_diff=boot_ci(d, fn=np.mean),
                                                  median_diff=boot_ci(d), n_first_better=int(np.sum(d < 0)),
                                                  n_second_better=int(np.sum(d > 0)))
    # diagnostics: validated cost vs true regret; drift; M* validated cost
    diag = {}
    from scipy import stats as SS
    for arm in arms:
        Vs, Rs, star = [], [], []
        for s in seeds:
            if not os.path.exists(os.path.join(raw, f"run_rov_s{s}_{arm}.json")):
                continue
            r = load_run(raw, "rov", s, arm)
            V, _ = scores(r, cfg.frac, cfg.tasks)
            Vs.append(V[1:, 0])
            Rs.append(r["regret"][1:])
            star.append(float(np.mean(star_score(r, cfg.frac, cfg.tasks))))
        if Vs:
            v, rr = np.concatenate(Vs), np.concatenate(Rs)
            m = np.isfinite(rr)
            diag[arm] = dict(spearman_V_regret=float(SS.spearmanr(v[m], rr[m])[0]),
                             V_star_median=float(np.median(star)), V_star_range=[float(min(star)), float(max(star))],
                             bound_used=cfg.bound * (1 - cfg.margin))
    res = dict(plan=plan_path, frozen_rule=fz, summary=summ, paired_regret=paired, diagnostics=diag)
    json.dump(res, open(os.path.join(out, "analysis_c4b.json"), "w"), indent=1, default=float)
    import csv
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(out, "results_runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
    for k, s in summ.items():
        print(f'{k:40s} stops={s["n_sufficient"]:2d} FS={s["n_false_sufficient"]:2d} '
              f'fs/stop={s["fs_rate_of_stops"][0]:.2f} [{s["fs_rate_of_stops"][1]:.2f},{s["fs_rate_of_stops"][2]:.2f}] '
              f'ready={s["frac_ready"][0]:.2f} [{s["frac_ready"][1]:.2f},{s["frac_ready"][2]:.2f}] '
              f'reg_med={s["regret_deployed_median"][0]:.3f} water_mean={s["water_s_mean"][0]:.0f}')
    return res


def write_plan(tuning_path, out_path, written):
    """analysis_plan_c4b.json from the DEV tuning result (frozen before any confirmation run)."""
    t = json.load(open(tuning_path))
    b = t["best"]
    plan = dict(
        experiment="C4B validation-based stopping (D0050)", written=written,
        cells="ROV, pool18x12, truth F1b (GEN-V1 aligned vehicles, per-seed genprior.draw_truth), suite {step, eight}, "
              "LQR recipe, est.core (protocol_ls: plain LS deployed); budget 900 s",
        seeds=list(CONF_SEEDS), dev_seeds=list(DEV_SEEDS), arms=list(ARMS_H), arm_h=ARMS_H,
        frozen_rule=dict(every=b["every"], m=b["m"], delta=b["delta"], frac=b["frac"], tasks=b["tasks"],
                         bound=b["bound"], margin=b["margin"], overhead_s=OVERHEAD_S, deploy="best",
                         validation_recipe=RECIPE, validation_truth="cell.T_exec (pool18x12 walls)",
                         realisation="rep 0 of default_rng([910000, seed, k, rep]) (task.variant: current + sensor noise)",
                         dev_loss=b["loss"]),
        policies={"validation_best": "(i) frozen validation rule, best-validated card deployed (PRIMARY)",
                  "fim_expected_deployed": "(ii) C4-STOP fim_expected (1/2 tr(H Sigma) <= eps; suite H_R from "
                                           "C4-STOP hr_suite.json) on the arm's own posterior; card at stop",
                  "fim_expected_shadow_core": "(ii') protocol_ls only: same rule on the shadow est.core posterior "
                                              "(card deployed = plain LS at that stop; C4-STOP view)",
                  "fixed900_latest": "(iii) fixed 900-s budget, latest card",
                  "validation_latest": "secondary ablation: frozen validation rule but the latest card deployed",
                  "validation_plateau_only": "secondary ablation: frozen rule without the absolute bound (model-free "
                                             "trend reference only), best card"},
        metrics=dict(
            false_sufficient="sufficient stop whose deployed card has TRUE regret > eps = 0.10 (frozen MVE-Q1 relative "
                             "regret, LQR, mean over step+eight, 3 paired variants, F1b task arena); rate over sufficient "
                             "stops and over all runs, Wilson 95 %",
            regret_deployed="true regret of the deployed card at stop; median and mean with seed-bootstrap 95 % CI (4000)",
            water_time="water seconds used incl. validation flights (segment + 10 s overhead each); budget stops = "
                       "time of the last completed action <= 900 s; median/mean with bootstrap CI",
            fraction_ready="fraction of runs whose deployed card has true regret <= eps, Wilson 95 %",
            secondary="all n_rep validation realisations per run (not independent); Spearman(validated cost, true "
                      "regret); M* validated cost range"),
        success_criteria=dict(
            primary="validation_best: false-sufficient per stop upper Wilson bound <= 0.5 with >= 5 stops AND point "
                    "<= 0.2; AND fraction ready >= fixed900_latest fraction ready (point) at mean water time <= 900 s",
            supported="both arms meet primary; partial = one arm; not supported = neither (or < 5 stops in both arms: "
                      "'rule does not stop' = not supported as a stopping rule; best-card guard reported separately)",
            drift_guard="best-card guard SUPPORTED iff in both arms the paired seed-bootstrap 95 % CI of mean "
                        "(regret validation_best - regret fixed900_latest) lies below 0; partial = one arm; also "
                        "reported vs validation_latest and vs fim_expected_deployed"),
        no_retuning="no change to the rule or any arm after confirmation results",
        tuning_source=os.path.basename(tuning_path))
    json.dump(plan, open(out_path, "w"), indent=1, default=float)
    return plan


# ------------------------------------------------------------------------------------------- cells / submit
def cells(seeds, n_rep, out, arms=tuple(ARMS_H)):
    cs = [dict(mode="c4b", fam="rov", seed=int(s), arm=a, h=ARMS_H[a], tasks=list(SUITE), recipes=[RECIPE],
               n_rep=int(n_rep)) for s in seeds for a in arms]
    json.dump(cs, open(out, "w"), indent=1)
    return len(cs)


def submit(cells_path, campaign, est, mem_gb, purpose, go=False):
    """hydroid_research.cluster.submit --dry-run, add needs.mem_gb, then bundle push + submit (q2f1b.submit pattern)."""
    import time
    from hydroid_research.cluster import submit as S
    S.main(["--runner", "hydroid_research.stop.cluster_runner", "--cells", cells_path, "--campaign", campaign, "--est",
            str(est), "--rented-only", "--purpose", purpose, "--dry-run"])
    base = os.path.join(S.ROOT, campaign)
    jp = os.path.join(base, "jobs.json")
    J = json.load(open(jp))
    for j in J["jobs"]:
        j["needs"]["mem_gb"] = 1.0 if j["job_id"].endswith(".canary") else float(mem_gb)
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
    o = (r.stdout or "") + (r.stderr or "")
    if r.returncode or any(w in o.lower() for w in ("refused", "rejected", "invalid", "error")):
        raise SystemExit(f"submit refused (exit {r.returncode}):\n{o[-2000:]}")
    print(o[-800:])
    json.dump(dict(meta, submitted=time.time()), open(os.path.join(base, "submitted.json"), "w"), indent=1)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a1 = sp.add_parser("cells")
    a1.add_argument("--seeds", nargs="+", type=int, required=True)
    a1.add_argument("--n-rep", type=int, default=4)
    a1.add_argument("--out", required=True)
    a2 = sp.add_parser("submit")
    a2.add_argument("--cells", required=True)
    a2.add_argument("--campaign", required=True)
    a2.add_argument("--est", type=int, required=True)
    a2.add_argument("--mem-gb", type=float, default=3.0)
    a2.add_argument("--purpose", required=True)
    a2.add_argument("--go", action="store_true")
    a3 = sp.add_parser("tune")
    a3.add_argument("--raw", required=True)
    a3.add_argument("--out", required=True)
    a5 = sp.add_parser("plan")
    a5.add_argument("--tuning", required=True)
    a5.add_argument("--out", required=True)
    a5.add_argument("--written", required=True)
    a4 = sp.add_parser("analyze")
    a4.add_argument("--raw", required=True)
    a4.add_argument("--plan", required=True)
    a4.add_argument("--out", required=True)
    a4.add_argument("--hr", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "cells":
        print(cells(a.seeds, a.n_rep, a.out), "cells")
    elif a.cmd == "submit":
        submit(a.cells, a.campaign, a.est, a.mem_gb, a.purpose, a.go)
    elif a.cmd == "plan":
        write_plan(a.tuning, a.out, a.written)
    elif a.cmd == "tune":
        r = tune(a.raw, a.out)
        print(json.dumps(r["best"], default=float), r["n_feasible"], "/", r["n_configs"], r["reference"])
    else:
        hr = a.hr or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                  "docs", "experiments", "C4-STOP", "hr_suite.json")
        analyze(a.raw, a.plan, a.out, hr)


if __name__ == "__main__":
    main()
