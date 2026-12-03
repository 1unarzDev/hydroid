"""P3-T3 (D0038 realism test, D0048 wave 8): Q2-F1B / C2B key comparison on the CFD-anchored T3 ROV truth.

  python -m hydroid_research.design.p3t3 cells-q1 --out /tmp/p3t3/q1_cells.json          # Q1 frozen-rule membership on T3
  python -m hydroid_research.design.p3t3 cells-report --out /tmp/p3t3/report_cells.json  # arms x seeds 400-419
  python -m hydroid_research.design.p3t3 q1 --res RESULTS_DIR --exp docs/experiments/P3-T3
  python -m hydroid_research.design.p3t3 analyze --exp docs/experiments/P3-T3            # D0046 analysis + P3 tau
Cluster runner for the Q1 cells: python -m hydroid_research.design.p3t3 --job J --cells C --out DIR (main(argv) contract);
report cells run on hydroid_research.design.cluster_runner (cell key "source" = the T3 truth factory).

Truth: hydroid_research.truth.t3_rov (source factory:hydroid_research.truth.t3_rov:draw, tier F1b:crossflow=0). Nothing is re-tuned:
Q1 hyperparameters = Q1-F1B frozen (suite_result.json "hyperparameters", stress 0, rov, lqr / nomodel); design arms =
Q2-F1B / C2B DEV-best configs; regret recipe hyperparameters = q2r2_recipe_hyper_F1b.json (as on F1b).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

SEEDS = list(range(400, 420))
ARENA = "pool18x12"
SUITE = ["step", "eight"]
ARMS = ["ceiling_ttr", "c2b", "protocol_ls", "c2"]          # + prior-only (with_prior on the first arm)
Q1_HYPER = {"step": {"lqr": [12.915496650148826, 1.291549665014884], "nomodel": [5.323873907182787, 1.085767046637963],
                     "mpc": [278.2559402207126, 16.87023975571047]},
            "eight": {"lqr": [1.6681005372000557, 0.03593813663804628],
                      "nomodel": [5.323873907182787, 1.085767046637963],
                      "mpc": [5.994842503189409, 1.3924766500838337]}}
HYD = os.path.expanduser("~/hydroid")
EXP = os.path.join(HYD, "docs", "experiments", "P3-T3")


def _common():
    from ..truth import t3_rov as T3
    return dict(fam="rov", source=T3.SOURCE, truth=T3.TRUTH, tasks=SUITE, recipes=["lqr"], estimator="core")


# ------------------------------------------------------------------------------------------------ Q1 membership
def cells_q1(out, seeds=SEEDS, chunk=2):
    cells = [dict(kind="q1_t3", tasks=SUITE, seeds=seeds[i:i + chunk], tag=f"q1t3_s{seeds[i]}")
             for i in range(0, len(seeds), chunk)]
    json.dump(cells, open(out, "w"), indent=1)
    return len(cells)


def seed_models_t3(fam, seed, dirs=0):
    """bench.q1_cell.seed_models with the T3 truth: M*_rich / oracle_mask fitted on the T3 truth object (n = 20000,
    as Q1-F1B), prior = GEN prior chain with the weighed M_RB (unchanged)."""
    import numpy as np
    from .. import truth as TR
    from ..bench import q1_cell as QC
    from ..truth import t3_rov as T3
    from . import genprior as G
    from .run import FAM_ID, parse_truth
    key = ("seed", fam, seed, dirs)
    if key in QC._CACHE:
        return QC._CACHE[key]
    v = T3.draw(fam, np.random.default_rng([int(seed), FAM_ID[fam], 13]))
    tier, knobs = parse_truth(T3.TRUTH)
    TT = TR.factory(tier, v, **knobs)
    p_star, p_mask = QC._cached_fits(TT, f"t3_{fam}_{int(seed)}")
    pv, _ = G.prior_vehicle(fam)
    models = {"oracle": p_star, "oracle_mask": p_mask,
              "prior": {k: np.array(x, float, copy=True) for k, x in pv.params.items()}}
    QC._CACHE[key] = (v, TT, models)
    return QC._CACHE[key]


def run_q1(c, out):
    """One task x seed chunk: LQR (oracle, oracle_mask, prior) and the no-model arm, Q1-F1B frozen hyperparameters,
    paired disturbance/noise variant = seed (bench.q1_cell.eval_seedtruth verbatim, T3 seed models)."""
    from .. import tasks as T
    from .. import truth as TR
    from ..bench import q1_cell as QC
    from ..truth import t3_rov as T3
    from .run import parse_truth
    import tempfile
    # fits are paid once per seed (on-disk cache shared by both tasks and both recipes; eval_seedtruth drops the
    # in-memory cache after each seed)
    os.environ.setdefault("HYDROID_Q1_FITCACHE", os.path.join(tempfile.gettempdir(), "p3t3_fitcache"))
    QC.seed_models = lambda fam, s, dirs=0: seed_models_t3(fam, s, dirs)
    v0 = T3.nominal("rov")
    tier, knobs = parse_truth(T3.TRUTH)
    TT0 = TR.factory(tier, v0, **knobs)
    res = {}
    for tname in c["tasks"]:
        task = T.tasks_for(v0)[tname]
        for recipe in ("lqr", "nomodel", "mpc"):
            cell = dict(truth="T3-rov", kind="eval_seedtruth", family="rov", task=tname, recipe=recipe,
                        hyper=Q1_HYPER[tname][recipe], seeds=c["seeds"], dirs=0,
                        models=["oracle", "oracle_mask", "prior"])
            info = dict(cell=cell, tag=f"eval_{c['tag']}_{tname}_{recipe}")
            t0 = time.time()
            QC.eval_seedtruth(cell, out, lambda m: print(m, flush=True), v0, TT0, task, tname, recipe, recipe,
                              1 if recipe == "mpc" else 4, info, t0)
            res[f"{tname}_{recipe}"] = info.get("wall_s", 0.0)
    return {f"wall_{k}": v for k, v in res.items()}


def q1_rule(res_dir, exp):
    """Frozen rule (bench.q1b_analyze.evaluate, primary lqr + mpc, Holm over task x recipe, no-model gap vs the best
    primary M* recipe) on T3; a task is a TTR task for the ROV claims iff its LQR recipe qualifies (the ROV TTR cells
    are LQR, D0045) and LQR oracle_mask regret vs M* <= eps/3."""
    import csv
    import glob
    import numpy as np
    from collections import defaultdict
    from ..bench import q1b_analyze as QA
    J, nf, env = defaultdict(dict), defaultdict(int), {}
    rows = []
    for f in glob.glob(os.path.join(res_dir, "**", "eval_q1t3_*.csv"), recursive=True):
        for r in csv.DictReader(open(f)):
            rows.append(r)
            k = (0, "rov", r["task"], r["recipe"], r["model"])
            J[k][int(r["seed"])] = float(r["cost"])
            nf[k] += r["nonfinite"] == "True"
            env[("rov", r["task"])] = r["env"]
    reg, nm, suite, regd, nmd = QA.evaluate(J, nf, env, 0, primary=("lqr", "mpc"))
    seeds = sorted(set.intersection(*[set(v) for v in J.values()])) if J else []
    out = dict(truth="T3 ROV (hydroid_research.truth.t3_rov; F1b:crossflow=0)", eps=QA.EPS, recipe="primary lqr + mpc; TTR claim recipe lqr",
               n_seeds=len(seeds), seeds=seeds, hyperparameters=Q1_HYPER,
               note="Q1-F1B frozen hyperparameters (stress 0) for lqr, mpc and nomodel; no re-tuning on T3; perturbation "
                    "models not run (not part of the rule).",
               suite=json.loads(json.dumps(suite, default=float)),
               regret={f"{k[1]}/{k[2]}/{k[3]}": v for k, v in regd.items()},
               nomodel={f"{k[0]}/{k[1]}": v for k, v in nmd.items()})
    fam = suite.get("rov", {})
    # oracle-floor with non-finite episodes: bench.q1b_analyze expects clipped costs for blow-ups; here a non-finite
    # oracle_mask episode returns NaN, which makes the mean NaN and the "> eps/3" test silently False. A NaN episode
    # is a failed controller (cost = +inf), so any NaN seed makes the identifier-class floor exceed eps/3; the
    # finite-seed floor (t-interval) is reported alongside.
    floor = {}
    for t in SUITE:
        for r in ("lqr", "mpc"):
            km, ko = (0, "rov", t, r, "oracle_mask"), (0, "rov", t, r, "oracle")
            if km not in J:
                continue
            ss = sorted(set(J[km]) & set(J[ko]))
            a = np.array([J[km][i] for i in ss])
            b = np.array([J[ko][i] for i in ss])
            fin = np.isfinite(a)
            d = (a[fin] - b[fin]) / b.mean()
            m, lo, hi = QA.tci(d) if fin.sum() > 1 else (np.nan, np.nan, np.nan)
            floor[f"{t}/{r}"] = dict(n=len(ss), n_nonfinite=int((~fin).sum()), finite_mean=m, finite_ci=[lo, hi],
                                     finite_median=float(np.median(d)) if fin.any() else None,
                                     floor_limited=bool((~fin).any() or m > QA.EPS / 3))
    out["oracle_floor_nan_aware"] = floor
    tasks_ok = []
    for t in SUITE:
        d = fam.get("detail", {}).get(t, {})
        r = (d.get("recipes") or {}).get("lqr") or {}
        fl = floor.get(f"{t}/lqr", {}).get("floor_limited", True)
        ok = bool(r.get("qualifies") and not r.get("floor_limited") and not fl)
        if ok:
            tasks_ok.append(t)
    out["ttr_tasks"] = tasks_ok
    out["rov_qualifies"] = bool(tasks_ok)
    json.dump(out, open(os.path.join(exp, "q1_t3.json"), "w"), indent=1, default=float)
    with open(os.path.join(exp, "q1_t3_regret.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(reg[0]))
        w.writeheader()
        w.writerows(reg)
    return out


# ------------------------------------------------------------------------------------------------ report wave
def cells_report(out, tuning_f1b, tuning_c2b, seeds=SEEDS, tasks=None):
    """Arms with their frozen DEV-best configs (Q2-F1B tuning.json; C2B tuning.json for c2b); ceiling_ttr first
    (its job also writes the prior-only file). ``tasks``: the Q1-on-T3 surviving TTR suite (default step + eight)."""
    tj = json.load(open(tuning_f1b))["rov"]
    tb = json.load(open(tuning_c2b))["rov"]
    hs = {"ceiling_ttr": None, "c2b": tb["c2b"]["best"], "protocol_ls": tj["protocol_ls"]["best"], "c2": tj["c2"]["best"]}
    com = _common()
    if tasks:
        com["tasks"] = list(tasks)
    cells = []
    for s in seeds:
        for i, a in enumerate(ARMS):
            cells.append(dict(mode="report", arena=ARENA, seed=s, arm=a, h=hs[a], with_prior=(i == 0),
                              suite=com["tasks"], est=5400 if a == "ceiling_ttr" else (1800 if a == "c2b" else 600),
                              **com))
    json.dump(cells, open(out, "w"), indent=1)
    return len(cells)


def _runs(exp):
    import numpy as np
    from collections import defaultdict
    from . import analyze as A
    runs = defaultdict(list)
    for r in A.load(os.path.join(exp, "results_regret.csv")):
        runs[(r["arm"], int(r["seed"]))].append((float(r["t"]), float(r["lqr"])))
    for r in A.load(os.path.join(exp, "results_prior.csv")):
        runs[("prior", int(r["seed"]))] = [(0.0, float(r["prior_lqr"]))]
    for k in runs:
        runs[k] = sorted(x for x in runs[k] if x[0] <= 900.0 + 1e-9)
    return runs


def tau_rankings(f1b, t3, arms):
    """Kendall tau-b between the F1b and T3 arm orderings (lower is better) for RMST(eps 0.1) and final mean regret;
    bootstrap over T3 seeds is done by the caller."""
    from scipy.stats import kendalltau
    a = [f1b[x] for x in arms]
    b = [t3[x] for x in arms]
    t, _ = kendalltau(a, b)
    return float(t) if t == t else 0.0


def analyze(exp, ref):
    """D0046 analysis on T3 (q2f1b.analyze_c2b, verbatim) + P3: Kendall tau-b of the arm rankings F1b (C2B seeds
    200-219, analysis_c2b.json) vs T3 by RMST at eps 0.1 and by final (900 s) mean regret; seed-bootstrap CI of the
    T3-side tau (F1b ranking held fixed)."""
    import numpy as np
    from . import q2f1b as Q
    o = Q.analyze_c2b(exp)
    R = json.load(open(os.path.join(ref, "analysis_c2b.json")))
    arms = ["ceiling_ttr", "c2b", "protocol_ls", "c2", "prior"]
    f_rm = {a: R["per_arm"][a]["eps0.1"]["rmst"] for a in arms}
    f_rg = {a: R["per_arm"][a]["regret900"]["mean"] for a in arms}
    t_rm = {a: o["per_arm"][a]["eps0.1"]["rmst"] for a in arms}
    t_rg = {a: o["per_arm"][a]["regret900"]["mean"] for a in arms}
    runs = _runs(exp)
    seeds = sorted(set.intersection(*[{s for (b, s) in runs if b == a} for a in arms]))
    B = 900.0

    def ttr(a, s, e=0.1):
        return next((t for t, v in runs[(a, s)] if v <= e), np.inf)

    def fin(a, s):
        return runs[(a, s)][-1][1]
    TT = {a: np.maximum(np.minimum(np.array([ttr(a, s) for s in seeds]), B), 1.0) for a in arms}
    FF = {a: np.array([fin(a, s) for s in seeds]) for a in arms}
    rng = np.random.default_rng(11)
    bt_rm, bt_rg = [], []
    for _ in range(4000):
        ii = rng.integers(0, len(seeds), len(seeds))
        bt_rm.append(tau_rankings(f_rm, {a: TT[a][ii].mean() for a in arms}, arms))
        bt_rg.append(tau_rankings(f_rg, {a: FF[a][ii].mean() for a in arms}, arms))
    rank = lambda d: sorted(arms, key=lambda a: d[a])
    p3 = dict(
        reference="F1b C2B fresh seeds 200-219 (docs/experiments/Q2-F1B/c2b/analysis_c2b.json)", arms=arms,
        n_seeds_t3=len(seeds), rule="P3 pass iff Kendall tau-b >= 0.6 (D0038), for each ranking",
        rmst=dict(f1b=f_rm, t3=t_rm, f1b_order=rank(f_rm), t3_order=rank(t_rm), tau=tau_rankings(f_rm, t_rm, arms),
                  tau_ci=[float(np.percentile(bt_rm, 2.5)), float(np.percentile(bt_rm, 97.5))]),
        final_regret=dict(f1b=f_rg, t3=t_rg, f1b_order=rank(f_rg), t3_order=rank(t_rg),
                          tau=tau_rankings(f_rg, t_rg, arms),
                          tau_ci=[float(np.percentile(bt_rg, 2.5)), float(np.percentile(bt_rg, 97.5))]))
    p3["pass_rmst"] = p3["rmst"]["tau"] >= 0.6
    p3["pass_final_regret"] = p3["final_regret"]["tau"] >= 0.6
    p3["pass"] = bool(p3["pass_rmst"] and p3["pass_final_regret"])
    json.dump(p3, open(os.path.join(exp, "p3_tau.json"), "w"), indent=1, default=float)
    return o, p3


# ------------------------------------------------------------------------------------------------ STRUCT-T3
AUG_TERMS = ((1, "uv"), (2, "ur"))          # analysis_plan_struct.json: Y_uv (sway lift) + N_ur, nothing else
PROTOCOL_H = {"amp_scale": 0.6, "t_on": 3.0, "rotations": True}     # Q2-F1B DEV-best protocol_ls config
GAP_S = 4.0


def aug_view(v):
    """Shallow copy of a card whose identifier mask also frees AUG_TERMS."""
    import copy
    import numpy as np
    from .. import planar as P
    w = copy.copy(v)
    m = np.array(v.mask, bool, copy=True)
    for d, b in AUG_TERMS:
        m[d, P.IDX[b]] = True
    w.mask = m
    return w


def cells_struct(out, seeds=SEEDS):
    cells = [dict(kind="struct_t3", seed=s, tag=f"struct_s{s}") for s in seeds]
    json.dump(cells, open(out, "w"), indent=1)
    return len(cells)


def protocol_oedata(cell, rng_seed, h=None, budget=None):
    """Run the frozen protocol_ls arm on the cell's T3 truth (run.run_arm, unchanged) and log every executed
    primitive; build an est.oe OEData on a 0.025 s grid: noisy pose (0.002 m / 0.003 rad) and gyro (0.005 rad/s) from
    the true states (control rate, linear interpolation), the commands (zero in the GAP_S gaps between primitives,
    where weights are 0 and pose is missing, so OE segments never cross a reset)."""
    import numpy as np
    from ..data.quality import sg_filter
    from ..est import mine as MN, oe as OE
    from ..tasks import DT_C
    from . import baselines as BL, run as R
    recs = []
    T = cell.T_exec
    orig = T.execute

    def rec(cmds, psi0, rng, **kw):
        ex = orig(cmds, psi0, rng, **kw)
        recs.append((np.asarray(cmds, float), ex))
        return ex
    T.execute = rec
    try:
        arm = BL.make_arm("protocol_ls", cell.truth, cell.card, PROTOCOL_H if h is None else h)
        log, _, _ = R.run_arm(cell, arm, R.BUDGET if budget is None else budget)
    finally:
        T.execute = orig
    rng = np.random.default_rng([rng_seed, 31])
    tc, cmd, tp, P_, Y_, G_ = [], [], [], [], [], []
    t0 = 0.0
    for cmds, ex in recs:
        L = len(cmds)
        xs = np.vstack([ex["x0"][None], ex["xs"]])               # state at k * DT_C, k = 0..L
        tk = t0 + np.arange(L + 1) * DT_C
        tc.append(t0 + np.arange(L) * DT_C)
        cmd.append(cmds)
        tp.append(tk)
        P_.append(xs[:, :2])
        Y_.append(xs[:, 2])
        G_.append(xs[:, 5])
        tc.append(np.array([tk[-1]]))                            # zero command through the gap
        cmd.append(np.zeros((1, cmds.shape[1])))
        t0 = tk[-1] + GAP_S
    tc, cmd = np.concatenate(tc), np.vstack(cmd)
    dt = 0.025
    t = np.arange(0.0, t0 - GAP_S, dt)
    pos = np.full((len(t), 2), np.nan)
    psi = np.full(len(t), np.nan)
    gyro = np.full(len(t), np.nan)
    w = np.zeros(len(t), bool)
    for tk, pp, yy, gg in zip(tp, P_, Y_, G_):
        sel = (t >= tk[0]) & (t <= tk[-1])
        pos[sel] = np.column_stack([np.interp(t[sel], tk, pp[:, j]) for j in range(2)])
        psi[sel] = np.interp(t[sel], tk, np.unwrap(yy))
        gyro[sel] = np.interp(t[sel], tk, gg)
        w[sel] = True
    n = int(w.sum())
    pos[w] += 0.002 * rng.standard_normal((n, 2))
    psi[w] += 0.003 * rng.standard_normal(n)
    gyro[w] += 0.005 * rng.standard_normal(n)
    spec = MN.make_spec(cell.truth, db=0.0, gamma=0.0)
    inp = OE.InputModel(t, dt, tc, cmd, None, lambda af, vf: OE.exo_logsim(spec, af, vf),
                        np.zeros(cmd.shape[1], int))
    iota0 = inp.init(float(getattr(cell.truth, "delay_s", 0.0)), 0.05)
    exo, exu = inp(iota0)
    ii = np.arange(len(t))
    okp = np.isfinite(pos[:, 0])
    pf = np.column_stack([np.interp(ii, ii[okp], pos[okp, j]) for j in range(2)])
    hf = np.interp(ii, ii[okp], psi[okp])
    dp = sg_filter(pf, int(round(0.5 / dt)) | 1, 2, 1, dt)
    c, s_ = np.cos(hf), np.sin(hf)
    vel0 = np.column_stack([c * dp[:, 0] + s_ * dp[:, 1], -s_ * dp[:, 0] + c * dp[:, 1], np.nan_to_num(gyro)])
    d = OE.OEData(t, pos, psi, gyro, exo, exu, w, vel0, dict(source="P3-T3 protocol_ls log", n_prims=len(recs)))
    d.inp, d.iota0 = inp, iota0
    return d, spec, dict(n_prims=len(recs), data_s=float(n * dt), water_s=float(log[-1]["t"]))


def adequacy_t3(cell, seed):
    """Classes base / augmented / augmented+linquad / base+linquad fitted by est.oe on the first 70 % of the
    protocol_ls data (nested warm starts as est.oe_runner.cell_p23); held-out predictive tests on the last 30 %."""
    import numpy as np
    from .. import planar as P
    from ..est import adequacy as AD, mine as MN, oe as OE
    from . import genprior as G
    d, spec, info = protocol_oedata(cell, seed)
    span = d.t[-1] - d.t[0]
    train = d.t < d.t[0] + 0.7 * span
    cal = ~train
    pv, _ = G.prior_vehicle("rov")
    phi0 = MN.oracle_phi(cell.truth, spec, pv.params)
    lq = OE.class_extras("linquad", "thr")
    aug = {d_: [P.IDX[b]] for d_, b in AUG_TERMS}
    aug_lq = {k: sorted(set(lq.get(k, [])) | set(aug.get(k, []))) for k in range(3)}
    specs = {"base": OE.from_mine_spec(spec, None, label="base"),
             "aug": OE.from_mine_spec(spec, aug, label="aug"),
             "aug_linquad": OE.from_mine_spec(spec, aug_lq, label="aug_linquad"),
             "base_linquad": OE.from_mine_spec(spec, lq, label="base_linquad")}
    parent = {"aug": "base", "aug_linquad": "aug", "base_linquad": "base"}
    fits = {"base": OE.fit_oe(d, specs["base"], phi0, noise=OE.Noise(), mask=train)}
    for c in ("aug", "aug_linquad", "base_linquad"):
        prev = fits[parent[c]]
        ph0 = OE.project_to_spec(prev["phi"], prev["names"], specs[c])
        fits[c] = OE.fit_oe(d, specs[c], ph0, noise=fits["base"]["noise"], mask=train, maxit=80,
                            iota0=prev["theta"][prev["prob"].pm.n:], delay_starts=(), warm=prev)
    nzA = fits["base"]["noise"]
    sms = {c: OE.smooth_frozen(fits[c], d, mask=cal, noise=nzA) for c in fits}
    tests = {"power_base_vs_aug": AD.predictive_test(sms["base"], sms["aug"]),
             "flag_aug_vs_aug_linquad": AD.predictive_test(sms["aug"], sms["aug_linquad"]),
             "ref_base_vs_base_linquad": AD.predictive_test(sms["base"], sms["base_linquad"])}
    est = {c: dict(zip(fits[c]["names"], np.asarray(fits[c]["phi"], float).tolist())) for c in ("base", "aug")}
    return dict(info, tests=tests, cal_cost={c: (sms[c] or {}).get("cost") for c in sms},
                delay={c: fits[c]["input"].get("delay_s") for c in fits},
                wall={c: fits[c]["wall_s"] for c in fits}, phi=est)


def run_struct(c, out):
    """STRUCT-T3 job (one seed): part 1 floor (augmented identifier class vs M*, LQR + MPC, step + eight; base
    class recomputed) and part 2 adequacy on the frozen protocol_ls data."""
    import numpy as np
    from .. import fit as F, tasks as T
    from ..bench import q1_cell as QC
    from ..truth import t3_rov as T3
    from . import run as R
    s = int(c["seed"])
    t0 = time.time()
    cell = R.Cell("rov", ARENA, s, source=T3.SOURCE, truth=T3.TRUTH)
    TE = cell.T_eval
    nu, a, ph, nd = TE.truth_samples(20000, 0, None)
    p_aug, _ = F.fit_ls(aug_view(cell.truth), nu, a, ph, nd, anchor="bollard")
    models = {"oracle": cell.p_rich, "oracle_mask": cell.p_star, "oracle_mask_aug": p_aug}
    QC.seed_models = lambda fam, ss, dirs=0: (cell.truth, TE, models)
    t_fit = time.time() - t0
    for tname in SUITE:
        task = T.tasks_for(cell.truth)[tname]
        for recipe in ("lqr", "mpc"):
            cl = dict(truth="T3-rov", kind="eval_seedtruth", family="rov", task=tname, recipe=recipe,
                      hyper=Q1_HYPER[tname][recipe], seeds=[s], dirs=0, models=list(models))
            info = dict(cell=cl, tag=f"eval_struct_s{s}_{tname}_{recipe}")
            QC.eval_seedtruth(cl, out, lambda m: print(m, flush=True), cell.truth, TE, task, tname, recipe, recipe,
                              1 if recipe == "mpc" else 3, info, time.time())
    t_q1 = time.time() - t0 - t_fit
    res = dict(seed=s, aug_terms=[list(x) for x in AUG_TERMS],
               theta_aug={f"{'XYN'[d]}:{b}": float(p_aug["Theta"][d, __import__("hydroid").planar.IDX[b]])
                          for d, b in AUG_TERMS})
    try:
        res["adequacy"] = adequacy_t3(cell, s)
    except Exception as ex:                                   # noqa: BLE001 (reported, counted as a failed test)
        res["adequacy_error"] = repr(ex)
    json.dump(res, open(os.path.join(out, f"struct_s{s}.json"), "w"), indent=1, default=float)
    return dict(wall_fit=t_fit, wall_q1=t_q1, wall_adequacy=time.time() - t0 - t_fit - t_q1)


def _wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan"), float("nan")]
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * (ph * (1 - ph) / n + z * z / (4 * n * n)) ** 0.5 / den
    return [max(0.0, c - h), min(1.0, c + h)]


def struct_analyze(res_dir, exp):
    """analysis_plan_struct.json: NaN-aware floors (base vs augmented class) and adequacy flag rates."""
    import csv
    import glob
    import numpy as np
    from collections import defaultdict
    from ..bench import q1b_analyze as QA
    J = defaultdict(dict)
    for f in glob.glob(os.path.join(res_dir, "**", "eval_struct_*.csv"), recursive=True):
        for r in csv.DictReader(open(f)):
            J[(r["task"], r["recipe"], r["model"])][int(r["seed"])] = float(r["cost"])
    floors = {}
    for t in SUITE:
        for rc in ("lqr", "mpc"):
            ko = (t, rc, "oracle")
            for m in ("oracle_mask", "oracle_mask_aug"):
                km = (t, rc, m)
                if km not in J:
                    continue
                ss = sorted(set(J[km]) & set(J[ko]))
                a = np.array([J[km][i] for i in ss])
                b = np.array([J[ko][i] for i in ss])
                fin = np.isfinite(a)
                dd = (a[fin] - b[fin]) / b.mean()
                mean, lo, hi = QA.tci(dd) if fin.sum() > 1 else (np.nan, np.nan, np.nan)
                floors[f"{t}/{rc}/{m}"] = dict(n=len(ss), n_nonfinite=int((~fin).sum()), finite_mean=mean,
                                              finite_ci=[lo, hi], finite_median=float(np.median(dd)) if fin.any() else None,
                                              le_eps3=bool(fin.all() and mean <= QA.EPS / 3))
    runs = []
    for f in sorted(glob.glob(os.path.join(res_dir, "**", "struct_s*.json"), recursive=True)):
        runs.append(json.load(open(f)))
    ad = [r["adequacy"] for r in runs if "adequacy" in r]
    rates = {}
    for k in ("power_base_vs_aug", "flag_aug_vs_aug_linquad", "ref_base_vs_base_linquad"):
        fl = [bool(x["tests"][k]["flag"]) for x in ad]
        rates[k] = dict(k=int(sum(fl)), n=len(fl), rate=float(np.mean(fl)) if fl else None,
                        wilson95=_wilson(int(sum(fl)), len(fl)),
                        median_rel_gain=float(np.nanmedian([x["tests"][k].get("rel_gain", np.nan) for x in ad]))
                        if ad else None)
    sl = floors.get("step/lqr/oracle_mask_aug", {})
    summary = dict(
        floors=floors, adequacy=rates, n_struct_runs=len(runs), n_adequacy_ok=len(ad),
        adequacy_errors=[(r["seed"], r["adequacy_error"]) for r in runs if "adequacy_error" in r],
        reading_part1=("structure is the binding constraint on T3 (augmented step LQR floor <= eps/3)"
                       if sl.get("le_eps3") else "augmented class does NOT bring the step LQR floor to <= eps/3"),
        h9_bar="power >= 0.8 at false alarm <= 0.1",
        h9_met=bool(rates["power_base_vs_aug"]["rate"] is not None and rates["power_base_vs_aug"]["rate"] >= 0.8 and
                    rates["flag_aug_vs_aug_linquad"]["rate"] <= 0.1),
        data=dict(n_prims=[x["n_prims"] for x in ad], data_s=[x["data_s"] for x in ad]),
        theta_aug={r["seed"]: r["theta_aug"] for r in runs})
    out = dict(summary=summary)
    json.dump(summary, open(os.path.join(exp, "struct_t3.json"), "w"), indent=1, default=float)
    return out


# ------------------------------------------------------------------------------------------------ D0058 projection
def project_min(p, kr_card, mrb):
    """Minimal admissibility projection (analysis_plan.json addendum_D0058): kr_i >= 1e-3 kr_card_i; M symmetrised
    and eigen-floored at 1e-3 min diag(M_RB) only if not PD. Nothing else."""
    import numpy as np
    q = {k: np.array(val, float, copy=True) for k, val in p.items()}
    if "kr" in q:
        q["kr"] = np.maximum(q["kr"], 1e-3 * np.asarray(kr_card, float))
    M = 0.5 * (q["M"] + q["M"].T)
    w, V = np.linalg.eigh(M)
    floor = 1e-3 * float(np.min(np.diag(mrb)))
    if w.min() <= floor:
        M = (V * np.maximum(w, floor)) @ V.T
    q["M"] = M
    return q


def run_proj(c, out):
    """One seed: Q1 models (oracle, oracle_mask, prior) under projection_min (suffix _min) and design sanitize
    (suffix _san; oracle raw), LQR + MPC on step + eight, Q1-F1B frozen hyperparameters."""
    import numpy as np
    from .. import tasks as T
    from ..bench import q1_cell as QC
    from ..truth import t3_rov as T3
    from . import genprior as G, model as M, run as R
    s = int(c["seed"])
    cell = R.Cell("rov", ARENA, s, source=T3.SOURCE, truth=T3.TRUTH)
    TE = cell.T_eval
    pv, _ = G.prior_vehicle("rov")
    raw = {"oracle": cell.p_rich, "oracle_mask": cell.p_star,
           "prior": {k: np.array(x, float, copy=True) for k, x in pv.params.items()}}
    krc = cell.card.v.params["kr"]
    models = {}
    for k, p in raw.items():
        models[k + "_min"] = project_min(p, krc, cell.truth.mrb)
        models[k + "_san"] = p if k == "oracle" else M.sanitize(cell.card, p)
    adm = {k: dict(kr_neg=int(np.sum(np.asarray(p["kr"]) < 0)), kr_min=float(np.min(p["kr"])),
                   M_mineig=float(np.linalg.eigvalsh(0.5 * (p["M"] + p["M"].T)).min())) for k, p in raw.items()}
    names = list(models)
    models["oracle"] = raw["oracle"]          # eval_seedtruth reads models["oracle"] (mpc_true only); not evaluated
    QC.seed_models = lambda fam, ss, dirs=0: (cell.truth, TE, models)
    for tname in SUITE:
        task = T.tasks_for(cell.truth)[tname]
        for recipe in ("lqr", "mpc"):
            cl = dict(truth="T3-rov", kind="eval_seedtruth", family="rov", task=tname, recipe=recipe,
                      hyper=Q1_HYPER[tname][recipe], seeds=[s], dirs=0, models=names)
            info = dict(cell=cl, tag=f"eval_proj_s{s}_{tname}_{recipe}")
            QC.eval_seedtruth(cl, out, lambda m: print(m, flush=True), cell.truth, TE, task, tname, recipe, recipe,
                              1 if recipe == "mpc" else 3, info, time.time())
    json.dump(dict(seed=s, admissibility_raw=adm), open(os.path.join(out, f"proj_s{s}.json"), "w"), indent=1)
    return dict(n_models=float(len(models)))


def proj_rule(res_proj, res_q1, exp):
    """Frozen rule per variant (NaN-aware evaluate) with no-model rows from the P3-T3 Q1 wave."""
    import csv
    import glob
    from collections import defaultdict
    from ..bench import q1b_analyze as QA
    out = {}
    nm_rows = [r for f in glob.glob(os.path.join(res_q1, "**", "eval_q1t3_*_nomodel.csv"), recursive=True)
               for r in csv.DictReader(open(f))]
    pr_rows = [r for f in glob.glob(os.path.join(res_proj, "**", "eval_proj_*.csv"), recursive=True)
               for r in csv.DictReader(open(f))]
    adm = [json.load(open(f)) for f in glob.glob(os.path.join(res_proj, "**", "proj_s*.json"), recursive=True)]
    for var in ("min", "san"):
        J, nf, env = defaultdict(dict), defaultdict(int), {}
        for r in nm_rows + [r for r in pr_rows if r["model"].endswith("_" + var)]:
            m = r["model"].rsplit("_", 1)[0] if r["model"] != "nomodel" else "nomodel"
            k = (0, "rov", r["task"], r["recipe"], m)
            J[k][int(r["seed"])] = float(r["cost"])
            nf[k] += r["nonfinite"] == "True"
            env[("rov", r["task"])] = r["env"]
        reg, nm, suite, regd, nmd = QA.evaluate(J, nf, env, 0, primary=("lqr", "mpc"))
        det = suite["rov"]["detail"]
        out[var] = dict(
            regret={f"{k[1]}/{k[2]}/{k[3]}": v for k, v in regd.items()},
            nomodel={f"{k[1]}": v for k, v in nmd.items()},
            lqr_ttr={t: bool((det[t]["recipes"].get("lqr") or {}).get("qualifies") and
                             not (det[t]["recipes"].get("lqr") or {}).get("floor_limited")) for t in det},
            detail=det)
    out["admissibility_raw"] = {a["seed"]: a["admissibility_raw"] for a in adm}
    out["verdict_variant"] = "min"
    out["step_lqr_qualifies"] = out["min"]["lqr_ttr"].get("step", False)
    json.dump(out, open(os.path.join(exp, "q1_t3_proj.json"), "w"), indent=1, default=float)
    return out


# ------------------------------------------------------------------------------------------------ submit
def submit(cells_path, campaign, runner, est, mem_gb, purpose, go=False):
    """q2f1b.submit with a selectable runner (hydroid_research.design.p3t3 for Q1 cells, hydroid_research.design.cluster_runner for
    report cells): --dry-run, add needs.mem_gb and per-cell est, then (with go) bundle push + submit."""
    from hydroid_research.cluster import submit as S
    S.main(["--runner", runner, "--cells", cells_path, "--campaign", campaign, "--est", str(est), "--rented-only", "--max-jobs", "400",
            "--purpose", purpose, "--dry-run"])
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
    print(out[-800:])
    json.dump(dict(meta, submitted=time.time()), open(os.path.join(base, "submitted.json"), "w"), indent=1)
    return 0


# ------------------------------------------------------------------------------------------------ cluster runner
def run_job(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int, required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    n = os.environ.get("HYDROID_THREADS")
    if n:
        os.environ.setdefault("OMP_NUM_THREADS", n)
    raw = json.load(open(a.cells))
    cells = raw.get("jobs") if isinstance(raw, dict) else raw
    c = cells[a.job]
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    m = {"struct_t3": run_struct, "q1_proj": run_proj}.get(c.get("kind"), run_q1)(c, a.out)
    m["wall_s"] = time.time() - t0
    json.dump(m, open(os.path.join(a.out, "metrics.json"), "w"))
    print(json.dumps(m))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if any(x == "--job" or x.startswith("--job=") for x in argv):
        return run_job(argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cells-q1", "cells-report", "q1", "analyze", "submit", "cells-struct",
                                     "struct", "cells-proj", "proj"])
    ap.add_argument("--res-q1")
    ap.add_argument("--cells")
    ap.add_argument("--campaign")
    ap.add_argument("--runner", default="hydroid_research.design.p3t3")
    ap.add_argument("--est", type=int, default=1200)
    ap.add_argument("--mem-gb", type=float, default=3.0)
    ap.add_argument("--purpose", default="hydroid P3-T3")
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--res")
    ap.add_argument("--exp", default=EXP)
    ap.add_argument("--ref", default=os.path.join(HYD, "docs", "experiments", "Q2-F1B", "c2b"))
    ap.add_argument("--tuning", default=os.path.join(HYD, "docs", "experiments", "Q2-F1B", "tuning.json"))
    ap.add_argument("--tuning-c2b", default=os.path.join(HYD, "docs", "experiments", "Q2-F1B", "c2b", "tuning.json"))
    ap.add_argument("--tasks", nargs="+")
    a = ap.parse_args(argv)
    if a.mode == "cells-q1":
        print(cells_q1(a.out))
    elif a.mode == "cells-report":
        print(cells_report(a.out, a.tuning, a.tuning_c2b, tasks=a.tasks))
    elif a.mode == "cells-proj":
        json.dump([dict(kind="q1_proj", seed=s_, tag=f"proj_s{s_}") for s_ in SEEDS], open(a.out, "w"), indent=1)
        print(len(SEEDS))
    elif a.mode == "proj":
        o = proj_rule(a.res, a.res_q1, a.exp)
        print(json.dumps(dict(step_lqr_qualifies=o["step_lqr_qualifies"], min=o["min"]["lqr_ttr"],
                              san=o["san"]["lqr_ttr"]), indent=1))
    elif a.mode == "cells-struct":
        print(cells_struct(a.out))
    elif a.mode == "struct":
        o = struct_analyze(a.res, a.exp)
        print(json.dumps(o["summary"], indent=1, default=float))
    elif a.mode == "submit":
        return submit(a.cells, a.campaign, a.runner, a.est, a.mem_gb, a.purpose, a.go)
    elif a.mode == "q1":
        o = q1_rule(a.res, a.exp)
        print(json.dumps(dict(ttr_tasks=o["ttr_tasks"], rov_qualifies=o["rov_qualifies"]), indent=1))
    else:
        o, p3 = analyze(a.exp, a.ref)
        print(json.dumps(dict(seeds=o["seeds"], p3=p3), indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
