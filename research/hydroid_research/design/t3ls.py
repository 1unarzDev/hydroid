"""T3-LS (plan_next package B; G4 final check v5 item 2): LS / EE fits of the base and augmented classes on T3.

Pre-registered plan: docs/experiments/T3-LS/analysis_plan.json (committed alone before any non-DEV run).

  python -m hydroid_research.design.t3ls one --seed 1000 --design uv --budget 900 --out /tmp/t3ls   # DEV pilot / timing
  python -m hydroid_research.design.t3ls cells   --out /tmp/t3ls/cells.json                           # seeds 440-459
  python -m hydroid_research.design.t3ls submit  --cells C --campaign hydroid-t3ls-1 [--go]
  python -m hydroid_research.design.t3ls analyze --res RESULTS_DIR
Cluster runner: python -m hydroid_research.design.t3ls --job J --cells C --out DIR.

Per (seed, design, budget): the frozen protocol_ls arm (Q2-F1B DEV-best hyperparameters; design "uv" = REV-WAVES R1c
u*v-exciting variant, primitives.UV_DIRS + Protocol(uv=True)) is executed on the T3 truth by run.run_arm, unchanged
(same arm seed and rng draw order as R1b / R1c -> the same executed data). Every executed primitive is ALSO credited
(Case P velocity + IMU acceleration, design.sim rows) to two extra posteriors:
  ls  plain LS (model.PlainLSPosterior arithmetic: no prior, 1e-6 ridge, constant per-axis weights, no EIV) -- the
      arm's own estimator; here it also accumulates the structure-ensemble columns
  ee  the shared EE estimator (model.LagProfilePosterior + C2Planner.credit: prior MAP, EIV, effective-variance + lag
      weights, lag profile; arithmetic-equivalent to est.core EE, est.design_adapter)
Classes: base = identifier class (card); aug = base + Y_uv + N_ur fitted JOINTLY with phi from the same normal
equations (card extra set {(1, uv), (2, ur)}; ls: 1e-6 ridge in prior-sd units on the extras, ee: card sdE prior).
Controller card: model.assemble + model.sanitize (the F1b pipeline's prior-informed clamps; aug terms put into
Theta, not clamped). Regret: STRUCT-SEL / R1c recipe (q1regret.RegretEval, LQR, step + eight, 3 variants, vs
M*_rich on T_eval) at every 60-s checkpoint and at the end of the budget.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

SEEDS = list(range(440, 460))
DESIGNS = ("protocol_ls", "uv")
BUDGETS = (900.0, 1800.0)
ESTS = ("ls", "ee")
CLASSES = ("base", "aug")
ARENA = "pool18x12"
TASKS = ("step", "eight")
EPS = (0.1, 0.2)
GRID_S = 60.0
AUG = ((1, "uv"), (2, "ur"))
HYD = os.path.expanduser("~/hydroid")
EXP = os.path.join(HYD, "docs", "experiments", "T3-LS")
R1C = os.path.join(HYD, "docs", "experiments", "REV-WAVES", "structsel_runs")


def aug_index(card):
    from .. import planar as P
    want = [(d, P.IDX[b]) for d, b in AUG]
    idx = [card.extras.index(t) for t in want]
    assert sorted(idx) in [sorted(s) for s in card.extra_sets], "aug terms are not one card extra set"
    return idx


def joint_aug(post, card, idx, ls):
    """Joint MAP / LS of [psi; e] over the identifier class + extras idx from the posterior's normal equations."""
    p, q = card.p, len(idx)
    L0 = (post.F + 1e-6 * np.eye(p)) if ls else (np.eye(p) + post.F)
    ridgeE = (1e-6 if ls else 1.0) / np.asarray(card.sdE)[idx] ** 2
    Lj = np.block([[L0, post.FAE[:, idx]], [post.FAE[:, idx].T, post.FEE[np.ix_(idx, idx)] + np.diag(ridgeE)]])
    m = np.linalg.solve(Lj, np.concatenate([post.g, post.gE[idx]]))
    return card.mu0 + card.sd0 * m[:p], m[p:]


def to_params(cell, phi, e=None):
    from .. import planar as P
    from . import model as M
    p = M.assemble(cell.truth, cell.card, phi)
    if e is not None:
        for (d, b), val in zip(AUG, e):
            p["Theta"][d, P.IDX[b]] = float(val)
    return M.sanitize(cell.card, p)


def run_cell(s, design, budget, out):
    from ..truth import t3_rov as T3
    from . import baselines as BL, model as M, p3t3 as P3, primitives as PRM, q1regret as Q, run as R, sim as S
    from .c2 import C2Planner
    t0 = time.time()
    PRM.UV_DIRS = design == "uv"
    R.Cell._libs.clear()
    cell = R.Cell("rov", ARENA, s, source=T3.SOURCE, truth=T3.TRUTH)
    card = cell.card
    idx = aug_index(card)
    h = dict(P3.PROTOCOL_H, uv=True) if design == "uv" else dict(P3.PROTOCOL_H)
    arm = BL.make_arm("protocol_ls", cell.truth, card, h)
    assert getattr(arm, "estimator", None) == "ls"
    ls, ee = M.PlainLSPosterior(card), M.LagProfilePosterior(card)
    snaps = []                       # per step: {est: (phi_base, phi_aug, e_aug)}, plus the arm's own LS mean
    own = {}

    def snap():
        d = {}
        for nm, post in (("ls", ls), ("ee", ee)):
            pa, e = joint_aug(post, card, idx, nm == "ls")
            d[nm] = (post.mean(), pa, e)
        d["own_ls"] = own["post"].mean()
        snaps.append(d)

    base_cls = M.PlainLSPosterior

    class Tap(base_cls):              # the arm's own posterior (run.run_arm creates it); forwards bollard updates
        def __init__(self, c):
            super().__init__(c)
            own["post"] = self

        def add_direct(self, i_, vals, sds):
            super().add_direct(i_, vals, sds)
            ls.add_direct(i_, vals, sds)
            ee.add_direct(i_, vals, sds)
            snap()
    orig_credit = R.arm_credit

    def credit(ctx, cmds, ex):
        orig_credit(ctx, cmds, ex)
        c = np.asarray(cmds, float)
        Af, bf, *_ = S.rows(ctx["v_anchor"], card, ex["nu"], ex["nudot"], c, eiv=False)
        ls.add_rows(Af, bf, M.row_weights(card, len(ex["nu"])), None, M.extra_cols(card, ex["nu"]))
        C2Planner.credit(dict(ctx, post=ee), c, ex)
        snap()
    M.PlainLSPosterior, R.arm_credit = Tap, credit
    try:
        log, _, _ = R.run_arm(cell, arm, budget)
    finally:
        M.PlainLSPosterior, R.arm_credit = base_cls, orig_credit
    wall_run = time.time() - t0
    assert len(snaps) == len(log) - 1, (len(snaps), len(log))
    ts = np.array([r["t"] for r in log])
    own_diff = max(float(np.max(np.abs(sn["own_ls"] - sn["ls"][0]))) for sn in snaps) if snaps else 0.0
    # checkpoints: every 60 s + end of budget (the last completion); k = steps done (0 = prior + nothing)
    grid = list(np.arange(GRID_S, budget + 1e-9, GRID_S))
    ks = [int(np.max(np.flatnonzero(ts <= tg + 1e-9))) for tg in grid]
    if ks[-1] != len(log) - 1:
        grid.append(float(ts[-1])); ks.append(len(log) - 1)
    uk = sorted(set(ks))
    names, plist = ["prior"], [M.sanitize(card, M.assemble(cell.truth, card, card.mu0))]
    for k in uk:
        if k == 0:
            continue
        sn = snaps[k - 1]
        for e_ in ESTS:
            phb, pha, ea = sn[e_]
            names += [f"{e_}/base/{k}", f"{e_}/aug/{k}"]
            plist += [to_params(cell, phb), to_params(cell, pha, ea)]
    t1 = time.time()
    ev = Q.RegretEval("rov", cell.truth, cell.p_rich, recipes=("lqr",), n_var=3, truth_obj=cell.T_eval, tasks=TASKS)
    rg = ev.regret(plist, ("lqr",))
    wall_reg = time.time() - t1
    reg = {n: float(rg["lqr"][i]) for i, n in enumerate(names)}
    regt = {n: {t: float(rg[f"lqr@{t}"][i]) for t in TASKS} for i, n in enumerate(names)}
    traj = {}
    for e_ in ESTS:
        for c in CLASSES:
            traj[f"{e_}/{c}"] = [dict(t_grid=float(tg), k=int(k), t=float(ts[k]),
                                      regret=reg["prior"] if k == 0 else reg[f"{e_}/{c}/{k}"]) for tg, k in zip(grid, ks)]
    kf = len(log) - 1
    final = {f"{e_}/{c}": (reg["prior"] if kf == 0 else reg[f"{e_}/{c}/{kf}"]) for e_ in ESTS for c in CLASSES}
    final_task = {f"{e_}/{c}": regt[f"{e_}/{c}/{kf}"] for e_ in ESTS for c in CLASSES} if kf else {}
    theta_aug = {e_: dict(zip(("Y_uv", "N_ur"), np.asarray(snaps[-1][e_][2], float).tolist())) for e_ in ESTS}
    res = dict(seed=s, design=design, budget=budget, h=h, truth_tier="T3", n_steps=kf, water_s=float(ts[-1]),
               prims=[r["prim"] for r in log[1:]], ts=ts.tolist(), final=final, final_task=final_task,
               regret_prior=reg["prior"], traj=traj, theta_aug=theta_aug,
               phi_final={e_: dict(base=np.asarray(snaps[-1][e_][0]).tolist(), aug=np.asarray(snaps[-1][e_][1]).tolist())
                          for e_ in ESTS},
               own_ls_max_absdiff=own_diff, n_models=len(plist), hyper_source=ev.hyper_source,
               wall=dict(run=wall_run, regret=wall_reg, total=time.time() - t0))
    tag = f"t3ls_s{s}_{design}{int(budget)}"
    from .cluster_runner import _jsonable
    json.dump(_jsonable(res), open(os.path.join(out, tag + ".json"), "w"), indent=1)
    return {f"final_{k.replace('/', '_')}": v for k, v in final.items()} | dict(
        wall_s=res["wall"]["total"], n_steps=float(kf), own_ls_max_absdiff=own_diff)


# ------------------------------------------------------------------------------------------------ cells / runner
def cells(out, seeds=SEEDS):
    cs = [dict(kind="t3ls", seed=int(s), design=d, budget=b, est=int(240 if b == 900 else 480))
          for s in seeds for d in DESIGNS for b in BUDGETS]
    json.dump(cs, open(out, "w"), indent=1)
    return len(cs)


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
    cs = raw.get("jobs") if isinstance(raw, dict) else raw
    c = cs[a.job]
    os.makedirs(a.out, exist_ok=True)
    m = run_cell(int(c["seed"]), c["design"], float(c["budget"]), a.out)
    json.dump(m, open(os.path.join(a.out, "metrics.json"), "w"))
    print(json.dumps(m))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if any(x == "--job" or x.startswith("--job=") for x in argv):
        return run_job(argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cells", "submit", "analyze", "one"])
    ap.add_argument("--out")
    ap.add_argument("--cells")
    ap.add_argument("--campaign")
    ap.add_argument("--est", type=int, default=600)
    ap.add_argument("--mem-gb", type=float, default=2.0)
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--res")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--design", default="uv")
    ap.add_argument("--budget", type=float, default=900.0)
    a = ap.parse_args(argv)
    if a.mode == "cells":
        print(cells(a.out))
    elif a.mode == "one":
        os.makedirs(a.out, exist_ok=True)
        print(json.dumps(run_cell(a.seed, a.design, a.budget, a.out)))
    elif a.mode == "submit":
        from . import p3t3 as P3
        return P3.submit(a.cells, a.campaign, "hydroid_research.design.t3ls", a.est, a.mem_gb,
                         "hydroid T3-LS: LS / EE fits of base and u*v-augmented classes on the CFD-anchored T3 truth "
                         "(model form vs estimator)", a.go)
    else:
        from . import t3ls_analyze as A
        print(json.dumps(A.analyze(a.res), indent=1, default=float)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
