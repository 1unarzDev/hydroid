"""R1C-FIN (owner priority 1, 2026-12-02): finish R1c on fresh T3 vehicles (seeds 460-479).

Pre-registered plan: docs/experiments/R1C-FIN/analysis_plan.json (committed alone before any non-DEV run).

  python -m hydroid_research.design.r1cfin one --seed 1000 --out /tmp/r1cfin          # DEV pilot / timing only
  python -m hydroid_research.design.r1cfin cells   --out /tmp/r1cfin/cells.json         # seeds 460-479 x {uv, protocol_ls}
  python -m hydroid_research.design.r1cfin submit  --cells C --campaign hydroid-r1cfin-1 [--go]
  python -m hydroid_research.design.r1cfin analyze --res RESULTS_DIR
Cluster runner: python -m hydroid_research.design.r1cfin --job J --cells C --out DIR.

Per (seed, design): the frozen protocol_ls arm (design "uv" = REV-WAVES R1c u*v-exciting variant) runs on the T3 truth
by run.run_arm unchanged for the tuned protocol's pool time (900 s water budget, the same as protocol_ls at 900 s).
Every executed primitive (and bollard pull) is ALSO credited to a FRESH increment posterior per estimator, so any
subset of the data can be fitted afterwards (posteriors are additive in F_raw, g, FAE, FEE, gE):
  ls       plain LS (model.PlainLSPosterior arithmetic; the arm's own estimator), extras with 1e-6 ridge (prior-sd units)
  ee_wide  shared EE estimator (model.LagProfilePosterior + C2Planner.credit) with the two aug extra-term prior sds
           WIDENED to SD_WIDE (Y_uv 100, N_ur 10; card sdE 0.0198 / 0.154 pinned Y_uv in T3-LS), prior mean 0
Classes base / aug (+Y_uv, N_ur jointly); controller card = model.assemble + model.sanitize (prior-informed
constraints; aug terms in Theta, unclamped). Selection between base and aug, per estimator:
  (a) held-out prediction loss: fit on primitives completed by 70 % of the final water time (bollard always in train),
      loss = sum w r^2 / sum w over the remaining primitives' Case-P rows (nominal lag, LS row weights),
      r = b - A phi - E e; deploy the chosen class fitted on ALL data
  (b) validation flight: stop.validate.Validator closed-loop LQR flights of the all-data cards on the pool truth, fixed
      set = tasks step + eight x 3 realisations val_seeds(seed, 0, 3), full task length, measured cost;
      score = mean over tasks of log(mean over realisations of mean measured stage cost); b' = STRUCT-SEL primary
      (step, first 33 %, realisation 0)
True regret (evaluation only, never used by a selector): q1regret.RegretEval LQR step + eight, 3 variants, vs M*_rich
on T_eval, at every 60-s checkpoint and at the end of the budget.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

SEEDS = list(range(460, 480))
DESIGNS = ("uv", "protocol_ls")
BUDGET = 900.0
ESTS = ("ls", "ee_wide")
CLASSES = ("base", "aug")
ARENA = "pool18x12"
TASKS = ("step", "eight")
EPS = (0.1, 0.2)
GRID_S = 60.0
TRAIN_FRAC = 0.7
FRAC_B2 = 0.33
N_REP = 3
AUG = ((1, "uv"), (2, "ur"))
SD_WIDE = (100.0, 10.0)         # ee_wide prior sd of (Y_uv, N_ur), mean 0
HYD = os.path.expanduser("~/hydroid")
EXP = os.path.join(HYD, "docs", "experiments", "R1C-FIN")


def aug_index(card):
    from .. import planar as P
    want = [(d, P.IDX[b]) for d, b in AUG]
    idx = [card.extras.index(t) for t in want]
    assert sorted(idx) in [sorted(s) for s in card.extra_sets], "aug terms are not one card extra set"
    return idx


def joint_aug(post, card, idx, est):
    """Joint fit of [psi; e] over the identifier class + extras idx from the posterior's normal equations."""
    p = card.p
    if est == "ls":
        L0 = post.F + 1e-6 * np.eye(p)
        ridgeE = 1e-6 / np.asarray(card.sdE)[idx] ** 2
    else:
        L0 = np.eye(p) + post.F
        ridgeE = 1.0 / np.asarray(SD_WIDE) ** 2
    Lj = np.block([[L0, post.FAE[:, idx]], [post.FAE[:, idx].T, post.FEE[np.ix_(idx, idx)] + np.diag(ridgeE)]])
    m = np.linalg.solve(Lj, np.concatenate([post.g, post.gE[idx]]))
    return card.mu0 + card.sd0 * m[:p], m[p:]


def base_fit(post, card, est):
    L = post.F + 1e-6 * np.eye(card.p) if est == "ls" else np.eye(card.p) + post.F
    return card.mu0 + card.sd0 * np.linalg.solve(L, post.g)


def to_params(cell, phi, e=None):
    from .. import planar as P
    from . import model as M
    p = M.assemble(cell.truth, cell.card, phi)
    if e is not None:
        for (d, b), val in zip(AUG, e):
            p["Theta"][d, P.IDX[b]] = float(val)
    return M.sanitize(cell.card, p)


# ------------------------------------------------------------------------------------------------ additive posteriors
def _blank(card, est):
    from . import model as M
    return M.PlainLSPosterior(card) if est == "ls" else M.LagProfilePosterior(card)


def _add(dst, inc):
    for k in ("F_raw", "g", "FAE", "FEE", "gE"):
        setattr(dst, k, getattr(dst, k) + getattr(inc, k))
    dst.rWr += inc.rWr
    dst.n_rows += inc.n_rows


def combine(card, est, incs):
    """Posterior = sum of increment posteriors (F = PSD projection of the summed F_raw, as Posterior.add_rows)."""
    from . import model as M
    q = _blank(card, est)
    if est == "ls":
        for inc in incs:
            _add(q, inc)
        q.F = M._psd(q.F_raw)
        return q
    for s_, m_ in q.members.items():
        for inc in incs:
            _add(m_, inc.members[s_])
        m_.F = M._psd(m_.F_raw)
    q._sync()
    return q


def fits(cell, idx, post, est):
    phb = base_fit(post, cell.card, est)
    pha, e = joint_aug(post, cell.card, idx, est)
    return dict(base=(phb, None), aug=(pha, e))


def heldout_loss(card, idx, phi, e, rows):
    num = den = 0.0
    for A, b, w, E in rows:
        r = b - A @ phi
        if e is not None:
            r = r - E[:, idx] @ np.asarray(e)
        num += float(np.sum(w * r * r))
        den += float(np.sum(w))
    return num / den if den > 0 else float("nan")


# ------------------------------------------------------------------------------------------------ one cell
def run_cell(s, design, out, budget=BUDGET, validate=True):
    from ..stop import validate as VA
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
    incs = []                         # per credited event: {est: increment posterior, rows: (A, b, w, E) or None}
    own = {}
    base_cls = M.PlainLSPosterior

    class Tap(base_cls):              # the arm's own posterior; forwards bollard updates
        def __init__(self, c):
            super().__init__(c)
            own["post"] = self

        def add_direct(self, i_, vals, sds):
            super().add_direct(i_, vals, sds)
            ev = {}
            for e_ in ESTS:
                q = _blank(card, e_) if e_ == "ee_wide" else base_cls(card)
                q.add_direct(i_, vals, sds)
                ev[e_] = q
            ev["rows"] = None
            incs.append(ev)
    orig_credit = R.arm_credit

    def credit(ctx, cmds, ex):
        orig_credit(ctx, cmds, ex)
        c = np.asarray(cmds, float)
        Af, bf, *_ = S.rows(ctx["v_anchor"], card, ex["nu"], ex["nudot"], c, eiv=False)
        w = M.row_weights(card, len(ex["nu"]))
        E = M.extra_cols(card, ex["nu"])
        ql = base_cls(card)
        ql.add_rows(Af, bf, w, None, E)
        qe = M.LagProfilePosterior(card)
        C2Planner.credit(dict(ctx, post=qe), c, ex)
        incs.append({"ls": ql, "ee_wide": qe, "rows": (Af, bf, w, E)})
    M.PlainLSPosterior, R.arm_credit = Tap, credit
    try:
        log, _, _ = R.run_arm(cell, arm, budget)
    finally:
        M.PlainLSPosterior, R.arm_credit = base_cls, orig_credit
    wall = dict(run=time.time() - t0)
    assert len(incs) == len(log) - 1, (len(incs), len(log))
    ts = np.array([r["t"] for r in log])
    kf = len(log) - 1
    full = {e_: combine(card, e_, [ev[e_] for ev in incs]) for e_ in ESTS}
    own_diff = float(np.max(np.abs(own["post"].mean() - full["ls"].mean())))
    # ---- (a) held-out split: train = events completed by TRAIN_FRAC x final water time (bollard always train)
    t_split = TRAIN_FRAC * float(ts[-1])
    is_train = [(ev["rows"] is None) or (ts[k + 1] <= t_split) for k, ev in enumerate(incs)]
    test_rows = [ev["rows"] for ev, tr in zip(incs, is_train) if not tr]
    held = {}
    for e_ in ESTS:
        ptr = combine(card, e_, [ev[e_] for ev, tr in zip(incs, is_train) if tr])
        ft = fits(cell, idx, ptr, e_)
        held[e_] = {c: heldout_loss(card, idx, ft[c][0], ft[c][1], test_rows) for c in CLASSES}
    # ---- all-data cards
    F_all = {e_: fits(cell, idx, full[e_], e_) for e_ in ESTS}
    cards = {f"{e_}/{c}": to_params(cell, *F_all[e_][c]) for e_ in ESTS for c in CLASSES}
    theta_aug = {e_: dict(zip(("Y_uv", "N_ur"), np.asarray(F_all[e_]["aug"][1], float).tolist())) for e_ in ESTS}
    # ---- regret: prior, checkpoints (60-s grid), final
    grid = list(np.arange(GRID_S, budget + 1e-9, GRID_S))
    ks = [int(np.max(np.flatnonzero(ts <= tg + 1e-9))) for tg in grid]
    if ks[-1] != kf:
        grid.append(float(ts[-1])); ks.append(kf)
    names, plist = ["prior"], [M.sanitize(card, M.assemble(cell.truth, card, card.mu0))]
    for k in sorted(set(ks)):
        if k == 0:
            continue
        for e_ in ESTS:
            pk = full[e_] if k == kf else combine(card, e_, [ev[e_] for ev in incs[:k]])
            fk = fits(cell, idx, pk, e_)
            for c in CLASSES:
                names.append(f"{e_}/{c}/{k}")
                plist.append(cards[f"{e_}/{c}"] if k == kf else to_params(cell, *fk[c]))
    t1 = time.time()
    ev_ = Q.RegretEval("rov", cell.truth, cell.p_rich, recipes=("lqr",), n_var=3, truth_obj=cell.T_eval, tasks=TASKS)
    rg = ev_.regret(plist, ("lqr",))
    wall["regret"] = time.time() - t1
    reg = {n: float(rg["lqr"][i]) for i, n in enumerate(names)}
    regt = {n: {t: float(rg[f"lqr@{t}"][i]) for t in TASKS} for i, n in enumerate(names)}
    traj = {f"{e_}/{c}": [dict(t_grid=float(tg), k=int(k), t=float(ts[k]),
                               regret=reg["prior"] if k == 0 else reg[f"{e_}/{c}/{k}"]) for tg, k in zip(grid, ks)]
            for e_ in ESTS for c in CLASSES}
    final = {f"{e_}/{c}": (reg["prior"] if kf == 0 else reg[f"{e_}/{c}/{kf}"]) for e_ in ESTS for c in CLASSES}
    final_task = {f"{e_}/{c}": regt[f"{e_}/{c}/{kf}"] for e_ in ESTS for c in CLASSES} if kf else {}
    # ---- (b) validation flights of the all-data cards (+ M* diagnostic, never used by a selector)
    val, vsec = {}, {}
    if validate:
        t1 = time.time()
        V = VA.Validator(cell, tasks=TASKS)
        vn = list(cards) + ["mstar"]
        vp = [cards[n] for n in cards] + [cell.p_rich]
        fl = V.fly(vp, [VA.val_seeds(s, 0, N_REP) for _ in vp])
        for i, n in enumerate(vn):
            val[n] = {}
            for t in TASKS:
                st, bad = fl[t]
                kb = int(math.ceil(FRAC_B2 * st.shape[-1]))
                val[n][t] = dict(full=st[i].mean(-1).tolist(), prefix=st[i, :, :kb].mean(-1).tolist(),
                                 bad=bad[i].tolist())
        vsec = {t: V.seconds(t) for t in TASKS} | {f"{t}_prefix": V.seconds(t, FRAC_B2) for t in TASKS}
        wall["validation"] = time.time() - t1
    res = dict(seed=s, design=design, budget=budget, h=h, truth_tier="T3", n_steps=kf, water_s=float(ts[-1]),
               prims=[r["prim"] for r in log[1:]], ts=ts.tolist(), t_split=t_split, n_train=int(sum(is_train)),
               n_test=len(test_rows), heldout=held, final=final, final_task=final_task, regret_prior=reg["prior"],
               traj=traj, theta_aug=theta_aug, sd_wide=list(SD_WIDE), sdE_card=np.asarray(card.sdE)[idx].tolist(),
               val=val, val_seconds=vsec, own_ls_max_absdiff=own_diff, n_models=len(plist),
               hyper_source=ev_.hyper_source, wall=dict(wall, total=time.time() - t0))
    from .cluster_runner import _jsonable
    json.dump(_jsonable(res), open(os.path.join(out, f"r1cfin_s{s}_{design}{int(budget)}.json"), "w"), indent=1)
    return {f"final_{k.replace('/', '_')}": v for k, v in final.items()} | dict(
        wall_s=res["wall"]["total"], n_steps=float(kf), own_ls_max_absdiff=own_diff)


# ------------------------------------------------------------------------------------------------ analysis
def _wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 3
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [p, max(0.0, c - hw), min(1.0, c + hw)]


def _boot(x, fn=np.mean, B=10000, seed=7):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    bs = [fn(x[rng.integers(0, len(x), len(x))]) for _ in range(B)]
    return [float(fn(x)), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]


def vscore(r, n):
    return float(np.mean([math.log(max(np.mean(r["val"][n][t]["full"]), 1e-300)) for t in TASKS]))


def choose(r, e_):
    a = min(CLASSES, key=lambda c: r["heldout"][e_][c] if np.isfinite(r["heldout"][e_][c]) else np.inf)
    b = min(CLASSES, key=lambda c: vscore(r, f"{e_}/{c}"))
    b2 = min(CLASSES, key=lambda c: r["val"][f"{e_}/{c}"]["step"]["prefix"][0])
    orc = min(CLASSES, key=lambda c: r["final"][f"{e_}/{c}"])
    return dict(a=a, b=b, b2=b2, oracle=orc)


def analyze(res_dir, exp=EXP, seeds=SEEDS):
    import glob
    runs = {}
    for f in glob.glob(os.path.join(res_dir, "**", "r1cfin_s*.json"), recursive=True):
        r = json.load(open(f))
        if r["seed"] in seeds:
            runs[(r["seed"], r["design"])] = r
    out = dict(n_runs=len(runs), designs={})
    for d in DESIGNS:
        ss = sorted(s for (s, dd) in runs if dd == d)
        n = len(ss)
        D = dict(n=n, seeds=ss, arms={}, select={})
        for e_ in ESTS:
            for c in CLASSES:
                x = np.array([runs[(s, d)]["final"][f"{e_}/{c}"] for s in ss])
                D["arms"][f"{e_}/{c}"] = dict(
                    ready_end={str(eps): _wilson(int(np.sum(x <= eps)), n) for eps in EPS},
                    ready_any={str(eps): _wilson(int(sum(min(p["regret"] for p in runs[(s, d)]["traj"][f"{e_}/{c}"])
                                                         <= eps for s in ss)), n) for eps in EPS},
                    mean_final=_boot(x), median_final=_boot(x, np.median), per_seed=dict(zip(map(str, ss), x.tolist())))
            xa = np.array([runs[(s, d)]["final"][f"{e_}/aug"] for s in ss])
            xb = np.array([runs[(s, d)]["final"][f"{e_}/base"] for s in ss])
            D["arms"][f"{e_}/aug-base"] = dict(mean=_boot(xa - xb), n_aug_better=int(np.sum(xa < xb)))
            D["arms"][f"{e_}/theta_aug"] = {k: dict(median=float(np.median([runs[(s, d)]["theta_aug"][e_][k] for s in ss])),
                                                   min=float(np.min([runs[(s, d)]["theta_aug"][e_][k] for s in ss])),
                                                   max=float(np.max([runs[(s, d)]["theta_aug"][e_][k] for s in ss])))
                                            for k in ("Y_uv", "N_ur")}
            if not all(runs[(s, d)]["val"] for s in ss):
                continue
            picks = {s: choose(runs[(s, d)], e_) for s in ss}
            R_ = lambda k: np.array([runs[(s, d)]["final"][f"{e_}/{picks[s][k]}"] for s in ss])
            sel = {}
            for k in ("a", "b", "b2", "oracle"):
                x = R_(k)
                sel[k] = dict(aug_rate=_wilson(sum(picks[s][k] == "aug" for s in ss), n),
                              oracle_agreement=_wilson(sum(picks[s][k] == picks[s]["oracle"] for s in ss), n),
                              mean_regret=_boot(x),
                              ready_end={str(eps): _wilson(int(np.sum(x <= eps)), n) for eps in EPS},
                              minus_oracle=_boot(x - R_("oracle")),
                              picks={str(s): picks[s][k] for s in ss})
            sel["b-a"] = dict(mean=_boot(R_("b") - R_("a")), n_b_better=int(np.sum(R_("b") < R_("a"))),
                              n_a_better=int(np.sum(R_("b") > R_("a"))))
            D["select"][e_] = sel
        out["designs"][d] = D
    # cross-design (paired by seed): uv - protocol_ls on the LS aug / base classes
    ss = sorted(set(s for (s, d) in runs if d == "uv") & set(s for (s, d) in runs if d == "protocol_ls"))
    out["uv_minus_protocol_ls"] = {f"{e_}/{c}": _boot([runs[(s, "uv")]["final"][f"{e_}/{c}"] -
                                                       runs[(s, "protocol_ls")]["final"][f"{e_}/{c}"] for s in ss])
                                   for e_ in ESTS for c in CLASSES} if ss else {}
    out["decision"] = decide(out)
    json.dump(out, open(os.path.join(exp, "results.json"), "w"), indent=1, default=float)
    return out


def decide(out):
    """Pre-registered rule (analysis_plan.json "decision_rule"); primary = design uv, estimator ls."""
    res = {}
    D = out["designs"].get("uv")
    if not D:
        return res
    for e_ in ESTS:
        A = D["arms"][f"{e_}/aug"]
        p2 = A["ready_end"]["0.2"][0]
        q1 = "READY" if p2 >= 0.70 else ("PARTIAL" if (p2 >= 0.25 or A["mean_final"][2] <= 0.20) else "NOT READY")
        q2 = {}
        for k in ("b", "a", "b2"):
            if e_ in D["select"]:
                w = D["select"][e_][k]["aug_rate"]
                q2[k] = "PICKS AUG" if w[1] > 0.5 else ("DOES NOT PICK AUG" if w[2] < 0.5 else "INCONCLUSIVE")
        res[e_] = dict(Q1=q1, Q1_p_ready_eps02=p2, Q1_p_ready_eps01=A["ready_end"]["0.1"][0],
                       Q1_mean_final=A["mean_final"], Q2=q2)
    res["primary"] = dict(Q1=res["ls"]["Q1"], Q2=res["ls"]["Q2"].get("b"))
    return res


# ------------------------------------------------------------------------------------------------ cells / runner
def cells(out, seeds=SEEDS):
    cs = [dict(kind="r1cfin", seed=int(s), design=d, est=420) for s in seeds for d in DESIGNS]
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
    m = run_cell(int(c["seed"]), c["design"], a.out)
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
    ap.add_argument("--est", type=int, default=420)
    ap.add_argument("--mem-gb", type=float, default=2.0)
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--res")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--design", default="uv")
    a = ap.parse_args(argv)
    if a.mode == "cells":
        print(cells(a.out))
    elif a.mode == "one":
        os.makedirs(a.out, exist_ok=True)
        print(json.dumps(run_cell(a.seed, a.design, a.out)))
    elif a.mode == "submit":
        from . import p3t3 as P3
        return P3.submit(a.cells, a.campaign, "hydroid_research.design.r1cfin", a.est, a.mem_gb,
                         "hydroid R1C-FIN: u*v-exciting protocol at 900 s on fresh T3 vehicles; LS / wide-prior EE "
                         "base vs augmented class; structure selection by held-out prediction vs validation flight", a.go)
    else:
        print(json.dumps(analyze(a.res)["decision"], indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
