"""CTRL-EST (plan_next package A; G3 review v3 section 2g / item 11): the identification-for-control baseline.

Same protocol_ls data stream as CORE-TTR (est.core_ttr.run_design loop: same cell, design, rng draw order, credited
segments, bollard pulls, checkpoints), Case P sensing, prior-informed constraints (design.run.SANITIZE = "prior"),
frozen Q1-F1B LQR regret (step + eight). Estimators on that stream:
  ls   plain LS (CORE-TTR, recomputed; must reproduce the stored runs)
  ee   est.core EE (CORE-TTR, recomputed)
  hr   H_R-weighted LS: plain LS whose equation-error row weights are multiplied by (q_i / mean q)^GAMMA,
       q_i = a_i^T H a_i / a_i^T a_i (row a_i in prior-sd psi coordinates, H = suite H_R of the ROV for {step, eight},
       LQR, docs/experiments/C4-STOP/hr_suite.json "rov", prior-mean designer-side, no truth); the mean is over the
       rows of the same segment and equation (so only within-segment emphasis changes) ... see _hr_weights
  pf   prefiltered LS: plain LS on rows whose columns and target are zero-phase band-pass filtered per segment and
       per equation (2nd-order Butterworth, sosfiltfilt), passband [w_lo / KAPPA, KAPPA * w_hi] rad/s with w_lo / w_hi
       the smallest / largest closed-loop eigenvalue magnitude of the frozen LQR designs (step, eight) on the
       prior-mean card (sanitised) -- the closed-loop bandwidth, designer-side
  val  validated-cost selection (computed in the analysis): at each checkpoint the card among {ls, ee, hr, pf} with
       the lowest measured in-pool closed-loop cost: one short LQR validation flight per card (stop.validate.Validator,
       step task, C4B frozen prefix FRAC = 0.33, the same fresh disturbance + sensor-noise realisation for the four
       cards, measured navigation states only; never the truth parameters or the true regret)

GAMMA and KAPPA are tuned on DEV seed 1000 only (``dev`` command), then frozen in TUNED below before any report run.

  python -m hydroid_research.est.ctrl_est dev --seed 1000 --out /tmp/ctrlest_dev
  python -m hydroid_research.est.ctrl_est cells --out /tmp/ctrlest/cells.json
  python -m hydroid_research.est.ctrl_est analyze --results DIR --corettr DIR --out results.json
  cluster runner: main(["--job", J, "--cells", C, "--out", D])
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np

from . import core_ttr as CT

HR_PATH = os.path.join(os.path.dirname(__file__), "ctrl_est_hr_rov.json")   # copy of C4-STOP hr_suite.json["rov"]
EST = ("ls", "ee", "hr", "pf")
CAND = ("ls", "ee", "hr", "pf")
GAMMA_GRID = (0.5, 1.0, 2.0)
KAPPA_GRID = (1.0, 2.0, 4.0)
TUNED = {"gamma": 1.0, "kappa": 1.0}            # frozen after the DEV run (seed 1000), before any report run
FRAC = 0.33                                     # C4B / STRUCT-SEL frozen validation prefix
VAL_TASK = "step"


# ============================================================================= designer-side quantities
def hr_psi(card):
    d = json.load(open(HR_PATH))
    s = np.asarray(d["sd0"], float)
    assert np.allclose(s, card.sd0), "hr_suite sd0 != card sd0"
    return np.asarray(d["H_R"], float) * np.outer(s, s)


def cl_band(cell):
    """(w_lo, w_hi) rad/s: min / max |eig| of the closed loop of the frozen LQR designs (step, eight) on the
    prior-mean card (sanitised) -- the same A, B, K construction as control.lqr_gain."""
    import jax
    from .. import control as C, planar as P, tasks as T
    from ..design import model as M, q1regret as Q
    card, v = cell.card, cell.card.v
    p0 = M.sanitize(card, M.assemble(cell.truth, card, card.mu0))
    mp = C.prep_model(v, p0)
    hp = Q.hyper_path(cell.T_exec.tier)
    hyper = Q.load_hyper(hp if os.path.exists(hp) else Q.HYPER_PATH)
    allt = T.tasks_for(v)
    lam = []
    for tn in CT.SUITE:
        h = tuple(hyper.get(cell.fam, {}).get(tn, {}).get("lqr", (1.0, 1.0)))
        K = np.asarray(C.lqr_gain(v, mp, allt[tn], tn, r_scale=h[0], vel_weight=h[1])["K"], float)
        U = v.speeds["pool"]
        u0 = {"station": 0.0, "step": 0.3 * U, "eight": U}[tn]
        J = np.asarray(jax.jacfwd(lambda n: mp["Theta"] @ P.phi(n))(jax.numpy.array([u0, 0.0, 0.0])))
        Minv = np.linalg.inv(np.asarray(mp["M"]))
        A = np.zeros((9, 9)); B = np.zeros((9, 3))
        A[0:3, 3:6] = np.eye(3); A[3:6, 3:6] = Minv @ J; A[6:9, 0:3] = np.eye(3)
        B[3:6] = Minv
        lam += list(np.abs(np.linalg.eigvals(A + B @ K)))        # z' = A z + (-B)(-K z)
    lam = np.asarray(lam)
    return float(lam.min()), float(lam.max())


def _hr_weights(Af, H, gamma):
    """Row-weight multipliers (q / mean q)^gamma, q = Rayleigh quotient of the psi-coordinate row under H; the mean
    is per equation (u, v, r) within the segment, so each equation keeps its total weight."""
    N = Af.shape[0] // 3
    q = np.einsum("ij,jk,ik->i", Af, H, Af) / np.maximum(np.einsum("ij,ij->i", Af, Af), 1e-300)
    q = np.maximum(q, 0.0).reshape(N, 3)
    m = q.mean(0, keepdims=True)
    r = np.where(m > 0, q / np.where(m > 0, m, 1.0), 1.0)
    return (np.maximum(r, 1e-6) ** gamma).reshape(-1)


def _bandpass(X, lo, hi, dt):
    """Zero-phase 2nd-order Butterworth band-pass along axis 0 (lo, hi in rad/s)."""
    from scipy.signal import butter, sosfiltfilt
    nyq = math.pi / dt
    hi = min(hi, 0.8 * nyq)
    lo = min(lo, 0.5 * hi)
    sos = butter(2, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
    padlen = min(3 * (2 * len(sos) + 1), X.shape[0] - 1)
    return sosfiltfilt(sos, X, axis=0, padtype="odd", padlen=padlen)


# ============================================================================= estimators
def make_post(card, kind, gamma=None, kappa=None, band=None, H=None):
    from .design_adapter import CorePosterior
    from . import core as EC
    from ..tasks import DT_C

    class CtrlLS(CorePosterior):
        """Plain LS (CorePosterior 'ls') with H_R row weights (hr) or band-pass prefiltered rows (pf)."""

        def update(self, ctx, executed_cmds, meas):
            self.configure(ctx)
            se = self.est
            st, o, va = se.st, se.opts, se.anchors.vehicle
            nu, nudot = np.asarray(meas["nu"], float), np.asarray(meas["nudot"], float)
            cmds = np.asarray(executed_cmds, float)
            a_est, _ = EC.reconstruct_actuator(st.delay_s, np.asarray(st.lag_value, float), cmds)
            Af, bf = EC.anchored_rows(va, nu, nudot, a_est)
            N = len(nu)
            w = 1.0 / np.tile(np.asarray(o.eq_sd) ** 2, N)
            if kind == "hr":
                w = w * _hr_weights(Af * card.sd0[None, :], H, gamma)
            elif kind == "pf":
                p = Af.shape[1]
                Af = _bandpass(Af.reshape(N, 3, p), band[0] / kappa, band[1] * kappa, DT_C).reshape(3 * N, p)
                bf = _bandpass(bf.reshape(N, 3), band[0] / kappa, band[1] * kappa, DT_C).reshape(-1)
            se.post.add_rows(Af, bf, w, None, None, block=se.n_seg)
            se.n_seg += 1
            se.segments.append(dict(kind="executed", n=N))

    if kind in ("ls", "ee"):
        return CorePosterior(card, "ls" if kind == "ls" else "core")
    return CtrlLS(card, "ls")


# ============================================================================= design run (CORE-TTR loop, no OE)
def run_design(c, out, max_steps=None, variants=None, validate=True):
    """CORE-TTR run_design (protocol_ls) with arms ls, ee, hr, pf (+ ``variants``: extra {name: (kind, gamma,
    kappa)} for DEV tuning). Writes design_protocol_ls_s<seed>.json."""
    from ..design import run as R, baselines as BL
    from .design_adapter import patched_design
    from ..design import primitives as PR, info as I
    cell = R.Cell("rov", CT.ARENA, int(c["seed"]), source="gen", truth="F1b")
    cell.suite = list(CT.SUITE)
    card, lib = cell.card, cell.lib
    name = c.get("design", "protocol_ls")
    H, band = hr_psi(card), cl_band(cell)
    g, kp = c.get("gamma", TUNED["gamma"]), c.get("kappa", TUNED["kappa"])
    spec = {"ls": ("ls", None, None), "ee": ("ee", None, None)}
    if g is not None:
        spec["hr"] = ("hr", g, None)
    if kp is not None:
        spec["pf"] = ("pf", None, kp)
    spec.update(variants or {})
    arm = BL.make_arm(name, cell.truth, card, c.get("h", CT.H_FROZEN[name]))
    posts = {e: make_post(card, k, gamma=gg, kappa=kk, band=band, H=H) for e, (k, gg, kk) in spec.items()}
    own = "ls" if getattr(arm, "estimator", "core") == "ls" else "ee"
    lat = R.L_DEC if arm.adaptive else 0.0
    arm_seed = [cell.seed, R.FAM_ID["rov"], R.ARENA_ID[CT.ARENA],
                R.ARM_ID.get(arm.name, __import__("zlib").crc32(arm.name.encode()) % 100000)]
    ctx = dict(card=card, lib=lib, post=posts[own], v_anchor=cell.truth, budget=R.BUDGET, prior_pred=cell.prior_pred[lat],
               latency=lat, arm_seed=arm_seed + [2], w_params=cell.w_params, cell=cell)
    rng = np.random.default_rng(arm_seed + [1])
    ctx["rng"] = rng
    names = list(spec)
    wall = {e: [] for e in names}
    with patched_design():
        arm.prepare(ctx)
        t = 0.0
        phis = {e: [posts[e].mean()] for e in names}
        ts, prims = [0.0], [""]
        k = 0
        while True:
            i = arm.choose(ctx, R.BUDGET - t)
            if i is None or (max_steps is not None and k >= max_steps):
                break
            k += 1
            pr = lib.prims[i]
            if pr.bollard:
                idx = I.kr_index(card)
                vals = [cell.truth.params["kr"][card.free_names[j][1]] * (1 + PR.BOLLARD_SD * rng.normal()) for j in idx]
                sds = [PR.BOLLARD_SD * abs(vv) for vv in vals]
                for e in names:
                    w0 = time.perf_counter()
                    posts[e].add_direct(idx, vals, sds)
                    wall[e].append(time.perf_counter() - w0)
                used = I.bollard_cost(card)
            else:
                st = pr.extra.get("start", np.zeros(2))
                ex = cell.T_exec.execute(pr.cmds, pr.psi0, rng, start_sd=PR.START_SD, start=st)
                for e in names:
                    w0 = time.perf_counter()
                    R.arm_credit(dict(ctx, post=posts[e]), pr.cmds, ex)
                    wall[e].append(time.perf_counter() - w0)
                xs = ex["xs"]
                spd = float(np.hypot(xs[-1, 3], xs[-1, 4]))
                used = (PR.setup_time(pr, card.v.speeds) + pr.duration +
                        PR.reset_time(card, xs[-1, :2], xs[-1, 2], spd, lib.a_brake, card.v.speeds))
            t += lat + used
            ts.append(t); prims.append(pr.label)
            for e in names:
                phis[e].append(posts[e].mean())
    n = len(ts)
    allp = [phis[e][j] for e in names for j in range(n)]
    w0 = time.perf_counter()
    reg = R.regret_q1(cell, allp, tasks=tuple(CT.SUITE), recipes=CT.RECIPES)
    w_reg = time.perf_counter() - w0
    regret, perr, q = {}, {}, 0
    for e in names:
        regret[e], perr[e] = [], []
        for j in range(n):
            regret[e].append(dict(t=float(ts[j]), k=j, prim=prims[j], lqr=float(reg["lqr"][q]),
                                  lqr_signed=float(reg["lqr_signed"][q]), lqr_clipfrac=float(reg["lqr_clipfrac"][q])))
            perr[e].append(float(np.sqrt(np.mean(((np.asarray(phis[e][j]) - cell.phi_star) / card.sd0) ** 2))))
            q += 1
    val = None
    w_val = 0.0
    if validate:
        from ..stop import validate as VA
        w0 = time.perf_counter()
        V = VA.Validator(cell, tasks=(VAL_TASK,))
        cand = [e for e in CAND if e in names]
        plist, seeds, keys = [], [], []
        for j in range(1, n):                                  # one validation round per checkpoint k >= 1
            for e in cand:
                plist.append(R.model_params(cell, phis[e][j]))
                seeds.append(VA.val_seeds(int(c["seed"]), j, 1))     # same realisation for the 4 cards (paired)
                keys.append((j, e))
        fl = V.fly(plist, seeds)[VAL_TASK]
        stg, bad = fl
        kk = int(math.ceil(FRAC * stg.shape[-1]))
        val = dict(cand=cand, frac=FRAC, task=VAL_TASK, flight_s=kk * 0.1,
                   cost={e: [None] + [None] * (n - 1) for e in cand}, bad={e: [None] * n for e in cand})
        for (j, e), s_, b_ in zip(keys, stg[:, 0, :kk].mean(-1), bad[:, 0]):
            val["cost"][e][j] = float(s_)
            val["bad"][e][j] = bool(b_)
        w_val = time.perf_counter() - w0
    res = dict(mode="design", experiment="CTRL-EST", n_steps_total=n - 1, ts=ts, design=name, seed=int(c["seed"]),
               h=c.get("h", CT.H_FROZEN[name]), truth="F1b", arena=CT.ARENA, suite=list(CT.SUITE),
               recipes=list(CT.RECIPES), spec={e: list(v) for e, v in spec.items()}, band_rad_s=list(band),
               regret=regret, perr=perr, phis={e: [np.asarray(p).tolist() for p in phis[e]] for e in names},
               wall_update_s=wall, wall_regret_s=w_reg, wall_val_s=w_val, val=val)
    os.makedirs(out, exist_ok=True)
    json.dump(CT._jsonable(res), open(os.path.join(out, f"design_{name}_s{c['seed']}.json"), "w"))
    fin = {e: regret[e][-1]["lqr"] for e in names}
    return {f"final_{e}": fin[e] for e in fin} | {"n_steps": float(n - 1), "wall_val_s": w_val, "wall_reg_s": w_reg}


# ============================================================================= DEV tuning (seed 1000 only)
def dev(seed, out):
    if seed in CT.SEEDS:
        raise SystemExit("DEV tuning must not use report seeds 600-619")
    var = {f"hr_g{g}": ("hr", g, None) for g in GAMMA_GRID} | {f"pf_k{k}": ("pf", None, k) for k in KAPPA_GRID}
    m = run_design(dict(design="protocol_ls", seed=seed, gamma=None, kappa=None), out, variants=var, validate=False)
    d = json.load(open(os.path.join(out, f"design_protocol_ls_s{seed}.json")))
    B = CT.B
    summ = {}
    for e, rr in d["regret"].items():
        x = [r["lqr"] for r in rr if r["t"] <= B + 1e-9]
        summ[e] = dict(final=x[-1], mean_last5=float(np.mean(x[-5:])), min=float(np.min(x)))
    pick = lambda pre: min((e for e in summ if e.startswith(pre)), key=lambda e: summ[e]["final"])
    sel = dict(gamma=float(pick("hr_g")[4:]), kappa=float(pick("pf_k")[4:]))
    json.dump(dict(seed=seed, summary=summ, selected=sel, band_rad_s=d["band_rad_s"], rule="lowest final (900 s) "
                   "LQR regret on DEV seed 1000 per arm"), open(os.path.join(out, "dev_tuning.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1), sel, d["band_rad_s"])
    return sel


# ============================================================================= analysis
def _load(results_dir, pat):
    import glob
    runs = {}
    for f in glob.glob(os.path.join(results_dir, "**", pat), recursive=True):
        d = json.load(open(f))
        if d.get("primary", True):
            runs[d["seed"]] = d
    return runs


def analyze(res_dir, corettr_dir, plan=None):
    B, boot, EPS = CT.B, CT._boot, CT.EPS
    new = _load(res_dir, "design_protocol_ls_s*.json")
    old = _load(corettr_dir, "design_protocol_ls_s*_c0.json")
    ss = sorted(set(new) & set(old) & set(CT.SEEDS))
    n = len(ss)
    # ---- invariants: same stream (prims, times) and ls / ee reproduce the stored CORE-TTR runs
    inv, maxd = [], {"ls": [], "ee": []}
    for s in ss:
        a, b = new[s], old[s]
        same = a["ts"] == b["ts"] or np.allclose(a["ts"], b["ts"], atol=1e-9)
        if not same:
            inv.append([s, "stream differs"])
        for e in ("ls", "ee"):
            x = np.array([r["lqr"] for r in a["regret"][e]]); y = np.array([r["lqr"] for r in b["regret"][e]])
            if len(x) != len(y):
                inv.append([s, e, "length"]); continue
            maxd[e].append(float(np.max(np.abs(x - y))))
    rep = dict(max_abs=max(maxd["ls"] + maxd["ee"]) if ss else None,
               median_abs=float(np.median(maxd["ls"] + maxd["ee"])) if ss else None)
    # ---- regret series per arm (ls / ee from the stored CORE-TTR runs, as pre-registered)
    R = {"ls": {s: old[s]["regret"]["ls"] for s in ss}, "ee": {s: old[s]["regret"]["ee"] for s in ss},
         "hr": {s: new[s]["regret"]["hr"] for s in ss}, "pf": {s: new[s]["regret"]["pf"] for s in ss}}
    P = {"ls": {s: old[s]["perr"]["ls"] for s in ss}, "ee": {s: old[s]["perr"]["ee"] for s in ss},
         "hr": {s: new[s]["perr"]["hr"] for s in ss}, "pf": {s: new[s]["perr"]["pf"] for s in ss}}
    # ---- (c) validated-cost selection: free clock (stream time) and charged clock (+ validation water)
    picks, R["val"], P["val"], R["val_charged"], P["val_charged"] = {}, {}, {}, {}, {}
    for s in ss:
        v = new[s]["val"]
        W = len(v["cand"]) * v["flight_s"]
        sel, rr, pp = [], [], []
        for j, r0 in enumerate(R["ls"][s]):
            if j == 0:
                e = "ls"                                       # all cards = prior before any data; no flight
            else:
                c = {e_: v["cost"][e_][j] for e_ in v["cand"]}
                e = min(c, key=lambda e_: (c[e_], v["cand"].index(e_)))
            sel.append(e)
            rr.append(dict(R[e][s][j]))
            pp.append(P[e][s][j])
        picks[s] = sel
        R["val"][s], P["val"][s] = rr, pp
        rc = [dict(r, t=r["t"] + W * j) for j, r in enumerate(rr)]
        R["val_charged"][s], P["val_charged"][s] = rc, pp
    rm = lambda x: np.maximum(np.minimum(np.asarray(x, float), B), 1.0)
    last = lambda rr: [i for i, r in enumerate(rr) if r["t"] <= B + 1e-9][-1]
    per, arr = {}, {}
    for E in R:
        fr = np.array([R[E][s][last(R[E][s])]["lqr"] for s in ss])
        pe = np.array([P[E][s][last(R[E][s])] for s in ss])
        arr[E] = dict(fr=fr, pe=pe)
        d = dict(n=n, final_regret=dict(mean=float(fr.mean()), median=float(np.median(fr)),
                                        ci_mean=boot(lambda ii: fr[ii].mean(), n)),
                 perr900=dict(median=float(np.median(pe)), ci_median=boot(lambda ii: np.median(pe[ii]), n)))
        for e in EPS:
            T = np.array([CT._ttr(R[E][s], e) for s in ss])
            arr[E][e] = T
            rdy = np.isfinite(T).astype(float)
            d[f"eps{e}"] = dict(p_ready=float(rdy.mean()), p_ready_ci=boot(lambda ii: rdy[ii].mean(), n),
                                rmst=float(rm(T).mean()), rmst_ci=boot(lambda ii: rm(T)[ii].mean(), n))
        per[E] = d
    pair = {}
    for a in ("ee", "hr", "pf", "val", "val_charged"):
        xa, xb = arr[a]["fr"], arr["ls"]["fr"]
        Ta, Tb = rm(arr[a][0.1]), rm(arr["ls"][0.1])
        ra, rb = np.isfinite(arr[a][0.1]).astype(float), np.isfinite(arr["ls"][0.1]).astype(float)
        pair[f"{a}-ls"] = dict(
            final_regret_diff_mean=float((xa - xb).mean()), final_regret_diff_ci=boot(lambda ii: (xa[ii] - xb[ii]).mean(), n),
            n_better=int(np.sum(xa < xb)), n_worse=int(np.sum(xa > xb)),
            p_ready_diff=float(ra.mean() - rb.mean()), p_ready_diff_ci=boot(lambda ii: ra[ii].mean() - rb[ii].mean(), n),
            rmst_ratio_ls_over_arm=float(Tb.mean() / Ta.mean()), rmst_ratio_ci=boot(lambda ii: Tb[ii].mean() / Ta[ii].mean(), n),
            perr900_median_diff=float(np.median(arr[a]["pe"]) - np.median(arr["ls"]["pe"])))
    # ---- exploratory: each arm vs ee; validation-cost vs true-regret rank agreement per checkpoint
    from scipy.stats import spearmanr
    vs_ee = {}
    for a in ("hr", "pf", "val", "val_charged"):
        xa, xb = arr[a]["fr"], arr["ee"]["fr"]
        ra, rb = np.isfinite(arr[a][0.1]).astype(float), np.isfinite(arr["ee"][0.1]).astype(float)
        vs_ee[f"{a}-ee"] = dict(final_regret_diff_mean=float((xa - xb).mean()),
                                final_regret_diff_ci=boot(lambda ii: (xa[ii] - xb[ii]).mean(), n),
                                p_ready_diff=float(ra.mean() - rb.mean()),
                                p_ready_diff_ci=boot(lambda ii: ra[ii].mean() - rb[ii].mean(), n))
    rho, top = [], []
    for s in ss:
        v = new[s]["val"]
        for j in range(1, len(R["ls"][s])):
            cst = [v["cost"][e][j] for e in v["cand"]]
            tru = [R[e][s][j]["lqr"] for e in v["cand"]]
            if np.ptp(cst) > 0 and np.ptp(tru) > 0:
                rho.append(spearmanr(cst, tru)[0])
            top.append(int(np.argmin(cst) == np.argmin(tru)))
    rank = dict(spearman_median=float(np.nanmedian(rho)), spearman_mean=float(np.nanmean(rho)), n=len(rho),
                frac_pick_is_true_best=float(np.mean(top)))
    # ---- pre-registered decision rule (arms hr, pf, val_charged; val free clock is secondary)
    def beats(a):
        p = pair[f"{a}-ls"]
        return p["final_regret_diff_ci"][1] < 0 and per[a]["eps0.1"]["p_ready"] > per["ls"]["eps0.1"]["p_ready"]
    def null(a):
        return pair[f"{a}-ls"]["final_regret_diff_ci"][1] >= 0
    arms = ("hr", "pf", "val_charged")
    if any(beats(a) for a in arms):
        verdict = "BEATS_PLATEAU"
    elif all(null(a) for a in arms) and not beats("val"):
        verdict = "NO_GAIN"
    else:
        verdict = "PARTIAL"
    from collections import Counter
    pick_counts = Counter(e for s in ss for e in picks[s][1:])
    pick_final = Counter(picks[s][last(R["val"][s])] for s in ss)
    return dict(seeds=ss, n=n, invariant_failures=inv, reproduction=rep, per=per, paired=pair, vs_ee=vs_ee,
                val_rank_agreement=rank, val_flight_s=float(new[ss[0]]["val"]["flight_s"]) if ss else None,
                val_picks=dict(all_checkpoints=dict(pick_counts), at_900s=dict(pick_final)),
                decision=dict(beats={a: bool(beats(a)) for a in arms + ("val",)},
                              ci_includes_0_or_worse={a: bool(null(a)) for a in arms + ("val",)}, verdict=verdict))


def make_cells(out, seeds):
    cells = [dict(mode="design", design="protocol_ls", seed=s, h=CT.H_FROZEN["protocol_ls"],
                  gamma=TUNED["gamma"], kappa=TUNED["kappa"]) for s in seeds]
    json.dump(cells, open(out, "w"), indent=1)
    return len(cells)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int, required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from ..design.cluster_runner import _threads
    _threads()
    raw = json.load(open(a.cells))
    c = (raw.get("jobs") if isinstance(raw, dict) else raw)[a.job]
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    m = run_design(c, a.out)
    m["wall_s"] = time.time() - t0
    json.dump({k: float(v) for k, v in m.items() if np.isfinite(v)}, open(os.path.join(a.out, "metrics.json"), "w"))
    print(json.dumps(m))


def cli():
    ap = argparse.ArgumentParser()
    s = ap.add_subparsers(dest="cmd", required=True)
    p = s.add_parser("cells"); p.add_argument("--out", required=True)
    p = s.add_parser("dev"); p.add_argument("--seed", type=int, default=1000); p.add_argument("--out", default="/tmp/ctrlest_dev")
    p = s.add_parser("pilot"); p.add_argument("--seed", type=int, default=1000); p.add_argument("--max-steps", type=int, default=4)
    p.add_argument("--out", default="/tmp/ctrlest_pilot")
    p = s.add_parser("analyze"); p.add_argument("--results", required=True); p.add_argument("--corettr", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "cells":
        print(make_cells(a.out, CT.SEEDS))
    elif a.cmd == "dev":
        dev(a.seed, a.out)
    elif a.cmd == "analyze":
        o = analyze(a.results, a.corettr)
        json.dump(CT._jsonable(o), open(a.out, "w"), indent=1)
        print(json.dumps(o["decision"], indent=1), o["invariant_failures"][:5], o["reproduction"])
    else:
        t0 = time.time()
        print(run_design(dict(design="protocol_ls", seed=a.seed, gamma=1.0, kappa=2.0), a.out, max_steps=a.max_steps),
              time.time() - t0)


if __name__ == "__main__":
    if "--job" in sys.argv:
        main()
    else:
        cli()
