"""SOL-VGR (SOLUTIONS.md S1 + S5): validation-gated card retention with relative plateau stopping.

Per seed (cluster cell): the CORE-TTR protocol_ls design stream (same loop as est.ctrl_est.run_design, plain LS only,
Case P, SANITIZE = "prior"), the TRUE LQR regret of the LS card at every checkpoint against the raw M* and the projected
M* (sanitize(card, M*), REFSCORE-ALL reference (a)), and in-pool closed-loop validation flights of every checkpoint's
LS card (stop.validate.Validator: frozen LQR recipe, pool truth T_exec, measured-state stage cost) on tasks step and
eight, N_REP realisations, under two realisation schemes:
  fresh  default_rng([VAL_SEED, seed, k, r])     new disturbance + sensor noise per checkpoint (primary; what water gives)
  fixed  default_rng([VAL_SEED, seed, FIX_K, r]) the same realisations at every checkpoint (common random numbers;
                                                 sim idealisation, secondary)
Validation data are never fed to the estimator; the design stream is the 900-s stream and VGR uses its prefix (the
design is not re-planned for the water that validation consumes; declared).

The offline policies (VGR, VGR+S5 stop, baselines) and statistics are in ``analyze`` / ``policy``.

  python -m hydroid_research.est.sol_vgr pilot --seed 800 --max-steps 3
  python -m hydroid_research.est.sol_vgr cells --seeds 800-819 --out /tmp/solvgr/dev_cells.json
  python -m hydroid_research.est.sol_vgr analyze --raw DIR --plan docs/experiments/SOL-VGR/analysis_plan.json --phase dev|confirm --out F
  cluster runner: main(["--job", J, "--cells", C, "--out", D])
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np

from . import core_ttr as CT

SUITE = ("step", "eight")
N_REP = 3
FIX_K = 88_888
B = 900.0
OVERHEAD_S = 10.0         # C4B: per validation segment (reposition, run-up, settle), charged as water
DT = 0.1
# pre-declared validation-set menu, ordered by water per round (tuned on DEV only): {task: prefix fraction}, n_rep
VSETS = {
    "L1": dict(tasks={"step": 0.33}, n_rep=2),
    "L2": dict(tasks={"step": 0.33}, n_rep=3),
    "L3": dict(tasks={"step": 0.33, "eight": 0.2}, n_rep=2),
    "L4": dict(tasks={"step": 0.33, "eight": 0.33}, n_rep=2),
}
DELTAS = (0.0, 0.02, 0.05, 0.10)
KS = (1, 2, 3, 4)
BOOT_Q = 0.20             # improvement counts iff the bootstrap 20th percentile of the relative improvement > delta
BOOT_N = 200
EPS = (0.1, 0.2)


# ============================================================================= cluster cell
def run_seed(seed, out, max_steps=None):
    from ..design import run as R, baselines as BL, model as M
    from ..design import primitives as PR, info as I
    from .design_adapter import CorePosterior, patched_design
    from ..stop import validate as VA
    t00 = time.time()
    cell = R.Cell("rov", CT.ARENA, int(seed), source="gen", truth="F1b")
    cell.suite = list(SUITE)
    card, lib = cell.card, cell.lib
    name = "protocol_ls"
    arm = BL.make_arm(name, cell.truth, card, CT.H_FROZEN[name])
    post = CorePosterior(card, "ls")
    lat = R.L_DEC if arm.adaptive else 0.0
    arm_seed = [cell.seed, R.FAM_ID["rov"], R.ARENA_ID[CT.ARENA],
                R.ARM_ID.get(arm.name, __import__("zlib").crc32(arm.name.encode()) % 100000)]
    ctx = dict(card=card, lib=lib, post=post, v_anchor=cell.truth, budget=R.BUDGET, prior_pred=cell.prior_pred[lat],
               latency=lat, arm_seed=arm_seed + [2], w_params=cell.w_params, cell=cell)
    rng = np.random.default_rng(arm_seed + [1])
    ctx["rng"] = rng
    with patched_design():
        arm.prepare(ctx)
        t, k = 0.0, 0
        phis, ts, prims = [post.mean()], [0.0], [""]
        while True:
            i = arm.choose(ctx, R.BUDGET - t)
            if i is None or (max_steps is not None and k >= max_steps):
                break
            k += 1
            pr = lib.prims[i]
            if pr.bollard:
                idx = I.kr_index(card)
                vals = [cell.truth.params["kr"][card.free_names[j][1]] * (1 + PR.BOLLARD_SD * rng.normal()) for j in idx]
                post.add_direct(idx, vals, [PR.BOLLARD_SD * abs(vv) for vv in vals])
                used = I.bollard_cost(card)
            else:
                st = pr.extra.get("start", np.zeros(2))
                ex = cell.T_exec.execute(pr.cmds, pr.psi0, rng, start_sd=PR.START_SD, start=st)
                R.arm_credit(ctx, pr.cmds, ex)
                xs = ex["xs"]
                spd = float(np.hypot(xs[-1, 3], xs[-1, 4]))
                used = (PR.setup_time(pr, card.v.speeds) + pr.duration +
                        PR.reset_time(card, xs[-1, :2], xs[-1, 2], spd, lib.a_brake, card.v.speeds))
            t += lat + used
            ts.append(t); prims.append(pr.label); phis.append(post.mean())
    n = len(ts)
    t1 = time.time()
    reg = R.regret_q1(cell, phis, tasks=SUITE, recipes=("lqr",))
    ev = [v for kk, v in cell._reval.items()][0]
    p_san = M.sanitize(card, cell.p_rich)
    Jst = {tk: float(ev.J_star["lqr"][tk]) for tk in SUITE}
    Jsan = {tk: float(ev._J([p_san], "lqr", tk)[0]) for tk in SUITE}
    rel = np.array([np.asarray(reg[f"lqr@{tk}"], float) for tk in SUITE])          # (2, n) signed, capped
    relp = []
    for q, tk in enumerate(SUITE):
        Ja = Jst[tk] * (1.0 + rel[q])
        rp = np.clip(Ja / Jsan[tk] - 1.0, -1e3, 1e3)
        rp = np.where(np.abs(rel[q]) >= 1e3 - 1e-9, rel[q], rp)                     # capped entries stay capped
        relp.append(rp)
    relp = np.array(relp)
    w_reg = time.time() - t1
    perr = [float(np.sqrt(np.mean(((np.asarray(p) - cell.phi_star) / card.sd0) ** 2))) for p in phis]
    # ---- validation flights of every checkpoint card k >= 1 (fresh + fixed realisations)
    t2 = time.time()
    V = VA.Validator(cell, tasks=SUITE)
    plist, seeds = [], []
    for j in range(1, n):
        pm = R.model_params(cell, phis[j])
        plist += [pm, pm]
        seeds += [[[VA.VAL_SEED, int(seed), j, r] for r in range(N_REP)],
                  [[VA.VAL_SEED, int(seed), FIX_K, r] for r in range(N_REP)]]
    arrs = {}
    if plist:
        fl = V.fly(plist, seeds)
        for tk, (stg, bad) in fl.items():
            arrs[f"fresh_{tk}"] = stg[0::2].astype(np.float32)          # (n-1, N_REP, T)
            arrs[f"fixed_{tk}"] = stg[1::2].astype(np.float32)
            arrs[f"badfresh_{tk}"] = bad[0::2]
            arrs[f"badfixed_{tk}"] = bad[1::2]
    w_val = time.time() - t2
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, f"val_s{seed}.npz"), **arrs)
    res = dict(experiment="SOL-VGR", seed=int(seed), design=name, truth="F1b", arena=CT.ARENA, suite=list(SUITE),
               ts=ts, prims=prims, regret_raw=np.asarray(reg["lqr"], float).tolist(),
               regret_raw_signed=np.asarray(reg["lqr_signed"], float).tolist(),
               rel_task_raw={tk: rel[q].tolist() for q, tk in enumerate(SUITE)},
               regret_proj=np.mean(np.maximum(relp, 0.0), 0).tolist(),
               rel_task_proj={tk: relp[q].tolist() for q, tk in enumerate(SUITE)},
               J_star=Jst, J_san=Jsan, perr=perr, phis=[np.asarray(p).tolist() for p in phis],
               n_rep=N_REP, fix_k=FIX_K, val_seed=VA.VAL_SEED, wall_regret_s=w_reg, wall_val_s=w_val,
               wall_s=time.time() - t00)
    json.dump(CT._jsonable(res), open(os.path.join(out, f"run_s{seed}.json"), "w"))
    return dict(n_steps=float(n - 1), final_raw=float(res["regret_raw"][-1]), final_proj=float(res["regret_proj"][-1]),
                wall_val_s=w_val, wall_reg_s=w_reg)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int, required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from ..design.cluster_runner import _threads
    _threads()
    c = json.load(open(a.cells))[a.job]
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    m = run_seed(int(c["seed"]), a.out)
    m["wall_s"] = time.time() - t0
    json.dump({k: float(v) for k, v in m.items() if np.isfinite(v)}, open(os.path.join(a.out, "metrics.json"), "w"))
    print(json.dumps(m))


# ============================================================================= offline policies
def load_raw(raw, seeds=None):
    runs = {}
    for f in glob.glob(os.path.join(raw, "**", "run_s*.json"), recursive=True):
        d = json.load(open(f))
        s = d["seed"]
        if seeds is not None and s not in seeds:
            continue
        z = np.load(os.path.join(os.path.dirname(f), f"val_s{s}.npz"))
        d["val"] = {k: z[k] for k in z.files}
        runs[s] = d
    return runs


def vset_scores(run, vs, scheme):
    """(n, R) per-realisation validated cost of the card at checkpoint k (row 0 = prior, NaN: not flown) and the water
    seconds of one validation round. Cost = mean over the set's tasks of the mean measured stage cost over the prefix
    (C4B definition)."""
    R_ = vs["n_rep"]
    n = len(run["ts"])
    V = np.zeros((n - 1, R_))
    sec = 0.0
    for tk, fr in vs["tasks"].items():
        st = run["val"][f"{scheme}_{tk}"][:, :R_]
        m = int(math.ceil(fr * st.shape[-1]))
        V = V + st[..., :m].mean(-1)
        sec += R_ * (m * DT + OVERHEAD_S)
    V = V / len(vs["tasks"])
    return np.vstack([np.full((1, R_), np.nan), V]), sec


def _improve_q(a, b, paired, rng):
    """BOOT_Q quantile of the bootstrap relative improvement (mean(a) - mean(b)) / mean(a): a = retained, b = candidate
    realisation costs."""
    R_ = len(a)
    ia = rng.integers(0, R_, (BOOT_N, R_))
    ib = ia if paired else rng.integers(0, R_, (BOOT_N, R_))
    ma, mb = a[ia].mean(1), b[ib].mean(1)
    return float(np.quantile((ma - mb) / ma, BOOT_Q))


def policy(run, vs, scheme, delta=None, k_stop=None, budget=B):
    """VGR on one run. Returns per-checkpoint timeline on the total-water clock with the retained (VGR), latest
    (baseline ii) and oracle (iii, per reference) cards, plus the S5 stop if delta / k_stop are given."""
    V, sec = vset_scores(run, vs, scheme)
    ts = np.asarray(run["ts"], float)
    n = len(ts)
    rng = np.random.default_rng([int(run["seed"]), 4242])
    ks = [j for j in range(1, n) if ts[j] + j * sec <= budget + 1e-9]
    tl = [dict(k=0, t=0.0, ret=0, latest=0)]
    ret, cnt, stop = None, 0, None
    for j in ks:
        vm = V[j].mean()
        if ret is None:
            ret, cnt = j, 0
        elif vm < V[ret].mean():
            q = _improve_q(V[ret], V[j], scheme == "fixed", rng)
            cnt = 0 if q > delta_or0(delta) else cnt + 1
            ret = j
        else:
            cnt += 1
        tl.append(dict(k=j, t=float(ts[j] + j * sec), ret=ret, latest=j, cnt=cnt))
        if k_stop is not None and stop is None and cnt >= k_stop:
            stop = len(tl) - 1
            break
    return dict(tl=tl, sec=sec, stop=stop, k_end=tl[-1]["k"], t_end=tl[-1]["t"])


def delta_or0(d):
    return 0.0 if d is None else d


def series(run, ref, kind, P):
    """[(t, regret)] for an arm: kind in ls_full (i), latest (ii), vgr, oracle (iii); P = policy output."""
    r = np.asarray(run[f"regret_{ref}"], float)
    if kind == "ls_full":
        ts = np.asarray(run["ts"], float)
        return [(float(ts[j]), float(r[j])) for j in range(len(ts)) if ts[j] <= B + 1e-9]
    out, best = [], None
    for e in P["tl"]:
        if kind == "vgr":
            out.append((e["t"], float(r[e["ret"]])))
        elif kind == "latest":
            out.append((e["t"], float(r[e["latest"]])))
        elif kind == "oracle":
            if e["k"] == 0:
                out.append((0.0, float(r[0])))
            else:
                best = e["k"] if best is None or r[e["k"]] < r[best] else best
                out.append((e["t"], float(r[best])))
    return out


def arm_metrics(sr, eps):
    ttr = next((max(t, 1.0) for t, x in sr if x <= eps), np.inf)
    fin = sr[-1][1]
    crossed = np.isfinite(ttr)
    drift = False
    if crossed:
        i0 = next(i for i, (t, x) in enumerate(sr) if x <= eps)
        hi = [x > 1.5 * eps for _, x in sr[i0:]]
        drift = any(hi[i] and hi[i + 1] for i in range(len(hi) - 1))
    return dict(ttr=ttr, rmst=min(ttr, B), ready=bool(fin <= eps), final=fin, crossed=bool(crossed), drift=bool(drift))


def all_arms(run, vs, scheme, delta, k_stop):
    Pf = policy(run, vs, scheme)                    # VGR to the end of the water budget
    Ps = policy(run, vs, scheme, delta, k_stop)     # VGR + S5 stop
    out = {}
    for ref in ("raw", "proj"):
        sr = dict(ls_full=series(run, ref, "ls_full", None), ls_same_design=series(run, ref, "latest", Pf),
                  vgr=series(run, ref, "vgr", Pf), oracle=series(run, ref, "oracle", Pf),
                  vgr_s5=series(run, ref, "vgr", Ps))
        out[ref] = sr
    stop = dict(stopped=Ps["stop"] is not None, t_stop=Ps["t_end"], k_stop=Ps["k_end"], k_end_full=Pf["k_end"],
                t_end_full=Pf["t_end"], design_t_end=float(run["ts"][Pf["k_end"]]), sec_round=Pf["sec"])
    return out, stop


def summarize(runs, vs, scheme, delta, k_stop, nboot=10000, seed=20261202):
    ss = sorted(runs)
    n = len(ss)
    per_seed = {s: all_arms(runs[s], vs, scheme, delta, k_stop) for s in ss}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (nboot, n))
    ci = lambda x: [float(np.percentile(x[idx].mean(1), 2.5)), float(np.percentile(x[idx].mean(1), 97.5))]
    arms = ("ls_full", "ls_same_design", "vgr", "oracle", "vgr_s5")
    res = {}
    for ref in ("raw", "proj"):
        R_ = {}
        A = {}
        for a in arms:
            fin = np.array([per_seed[s][0][ref][a][-1][1] for s in ss])
            d = dict(final_mean=float(fin.mean()), final_ci=ci(fin), final_median=float(np.median(fin)))
            A[a] = dict(fin=fin)
            for e in EPS:
                m = [arm_metrics(per_seed[s][0][ref][a], e) for s in ss]
                rdy = np.array([x["ready"] for x in m], float)
                rm = np.array([x["rmst"] for x in m])
                nc, nd = sum(x["crossed"] for x in m), sum(x["drift"] for x in m)
                A[a][e] = dict(rdy=rdy, rm=rm)
                d[f"eps{e}"] = dict(p_ready=float(rdy.mean()), p_ready_ci=ci(rdy), rmst=float(rm.mean()), rmst_ci=ci(rm),
                                    n_crossed=int(nc), n_drift=int(nd))
            R_[a] = d
        pair = {}
        for a, b in (("vgr", "ls_full"), ("vgr", "ls_same_design"), ("vgr_s5", "ls_full"), ("vgr_s5", "vgr"),
                     ("oracle", "vgr"), ("oracle", "ls_full")):
            dx = A[a]["fin"] - A[b]["fin"]
            p = dict(final_diff_mean=float(dx.mean()), final_diff_ci=ci(dx), n_better=int((dx < 0).sum()),
                     n_worse=int((dx > 0).sum()))
            for e in EPS:
                dr = A[a][e]["rdy"] - A[b][e]["rdy"]
                ra, rb = A[a][e]["rm"], A[b][e]["rm"]
                rat = rb[idx].mean(1) / ra[idx].mean(1)
                p[f"eps{e}"] = dict(p_ready_diff=float(dr.mean()), p_ready_diff_ci=ci(dr),
                                    rmst_ratio_b_over_a=float(rb.mean() / ra.mean()),
                                    rmst_ratio_ci=[float(np.percentile(rat, 2.5)), float(np.percentile(rat, 97.5))])
            pair[f"{a}-{b}"] = p
        res[ref] = dict(arms=R_, paired=pair)
    st = [per_seed[s][1] for s in ss]
    tstop = np.array([x["t_stop"] for x in st])
    rs = {ref: np.array([per_seed[s][0][ref]["vgr_s5"][-1][1] - per_seed[s][0][ref]["vgr"][-1][1] for s in ss])
          for ref in ("raw", "proj")}
    res["stop"] = dict(n_stopped=int(sum(x["stopped"] for x in st)), t_stop_mean=float(tstop.mean()), t_stop_ci=ci(tstop),
                       t_stop_median=float(np.median(tstop)),
                       water_saved_mean=float(B - tstop.mean()),
                       regret_at_stop_minus_full={ref: dict(mean=float(v.mean()), ci=ci(v)) for ref, v in rs.items()},
                       sec_round=float(st[0]["sec_round"]),
                       k_end_full=[int(x["k_end_full"]) for x in st], design_t_end_mean=float(np.mean([x["design_t_end"] for x in st])),
                       t_stop_per_seed=tstop.tolist())
    # ---- regret-at-stop vs oracle (regret of the retained card at stop minus best true card seen so far)
    res["seeds"] = ss
    res["n"] = n
    return res, per_seed


# ============================================================================= DEV tuning and analysis
def dev_tune(runs):
    """Stage 1: validation-set length L (menu VSETS), primary scheme 'fresh': lowest mean final deployed raw regret of
    VGR at the full water budget (tie within 0.002 -> the shorter set). Stage 2 at that L: (delta, k) minimising mean
    stop water subject to mean(regret_stop - regret_VGRfull) <= 0.01 (raw) and P(ready eps 0.2, raw) at stop >= the
    full-budget value - 0.05; ties -> larger k, then smaller delta. None feasible -> delta 0, k 4."""
    rows = {}
    for L, vs in VSETS.items():
        r, _ = summarize(runs, vs, "fresh", 0.0, 4, nboot=200)
        rows[L] = dict(vgr_final_raw=r["raw"]["arms"]["vgr"]["final_mean"],
                       ls_full_final_raw=r["raw"]["arms"]["ls_full"]["final_mean"],
                       vgr_ready02_raw=r["raw"]["arms"]["vgr"]["eps0.2"]["p_ready"],
                       ls_full_ready02_raw=r["raw"]["arms"]["ls_full"]["eps0.2"]["p_ready"],
                       vgr_final_proj=r["proj"]["arms"]["vgr"]["final_mean"], sec_round=r["stop"]["sec_round"])
    order = list(VSETS)
    best = min(rows[L]["vgr_final_raw"] for L in order)
    Lsel = next(L for L in order if rows[L]["vgr_final_raw"] <= best + 0.002)
    grid = []
    for d in DELTAS:
        for k in KS:
            r, _ = summarize(runs, VSETS[Lsel], "fresh", d, k, nboot=200)
            g = dict(delta=d, k=k, t_stop_mean=r["stop"]["t_stop_mean"],
                     dreg=r["stop"]["regret_at_stop_minus_full"]["raw"]["mean"],
                     ready02_stop=r["raw"]["arms"]["vgr_s5"]["eps0.2"]["p_ready"],
                     ready02_full=r["raw"]["arms"]["vgr"]["eps0.2"]["p_ready"])
            g["feasible"] = bool(g["dreg"] <= 0.01 and g["ready02_stop"] >= g["ready02_full"] - 0.05)
            grid.append(g)
    feas = [g for g in grid if g["feasible"]]
    if feas:
        sel = min(feas, key=lambda g: (round(g["t_stop_mean"], 6), -g["k"], g["delta"]))
    else:
        sel = dict(delta=0.0, k=4)
    return dict(L_rows=rows, L_selected=Lsel, s5_grid=grid, s5_selected=dict(delta=sel["delta"], k=sel["k"]))


def analyze(raw, plan_path, phase, out):
    plan = json.load(open(plan_path))
    seeds = list(range(*plan["seeds"][phase]))
    runs = load_raw(raw, set(seeds))
    diag = dict(seeds_expected=len(seeds), seeds_found=len(runs), missing=sorted(set(seeds) - set(runs)))
    nonfin = sum(int(not np.all(np.isfinite(r["regret_raw"]))) for r in runs.values())
    badv = {s: int(sum(int(np.sum(v)) for k, v in r["val"].items() if k.startswith("bad"))) for s, r in runs.items()}
    diag.update(nonfinite_regret_runs=nonfin, failed_val_flights=int(sum(badv.values())),
                capped_regret_entries=int(sum(np.sum(np.asarray(r["regret_raw"]) >= 1e3 - 1e-6) for r in runs.values())))
    out_d = dict(phase=phase, diagnostics=diag)
    if phase == "dev":
        tun = dev_tune(runs)
        L, d, k = tun["L_selected"], tun["s5_selected"]["delta"], tun["s5_selected"]["k"]
        out_d["tuning"] = tun
    else:
        L, d, k = plan["frozen"]["L"], plan["frozen"]["delta"], plan["frozen"]["k"]
    res, per_seed = summarize(runs, VSETS[L], "fresh", d, k)
    out_d["config"] = dict(L=L, vset=VSETS[L], delta=d, k=k, scheme="fresh")
    out_d["primary"] = res
    sec, _ = summarize(runs, VSETS[L], "fixed", d, k)
    out_d["secondary_fixed_realisations"] = sec
    # validation-cost vs true-regret rank agreement (per seed, over the VGR-reachable checkpoints)
    from scipy.stats import spearmanr
    rho, pick = [], []
    for s, r in runs.items():
        V, _ = vset_scores(r, VSETS[L], "fresh")
        ks = [e["k"] for e in policy(r, VSETS[L], "fresh")["tl"] if e["k"] > 0]
        if len(ks) > 2:
            rho.append(spearmanr(V[ks].mean(1), np.asarray(r["regret_raw"])[ks])[0])
    out_d["rank_agreement"] = dict(spearman_median=float(np.nanmedian(rho)) if rho else None, n=len(rho))
    # kill rule (DEV) / decision (CONFIRM)
    p = res["raw"]["paired"]["vgr-ls_full"]
    gain = p["final_diff_mean"] < 0 or p["eps0.2"]["p_ready_diff"] > 0
    if phase == "dev":
        out_d["kill_rule"] = dict(gain_over_i=bool(gain), proceed=bool(gain))
    else:
        out_d["decision"] = decide(res)
    json.dump(CT._jsonable(out_d), open(out, "w"), indent=1)
    return out_d


def decide(res):
    pr, pj = res["raw"]["paired"], res["proj"]["paired"]
    s = res["stop"]
    vgr_i = pr["vgr-ls_full"]["final_diff_ci"][1] < 0
    vgr_i_proj = pj["vgr-ls_full"]["final_diff_ci"][1] < 0
    ret = pr["vgr-ls_same_design"]["final_diff_ci"][1] < 0
    s5 = s["t_stop_mean"] <= 0.8 * B and s["regret_at_stop_minus_full"]["raw"]["ci"][1] <= 0.02
    if vgr_i and vgr_i_proj:
        v = "SUPPORTED"
    elif vgr_i or vgr_i_proj:
        v = "PARTIAL"
    elif pr["vgr-ls_full"]["final_diff_ci"][0] > 0:
        v = "WORSE"
    else:
        v = "NO_GAIN"
    return dict(S1_vs_i_raw=bool(vgr_i), S1_vs_i_proj=bool(vgr_i_proj), retention_effect_vs_ii=bool(ret),
                S5_useful=bool(s5), verdict_S1=v)


def cli():
    ap = argparse.ArgumentParser()
    s = ap.add_subparsers(dest="cmd", required=True)
    p = s.add_parser("pilot"); p.add_argument("--seed", type=int, default=800); p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--out", default="/tmp/solvgr_pilot")
    p = s.add_parser("cells"); p.add_argument("--seeds", required=True); p.add_argument("--out", required=True)
    p = s.add_parser("analyze"); p.add_argument("--raw", required=True); p.add_argument("--plan", required=True)
    p.add_argument("--phase", choices=["dev", "confirm"], required=True); p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "pilot":
        t0 = time.time()
        print(run_seed(a.seed, a.out, a.max_steps), time.time() - t0)
    elif a.cmd == "cells":
        lo, hi = map(int, a.seeds.split("-"))
        cells = [dict(mode="solvgr", seed=s, est=600) for s in range(lo, hi + 1)]
        json.dump(cells, open(a.out, "w"), indent=1)
        print(len(cells))
    else:
        o = analyze(a.raw, a.plan, a.phase, a.out)
        print(json.dumps(o.get("kill_rule") or o.get("decision"), indent=1), o["config"], o["diagnostics"])


if __name__ == "__main__":
    if "--job" in sys.argv:
        main()
    else:
        cli()
