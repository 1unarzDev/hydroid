"""SOL-VGR2 (SOLUTIONS.md S1b, D0089): validation-gated card retention with a SPARSE validation schedule, so that the
design data reaches the post-bollard checkpoints at matched total water.

Data: the same per-seed cluster artifacts as SOL-VGR (runner hydroid_research.est.sol_vgr: LS stream, true regret raw / projected
M*, validation flights of EVERY checkpoint card). A sparse schedule only uses a subset of those flights, so it is
applied offline; DEV reuses hydroid-solvgr-dev-1 (seeds 800-819), CONFIRM runs the same runner on seeds 940-979.

Schedule rule (online; designer-side information only): validate checkpoint k iff
  scheduled(k)  (menu SCHEDS below, chosen on DEV)   or   forced(k): k is the stream's last checkpoint, or the next
  checkpoint could no longer be validated within the budget: t_design(k+1) + (n_val_before_k + 1) * round_s > B
  (protocol_ls is a fixed, non-adaptive primitive sequence, so the next primitive and its time are known to the
  designer; the reset time is taken from the run: a one-primitive lookahead, declared).
A checkpoint k is reached iff t_design(k) + n_val_before_k * round_s <= B; if validated, it also needs
t_design(k) + (n_val_before_k + 1) * round_s <= B (otherwise it is not validated and the run ends at k).
Deployment: VGR = the best-validating card so far; before the first validation, the latest card (C4B convention).
(ii) = the latest card on the same clock; (iii) oracle = the truly best card among the checkpoints reached so far.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from . import sol_vgr as S
from . import core_ttr as CT

B = 900.0
VSET = "L1"                       # frozen from SOL-VGR DEV (step prefix 0.33, 2 realisations, 34.8 s / round)


def _bp(run):
    return [("bollard" in (p or "")) for p in run["prims"]]


def sched_fn(name):
    if name.startswith("every"):
        m = int(name[5:])
        return lambda run, k: k % m == 0
    if name == "post_bp":         # first checkpoint after each bollard pull
        return lambda run, k: k >= 2 and _bp(run)[k - 1] and not _bp(run)[k]
    if name == "pre_bp":          # last checkpoint before each later bollard pull
        return lambda run, k: k + 1 < len(run["prims"]) and _bp(run)[k + 1] and not _bp(run)[k]
    raise ValueError(name)


SCHEDS = ("every2", "every3", "every4", "post_bp", "pre_bp")


def policy(run, vs, scheme, sched):
    V, sec = S.vset_scores(run, vs, scheme)
    ts = np.asarray(run["ts"], float)
    n = len(ts)
    f = sched_fn(sched)
    tl = [dict(k=0, t=0.0, ret=0, latest=0, val=False)]
    ret, nval = None, 0
    for k in range(1, n):
        t = ts[k] + nval * sec
        if t > B + 1e-9:
            break
        last = k == n - 1
        forced = last or ts[k + 1] + (nval + 1) * sec > B + 1e-9
        do = (f(run, k) or forced) and t + sec <= B + 1e-9
        if do:
            nval += 1
            t = t + sec
            if ret is None or V[k].mean() < V[ret].mean():
                ret = k
        tl.append(dict(k=k, t=float(t), ret=(ret if ret is not None else k), latest=k, val=bool(do)))
        if forced and not do:
            break
    return dict(tl=tl, sec=sec, n_val=nval, k_end=tl[-1]["k"], t_end=tl[-1]["t"], stop=None)


def all_arms(run, vs, scheme, sched):
    P = policy(run, vs, scheme, sched)
    out = {}
    for ref in ("raw", "proj"):
        out[ref] = dict(ls_full=S.series(run, ref, "ls_full", None), ls_same_design=S.series(run, ref, "latest", P),
                        vgr=S.series(run, ref, "vgr", P), oracle=S.series(run, ref, "oracle", P))
    return out, dict(n_val=P["n_val"], k_end=P["k_end"], t_end=P["t_end"], design_t_end=float(run["ts"][P["k_end"]]),
                     ret_ne_latest=bool(P["tl"][-1]["ret"] != P["tl"][-1]["latest"]))


def summarize(runs, vs, scheme, sched, nboot=10000, seed=20261202):
    ss = sorted(runs)
    n = len(ss)
    per = {s: all_arms(runs[s], vs, scheme, sched) for s in ss}
    idx = np.random.default_rng(seed).integers(0, n, (nboot, n))
    ci = lambda x: [float(np.percentile(x[idx].mean(1), 2.5)), float(np.percentile(x[idx].mean(1), 97.5))]
    arms = ("ls_full", "ls_same_design", "vgr", "oracle")
    res = {}
    for ref in ("raw", "proj"):
        R_, A = {}, {}
        for a in arms:
            fin = np.array([per[s][0][ref][a][-1][1] for s in ss])
            d = dict(final_mean=float(fin.mean()), final_ci=ci(fin), final_median=float(np.median(fin)))
            A[a] = dict(fin=fin)
            for e in S.EPS:
                m = [S.arm_metrics(per[s][0][ref][a], e) for s in ss]
                rdy = np.array([x["ready"] for x in m], float)
                rm = np.array([x["rmst"] for x in m])
                A[a][e] = dict(rdy=rdy, rm=rm)
                d[f"eps{e}"] = dict(p_ready=float(rdy.mean()), p_ready_ci=ci(rdy), rmst=float(rm.mean()), rmst_ci=ci(rm),
                                    n_crossed=int(sum(x["crossed"] for x in m)), n_drift=int(sum(x["drift"] for x in m)))
            R_[a] = d
        pair = {}
        for a, b in (("vgr", "ls_full"), ("vgr", "ls_same_design"), ("oracle", "vgr"), ("ls_same_design", "ls_full")):
            dx = A[a]["fin"] - A[b]["fin"]
            p = dict(final_diff_mean=float(dx.mean()), final_diff_ci=ci(dx), n_better=int((dx < 0).sum()),
                     n_worse=int((dx > 0).sum()))
            for e in S.EPS:
                dr = A[a][e]["rdy"] - A[b][e]["rdy"]
                ra, rb = A[a][e]["rm"], A[b][e]["rm"]
                rat = rb[idx].mean(1) / ra[idx].mean(1)
                p[f"eps{e}"] = dict(p_ready_diff=float(dr.mean()), p_ready_diff_ci=ci(dr),
                                    rmst_ratio_b_over_a=float(rb.mean() / ra.mean()),
                                    rmst_ratio_ci=[float(np.percentile(rat, 2.5)), float(np.percentile(rat, 97.5))])
            pair[f"{a}-{b}"] = p
        res[ref] = dict(arms=R_, paired=pair)
    st = [per[s][1] for s in ss]
    res["schedule"] = dict(n_val_mean=float(np.mean([x["n_val"] for x in st])), k_end=[x["k_end"] for x in st],
                           design_t_end_mean=float(np.mean([x["design_t_end"] for x in st])),
                           water_end_mean=float(np.mean([x["t_end"] for x in st])),
                           ret_ne_latest=int(sum(x["ret_ne_latest"] for x in st)))
    res["seeds"], res["n"] = ss, n
    return res


def dev_select(runs):
    """Schedule with the lowest mean final raw regret of VGR (scheme fresh, L1); ties within 0.002 -> fewer mean
    validations, then menu order."""
    rows = {}
    for sc in SCHEDS:
        r = summarize(runs, S.VSETS[VSET], "fresh", sc, nboot=200)
        rows[sc] = dict(vgr=r["raw"]["arms"]["vgr"]["final_mean"], ii=r["raw"]["arms"]["ls_same_design"]["final_mean"],
                        i=r["raw"]["arms"]["ls_full"]["final_mean"], n_val=r["schedule"]["n_val_mean"],
                        design_t_end=r["schedule"]["design_t_end_mean"])
    best = min(v["vgr"] for v in rows.values())
    sel = min((sc for sc in SCHEDS if rows[sc]["vgr"] <= best + 0.002), key=lambda sc: (rows[sc]["n_val"], SCHEDS.index(sc)))
    return dict(rows=rows, selected=sel)


def decide(res):
    pr = res["raw"]["paired"]
    a = pr["vgr-ls_same_design"]["final_diff_ci"][1] < 0
    b = pr["vgr-ls_full"]["final_diff_ci"][1] < 0
    v = "SUPPORTED" if a and b else ("PARTIAL" if a or b else
                                     ("WORSE" if pr["vgr-ls_same_design"]["final_diff_ci"][0] > 0 else "NO_GAIN"))
    return dict(vs_ii_raw=bool(a), vs_i_raw=bool(b),
                vs_ii_proj=bool(res["proj"]["paired"]["vgr-ls_same_design"]["final_diff_ci"][1] < 0),
                vs_i_proj=bool(res["proj"]["paired"]["vgr-ls_full"]["final_diff_ci"][1] < 0), verdict_S1b=v)


def analyze(raw, plan_path, phase, out):
    plan = json.load(open(plan_path))
    seeds = list(range(*plan["seeds"][phase]))
    runs = S.load_raw(raw, set(seeds))
    diag = dict(seeds_expected=len(seeds), seeds_found=len(runs), missing=sorted(set(seeds) - set(runs)),
                nonfinite_regret_runs=int(sum(not np.all(np.isfinite(r["regret_raw"])) for r in runs.values())),
                failed_val_flights=int(sum(int(np.sum(v)) for r in runs.values() for k, v in r["val"].items()
                                           if k.startswith("bad"))))
    o = dict(phase=phase, diagnostics=diag)
    if phase == "dev":
        o["selection"] = dev_select(runs)
        sc = o["selection"]["selected"]
    else:
        sc = plan["frozen"]["schedule"]
    res = summarize(runs, S.VSETS[VSET], "fresh", sc)
    o["config"] = dict(schedule=sc, vset=VSET, scheme="fresh")
    o["primary"] = res
    o["secondary_fixed_realisations"] = summarize(runs, S.VSETS[VSET], "fixed", sc)
    if phase == "dev":
        g = res["raw"]["paired"]["vgr-ls_same_design"]["final_diff_mean"] < 0
        o["kill_rule"] = dict(gain_over_ii=bool(g), proceed=bool(g))
    else:
        o["decision"] = decide(res)
    json.dump(CT._jsonable(o), open(out, "w"), indent=1)
    return o


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--plan", required=True)
    ap.add_argument("--phase", choices=["dev", "confirm"], required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    o = analyze(a.raw, a.plan, a.phase, a.out)
    print(json.dumps(o.get("kill_rule") or o.get("decision")), o["config"], o["diagnostics"])
