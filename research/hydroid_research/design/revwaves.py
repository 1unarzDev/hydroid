"""REV-WAVES (D0063): R1 BUDGET-EXT (F1b seeds 500-519, T3 step seeds 440-459, u*v STRUCT-SEL) + R2 SAN-ABL.

Pre-registered plan: docs/experiments/REV-WAVES/analysis_plan_rev.json (frozen before any run).

  python -m hydroid_research.design.revwaves cells-a  --out /tmp/revw/cells_a.json      # cluster_runner report cells (R1a/b, R2)
  python -m hydroid_research.design.revwaves cells-c  --out /tmp/revw/cells_c.json      # structsel cells (R1c)
  python -m hydroid_research.design.revwaves submit-a|submit-c --cells C --campaign NAME [--go]
  python -m hydroid_research.design.revwaves collect-a --res RESULTS_DIR [RESULTS_DIR ...]  # -> runs_a.json
  python -m hydroid_research.design.revwaves analyze                                     # -> analysis_rev.json
Runners are the existing ones (hydroid_research.design.cluster_runner, hydroid_research.design.structsel); no algorithm changes.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os

import numpy as np

HYD = os.path.expanduser("~/hydroid")
EXP = os.path.join(HYD, "docs", "experiments", "REV-WAVES")
F1B_SEEDS = list(range(500, 520))
T3_SEEDS = list(range(440, 460))
R2_SEEDS = list(range(20))
ARENA = "pool18x12"
H = {"protocol_ls": {"amp_scale": 0.6, "t_on": 3.0, "rotations": True},
     "c2": {"lag_rel": 0.0, "lookahead": 0},
     "c2b": {"horizon": 8, "eps_plan": 0.1, "kappa": 4.0},
     "ceiling_ttr": None}
BUDGET_LONG = 3600.0
CEIL_BUDGET = 1800.0            # provenance: ceiling budget decision (3600 projected > 240-min job limit)
CHECKPOINTS = (900.0, 1800.0, 3600.0)
EPS = (0.05, 0.1, 0.2)
VARIANTS = ("raw", "min", "prior")


def _f1b():
    return dict(fam="rov", truth="F1b", tasks=["step", "eight"], suite=["step", "eight"], recipes=["lqr"],
                estimator="core")


def _t3():
    from ..truth import t3_rov as T3
    return dict(fam="rov", source=T3.SOURCE, truth=T3.TRUTH, tasks=["step"], suite=["step"], recipes=["lqr"],
                estimator="core")


def cells_a(out):
    cells = []
    for tag, com, seeds, sc in (("R1a", _f1b(), F1B_SEEDS, 1.0), ("R1b", _t3(), T3_SEEDS, 0.7)):
        for s in seeds:
            for i, a in enumerate(("ceiling_ttr", "protocol_ls", "c2b")):
                b = CEIL_BUDGET if a == "ceiling_ttr" else BUDGET_LONG
                est = {"ceiling_ttr": 4 * 900, "protocol_ls": 900, "c2b": 1500}[a]
                cells.append(dict(mode="report", rev=tag, arena=ARENA, seed=s, arm=a, h=H[a], with_prior=(i == 0),
                                  budget=b, est=int(est * sc), **com))
    for s in R2_SEEDS:
        for a in ("protocol_ls", "c2"):
            cells.append(dict(mode="report", rev="R2", arena=ARENA, seed=s, arm=a, h=H[a], with_prior=(a == "protocol_ls"),
                              budget=900.0, eval_sanitize=list(VARIANTS), est=600, **_f1b()))
        for v in VARIANTS:
            cells.append(dict(mode="report", rev="R2", arena=ARENA, seed=s, arm="ceiling_ttr", h=None, with_prior=False,
                              budget=900.0, card_sanitize=v, eval_sanitize=list(VARIANTS), est=1500, **_f1b()))
    json.dump(cells, open(out, "w"), indent=1)
    return len(cells)


def cells_c(out):
    cells = [dict(kind="structsel", seed=s, uv=True, budget=b, tag=f"structsel_s{s}_uv{int(b)}")
             for b in (900.0, 1800.0) for s in T3_SEEDS]
    json.dump(cells, open(out, "w"), indent=1)
    return len(cells)


# ------------------------------------------------------------------------------------------------ collect
def collect_a(res_dirs, out=None):
    """Arm files -> compact runs: key "rev|truth|arm|card_sanitize|seed" -> {t, reg (main), reg_<v>, clamp, budget}."""
    runs, prior = {}, {}
    for rd in res_dirs:
        for f in glob.glob(os.path.join(rd, "**", "arm_*.json"), recursive=True):
            d = json.load(open(f))
            cs = d.get("card_sanitize", "prior")
            truth = "T3" if "t3" in str(d.get("truth", "")).lower() or "crossflow" in str(d.get("truth", "")) else "F1b"
            budget = d.get("budget", 900.0)
            rev = "R2" if (budget == 900.0 and d["seed"] < 100) else ("R1b" if d["seed"] >= 440 and d["seed"] < 460
                                                                         else "R1a")
            r = dict(rev=rev, truth=d.get("truth"), arm=d["arm"], seed=d["seed"], card_sanitize=cs, budget=budget,
                     t=[x["t"] for x in d["regret"]], reg=[x["lqr"] for x in d["regret"]],
                     clipfrac=[x.get("lqr_clipfrac") for x in d["regret"]], wall_s=d["wall_s"],
                     n_prims=len(d["log"]) - 1, incidents=len(d.get("incidents") or []),
                     dec_p99=float(np.percentile(d["dec_s"], 99)) if d.get("dec_s") else None)
            for v in VARIANTS:
                if f"regret_{v}" in d:
                    r[f"reg_{v}"] = [x["lqr"] for x in d[f"regret_{v}"]]
            if "clamp" in d:
                r["clamp"] = d["clamp"]
            runs[f'{rev}|{r["arm"]}|{cs}|{r["seed"]}'] = r
        for f in glob.glob(os.path.join(rd, "**", "prior_*.json"), recursive=True):
            d = json.load(open(f))
            s = int(os.path.basename(f).split("_s")[-1].split(".")[0])
            prior[str(s)] = dict(prior=d["prior"].get("lqr"), star=d["phi_star_mask"].get("lqr"))
    # per-variant prior regrets live in the R2 protocol_ls arm files
    for rd in res_dirs:
        for f in glob.glob(os.path.join(rd, "**", "arm_*protocol_ls.json"), recursive=True):
            d = json.load(open(f))
            for v in VARIANTS:
                if f"prior_{v}" in d:
                    prior.setdefault(str(d["seed"]), {})[f"prior_{v}"] = d[f"prior_{v}"]["lqr"]
    o = dict(runs=runs, prior=prior)
    json.dump(o, open(out or os.path.join(EXP, "runs_a.json"), "w"))
    return o


# ------------------------------------------------------------------------------------------------ statistics
def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 3
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [p, max(0.0, c - h), min(1.0, c + h)]


def boot(x, fn=np.mean, B=4000, seed=7):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    bs = [fn(x[rng.integers(0, len(x), len(x))]) for _ in range(B)]
    return [float(fn(x)), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]


def boot_ratio(a, b, B=4000, seed=7):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(B):
        ii = rng.integers(0, len(a), len(a))
        bs.append(a[ii].mean() / b[ii].mean())
    return [float(a.mean() / b.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]


def _traj(r, key="reg", B=None):
    t = np.asarray(r["t"], float)
    v = np.asarray(r[key], float)
    m = t <= (B if B is not None else np.inf) + 1e-9
    return t[m], v[m]


def ttr(t, v, e):
    k = np.flatnonzero(v <= e)
    return float(t[k[0]]) if len(k) else np.inf


def hyst(t, v, e, mult=1.5, k=2):
    """After the first crossing of e: a run of >= k consecutive completions with regret > mult * e."""
    c = np.flatnonzero(v <= e)
    if not len(c):
        return None
    run = 0
    for x in v[c[0] + 1:]:
        run = run + 1 if x > mult * e else 0
        if run >= k:
            return True
    return False


def single_reex(t, v, e):
    c = np.flatnonzero(v <= e)
    if not len(c):
        return None
    return bool(np.any(v[c[0] + 1:] > e))


def arm_block(trajs, B):
    """trajs: list of (t, v) truncated at B for one arm (one per seed)."""
    n = len(trajs)
    out = dict(n=n)
    for e in EPS:
        T = np.array([ttr(t, v, e) for t, v in trajs])
        rm = np.maximum(np.minimum(T, B), 1.0)
        fin = np.array([v[-1] for t, v in trajs])
        hy = [hyst(t, v, e) for t, v in trajs]
        sr = [single_reex(t, v, e) for t, v in trajs]
        nc = sum(h is not None for h in hy)
        fs_c = [fin[i] <= e for i, h in enumerate(hy) if h is not None]
        out[f"eps{e}"] = dict(frac_ready=wilson(int(np.isfinite(T).sum()), n), rmst=boot(rm),
                              final_ready=wilson(int(np.sum(fin <= e)), n), n_crossed=nc,
                              hyst_reexceed=wilson(sum(bool(h) for h in hy if h is not None), nc),
                              single_reexceed=wilson(sum(bool(h) for h in sr if h is not None), nc),
                              final_ready_of_crossed=wilson(int(sum(fs_c)), nc))
    fin = np.array([v[-1] for t, v in trajs])
    out["final_regret"] = dict(mean=boot(fin), median=float(np.median(fin)))
    return out


def analyze(exp=EXP):
    D = json.load(open(os.path.join(exp, "runs_a.json")))
    runs = D["runs"]
    by = {}
    for k, r in runs.items():
        by.setdefault((r["rev"], r["arm"], r["card_sanitize"]), {})[r["seed"]] = r
    res = dict(plan_sha=open(os.path.join(exp, "plan_freeze.sha256")).read().split()[0])
    # ---------------- R1a / R1b
    for rev in ("R1a", "R1b"):
        arms = ("protocol_ls", "c2b", "ceiling_ttr")
        seeds = sorted(set.intersection(*[set(by.get((rev, a, "prior"), {})) for a in arms])) if all(
            (rev, a, "prior") in by for a in arms) else []
        blk = dict(seeds=seeds, n=len(seeds), per_budget={}, contrasts={}, paired_regret={})
        for B in CHECKPOINTS:
            pb = {}
            for a in arms:
                rr = by.get((rev, a, "prior"), {})
                if not rr or max(r["budget"] for r in rr.values()) + 1e-9 < B:
                    continue
                pb[a] = arm_block([_traj(rr[s], B=B) for s in seeds], B)
            blk["per_budget"][str(int(B))] = pb
            cs = {}
            for num, den in (("protocol_ls", "ceiling_ttr"), ("protocol_ls", "c2b"), ("c2b", "ceiling_ttr")):
                if num not in pb or den not in pb:
                    continue
                for e in EPS:
                    Tn = [min(max(ttr(*_traj(by[(rev, num, "prior")][s], B=B), e), 1.0), B) for s in seeds]
                    Td = [min(max(ttr(*_traj(by[(rev, den, "prior")][s], B=B), e), 1.0), B) for s in seeds]
                    cs[f"{num}/{den}@eps{e}"] = dict(rmst_ratio=boot_ratio(Tn, Td),
                                                     cens=[float(np.mean(np.array(Tn) >= B)),
                                                           float(np.mean(np.array(Td) >= B))])
                fn = [_traj(by[(rev, num, "prior")][s], B=B)[1][-1] for s in seeds]
                fd = [_traj(by[(rev, den, "prior")][s], B=B)[1][-1] for s in seeds]
                cs[f"{num}/{den}@final_regret_ratio"] = boot_ratio(np.asarray(fn) + 1e-9, np.asarray(fd) + 1e-9)
            blk["contrasts"][str(int(B))] = cs
        for a in arms:
            rr = by.get((rev, a, "prior"), {})
            if not rr:
                continue
            Bmax = max(r["budget"] for r in rr.values())
            fin = {B: np.array([_traj(rr[s], B=B)[1][-1] for s in seeds]) for B in CHECKPOINTS if B <= Bmax + 1e-9}
            pr = {}
            Bs = sorted(fin)
            for b0, b1 in zip(Bs[:-1], Bs[1:]):
                d = fin[b1] - fin[b0]
                pr[f"{int(b1)}-{int(b0)}"] = dict(mean=boot(d), median=boot(d, np.median), n_better=int(np.sum(d < 0)),
                                                  n_worse=int(np.sum(d > 0)))
            blk["paired_regret"][a] = pr
        res[rev] = blk
    # thesis reading rule (F1b)
    try:
        pl = res["R1a"]["per_budget"]["3600"]["protocol_ls"]
        fr = pl["eps0.1"]["final_ready"][0]
        mreg = pl["final_regret"]["mean"][0]
        pci = res["R1a"]["paired_regret"]["protocol_ls"]["3600-1800"]["mean"]
        rd = "data_quantity_supported" if fr >= 0.70 else (
            "model_form_supported" if (fr <= 0.30 and mreg > 0.10 and pci[1] <= 0 <= pci[2] or fr <= 0.30 and mreg > 0.10 and pci[1] > 0) else "mixed")
        res["R1_reading"] = dict(protocol_ls_final_ready_eps0p1_3600=fr, protocol_ls_mean_final_regret_3600=mreg,
                                 paired_3600_minus_1800=pci, reading=rd)
    except KeyError as ex:
        res["R1_reading"] = dict(error=repr(ex))
    # ---------------- R2
    r2 = dict(per_variant={}, reproduction={}, clamp={})
    for v in VARIANTS:
        ar = {}
        for a in ("protocol_ls", "c2"):
            rr = by.get(("R2", a, "prior"), {})
            if rr:
                ar[a] = {s: (np.asarray(r["t"]), np.asarray(r[f"reg_{v}"])) for s, r in rr.items()}
        rr = by.get(("R2", "ceiling_ttr", v), {})
        if rr:
            ar["ceiling_ttr"] = {s: (np.asarray(r["t"]), np.asarray(r["reg"])) for s, r in rr.items()}
        seeds = sorted(set.intersection(*[set(x) for x in ar.values()])) if ar else []
        pv = dict(n=len(seeds), per_arm={a: arm_block([ar[a][s] for s in seeds], 900.0) for a in ar}, contrasts={})
        for num, den in (("protocol_ls", "ceiling_ttr"), ("protocol_ls", "c2"), ("c2", "ceiling_ttr")):
            if num in ar and den in ar:
                for e in EPS:
                    Tn = [min(max(ttr(*ar[num][s], e), 1.0), 900.0) for s in seeds]
                    Td = [min(max(ttr(*ar[den][s], e), 1.0), 900.0) for s in seeds]
                    pv["contrasts"][f"{num}/{den}@eps{e}"] = dict(rmst_ratio=boot_ratio(Tn, Td), cens=[
                        float(np.mean(np.array(Tn) >= 900)), float(np.mean(np.array(Td) >= 900))])
        pri = [D["prior"].get(str(s), {}).get(f"prior_{v}") for s in seeds]
        pri = [x for x in pri if x is not None]
        if pri:
            pv["prior_regret_mean"] = boot(pri)
        r2["per_variant"][v] = pv
    for a in ("protocol_ls", "c2"):
        rr = by.get(("R2", a, "prior"), {})
        if rr:
            k = [np.mean([c["kr_clamp"] > 0 for c in r["clamp"]]) for r in rr.values()]
            kn = [np.mean([c["kr_neg"] > 0 for c in r["clamp"]]) for r in rr.values()]
            km = [np.mean([c["M_clamp"] > 0 for c in r["clamp"]]) for r in rr.values()]
            kmf = [np.mean([c["kr_clamp"] for c in r["clamp"]]) for r in rr.values()]
            r2["clamp"][a] = dict(frac_checkpoints_kr_clamp_binds=boot(k), frac_checkpoints_kr_negative=boot(kn),
                                  frac_checkpoints_Mdd_clamp_binds=boot(km), mean_n_thrusters_clamped=boot(kmf))
    # reproduction vs Q2-F1B
    try:
        from . import analyze as A
        ref = {}
        for r in A.load(os.path.join(HYD, "docs", "experiments", "Q2-F1B", "results_regret.csv")):
            if r["arm"] in ("protocol_ls", "c2", "ceiling_ttr"):
                ref.setdefault((r["arm"], int(r["seed"])), []).append((float(r["t"]), float(r["lqr"])))
        for a, key in (("protocol_ls", "prior"), ("c2", "prior"), ("ceiling_ttr", "prior")):
            rr = by.get(("R2", a, key), {})
            diffs, rel, same_t = [], [], 0
            for s, r in rr.items():
                rf = sorted(ref.get((a, s), []))
                mine = r["reg_prior"] if "reg_prior" in r else r["reg"]
                if len(rf) == len(mine):
                    x = np.array([q[1] for q in rf])
                    diffs.append(float(np.max(np.abs(x - np.asarray(mine)))))
                    rel.append(float(np.max(np.abs(x - np.asarray(mine)) / np.maximum(np.abs(x), 1e-3))))
                    same_t += int(np.max(np.abs(np.array([q[0] for q in rf]) - np.asarray(r["t"]))) < 1e-3)
                else:
                    diffs.append(float("inf"))
                    rel.append(float("inf"))
            r2["reproduction"][a] = dict(n=len(diffs), max_abs_diff=max(diffs) if diffs else None,
                                         max_rel_diff=max(rel) if rel else None, n_same_schedule=same_t,
                                         n_bit_exact=int(sum(d < 1e-6 for d in diffs)),
                                         note="float32 JAX on different box CPUs; Q2-F1B ran on other boxes")
    except Exception as ex:  # noqa: BLE001
        r2["reproduction"]["error"] = repr(ex)
    try:
        p = {v: r2["per_variant"][v]["contrasts"]["protocol_ls/ceiling_ttr@eps0.1"]["rmst_ratio"] for v in VARIANTS}
        ci = p["prior"]
        dep = any(not (ci[1] <= p[v][0] <= ci[2]) or ((p[v][0] >= 1.3) != (ci[0] >= 1.3)) for v in ("raw", "min"))
        hy = {v: r2["per_variant"][v]["per_arm"]["ceiling_ttr"]["eps0.1"]["hyst_reexceed"][0] for v in VARIANTS}
        hv = [x for x in hy.values() if x == x]
        r2["rule"] = dict(P1_eps0p1=p, headroom_depends_on_clamps=bool(dep), ceiling_hyst=hy,
                          drift_depends_on_clamps=bool(hv and max(hv) - min(hv) >= 0.3))
    except KeyError as ex:
        r2["rule"] = dict(error=repr(ex))
    res["R2"] = r2
    # ---------------- R1c
    res["R1c"] = analyze_c(exp)
    json.dump(res, open(os.path.join(exp, "analysis_rev.json"), "w"), indent=1, default=float)
    return res


def analyze_c(exp=EXP):
    from . import structsel as SS
    resd = os.path.join(exp, "structsel_runs")
    out = {}
    for b in (900, 1800):
        fs = glob.glob(os.path.join(resd, "**", f"structsel_s*_uv{b}.json"), recursive=True)
        if not fs:
            continue
        runs = {}
        for f in fs:
            r = json.load(open(f))
            runs[r["seed"]] = r
        ss = sorted(runs)
        o = dict(n=len(ss), seeds=ss)
        for c in SS.CLASSES:
            x = np.array([runs[s]["regret"].get(c, np.nan) for s in ss])
            m = np.isfinite(x)
            o[f"fixed_{c}"] = dict(n=int(m.sum()), frac_ready=wilson(int(np.sum(x[m] <= SS.EPS)), int(m.sum())),
                                   mean=boot(x[m]), median=float(np.median(x[m])) if m.any() else None)
        ok = [s for s in ss if "aug" in runs[s]["regret"]]
        d = np.array([runs[s]["regret"]["aug"] - runs[s]["regret"]["base"] for s in ok])
        o["paired_aug_minus_base"] = dict(mean=boot(d), median=boot(d, np.median), n_aug_better=int(np.sum(d < 0)),
                                          n=len(ok))
        picks = {s: SS.choose(runs[s])[0] for s in ss}
        for k in ("a_primary", "b_primary", "oracle"):
            x = np.array([runs[s]["regret"][picks[s][k]] for s in ss])
            o[f"select_{k}"] = dict(frac_ready=wilson(int(np.sum(x <= SS.EPS)), len(ss)), mean=boot(x),
                                    picks={c: int(sum(picks[s][k] == c for s in ss)) for c in SS.CLASSES})
        xa = np.array([runs[s]["regret"][picks[s]["a_primary"]] for s in ss])
        xb = np.array([runs[s]["regret"][picks[s]["b_primary"]] for s in ss])
        o["paired_b_minus_a"] = dict(mean=boot(xb - xa), n_b_better=int(np.sum(xb < xa)), n_tie=int(np.sum(xb == xa)))
        o["prior_regret_mean"] = boot([runs[s]["regret"]["prior"] for s in ss])
        o["oracle_mask_regret_mean"] = boot([runs[s]["regret"]["oracle_mask"] for s in ss])
        ta = [runs[s]["theta_aug"] for s in ss if runs[s].get("theta_aug")]
        if ta:
            o["fitted_Y_uv"] = dict(median=float(np.median([t["Y:uv"] for t in ta])),
                                    range=[float(min(t["Y:uv"] for t in ta)), float(max(t["Y:uv"] for t in ta))])
            o["fitted_N_ur"] = dict(median=float(np.median([t["N:ur"] for t in ta])),
                                    range=[float(min(t["N:ur"] for t in ta)), float(max(t["N:ur"] for t in ta))])
        o["water_s"] = float(np.mean([runs[s]["info"]["water_s"] for s in ss]))
        o["n_prims"] = float(np.mean([runs[s]["info"]["n_prims"] for s in ss]))
        o["errors"] = {str(s): runs[s]["errors"] for s in ss if runs[s]["errors"]}
        fa = o["fixed_aug"]["frac_ready"][0]
        o["rule"] = dict(aug_ready_ge_070=bool(fa >= 0.70), aug_improves_ci_lt_0=bool(o["paired_aug_minus_base"]["mean"][2] < 0))
        out[str(b)] = o
    if "900" in out and "1800" in out:
        r9 = {r["seed"]: r for r in (json.load(open(f)) for f in glob.glob(os.path.join(resd, "**", "*_uv900.json"), recursive=True))}
        r18 = {r["seed"]: r for r in (json.load(open(f)) for f in glob.glob(os.path.join(resd, "**", "*_uv1800.json"), recursive=True))}
        ss = sorted(set(r9) & set(r18))
        for c in SS.CLASSES:
            d = [r18[s]["regret"][c] - r9[s]["regret"][c] for s in ss if c in r9[s]["regret"] and c in r18[s]["regret"]]
            out[f"paired_1800_minus_900_{c}"] = dict(mean=boot(d), n_better=int(np.sum(np.array(d) < 0)), n=len(d))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cells-a", "cells-c", "submit-a", "submit-c", "collect-a", "analyze"])
    ap.add_argument("--out")
    ap.add_argument("--cells")
    ap.add_argument("--campaign")
    ap.add_argument("--res", nargs="+")
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--exp", default=EXP)
    a = ap.parse_args(argv)
    from . import p3t3 as P3
    if a.mode == "cells-a":
        print(cells_a(a.out))
    elif a.mode == "cells-c":
        print(cells_c(a.out))
    elif a.mode == "submit-a":
        return P3.submit(a.cells, a.campaign, "hydroid_research.design.cluster_runner", 1200, 3.0,
                         "hydroid REV-WAVES R1a/R1b budget extension 3600 s (F1b, T3 step) + R2 F1b sanitization ablation",
                         a.go)
    elif a.mode == "submit-c":
        return P3.submit(a.cells, a.campaign, "hydroid_research.design.structsel", 1500, 3.0,
                         "hydroid REV-WAVES R1c STRUCT-SEL with u*v-exciting protocol (T3 seeds 440-459, 900/1800 s)",
                         a.go)
    elif a.mode == "collect-a":
        o = collect_a(a.res)
        print(len(o["runs"]))
    else:
        o = analyze(a.exp)
        print(json.dumps(dict(R1_reading=o.get("R1_reading"), R2_rule=o["R2"].get("rule")), indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
