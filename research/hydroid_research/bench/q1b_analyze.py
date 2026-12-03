"""MVE-Q1b analysis.

  python -m hydroid_research.bench.q1b_analyze freeze RESULTS_DIR OUT/mpc_hyper.json     (wave A -> frozen MPC hyperparameters)
  python -m hydroid_research.bench.q1b_analyze rule RESULTS_DIR OUTDIR                   (wave B -> frozen suite rule + P2b)

RESULTS_DIR = hydroid_research.cluster.collect results dir (<job>/artifacts/*.csv). The rule is the FROZEN one of
docs/experiments/MVE-Q1/frozen_tasks.json (D0028), applied verbatim:
  task tau qualifies for family F iff for some PRIMARY recipe r in {lqr, mpc}:
     lo95[ d_s = (J_s(K_r(prior)) - J_s(K_r(M*))) / mean_s J_s(K_r(M*)) ]  >= 3 eps          and
     lo95[ g_s = (J_s(nomodel) - J_s(K_b(M*))) / mean_s J_s(K_b(M*)) ]      >  eps,
  b = primary recipe with the lowest mean M* cost on tau; 20 paired eval seeds; t-intervals.
Non-finite episodes keep the episode's clipped cost (stage cost capped at 1e4 after a blow-up) and are counted.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import kendalltau
from scipy.stats import t as tdist

PRIMARY = ("lqr", "mpc")
EPS = 0.10


def tci(x):
    x = np.asarray(x, float)
    m = float(x.mean())
    h = float(tdist.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return m, m - h, m + h


def p_above(x, thr):
    """Two-sided-CI-equivalent p-value for 'mean(x) > thr': the lower (1 - p) two-sided t-bound equals thr."""
    x = np.asarray(x, float)
    n = len(x)
    se = x.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return 0.0 if x.mean() > thr else 1.0
    return float(min(1.0, 2 * tdist.sf((x.mean() - thr) / se, n - 1)))


def holm(pvals, alpha=0.05):
    """dict key -> p  ->  (dict key -> rejected, dict key -> Holm-adjusted p)."""
    keys = sorted(pvals, key=pvals.get)
    m = len(keys)
    rej, adj, run, stop = {}, {}, 0.0, False
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * pvals[k]))
        adj[k] = run
        if not stop and pvals[k] <= alpha / (m - i):
            rej[k] = True
        else:
            stop = True
            rej[k] = False
    return rej, adj


def rows_of(res, pat):
    out = []
    for f in sorted(glob.glob(os.path.join(res, "*", "artifacts", pat))):
        out += list(csv.DictReader(open(f)))
    return out


def freeze(res, out):
    import hashlib
    rows = rows_of(res, "tune_*.csv")
    cost = defaultdict(lambda: defaultdict(dict))
    ngrid = {}
    for r in rows:
        k = (int(r["stress"]), r["family"], r["task"])
        c = float(r["cost"]) if r["nonfinite"] == "False" else np.inf
        cost[k][(float(r["h1"]), float(r["h2"]))][int(r["seed"])] = c
        if int(r["gidx"]) < 10000:
            ngrid[k] = int(r["grid"])
    fz = json.load(open(os.path.join(os.path.dirname(__file__), "..", "..", "docs", "experiments", "MVE-Q1",
                                     "frozen_tasks.json")))
    hyp = {"s0": defaultdict(dict), "s1": defaultdict(dict)}
    for k, g in sorted(cost.items()):
        s, fam, t = k
        n = ngrid[k]
        mean = {hh: float(np.mean(list(v.values()))) for hh, v in g.items()}
        n_ext = len(g) - n * n
        complete = len(g) >= n * n and all(len(v) == 2 for v in g.values())
        best = min(mean, key=mean.get)
        H1 = sorted({hh[0] for hh in g})
        H2 = sorted({hh[1] for hh in g})
        edge = [nm for nm, val, ax in (("effort", best[0], H1), ("dist_gain", best[1], H2)) if val in (ax[0], ax[-1])]
        note = None
        if "dist_gain" in edge and best[1] >= 3.0:
            note = "dist_gain >= 3.33 saturates the observer gain (gam = min(0.3 h2, 1)); the upper edge is structural"
        hyp[f"s{s}"][fam][t] = dict(h=list(best), best_cost=mean[best], budget_truth_evals=sum(map(len, g.values())),
                                    grid=n, extension_points=n_ext, complete=complete, edge=edge, edge_note=note,
                                    range_effort=[H1[0], H1[-1]], range_dist_gain=[H2[0], H2[-1]],
                                    grid_cost={f"{a:.6g},{b:.6g}": m for (a, b), m in sorted(mean.items())})
    for t, rec in fz["families"]["torpedo"]["frozen_hyperparameters"].items():
        if "mpc" in rec:
            hyp["s0"]["torpedo"][t] = dict(h=[rec["mpc"]["effort"], rec["mpc"]["dist_gain"]],
                                           source="MVE-Q1 frozen_tasks.json (grid 5, 50 truth evals)",
                                           budget_truth_evals=50, grid=5,
                                           edge=["dist_gain"] if rec["mpc"]["dist_gain"] <= 0.003 else [])
    doc = dict(status="FROZEN by worker q1b before the evaluation wave (hydroid-q1b-eval-*)",
               protocol="M* (rich oracle) controlling the truth, tune seeds 1000/1001 only, log grid control.HYPER['mpc'] "
                        "(effort 1e-2..1e3, dist_gain 3e-3..3); rov/cat grid 10x10 (200 truth evals = ctpid/lqr/nomodel "
                        "budget); torpedo base = MVE-Q1 frozen values; s1 = P2b-stressed truth (yaw x3, surge x3), "
                        "torpedo retuned with its frozen protocol (grid 5). Edge optima extended by >= 1 decade "
                        "(orchestrator 2026-12-01) with extra points (extension_points).",
               s0=hyp["s0"], s1=hyp["s1"])
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(doc, open(out, "w"), indent=1)
    for s in ("s0", "s1"):
        for fam, d in doc[s].items():
            for t, x in d.items():
                print(s, fam, t, np.round(x["h"], 4).tolist(), x.get("edge"), x.get("budget_truth_evals"),
                      x.get("extension_points", ""), x.get("complete", ""))
    print("sha256", hashlib.sha256(open(out, "rb").read()).hexdigest()[:16])


def load_eval(res):
    J = defaultdict(dict)          # (stress, fam, task, recipe, model) -> {seed: cost}
    nf = defaultdict(int)
    env, hyper = {}, {}
    for r in rows_of(res, "eval_*.csv"):
        k = (int(r["stress"]), r["family"], r["task"], r["recipe"], r["model"])
        J[k][int(r["seed"])] = float(r["cost"])
        nf[k] += r["nonfinite"] == "True"
        env[(r["family"], r["task"])] = r["env"]
        hyper[k[:4]] = (float(r["h1"]), float(r["h2"]))
    return J, nf, env, hyper


def paired(J, km, kb):
    s = sorted(set(J[km]) & set(J[kb]))
    a = np.array([J[km][i] for i in s])
    b = np.array([J[kb][i] for i in s])
    return (a - b) / b.mean(), len(s)


def evaluate(J, nf, env, stress, primary=PRIMARY, nm_rec="nomodel"):
    """Per-cell tables for one truth tier. Returns (regret rows, nomodel rows, suite dict, summaries).
    primary / nm_rec: the recipes the rule uses (default: frozen lqr, mpc and the frozen no-model arm; the
    widened-grid sensitivity passes ("lqr_wide", "mpc") and "nomodel_wide")."""
    PRIMARY = primary
    cells = sorted({k[1:4] for k in J if k[0] == stress and not k[3].startswith("nomodel") and k[3] != "mpc_true"})
    dvec = {}
    reg, regd = [], {}
    for fam, t, r in cells:
        ko = (stress, fam, t, r.replace("_retune", ""), "oracle")
        if ko not in J:
            continue
        jo = float(np.mean(list(J[ko].values())))
        models = sorted({k[4] for k in J if k[:4] == (stress, fam, t, r)})
        lev = defaultdict(list)
        for m in models:
            d, n = paired(J, (stress, fam, t, r, m), ko)
            # non-finite paired costs (a diverged / failed controller; P3-T3): the model's regret is +inf, so the
            # oracle-floor test (regret > eps/3) flags it instead of NaN > eps/3 == False; mean / CI / p on the finite
            # seeds. With every cost finite this is the previous computation exactly.
            fin = np.isfinite(d)
            n_nf = int((~fin).sum())
            df = d[fin] if n_nf else d
            mean, lo, hi = tci(df) if len(df) > 1 else (np.nan, np.nan, np.nan)
            dvec[(fam, t, r, m)] = d
            regd[(fam, t, r, m)] = dict(mean=mean, lo=lo, hi=hi, n=n, n_nonfinite=n_nf,
                                       regret=np.inf if n_nf else max(mean, 0.0),
                                       p3=p_above(df, 3 * EPS) if len(df) > 1 else 1.0,
                                       frac_seed_neg=float(np.mean(df < 0)) if len(df) else np.nan,
                                       J=float(np.mean(list(J[(stress, fam, t, r, m)].values()))))
            reg.append(dict(stress=stress, family=fam, task=t, env=env[(fam, t)], recipe=r, model=m, n_seeds=n,
                            J_model=regd[(fam, t, r, m)]["J"], J_oracle=jo, regret=regd[(fam, t, r, m)]["regret"], mean_rel_diff=mean,
                            ci_lo=lo, ci_hi=hi, nonfinite_eps=nf[(stress, fam, t, r, m)]))
            if m.startswith("pert"):
                lev[m.split("_")[0]].append(max(mean, 0.0))
        for L, v in sorted(lev.items()):
            v = np.array(v)
            reg.append(dict(stress=stress, family=fam, task=t, env=env[(fam, t)], recipe=r, model=L + "_dirs",
                            n_seeds=n, J_model=np.nan, J_oracle=jo, regret=float(v.mean()),
                            mean_rel_diff=float(np.median(v)), ci_lo=float(v.min()), ci_hi=float(v.max()),
                            nonfinite_eps=sum(nf[(stress, fam, t, r, m)] for m in models if m.startswith(L + "_"))))
    # no-model gap vs best primary oracle
    nm, nmd = [], {}
    for fam, t in sorted({(c[0], c[1]) for c in cells}):
        kn = (stress, fam, t, nm_rec, "nomodel")
        prim = [r for r in PRIMARY if (stress, fam, t, r, "oracle") in J]
        if kn not in J or not prim:
            continue
        b = min(prim, key=lambda r: np.mean(list(J[(stress, fam, t, r, "oracle")].values())))
        g, n = paired(J, kn, (stress, fam, t, b, "oracle"))
        m, lo, hi = tci(g)
        pg = p_above(g, EPS)
        each = {}
        for r in ("ctpid", "lqr", "mpc", "ctpid_wide", "lqr_wide"):
            if (stress, fam, t, r, "oracle") in J:
                each[r] = tci(paired(J, kn, (stress, fam, t, r, "oracle"))[0])
        nmd[(fam, t)] = dict(best=b, mean=m, lo=lo, hi=hi, n=n, p=pg)
        nm.append(dict(nomodel_arm=nm_rec, stress=stress, family=fam, task=t, env=env[(fam, t)], best_primary_oracle=b,
                       J_best_oracle=float(np.mean(list(J[(stress, fam, t, b, "oracle")].values()))),
                       J_nomodel=float(np.mean(list(J[kn].values()))), rel_gap=m, ci_lo=lo, ci_hi=hi, n_seeds=n,
                       gap_lo95_gt_eps=bool(lo > EPS), within_eps_point=bool(m <= EPS),
                       nomodel_better_than_oracle=bool(hi < 0),
                       rel_gap_vs_each=json.dumps({r: [round(x, 4) for x in v] for r, v in each.items()})))
    # frozen rule (D0028) + D0029: Holm over task x primary recipe within each family (alpha_FW 0.05), separately for
    # each CI condition and separately for the in-envelope and extrapolation sets; oracle-floor flag.
    suite = {}
    for fam in sorted({c[0] for c in cells}):
        det, q_in, q_ex, q_in_unc, ttr = {}, [], [], [], []
        tasks = sorted({c[1] for c in cells if c[0] == fam})
        hres = {}
        for envk in ("in", "ex"):
            pa, pb = {}, {}
            for t in tasks:
                if env[(fam, t)] != envk:
                    continue
                for r in PRIMARY:
                    x = regd.get((fam, t, r, "prior"))
                    if x is None or (fam, t) not in nmd:
                        continue
                    pa[(t, r)] = x["p3"]
                    pb[(t, r)] = nmd[(fam, t)]["p"]
            ra, aa = holm(pa)
            rb, ab = holm(pb)
            for k in pa:
                hres[k] = (ra[k], rb[k], aa[k], ab[k])
        for t in tasks:
            nmx = nmd.get((fam, t))
            d = dict(env=env[(fam, t)], nomodel_gap=nmx, recipes={})
            ok_any = ok_unc = False
            floor_ok = False
            for r in PRIMARY:
                x = regd.get((fam, t, r, "prior"))
                if x is None or (t, r) not in hres:
                    d["recipes"][r] = None
                    continue
                a_unc = x["lo"] >= 3 * EPS
                b_unc = nmx is not None and nmx["lo"] > EPS
                ha, hb, pa_adj, pb_adj = hres[(t, r)]
                om = regd.get((fam, t, r, "oracle_mask"), {}).get("regret", np.nan)
                floor = bool(om > EPS / 3)
                q = bool(ha and hb)
                d["recipes"][r] = dict(prior_regret=x["regret"], prior_mean_two_sided=x["mean"],
                                       prior_ci=[x["lo"], x["hi"]], prior_lo_ge_3eps=bool(a_unc),
                                       nomodel_lo_gt_eps=bool(b_unc), qualifies_uncorrected=bool(a_unc and b_unc),
                                       p_prior=x["p3"], p_prior_holm=pa_adj, p_nomodel=nmx["p"], p_nomodel_holm=pb_adj,
                                       prior_holm_reject=bool(ha), nomodel_holm_reject=bool(hb), qualifies=q,
                                       oracle_mask_regret=om, floor_limited=floor)
                ok_any |= q
                ok_unc |= a_unc and b_unc
                floor_ok |= q and not floor
            d["qualifies"] = bool(ok_any)
            d["qualifies_uncorrected"] = bool(ok_unc)
            d["floor_limited"] = bool(ok_any and not floor_ok)
            det[t] = d
            if ok_any:
                (q_in if env[(fam, t)] == "in" else q_ex).append(t)
                if env[(fam, t)] == "in" and floor_ok:
                    ttr.append(t)
            if ok_unc and env[(fam, t)] == "in":
                q_in_unc.append(t)
        suite[fam] = dict(in_envelope=q_in, extrapolation=q_ex, ttr_tasks=ttr, family_kept=bool(q_in),
                          in_envelope_uncorrected=q_in_unc, detail=det)
    return reg, nm, suite, regd, nmd


def wcsv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def p2b(J, regd0, regd1, suite0, suite1):
    """P2b on the cells that qualify in the base tier: readiness verdicts (regret <= eps) per (task, primary recipe,
    model) and recipe rankings (all four recipes by mean cost under the prior proxy and under M*; models by regret
    within each primary recipe)."""
    qual = [(f, t) for f, s in suite0.items() for t, d in s["detail"].items() if d["qualifies"]]
    ver, taus, rule_same = [], [], []
    for f, t in qual:
        rule_same.append(dict(family=f, task=t, base=True, stressed=suite1[f]["detail"][t]["qualifies"]))
        for r in PRIMARY:
            ms = sorted({k[3] for k in regd0 if k[:3] == (f, t, r)} & {k[3] for k in regd1 if k[:3] == (f, t, r)}
                        - {"oracle", "truth"})
            for m in ms:
                v0, v1 = regd0[(f, t, r, m)]["regret"] <= EPS, regd1[(f, t, r, m)]["regret"] <= EPS
                ver.append(dict(family=f, task=t, recipe=r, model=m, ready_base=v0, ready_stress=v1, same=v0 == v1))
            if len(ms) > 2:
                tau = kendalltau([regd0[(f, t, r, m)]["regret"] for m in ms],
                                 [regd1[(f, t, r, m)]["regret"] for m in ms]).statistic
                taus.append(dict(family=f, task=t, what=f"model ranking by regret ({r})", n=len(ms), tau=float(tau)))
        for m in ("prior", "oracle"):
            rs = [r for r in ("ctpid", "lqr", "mpc", "nomodel")
                  if (0, f, t, r, m if r != "nomodel" else "nomodel") in J and
                  (1, f, t, r, m if r != "nomodel" else "nomodel") in J]
            c = [[np.mean(list(J[(s, f, t, r, m if r != "nomodel" else "nomodel")].values())) for r in rs]
                 for s in (0, 1)]
            tau = kendalltau(c[0], c[1]).statistic
            taus.append(dict(family=f, task=t, what=f"recipe ranking by cost under {m}", n=len(rs), tau=float(tau),
                             order_base=[rs[i] for i in np.argsort(c[0])], order_stress=[rs[i] for i in np.argsort(c[1])]))
    same = np.mean([v["same"] for v in ver]) if ver else np.nan
    rec_taus = [x["tau"] for x in taus if x["what"].startswith("recipe")]
    out = dict(qualifying_cells=qual, verdict_cells=len(ver), verdict_unchanged_frac=float(same),
               recipe_tau_min=float(np.min(rec_taus)) if rec_taus else None,
               recipe_tau_mean=float(np.mean(rec_taus)) if rec_taus else None,
               model_tau_min=float(np.min([x["tau"] for x in taus if x["what"].startswith("model")]))
               if taus else None,
               suite_membership_same=[x for x in rule_same], taus=taus,
               verdict_changes=[v for v in ver if not v["same"]])
    out["pass"] = bool(same >= 0.9 and all(x["tau"] >= 0.8 for x in taus if x["what"].startswith("recipe")))
    out["pass_incl_model_rankings"] = bool(out["pass"] and all(x["tau"] >= 0.8 for x in taus))
    return out


def rule(res, outdir):
    J, nf, env, hyper = load_eval(res)
    os.makedirs(outdir, exist_ok=True)
    reg0, nm0, suite0, regd0, nmd0 = evaluate(J, nf, env, 0)
    reg1, nm1, suite1, regd1, nmd1 = evaluate(J, nf, env, 1)
    wcsv(os.path.join(outdir, "regret_table.csv"), reg0 + reg1)
    stress = p2b(J, regd0, regd1, suite0, suite1)
    # sensitivity: widened tuning grids for lqr and the no-model arm (orchestrator 2026-12-01: edge optima)
    _, nmw0, suitew0, _, _ = evaluate(J, nf, env, 0, ("lqr_wide", "mpc"), "nomodel_wide")
    _, nmw1, suitew1, _, _ = evaluate(J, nf, env, 1, ("lqr_wide", "mpc"), "nomodel_wide")
    wide = dict(base={f: dict(in_envelope=s["in_envelope"], extrapolation=s["extrapolation"], ttr=s["ttr_tasks"])
                      for f, s in suitew0.items()},
                stressed={f: dict(in_envelope=s["in_envelope"], extrapolation=s["extrapolation"])
                          for f, s in suitew1.items()},
                detail_base=suitew0)
    wcsv(os.path.join(outdir, "nomodel_vs_oracle.csv"), nm0 + nm1 + nmw0 + nmw1)
    curves = []
    groups = defaultdict(list)
    for (f, t, r, m), x in regd0.items():
        if m in ("oracle", "truth"):
            continue
        g = m.split("_")[0] if m.startswith("pert") else m
        groups[(f, t, r, g)].append(x["regret"])
    for (f, t, r, g), v in sorted(groups.items()):
        row = dict(family=f, task=t, env=env[(f, t)], recipe=r, model_group=g, n_models=len(v))
        for e in (0.05, 0.1, 0.2, 0.3):
            row[f"ready_frac_eps{e}"] = float(np.mean(np.array(v) <= e))
        curves.append(row)
    wcsv(os.path.join(outdir, "readiness_curves.csv"), curves)
    retune = [x for x in reg0 if x["recipe"].endswith("_retune") and x["model"] in ("prior", "oracle", "oracle_mask",
                                                                                   "pert25_dirs", "pert50_dirs",
                                                                                   "pert100_dirs")]
    out = dict(rule=json.load(open(os.path.join(os.path.dirname(__file__), "..", "..", "docs", "experiments",
                                                "MVE-Q1", "frozen_tasks.json")))["suite_rule"],
               eps=EPS, primary=list(PRIMARY), n_eval_seeds=20, suite=suite0,
               amendment="D0029: eval seeds 100-119; Holm over task x primary recipe per family (alpha_FW 0.05) on both "
                         "conditions (in-envelope and extrapolation sets separately; the no-model p-value is shared by "
                         "both recipes of a task); floor-limited if every qualifying recipe has oracle_mask regret > eps/3",
               suite_summary={f: dict(in_envelope=s["in_envelope"], extrapolation=s["extrapolation"],
                                      ttr_tasks=s["ttr_tasks"], family_kept=s["family_kept"],
                                      in_envelope_uncorrected=s["in_envelope_uncorrected"]) for f, s in suite0.items()},
               p2b=stress, retune_secondary=retune, wide_grid_sensitivity=wide,
               stressed_suite_summary={f: dict(in_envelope=s["in_envelope"], extrapolation=s["extrapolation"])
                                       for f, s in suite1.items()},
               hyperparameters={"/".join(map(str, k)): v for k, v in sorted(hyper.items())})
    json.dump(out, open(os.path.join(outdir, "suite_result.json"), "w"), indent=1, default=float)
    # diagnostics
    nfo = {"/".join(map(str, k)): v for k, v in nf.items() if v and k[4] in ("oracle", "truth", "nomodel")}
    nfa = sum(nf.values())
    cnt = defaultdict(int)
    for k, v in J.items():
        cnt[len(v)] += 1
    exp_keys = []
    for s in (0, 1):
        for (f, t) in env:
            for r in ("ctpid", "lqr", "mpc", "ctpid_wide", "lqr_wide") + (("lqr_retune", "ctpid_retune") if s == 0 else ()):
                for m in ["truth", "oracle", "oracle_mask", "prior"] + [f"pert{L}_{d}" for L in (25, 50, 100)
                                                                       for d in range(10)]:
                    exp_keys.append((s, f, t, r, m))
            exp_keys.append((s, f, t, "nomodel", "nomodel"))
            exp_keys.append((s, f, t, "nomodel_wide", "nomodel"))
    missing = [k for k in exp_keys if len(J.get(k, {})) < 20]
    o_vs_t = {f"{k[1]}/{k[2]}/{k[3]}/s{k[0]}": round(tci(paired(J, (*k[:4], "truth"), (*k[:4], "oracle"))[0])[0], 6)
              for k in J if k[4] == "oracle" and (*k[:4], "truth") in J}
    arms = [x for k, x in regd0.items() if k[3] not in ("oracle", "truth") and not k[2].endswith("_retune")]
    clipped = dict(frac_arms_mean_negative_clipped=float(np.mean([x["mean"] < 0 for x in arms])),
                   frac_paired_seed_diffs_negative=float(np.mean([x["frac_seed_neg"] for x in arms])), n_arms=len(arms))
    diag = dict(clipping=clipped, n_episodes=int(sum(len(v) for v in J.values())), seeds_per_arm=dict(cnt),
                missing_or_short_arms=["/".join(map(str, k)) for k in missing],
                nonfinite_reference_arms=nfo, nonfinite_all=int(nfa),
                oracle_vs_truth_mean_rel=o_vs_t, max_abs_oracle_vs_truth=float(max(map(abs, o_vs_t.values()))),
                oracle_mask_regret={f"{k[0]}/{k[1]}/{k[2]}": round(v["regret"], 4) for k, v in regd0.items()
                                    if k[3] == "oracle_mask"})
    json.dump(diag, open(os.path.join(outdir, "diagnostics_eval.json"), "w"), indent=1, default=float)
    # console
    for f, s in suite0.items():
        print(f"== {f}: in={s['in_envelope']} ex={s['extrapolation']} ttr={s['ttr_tasks']} kept={s['family_kept']} "
              f"uncorrected_in={s['in_envelope_uncorrected']}")
        for t, d in s["detail"].items():
            g = d["nomodel_gap"]
            line = (f"  {t:9s} {d['env']} NM gap {g['mean']:.3f} [{g['lo']:.3f},{g['hi']:.3f}] vs {g['best']}" if g
                    else f"  {t:9s} {d['env']} NM gap n/a")
            for r, x in d["recipes"].items():
                if x:
                    line += (f" | {r} prior {x['prior_mean_two_sided']:.3f} [{x['prior_ci'][0]:.3f},{x['prior_ci'][1]:.3f}]"
                             f" pH {x['p_prior_holm']:.3g} om {x['oracle_mask_regret']:.3f}")
            print(line, "QUAL" if d["qualifies"] else "")
    print("stressed suite:", out["stressed_suite_summary"])
    print("P2b:", {k: stress[k] for k in ("verdict_cells", "verdict_unchanged_frac", "recipe_tau_min",
                                         "recipe_tau_mean", "model_tau_min", "pass", "pass_incl_model_rankings")})
    print("missing arms:", len(missing), "nonfinite ref:", nfo)


def rule_f1b(res, outdir, f1_suite=None):
    """Q1-F1B (D0034): the frozen rule (D0028 + D0029) on the F1b truth, plus the oracle floor against MPC on the
    true F1b dynamics ("mpc_true", tuned): a task is floor-limited (excluded from TTR claims) if the regret of
    MPC(M*_rich) vs mpc_true exceeds eps/3; the identifier-class oracle's regret vs mpc_true and vs M* are reported."""
    J, nf, env, hyper = load_eval(res)
    os.makedirs(outdir, exist_ok=True)
    NS = max(len(v) for v in J.values())
    reg, nm, suite, regd, nmd = evaluate(J, nf, env, 0)
    floor = {}
    for (fam, t) in sorted(env):
        kt = (0, fam, t, "mpc_true", "mpc_true")
        if kt not in J:
            continue
        x = {}
        for m in ("oracle", "oracle_mask", "prior"):
            k = (0, fam, t, "mpc", m)
            if k in J:
                d, n = paired(J, k, kt)
                mu, lo, hi = tci(d)
                x[m] = dict(regret=max(mu, 0.0), mean=mu, ci=[lo, hi], n=n)
        x["J_mpc_true"] = float(np.mean(list(J[kt].values())))
        x["floor_limited"] = bool(x.get("oracle", {}).get("regret", np.inf) > EPS / 3)
        floor[f"{fam}/{t}"] = x
        reg.append(dict(stress=0, family=fam, task=t, env=env[(fam, t)], recipe="mpc", model="oracle_vs_mpc_true",
                        n_seeds=x["oracle"]["n"], J_model=np.nan, J_oracle=x["J_mpc_true"],
                        regret=x["oracle"]["regret"], mean_rel_diff=x["oracle"]["mean"], ci_lo=x["oracle"]["ci"][0],
                        ci_hi=x["oracle"]["ci"][1], nonfinite_eps=nf[kt]))
    for fam, s_ in suite.items():
        s_["floor_limited_mpc_true"] = [t for t in s_["in_envelope"] + s_["extrapolation"]
                                        if floor.get(f"{fam}/{t}", {}).get("floor_limited")]
        s_["ttr_tasks"] = [t for t in s_["ttr_tasks"] if t not in s_["floor_limited_mpc_true"]]
        s_["family_kept_for_ttr"] = bool(s_["ttr_tasks"])
        for t, d in s_["detail"].items():
            d["oracle_floor_vs_mpc_true"] = floor.get(f"{fam}/{t}")
    wcsv(os.path.join(outdir, "regret_table.csv"), reg)
    wcsv(os.path.join(outdir, "nomodel_vs_oracle.csv"), nm)
    groups = defaultdict(list)
    for (f, t, r, m), x in regd.items():
        if m == "oracle":
            continue
        groups[(f, t, r, m.split("_")[0] if m.startswith("pert") else m)].append(x["regret"])
    curves = []
    for (f, t, r, g), v in sorted(groups.items()):
        row = dict(family=f, task=t, env=env[(f, t)], recipe=r, model_group=g, n_models=len(v))
        for e in (0.05, 0.1, 0.2, 0.3):
            row[f"ready_frac_eps{e}"] = float(np.mean(np.array(v) <= e))
        curves.append(row)
    wcsv(os.path.join(outdir, "readiness_curves.csv"), curves)
    arms = [x for k, x in regd.items() if k[3] != "oracle"]
    clip = dict(frac_arms_mean_negative_clipped=float(np.mean([x["mean"] < 0 for x in arms])),
                frac_paired_seed_diffs_negative=float(np.mean([x["frac_seed_neg"] for x in arms])), n_arms=len(arms))
    clip_by_recipe = {r: float(np.mean([x["mean"] < 0 for k, x in regd.items() if k[2] == r and k[3] != "oracle"]))
                      for r in sorted({k[2] for k in regd})}
    changes = {}
    if f1_suite and os.path.exists(f1_suite):
        f1 = json.load(open(f1_suite))["suite_summary"]
        for fam, s_ in suite.items():
            a, b = set(f1[fam]["in_envelope"]), set(s_["in_envelope"])
            ae, be = set(f1[fam]["extrapolation"]), set(s_["extrapolation"])
            changes[fam] = dict(F1_in=sorted(a), F1b_in=sorted(b), added=sorted(b - a), removed=sorted(a - b),
                                F1_ex=sorted(ae), F1b_ex=sorted(be), F1_ttr=f1[fam].get("ttr_tasks"),
                                F1b_ttr=s_["ttr_tasks"])
    exp_missing = []
    for (f, t) in env:
        for r in ("lqr", "mpc"):
            for m in ["oracle", "oracle_mask", "prior"] + [f"pert{L}_{d}" for L in (25, 50, 100) for d in range(5)]:
                if len(J.get((0, f, t, r, m), {})) < NS:
                    exp_missing.append(f"{f}/{t}/{r}/{m}")
        for r, m in (("nomodel", "nomodel"), ("mpc_true", "mpc_true")):
            if len(J.get((0, f, t, r, m), {})) < NS:
                exp_missing.append(f"{f}/{t}/{r}/{m}")
    out = dict(truth="F1b", decision="D0034", rule=json.load(open(FROZEN_PATH))["suite_rule"],
               amendment="D0029: seeds 100-119; Holm over task x primary recipe per family (alpha_FW 0.05) on both "
                         "conditions (in-envelope / extrapolation sets separately); oracle floor: floor-limited if "
                         "MPC(M*_rich) regret vs MPC on the true F1b dynamics (mpc_true, tuned) > eps/3 (excluded "
                         "from TTR claims); identifier-class (oracle_mask) regret vs M* also reported",
               eps=EPS, primary=list(PRIMARY), n_eval_seeds=NS,
               suite_summary={f: dict(in_envelope=s_["in_envelope"], extrapolation=s_["extrapolation"],
                                      ttr_tasks=s_["ttr_tasks"], floor_limited=s_["floor_limited_mpc_true"],
                                      family_kept_for_ttr=s_["family_kept_for_ttr"],
                                      in_envelope_uncorrected=s_["in_envelope_uncorrected"])
                              for f, s_ in suite.items()},
               oracle_floor=floor, membership_vs_F1=changes, clipping=clip, clipping_by_recipe=clip_by_recipe,
               missing_arms=exp_missing, suite=suite,
               hyperparameters={"/".join(map(str, k)): v for k, v in sorted(hyper.items())})
    json.dump(out, open(os.path.join(outdir, "suite_result.json"), "w"), indent=1, default=float)
    for f, s_ in suite.items():
        print(f"== {f}: in={s_['in_envelope']} ex={s_['extrapolation']} ttr={s_['ttr_tasks']} "
              f"floor={s_['floor_limited_mpc_true']} unc={s_['in_envelope_uncorrected']}")
        for t, d in s_["detail"].items():
            g = d["nomodel_gap"]
            line = f"  {t:9s} {d['env']} NM {g['mean']:.3f} [{g['lo']:.3f},{g['hi']:.3f}] vs {g['best']}" if g else t
            for r, x in d["recipes"].items():
                if x:
                    line += (f" | {r} prior {x['prior_mean_two_sided']:.3f} [{x['prior_ci'][0]:.3f},"
                             f"{x['prior_ci'][1]:.3f}] pH {x['p_prior_holm']:.2g} om {x['oracle_mask_regret']:.3f}")
            fl = d.get("oracle_floor_vs_mpc_true")
            if fl:
                line += (f" | M*vsTrue {fl['oracle']['mean']:.3f} [{fl['oracle']['ci'][0]:.3f},{fl['oracle']['ci'][1]:.3f}]"
                         f" mask {fl.get('oracle_mask', {}).get('mean', np.nan):.3f}")
            print(line, "QUAL" if d["qualifies"] else "")
    print("clip", clip, "missing", len(exp_missing))
    print("changes", json.dumps(changes))


def freeze_f1b(res, out):
    """Q1-F1B wave A -> frozen MPC / mpc_true hyperparameters (grid 10 x 10 x tune seeds + any edge extensions)."""
    rows = rows_of(res, "tune_*.csv")
    cost = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        k = (r["family"], r["task"], r["recipe"])
        cost[k][(float(r["h1"]), float(r["h2"]))][int(r["seed"])] = \
            float(r["cost"]) if r["nonfinite"] == "False" else np.inf
    doc = defaultdict(lambda: defaultdict(dict))
    for (fam, t, rec), g in sorted(cost.items()):
        mean = {hh: float(np.mean(list(v.values()))) for hh, v in g.items() if len(v) == 2}
        if not mean:
            print("incomplete", rec, fam, t)
            continue
        best = min(mean, key=mean.get)
        H1, H2 = sorted({hh[0] for hh in g}), sorted({hh[1] for hh in g})
        edge = [nm for nm, val, ax in (("effort", best[0], H1), ("dist_gain", best[1], H2)) if val in (ax[0], ax[-1])]
        doc[rec][fam][t] = dict(h=list(best), best_cost=mean[best], budget_truth_evals=sum(map(len, g.values())),
                                n_points=len(g), complete=len(mean) >= 100, edge=edge,
                                saturated_dist_gain=bool("dist_gain" in edge and best[1] >= 3.0),
                                range_effort=[H1[0], H1[-1]], range_dist_gain=[H2[0], H2[-1]],
                                grid_cost={f"{a:.6g},{b:.6g}": m for (a, b), m in sorted(mean.items())})
    full = dict(status="FROZEN by worker q1b (Q1-F1B) before the F1b evaluation wave",
                truth="F1b", protocol="M*_rich(F1b) controlling F1b (mpc) / true-dynamics MPC (mpc_true), tune seeds "
                "1000/1001, control.HYPER['mpc'] log grid 10x10 (200 truth evals); edge optima extended >= 1 decade",
                **{k: v for k, v in doc.items()})
    json.dump(full, open(out, "w"), indent=1)
    for rec, d in doc.items():
        for fam, dd in d.items():
            for t, x in dd.items():
                print(rec, fam, t, np.round(x["h"], 4).tolist(), x["edge"], x["budget_truth_evals"], x["complete"])


FROZEN_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "docs", "experiments", "MVE-Q1", "frozen_tasks.json")


if __name__ == "__main__":
    if sys.argv[1] == "freeze_f1b":
        freeze_f1b(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "rule_f1b":
        rule_f1b(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
    else:
        {"freeze": freeze, "rule": rule}[sys.argv[1]](sys.argv[2], sys.argv[3])
