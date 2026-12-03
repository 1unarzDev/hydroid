"""MVE-Q1 analysis: regret table, pass rule (mve.md Q1 row), no-model comparison.

Usage: python -m hydroid_research.bench.q1_analyze OUTDIR --eps 0.10
Reads OUTDIR/episodes_*.csv, writes regret_table.csv, pass_rule.json, nomodel_vs_oracle.csv.

Regret of model M on task tau, recipe r (paired over evaluation seeds s):
    d_s = (J_s(K_r(M)) - J_s(K_r(M*))) / mean_s J_s(K_r(M*)),   regret = [mean_s d_s]^+, 95 % t-CI on mean_s d_s.
Perturbation levels aggregate the 10 directions: mean, median and max regret across directions.
Pass rule (exactly as mve.md Q1): in each family >= 2 in-envelope tasks with prior regret >= 3 eps and oracle regret
<= eps/3, and the no-model arm not within eps of oracle on those tasks. Oracle regret against M* itself is 0 by
definition, so the oracle condition is also reported against the truth-model controller K_r(f_v) (variant B).
A task qualifies for a family if it qualifies for at least one recipe; per-recipe results are listed.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np
from scipy.stats import t as tdist


def tci(x):
    x = np.asarray(x, float)
    m = x.mean()
    if len(x) < 2:
        return m, np.nan, np.nan
    h = tdist.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return m, m - h, m + h


def load(d):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "episodes_*.csv"))):
        rows += list(csv.DictReader(open(f)))
    J = defaultdict(dict)       # (fam, task, recipe, model) -> {seed: cost}
    env = {}
    bad = defaultdict(int)
    for r in rows:
        k = (r["family"], r["task"], r["recipe"], r["model"])
        J[k][int(r["seed"])] = float(r["cost"]) if r["nonfinite"] == "False" else np.inf
        env[(r["family"], r["task"])] = r["env"]
        bad[k] += r["nonfinite"] == "True"
    return J, env, bad


def rel(J, base, k_m, k_b):
    seeds = sorted(set(J[k_m]) & set(J[k_b]))
    a = np.array([J[k_m][s] for s in seeds])
    b = np.array([J[k_b][s] for s in seeds])
    return (a - b) / np.mean(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--eps", type=float, default=0.10)
    a = ap.parse_args()
    eps = a.eps
    J, env, bad = load(a.out)
    cells = sorted({(f, t, r) for (f, t, r, m) in J if r != "nomodel"})
    table = []
    summary = defaultdict(dict)
    for f, t, r in cells:
        ko = (f, t, r, "oracle")
        if ko not in J:
            continue
        jo = np.mean(list(J[ko].values()))
        models = sorted({m for (ff, tt, rr, m) in J if (ff, tt, rr) == (f, t, r)})
        groups = defaultdict(list)
        for m in models:
            d = rel(J, None, (f, t, r, m), ko)
            mean, lo, hi = tci(d)
            grp = m.split("_")[0]
            groups[grp].append(max(mean, 0.0) if np.isfinite(mean) else np.inf)
            if not m.startswith("pert"):
                table.append(dict(family=f, task=t, env=env[(f, t)], recipe=r, model=m, J_oracle=jo,
                                  regret=max(mean, 0) if np.isfinite(mean) else np.inf, mean_rel_diff=mean,
                                  ci_lo=lo, ci_hi=hi, n_dirs=1, nonfinite_eps=bad[(f, t, r, m)]))
        for grp, vals in groups.items():
            if grp.startswith("pert"):
                v = np.array(vals)
                table.append(dict(family=f, task=t, env=env[(f, t)], recipe=r, model=grp, J_oracle=jo,
                                  regret=float(np.mean(v)), mean_rel_diff=float(np.median(v)), ci_lo=float(v.min()),
                                  ci_hi=float(v.max()), n_dirs=len(v),
                                  nonfinite_eps=sum(bad[(f, t, r, m)] for m in models if m.startswith(grp + "_"))))
        # variant B of the oracle condition: identifier-class oracle vs the rich M* (or truth if absent)
        kt = (f, t, r, "oracle_mask") if (f, t, r, "oracle_mask") in J else (f, t, r, "truth")
        d = rel(J, None, kt, ko) if kt[3] == "oracle_mask" else rel(J, None, ko, kt)
        mB = tci(d)
        pr = [x for x in table if (x["family"], x["task"], x["recipe"], x["model"]) == (f, t, r, "prior")][0]["regret"]
        summary[(f, t)][r] = dict(prior=pr, oracle_vs_truth=max(mB[0], 0.0), oracle_vs_truth_ci=[mB[1], mB[2]],
                                  pert={x["model"]: x["regret"] for x in table
                                        if (x["family"], x["task"], x["recipe"]) == (f, t, r) and
                                        x["model"].startswith("pert")})
    # fraction of (cell, model) pairs with mean dJ < 0 under the rich and the mask anchors
    neg = {}
    for anchor in ("oracle", "oracle_mask"):
        n_neg = n_tot = 0
        for f, t, r in cells:
            ka = (f, t, r, anchor)
            if ka not in J:
                continue
            for m in {m for (ff, tt, rr, m) in J if (ff, tt, rr) == (f, t, r)} - {anchor, "truth", "oracle",
                                                                                   "oracle_mask"}:
                d = rel(J, None, (f, t, r, m), ka)
                n_tot += 1
                n_neg += bool(np.mean(d) < 0)
        neg[anchor] = dict(frac_dJ_negative=n_neg / max(n_tot, 1), n=n_tot)
    # no-model vs oracle (best model-based recipe, paired by seed)
    nm_rows = []
    for (f, t) in sorted(summary):
        kn = (f, t, "nomodel", "nomodel")
        if kn not in J:
            continue
        best = None
        for r in summary[(f, t)]:
            ko = (f, t, r, "oracle")
            jo = np.mean(list(J[ko].values()))
            if best is None or jo < best[1]:
                best = (r, jo)
        r, jo = best
        d = rel(J, None, kn, (f, t, r, "oracle"))
        m, lo, hi = tci(d)
        per = {}
        for rr in summary[(f, t)]:
            dd = rel(J, None, kn, (f, t, rr, "oracle"))
            per[rr] = float(np.mean(dd))
        within = m <= eps
        nm_rows.append(dict(family=f, task=t, env=env[(f, t)], best_oracle_recipe=r, J_best_oracle=jo,
                            J_nomodel=float(np.mean(list(J[kn].values()))), rel_gap=m, ci_lo=lo, ci_hi=hi,
                            within_eps=bool(within), rel_gap_vs_each=json.dumps(per)))
        summary[(f, t)]["_nomodel"] = dict(rel_gap=m, within_eps=bool(within), ci=[lo, hi])
    # pass rule
    fams = sorted({f for f, t in summary})
    rule = {}
    for f in fams:
        qual_A, qual_B, detail = [], [], {}
        for (ff, t), s in summary.items():
            if ff != f or env[(f, t)] != "in":
                continue
            nm_ok = not s.get("_nomodel", {}).get("within_eps", True) if "_nomodel" in s else None
            det = {}
            for r, x in s.items():
                if r.startswith("_"):
                    continue
                A = x["prior"] >= 3 * eps                      # oracle regret vs M* is 0 <= eps/3 by definition
                B = A and x["oracle_vs_truth"] <= eps / 3
                det[r] = dict(prior_regret=x["prior"], oracle_vs_truth=x["oracle_vs_truth"], prior_ge_3eps=bool(A),
                              oracle_vs_truth_le_eps3=bool(x["oracle_vs_truth"] <= eps / 3))
                if A and nm_ok:
                    qual_A.append((t, r))
                if B and nm_ok:
                    qual_B.append((t, r))
            det["_nomodel_not_within_eps"] = nm_ok
            detail[t] = det
        tA = sorted({t for t, r in qual_A})
        tB = sorted({t for t, r in qual_B})
        rule[f] = dict(qualifying_tasks_A=tA, qualifying_tasks_B=tB, pass_A=len(tA) >= 2, pass_B=len(tB) >= 2,
                       qualifying_task_recipe_A=qual_A, detail=detail)
    out = dict(eps=eps, rule="per family >= 2 in-envelope tasks with prior regret >= 3 eps and oracle <= eps/3; "
                             "no-model arm not within eps of oracle on those tasks",
               variant_A="oracle regret vs M* (0 by definition)",
               variant_B="identifier-class (mask) oracle regret vs the rich M*",
               families=rule, dJ_negative=neg, pass_A=all(r["pass_A"] for r in rule.values()),
               pass_B=all(r["pass_B"] for r in rule.values()))
    with open(os.path.join(a.out, "regret_table.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    with open(os.path.join(a.out, "nomodel_vs_oracle.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(nm_rows[0]))
        w.writeheader()
        w.writerows(nm_rows)
    json.dump(out, open(os.path.join(a.out, "pass_rule.json"), "w"), indent=1, default=float)
    # console summary
    print(f"eps = {eps}")
    for (f, t), s in sorted(summary.items()):
        line = f"{f:8s} {t:10s} {env[(f, t)]}"
        for r in ("ctpid", "lqr", "mpc"):
            if r in s:
                x = s[r]
                p = x["pert"]
                line += (f" | {r}: prior {x['prior']:.3g} p25 {p.get('pert25', np.nan):.3g} p50 {p.get('pert50', np.nan):.3g}"
                         f" p100 {p.get('pert100', np.nan):.3g} oB {x['oracle_vs_truth']:.3g}")
        if "_nomodel" in s:
            line += f" | NM gap {s['_nomodel']['rel_gap']:.3g}"
        print(line)
    print("dJ<0 fractions:", neg)
    for f, r in rule.items():
        print(f, "A:", r["qualifying_tasks_A"], r["pass_A"], " B:", r["qualifying_tasks_B"], r["pass_B"])


if __name__ == "__main__":
    main()
