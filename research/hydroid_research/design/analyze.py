"""Q2-BUILD pilot analysis: summary tables with seed-bootstrap CIs, paired ratios, time-to-target, invariants.

python -m hydroid_research.design.analyze --dir docs/experiments/Q2-BUILD [--no-determinism]
Exploratory: no pass/fail is claimed (the frozen Q1 task suite and epsilon do not exist yet).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np

BASELINES = ["protocol", "multisine", "random", "ljung_D", "ljung_HR", "rhD", "rhD_HR"]
C2S = ["c2", "c2_noHR", "c2_nolag", "c2_la", "c2_bias"]
METRICS = ["hr_err", "a_hr", "logdet", "perr", "regret", "dJ_raw"]
TS = (300.0, 600.0, 900.0)
B = 2000


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (ValueError, TypeError):
                pass
    return rows


def boot_ci(x, fn=np.mean, rng=None):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = rng or np.random.default_rng(0)
    bs = [fn(x[rng.integers(0, len(x), len(x))]) for _ in range(B)]
    return float(fn(x)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def geo(x):
    return float(np.exp(np.mean(np.log(np.maximum(x, 1e-12)))))


def summarize(grid):
    by = defaultdict(dict)       # (fam, arena, arm, t) -> seed -> row
    for r in grid:
        by[(r["fam"], r["arena"], r["arm"], r["t"])][int(r["seed"])] = r
    cells = sorted({(r["fam"], r["arena"]) for r in grid})
    arms = sorted({r["arm"] for r in grid if r["arm"] != "prior"})
    table, ratios, ttt = [], [], []
    for fam, an in cells:
        for t in TS:
            for arm in arms:
                d = by.get((fam, an, arm, t), {})
                if not d:
                    continue
                row = dict(fam=fam, arena=an, arm=arm, t=t, n_seeds=len(d))
                for m in METRICS:
                    vals = [d[s][m] for s in sorted(d)]
                    if m in ("hr_err", "a_hr", "regret"):
                        g, lo, hi = boot_ci(np.maximum(vals, 1e-12), geo) if np.all(np.isfinite(vals)) else (np.nan,) * 3
                        row[f"{m}_geo"], row[f"{m}_lo"], row[f"{m}_hi"] = g, lo, hi
                    else:
                        row[f"{m}_mean"], row[f"{m}_lo"], row[f"{m}_hi"] = boot_ci(vals)
                table.append(row)
            # paired ratios baseline / c2-variant (same truth per seed); > 1 means the c2 variant is better
            for c in C2S + ["oracle"]:
                dc = by.get((fam, an, c, t), {})
                for arm in arms:
                    if arm == c:
                        continue
                    da = by.get((fam, an, arm, t), {})
                    seeds = sorted(set(dc) & set(da))
                    if not seeds:
                        continue
                    for m in ("hr_err", "a_hr", "regret"):
                        r_ = [max(da[s][m], 1e-12) / max(dc[s][m], 1e-12) for s in seeds]
                        if not np.all(np.isfinite(r_)):
                            continue
                        g, lo, hi = boot_ci(r_, geo)
                        ratios.append(dict(fam=fam, arena=an, t=t, ours=c, vs=arm, metric=m, ratio_geo=g, lo=lo, hi=hi,
                                           n=len(seeds)))
        # time to target: first grid time where the metric reaches the protocol's median value at 900 s
        for m in ("a_hr", "hr_err"):
            prot = by.get((fam, an, "protocol", 900.0), {})
            if not prot:
                continue
            target = float(np.median([prot[s][m] for s in prot]))
            ts = sorted({r["t"] for r in grid if r["fam"] == fam and r["arena"] == an and r["arm"] != "prior"})
            for arm in arms:
                T_ = []
                for s in sorted(prot):
                    hit = [t for t in ts if (fam, an, arm, t) in by and s in by[(fam, an, arm, t)]
                           and by[(fam, an, arm, t)][s][m] <= target]
                    T_.append(min(hit) if hit else np.inf)
                ttt.append(dict(fam=fam, arena=an, metric=m, target=target, arm=arm,
                                T_median=float(np.median(T_)), n_reached=int(np.sum(np.isfinite(T_))), n=len(T_)))
    return table, ratios, ttt


def headroom(table):
    """Per cell and time: best non-oracle baseline (lowest geometric-mean hr_err / a_hr / regret), and ratios of it
    to oracle and to c2 (> 1 = oracle / c2 better)."""
    out = []
    idx = {(r["fam"], r["arena"], r["arm"], r["t"]): r for r in table}
    for fam, an, t in sorted({(r["fam"], r["arena"], r["t"]) for r in table}):
        for m in ("hr_err", "a_hr", "regret"):
            cand = [(idx[(fam, an, a, t)][f"{m}_geo"], a) for a in BASELINES if (fam, an, a, t) in idx
                    and np.isfinite(idx[(fam, an, a, t)][f"{m}_geo"])]
            if not cand:
                continue
            best, ba = min(cand)
            row = dict(fam=fam, arena=an, t=t, metric=m, best_baseline=ba, best_val=best)
            for o in ["oracle"] + C2S:
                if (fam, an, o, t) in idx:
                    row[f"{o}_val"] = idx[(fam, an, o, t)][f"{m}_geo"]
                    row[f"best_over_{o}"] = best / max(idx[(fam, an, o, t)][f"{m}_geo"], 1e-12)
            out.append(row)
    return out


def write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def invariants(d, steps, grid, dec, prov, determinism=True, source="nominal", checks=None):
    from . import run as R
    diag = {}
    inc = defaultdict(float)
    for r in steps:
        k = (r["fam"], r["arena"], int(r["seed"]), r["arm"])
        inc[k] = max(inc[k], r["incidents"])
    diag["boundary_incidents_total"] = int(sum(inc.values()))
    diag["zero_boundary_violations"] = diag["boundary_incidents_total"] == 0
    budget = prov["budget_s"]
    gt = defaultdict(set)
    over = []
    for r in grid:
        if r["arm"] in ("prior", "phi_star_mask"):
            continue
        gt[(r["fam"], r["arena"], int(r["seed"]), r["arm"])].add(r["t"])
    grids = {tuple(sorted(v)) for v in gt.values()}
    last = defaultdict(float)
    for r in steps:
        k = (r["fam"], r["arena"], int(r["seed"]), r["arm"])
        last[k] = max(last[k], r["t"])
    # every credited metric uses only primitives completed by the grid time (checked from steps)
    credited_ok = True
    st_by = defaultdict(list)
    for r in steps:
        st_by[(r["fam"], r["arena"], int(r["seed"]), r["arm"])].append(r)
    for r in grid:
        if r["arm"] in ("prior", "phi_star_mask"):
            continue
        k = (r["fam"], r["arena"], int(r["seed"]), r["arm"])
        n = int(r["n_prims"])
        srow = st_by[k][n]
        if srow["t"] > r["t"] + 1e-9:
            credited_ok = False
    diag["equal_water_time_budget"] = dict(budget_s=budget, identical_grid_all_runs=len(grids) == 1,
                                           grid_max_s=max(max(g) for g in grids),
                                           credited_only_completed_by_grid_time=credited_ok,
                                           runs=len(gt),
                                           max_last_completion_s=float(max(last.values())),
                                           note="a primitive completing after the budget is executed but never "
                                                "credited (fixed arms schedule on prior-predicted cost)")
    dt = np.array([r["dec_s"] for r in dec])
    per = defaultdict(list)
    for r in dec:
        per[(r["fam"], r["arm"])].append(r["dec_s"])
    diag["decision_latency"] = dict(charged_s=prov["L_dec_s"], measured_p50=float(np.median(dt)),
                                    measured_p95=float(np.percentile(dt, 95)),
                                    measured_p99=float(np.percentile(dt, 99)), measured_max=float(dt.max()),
                                    charged_covers_p99=bool(np.percentile(dt, 99) <= prov["L_dec_s"]),
                                    per_family_arm={f"{k[0]}/{k[1]}": dict(p50=float(np.median(v)),
                                                                          p95=float(np.percentile(v, 95)), n=len(v))
                                                    for k, v in sorted(per.items())})
    if determinism:
        res = {}
        checks = checks or [("rov", "pool18x12", 1, "c2", None), ("cat", "basin40x25", 2, "random", None),
                            ("torpedo", "basin40x25", 0, "ljung_HR", None)]
        for fam, an, seed, arm, h in checks:
            from . import baselines as BL
            cell = R.Cell(fam, an, seed, source=source)
            a = BL.make_arm(arm, cell.truth, cell.card, h)
            log, _, _ = R.run_arm(cell, a, budget)
            ref = [r for r in steps if r["fam"] == fam and r["arena"] == an and int(r["seed"]) == seed
                   and r["arm"] == arm]
            same = len(ref) == len(log) and all(r["prim"] == l["prim"] and abs(r["t"] - l["t"]) < 1e-6 and
                                                 abs(r["hr_err"] - l["hr_err"]) <= 1e-9 * max(1, abs(l["hr_err"]))
                                                 for r, l in zip(ref, log))
            res[f"{fam}/{an}/s{seed}/{arm}"] = bool(same)
        diag["determinism_rerun_matches_csv"] = res
    diag["truth_tier"] = prov["truth_tier"]
    return diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--no-determinism", action="store_true")
    a = ap.parse_args()
    grid = load(os.path.join(a.dir, "results_grid.csv"))
    steps = load(os.path.join(a.dir, "results_steps.csv"))
    dec = load(os.path.join(a.dir, "decision_times.csv"))
    prov = json.load(open(os.path.join(a.dir, "provenance.json")))
    table, ratios, ttt = summarize(grid)
    write_csv(os.path.join(a.dir, "summary.csv"), table)
    write_csv(os.path.join(a.dir, "ratios.csv"), ratios)
    write_csv(os.path.join(a.dir, "time_to_target.csv"), ttt)
    hr = headroom(table)
    write_csv(os.path.join(a.dir, "headroom.csv"), hr)
    diag = invariants(a.dir, steps, grid, dec, prov, determinism=not a.no_determinism)
    with open(os.path.join(a.dir, "diagnostics.json"), "w") as f:
        json.dump(diag, f, indent=1)
    print(json.dumps({k: v for k, v in diag.items() if k != "decision_latency"}, indent=1))
    print("latency", {k: diag["decision_latency"][k] for k in ("measured_p50", "measured_p95", "measured_p99",
                                                                 "charged_covers_p99")})


if __name__ == "__main__":
    main()
