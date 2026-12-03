"""T3-FLOOR-CONF (owner priority 2, 2026-12-02): confirmatory replication of the post-hoc AUDIT headline
"identifier class + prior-informed constraints (identifier+P) beats M* on T3 step" on FRESH seeds 480-499.

Pre-registered plan: docs/experiments/T3-FLOOR-CONF/analysis_plan.json (committed alone before any non-DEV run).
Compute = structsel.run_audit UNCHANGED (cluster runner hydroid_research.design.structsel, cell kind "audit");
floors = structsel.analyze_audit UNCHANGED; this module only builds cells and adds the pre-registered seed bootstrap.

  python -m hydroid_research.design.t3floor cells   --out /tmp/t3floor/cells.json
  python -m hydroid_research.design.t3floor submit  --cells C --campaign hydroid-t3floor-1 [--go]
  python -m hydroid_research.design.t3floor analyze --res RESULTS_DIR
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

SEEDS = list(range(480, 500))
MODEL = "oracle_mask_san"                   # identifier+P (AUDIT "_san" variant of the identifier class)
PRIMARY = (("step", "lqr"), ("step", "mpc"))
B = 10000
BOOT_SEED = 7
HYD = os.path.expanduser("~/hydroid")
EXP = os.path.join(HYD, "docs", "experiments", "T3-FLOOR-CONF")


def cells(out, seeds=SEEDS):
    cs = [dict(kind="audit", seed=int(s), tag=f"audit_s{s}", est=1500) for s in seeds]
    json.dump(cs, open(out, "w"), indent=1)
    return len(cs)


def boot_ci(x, B=B, seed=BOOT_SEED):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    bs = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)])
    return [float(x.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]


def boot_ratio_ci(a, b, B=B, seed=BOOT_SEED):
    """Sensitivity: resample the normaliser too, floor = mean(a - b) / mean(b) per bootstrap draw."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(B):
        ii = rng.integers(0, len(a), len(a))
        bs.append((a[ii] - b[ii]).mean() / b[ii].mean())
    return [float((a - b).mean() / b.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]


def rule(lo, hi):
    return "CONFIRMED" if hi < 0 else ("NOT CONFIRMED" if lo > 0 else "INCONCLUSIVE")


def analyze(res_dir, exp=EXP):
    import csv
    import glob
    from . import structsel as SS
    au = SS.analyze_audit(res_dir, os.path.join(exp, "audit_floors.json"))
    # raw per-seed costs for the ratio sensitivity
    J = {}
    for f in glob.glob(os.path.join(res_dir, "**", "eval_audit_*.csv"), recursive=True):
        for r in csv.DictReader(open(f)):
            J.setdefault((r["task"], r["recipe"], r["model"]), {})[int(r["seed"])] = (float(r["cost"]),
                                                                                     r["nonfinite"] == "True")
    out = dict(model=MODEL, seeds_expected=SEEDS, tests={}, secondary={})
    for t, rc in PRIMARY:
        fl = au["floors"].get(f"{t}/{rc}/{MODEL}")
        if fl is None:
            out["tests"][f"{t}/{rc}"] = dict(error="missing")
            continue
        ps = {int(k): (np.inf if v is None else v) for k, v in fl["per_seed"].items()}
        ss = sorted(ps)
        nonfin = [s for s in ss if J[(t, rc, MODEL)][s][1] or not np.isfinite(ps[s])]
        x = np.array([np.inf if s in nonfin else ps[s] for s in ss])
        ci = boot_ci(x) if np.all(np.isfinite(x)) else [float(np.mean(x)), float("nan"), float("inf")]
        if not np.all(np.isfinite(x)):
            lo_fin = boot_ci(x[np.isfinite(x)])[1] if np.isfinite(x).sum() > 1 else float("nan")
            ci[1] = lo_fin                       # +inf seeds only raise the mean: lower bound of the finite seeds
        a = np.array([J[(t, rc, MODEL)][s][0] for s in ss])
        b = np.array([J[(t, rc, "oracle")][s][0] for s in ss])
        out["tests"][f"{t}/{rc}"] = dict(
            n=len(ss), seeds=ss, n_nonfinite=len(nonfin), nonfinite_seeds=nonfin, mean_floor=ci[0],
            boot_ci95=ci[1:], verdict=rule(ci[1], ci[2]), audit_t_ci=fl["finite_ci"], median=float(np.median(x)),
            n_below_0=int(np.sum(x < 0)), per_seed=dict(zip(map(str, ss), x.tolist())),
            sensitivity_ratio_boot=boot_ratio_ci(a, b) if not nonfin else None)
    for k, v in au["floors"].items():
        if not k.endswith(f"/{MODEL}") or tuple(k.split("/")[:2]) not in PRIMARY:
            out["secondary"][k] = {kk: v[kk] for kk in ("n", "n_nonfinite", "finite_mean", "finite_ci", "finite_median")}
    json.dump(out, open(os.path.join(exp, "results.json"), "w"), indent=1, default=float)
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cells", "submit", "analyze"])
    ap.add_argument("--out")
    ap.add_argument("--cells")
    ap.add_argument("--campaign")
    ap.add_argument("--est", type=int, default=1500)
    ap.add_argument("--mem-gb", type=float, default=3.0)
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--res")
    a = ap.parse_args(argv)
    if a.mode == "cells":
        print(cells(a.out))
    elif a.mode == "submit":
        from . import p3t3 as P3
        return P3.submit(a.cells, a.campaign, "hydroid_research.design.structsel", a.est, a.mem_gb,
                         "hydroid T3-FLOOR-CONF: confirmatory identifier+P vs M* floors (AUDIT code, frozen) on fresh "
                         "T3 seeds 480-499", a.go)
    else:
        o = analyze(a.res)
        print(json.dumps({k: {kk: v.get(kk) for kk in ("n", "n_nonfinite", "mean_floor", "boot_ci95", "verdict")}
                          for k, v in o["tests"].items()}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
