"""Read-only loaders for the RESULTS figures. Every value plotted comes from these source files."""
import csv, json, os
from collections import defaultdict
import numpy as np

EXP = os.path.expanduser("~/hydroid/docs/experiments")
SRC = {
    "q2_regret": f"{EXP}/Q2-F1B/results_regret.csv",            # F1b seeds 0-19
    "q2_prior": f"{EXP}/Q2-F1B/results_prior.csv",
    "q2_curves": f"{EXP}/Q2-F1B/readiness_curves.csv",
    "q2_analysis": f"{EXP}/Q2-F1B/analysis.json",
    "c2b_regret": f"{EXP}/Q2-F1B/c2b/results_regret.csv",       # F1b seeds 200-219
    "c2b_prior": f"{EXP}/Q2-F1B/c2b/results_prior.csv",
    "c2b_curves": f"{EXP}/Q2-F1B/c2b/readiness_curves.csv",
    "t3x_regret": f"{EXP}/P3-T3/exploratory/results_regret.csv",  # T3 seeds 400-419
    "runs_a": f"{EXP}/REV-WAVES/runs_a.json",                   # R1a/R1b/R2 per-run traces
    "analysis_rev": f"{EXP}/REV-WAVES/analysis_rev.json",
    "stored": f"{EXP}/REV-LOCAL/stored_results.json",
    "p3_proj": f"{EXP}/P3-T3/q1_t3_proj.json",
    "p3_struct": f"{EXP}/P3-T3/struct_t3.json",
    "structsel": f"{EXP}/STRUCT-SEL/analysis_structsel.json",
    "audit": f"{EXP}/AUDIT-CARDS/audit.json",
}


def jload(key):
    with open(SRC[key]) as f:
        return json.load(f)


def load_csv_runs(key, col="lqr", tmax=900.0):
    """{(arm, seed): (t array, regret array)} from a results_regret.csv (same rule as REV-LOCAL stored.py)."""
    runs = defaultdict(list)
    with open(SRC[key]) as f:
        for r in csv.DictReader(f):
            t = float(r["t"])
            if t > tmax + 1e-9:
                continue
            runs[(r["arm"], int(r["seed"]))].append((t, float(r[col])))
    out = {}
    for k, v in runs.items():
        v.sort()
        out[k] = (np.array([x[0] for x in v]), np.array([x[1] for x in v]))
    return out


def load_rev(rev, sanitize="prior", reg="reg"):
    """{(arm, seed): (t, regret)} from REV-WAVES runs_a.json for one revision wave."""
    d = jload("runs_a")["runs"]
    out = {}
    for v in d.values():
        if v["rev"] != rev or v["card_sanitize"] != sanitize:
            continue
        out[(v["arm"], int(v["seed"]))] = (np.array(v["t"], float), np.array(v[reg], float))
    return out


def hold_on_grid(t, r, grid):
    """Regret of the current card (last completion <= g), NaN after the run's last completion."""
    idx = np.searchsorted(t, grid, side="right") - 1
    y = r[np.clip(idx, 0, None)].astype(float)
    y[idx < 0] = np.nan
    y[grid > t[-1] + 1e-9] = np.nan
    return y


def ttr(t, r, e):
    k = np.nonzero(r <= e)[0]
    return float(t[k[0]]) if len(k) else np.inf


def km_ready(runs, arm, seeds, e, grid):
    T = np.array([ttr(*runs[(arm, s)], e) for s in seeds])
    return np.array([(T <= g).mean() for g in grid]), T


def final_at(t, r, B):
    k = np.nonzero(t <= B + 1e-9)[0]
    return float(r[k[-1]])


def write_prov(path, lines):
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
