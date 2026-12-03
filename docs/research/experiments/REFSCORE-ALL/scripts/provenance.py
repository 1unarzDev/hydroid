"""Write ../provenance.json."""
import glob
import hashlib
import json
import os
import subprocess

D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H = os.path.expanduser("~/hydroid")
CL = os.path.expanduser("~/.cache/marine-runs/2026-12/hydroid/cluster/hydroid-refall-1")
EXP = os.path.dirname(D)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def sh(*a):
    return subprocess.run(a, cwd=H, capture_output=True, text=True).stdout.strip()


st = json.load(open(f"{CL}/results/_status.json")) if os.path.exists(f"{CL}/results/_status.json") else {}
walls = []
for f in glob.glob(f"{CL}/results/*/metrics.json"):
    m = json.load(open(f))
    if "hyd_run_s" in m:
        walls.append(m["hyd_run_s"])
inputs = {p: sha(f"{EXP}/{p}") for p in ("Q2-F1B/results_regret.csv", "Q2-F1B/c2b/results_regret.csv",
                                         "P3-T3/exploratory/results_regret.csv", "REV-LOCAL/raw/refs.jsonl",
                                         "Q1-F1B/recipe_hyper.json")}
for p in ("stored_runs.json", "core_stored.json", "coreeval_cells.json", "cells_refall1.json"):
    inputs[f"REFSCORE-ALL/raw/{p}"] = sha(f"{D}/raw/{p}")
prov = dict(
    experiment="REFSCORE-ALL", worker="refscore-all", date="2026-12-02",
    git_sha=sh("git", "rev-parse", "HEAD"), git_dirty=bool(sh("git", "status", "--porcelain", "hydroid")),
    plan_sha256=open(f"{D}/plan_freeze.sha256").read().split()[0], plan_commit="a6c4ce1",
    truth_tier={"F1b sets": "F1b", "T3 sets": "F1b:crossflow=0 on T3 draws (factory:hydroid.truth.t3_rov:draw)"},
    vehicle_set_hash={"F1b (GEN-V1 aligned)": "b8d2f124c9c31274", "T3": "t3_rov draws (no set hash recorded upstream)"},
    seeds={"F1b_0-19": [0, 19], "F1b_200-219": [200, 219], "R1a": [500, 519], "CORE-TTR": [600, 619],
           "T3_400-419": [400, 419], "T3_440-459": [440, 459], "pilot (DEV)": [1000]},
    code={"runner": "hydroid/design/refall_runner.py (new)", "hyper": "hydroid/design/refall_q1f1b_hyper.json (copy of Q1-F1B recipe_hyper.json)",
          "scripts": sorted(os.path.basename(p) for p in glob.glob(f"{D}/scripts/*.py"))},
    cluster=dict(campaign="hydroid-refall-1", jobs=141, status=st.get("counts", st) if isinstance(st, dict) else None,
                 job_hours=round(sum(walls) / 3600, 2), n_metrics=len(walls)),
    cost=dict(cap_usd=0.60, estimate_usd="job-h x $0.0024/core-h + box fixed; see REPORT",
              ledger_project_crane_before_usd=46.42),
    inputs_sha256_16=inputs,
    reused="REV-LOCAL refs.jsonl J_raw / J_san for seeds 0-19, 200-219 (same procedure, already reported)")
json.dump(prov, open(f"{D}/provenance.json", "w"), indent=1)
print(json.dumps(prov["cluster"]))
