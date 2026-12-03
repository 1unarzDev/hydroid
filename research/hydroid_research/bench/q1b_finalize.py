"""MVE-Q1b: provenance.json and diagnostics.json.

  python -m hydroid_research.bench.q1b_finalize OUTDIR --cost-before X --cost-after Y --campaigns a,b,...
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import subprocess

import numpy as np

HYD = os.path.expanduser("~/hydroid")
ROOT = os.path.expanduser("~/.cache/marine-runs/2026-12/hydroid/cluster")


def vehicle_hash():
    from hydroid_research import planar as P
    from hydroid_research.gen.perturb import shift_vehicle
    from hydroid_research.bench.q1_cell import STRESS_SPEC
    blob = {}
    for fam in sorted(P.FAMILIES):
        for s in (0, 1):
            v = P.FAMILIES[fam]()
            if s:
                v = shift_vehicle(v, STRESS_SPEC, 0)
            blob[f"{fam}/s{s}"] = {k: np.asarray(x, float).round(12).tolist() for k, x in sorted(v.params.items())}
    return hashlib.sha256(json.dumps(blob, sort_keys=True).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--cost-before", type=float, required=True)
    ap.add_argument("--cost-after", type=float, required=True)
    ap.add_argument("--campaigns", required=True)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    git = lambda *c: subprocess.run(["git", "-C", HYD, *c], capture_output=True, text=True).stdout.strip()
    camps = {}
    for c in a.campaigns.split(","):
        d = os.path.join(ROOT, c)
        st = os.path.join(d, "results", "_status.json")
        commit = open(os.path.join(d, "push", "COMMIT")).read().strip() if os.path.exists(os.path.join(d, "push", "COMMIT")) else None
        wall = []
        for f in glob.glob(os.path.join(d, "results", "*", "metrics.json")):
            m = json.load(open(f))
            if "q1b_wall_s" in m:
                wall.append(m["q1b_wall_s"])
        camps[c] = dict(commit_shipped=commit, status=json.load(open(st)) if os.path.exists(st) else None,
                        n_jobs_with_metrics=len(wall), job_core_hours=round(sum(wall) / 3600, 2))
    fz = json.load(open(os.path.join(HYD, "docs", "experiments", "MVE-Q1", "frozen_tasks.json")))
    prov = dict(experiment="MVE-Q1b", worker="q1b", git_sha=git("rev-parse", "HEAD"),
                dirty=bool(git("status", "--porcelain", "hydroid")), truth_tier="F1-planar",
                vehicle_set_hash=vehicle_hash(), vehicles={"rov": "bluerov2_heavy", "cat": "roboboat_cat",
                                                           "torpedo": "remus100"},
                eval_seeds=fz["amendment_D0029"]["eval_seeds_q1b"], tune_seeds=fz["tune_seeds"],
                stress_spec={"yaw": 3.0, "surge": 3.0}, campaigns=camps,
                cost_usd=dict(before=a.cost_before, after=a.cost_after, delta_project=round(a.cost_after - a.cost_before, 3),
                              note="`research eta -p crane` spent figure is project-wide (other hydroid waves ran "
                                   "concurrently); job_core_hours x ~$2.4/1000 core-h + per-box fixed is this "
                                   "campaign's share. " + a.note),
                frozen_ref="docs/experiments/MVE-Q1/frozen_tasks.json (D0028 + amendment_D0029)",
                mpc_hyper="docs/experiments/MVE-Q1b/mpc_hyper.json")
    json.dump(prov, open(os.path.join(a.out, "provenance.json"), "w"), indent=1)
    diag = json.load(open(os.path.join(a.out, "diagnostics_eval.json")))
    mh = json.load(open(os.path.join(a.out, "mpc_hyper.json")))
    diag["mpc_tuning"] = {f"{s}/{f}/{t}": dict(h=x["h"], edge=x.get("edge"), budget=x.get("budget_truth_evals"),
                                               complete=x.get("complete"))
                          for s in ("s0", "s1") for f, d in mh[s].items() for t, x in d.items()}
    json.dump(diag, open(os.path.join(a.out, "diagnostics.json"), "w"), indent=1, default=float)
    os.remove(os.path.join(a.out, "diagnostics_eval.json"))
    print(json.dumps({k: prov[k] for k in ("git_sha", "dirty", "vehicle_set_hash", "cost_usd")}, indent=1))


if __name__ == "__main__":
    main()
