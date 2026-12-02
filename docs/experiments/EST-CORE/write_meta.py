"""Write provenance.json and diagnostics.json for EST-CORE (run after analyze.py for both tags).
cd ~/hydroid && PYTHONPATH=. ~/.cache/hydroid-venv/bin/python docs/experiments/EST-CORE/write_meta.py"""
import glob
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CL = Path(os.path.expanduser("~/.cache/marine-runs/2026-12/hydroid/cluster"))
CAMPS = ["hydroid-estcore-cov-1", "hydroid-estcore-cov-2", "hydroid-estcore-cov-3"]


def git(*a):
    return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()


def code_hash(paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(open(ROOT / p, "rb").read())
    return h.hexdigest()[:16]


def main():
    secs, njobs = 0.0, 0
    per = {}
    for c in CAMPS:
        s = 0.0
        for f in glob.glob(str(CL / c / "results" / "*" / "metrics.json")):
            try:
                s += float(json.load(open(f)).get("seconds", 0.0))
                njobs += 1
            except Exception:
                pass
        per[c] = round(s / 3600, 2)
        secs += s
    core_h = secs / 3600
    from hydroid import planar as P
    from hydroid.design import run as R
    vh = R.vehicle_hash([P.FAMILIES[f]() for f in ("rov", "cat", "torpedo")])
    code = ["hydroid/est/core.py", "hydroid/est/design_adapter.py", "hydroid/est/core_runner.py", "hydroid/est/oe.py",
            "hydroid/est/logsim.py", "tests/test_est_core.py"]
    prov = dict(experiment="EST-CORE", date=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                worker="est-core", hydroid_git_sha=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")),
                dirty_note="uncommitted (worker does not commit); code hash below", code_sha256_16=code_hash(code),
                code_files=code,
                seeds=dict(cov="20000 + 100*vehicle_index + sd, sd 0-19 (EST-OE item-2 protocol; sd 0-9 = EST-OE seeds)",
                           pseudo_true="29000 + 100*vehicle_index (2400-s log)",
                           k9="rng 16 (hydroid.truth.f1b_run protocol), bootstrap rng 99",
                           bootstrap="default_rng([seed, 77])"),
                campaigns=CAMPS, cluster_core_hours=round(core_h, 2), cluster_core_hours_by_campaign=per,
                cluster_jobs_with_metrics=njobs,
                cost_usd_bounds=[round(core_h * 2.4 / 1000, 3), round(core_h * 12.0 / 180 * 1.5, 2)],
                cost_note="lower = 2.4 $/1000 core-h on finished jobs only; upper = orchestrator's burn rate "
                          "($12/h over ~180 leased jobs = $0.067 per job-h) x finished job-hours x 1.5 for leased time "
                          "of jobs cancelled at the 2026-12-01 19:35 budget trim -- check `research eta -p crane`",
                truth_tier=dict(cov_in="F1-logsim 'in' tier (identifier class, T0-like)",
                                cov_F1b="F1b (hydroid.truth.factory('F1b'), walls/tether off) through logsim driver",
                                k9="T0 in-class control and F1b defaults (walls/tether on, F1B protocol)"),
                vehicle_set_hash=vh, vehicle_set=["rov", "cat", "torpedo"],
                measurement_model="pose (2 mm) + heading (3 mrad) + gyro; no DVL; OE seg 1 s, knots 0.25 s",
                local_runs="nice -n 15, <= 2 procs, JAX_PLATFORMS=cpu; K9/K9b local (k9_k9b.json)",
                command=["python -m hydroid.cluster.submit --runner hydroid.est.core_runner --cells "
                         "docs/experiments/EST-CORE/cells_*.json --campaign hydroid-estcore-cov-{1,2,3} --rented-only",
                         "CAMP=... TAG=... python3 -I docs/experiments/EST-CORE/analyze.py"])
    json.dump(prov, open(HERE / "provenance.json", "w"), indent=1)
    diag = dict(experiment="EST-CORE")
    for tag in ("single_start", "multistart"):
        f = HERE / f"coverage_summary_{tag}.json"
        if f.exists():
            diag[f"oe_coverage_{tag}"] = json.load(open(f))
    if (HERE / "k9_k9b.json").exists():
        diag["k9_k9b_linear_ee"] = json.load(open(HERE / "k9_k9b.json"))
    diag["design_adapter"] = dict(
        equivalence="tests/test_est_core.py::test_design_adapter_equivalent_on_design_run (c2, protocol_ls, random; "
                    "rov gen cell, 250 s): identical primitive sequence, posterior means equal to < 1e-8 prior-sd "
                    "(observed exactly 0.0 in the pilot, 200-300 s budgets)",
        batch="est.core.estimate(list of executed segments) == incremental adapter posterior (rtol 1e-10)")
    diag["notes"] = dict(
        single_start="cov-1 (in, 36 runs) / cov-2 (F1b, 31 runs): EST-OE protocol, EE start only; budget trim cancelled "
                     "the remaining seeds",
        rov_wrong_basin="rov OE has a wrong basin (u|u| -> 0 at the sign boundary, linear surge damping ~ -10, measurement "
                        "noise x6): the core's 2400-s in-tier pseudo-true rerun landed there (102 sd from EST-OE's), F1b rov "
                        "seeds 17/18 too -> pt_core (in) and rov-F1b coverage are optimisation failures, not covariance "
                        "failures. Fix in est.core: multi-start (EE, prior mean, nominal card) chosen by the noise-aware "
                        "-2 log L (oe_nll) + fit_quality flags; verified on F1b rov sd 17 (nominal start chosen, meas noise "
                        "0.0104 -> 0.0019). Coverage with multi-start NOT measured: cov-3 was cancelled in full by the "
                        "orchestrator (budget, 2026-12-01 ~20:10 CST) before any job ran; cells kept in "
                        "cells_cov3_multistart.json for a later wave",
        bootstrap="block-weighted bootstrap refits keep the fitted noise model frozen -> narrower than FIM (median sd "
                  "ratio 0.86 in, 0.76 F1b) and under-covers; not the default",
        default_cov="est.core.DEFAULT_COV = 'sandwich' (block 10 s, HC1, input model conditioned, centred scores)")
    json.dump(diag, open(HERE / "diagnostics.json", "w"), indent=1, default=str)
    print(json.dumps(prov, indent=1))


if __name__ == "__main__":
    main()
