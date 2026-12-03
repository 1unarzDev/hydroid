"""Write MVE-Q0 diagnostics.json and proposed verdict.json from the Q0 result CSVs (python -m hydroid_research.bench.q0_verdict DIR)."""
from __future__ import annotations

import csv
import json
import os
import sys

from hydroid_research import diagnostics as D
from hydroid_research.bench.q0 import ANALYTIC_TOL, TRAJ_TOL


def main(d):
    tr = list(csv.DictReader(open(os.path.join(d, "results_traj.csv"))))
    an = list(csv.DictReader(open(os.path.join(d, "results_analytic.csv"))))
    checks = []
    for bench in sorted({r["bench"] for r in tr}):
        for veh in sorted({r["vehicle"] for r in tr if r["bench"] == bench}):
            for dt in ("float32", "float64"):
                rs = [r for r in tr if r["bench"] == bench and r["vehicle"] == veh and r["dtype"] == dt]
                worst = max(max(float(r["pos_ratio"]), float(r["psi_ratio"])) for r in rs)
                checks.append(D.chk(f"traj_rms_over_excursion[{bench}/{veh}/{dt}]", "benchmark", worst <= TRAJ_TOL,
                                    worst, f"<= {TRAJ_TOL}", f"{len(rs)} seeds; max of position and heading ratios"))
                npl = max(float(r["nonplanar_max"]) for r in rs)
                checks.append(D.chk(f"planar_subspace_invariant[{bench}/{veh}/{dt}]", "physics", npl < 1e-9, npl,
                                    "< 1e-9", "reference heave/roll/pitch stayed zero"))
                if bench == "pvs":
                    g = max(float(r["pvs_euler_richardson_gap"]) for r in rs)
                    checks.append(D.chk(f"pvs_integrator_error_removed[{veh}/{dt}]", "numerics", g < 0.1 * TRAJ_TOL, g,
                                        f"< {0.1 * TRAJ_TOL}", "gap between Richardson reference and the dt=5e-4 Euler run"))
    for r in an:
        worst = max(float(r["u_rel"]), float(r["x_rel"]), float(r["x_rms_rel"]))
        checks.append(D.chk(f"analytic_surge[{r['vehicle']}/{r['case']}/{r['dtype']}]", "benchmark", worst <= ANALYTIC_TOL,
                            worst, f"<= {ANALYTIC_TOL}", "max of u RMS, x(t_end), x RMS relative errors"))
        checks.append(D.chk(f"analytic_surge_lateral_zero[{r['vehicle']}/{r['case']}/{r['dtype']}]", "physics",
                            float(r["lateral"]) == 0.0, float(r["lateral"]), "== 0"))
    diag_ref = os.path.join(os.path.dirname(os.path.abspath(d)), "DIAG-0", "diagnostics.json")
    ctx = dict(release_suite=os.path.relpath(diag_ref, d))
    if os.path.exists(diag_ref):
        rel = json.load(open(diag_ref))["summary"]
        ctx["release_suite_summary"] = rel
        checks.append(D.chk("F1_release_suite (DIAG-0)", "release", rel["valid"], rel["failures"], "no failures",
                            "physics/numerics/controls of the same backend version"))
    doc = D.write(os.path.join(d, "diagnostics.json"), checks, ctx)
    bench_ok = all(c["status"] == "pass" for c in checks if c["group"] in ("benchmark", "physics", "numerics"))
    prov = json.load(open(os.path.join(d, "provenance.json")))
    verdict = dict(
        experiment="MVE-Q0", proposed_by="harness worker", status="proposed",
        result="pass" if bench_ok else "fail",
        valid=bool(doc["summary"]["valid"]),
        pass_rules=dict(trajectory=f"RMS error <= {TRAJ_TOL:.0%} of excursion", analytic=f"<= {ANALYTIC_TOL:.1%}"),
        numbers=json.load(open(os.path.join(d, "q0_summary.json")))["summary"],
        scope="F1 3-DOF backend against matched-coefficient references; terms outside the hydroid model class were "
              "neutralised in the references (listed in q0_summary.json mapping_notes). Does not validate those "
              "terms, the 6-DOF backend, or Capytaine added mass (separate §3c rows).",
        git_sha=prov["git_sha"], dirty=prov["dirty"],
        diagnostics_summary=doc["summary"])
    json.dump(verdict, open(os.path.join(d, "verdict.json"), "w"), indent=1)
    print(json.dumps(dict(result=verdict["result"], valid=verdict["valid"], diag=doc["summary"]), indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
