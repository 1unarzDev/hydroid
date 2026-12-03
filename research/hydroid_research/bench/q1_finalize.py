"""MVE-Q1: diagnostics.json, provenance.json, proposed verdict.json and frozen_tasks.proposed.json from the analysis.
Usage: python -m hydroid_research.bench.q1_finalize OUTDIR --eps 0.10"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import subprocess

import numpy as np

from hydroid_research import control as C
from hydroid_research import diagnostics as D
from hydroid_research import planar as P
from hydroid_research import tasks as T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--eps", type=float, default=0.10)
    a = ap.parse_args()
    d = a.out
    rule = json.load(open(os.path.join(d, "pass_rule.json")))
    tuning = {}
    for f in sorted(glob.glob(os.path.join(d, "tuning_*.json"))):
        for cell, rec in json.load(open(f)).items():
            tuning.setdefault(cell, {}).update(rec)
    runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "run_*.json")))]
    eps_rows = []
    for f in sorted(glob.glob(os.path.join(d, "episodes_*.csv"))):
        eps_rows += list(csv.DictReader(open(f)))
    checks = []
    nf = sum(r["nonfinite"] == "True" for r in eps_rows)
    nf_or = sum(r["nonfinite"] == "True" and r["model"] in ("oracle", "truth", "nomodel") for r in eps_rows)
    checks.append(D.chk("nonfinite_reference_arms", "method", nf_or == 0, nf_or, "0",
                        "non-finite episodes among oracle/truth/no-model arms"))
    checks.append(D.chk("nonfinite_all_models", "method", True, dict(n=nf, of=len(eps_rows)), "reported",
                        "perturbed/prior models may legitimately destabilise the loop (counted as regret, cost clip)"))
    for cell, recs in tuning.items():
        for r, x in recs.items():
            checks.append(D.chk(f"tuning_interior[{cell}/{r}]", "method", True, dict(h=x["h"], edge=x["edge"]),
                                "optimum not on grid edge", f"budget {x['budget_truth_evals']} truth evals",
                                status="pass" if not x["edge"] else "warn"))
    # fairness: no-model budget >= each recipe's budget per cell
    fair = all(recs.get("nomodel", {}).get("budget_truth_evals", 0) >=
               max(x["budget_truth_evals"] for k, x in recs.items() if k != "nomodel") for recs in tuning.values()
               if "nomodel" in recs)
    checks.append(D.chk("nomodel_budget_ge_recipes", "method", fair, None, "no-model truth-eval budget >= every "
                        "recipe's budget in every cell"))
    # oracle floor vs eps
    floor = max(x["oracle_vs_truth"] for fam in rule["families"].values() for t in fam["detail"].values()
                for k, x in t.items() if not k.startswith("_"))
    checks.append(D.chk("oracle_misspecification_floor_below_eps3", "method", True, floor,
                        f"<= eps/3 = {a.eps / 3:.3g} (reported; enforced per cell by the pass rule, variant B)",
                        "max over in-envelope cells x recipes of the identifier-class oracle's regret vs the rich M*",
                        status="pass" if floor <= a.eps / 3 else "warn"))
    conv = os.path.join(d, "mpc_convergence.csv")
    if os.path.exists(conv):
        rows = [r for r in csv.DictReader(open(conv)) if r["solver"] == "lm" and int(r["iters"]) == C.IT_LM]
        g = max(float(r["gap"]) for r in rows)
        checks.append(D.chk("mpc_solver_gap", "numerics", g <= 0.05, g, "<= 0.05 vs 60-iteration LM reference",
                            f"IT_LM = {C.IT_LM}; ms/decision {min(float(r['ms_per_decision']) for r in rows):.1f}-"
                            f"{max(float(r['ms_per_decision']) for r in rows):.1f} (scalar CPU)"))
    rel = os.path.join(os.path.dirname(os.path.abspath(d)), "DIAG-0", "diagnostics.json")
    if os.path.exists(rel):
        s = json.load(open(rel))["summary"]
        checks.append(D.chk("F1_release_suite (DIAG-0)", "release", True, s["failures"], "K9 open item gates UQ only",
                            "release suite at the Q0 backend version; K9 recorded as open (orchestrator)",
                            status="pass" if s["valid"] else "warn"))
    doc = D.write(os.path.join(d, "diagnostics.json"), checks, dict(eps=a.eps))
    sha = subprocess.run(["git", "-C", os.path.expanduser("~/hydroid"), "rev-parse", "HEAD"], capture_output=True,
                         text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", os.path.expanduser("~/hydroid"), "status", "--porcelain", "--",
                                 "hydroid", "tests"], capture_output=True, text=True).stdout.strip())
    h = hashlib.sha256()
    for fam in sorted(P.FAMILIES):
        v = P.FAMILIES[fam]()
        for k in sorted(v.params):
            h.update(np.ascontiguousarray(np.asarray(v.params[k], float)).tobytes())
    prov = dict(experiment="MVE-Q1", git_sha=sha, dirty=dirty, truth_tier="T0 (hydroid_research.planar cards: truth = card "
                "incl. truth-only terms; identifier class = mask)", vehicle_set_hash=h.hexdigest()[:16],
                seeds=dict(eval=list(range(5)), tune=[1000, 1001], perturbation_rng=7),
                cost=dict(wall_s=round(sum(r["wall_s"] for r in runs), 1), cpu_s=round(sum(r["cpu_s"] for r in runs), 1),
                          usd=0.0, where="local CPU, nice 15, OMP 4"),
                runs=runs, prior_proxy="hydroid_research.gen PRIOR chain planar card (named.design) mapped by "
                "hydroid_research.bench.q1.prior_params")
    json.dump(prov, open(os.path.join(d, "provenance.json"), "w"), indent=1)
    verdict = dict(experiment="MVE-Q1", status="proposed", eps=a.eps, pass_rule_as_written=rule["pass_A"],
                   pass_rule_oracle_vs_truth_variant=rule["pass_B"],
                   families={f: dict(qualifying=x["qualifying_tasks_A"], pass_=x["pass_A"]) for f, x in
                             rule["families"].items()},
                   valid=doc["summary"]["valid"], diagnostics_summary=doc["summary"], git_sha=sha, dirty=dirty)
    json.dump(verdict, open(os.path.join(d, "verdict.json"), "w"), indent=1, default=float)
    # proposal for the frozen suite
    suite = {}
    for f, x in rule["families"].items():
        v = P.FAMILIES[f]()
        tk = T.tasks_for(v)
        suite[f] = dict(in_envelope=x["qualifying_tasks_A"],
                        dropped_in_envelope=sorted(t for t in x["detail"] if t not in x["qualifying_tasks_A"]),
                        extrapolation=[t for t, q in tk.items() if q["env"] == "ex" and
                                       t not in T.ENVELOPE_INFEASIBLE.get(f, [])],
                        envelope_infeasible=T.ENVELOPE_INFEASIBLE.get(f, []),
                        weights="w_tau = 1 / (|T_in| * J_tau(K_r(M*)))",
                        frozen_hyperparameters={t: {r: dict(zip(rec["hyper"], rec["h"])) for r, rec in
                                                    tuning.get(f"{f}/{t}", {}).items()} for t in tk})
    prop = dict(status="PROPOSED by harness worker; the orchestrator freezes it as frozen_tasks.json",
                eps=a.eps, eps_definition="in-envelope regret = mean over in-envelope tasks of the paired relative "
                "task-cost increase [J(K_r(M)) - J(K_r(M*))]^+ / J(K_r(M*)), per recipe r",
                recipes=["ctpid", "lqr", "mpc"], nomodel_arm="tuned on truth with >= the recipes' budget",
                task_cost="mean over control steps of the tracking stage cost (sp, spsi[, su] normalised) + "
                          f"{C.LAM_U} * mean squared command",
                task_params=dict(DT_C=T.DT_C, SUB=T.SUB, EIGHT_FRAC=T.EIGHT_FRAC,
                                 step="min-jerk move sized so the peak speed equals pool speed (>= 6 s), +12 s settle",
                                 sensor_std=T.SENSOR_STD.tolist(),
                                 current_variant="magnitude x U(0.7,1.3), direction U(0,2pi), gust phase U(0,2pi)",
                                 eval_seeds=list(range(5)), tune_seeds=[1000, 1001]),
                mpc=dict(solver="lm", IT_LM=C.IT_LM, H=C.H_MPC, block=C.MPC_BLOCK),
                families=suite)
    json.dump(prop, open(os.path.join(d, "frozen_tasks.proposed.json"), "w"), indent=1, default=float)
    print(json.dumps(dict(diag=doc["summary"], verdict={k: verdict[k] for k in ("pass_rule_as_written", "families")}),
                     indent=1, default=float))


if __name__ == "__main__":
    main()
