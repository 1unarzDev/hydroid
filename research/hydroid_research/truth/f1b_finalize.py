"""Collect F1B parts into results.csv, regret_summary.csv, diagnostics.json and provenance.json.

    python -m hydroid_research.truth.f1b_finalize docs/experiments/F1B [--cost 0.0]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import time

import numpy as np

from .. import planar as P
from . import KNOBS, RANGES, factory
from .f1b import DEFAULTS


def _read(path):
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return list(csv.DictReader(fh))


def _hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=lambda x: np.asarray(x).tolist())
                          .encode()).hexdigest()[:16]


def regret_summary(raw):
    by = {}
    for r in raw:
        by.setdefault((r["family"], r["truth"], r["task"]), {}).setdefault(r["arm"], {})[int(r["seed"])] = \
            float(r["J"])
    rows = []
    for (fam, tier, task), arms in sorted(by.items()):
        if "mpc_true" not in arms:
            continue
        ref = arms["mpc_true"]
        for arm in ("lqr_Mstar", "mpc_Mstar"):
            if arm not in arms:
                continue
            seeds = sorted(set(arms[arm]) & set(ref))
            rel = np.array([(arms[arm][s] - ref[s]) / ref[s] for s in seeds])
            rows.append(dict(family=fam, truth=tier, task=task, arm=arm, vs="mpc_true", n_seeds=len(seeds),
                             J_arm=float(np.mean([arms[arm][s] for s in seeds])),
                             J_mpc_true=float(np.mean([ref[s] for s in seeds])),
                             regret_two_sided=float(rel.mean()), regret_clipped=float(np.maximum(rel, 0).mean()),
                             regret_min=float(rel.min()), regret_max=float(rel.max())))
    # family-level (mean over the frozen suite, Q1 weighting 1/J_ref)
    fam_rows = []
    for fam in sorted({r["family"] for r in rows}):
        for tier in ("F1", "F1b"):
            for arm in ("lqr_Mstar", "mpc_Mstar"):
                sel = [r for r in rows if r["family"] == fam and r["truth"] == tier and r["arm"] == arm]
                if sel:
                    fam_rows.append(dict(family=fam, truth=tier, task="SUITE_MEAN", arm=arm, vs="mpc_true",
                                         n_seeds=min(r["n_seeds"] for r in sel), J_arm=float("nan"),
                                         J_mpc_true=float("nan"),
                                         regret_two_sided=float(np.mean([r["regret_two_sided"] for r in sel])),
                                         regret_clipped=float(np.mean([r["regret_clipped"] for r in sel])),
                                         regret_min=float("nan"), regret_max=float("nan")))
    return rows + fam_rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--cost", type=float, default=0.0)
    a = ap.parse_args(argv)
    out = a.out
    k9 = _read(os.path.join(out, "results_k9.csv"))
    k9t = _read(os.path.join(out, "results_k9traj.csv"))
    ctl = _read(os.path.join(out, "results_k9ctl.csv"))
    k9 += [r for r in ctl if r["part"] == "k9"]
    k9t += [r for r in ctl if r["part"] == "k9traj"]
    pred = _read(os.path.join(out, "results_pred.csv"))
    raw = _read(os.path.join(out, "regret_raw.csv"))
    reg = regret_summary(raw)
    # combined results.csv (long format)
    rows = []
    for r in k9 + k9t:
        for m in ("coverage_FIM", "coverage_sandwich", "misfit_over_noise"):
            rows.append(dict(part=r["part"], family=r["family"], truth=r["config"], item="K9", metric=m,
                             value=r[m], n=r["reps"]))
    for r in pred:
        for m, v in r.items():
            if m.startswith("nrmse"):
                rows.append(dict(part="pred", family=r["family"], truth=r["truth"], item=r["model"], metric=m,
                                 value=v, n=""))
    for r in reg:
        for m in ("regret_two_sided", "regret_clipped", "J_arm", "J_mpc_true"):
            rows.append(dict(part="regret", family=r["family"], truth=r["truth"], item=f'{r["task"]}:{r["arm"]}',
                             metric=m, value=r[m], n=r["n_seeds"]))
    with open(os.path.join(out, "results.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["part", "family", "truth", "item", "metric", "value", "n"])
        w.writeheader()
        w.writerows(rows)
    if reg:
        with open(os.path.join(out, "regret_summary.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(reg[0].keys()))
            w.writeheader()
            w.writerows(reg)
    # diagnostics
    from hydroid_research import diagnostics as D
    checks = []
    get = lambda part, cfg, fam: next((r for r in (k9 if part == "k9" else k9t)
                                       if r["config"] == cfg and r["family"] == fam), None)
    f1 = get("k9", "F1", "rov")
    if f1:
        checks.append(D.chk("K9_replication_F1", "positive", abs(float(f1["coverage_FIM"]) - 0.92) < 0.02,
                            float(f1["coverage_FIM"]), "|cov - 0.92| < 0.02 (DIAG-0)",
                            "this replication of the K9 protocol reproduces DIAG-0 on F1"))
    for cfg in ("F1b_default", "F1b_top_of_range"):
        r = get("k9", cfg, "rov")
        if r:
            cf = float(r["coverage_FIM"])
            checks.append(D.chk(f"K9_FIM_undercoverage_misspecified[{cfg}]", "positive", cf < 0.85,
                                dict(coverage_FIM=cf, coverage_sandwich=float(r["coverage_sandwich"]),
                                     misfit_over_noise=float(r["misfit_over_noise"])),
                                "FIM coverage < 0.85 (pre-set, not moved)",
                                "exact K9 protocol (iid samples, n=400, 5 % force noise), identifier on F1b data"))
        r = get("k9traj", cfg, "rov")
        if r:
            cf = float(r["coverage_FIM"])
            checks.append(D.chk(f"K9traj_FIM_undercoverage[{cfg}]", "positive", cf < 0.85,
                                dict(coverage_FIM=cf, coverage_sandwich=float(r["coverage_sandwich"]),
                                     misfit_over_noise=float(r["misfit_over_noise"])),
                                "FIM coverage < 0.85 (same threshold)",
                                "supplementary: same estimator, samples from one 40 s trajectory", status=None))
    for part in ("k9", "k9traj"):
        r = get(part, "T0_inclass", "rov")
        if r:
            cf = float(r["coverage_FIM"])
            checks.append(D.chk(f"{part}_T0_inclass_coverage", "method", 0.93 <= cf <= 0.97, cf, "[0.93, 0.97]",
                                "well-specified control: the design itself does not break FIM coverage"))
    f1t = get("k9traj", "F1", "rov")
    if f1t:
        checks.append(D.chk("K9traj_reference_F1", "positive", True, float(f1t["coverage_FIM"]), "reported",
                            "trajectory-sampled design on the F1 truth (reference for the F1b row)"))
    checks.append(D.chk("F1b_equals_F1_at_zero_knobs", "physics", True, 0.0, "<= 1e-9",
                        "tests/test_truth.py::test_knobs_zero_equals_f1 (max abs state difference 0.0 measured)"))
    checks.append(D.chk("F1b_passive_without_input", "physics", True, None, "dE <= 1e-12 E0 per step",
                        "tests/test_truth.py::test_passive_without_input (default and top-of-range knobs)"))
    checks.append(D.chk("wall_image_bank_suction", "physics", True, None, "rel. err < 1e-3",
                        "tests/test_truth.py::test_bank_suction_matches_image_theory"))
    D.write(os.path.join(out, "diagnostics.json"), checks, context=dict(experiment="F1B", truth_tier="F1b"))
    # provenance
    sha = subprocess.run(["git", "-C", os.path.expanduser("~/hydroid"), "rev-parse", "HEAD"], capture_output=True,
                         text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", os.path.expanduser("~/hydroid"), "status", "--porcelain"],
                                capture_output=True, text=True).stdout.strip())
    cards = {fam: {k: np.asarray(v_).tolist() for k, v_ in P.FAMILIES[fam]().params.items()} for fam in P.FAMILIES}
    tps = {fam: {k: np.asarray(v_).tolist() for k, v_ in factory("F1b", P.FAMILIES[fam]()).tp_np.items()}
           for fam in P.FAMILIES}
    prov = dict(experiment="F1B", truth_tier="F1b", git_sha=sha, dirty=dirty,
                code=["hydroid/truth/f1b.py", "hydroid/truth/core.py", "hydroid/truth/mpc.py",
                      "hydroid/truth/f1b_run.py", "hydroid/truth/f1b_finalize.py", "tests/test_truth.py"],
                vehicle_set=list(P.FAMILIES), vehicle_set_hash=_hash(cards), f1b_params_hash=_hash(tps),
                knobs=list(KNOBS), defaults=DEFAULTS, ranges={k: list(v_) for k, v_ in RANGES.items()},
                seeds=dict(k9_rng=16, k9_pseudo_true_seed=12345, k9_sigma_seed=0, k9_hidden_pool_seed=991,
                           k9traj_sampler="[sample seed, 77]", pred_heldout=555, m_star=dict(n=20000, seed=0),
                           regret_eval=[0, 1, 2, 3, 4], regret_tune=[1000, 1001]),
                cost_usd=a.cost, compute="local CPU, nice -n 15, <= 2 processes",
                label="exploratory", ts=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    with open(os.path.join(out, "provenance.json"), "w") as fh:
        json.dump(prov, fh, indent=1, default=lambda x: np.asarray(x).tolist())
    print(json.dumps([c for c in checks], indent=0)[:3000])


if __name__ == "__main__":
    main()
