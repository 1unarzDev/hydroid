"""REV-LOCAL: merge component outputs into results.json, provenance.json, diagnostics.json."""
import json
import os
import subprocess
import time

import numpy as np

OUT = os.path.expanduser("~/hydroid/docs/experiments/REV-LOCAL")


def jl(p):
    p = os.path.join(OUT, p)
    return [json.loads(x) for x in open(p)] if os.path.exists(p) else []


def jload(p):
    p = os.path.join(OUT, p)
    return json.load(open(p)) if os.path.exists(p) else None


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)


def mech_summary(recs):
    out = []
    for r in recs:
        rows = r["rows"]
        t = np.array([x["t"] for x in rows])
        reg = np.array([x["lqr"] for x in rows])
        pa = np.array([x["pred_acc_nrmse"] for x in rows])
        pv = np.array([x["pred_vel_nrmse"] for x in rows])
        k = int(np.argmin(reg))
        late = slice(k, len(rows))
        d = dict(seed=r["seed"], arm=r["arm"], n_ckpt=len(rows), t_min_regret=float(t[k]), min_regret=float(reg[k]),
                 final_regret=float(reg[-1]), pred_acc_at_min=float(pa[k]), pred_acc_final=float(pa[-1]),
                 pred_vel_at_min=float(pv[k]), pred_vel_final=float(pv[-1]),
                 pred_acc_min_over_run=float(pa.min()), pred_vel_min_over_run=float(pv.min()),
                 spearman_regret_predacc_after_min=spearman(reg[late], pa[late]) if len(rows) - k > 2 else None,
                 spearman_regret_predvel_after_min=spearman(reg[late], pv[late]) if len(rows) - k > 2 else None,
                 n_steps_after_min_pred_acc_down_regret_up=int(sum((reg[i] > reg[i - 1]) and (pa[i] < pa[i - 1])
                                                                  for i in range(k + 1, len(rows)))),
                 n_steps_after_min=int(len(rows) - k - 1),
                 max_abs_regret_vs_stored=float(max(abs(x["lqr"] - x["stored_lqr"]) for x in rows
                                                    if x["stored_lqr"] is not None)),
                 pred_floor_mstar=r["pred_mstar_rich"], pred_floor_phi_star=r["pred_phi_star_mask"],
                 trajectory=[dict(t=x["t"], lqr=x["lqr"], acc=x["pred_acc_nrmse"], vel=x["pred_vel_nrmse"],
                                  perr=x["perr"]) for x in rows])
        out.append(d)
    return out


def oe_summary(recs):
    if not recs:
        return None
    rows = [dict(seed=r["seed"], skill=r["skill"], single=r["single"].get("phi_med"), ms_blind=r["ms_blind"].get("phi_med"),
                 ms_blind_choice=r["ms_blind_choice"], ms_core_auto=r["ms_core_auto"].get("phi_med"),
                 ms_core_auto_choice=r["ms_core_auto_choice"]) for r in recs]
    import csv
    orig = {}
    for r in csv.DictReader(open(os.path.expanduser("~/hydroid/docs/experiments/EST-OE/oe_vs_ee_logs.csv"))):
        if r["vehicle"] == "rov" and r["method"] == "oe":
            orig[int(r["seed"])] = float(r["phi_med"])
    for x in rows:
        x["stored_estoe"] = orig.get(x["seed"])
    med = lambda d: float(np.median(list(d.values())))
    allb = dict(orig)
    alla = dict(orig)
    for x in rows:
        allb[x["seed"]] = x["ms_blind"]
        alla[x["seed"]] = x["ms_core_auto"]
    return dict(per_log=rows, n_logs=len(rows), median_stored_all20=med(orig), median_ms_blind_all20=med(allb),
                median_ms_core_auto_all20=med(alla),
                n_changed_choice_blind=sum(x["ms_blind_choice"] != "ee_w25" for x in rows),
                max_abs_single_vs_stored=float(max(abs(x["single"] - x["stored_estoe"]) for x in rows)))


def main():
    stored = jload("stored_results.json")
    res = dict(experiment="REV-LOCAL", decision="D0063 (R3 local analyses)", created=time.strftime("%Y-%m-%dT%H:%M:%S"),
               task1_drift=dict(definitions=stored["definitions"], sigma_noise_floor=stored["sigma_noise_floor"],
                                per_set={s: {a: {e: {k: v for k, v in c.items() if k != "per_seed"} for e, c in d.items()}
                                             for a, d in x.items()} for s, x in stored["drift"].items()},
                                pooled=stored["drift_pooled"]),
               task6_headroom_vs_eps=stored["headroom"],
               task3_reference_sensitivity=dict(signed_vs_clipped=stored["signed_vs_clipped"],
                                                clipped_fraction=stored["clipped_fraction"],
                                                sanitized_mstar=jload("refscore.json")),
               task2_mechanism=mech_summary(jl("raw/mech.jsonl")),
               task4_reconcile=jload("reconcile.json"),
               task5_oe_multistart=oe_summary(jl("raw/oe_ms.jsonl")))
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1, default=float)
    sha = subprocess.run(["git", "-C", os.path.expanduser("~/hydroid"), "rev-parse", "HEAD"], capture_output=True,
                         text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", os.path.expanduser("~/hydroid"), "status", "--porcelain", "hydroid"],
                                capture_output=True, text=True).stdout.strip())
    prov = dict(experiment="REV-LOCAL", worker="rev-local", decision="D0063", git_sha=sha, hydroid_pkg_dirty=dirty,
                compute="local only, nice -n 15, 1 process, MemAvailable checked > 2 GB; no cluster",
                scripts=["scripts/stored.py", "scripts/local.py", "scripts/refscore.py", "scripts/reconcile.py",
                         "scripts/oe_ms.py", "scripts/assemble.py"],
                inputs=dict(stored=["docs/experiments/Q2-F1B/results_regret.csv", "docs/experiments/Q2-F1B/c2b/results_regret.csv",
                                    "docs/experiments/P3-T3/exploratory/results_regret.csv", "*/results_prior.csv",
                                    "docs/experiments/F1B/regret_{raw,summary}.csv", "docs/experiments/Q1-F1B/{regret_table.csv,recipe_hyper.json}",
                                    "docs/experiments/EST-OE/oe_vs_ee_logs.csv"],
                            cluster=["hydroid-p3t3struct-1/-2, hydroid-structsel-2 (audit), hydroid-p3t3q1-1 eval_*.csv + provenance.json"]),
                local_recompute=dict(refs="Cell('rov','pool18x12',seed,source='gen',truth='F1b'); RegretEval LQR step+eight n_var 3 (noise: 12) "
                                          "against raw and design.model.sanitize'd M*_rich",
                                     mech="re-run protocol_ls (Q2-F1B DEV-best h) with est.core; per-checkpoint regret + held-out prediction loss",
                                     oe="EST-OE item-1 rov logs re-simulated (logsim, same seeds), OE single vs multi-start (oe_nll)"),
                vehicles_hash="b8d2f124c9c31274 (GEN-V1, genprior.draw_truth per seed)")
    json.dump(prov, open(os.path.join(OUT, "provenance.json"), "w"), indent=1)
    diag = dict(
        reproduction=dict(stored_ratios_match_reports="P1 1.43/1.33/1.14 (eps 0.1), C2 0.97, C2b 0.94 recomputed exactly from stored csv",
                          mech_rerun_max_abs_regret_vs_stored=[m["max_abs_regret_vs_stored"] for m in res["task2_mechanism"]],
                          t3_floor_reproduction=("struct 5.547/4.226, audit 5.337/7.018 recomputed exactly with the q1b_analyze.paired "
                                                 "definition (mean-oracle denominator)"),
                          oe_single_start_vs_stored=(res["task5_oe_multistart"] or {}).get("max_abs_single_vs_stored")),
        caveats=["sanitized-M* rescoring is post hoc: the ceiling's internal rollouts used raw M*",
                 "true-dynamics controller reference (3c) not computed: headline recipe is LQR; only an MPC true-dynamics "
                 "controller exists (truth.make_episode 'mpc_true'), and LQR(M*) vs mpc_true is recipe-dominated (F1B report)",
                 "noise floor = variant-sampling SD of the 3-variant regret (evaluation itself is deterministic)",
                 "mechanism check on protocol_ls reruns only (ceiling reruns ~1.5 h each locally, not run)"],
        memory="MemAvailable 4.4-9.9 GB during runs")
    json.dump(diag, open(os.path.join(OUT, "diagnostics.json"), "w"), indent=1, default=float)
    print("written")


if __name__ == "__main__":
    main()
