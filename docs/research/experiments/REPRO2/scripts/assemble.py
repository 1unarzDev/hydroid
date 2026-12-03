"""Collect t*.json into results.json / diagnostics.json / provenance.json / verdict_proposal.json."""
import subprocess
from common import *

L = lambda n: json.load(open(os.path.join(OUT, n)))
a, b, c, d = L("t1_revwaves.json"), L("t3_revlocal.json"), L("t5_mechdrift.json"), L("t6_corettr.json")
R1, R2 = a["R1a"], a["R2"]
cnt = lambda p, ks=("crossed", "single", "hyst", "noise", "final_ready"): "/".join(str(p[k]) for k in ks)
rows = []
def num(target, item, claimed, got, digits):
    rows.append(dict(target=target, item=item, claimed=claimed, reproduced=round(got, 4), match=agree(claimed, got, 0.01, digits)))
def txt(target, item, claimed, got, tol=1):
    cl, gt = [int(x) for x in claimed.split("/")], [int(x) for x in got.split("/")]
    rows.append(dict(target=target, item=item, claimed=claimed, reproduced=got, match=all(abs(x - y) <= tol for x, y in zip(cl, gt))))

T = "1 REV-WAVES R1a"
for B in ("900", "1800", "3600"):
    num(T, f"protocol_ls mean final regret @{B}s", {"900": 0.19, "1800": 0.19, "3600": 0.18}[B], R1["protocol_ls_mean_final"][B][0], 2)
num(T, "protocol_ls paired 3600-1800", -0.003, R1["protocol_ls_paired_3600_minus_1800"][0], 3)
num(T, "ceiling ready eps0.1 by 1800 s (frac)", 0.70, R1["ceiling_ready_eps0.1_by_1800"][2], 2)
p = R1["ceiling_drift_eps0.1_B1800"]
txt(T, "ceiling hysteresis drift / crossed (eps0.1)", "13/14", f"{p['hyst']}/{p['crossed']}")
T = "2 REV-WAVES R2"
num(T, "P1 eps0.1 raw clamps", 1.10, R2["raw"]["P1_eps0.1"][0], 2)
num(T, "P1 eps0.1 minimal clamps", 1.10, R2["min"]["P1_eps0.1"][0], 2)
num(T, "kr-clamp active frac, protocol_ls", 0.83, R2["clamp_protocol_ls"]["kr_active_all"], 2)
T = "3 REV-LOCAL s1"
txt(T, "pooled ceiling eps0.1 crossed/single/hyst/noise/final", "21/20/14/17/5", cnt(b["drift_B900_ceiling_ttr_eps0.1"]["pooled"]))
txt(T, "pooled protocol_ls eps0.1 crossed/single/hyst/noise/final", "8/8/5/7/0", cnt(b["drift_B900_protocol_ls_eps0.1"]["pooled"]))
num(T, "sigma (max SD, signed 3-of-12 variant regret, phi* card)", 0.023, max(v["signed"] for v in b["sigma_per_seed"].values()), 3)
T = "4 REV-LOCAL s3b"
num(T, "P1 eps0.1 sanitized M*, seeds 0-19", 1.05, b["sanitized_mstar"]["F1b_0_19"]["san"]["P1_eps0.1"][0], 2)
num(T, "P1 eps0.1 sanitized M*, seeds 200-219", 1.05, b["sanitized_mstar"]["F1b_200_219"]["san"]["P1_eps0.1"][0], 2)
T = "5 MECH-DRIFT"
num(T, "not-worse frac eps0.1 (open-loop)", 0.43, c["all_ckpts_eps0.1"]["not_worse_openloop"][2], 2)
num(T, "not-worse frac eps0.2 (open-loop)", 0.25, c["all_ckpts_eps0.2"]["not_worse_openloop"][2], 2)
num(T, "pooled median Spearman rho (open-loop)", 0.28, c["spearman_pred_vel_nrmse"]["pooled_median"], 2)
T = "6 CORE-TTR"
P = d["per"]
for e, v in (("oe", 2.28), ("ls", 1.21), ("ee", 1.07)):
    num(T, f"perr900 median {e.upper()}", v, P[f"protocol_ls/{e}"]["perr900_median"], 2)
for e, v in (("ls", 0.19), ("ee", 0.15), ("oe", 1.97)):
    num(T, f"final regret mean {e.upper()} (protocol_ls)", v, P[f"protocol_ls/{e}"]["final_regret_mean"][0], 2)

nm = sum(r["match"] for r in rows)
dump("results.json", {"experiment": "REPRO2", "what": "independent reproduction of revision-analysis headlines (REV-WAVES, REV-LOCAL, MECH-DRIFT, CORE-TTR) from raw stored data with own code in scripts/",
    "date": "2026-12-02", "match_rule": "within 1 % relative, or +-1 count, or equal to printed precision",
    "n_items": len(rows), "n_match": nm, "table": rows,
    "secondary": {"REV-WAVES_R1a": R1, "REV-WAVES_R2": R2, "REV-LOCAL": {k: v for k, v in b.items()},
                  "MECH-DRIFT": {k: ({kk: vv for kk, vv in v.items() if kk != "events"} if isinstance(v, dict) else v) for k, v in c.items()},
                  "CORE-TTR": d}})
sha = subprocess.run(["git", "-C", os.path.expanduser("~/hydroid"), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
dirty = bool(subprocess.run(["git", "-C", os.path.expanduser("~/hydroid"), "status", "--porcelain", "hydroid"], capture_output=True, text=True).stdout.strip())
dump("provenance.json", {"experiment": "REPRO2", "worker": "repro2", "git_sha": sha, "hydroid_pkg_dirty": dirty,
    "cost_usd": 0.0, "compute": "local only, nice -n 15, one process, MemAvailable ~10 GB; no cluster, no new simulations",
    "seeds": {"REV-WAVES R1a": "500-519", "REV-WAVES R2": "0-19", "REV-LOCAL s1": "0-19, 200-219, 400-419 (T3)", "REV-LOCAL s3b": "0-19, 200-219; sigma from refs seeds 0-3, 200-201",
              "MECH-DRIFT": "0-19", "CORE-TTR": "600-619 (multisine OE 19: seed 606 incomplete)"},
    "truth_tier": "F1b (all targets); T3 seeds 400-419 in REV-LOCAL s1 pooling",
    "vehicle_set_hash": "b8d2f124c9c31274 (GEN-V1 F1b draws; inherited from source experiments; T3 = F1b crossflow 0)",
    "inputs": {"REV-WAVES": "~/.cache/marine-runs/2026-12/hydroid/cluster/hydroid-revwaves-a-1/results/*/artifacts/arm_*.json (220, no duplicates)",
               "REV-LOCAL": "docs/experiments/{Q2-F1B,Q2-F1B/c2b,P3-T3/exploratory}/results_regret.csv + REV-LOCAL/raw/refs.jsonl",
               "MECH-DRIFT": "docs/experiments/MECH-DRIFT/raw/rerun_s*_*.json (40)",
               "CORE-TTR": "~/.cache/marine-runs/2026-12/hydroid/cluster/hydroid-corettr-4/results/*/artifacts/design_*.json (138 chunk files)"},
    "scripts": ["scripts/common.py", "scripts/t1_revwaves.py", "scripts/t3_revlocal.py", "scripts/t5_mechdrift.py", "scripts/t6_corettr.py", "scripts/assemble.py"],
    "independence": "no study analysis script imported or copied; REV-WAVES/analysis_rev.json and REV-LOCAL/scripts/refscore.py read only after own numbers, to diagnose two non-target differences"})
dump("diagnostics.json", {"ok": nm == len(rows), "independent_code": True,
    "duplicates": {"revwaves_a": a["duplicates"], "corettr_checkpoints": d["duplicates"]},
    "incomplete": d["incomplete"],
    "consistency": {"REV-LOCAL raw-reference rescoring vs stored lqr (max abs)": b["sanitized_mstar"]["raw_rescore_max_abs_vs_stored_lqr"],
                    "CORE-TTR assembled chunks vs regret_runs.csv (max abs)": d["vs_regret_runs_csv"]["max_abs"],
                    "MECH-DRIFT rerun vs stored regret (max rel)": c["max_rel_diff_vs_stored"],
                    "REV-WAVES ceiling own regret == variant-matched eval": all(R2[v][f"ceiling_own_regret_equals_eval_{v}"] for v in ("raw", "min", "prior")),
                    "REV-WAVES R2 prior-variant P1 (should be Q2-F1B 1.43)": R2["prior"]["P1_eps0.1"][0]},
    "notes": [
        "sigma 0.023 is the max over seeds of the SD of the SIGNED (unclipped) 3-of-12 variant regret of the phi* card (repro 0.0233; median 0.0141 vs 0.014). The clipped regret gives 0.0071 max. refs.jsonl holds noise costs for 6 seeds (0-3, 200, 201); REV-LOCAL REPORT says 7 seeds: prose miscount, value unaffected.",
        "REV-LOCAL s3b seeds 0-19: 1.0446 prints as 1.04 vs claimed 1.05 (0.5 % rel., within the 1 % rule); CI [0.94, 1.19] vs [0.94, 1.18]; ready 0.05 vs 0.15 reproduced.",
        "REV-WAVES R2 c2 clamp fraction: checkpoint-pooled 0.81 (kr) / 0.75 (M_dd) vs reported 0.76 / 0.68. The report uses the mean of per-seed fractions; seed-weighted repro gives 0.762 / 0.680 (exact). protocol_ls is unaffected (18 checkpoints on most seeds): 0.834 either way.",
        "Drift counts identical whether checkpoints are restricted to t <= 900 s or not (REV-LOCAL, MECH-DRIFT).",
        "CORE-TTR multisine (exploratory) needs the 19-seed set (drop 606, its OE chunks were cancelled) to give the stored 1.267 / 1.430 perr medians; with 20 seeds for ls/ee: 1.265 / 1.416."]})
dump("verdict_proposal.json", {"id": "REPRO2", "valid": nm == len(rows),
    "verdict": f"{nm}/{len(rows)} headline items of REV-WAVES, REV-LOCAL (s1, s3b), MECH-DRIFT and CORE-TTR reproduce from raw data with independent code. Non-target differences explained (c2 clamp seed-weighting; sigma uses signed regret; REV-LOCAL '7 seeds' is 6).",
    "by": "repro2", "ts": "2026-12-02"})
for r in rows:
    print(r)
print(nm, len(rows))
