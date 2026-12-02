"""REV-LOCAL task 4: reconcile T3 base MPC floors (STRUCT-T3 vs AUDIT vs P3-T3 Q1) and F1B vs Q1-F1B ROV
MPC(M*)-vs-true numbers, from stored per-seed cluster artifacts. Writes reconcile.json."""
import csv
import glob
import json
import os

import numpy as np

CL = os.path.expanduser("~/.cache/marine-runs/2026-12/hydroid/cluster")
EXP = os.path.expanduser("~/hydroid/docs/experiments")
OUT = f"{EXP}/REV-LOCAL"


def load(pat):
    out, worker = {}, {}
    for f in glob.glob(pat):
        jd = f.split("/artifacts/")[0]
        try:
            w = json.load(open(os.path.join(jd, "provenance.json"))).get("worker")
        except Exception:
            w = None
        for r in csv.DictReader(open(f)):
            k = (r["task"], r["recipe"], r["model"], int(r["seed"]))
            out[k] = (float(r["cost"]) if r["nonfinite"] in ("False", "false", "0") else np.inf,
                      float(r["h1"]), float(r["h2"]))
            worker[int(r["seed"])] = w
    return out, worker


def main():
    W = {"struct": load(f"{CL}/hydroid-p3t3struct-*/results/*/artifacts/eval_struct_s*_*.csv"),
         "audit": load(f"{CL}/hydroid-structsel-2/results/*/artifacts/eval_audit_s*_*.csv"),
         "q1": load(f"{CL}/hydroid-p3t3q1-1/results/*/artifacts/eval_q1t3_s*_*.csv")}
    res = dict(t3={}, notes=[])
    seeds = range(400, 420)
    for task in ("step", "eight"):
        for rec in ("mpc", "lqr"):
            key = f"{task}/{rec}"
            per = {}
            for wn, (D, wk) in W.items():
                rg = {}
                for s in seeds:
                    o, m = D.get((task, rec, "oracle", s)), D.get((task, rec, "oracle_mask", s))
                    if o is None or m is None:
                        continue
                    rg[s] = dict(J_oracle=o[0], J_mask=m[0], regret=(m[0] - o[0]) / o[0] if np.isfinite(m[0]) else None,
                                 h=[o[1], o[2]], worker=wk.get(s))
                # frozen q1b_analyze.paired definition: (J_mask - J_oracle) / mean_seeds(J_oracle)
                jo_mean = np.mean([v["J_oracle"] for v in rg.values()]) if rg else np.nan
                for v in rg.values():
                    v["regret_per_seed_den"] = v["regret"]
                    v["regret"] = (v["J_mask"] - v["J_oracle"]) / jo_mean if np.isfinite(v["J_mask"]) else None
                per[wn] = rg
            fin = lambda rg: [v["regret"] for v in rg.values() if v["regret"] is not None]
            summ = {wn: dict(n=len(rg), finite_mean=float(np.mean(fin(rg))) if fin(rg) else None) for wn, rg in per.items()}
            # paired struct vs audit
            diffs = {}
            same_h = True
            for s in seeds:
                a, b = per["struct"].get(s), per["audit"].get(s)
                if a and b:
                    same_h &= a["h"] == b["h"]
                    da = abs(a["J_mask"] - b["J_mask"]) / max(abs(a["J_mask"]), 1e-9) if np.isfinite(a["J_mask"]) else 0.0
                    do = abs(a["J_oracle"] - b["J_oracle"]) / a["J_oracle"]
                    diffs[s] = dict(rel_diff_J_mask=float(da), rel_diff_J_oracle=float(do),
                                    regret_struct=a["regret"], regret_audit=b["regret"],
                                    workers=[a["worker"], b["worker"]])
            n_match = sum(1 for d in diffs.values() if d["rel_diff_J_mask"] < 1e-3 and d["rel_diff_J_oracle"] < 1e-3)
            contrib = sorted(((s, (d["regret_audit"] - d["regret_struct"]) / 20.0) for s, d in diffs.items()
                              if d["regret_audit"] is not None and d["regret_struct"] is not None),
                             key=lambda x: -abs(x[1]))
            res["t3"][key] = dict(summary=summ, same_hyper_all_seeds=bool(same_h), n_seeds_identical_1e3=n_match,
                                  n_paired=len(diffs), top_contrib_to_mean_diff=contrib[:4],
                                  mean_diff_audit_minus_struct=float(sum(c for _, c in contrib)), per_seed=diffs)
    # worker split: do mismatches track the box?
    mm = {}
    for key in ("step/mpc", "eight/mpc"):
        for s, d in res["t3"][key]["per_seed"].items():
            mism = d["rel_diff_J_mask"] > 1e-3 or d["rel_diff_J_oracle"] > 1e-3
            mm.setdefault(tuple(d["workers"]), []).append((key, s, mism))
    res["t3_mismatch_by_worker_pair"] = {" | ".join(map(str, k)): dict(n=len(v), n_mismatch=sum(m for *_, m in v))
                                         for k, v in mm.items()}
    # F1B vs Q1-F1B
    f1b = [r for r in csv.DictReader(open(f"{EXP}/F1B/regret_summary.csv"))
           if r["family"] == "rov" and r["truth"] == "F1b" and r["arm"] == "mpc_Mstar"]
    raw = [r for r in csv.DictReader(open(f"{EXP}/F1B/regret_raw.csv")) if r["family"] == "rov" and r["truth"] == "F1b"]
    q1 = [r for r in csv.DictReader(open(f"{EXP}/Q1-F1B/regret_table.csv")) if r["family"] == "rov"
          and r["model"] == "oracle_vs_mpc_true"]
    hy = json.load(open(f"{EXP}/Q1-F1B/recipe_hyper.json"))
    f1b_prov = json.load(open(f"{EXP}/F1B/provenance.json"))
    q1_prov = json.load(open(f"{EXP}/Q1-F1B/provenance.json"))
    res["f1b_vs_q1f1b"] = dict(
        F1B=dict(per_task={r["task"]: dict(J_mpc_Mstar=float(r["J_arm"]), J_mpc_true=float(r["J_mpc_true"]),
                                           rel=float(r["regret_two_sided"]),
                                           abs_gap=float(r["J_arm"]) - float(r["J_mpc_true"])) for r in f1b},
                 hyper_rov={(r["task"] + "/" + r["arm"]): r["h"] for r in raw if r["seed"] == "0"},
                 seeds=sorted({int(r["seed"]) for r in raw}), vehicle_set_hash=f1b_prov.get("vehicle_set_hash"),
                 git=f1b_prov.get("git_sha")),
        Q1F1B=dict(per_task={r["task"]: dict(J_mpc_true=float(r["J_oracle"]), rel=float(r["mean_rel_diff"]),
                                             abs_gap=float(r["mean_rel_diff"]) * float(r["J_oracle"]),
                                             ci=[float(r["ci_lo"]), float(r["ci_hi"])]) for r in q1},
                   hyper_rov={f"{t}/{rc}": hy[rc]["rov"][t]["h"] for rc in ("mpc", "mpc_true") for t in ("step", "eight")},
                   seeds=q1_prov.get("eval_seeds"), vehicle_set_hash=q1_prov.get("vehicle_set_hash"),
                   git=q1_prov.get("git_sha")))
    json.dump(res, open(f"{OUT}/reconcile.json", "w"), indent=1, default=float)
    for key, v in res["t3"].items():
        print(key, {k: (round(x["finite_mean"], 3) if x["finite_mean"] is not None else None) for k, x in v["summary"].items()},
              "identical", v["n_seeds_identical_1e3"], "/", v["n_paired"], "same_h", v["same_hyper_all_seeds"],
              "top", [(s, round(c, 2)) for s, c in v["top_contrib_to_mean_diff"]])
    print(json.dumps(res["t3_mismatch_by_worker_pair"], indent=0))
    print(json.dumps(res["f1b_vs_q1f1b"], indent=0, default=float)[:2500])


if __name__ == "__main__":
    main()
