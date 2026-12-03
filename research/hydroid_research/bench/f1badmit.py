"""F1B-ADMIT (owner item 4, 2026-12-02): re-establish F1b admission on FRESH F1b ROV draws.

  python -m hydroid_research.bench.f1badmit --job J --cells cells.json --out DIR          (cluster runner)
  python -m hydroid_research.bench.f1badmit cells OUT.json --k9b 700-719 --floor 720-739 [--reps 50]
  python -m hydroid_research.bench.f1badmit submit CELLS CAMPAIGN --est S --mem-gb G --purpose "..." [--go]
  python -m hydroid_research.bench.f1badmit analyze RESULTS_DIR [RESULTS_DIR ...] --out OUT.json

Cells
  {"part": "k9b", "seed": s, "reps": R}: K9b (F1B trajectory protocol, hydroid_research.truth.f1b_run.fim_coverage with
      TrajSampler, n = 400 consecutive control-rate samples = one 40 s trajectory, 5 % force noise, mask identifier
      class, pseudo-true from 100k samples) on vehicle v_s = genprior.draw_truth("rov", rng([s, 1, 13])):
      in-class control = F1 truth of v_s restricted to the identifier mask (f1b_run._in_class); out-of-class =
      F1b truth of v_s (default knobs). rng for the reps = default_rng([s, 16]).
  {"part": "floor", "seed": s}: frozen Q1 suite eval (q1_cell.eval_seedtruth, D0029 / Q1-F1B), recipe lqr with the
      Q1-F1B frozen hyperparameters, rov step + eight, models oracle (M*), oracle_mask, prior; truth = F1b of
      draw_truth("rov", rng([s, 1, 13])), disturbance/noise variant tasks.variant(task, s).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

# Q1-F1B frozen LQR hyperparameters (docs/experiments/Q1-F1B/suite_result.json "hyperparameters")
LQR_H = {"step": [12.915496650148826, 1.291549665014884], "eight": [1.6681005372000557, 0.03593813663804628]}
FAM_ID_ROV = 1
EPS = 0.10


def _rng_vehicle(seed):
    import numpy as np
    from hydroid_research.design import genprior as G
    return G.draw_truth("rov", np.random.default_rng([int(seed), FAM_ID_ROV, 13]))


def run_k9b(cell, out, log):
    import copy
    import numpy as np
    from hydroid_research.truth import factory
    from hydroid_research.truth.f1b_run import TrajSampler, _in_class, fim_coverage
    s, reps = int(cell["seed"]), int(cell.get("reps", 50))
    v = _rng_vehicle(s)
    rows = []
    for arm in ("in_class", "out_of_class"):
        t0 = time.time()
        T = factory("F1", _in_class(copy.deepcopy(v))) if arm == "in_class" else factory("F1b", copy.deepcopy(v))
        smp = TrajSampler(T, seg_T=400)
        res = fim_coverage(T, reps, 400, np.random.default_rng([s, 16]), sampler=smp, n_pseudo=100000)
        rows.append(dict(part="k9b", seed=s, arm=arm, reps=reps, n=400, coverage_FIM=res["FIM"],
                         coverage_sandwich=res["sandwich"], misfit_over_noise=res["misfit_over_noise"],
                         wall_s=round(time.time() - t0, 1)))
        log(f"k9b seed {s} {arm}: FIM {res['FIM']:.3f} sandwich {res['sandwich']:.3f} "
            f"misfit/noise {res['misfit_over_noise']:.2f} ({time.time() - t0:.0f}s)")
    with open(os.path.join(out, f"k9b_{s}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return dict(n_eval=len(rows))


def run_floor(cell, out, log):
    import copy
    from hydroid_research import tasks as T
    from hydroid_research.bench import q1_cell as Q
    from hydroid_research.truth import factory
    s = int(cell["seed"])
    os.environ.setdefault("HYDROID_Q1_FITCACHE", os.path.join(out, "fitcache"))
    v0, _ = Q.gen_vehicle("rov")
    TT0 = factory("F1b", copy.deepcopy(v0))
    n = 0
    for tname in cell.get("tasks", ["step", "eight"]):
        task = T.tasks_for(v0)[tname]
        c = dict(truth="F1b-gen", kind="eval_seedtruth", family="rov", task=tname, recipe="lqr", hyper=LQR_H[tname],
                 seeds=[s], dirs=5, models=cell.get("models", ["oracle", "oracle_mask", "prior"]), chunk=18,
                 tag=f"floor_rov_{tname}_lqr_s{s}")
        info = Q.eval_seedtruth(c, out, log, v0, TT0, task, tname, "lqr", "lqr", 18, dict(cell=c, tag=c["tag"]),
                                time.time())
        n += info["n_eval"]
    return dict(n_eval=n)


def runner(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int, required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from hydroid_research.bench.q1_cell import _threads
    _threads()
    t0 = time.time()
    raw = json.load(open(a.cells))
    cells = raw.get("jobs") if isinstance(raw, dict) else raw
    job = cells[a.job]
    os.makedirs(a.out, exist_ok=True)

    def log(msg):
        print(time.strftime("%H:%M:%S ") + msg, flush=True)
    infos = []
    for p in job.get("parts", [job]):
        infos.append({"k9b": run_k9b, "floor": run_floor}[p["part"]](p, a.out, log))
    commit = open("COMMIT").read().strip() if os.path.exists("COMMIT") else None
    json.dump(dict(job=a.job, cell=job, parts=infos, wall_s=time.time() - t0, commit=commit),
              open(os.path.join(a.out, f"job_{a.job:04d}.json"), "w"), indent=1)
    json.dump(dict(f1badmit_wall_s=time.time() - t0, f1badmit_n=float(sum(i["n_eval"] for i in infos))),
              open(os.path.join(a.out, "metrics.json"), "w"))


# ------------------------------------------------------------------------------------------------ cells / submit
def _rng(s):
    a, b = map(int, s.split("-"))
    return list(range(a, b + 1))


def make_cells(out, k9b="", floor="", reps=50, per_job=1):
    cs = []
    for s in (_rng(k9b) if k9b else []):
        cs.append(dict(part="k9b", seed=s, reps=reps))
    fl = _rng(floor) if floor else []
    for i in range(0, len(fl), per_job):
        cs.append(dict(parts=[dict(part="floor", seed=s) for s in fl[i:i + per_job]]))
    json.dump(cs, open(out, "w"), indent=1)
    print(len(cs), "cells ->", out)


def submit(cells_path, campaign, est, mem_gb, purpose, go=False):
    """hydroid_research.cluster.submit --dry-run, add needs.mem_gb, then bundle push + submit (stop.validate pattern)."""
    from hydroid_research.cluster import submit as S
    S.main(["--runner", "hydroid_research.bench.f1badmit", "--cells", cells_path, "--campaign", campaign, "--est", str(est),
            "--purpose", purpose, "--dry-run"])
    base = os.path.join(S.ROOT, campaign)
    jp = os.path.join(base, "jobs.json")
    J = json.load(open(jp))
    for j in J["jobs"]:
        j["needs"]["mem_gb"] = 1.0 if j["job_id"].endswith(".canary") else float(mem_gb)
    json.dump(J, open(jp, "w"), indent=1)
    print(f"{len(J['jobs'])} jobs, needs.mem_gb={mem_gb} -> {jp}")
    if not go:
        print("dry run (no --go)")
        return 0
    meta = json.load(open(os.path.join(base, "campaign.json")))
    name = "hydroid_" + campaign.replace("-", "_").replace(".", "_")
    r = S.sh([S.RESEARCH, "bundle", "push", "-p", S.PROJECT, name, meta["push"], meta["push_sha"]], timeout=900)
    if r.returncode:
        raise SystemExit("bundle push failed: " + (r.stderr or r.stdout)[-400:])
    r = S.sh([S.RESEARCH, "submit", "-p", S.PROJECT, jp], timeout=900)
    o = (r.stdout or "") + (r.stderr or "")
    if r.returncode or any(w in o.lower() for w in ("refused", "rejected", "invalid", "error")):
        raise SystemExit(f"submit refused (exit {r.returncode}):\n{o[-2000:]}")
    print(o[-800:])
    json.dump(dict(meta, submitted=time.time()), open(os.path.join(base, "submitted.json"), "w"), indent=1)
    return 0


# ------------------------------------------------------------------------------------------------ analysis
def _tci(x, level=0.95):
    import numpy as np
    from scipy.stats import t as tdist
    x = np.asarray(x, float)
    m = float(x.mean())
    h = float(tdist.ppf(0.5 + level / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return m, m - h, m + h


def analyze(dirs, out):
    import glob
    import numpy as np
    k9, J = [], {}
    for d in dirs:
        for f in glob.glob(os.path.join(d, "**", "k9b_*.csv"), recursive=True):
            k9 += list(csv.DictReader(open(f)))
        for f in glob.glob(os.path.join(d, "**", "floor_rov_*.csv"), recursive=True):
            for r in csv.DictReader(open(f)):
                J[(r["task"], r["model"], int(r["seed"]))] = (float(r["cost"]), r["nonfinite"] == "True")
    res = {}
    if k9:
        by = {}
        for r in k9:
            by.setdefault(r["arm"], {})[int(r["seed"])] = (float(r["coverage_FIM"]), float(r["coverage_sandwich"]),
                                                            float(r["misfit_over_noise"]))
        k = {}
        for arm, d in by.items():
            c = np.array([x[0] for x in d.values()])
            m, lo, hi = _tci(c) if len(c) > 1 else (float(c.mean()), np.nan, np.nan)
            k[arm] = dict(n_vehicles=len(c), seeds=sorted(d), coverage_FIM_mean=m, vehicle_t95=[lo, hi],
                          coverage_FIM_min=float(c.min()), coverage_FIM_max=float(c.max()),
                          coverage_sandwich_mean=float(np.mean([x[1] for x in d.values()])),
                          misfit_over_noise_median=float(np.median([x[2] for x in d.values()])),
                          per_vehicle={str(s): dict(FIM=x[0], sandwich=x[1], misfit_over_noise=x[2])
                                       for s, x in sorted(d.items())})
        ic, oc = k.get("in_class", {}).get("coverage_FIM_mean"), k.get("out_of_class", {}).get("coverage_FIM_mean")
        k["pass"] = bool(ic is not None and oc is not None and ic >= 0.90 and oc < 0.85)
        k["in_class_ge_0.90"] = bool(ic is not None and ic >= 0.90)
        k["out_of_class_lt_0.85"] = bool(oc is not None and oc < 0.85)
        res["k9b"] = k
    fl = {}
    for t in ("step", "eight"):
        seeds = sorted({s for (tt, m, s) in J if tt == t and m == "oracle"} &
                       {s for (tt, m, s) in J if tt == t and m == "oracle_mask"})
        if len(seeds) < 2:
            continue
        a = np.array([J[(t, "oracle_mask", s)][0] for s in seeds])
        b = np.array([J[(t, "oracle", s)][0] for s in seeds])
        nf = int(sum(J[(t, m, s)][1] for s in seeds for m in ("oracle", "oracle_mask")))
        d = (a - b) / b.mean()
        m, lo, hi = _tci(d)
        _, lo3, hi3 = _tci(d, 1 - 0.05 / 3)
        e = dict(n=len(seeds), seeds=seeds, J_oracle_mean=float(b.mean()), J_mask_mean=float(a.mean()),
                 floor_mean=m, floor_regret=max(m, 0.0), ci95=[lo, hi], ci_bonf3=[lo3, hi3], nonfinite=nf,
                 frac_seed_neg=float(np.mean(d < 0)), ub_lt_eps3=bool(hi < EPS / 3),
                 point_le_eps3=bool(max(m, 0.0) <= EPS / 3), per_seed_rel=[float(x) for x in d])
        if all((t, "prior", s) in J for s in seeds):
            p = np.array([J[(t, "prior", s)][0] for s in seeds])
            pm, plo, phi = _tci((p - b) / b.mean())
            e["prior_regret"] = dict(mean=pm, ci95=[plo, phi])
        fl[t] = e
    res["floor_lqr"] = fl
    res["eps"], res["eps_over_3"] = EPS, EPS / 3
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: (v if k != "k9b" else {a: (x.get("coverage_FIM_mean") if isinstance(x, dict) else x)
                                                  for a, x in v.items()}) for k, v in res.items()
                      if k != "floor_lqr"}, indent=1))
    for t, e in fl.items():
        print(t, "n", e["n"], "floor %.4f CI [%.4f, %.4f]" % (e["floor_mean"], *e["ci95"]), "UB<eps/3", e["ub_lt_eps3"])
    return res


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "cells":
        ap = argparse.ArgumentParser()
        ap.add_argument("out")
        ap.add_argument("--k9b", default="")
        ap.add_argument("--floor", default="")
        ap.add_argument("--reps", type=int, default=50)
        ap.add_argument("--per-job", type=int, default=1)
        a = ap.parse_args(argv[1:])
        return make_cells(a.out, a.k9b, a.floor, a.reps, a.per_job)
    if argv and argv[0] == "submit":
        ap = argparse.ArgumentParser()
        ap.add_argument("cells")
        ap.add_argument("campaign")
        ap.add_argument("--est", type=int, required=True)
        ap.add_argument("--mem-gb", type=float, required=True)
        ap.add_argument("--purpose", required=True)
        ap.add_argument("--go", action="store_true")
        a = ap.parse_args(argv[1:])
        return submit(a.cells, a.campaign, a.est, a.mem_gb, a.purpose, a.go)
    if argv and argv[0] == "analyze":
        ap = argparse.ArgumentParser()
        ap.add_argument("dirs", nargs="+")
        ap.add_argument("--out", required=True)
        a = ap.parse_args(argv[1:])
        return analyze(a.dirs, a.out)
    return runner(argv)


if __name__ == "__main__":
    main()
