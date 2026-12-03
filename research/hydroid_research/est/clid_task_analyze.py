"""CLID-TASK analysis: per-task (step, eight), suite mean and held-out step_b; raw and projected M* references; matched
total water (validation charged) and matched design data; readiness as first crossing AND final regret <= eps.

  python -m hydroid_research.est.clid_task_analyze --results DIR [DIR ...] --out results.json [--seeds 800-819]
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

B = 900.0
EPS = (0.1, 0.2)
CAP = 1e3
NB = 4000
SCORES = ("step", "eight", "suite", "step_b")


def boot(fn, n, Bn=NB, seed=7):
    rng = np.random.default_rng(seed)
    v = [fn(rng.integers(0, n, n)) for _ in range(Bn)]
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


def load(dirs, seeds=None):
    runs = {}
    for d in dirs:
        for f in glob.glob(os.path.join(d, "**", "clidtask_s*.json"), recursive=True):
            x = json.load(open(f))
            if seeds is not None and x["seed"] not in seeds:
                continue
            if x["seed"] not in runs:
                runs[x["seed"]] = x
                continue
            y = runs[x["seed"]]                       # merge variant groups of one seed (same stream, same ls)
            assert len(y["ts"]) == len(x["ts"]) and np.allclose(y["ts"], x["ts"], atol=1e-6), ("stream", x["seed"])
            for key in ("rk", "water", "variants", "perr_final", "fit_info"):
                for a, v in x[key].items():
                    y[key].setdefault(a, v)
            for hn in x["held"]:
                for a, v in x["held"][hn].items():
                    y["held"][hn].setdefault(a, v)
    return runs


def _resc(rk, Jr, Js, ref):
    rk = np.asarray(rk, float)
    if ref == "raw":
        return rk
    return np.where(np.abs(rk) >= CAP - 1e-6, rk, np.clip((1 + rk) * Jr / Js - 1, -CAP, CAP))


def series(x, arm, score, ref, clock):
    n = len(x["ts"])
    t = np.asarray(x["ts"], float)
    if clock == "water" and arm != "ls":
        t = t + np.asarray(x["water"][arm], float)
    rf = x["refs"]
    per = {}
    for i, tn in enumerate(x["tasks"]):
        per[tn] = np.maximum(_resc(x["rk"][arm][tn], rf["J_raw"][i], rf["J_san"][i], ref), 0.0)
    if score == "suite":
        r = np.mean([per[tn] for tn in x["tasks"]], 0)
    elif score in per:
        r = per[score]
    else:
        h = x["held_refs"][score]
        r = np.maximum(_resc(x["held"][score][arm], h["J_raw"], h["J_san"], ref), 0.0)
    return t[:n], np.asarray(r)[:n]


def summarise(t, r):
    m = t <= B + 1e-9
    tt, rr = t[m], r[m]
    out = dict(final=float(rr[-1]))
    for e in EPS:
        hit = np.nonzero(rr <= e)[0]
        out[f"ttr{e}"] = float(tt[hit[0]]) if len(hit) else np.inf
        out[f"final_le{e}"] = float(rr[-1] <= e)
    return out


def analyze(runs, arms=None):
    allv = sorted({v for x in runs.values() for v in x["variants"]})
    arms = arms or allv
    ss = sorted(s for s in runs if all(a in runs[s]["water"] for a in arms))   # seeds with every arm
    n = len(ss)
    res = dict(seeds=ss, n=n, arms=arms, per={}, paired={})
    for ref in ("raw", "proj"):
        for sc in SCORES:
            key = f"{ref}|{sc}"
            res["per"][key], res["paired"][key] = {}, {}
            S = {}
            for a, clock in [("ls", "stream")] + [(a, c) for a in arms for c in ("water", "data")]:
                lab = a if a == "ls" else f"{a}|{'matched_water' if clock == 'water' else 'matched_data'}"
                sm = [summarise(*series(runs[s], a, sc, ref, clock)) for s in ss]
                fr = np.array([q["final"] for q in sm])
                d = dict(final_regret=dict(mean=float(fr.mean()), ci=boot(lambda ii: fr[ii].mean(), n)))
                arr = dict(fr=fr)
                for e in EPS:
                    T = np.array([q[f"ttr{e}"] for q in sm])
                    fc = np.isfinite(T).astype(float)
                    fl = np.array([q[f"final_le{e}"] for q in sm])
                    rm = np.maximum(np.minimum(T, B), 1.0)
                    d[f"eps{e}"] = dict(p_first=float(fc.mean()), p_first_ci=boot(lambda ii: fc[ii].mean(), n),
                                        p_final=float(fl.mean()), p_final_ci=boot(lambda ii: fl[ii].mean(), n),
                                        rmst=float(rm.mean()), rmst_ci=boot(lambda ii: rm[ii].mean(), n))
                    arr[e] = (fc, fl, rm)
                res["per"][key][lab] = d
                S[lab] = arr
            b = S["ls"]
            for lab, a in S.items():
                if lab == "ls":
                    continue
                p = dict(final_regret_diff=float((a["fr"] - b["fr"]).mean()),
                         final_regret_diff_ci=boot(lambda ii: (a["fr"][ii] - b["fr"][ii]).mean(), n),
                         n_better=int(np.sum(a["fr"] < b["fr"])), n_worse=int(np.sum(a["fr"] > b["fr"])))
                for e in EPS:
                    fa, la, ma = a[e]
                    fb, lb, mb = b[e]
                    p[f"eps{e}"] = dict(p_first_diff=float(fa.mean() - fb.mean()), p_first_diff_ci=boot(lambda ii: fa[ii].mean() - fb[ii].mean(), n),
                                        p_final_diff=float(la.mean() - lb.mean()), p_final_diff_ci=boot(lambda ii: la[ii].mean() - lb[ii].mean(), n),
                                        rmst_ratio_ls_over_arm=float(mb.mean() / ma.mean()),
                                        rmst_ratio_ci=boot(lambda ii: mb[ii].mean() / ma[ii].mean(), n))
                res["paired"][key][lab] = p
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default=None)
    a = ap.parse_args()
    seeds = None
    if a.seeds:
        lo, hi = map(int, a.seeds.split("-"))
        seeds = set(range(lo, hi + 1))
    r = analyze(load(a.results, seeds))
    json.dump(r, open(a.out, "w"), indent=1)
    print("n", r["n"])
    for key in r["paired"]:
        if not key.startswith("raw") and "suite" not in key and "eight" not in key:
            continue
        b = r["per"][key]["ls"]
        print(key, "ls", round(b["final_regret"]["mean"], 3), {e: (b[f"eps{e}"]["p_first"], b[f"eps{e}"]["p_final"]) for e in EPS})
        for lab, p in r["paired"][key].items():
            if "water" not in lab:
                continue
            m = r["per"][key][lab]
            print("  ", lab, round(m["final_regret"]["mean"], 3), "diff", round(p["final_regret_diff"], 3),
                  [round(c, 3) for c in p["final_regret_diff_ci"]], {e: (m[f"eps{e}"]["p_first"], m[f"eps{e}"]["p_final"]) for e in EPS},
                  "rmst", {e: round(p[f"eps{e}"]["rmst_ratio_ls_over_arm"], 2) for e in EPS})


if __name__ == "__main__":
    main()
