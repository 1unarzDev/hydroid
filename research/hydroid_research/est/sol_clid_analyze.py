"""SOL-CLID / SOL-VDES analysis: per-arm readiness metrics under the raw and projected M* references, at matched total
water (validation flights charged) and at matched design data (validation free), paired seed bootstrap vs LS-latest.

  python -m hydroid_research.est.sol_clid_analyze --results DIR [DIR ...] --out results.json [--seeds 800-819]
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


def boot(fn, n, Bn=NB, seed=7):
    rng = np.random.default_rng(seed)
    v = [fn(rng.integers(0, n, n)) for _ in range(Bn)]
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


def load(dirs, pat="clid_s*.json", seeds=None):
    runs = {}
    for d in dirs:
        for f in glob.glob(os.path.join(d, "**", pat), recursive=True):
            x = json.load(open(f))
            if seeds is not None and x["seed"] not in seeds:
                continue
            if x["seed"] not in runs:
                runs[x["seed"]] = x
                continue
            y = runs[x["seed"]]                      # merge variant groups of the same seed (same stream, same ls)
            assert np.allclose(y["ts"], x["ts"]), ("stream differs", x["seed"])
            for key in ("regret", "perr", "n_flights", "variants", "phis", "flight_s"):
                for a, v in x.get(key, {}).items():
                    y.setdefault(key, {}).setdefault(a, v)
    return runs


def series(x, arm, ref, clock):
    """[(t, regret)] for arm; ref raw|proj; clock stream|charged."""
    rf = x["refs"]
    Jr, Js = np.asarray(rf["J_raw"]), np.asarray(rf["J_san"])
    out = []
    nfl = x.get("n_flights", {}).get(arm)
    fs = x.get("flight_s", {})
    var = x.get("variants", {}).get(arm)
    per = 0.0
    if var is not None:
        per = float(np.mean([fs[t] for t in var["tasks"]])) + x.get("overhead_s", 10.0)
    for j, r in enumerate(x["regret"][arm]):
        if ref == "raw":
            reg = r["lqr"]
        else:
            rk = np.asarray(r["rk"], float)
            rs = np.where(np.abs(rk) >= CAP - 1e-6, rk, np.clip((1 + rk) * Jr / Js - 1, -CAP, CAP))
            reg = float(np.mean(np.maximum(rs, 0.0)))
        t = r["t"]
        if clock == "charged" and nfl is not None:
            t = t + per * nfl[j]
        out.append((t, reg, j))
    return out


def ttr(s, e):
    for t, r, _ in s:
        if t > B + 1e-9:
            break
        if r <= e:
            return t
    return np.inf


def final(s):
    return [p for p in s if p[0] <= B + 1e-9][-1]


def arm_metrics(runs, arm, ref, clock, perr_key=None):
    ss = sorted(runs)
    n = len(ss)
    S = {s: series(runs[s], arm, ref, clock) for s in ss}
    fr = np.array([final(S[s])[1] for s in ss])
    jf = [final(S[s])[2] for s in ss]
    pe = {k: np.array([runs[s]["perr"][arm][j][k] for s, j in zip(ss, jf)]) for k in ("raw", "proj")}
    d = dict(n=n, final_regret=dict(mean=float(fr.mean()), median=float(np.median(fr)),
                                    ci=boot(lambda ii: fr[ii].mean(), n)),
             perr_final={k: dict(median=float(np.median(v)), mean=float(v.mean())) for k, v in pe.items()},
             final_k_median=float(np.median(jf)))
    arr = dict(fr=fr, pe=pe)
    for e in EPS:
        T = np.array([ttr(S[s], e) for s in ss])
        rd = np.isfinite(T).astype(float)
        rm = np.maximum(np.minimum(T, B), 1.0)
        arr[e] = (rd, rm)
        d[f"eps{e}"] = dict(p_ready=float(rd.mean()), p_ready_ci=boot(lambda ii: rd[ii].mean(), n),
                            rmst=float(rm.mean()), rmst_ci=boot(lambda ii: rm[ii].mean(), n))
    return d, arr


def paired(a, b, n):
    """a = arm, b = ls."""
    xa, xb = a["fr"], b["fr"]
    out = dict(final_regret_diff=float((xa - xb).mean()), final_regret_diff_ci=boot(lambda ii: (xa[ii] - xb[ii]).mean(), n),
               final_regret_rel=float(xa.mean() / xb.mean() - 1), n_better=int(np.sum(xa < xb)), n_worse=int(np.sum(xa > xb)),
               perr_final_median_diff={k: float(np.median(a["pe"][k]) - np.median(b["pe"][k])) for k in ("raw", "proj")},
               perr_n_closer={k: int(np.sum(a["pe"][k] < b["pe"][k])) for k in ("raw", "proj")})
    for e in EPS:
        ra, ma = a[e]
        rb, mb = b[e]
        out[f"eps{e}"] = dict(p_ready_diff=float(ra.mean() - rb.mean()), p_ready_diff_ci=boot(lambda ii: ra[ii].mean() - rb[ii].mean(), n),
                              rmst_ratio_ls_over_arm=float(mb.mean() / ma.mean()),
                              rmst_ratio_ci=boot(lambda ii: mb[ii].mean() / ma[ii].mean(), n))
    return out


def analyze(runs, arms=None, base="ls"):
    ss = sorted(runs)
    n = len(ss)
    x0 = runs[ss[0]]
    arms = arms or [a for a in x0["regret"] if a != base]
    res = dict(seeds=ss, n=n, arms=arms, per={}, paired={})
    for ref in ("raw", "proj"):
        res["per"][ref], res["paired"][ref] = {}, {}
        mb, ab = arm_metrics(runs, base, ref, "stream")
        res["per"][ref][base] = mb
        for a in arms:
            for clock, tag in (("charged", "matched_water"), ("stream", "matched_data")):
                m, aa = arm_metrics(runs, a, ref, clock)
                res["per"][ref][f"{a}|{tag}"] = m
                res["paired"][ref][f"{a}|{tag}"] = paired(aa, ab, n)
    # LS at the CLID final checkpoint under matched water (matched-checkpoint control, as CTRL-EST)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--pat", default="clid_s*.json")
    ap.add_argument("--vdes", nargs="*", default=None, help="SOL-VDES result dirs: arm vdes_ls vs ls (protocol_ls)")
    ap.add_argument("--arms", nargs="*", default=None)
    a = ap.parse_args()
    seeds = None
    if a.seeds:
        lo, hi = map(int, a.seeds.split("-"))
        seeds = set(range(lo, hi + 1))
    runs = load(a.results, a.pat, seeds)
    arms = a.arms
    if a.vdes:
        vd = load(a.vdes, "vdes_s*.json", seeds)
        for sd in list(runs):
            if sd not in vd:
                runs.pop(sd)
                continue
            runs[sd]["regret"]["vdes_ls"] = vd[sd]["regret"]["vdes_ls"]
            runs[sd]["perr"]["vdes_ls"] = vd[sd]["perr"]["vdes_ls"]
        arms = ["vdes_ls"]
    r = analyze(runs, arms)
    json.dump(r, open(a.out, "w"), indent=1)
    for ref in ("raw", "proj"):
        print(ref, "ls", round(r["per"][ref]["ls"]["final_regret"]["mean"], 4),
              {e: r["per"][ref]["ls"][f"eps{e}"]["p_ready"] for e in EPS})
        for k, p in r["paired"][ref].items():
            m = r["per"][ref][k]
            print(" ", k, "fr", round(m["final_regret"]["mean"], 4), "diff", round(p["final_regret_diff"], 4),
                  [round(c, 4) for c in p["final_regret_diff_ci"]], "pready", {e: m[f"eps{e}"]["p_ready"] for e in EPS},
                  "perr", {kk: round(v, 3) for kk, v in p["perr_final_median_diff"].items()})


if __name__ == "__main__":
    main()
