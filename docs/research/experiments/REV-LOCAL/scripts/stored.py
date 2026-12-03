"""REV-LOCAL (D0063 R3): drift robustness, final-state readiness, headroom-vs-eps, signed-vs-clipped ratios and
clipped fraction, all from STORED per-checkpoint regret (no re-simulation).

  python stored.py [--sigma S] [--out DIR]

--sigma: regret-evaluation noise floor (SD of the 3-variant regret estimate near readiness), from local.py noise.
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np

EXP = os.path.expanduser("~/hydroid/docs/experiments")
SETS = {"F1b_0-19": f"{EXP}/Q2-F1B", "F1b_200-219": f"{EXP}/Q2-F1B/c2b", "T3_400-419": f"{EXP}/P3-T3/exploratory"}
EPS = (0.05, 0.1, 0.2, 0.3)
B = 900.0


def load(path, col="lqr"):
    runs = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(path, "results_regret.csv"))):
        t = float(r["t"])
        if t > B + 1e-9:
            continue
        runs[(r["arm"], int(r["seed"]))].append((t, float(r[col]), float(r["lqr_clipfrac"] or 0)))
    for k in runs:
        runs[k].sort()
    pri = {}
    for r in csv.DictReader(open(os.path.join(path, "results_prior.csv"))):
        pri[int(r["seed"])] = (float(r["prior_lqr"]), float(r["prior_lqr_signed"]))
    return runs, pri


def drift_one(rr, e, sigma, hyst=1.5, nconsec=2):
    """Per-run drift flags after the first crossing of eps."""
    v = np.array([x[1] for x in rr])
    t = np.array([x[0] for x in rr])
    k = next((i for i, x in enumerate(v) if x <= e), None)
    if k is None:
        return None
    post = v[k + 1:]
    single = bool(np.any(post > e))
    # hysteresis: > hyst*eps on >= nconsec consecutive checkpoints
    above = post > hyst * e
    run, hy = 0, False
    for a in above:
        run = run + 1 if a else 0
        if run >= nconsec:
            hy = True
            break
    nf = bool(np.any(post > e + 2.0 * sigma)) if sigma is not None else None
    nf_h = None
    if sigma is not None:
        ab = post > max(hyst * e, e + 2.0 * sigma)
        run, nf_h = 0, False
        for a in ab:
            run = run + 1 if a else 0
            if run >= nconsec:
                nf_h = True
                break
    j = next((i for i in range(k + 1, len(v)) if v[i] > e), None)
    return dict(t_cross=float(t[k]), single=single, hyst=hy, noisefloor=nf, noisefloor_hyst=nf_h,
                final_ready=bool(v[-1] <= e), final=float(v[-1]), max_after=float(post.max()) if len(post) else None,
                s_to_reexceed=float(t[j] - t[k]) if j is not None else None, n_after=int(len(post)))


def boot(fn, n, Bn=4000, seed=7):
    rng = np.random.default_rng(seed)
    v = [fn(rng.integers(0, n, n)) for _ in range(Bn)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def ttr(rr, e):
    return next((t for t, v, _ in rr if v <= e), np.inf)


def rm(x):
    return np.maximum(np.minimum(np.asarray(x, float), B), 1.0)


def ratio(runs, num, den, e, seeds):
    Tn = rm([ttr(runs[(num, s)], e) if num != "prior" else np.inf for s in seeds])
    Td = rm([ttr(runs[(den, s)], e) for s in seeds])
    ci = boot(lambda ii: Tn[ii].mean() / Td[ii].mean(), len(seeds))
    return dict(num=num, den=den, n=len(seeds), ratio=float(Tn.mean() / Td.mean()), ci=ci,
                ready_num=float(np.mean(Tn < B)), ready_den=float(np.mean(Td < B)),
                censoring_dominated=bool(np.mean(Tn >= B) > 0.5 and np.mean(Td >= B) > 0.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sigma", type=float, default=None)
    ap.add_argument("--out", default=f"{EXP}/REV-LOCAL")
    a = ap.parse_args()
    res = dict(sigma_noise_floor=a.sigma, definitions=dict(
        single="original C4 statistic: any later checkpoint > eps after first crossing",
        hyst="regret > 1.5 eps on >= 2 consecutive checkpoints after first crossing",
        noisefloor="any later checkpoint > eps + 2 sigma (sigma = regret-evaluation noise floor)",
        noisefloor_hyst="> max(1.5 eps, eps + 2 sigma) on >= 2 consecutive checkpoints",
        final_ready="regret at the last checkpoint <= 900 s is <= eps",
        checkpoints="every primitive completion (per-run, irregular), t <= 900 s"),
        drift={}, drift_pooled={}, headroom={}, signed_vs_clipped={}, clipped_fraction={})
    pooled = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    for name, path in SETS.items():
        runs, pri = load(path)
        runs_s, _ = load(path, "lqr_signed")
        arms = sorted({x for x, _ in runs})
        seeds = sorted({s for _, s in runs})
        res["drift"][name] = {}
        for arm in arms:
            d = {}
            for e in EPS:
                per = {s: drift_one(runs[(arm, s)], e, a.sigma) for s in seeds if (arm, s) in runs}
                cr = {s: x for s, x in per.items() if x is not None}
                c = dict(n_runs=len(per), n_crossed=len(cr))
                for key in ("single", "hyst", "noisefloor", "noisefloor_hyst"):
                    c[f"n_{key}"] = (sum(bool(x[key]) for x in cr.values()) if a.sigma is not None or
                                     key in ("single", "hyst") else None)
                c["n_final_ready"] = sum(x["final_ready"] for x in cr.values())
                c["n_final_ready_all_runs"] = c["n_final_ready"]   # never-crossed runs cannot be final-ready
                c["median_s_to_reexceed"] = (float(np.median([x["s_to_reexceed"] for x in cr.values()
                                                              if x["s_to_reexceed"] is not None]))
                                             if any(x["s_to_reexceed"] is not None for x in cr.values()) else None)
                c["median_max_after_over_eps"] = (float(np.median([x["max_after"] / e for x in cr.values()
                                                                   if x["max_after"] is not None])) if cr else None)
                c["per_seed"] = {str(s): x for s, x in cr.items()}
                d[str(e)] = c
                for key in ("n_runs", "n_crossed", "n_single", "n_hyst", "n_noisefloor", "n_noisefloor_hyst",
                            "n_final_ready"):
                    if c.get(key) is not None:
                        pooled[arm][str(e)][key] += c[key]
            res["drift"][name][arm] = d
        # headroom vs eps (P1 = protocol_ls / ceiling_ttr), clipped and signed
        res["headroom"][name] = {}
        res["signed_vs_clipped"][name] = {}
        heads = [("P1", "protocol_ls", "ceiling_ttr")]
        if "c2_bias" in arms:
            heads += [("C2", "protocol_ls", "c2_bias"), ("C2_unbiased", "protocol_ls", "c2")]
        if "c2b" in arms:
            heads += [("C2b", "protocol_ls", "c2b"), ("C2", "protocol_ls", "c2")]
        for e in EPS:
            res["headroom"][name][str(e)] = ratio(runs, "protocol_ls", "ceiling_ttr", e, seeds)
            res["signed_vs_clipped"][name][str(e)] = {
                lab: dict(clipped=ratio(runs, n, dd, e, seeds), signed=ratio(runs_s, n, dd, e, seeds))
                for lab, n, dd in heads}
        cf = {}
        for arm in arms:
            allc = [x[2] for s in seeds if (arm, s) in runs for x in runs[(arm, s)]]
            fin = [runs[(arm, s)][-1][2] for s in seeds if (arm, s) in runs]
            sgn = [runs_s[(arm, s)][-1][1] for s in seeds if (arm, s) in runs]
            cl = [runs[(arm, s)][-1][1] for s in seeds if (arm, s) in runs]
            cf[arm] = dict(clipfrac_all_checkpoints=float(np.mean(allc)), clipfrac_final=float(np.mean(fin)),
                           n_runs_any_clipped_final=int(sum(f > 0 for f in fin)),
                           final_mean_clipped=float(np.mean(cl)), final_mean_signed=float(np.mean(sgn)),
                           final_median_signed=float(np.median(sgn)))
        res["clipped_fraction"][name] = cf
    res["drift_pooled"] = {arm: {e: dict(v) for e, v in d.items()} for arm, d in pooled.items()}
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "stored_results.json"), "w"), indent=1, default=float)
    # compact print
    for name in SETS:
        print("==", name)
        for arm, d in res["drift"][name].items():
            print(" ", arm, " | ".join(f"e{e}: cr {d[e]['n_crossed']} sgl {d[e]['n_single']} hy {d[e]['n_hyst']} "
                                       f"nf {d[e]['n_noisefloor']} nfh {d[e]['n_noisefloor_hyst']} fin {d[e]['n_final_ready']}"
                                       for e in d))
    print("== pooled")
    for arm, d in res["drift_pooled"].items():
        print(" ", arm, {e: dict(v) for e, v in d.items()})
    print("== headroom P1 by eps")
    for name in SETS:
        print(" ", name, {e: (round(v["ratio"], 2), [round(x, 2) for x in v["ci"]], v["ready_num"], v["ready_den"])
                          for e, v in res["headroom"][name].items()})
    print("== signed vs clipped (eps 0.1, 0.2)")
    for name in SETS:
        for e in ("0.1", "0.2"):
            for lab, v in res["signed_vs_clipped"][name][e].items():
                print(" ", name, e, lab, "clipped", round(v["clipped"]["ratio"], 3), [round(x, 2) for x in v["clipped"]["ci"]],
                      "signed", round(v["signed"]["ratio"], 3), [round(x, 2) for x in v["signed"]["ci"]])
    print("== clipped fraction")
    for name in SETS:
        for arm, v in res["clipped_fraction"][name].items():
            print(" ", name, arm, {k: round(x, 3) for k, x in v.items()})


if __name__ == "__main__":
    main()
