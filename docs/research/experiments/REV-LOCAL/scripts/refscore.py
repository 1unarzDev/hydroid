"""REV-LOCAL task 3b + noise floor: rescore stored per-task LQR regrets of Q2-F1B (0-19) and C2B (200-219) against a
SANITIZED M*_rich reference (design.model.sanitize, the same projection every arm's model gets), using
J_k = J*_raw,k (1 + r_k) and r'_k = J_k / J*_san,k - 1 (exact for the stored per-task signed relative changes; entries
at the +-1e3 cap stay capped). Also: regret-evaluation noise floor from per-variant costs (refs.jsonl noise_costs).
Post hoc: the ceiling's own rollouts were scored against raw M*.
"""
import csv
import json
import os
from collections import defaultdict

import numpy as np

EXP = os.path.expanduser("~/hydroid/docs/experiments")
OUT = f"{EXP}/REV-LOCAL"
SETS = {"F1b_0-19": f"{EXP}/Q2-F1B", "F1b_200-219": f"{EXP}/Q2-F1B/c2b"}
EPS = (0.05, 0.1, 0.2, 0.3)
B = 900.0
CAP = 1e3


def boot(fn, n, Bn=4000, seed=7):
    rng = np.random.default_rng(seed)
    v = [fn(rng.integers(0, n, n)) for _ in range(Bn)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def rm(x):
    return np.maximum(np.minimum(np.asarray(x, float), B), 1.0)


def main():
    refs = {}
    for line in open(f"{OUT}/raw/refs.jsonl"):
        r = json.loads(line)
        refs[r["seed"]] = r
    out = dict(n_seeds_with_refs=len(refs), sanitized={}, noise_floor={}, reference_shift={})
    # reference shift
    sh = []
    for s, r in sorted(refs.items()):
        jr = np.mean(r["J_mstar_raw"], 1)
        js = np.mean(r["J_mstar_san"], 1)
        kr = np.array(r["kr_mstar"])
        kc = np.array(r["kr_card"])
        sh.append(dict(seed=s, J_raw=jr.tolist(), J_san=js.tolist(), rel_san_vs_raw=(js / jr - 1).tolist(),
                       n_kr_clamped=int(np.sum(kr < 0.2 * kc)), theta_changed=r["sanitize_maxabs_change"].get("Theta", 0) > 0))
    out["reference_shift"] = dict(per_seed=sh,
                                  median_rel_san_vs_raw_step=float(np.median([x["rel_san_vs_raw"][0] for x in sh])),
                                  median_rel_san_vs_raw_eight=float(np.median([x["rel_san_vs_raw"][1] for x in sh])),
                                  mean_suite_rel_san_vs_raw=float(np.mean([np.mean(x["rel_san_vs_raw"]) for x in sh])),
                                  n_seeds_kr_clamp_binds=int(sum(x["n_kr_clamped"] > 0 for x in sh)),
                                  kr_clamped_per_seed=[x["n_kr_clamped"] for x in sh])
    for name, path in SETS.items():
        runs, runs_raw = defaultdict(list), defaultdict(list)
        for r in csv.DictReader(open(os.path.join(path, "results_regret.csv"))):
            t, s = float(r["t"]), int(r["seed"])
            if t > B + 1e-9 or s not in refs:
                continue
            jr = np.mean(refs[s]["J_mstar_raw"], 1)
            js = np.mean(refs[s]["J_mstar_san"], 1)
            rk = np.array([float(r["lqr@step"]), float(r["lqr@eight"])])
            rn = np.where(np.abs(rk) >= CAP - 1e-6, rk, (1 + rk) * jr / js - 1)
            rn = np.clip(rn, -CAP, CAP)
            runs[(r["arm"], s)].append((t, float(np.mean(np.maximum(rn, 0))), float(np.mean(rn)), float(np.mean(rn < 0))))
            runs_raw[(r["arm"], s)].append((t, float(r["lqr"])))
        for k in runs:
            runs[k].sort()
            runs_raw[k].sort()
        arms = sorted({a for a, _ in runs})
        seeds = sorted({s for _, s in runs})
        ttr = lambda rr, e, i=1: next((x[0] for x in rr if x[i] <= e), np.inf)

        def ratio(R, num, den, e, i=1):
            Tn = rm([ttr(R[(num, s)], e, i) for s in seeds])
            Td = rm([ttr(R[(den, s)], e, i) for s in seeds])
            return dict(ratio=float(Tn.mean() / Td.mean()), ci=boot(lambda ii: Tn[ii].mean() / Td[ii].mean(), len(seeds)),
                        ready_num=float(np.mean(Tn < B)), ready_den=float(np.mean(Td < B)))
        heads = [("P1", "protocol_ls", "ceiling_ttr")]
        heads += [("C2", "protocol_ls", "c2_bias"), ("C2_unbiased", "protocol_ls", "c2")] if "c2_bias" in arms else \
            [("C2b", "protocol_ls", "c2b"), ("C2", "protocol_ls", "c2")]
        d = dict(n_seeds=len(seeds), ratios={}, per_arm={})
        for e in EPS:
            d["ratios"][str(e)] = {lab: dict(raw_ref_clipped=ratio(runs_raw, n, dd, e), san_ref_clipped=ratio(runs, n, dd, e, 1),
                                             san_ref_signed=ratio(runs, n, dd, e, 2)) for lab, n, dd in heads}
        for a in arms:
            fin = [runs[(a, s)][-1] for s in seeds if (a, s) in runs]
            finr = [runs_raw[(a, s)][-1][1] for s in seeds if (a, s) in runs]
            d["per_arm"][a] = dict(final_mean_raw_ref=float(np.mean(finr)), final_mean_san_ref=float(np.mean([x[1] for x in fin])),
                                   final_median_san_ref=float(np.median([x[1] for x in fin])),
                                   clipfrac_final_san_ref=float(np.mean([x[3] for x in fin])),
                                   clipfrac_all_san_ref=float(np.mean([x[3] for s in seeds if (a, s) in runs for x in runs[(a, s)]])),
                                   n_final_ready_0p1_san=int(sum(x[1] <= 0.1 for x in fin)),
                                   n_final_ready_0p1_raw=int(sum(x <= 0.1 for x in finr)))
        out["sanitized"][name] = d
    # noise floor: 3-variant ratio-of-means regret of fixed cards, resampled from 12 variants
    nf = []
    rng = np.random.default_rng(11)
    for s, r in sorted(refs.items()):
        C = np.array(r.get("noise_costs") or [])
        if C.ndim != 3:
            continue
        labs = r["noise_cards"]
        Js = C[labs.index("mstar_raw")]                      # (tasks, 12)
        for ci, lab in enumerate(labs):
            if lab == "mstar_raw":
                continue
            Jm = C[ci]
            full = np.mean([(Jm[k].mean() - Js[k].mean()) / Js[k].mean() for k in range(Jm.shape[0])])
            sub = []
            for _ in range(2000):
                ii = rng.choice(Jm.shape[1], 3, replace=False)
                sub.append(np.mean([(Jm[k, ii].mean() - Js[k, ii].mean()) / Js[k, ii].mean() for k in range(Jm.shape[0])]))
            stored3 = np.mean([(Jm[k, :3].mean() - Js[k, :3].mean()) / Js[k, :3].mean() for k in range(Jm.shape[0])])
            nf.append(dict(seed=s, card=lab, regret_12var=float(full), regret_vars012=float(stored3),
                           sd_3var=float(np.std(sub)), rel_sd_3var=float(np.std(sub) / max(abs(full), 1e-9))))
    pm = [x for x in nf if x["card"] == "phi_star_mask"]
    out["noise_floor"] = dict(per_card=nf, sigma_phi_star_median=float(np.median([x["sd_3var"] for x in pm])) if pm else None,
                              sigma_phi_star_max=float(np.max([x["sd_3var"] for x in pm])) if pm else None,
                              note="regret evaluation is deterministic (fixed variant seeds 0-2): repeated evaluation of a "
                                   "fixed card gives identical values (noise 0). sigma = SD of the 3-variant regret over "
                                   "random 3-of-12 variant draws (variant-sampling noise) for the phi_star (mask-oracle) "
                                   "card, whose regret is near eps.")
    json.dump(out, open(f"{OUT}/refscore.json", "w"), indent=1, default=float)
    print("reference shift", {k: v for k, v in out["reference_shift"].items() if k != "per_seed"})
    for name, d in out["sanitized"].items():
        for e in ("0.1", "0.2"):
            for lab, v in d["ratios"][e].items():
                print(name, e, lab, {k: (round(x["ratio"], 3), [round(c, 2) for c in x["ci"]], x["ready_num"], x["ready_den"]) for k, x in v.items()})
        for a, v in d["per_arm"].items():
            print("  ", name, a, {k: round(x, 3) for k, x in v.items()})
    print("noise", {k: v for k, v in out["noise_floor"].items() if k != "per_card"})
    for x in nf:
        print("  ", x)


if __name__ == "__main__":
    main()
