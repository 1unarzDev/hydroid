"""GEN-V0 analysis: P2 first pass (named vehicles vs published sets and vs the generated distribution), chain
comparison over the corpus, filter pass rates, invariants. Writes docs/experiments/GEN-V0/{results.csv,
support.csv, chains.csv, diagnostics.json}.

    python -m hydroid_research.gen.p2 --corpus ~/.cache/marine-runs/2026-12/hydroid/gen_v0 --out docs/experiments/GEN-V0
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib

import numpy as np

from hydroid_research.gen import coeffs, grammar, named, shard

FEATURES = ["a_u", "a_v", "a_r", "q_u", "q_v", "q_r"]
N_DRAWS = 40
USE_L2 = True
INDEPENDENT = {"remus100": "Prestero 2001 (semi-empirical estimates, not measured)",
               "cybership2": "Skjetne 2004 (damping towed/adaptive measured; added mass estimated)",
               "roboboat_cat": "fit_cal.json (identified on the real boat; a22 close to its legacy prior)"}
CORE = ["A_u", "A_v", "A_w", "A_r", "Dq_u", "Dq_v", "Dq_r", "F_u_ref", "F_v_ref", "N_r_ref", "Yuv", "Nuv", "Yur_noRB",
        "Nur", "Yuudr", "Nuudr", "Tf", "Th_Y_r"]


def features_from_vals(v, length):
    """Dimensionless coefficient groups available for published sets: added mass over rigid mass/inertia, quadratic
    damping x length over mass, yaw quadratic damping over inertia."""
    m, Izz = v["m"], v["Izz"]
    f = dict(a_u=v.get("A_u"), a_v=v.get("A_v"), a_r=v.get("A_r") / Izz if "A_r" in v else None,
             q_u=v["Dq_u"] * length / m if "Dq_u" in v else None, q_v=v["Dq_v"] * length / m if "Dq_v" in v else None,
             q_r=v["Dq_r"] / Izz if "Dq_r" in v else None)
    if f["a_u"] is not None:
        f["a_u"] /= m
    if f["a_v"] is not None:
        f["a_v"] /= m
    return f


def corpus_features(Z, chain):
    m = Z[f"{chain}_Mrb6"][:, 0, 0]
    Izz = Z[f"{chain}_Mrb6"][:, 5, 5]
    Ma, Dq, L = Z[f"{chain}_Ma6"], Z[f"{chain}_Dq6"], Z["length"]
    return dict(a_u=Ma[:, 0, 0] / m, a_v=Ma[:, 1, 1] / m, a_r=Ma[:, 5, 5] / Izz, q_u=Dq[:, 0] * L / m,
                q_v=Dq[:, 1] * L / m, q_r=Dq[:, 5] / Izz)


def design_length(d):
    lo = np.min([np.asarray(p.pos) - p.extents() / 2 for p in d.prims], 0)
    hi = np.max([np.asarray(p.pos) + p.extents() / 2 for p in d.prims], 0)
    return float(hi[0] - lo[0])


def ratio_table():
    pub = named.published()
    rows, cards = [], {}
    for nm in named.NAMED:
        d = named.design(nm)
        card = coeffs.vehicle_card(d, perturbed=False)       # point estimate = unperturbed truth chain
        cards[nm] = card
        refs = named.REF_SPEED[nm]
        t = named.add_ref_forces(named.chain_values(card, "truth"), refs)
        p = named.add_ref_forces(named.chain_values(card, "prior"), refs)
        t2 = named.add_ref_forces(named.chain_values(coeffs.vehicle_card(d, perturbed=False, l2=True), "truth"), refs)
        # the generator's truth DISTRIBUTION for this exact geometry: perturbation draws (seed only drives them)
        draws = []
        for k in range(N_DRAWS):
            d.seed = 1000 + k
            draws.append(named.add_ref_forces(named.chain_values(coeffs.vehicle_card(d, l2=USE_L2), "truth"), refs))
        d.seed = 0
        sets = {s: named.add_ref_forces(v, refs) for s, v in pub[nm].items()}
        keys = sorted(set().union(*[set(v) for v in sets.values()]))
        for k in keys:
            vals = [v[k] for v in sets.values() if k in v]
            lo, hi = min(vals), max(vals)
            if len(vals) == 1:          # single set: published spread taken as the ~2x of goal.md §1
                lo, hi = (lo / 2, hi * 2) if lo > 0 else (lo * 2, hi / 2)
            for s, v in sets.items():
                if k not in v:
                    continue
                pv = v[k]
                rt = t.get(k, np.nan) / pv if pv != 0 else np.nan
                rt2 = t2.get(k, np.nan) / pv if pv != 0 else np.nan
                rp = p.get(k, np.nan) / pv if pv != 0 else np.nan
                band = np.array([dr.get(k, np.nan) for dr in draws])
                lo5, hi95 = (np.nanpercentile(band, 5), np.nanpercentile(band, 95)) if np.isfinite(band).any() \
                    else (np.nan, np.nan)
                rows.append(dict(vehicle=nm, source=s, coef=k, core=k in CORE, published=pv, truth=t.get(k, np.nan),
                                 truth_p5=lo5, truth_p95=hi95,
                                 pub_in_truth_band=bool(min(lo5, hi95) <= pv <= max(lo5, hi95)) if np.isfinite(lo5) else False,
                                 prior=p.get(k, np.nan), truth_l2=t2.get(k, np.nan), ratio_truth=rt,
                                 ratio_truth_l2=rt2, ratio_prior=rp,
                                 truth_l2_in_spread=bool(min(lo, hi) <= t2.get(k, np.nan) <= max(lo, hi)),
                                 truth_in_spread=bool(min(lo, hi) <= t.get(k, np.nan) <= max(lo, hi)),
                                 prior_in_spread=bool(min(lo, hi) <= p.get(k, np.nan) <= max(lo, hi)),
                                 n_sets=len(vals)))
    return rows, cards


def support_table(Z, cards):
    """Published sets of each named vehicle vs the (thinned) corpus distribution of its family."""
    pub = named.published()
    rows = []
    for nm, (fam, _) in named.NAMED.items():
        sel = Z["family"] == fam
        L = design_length(cards[nm]["design"])
        cands = {f"published:{s}": features_from_vals(v, L) for s, v in pub[nm].items()}
        cands["encoded:truth"] = features_from_vals(named.chain_values(cards[nm], "truth"), L)
        for chain in ("truth", "prior"):
            F = corpus_features({k: v[sel] for k, v in Z.items()}, chain)
            for cname, f in cands.items():
                inside, pct = [], {}
                for k in FEATURES:
                    if f.get(k) is None or not np.isfinite(f[k]):
                        continue
                    x = F[k]
                    pct[k] = float(np.mean(x <= f[k]) * 100)
                    inside.append(bool(x.min() <= f[k] <= x.max()))
                    rows.append(dict(vehicle=nm, family=fam, corpus_chain=chain, candidate=cname, feature=k,
                                     value=f[k], corpus_min=float(x.min()), corpus_p50=float(np.median(x)),
                                     corpus_max=float(x.max()), percentile=pct[k], inside=inside[-1]))
    return rows


def chain_table(Z):
    """Per family and coefficient: median and IQR of log(prior/truth), Spearman rank correlation across vehicles."""
    rows = []
    pairs = [("A_u", lambda c: Z[f"{c}_Ma6"][:, 0, 0]), ("A_v", lambda c: Z[f"{c}_Ma6"][:, 1, 1]),
             ("A_w", lambda c: Z[f"{c}_Ma6"][:, 2, 2]), ("A_r", lambda c: Z[f"{c}_Ma6"][:, 5, 5]),
             ("Izz", lambda c: Z[f"{c}_Mrb6"][:, 5, 5]), ("Dq_u", lambda c: Z[f"{c}_Dq6"][:, 0]),
             ("Dq_v", lambda c: Z[f"{c}_Dq6"][:, 1]), ("Dq_r", lambda c: Z[f"{c}_Dq6"][:, 5]),
             ("Dl_u", lambda c: Z[f"{c}_Dl6"][:, 0]), ("Theta_Yuv", lambda c: Z[f"{c}_Theta"][:, 1, coeffs.IDX["uv"]]),
             ("Theta_Nur", lambda c: Z[f"{c}_Theta"][:, 2, coeffs.IDX["ur"]]),
             ("fmax0", lambda c: Z[f"{c}_fmax"][:, 0])]
    base = {"A_u": Z["truthbase_Ma6"][:, 0, 0], "A_v": Z["truthbase_Ma6"][:, 1, 1], "A_r": Z["truthbase_Ma6"][:, 5, 5],
            "Dq_u": Z["truthbase_Dq6"][:, 0], "Dq_v": Z["truthbase_Dq6"][:, 1], "Dq_r": Z["truthbase_Dq6"][:, 5]}

    def rank(x):
        r = np.empty(len(x))
        r[np.argsort(x)] = np.arange(len(x))
        return r

    for fam in grammar.FAMILIES:
        sel = Z["family"] == fam
        for name, fn in pairs:
            t, p = fn("truth")[sel], fn("prior")[sel]
            ok = (np.abs(t) > 1e-9) & (np.abs(p) > 1e-9) & np.isfinite(t) & np.isfinite(p) & (np.sign(t) == np.sign(p))
            if ok.sum() < 10:
                rows.append(dict(family=fam, coef=name, n=int(ok.sum())))
                continue
            lr = np.log(p[ok] / t[ok])
            rho = float(np.corrcoef(rank(t[ok]), rank(p[ok]))[0, 1])
            extra = {}
            if name in base:          # same statistics against the UNPERTURBED truth (what V0 had)
                tb = base[name][sel][ok]
                lb = np.log(p[ok] / tb)
                extra = dict(base_median_ratio=float(np.exp(np.median(lb))), base_sd_log_ratio=float(lb.std()))
            rows.append(dict(family=fam, coef=name, n=int(ok.sum()), **extra, median_ratio=float(np.exp(np.median(lr))),
                             q25_ratio=float(np.exp(np.percentile(lr, 25))), q75_ratio=float(np.exp(np.percentile(lr, 75))),
                             sd_log_ratio=float(lr.std()), spearman=rho))
    return rows


def _core_summary(rows):
    out = {}
    for nm in named.NAMED:
        rr = [r for r in rows if r["vehicle"] == nm and r["core"]]
        res = {}
        for ch in ("truth", "truth_l2", "prior"):
            lr = [abs(np.log(r[f"ratio_{ch}"])) for r in rr if np.isfinite(r[f"ratio_{ch}"]) and r[f"ratio_{ch}"] > 0]
            res[ch] = dict(n=len(rr), n_valid=len(lr), median_factor=float(np.exp(np.median(lr))) if lr else None,
                           within_2x=int(sum(x < np.log(2) for x in lr)), in_spread=int(sum(r[f"{ch}_in_spread"] for r in rr)))
        res["pub_in_truth_band"] = int(sum(r["pub_in_truth_band"] for r in rr))
        res["independent"] = INDEPENDENT.get(nm, "no (used to anchor perturbation widths)")
        out[nm] = res
    return out


def _imports_truth():
    src = (pathlib.Path(__file__).parent / "prior.py").read_text().splitlines()
    return any(l.strip().startswith(("import", "from")) and "truth" in l for l in src)


def _write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=os.path.expanduser("~/.cache/marine-runs/2026-12/hydroid/gen_v0b"))
    ap.add_argument("--out", default=os.path.expanduser("~/hydroid/docs/experiments/GEN-L2"))
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Z = shard.load(a.corpus)
    keep, thin_stats = shard.thin(Z)
    Z = {k: v[keep] for k, v in Z.items()}
    rows, cards = ratio_table()
    _write_csv(out / "results.csv", rows)
    sup = support_table(Z, cards)
    _write_csv(out / "support.csv", sup)
    ch = chain_table(Z)
    _write_csv(out / "chains.csv", ch)
    # diagnostics
    metas = [json.loads(p.read_text()) for p in sorted(pathlib.Path(a.corpus).glob("*/shard_*.json"))]
    pass_rates = {}
    for fam in grammar.FAMILIES:
        ms = [m for m in metas if m["family"] == fam]
        att = sum(m["attempts"] for m in ms)
        acc = sum(m["n"] for m in ms)
        fails = {}
        for m in ms:
            for k, v in m["fails"].items():
                fails[k] = fails.get(k, 0) + v
        pass_rates[fam] = dict(accepted=acc, attempts=att, pass_rate=acc / max(att, 1),
                               fail_counts=fails, fail_rates={k: v / att for k, v in fails.items()})
    pd_ok = all(np.linalg.eigvalsh(0.5 * (M + M.T)).min() > 0 for ch_ in ("truth", "prior")
                for M in (Z[f"{ch_}_Mrb6"] + Z[f"{ch_}_Ma6"]))
    nan_frac = float(np.mean([np.mean(~np.isfinite(Z[f"{c}_Theta"])) for c in ("truth", "prior")]))
    det = []
    for fam in grammar.FAMILIES:
        s0 = int(Z["seed"][Z["family"] == fam][0])
        det.append(grammar.generate(fam, s0).card_hash() == grammar.generate(fam, s0).card_hash())
        c1 = coeffs.vehicle_card(grammar.generate(fam, s0))
        j = np.where((Z["family"] == fam) & (Z["seed"] == s0))[0][0]
        det.append(bool(np.allclose(c1["truth"]["planar"]["Theta"], Z["truth_Theta"][j])))
    r2 = {fam: np.percentile(Z["truth_proj_r2"][Z["family"] == fam], [5, 50], axis=0).round(3).tolist()
          for fam in grammar.FAMILIES}
    hashes = [h for m in metas for h in m["hashes"]]
    sup_named = {}
    for nm in named.NAMED:
        for cand in sorted({r["candidate"] for r in sup if r["vehicle"] == nm}):
            rr = [r for r in sup if r["vehicle"] == nm and r["candidate"] == cand and r["corpus_chain"] == "truth"]
            sup_named[f"{nm}|{cand}"] = dict(inside_all=all(r["inside"] for r in rr),
                                            n_inside=sum(r["inside"] for r in rr), n=len(rr))
    diag = dict(
        invariants=dict(pd_all_accepted=bool(pd_ok), theta_nan_fraction=nan_frac, determinism=bool(all(det)),
                        unique_card_hashes=len(set(hashes)) == len(hashes),
                        prior_imports_truth=_imports_truth()),
        pass_rates=pass_rates, truth_projection_r2_p5_p50=r2, named_support=sup_named,
        named_filters={nm: c["filters"] for nm, c in cards.items()},
        corpus_size={fam: int(np.sum(Z["family"] == fam)) for fam in grammar.FAMILIES}, thinning=thin_stats,
        semi_planing_fraction={fam: float(np.mean(Z["semi_planing"][Z["family"] == fam])) for fam in grammar.FAMILIES},
        p2_core_summary=_core_summary(rows))
    diag["ok"] = bool(pd_ok and nan_frac == 0 and all(det) and diag["invariants"]["unique_card_hashes"]
                      and not diag["invariants"]["prior_imports_truth"])
    (out / "diagnostics.json").write_text(json.dumps(diag, indent=1, default=float))
    print(json.dumps(dict(ok=diag["ok"], pass_rates={k: round(v["pass_rate"], 3) for k, v in pass_rates.items()},
                          named_support=sup_named), indent=1))


if __name__ == "__main__":
    main()
