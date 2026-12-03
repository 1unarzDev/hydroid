"""GEN-L2: BEM added mass vs both chains on named vehicles and a corpus subset.

    python -m hydroid_research.gen.l2study --corpus <gen_v0b corpus> --out docs/experiments/GEN-L2 --per-family 30

Writes bem.csv (one row per vehicle x DOF), bem_summary.csv (per family / DOF: ratios to BEM), bem_meta.json
(panels, seconds, peak RSS).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import resource

import numpy as np

from hydroid_research.gen import bem, coeffs, grammar, named, shard

DOF = ["u", "v", "w", "p", "q", "r"]


def rows_for(d, label):
    A, meta = bem.added_mass(d)
    c = coeffs.vehicle_card(d, perturbed=False)
    T, P = np.asarray(c["truth_raw"]["Ma"]), np.asarray(c["prior_raw"]["Ma"])
    out = []
    for k, n in enumerate(DOF):
        out.append(dict(vehicle=label, family=d.family, seed=d.seed, dof=n, bem=A[k, k], truth=T[k, k], prior=P[k, k],
                        mass=c["truth_raw"]["m"], n_faces=meta["n_faces"]))
    out.append(dict(vehicle=label, family=d.family, seed=d.seed, dof="vr", bem=A[1, 5], truth=T[1, 5], prior=P[1, 5],
                    mass=c["truth_raw"]["m"], n_faces=meta["n_faces"]))
    return out, meta


def summarize(rows):
    out = []
    fams = sorted({r["family"] for r in rows})
    for fam in fams:
        for n in DOF + ["vr"]:
            rr = [r for r in rows if r["family"] == fam and r["dof"] == n and not r["vehicle"].startswith("named:")]
            ok = [r for r in rr if r["bem"] > 1e-9 and r["truth"] > 1e-9 and r["prior"] > 1e-9]
            if len(ok) < 5:
                continue
            lt = np.log([r["truth"] / r["bem"] for r in ok])
            lp = np.log([r["prior"] / r["bem"] for r in ok])
            out.append(dict(family=fam, dof=n, n=len(ok), truth_over_bem_median=float(np.exp(np.median(lt))),
                            truth_over_bem_sdlog=float(lt.std()), prior_over_bem_median=float(np.exp(np.median(lp))),
                            prior_over_bem_sdlog=float(lp.std()),
                            prior_bem_spearman=float(np.corrcoef(np.argsort(np.argsort([r["prior"] for r in ok])),
                                                                 np.argsort(np.argsort([r["bem"] for r in ok])))[0, 1])))
    return out


def _csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=os.path.expanduser("~/.cache/marine-runs/2026-12/hydroid/gen_v0b"))
    ap.add_argument("--out", default=os.path.expanduser("~/hydroid/docs/experiments/GEN-L2"))
    ap.add_argument("--per-family", type=int, default=30)
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Z = shard.load(a.corpus)
    rows, metas = [], []
    for nm in named.NAMED:
        r, m = rows_for(named.design(nm), f"named:{nm}")
        rows += r
        metas.append(m)
    for fam in grammar.FAMILIES:
        seeds = Z["seed"][Z["family"] == fam][: a.per_family]
        for s in seeds:
            try:
                r, m = rows_for(grammar.generate(fam, int(s)), f"{fam}_{int(s)}")
            except Exception as e:
                metas.append(dict(n_faces=0, failed=f"{fam}_{int(s)}: {type(e).__name__}"))
                continue
            rows += r
            metas.append(m)
    _csv(out / "bem.csv", rows)
    summ = summarize(rows)
    _csv(out / "bem_summary.csv", summ)
    fresh = [m for m in metas if "secs" in m]
    meta = dict(n_vehicles=len(metas), failures=[m["failed"] for m in metas if "failed" in m],
                jitter_retries=int(sum(bool(m.get("jitter_retry")) for m in metas)), faces_median=float(np.median([m["n_faces"] for m in metas if m["n_faces"]])),
                faces_max=int(max(m["n_faces"] for m in metas)), secs_total=float(sum(m["secs"] for m in fresh)),
                peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                capytaine=__import__("capytaine").__version__)
    (out / "bem_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
