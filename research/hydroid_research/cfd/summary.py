"""Headline tables from docs/experiments/CFD-LEAN/{validation,comparison}.json: force ratios CFD / model at the
simulated canonical states (structure-free), and the anchored coefficients with sd and ratios.

    python -m hydroid_research.cfd.summary [--dir docs/experiments/CFD-LEAN]
"""
from __future__ import annotations

import argparse
import json
import os

CANON = {   # (tag, selector) -> which force rows are meaningful
    "remus100": [("surge", dict(u=1.0), "X"), ("drift", dict(beta=8), "YN"), ("drift", dict(beta=20), "YN"),
                 ("arm", dict(rp=0.3), "YN"), ("arm", dict(rp=0.5), "N"), ("combined", dict(beta=8, rp=0.3), "YN")],
    "roboboat_cat": [("surge", dict(u=0.6), "X"), ("sway", dict(v=0.3), "Y"), ("spin", dict(r=0.5), "N"),
                     ("drift", dict(beta=8), "YN"), ("drift", dict(beta=20), "YN"), ("arm", dict(rp=0.3), "YN")],
    "bluerov2_heavy": [("surge", dict(u=0.5), "X"), ("surge_rev", dict(u=-0.5), "X"), ("sway", dict(v=0.25), "Y"),
                       ("sway", dict(v=0.5), "Y"), ("spin", dict(r=0.5), "N"), ("oblique", dict(beta=45), "YN"),
                       ("combined", dict(u=0.5), "YN")],
}


def _match(s, sel):
    for k, v in sel.items():
        x = s.get(k)
        if x is None or abs(float(x) - v) > 0.02 * max(1.0, abs(v)):
            return False
    return True


def state_ratios(comp):
    out = []
    for veh in comp:
        for tag, sel, rows in CANON.get(veh["name"], []):
            ss = [s for s in veh["states"] if s["tag"] == tag and _match(s, sel)]
            if not ss:
                continue
            s = ss[0]
            for q in rows:
                j = "XYN".index(q)
                c = s["cfd"][j]
                row = dict(vehicle=veh["name"], tag=tag, sel=sel, q=q, cfd=c, sd=s["sd"][j])
                for k in ("F1b", "GEN_truth", "PRIOR"):
                    m = s[k][j]
                    row[k] = m
                    row[f"cfd/{k}"] = c / m if abs(m) > 1e-9 else None
                out.append(row)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(os.path.dirname(__file__), "..", "..", "docs", "experiments",
                                                  "CFD-LEAN"))
    a = ap.parse_args(argv)
    comp = json.load(open(os.path.join(a.dir, "comparison.json")))
    rat = state_ratios(comp)
    json.dump(rat, open(os.path.join(a.dir, "state_ratios.json"), "w"), indent=1, default=float)
    f = lambda x: "  n/a" if x is None else f"{x:5.2f}"
    for r in rat:
        print(f"{r['vehicle'][:8]:8s} {r['tag']:9s} {str(r['sel']):16s} {r['q']} CFD {r['cfd']:8.3f}±{r['sd']:.3f} "
              f"F1b {r['F1b']:8.3f} GEN {r['GEN_truth']:8.3f} PRI {r['PRIOR']:8.3f} | ratio {f(r['cfd/F1b'])} "
              f"{f(r['cfd/GEN_truth'])} {f(r['cfd/PRIOR'])}")


if __name__ == "__main__":
    main()
