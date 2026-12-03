"""Q1-F1B local/cluster eval cells with per-seed truth draws (HANDOFF UPDATE 2) from the tuned hyperparameters.

  python -m hydroid_research.bench.q1f1b_evalcells RESULTS_DIR HYPER_JSON OUT.json [--seeds 100-109] [--tasks suite]
RESULTS_DIR holds the wave-A job outputs (<job>/artifacts/job_*.json with the lqr/nomodel inline tuning);
HYPER_JSON = freeze_f1b output (mpc, mpc_true).
"""
from __future__ import annotations

import argparse
import glob
import json
import os

SUITE = {"rov": ["step", "eight"], "cat": ["station", "step", "eight"], "torpedo": ["heading", "speed"]}


def fast_hyper(res):
    out = {}
    for f in glob.glob(os.path.join(res, "*", "artifacts", "job_*.json")):
        for p in json.load(open(f)).get("parts", []):
            c = p["cell"]
            if p.get("inline_tune"):
                out[(c["family"], c["task"], c["recipe"])] = p["inline_tune"]["h"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("res")
    ap.add_argument("hyper")
    ap.add_argument("out")
    ap.add_argument("--seeds", default="100-109")
    ap.add_argument("--seed-chunk", type=int, default=10)
    ap.add_argument("--mpc-min", action="store_true", help="MPC: only M*, oracle_mask and the prior (local minimum)")
    a = ap.parse_args()
    s0, s1 = map(int, a.seeds.split("-"))
    seeds = list(range(s0, s1 + 1))
    fh = fast_hyper(a.res)
    hy = json.load(open(a.hyper))
    cells = []
    for fam, ts in SUITE.items():
        for t in ts:
            for r in ("lqr", "nomodel", "mpc", "mpc_true"):
                h = fh[(fam, t, r)] if r in ("lqr", "nomodel") else hy[r][fam][t]["h"]
                for j in range(0, len(seeds), a.seed_chunk):
                    extra = {"models": ["oracle", "oracle_mask", "prior"]} if (r == "mpc" and a.mpc_min) else {}
                    cells.append(dict(truth="F1b-gen", kind="eval_seedtruth", family=fam, task=t, recipe=r, hyper=h,
                                      seeds=seeds[j:j + a.seed_chunk], dirs=5, **extra,
                                      chunk={"mpc": 3 if a.mpc_min else 9, "mpc_true": 1}.get(r, 18),
                                      tag=f"eval_{fam}_{t}_{r}_st{j // a.seed_chunk}"))
    json.dump(cells, open(a.out, "w"), indent=1)
    print(len(cells), "cells")


if __name__ == "__main__":
    main()
