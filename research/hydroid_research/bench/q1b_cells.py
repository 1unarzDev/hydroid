"""MVE-Q1b: build cells.json for the cluster waves.

  python -m hydroid_research.bench.q1b_cells tune OUT.json [--split 4]
  python -m hydroid_research.bench.q1b_cells eval OUT.json --mpc-hyper docs/experiments/MVE-Q1b/mpc_hyper.json [--mchunk 6]

Wave A (tune): MPC on rov/cat tasks (grid 10 x 10 x tune seeds 1000/1001 = 200 truth evals, = the budget of the
other recipes), base truth and P2b-stressed truth; torpedo MPC under stress is retuned with the frozen torpedo
protocol (grid 5, 50 evals; the base torpedo MPC hyperparameters stay those frozen in MVE-Q1).
Wave B (eval): every (family, task, recipe, stress) x model chunk x all 20 eval seeds. Cheap recipes (ctpid, lqr,
nomodel) run as one job per (family, stress); base uses the FROZEN hyperparameters, stressed retunes inline with
the same protocol (grid 10, tune seeds, M* on the stressed truth).
"""
from __future__ import annotations

import argparse
import json
import os

FROZEN = os.path.join(os.path.dirname(__file__), "..", "..", "docs", "experiments", "MVE-Q1", "frozen_tasks.json")
TASKS = {"rov": ["step", "eight"], "cat": ["station", "step", "eight", "line_fast"],
         "torpedo": ["heading", "speed", "line_fast"]}
MODELS = (["truth", "oracle", "oracle_mask", "prior"] +
          [f"pert{L}_{d}" for L in (25, 50, 100) for d in range(10)])
SEEDS = list(range(100, 120))   # D0029 amendment: eval seeds 100-119 (0-4 were exploratory)
# models per MPC eval job (pilot: thr ~8 s/episode at 400 steps, ~15 s at 815-905 steps; torpedo ~2.5 s)
MCHUNK = {"eight": 2}   # boxes ran ~2.5x slower than the local pilot (wave A)


SKIP, ONLY = set(), set()


def frozen():
    return json.load(open(FROZEN))


def tune_cells(split):
    cells = []
    for stress in (0, 1):
        for fam, ts in TASKS.items():
            for t in ts:
                if fam == "torpedo":
                    if not stress:
                        continue
                    n = 5
                else:
                    n = 10
                idx = list(range(n * n))
                k = split if n == 10 else 1
                for j in range(k):
                    cells.append(dict(kind="tune", family=fam, task=t, recipe="mpc", stress=stress, grid=n,
                                      idx=idx[j::k], seeds=[1000, 1001], chunk=10,
                                      tag=f"tune_{fam}_{t}_mpc_s{stress}_p{j}"))
    return cells


def eval_cells(mpc_hyper, mchunk):
    fz = frozen()["families"]
    cells = []
    for stress in (0, 1):
        for fam, ts in TASKS.items():
            parts = []
            for t in ts:
                for r in ("ctpid", "lqr", "nomodel"):
                    # diagnostic: same recipe tuned on the grid widened by one decade at both ends (label <r>_wide)
                    parts.append(dict(kind="eval", family=fam, task=t, recipe=r, stress=stress, hyper="wide",
                                      grid_wide=16, models="all", seeds=SEEDS, tag=f"eval_{fam}_{t}_{r}wide_s{stress}"))
                    h = "inline" if stress else [fz[fam]["frozen_hyperparameters"][t][r][k] for k in
                                                 sorted(fz[fam]["frozen_hyperparameters"][t][r],
                                                        key=lambda k: ["bandwidth", "R_scale", "integral",
                                                                       "vel_weight", "force_scale"].index(k))]
                    parts.append(dict(kind="eval", family=fam, task=t, recipe=r, stress=stress, hyper=h, grid=10,
                                      models="all", seeds=SEEDS, tag=f"eval_{fam}_{t}_{r}_s{stress}"))
            if not stress:   # D0029 item 5 (secondary): recipe re-tuned on each M-hat, cheap recipes only (~30 s each)
                parts += [dict(kind="eval", family=fam, task=t, recipe=r, stress=0, hyper="per_model", grid=10,
                               models="all", seeds=SEEDS, tag=f"eval_{fam}_{t}_{r}retune_s0")
                          for t in ts for r in ("lqr", "ctpid")]
            if not ONLY:
                cells.append(dict(parts=parts, tag=f"fast_{fam}_s{stress}"))
            for t in ts:
                if (stress, fam, t) in SKIP or (ONLY and (stress, fam, t) not in ONLY):
                    continue
                h = mpc_hyper[f"s{stress}"][fam][t]["h"]
                mc = MCHUNK.get(t, mchunk) if fam != "torpedo" else 9
                for j in range(0, len(MODELS), mc):
                    ms = MODELS[j:j + mc]
                    cells.append(dict(kind="eval", family=fam, task=t, recipe="mpc", stress=stress, hyper=h,
                                      models=ms, seeds=SEEDS, chunk=10,
                                      tag=f"eval_{fam}_{t}_mpc_s{stress}_m{j // mc}"))
    return cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wave", choices=["tune", "eval"])
    ap.add_argument("out")
    ap.add_argument("--split", type=int, default=4)
    ap.add_argument("--mpc-hyper")
    ap.add_argument("--mchunk", type=int, default=3)
    ap.add_argument("--skip", default="", help="MPC cells to leave out, e.g. 1/rov/eight,1/torpedo/heading")
    ap.add_argument("--only", default="", help="only these MPC cells (and no cheap-recipe jobs)")
    a = ap.parse_args()
    for src, dst in ((a.skip, SKIP), (a.only, ONLY)):
        for x in filter(None, src.split(",")):
            s_, f_, t_ = x.split("/")
            dst.add((int(s_), f_, t_))
    cells = tune_cells(a.split) if a.wave == "tune" else eval_cells(json.load(open(a.mpc_hyper)), a.mchunk)
    json.dump(cells, open(a.out, "w"), indent=1)
    print(len(cells), "cells")


if __name__ == "__main__":
    main()
