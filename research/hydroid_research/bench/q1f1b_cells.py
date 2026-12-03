"""Q1-F1B (D0034): cells for the frozen Q1 suite rule re-evaluated on the F1b truth.

  python -m hydroid_research.bench.q1f1b_cells tune OUT.json                       (wave A)
  python -m hydroid_research.bench.q1f1b_cells eval OUT.json --hyper HYP.json [--skip-true] [--only-true]   (wave B / C)

Wave A:
  * MPC with M* (rich fit on F1b) on the 10 x 10 control.HYPER['mpc'] grid x tune seeds 1000/1001 (200 truth evals,
    = the other recipes' budget), every family (torpedo included; no longer the MVE-Q1 frozen values);
  * lqr / nomodel: one job per (family, task): tune with M* on F1b (grid 10; widened one decade past both
    ends when the optimum is on an edge) and evaluate every model on eval seeds 100-119;
  * mpc_true (MPC on the true F1b dynamics; oracle-floor reference): local 5 x 5 grid (10-grid log steps, +-2 steps)
    centred on the F1 (MVE-Q1b) MPC optimum, extended past any edge in wave B. Budget revision (orchestrator, <=
    $1.2): local grid 3 x 3 (+-1 step), ctpid (secondary) dropped, 5 perturbation directions per level; 20 eval
    seeds kept (the frozen rule needs >= 20). mpc_true costs ~55 s per episode
    locally (rov step), ~8x model-MPC, so the full 10 x 10 grid is not affordable within the Q1-F1B budget.
Pilot (local, 1 core): model-MPC 7 s/episode (rov step), mpc_true 55 s (rov step) / 18 s (torpedo); boxes ~2x.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(__file__)
TASKS = {"rov": ["step", "eight"], "cat": ["station", "step", "eight", "line_fast"],
         "torpedo": ["heading", "speed", "line_fast"]}
DIRS = 5   # budget (orchestrator 2026-12-02, <= $1.2): 5 of the 10 MVE-Q1 perturbation directions per level
MODELS = (["oracle", "oracle_mask", "prior"] + [f"pert{L}_{d}" for L in (25, 50, 100) for d in range(DIRS)])
SEEDS = list(range(100, 120))
TUNE = [1000, 1001]
MPC_RANGE = ((1e-2, 1e3), (3e-3, 3.0))
STEP = tuple((b / a) ** (1 / 9) for a, b in MPC_RANGE)
F1_HYPER = os.path.join(HERE, "..", "..", "docs", "experiments", "MVE-Q1b", "mpc_hyper.json")
# D0041: the vehicle source of the design module (GEN-V1 truth chain); mpc_true local grids are centred on the design
# worker's coarse (6 x 6) F1b MPC optimum for these vehicles
TRUTH = "F1b-gen"
GEN_HYPER = os.path.join(HERE, "..", "design", "q2r2_recipe_hyper_F1b.json")
# jobs per (task) for the expensive parts (box ~2x the local pilot; target ~30 min per job)
SPLIT_MPC = {"eight": 5, "torpedo": 1, "default": 2}
SPLIT_TRUE = {"eight": 5, "torpedo": 1, "default": 2}
MCHUNK_EVAL = {"eight": 2, "torpedo": 9, "default": 5}
TRUE_EVAL_JOBS = {"eight": 4, "torpedo": 1, "default": 2}


def _k(fam, t, table):
    return table["torpedo"] if fam == "torpedo" else table.get(t, table["default"])


def local_points(center, half=1):
    return [[float(center[0] * STEP[0] ** i), float(center[1] * STEP[1] ** j)]
            for i in range(-half, half + 1) for j in range(-half, half + 1)]


def tune_cells(tasks=None):
    gh = json.load(open(GEN_HYPER))
    TASKS_ = tasks or TASKS
    cells = []
    for fam, ts in TASKS_.items():
        for t in ts:
            k = _k(fam, t, SPLIT_MPC)
            idx = list(range(100))
            for j in range(k):
                cells.append(dict(truth=TRUTH, kind="tune", family=fam, task=t, recipe="mpc", grid=10, idx=idx[j::k],
                                  seeds=TUNE, chunk=10, tag=f"tune_{fam}_{t}_mpc_p{j}"))
            cells.append(dict(parts=[dict(truth=TRUTH, kind="eval", family=fam, task=t, recipe=r, hyper="adapt",
                                          grid=10, grid_wide=16, models="all", seeds=SEEDS,
                                          tag=f"eval_{fam}_{t}_{r}") for r in ("lqr", "nomodel")],
                              tag=f"fast_{fam}_{t}"))
            pts = local_points(gh[fam][t]["mpc"])
            k = _k(fam, t, SPLIT_TRUE)
            for j in range(k):
                cells.append(dict(truth=TRUTH, kind="tune", family=fam, task=t, recipe="mpc_true", grid=10,
                                  points=pts[j::k], seeds=TUNE, chunk=1, tag=f"tune_{fam}_{t}_mpctrue_p{j}"))
    return cells


def eval_cells(hyp, skip_true=False, only_true=False, only=None):
    cells = []
    for fam, ts in TASKS.items():
        for t in ts:
            if only and f"{fam}/{t}" not in only:
                continue
            if not only_true:
                h = hyp["mpc"][fam][t]["h"]
                mc = _k(fam, t, MCHUNK_EVAL)
                for j in range(0, len(MODELS), mc):
                    cells.append(dict(truth=TRUTH, kind="eval", family=fam, task=t, recipe="mpc", hyper=h,
                                      models=MODELS[j:j + mc], seeds=SEEDS, chunk=10,
                                      tag=f"eval_{fam}_{t}_mpc_m{j // mc}"))
            if not skip_true:
                h = hyp["mpc_true"][fam][t]["h"]
                k = _k(fam, t, TRUE_EVAL_JOBS)
                for j in range(k):
                    sd = SEEDS[j::k]
                    cells.append(dict(truth=TRUTH, kind="eval", family=fam, task=t, recipe="mpc_true", hyper=h,
                                      seeds=sd, chunk=1, tag=f"eval_{fam}_{t}_mpctrue_s{j}"))
    return cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wave", choices=["tune", "eval"])
    ap.add_argument("out")
    ap.add_argument("--hyper")
    ap.add_argument("--skip-true", action="store_true")
    ap.add_argument("--only-true", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    if a.wave == "tune":
        cells = tune_cells()
    else:
        cells = eval_cells(json.load(open(a.hyper)), a.skip_true, a.only_true, set(filter(None, a.only.split(","))))
    json.dump(cells, open(a.out, "w"), indent=1)
    print(len(cells), "cells")


if __name__ == "__main__":
    main()
