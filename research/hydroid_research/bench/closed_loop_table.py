"""INFRA-F1-3DOF: closed-loop cost of every recipe on the TRUE model, every family and task (sanity table, not a
study). Usage: python -m hydroid_research.bench.closed_loop_table OUT.csv"""
from __future__ import annotations

import csv
import sys
import time

import jax.numpy as jnp
import numpy as np

from hydroid_research import control as C
from hydroid_research import planar as P
from hydroid_research import tasks as T


def main(out):
    rows = []
    for fam, mk in P.FAMILIES.items():
        v = mk()
        tp = C.prep_model(v, v.params)
        for rec in ["ctpid", "lqr", "mpc", "nomodel"]:
            ep = C.make_episode(v, rec, traj=True)
            for tn, tk in T.tasks_for(v).items():
                t0 = time.time()
                extra = ""
                if rec == "nomodel":
                    mp, g, _, ab = C.tune_nomodel(v, tk, tp)
                    extra = f"grid_best={ab}"
                else:
                    mp, g = tp, C.base_gains(v, tk)
                    if rec == "lqr":
                        g.update(C.lqr_gain(v, tp, tk, tn))
                cost, bad, xs, cmds = ep(tp, mp, g, jnp.asarray(tk["ref"]), jnp.asarray(tk["cur"]),
                                         jnp.asarray(tk["x0"]))
                cmds = np.asarray(cmds)
                sat = float(np.mean(np.any((cmds >= v.cmd_hi - 1e-6) | (cmds <= v.cmd_lo + 1e-6), axis=1)))
                rows.append(dict(family=fam, recipe=rec, task=tn, env=tk["env"], cost=float(cost), nonfinite=bool(bad),
                                 sat_frac=round(sat, 3), wall_s=round(time.time() - t0, 2), note=extra))
                print(rows[-1], flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1])
