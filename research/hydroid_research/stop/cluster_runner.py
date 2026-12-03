"""Cluster cell runner for C4-STOP (hydroid/cluster/RECIPE.txt).

  python -m hydroid_research.stop.cluster_runner --job J --cells cells.json --out DIR

Cells (docs/ is not shipped, so every cell carries its suite, recipes and arm hyperparameters):
  {"mode": "run", "fam", "seed", "arm", "h", "tasks", "recipes", "ls_regret": bool, "ext_lqr": bool}
      calib.run_job: design run on F1b pool18x12 through patched_design, posterior snapshot + library rate at every
      primitive, TRUE regret at every primitive; ext_lqr: the LQR-only extreme-point / posterior-draw sub-study on the
      same trajectory (H_lqr computed in-job, designer-side).
  {"mode": "oracle", "fam", "seed", "tasks", "recipes"}   oracle-theta design with 10 x T_max (verdict reference).
  {"mode": "hr", "fam", "tasks", "recipes"}               suite H_R (hr.compute) for a family.
  {"mode": "c4b", "fam", "seed", "arm", "h", "tasks", "recipes", "n_rep"}  C4B: run + validation flights (validate.py).
Checkpoints: chunked regret (calib) in DIR; reruns skip finished outputs.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np


def _threads():
    n = os.environ.get("HYDROID_THREADS")
    if n:
        os.environ.setdefault("OMP_NUM_THREADS", n)


def run(c, out):
    from . import calib as CB
    tag = f'{c["fam"]}_s{c["seed"]}_{c["arm"]}'
    f = os.path.join(out, f"run_{tag}.json")
    if os.path.exists(f):
        r = json.load(open(f))
    else:
        r = CB.run_job(c["fam"], c["seed"], c["arm"], out, ls_regret=c.get("ls_regret", True), tasks=c.get("tasks"),
                       recipes=c.get("recipes"), h=c.get("h"))
    m = dict(n_prims=float(len(r["t"]) - 1), regret_final=float(np.nan_to_num(r["regret"]["primary"][-1], nan=-1)),
             regret_prior=float(r["regret_prior"]), regret_phistar=float(r["regret_phistar"]))
    if c.get("ext_lqr"):
        from . import extreme as EX, hr as HR
        hp = os.path.join(out, f'hr_lqr_{c["fam"]}.json')
        if not os.path.exists(hp):
            json.dump({c["fam"]: HR.compute(c["fam"], recipes=("lqr",), suite=c.get("tasks"))}, open(hp, "w"))
        EX.run_lqr(out, [c["fam"]], hp, suite=c.get("tasks"))
    return m


def oracle(c, out):
    from . import calib as CB
    f = os.path.join(out, f'oracle_{c["fam"]}_s{c["seed"]}.json')
    r = json.load(open(f)) if os.path.exists(f) else CB.oracle_job(c["fam"], c["seed"], out, tasks=c.get("tasks"),
                                                                    recipes=c.get("recipes"))
    return {f"regret_{int(t)}": float(v) for t, v in zip(r["grid"], r["regret"]["primary"])}


def hr(c, out):
    from . import hr as HR
    rec = tuple(c.get("recipes") or ("lqr", "mpc"))
    res = HR.compute(c["fam"], recipes=rec, suite=c.get("tasks"))
    json.dump({c["fam"]: res}, open(os.path.join(out, f'hr_suite_{c["fam"]}.json'), "w"))
    return dict(tr_Hpsi=res["tr_Hpsi"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int, required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    _threads()
    raw = json.load(open(a.cells))
    cells = raw.get("jobs") if isinstance(raw, dict) else raw
    c = cells[a.job]
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    if c["mode"] == "c4b":
        from .validate import val_job
        m = val_job(c, a.out)
    else:
        m = {"run": run, "oracle": oracle, "hr": hr}[c["mode"]](c, a.out)
    m["wall_s"] = time.time() - t0
    json.dump({k: float(v) for k, v in m.items() if np.isfinite(v)}, open(os.path.join(a.out, "metrics.json"), "w"))
    print(json.dumps(m))


if __name__ == "__main__":
    main()
