"""Canary cell runner: imports the deps and hydroid_research.planar, runs one short open-loop episode, writes a small json.

  python -m hydroid_research.cluster.canary_runner --job J --cells cells.json --out DIR
Cells (optional keys): {"seed": int, "family": "rov"|"cat"|"torpedo", "steps": int}.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int, required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    raw = json.load(open(a.cells))
    cells = raw.get("jobs") if isinstance(raw, dict) else raw
    cell = cells[a.job] if a.job < len(cells) else {}
    if isinstance(cell, list):                 # packed jobs (a list of cells per job): the canary needs no cell
        cell = {}
    import numpy as np
    import scipy, numba, cvxpy, clarabel, scs, jax  # noqa: F401  (the box environment must import all of them)
    from hydroid_research import planar
    import hydroid.est.fit, hydroid.plans.plans  # noqa: F401  (the tool package ships too)
    t_imp = time.time() - t0

    rng = np.random.default_rng(int(cell.get("seed", a.job)))
    veh = planar.FAMILIES[cell.get("family", "rov")]()
    T = int(cell.get("steps", 100))
    cmds = rng.uniform(veh.cmd_lo, veh.cmd_hi, size=(T, veh.n_act)) * 0.5
    t1 = time.time()
    r = planar.rollout(veh.params, veh.kind, np.zeros(6), cmds)
    t_ep = time.time() - t1
    @numba.njit(parallel=True)
    def _sq(v):  # numba parallel + LLVM compile: the pools that blew the pid limit when unpinned
        s = 0.0
        for i in numba.prange(v.shape[0]):
            s += v[i] * v[i]
        return s
    _sq(np.ones(1000))
    nthreads = int([l for l in open("/proc/self/status") if l.startswith("Threads:")][0].split()[1])
    x = cvxpy.Variable(2)  # a tiny solve through clarabel: the conic stack works on this box
    cvxpy.Problem(cvxpy.Minimize(cvxpy.sum_squares(x - 1)), [x >= 0]).solve(solver=cvxpy.CLARABEL)

    os.makedirs(a.out, exist_ok=True)
    res = dict(job=a.job, cell=cell, vehicle=veh.name, steps=T, final_x=r["x"][-1].tolist(),
               finite=bool(np.isfinite(r["x"]).all()), cvx_ok=bool(abs(x.value - 1).max() < 1e-4),
               import_s=t_imp, episode_s=t_ep, total_s=time.time() - t0, host=platform.node(),
               python=platform.python_version(), nproc=os.cpu_count(), threads=nthreads,
               affinity=len(os.sched_getaffinity(0)),
               crane_cpus=os.environ.get("CRANE_CPUS"), omp=os.environ.get("OMP_NUM_THREADS"),
               versions={m.__name__: getattr(m, "__version__", "?") for m in (np, scipy, numba, cvxpy, clarabel, scs, jax)},
               commit=open("COMMIT").read().strip() if os.path.exists("COMMIT") else None)
    json.dump(res, open(os.path.join(a.out, f"canary_{a.job:04d}.json"), "w"), indent=1)
    json.dump(dict(canary_ok=float(res["finite"] and res["cvx_ok"]), import_s=t_imp, episode_s=t_ep, threads=nthreads,
                   affinity=res["affinity"]),
              open(os.path.join(a.out, "metrics.json"), "w"))
    print(json.dumps({k: res[k] for k in ("vehicle", "finite", "cvx_ok", "import_s", "episode_s", "nproc", "crane_cpus", "threads", "affinity")}))
    if not (res["finite"] and res["cvx_ok"]):
        raise SystemExit("canary result not finite / cvx failed")


if __name__ == "__main__":
    main()
