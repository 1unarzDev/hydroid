"""Cluster cell runner for RANS cases (hydroid/cluster/RECIPE.txt contract).

  python -m hydroid_research.cfd.runner --job J --cells cells.json --out DIR
Cell: {"body": "remus100", "level": "medium", "idx": 3}  (idx into cases.matrix(body)) or {"cond": {...}} inline.
Installs OpenFOAM v2412 from dl.openfoam.com when missing (~35 s on python:3.12-slim), meshes the body (serial
snappyHexMesh, deterministic), solves on $HYDROID_THREADS cores (mpirun when > 1), writes result.json (forces with
histories, residuals, y+, timings) and metrics.json.
"""
from __future__ import annotations

import argparse
import json
import os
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
    cell = cells[a.job]
    from . import cases as K
    from . import run as R
    os.makedirs(a.out, exist_ok=True)
    t_inst = R.ensure_foam()
    nproc = max(1, int(os.environ.get("HYDROID_THREADS", "1") or 1))
    root = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"hcfd_{a.job}")
    os.makedirs(root, exist_ok=True)
    cond = cell.get("cond") or K.matrix(cell["body"])[int(cell["idx"])]
    t1 = time.time()
    res = K.run_case(cell["body"], cell["level"], cond, root, nproc=nproc, docker=False, n_iter=cell.get("n_iter"))
    res.update(job=a.job, cell=cell, install_s=t_inst, wall_s=time.time() - t0, mesh_s=time.time() - t1 - res["solve_s"])
    json.dump(res, open(os.path.join(a.out, f"result_{a.job:04d}.json"), "w"), indent=1, default=float)
    f = res.get("forces", {})
    met = dict(cfd_ok=float(res.get("error") is None and "forces" in res), cells=res["cells"], solve_s=res["solve_s"],
               install_s=t_inst, nproc=nproc, n_iter=f.get("n_iter", 0))
    for k in ("X", "Y", "N", "X_osc", "Y_osc", "N_osc"):
        if k in f:
            met[k] = f[k]
    json.dump(met, open(os.path.join(a.out, "metrics.json"), "w"))
    if res.get("error") or "forces" not in res:
        raise SystemExit(f"case failed: {res.get('error') or res.get('post_error')}")


if __name__ == "__main__":
    main()
