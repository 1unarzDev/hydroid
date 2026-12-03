"""Cluster cell runner for C1 (C1-SPARSE): certified occupation-measure bounds that exceed the local RAM cap.

  python -m hydroid_research.theory.cluster_runner --job J --cells cells.json --out DIR
Cell kinds:
  {"kind": "p3", "veh": "cat"|"catdiff", "yt":..., "m22":..., "Lx":..., "T":..., "blk": b, "i": i, "dense": bool,
   "solver": "SCS"|"CLARABEL", "eps": ..., "max_iters": ...}
      3-DOF bound (dense or sparse order 3) on relSD of parameter (blk, i); certified in exact arithmetic.
      For catdiff, i indexes the sway block WITHOUT the (absent) gain column.
  {"kind": "s1", "Pi1":..., "kappa":..., "T":..., "i": i, "order": 4, "lag": null|ta, "solver": ...}
      1-DOF certified bound at higher order.
Writes DIR/result_<job>.json and DIR/metrics.json.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import time
import warnings


def _veh(c):
    import numpy as np
    from .planar3 import vehicle, _alloc
    if c["veh"] == "catdiff":
        base = vehicle("cat")
        M = base["M"].copy(); M[1] = c["m22"]
        B = _alloc([(-0.343, c["yt"], 1.0, 0.0), (-0.343, -c["yt"], 1.0, 0.0)])
        return dict(M=M, d1=base["d1"].copy(), d2=base["d2"].copy(), B=B, lo=-np.full(2, 40.42), hi=np.full(2, 51.75))
    return vehicle(c["veh"])


def run_one(c, out, tag):
    warnings.filterwarnings("ignore")
    os.environ["OMP_NUM_THREADS"] = "1"
    fn = os.path.join(out, f"result_{tag}.json")
    if os.path.exists(fn):                       # checkpoint: finished sub-cells are skipped on a restart
        return json.load(open(fn))
    t0 = time.time()
    from .certify import certify_var
    kw = dict(solver=c.get("solver", "SCS"))
    if kw["solver"] == "SCS":
        kw.update(eps=c.get("eps", 1e-7), max_iters=c.get("max_iters", 20000))
    if c["kind"] == "p3":
        from .planar3_sparse import build
        from .planar3 import energy_bound
        veh = _veh(c)
        Es = energy_bound(veh)
        D = build(veh, c["Lx"], 0.625 * c["Lx"], c["T"], Estar=Es, dense=c.get("dense", False), lag=c.get("lag"))
        tb = time.time() - t0
        r = certify_var(D["P"], D["psis"][c["blk"]], D["mu"], D["mi"], D["thetas"][c["blk"]], D["T"], c["i"], **kw)
        name = D["pnames"][c["blk"]][c["i"]]
    else:
        from .surge1d import build_exact
        P, psi, mu, mi, theta, T = build_exact(c["Pi1"], c["kappa"], c["T"], c.get("order", 4), c.get("lag"))
        tb = time.time() - t0
        r = certify_var(P, psi, mu, mi, theta, T, c["i"], **kw)
        name = ["beta", "kappa", "gamma"][c["i"]]
    res = dict(tag=tag, cell=c, param=name, build_s=tb, total_s=time.time() - t0,
               rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3, host=platform.node(),
               **{k: (float(v) if hasattr(v, "numerator") else v) for k, v in r.items()})
    json.dump(res, open(fn, "w"), indent=1, default=str)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int, required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    th = os.environ.get("HYDROID_THREADS") or os.environ.get("CRANE_CPUS") or "1"
    os.environ.setdefault("OMP_NUM_THREADS", str(th))
    raw = json.load(open(a.cells))
    cells = raw.get("jobs") if isinstance(raw, dict) else raw
    c = cells[a.job]
    os.makedirs(a.out, exist_ok=True)
    subs = c.get("sub", [c])
    from multiprocessing import get_context
    n = max(1, min(len(subs), int(th)))
    with get_context("spawn").Pool(n) as pool:
        res = pool.starmap(run_one, [(sc, a.out, f"{a.job:03d}_{k:02d}") for k, sc in enumerate(subs)])
    m = {}
    for k, r in enumerate(res):
        m[f"relsd_lb_cert_{k}"] = float(r["relsd_lb_cert"]); m[f"total_s_{k}"] = float(r["total_s"])
        m[f"rss_mb_{k}"] = float(r["rss_mb"])
    json.dump(m, open(os.path.join(a.out, "metrics.json"), "w"))
    print(json.dumps(m))


if __name__ == "__main__":
    main()
