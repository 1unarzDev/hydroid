"""Local driver (Docker, 2 procs, nice 15): run a list of (body, level, condition index) cases sequentially, skipping
cases with a result.json, refusing to start a case when MemAvailable < 2 GB (waits up to 10 min).

    python -m hydroid_research.cfd.local --root /tmp/hcfd --body suboff --levels coarse,medium --idx 0,2,4
"""
from __future__ import annotations

import argparse
import json
import os
import time

from . import cases as K


def mem_avail_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 1e6
    return 0.0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/tmp/hcfd")
    ap.add_argument("--body", required=True)
    ap.add_argument("--levels", default="medium")
    ap.add_argument("--idx", default="all")
    ap.add_argument("--nproc", type=int, default=2)
    a = ap.parse_args(argv)
    conds = K.matrix(a.body)
    idx = range(len(conds)) if a.idx == "all" else [int(i) for i in a.idx.split(",")]
    for lvl in a.levels.split(","):
        for i in idx:
            cid = K.case_id(a.body, lvl, conds[i])
            if os.path.exists(os.path.join(a.root, cid, "result.json")):
                continue
            t0 = time.time()
            while mem_avail_gb() < 2.0 and time.time() - t0 < 600:
                time.sleep(20)
            if mem_avail_gb() < 2.0:
                print(f"skip {cid}: MemAvailable {mem_avail_gb():.2f} GB", flush=True)
                continue
            r = K.run_case(a.body, lvl, conds[i], a.root, nproc=a.nproc, docker=True)
            f = r.get("forces", {})
            print(json.dumps(dict(id=cid, cells=r["cells"], s=round(r["solve_s"]), n=f.get("n_iter"), X=f.get("X"),
                                  Y=f.get("Y"), N=f.get("N"), err=r.get("error"))), flush=True)


if __name__ == "__main__":
    main()
