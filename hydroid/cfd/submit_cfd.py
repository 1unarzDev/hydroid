"""Submit a CFD wave: hydroid.cluster.submit --dry-run (push repo + jobs.json), then add needs.mem_gb to every job
(submit.py has no flag for it; RECIPE.txt asks for it), then bundle push + research submit exactly as submit.py does.

  python -m hydroid.cfd.submit_cfd --cells cells.json --campaign hydroid-cfd-x-1 --est 3600 --mem-gb 3 \
      --purpose "..." [--profile cpu] [--go]        # without --go: dry run only
"""
from __future__ import annotations

import argparse
import json
import os
import time

from hydroid.cluster import submit as S


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True)
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--est", type=int, required=True)
    ap.add_argument("--mem-gb", type=float, default=3.0)
    ap.add_argument("--profile", default="cpu")
    ap.add_argument("--purpose", required=True)
    ap.add_argument("--go", action="store_true")
    a = ap.parse_args(argv)
    S.main(["--runner", "hydroid.cfd.runner", "--cells", a.cells, "--campaign", a.campaign, "--est", str(a.est),
            "--profile", a.profile, "--rented-only", "--purpose", a.purpose, "--dry-run"])
    base = os.path.join(S.ROOT, a.campaign)
    jp = os.path.join(base, "jobs.json")
    J = json.load(open(jp))
    for j in J["jobs"]:
        j["needs"]["mem_gb"] = a.mem_gb if not j["job_id"].endswith(".canary") else 1.0
    json.dump(J, open(jp, "w"), indent=1)
    print(f"{len(J['jobs'])} jobs, needs.mem_gb={a.mem_gb} -> {jp}")
    if not a.go:
        print("dry run (no --go): nothing uploaded")
        return 0
    meta = json.load(open(os.path.join(base, "campaign.json")))
    name = "hydroid_" + a.campaign.replace("-", "_").replace(".", "_")
    r = S.sh([S.RESEARCH, "bundle", "push", "-p", S.PROJECT, name, meta["push"], meta["push_sha"]], timeout=900)
    if r.returncode:
        raise SystemExit("bundle push failed: " + (r.stderr or r.stdout)[-400:])
    r = S.sh([S.RESEARCH, "submit", "-p", S.PROJECT, jp], timeout=900)
    out = (r.stdout or "") + (r.stderr or "")
    if r.returncode or any(w in out.lower() for w in ("refused", "rejected", "invalid", "error")):
        raise SystemExit(f"submit refused (exit {r.returncode}):\n{out[-2000:]}")
    print(out[-800:])
    json.dump(dict(meta, submitted=time.time()), open(os.path.join(base, "submitted.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
