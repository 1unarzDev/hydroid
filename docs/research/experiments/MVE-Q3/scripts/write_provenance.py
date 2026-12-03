import json, os, subprocess, glob, platform
import pandas as pd
R = os.path.expanduser("~/hydroid/docs/experiments/MVE-Q3")
H = os.path.expanduser("~/hydroid")
sha = subprocess.run(["git", "-C", H, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
dirty = subprocess.run(["git", "-C", H, "status", "--porcelain"], capture_output=True, text=True).stdout.strip() != ""
secs = 0.0
for f in ("sdp_1dof.csv", "sdp_1dof_b.csv", "traj_1dof.csv"):
    p = f"{R}/raw/{f}"
    if os.path.exists(p):
        secs += pd.read_csv(p).secs.sum()
for f in ("sdp_3dof.jsonl", "traj_3dof.jsonl"):
    p = f"{R}/raw/{f}"
    if os.path.exists(p):
        secs += sum(json.loads(l).get("secs", 0) for l in open(p))
prov = dict(
    experiment="MVE-Q3", worker="theory-c1", date="2026-12-01", git_sha=sha, git_dirty=dirty,
    dirty_note="tree dirty from other workers' uncommitted edits; hydroid/theory/ and docs/experiments/MVE-Q3/ are new and uncommitted",
    code=["hydroid/theory/moments.py", "hydroid/theory/surge1d.py", "hydroid/theory/planar3.py", "hydroid/theory/common.py",
          "docs/experiments/MVE-Q3/scripts/*.py"],
    seeds=dict(traj_1dof="numpy default_rng([20261201, cell_id]) cell_id = 1..99 in (Pi4, kappa, Pi1) loop order",
               traj_3dof="default_rng([20261202, cell_index])", tightness_probe="default_rng([7, int(100*Pi1)])",
               energy_bound="default_rng(0)"),
    software=dict(python=platform.python_version(), cvxpy="1.9.4", clarabel="0.11.1", scs="3.3.2", jax="0.12.1",
                  numpy="2.5.5", scipy="1.18.1"),
    environment="local shared box, nice -n 15, OMP_NUM_THREADS 2-4, JAX_PLATFORMS=cpu; no rented compute",
    cost=dict(usd=0.0, wall_seconds_logged=round(secs, 1), cpu_hours_est=round(secs * 2 / 3600, 2),
              note="sum of per-cell wall seconds x ~2 threads; excludes development runs (~0.5 CPU-h)"),
)
json.dump(prov, open(f"{R}/provenance.json", "w"), indent=1)
print(prov)
