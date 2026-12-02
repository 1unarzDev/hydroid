import json, os, subprocess, glob
R = os.path.expanduser("~/hydroid/docs/experiments/C1-SPARSE"); H = os.path.expanduser("~/hydroid")
sha = subprocess.run(["git", "-C", H, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
dirty = subprocess.run(["git", "-C", H, "status", "--porcelain"], capture_output=True, text=True).stdout.strip() != ""
loc = 0.0
for f in glob.glob(f"{R}/raw/*.jsonl"):
    for l in open(f):
        d = json.loads(l); loc += d.get("secs", 0) or 0
for f in glob.glob(f"{R}/raw/probe3_*.log"):
    for l in open(f):
        if l.startswith("{"): loc += json.loads(l)["secs"]
st = os.path.expanduser("~/.cache/marine-runs/2026-12/hydroid/cluster/hydroid-c1-dense3-1/results/_status.json")
prov = dict(experiment="C1-SPARSE", worker="theory-c1", date="2026-12-01/02", git_sha=sha, git_dirty=dirty,
            code=["hydroid/theory/{moments,certify,surge1d,sparse1d,planar3,planar3_sparse,cluster_runner}.py",
                  "docs/experiments/C1-SPARSE/scripts/*.py", "docs/theory.md §2-§3 edits (MVE-Q3, D0023)"],
            seeds=dict(lag_1dof="default_rng([20261203, int(100*Pi1), int(10*ta)])", h1b_traj="default_rng([20261204, cell])",
                       energy_bound="default_rng(0)", cert_1dof_checks="MVE-Q3 stored trajectories (seeds in MVE-Q3/provenance.json)"),
            local=dict(wall_seconds_logged=round(loc), cpu_hours_est=round(loc * 2 / 3600, 2), usd=0.0),
            cluster=dict(campaign="hydroid-c1-dense3-1", profile="cpu_x --rented-only", jobs=7,
                         status_file=st, usd="see final report (research eta / collect)"),
            dirty_note="other workers' uncommitted edits present; nothing committed by this worker")
json.dump(prov, open(f"{R}/provenance.json", "w"), indent=1)
print(prov)
