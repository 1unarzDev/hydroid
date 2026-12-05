"""Send a wave of hydroid cell-runner jobs to the research cluster (project crane, rented CPU boxes).

  python -m hydroid_research.cluster.submit --runner hydroid_research.x.my_runner --cells cells.json --campaign hydroid-<what>-<n>
         [--est 900] [--profile cpu|cpu_x] [--threads N] [--max-jobs 200] [--capytaine] [--no-canary-job]
         [--allow-heldout] [--purpose "..."] [--dry-run]

A cell runner is a module in the hydroid package with ``main(argv)`` taking ``--job J --cells cells.json --out DIR``:
it runs element J of the cells list and writes its results (each file <= 95 MB) into DIR, which is
$CRANE_RUN_DIR/artifacts on the box. Optional: DIR/metrics.json (<= 1000 finite numbers) becomes the job's metrics.

What it does (nothing is committed in ~/hydroid):
  * copies the hydroid package (working tree, dirty or not) + cells.json + COMMIT (~/hydroid HEAD) + dirty.diff into a
    one-commit repo at ~/.cache/marine-runs/2026-12/hydroid/cluster/<campaign>/push and bundles it to the coordinator;
  * writes rc-job/1 py_command jobs (one per cell, + a 1-3 min canary job running hydroid_research.cluster.canary_runner at
    priority 0 unless --no-canary-job, in which case cell 0 is flagged canary) to <campaign>/jobs.json;
  * threads are truly bounded: hydroid_research.cluster.launch pins each job to $HYDROID_THREADS cores (sched_setaffinity,
    slot = $CRANE_ISOLATION_ID) before anything imports, so XLA/LLVM/OpenMP pools size to it (unpinned, one JAX+numba
    job made 121 threads on a 20-core host and 8 of them died at a 400-pid limit; pinned: 8 threads each, 8/8 ran);
    it logs a HYDROID-PREFLIGHT line (threads, affinity, ulimit -u, pids.max) to command.log;
  * the run line builds a cached venv at /workspace/venv-hydroid (flock-guarded, installed once per box per dep set),
    sets threads + JAX_PLATFORMS=cpu and runs the runner; per-job timings go to metrics.json (hyd_install_s, hyd_run_s);
  * submits with `research submit -p crane jobs.json`.
Guards: seeds in TEST [5e6, 6e6) or UNSEEN [7e6, 8e6) need --allow-heldout; --max-jobs; campaign must be
hydroid-<what>-<n> and new (a tripped batch is resubmitted under a new name, never resumed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

# the repo this file lives in (research/hydroid_research/cluster/submit.py), or $HYDROID_ROOT
HYD = os.environ.get("HYDROID_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
PACKAGES = {"hydroid": "hydroid", "hydroid_research": os.path.join("research", "hydroid_research")}
ROOT = os.path.expanduser("~/.cache/marine-runs/2026-12/hydroid/cluster")
RESEARCH = os.path.expanduser("~/research-cluster/bin/research")
PROJECT = "crane"
RESERVED = {"TEST": (5_000_000, 5_999_999), "UNSEEN": (7_000_000, 7_999_999)}
# pinned to the local ~/.cache/hydroid-venv (py3.12) so box results match local pilots
DEPS = ["numpy==2.5.5", "scipy==1.18.1", "jax[cpu]==0.12.1", "numba==0.68.1", "cvxpy==1.9.4", "clarabel==0.11.1",
        "scs==3.3.2", "pyyaml==6.0.4"]
CAPYTAINE = ["capytaine==3.1.0"]
CANARY_RUNNER = "hydroid_research.cluster.canary_runner"


def sh(args, **kw):
    return subprocess.run(args, text=True, capture_output=True, **kw)


# ---------------------------------------------------------------- guards

def _seed_values(obj, key=""):
    """Every integer under a key containing 'seed' (recursively), plus [s0, s0+n) ranges given as seed0/n_seeds."""
    out = []
    if isinstance(obj, dict):
        s0 = next((obj[k] for k in ("seed0", "seed_start", "seed_base") if isinstance(obj.get(k), int)), None)
        n = next((obj[k] for k in ("n_seeds", "nseeds", "seeds_n", "n_seed") if isinstance(obj.get(k), int)), None)
        if s0 is not None and n:
            out.append((s0, s0 + n - 1))
        for k, v in obj.items():
            out += _seed_values(v, k)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out += _seed_values(v, key)
    elif isinstance(obj, int) and not isinstance(obj, bool) and "seed" in key.lower():
        out.append((obj, obj))
    return out


def heldout_hits(cells):
    hits = set()
    for lo, hi in _seed_values(cells):
        for name, (a, b) in RESERVED.items():
            if lo <= b and hi >= a:
                hits.add(name)
    return sorted(hits)


# ---------------------------------------------------------------- push repo

def build_push(campaign, cells_path, force=False):
    base = os.path.join(ROOT, campaign)
    push = os.path.join(base, "push")
    if os.path.exists(os.path.join(base, "submitted.json")) and not force:
        raise SystemExit(f"{campaign} was already submitted ({base}); use a NEW campaign name (hydroid-<what>-<n+1>)")
    if os.path.exists(push):
        shutil.rmtree(push)
    os.makedirs(push)
    head = sh(["git", "-C", HYD, "rev-parse", "HEAD"]).stdout.strip()
    paths = list(PACKAGES.values()) + ["descriptions"]
    diff = sh(["git", "-C", HYD, "diff", "HEAD", "--"] + paths).stdout
    status = sh(["git", "-C", HYD, "status", "--porcelain", "--"] + paths).stdout
    for name, rel in PACKAGES.items():         # both packages side by side at the root, so PYTHONPATH=$S finds them
        shutil.copytree(os.path.join(HYD, rel), os.path.join(push, name),
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"))
    astro_fit = os.path.expanduser("~/astro_dock/tools/astro/engine/fit.py")
    if os.path.exists(astro_fit):        # the astro ladder baseline runs astro's own maths, unmodified
        os.makedirs(os.path.join(push, "vendor"), exist_ok=True)
        rev = sh(["git", "-C", os.path.dirname(astro_fit), "rev-parse", "HEAD"]).stdout.strip()
        with open(astro_fit) as src, open(os.path.join(push, "vendor", "astro_engine_fit.py"), "w") as dst:
            dst.write(f"# vendored from astro_dock tools/astro/engine/fit.py @ {rev}\n" + src.read())
    if os.path.isdir(os.path.join(HYD, "descriptions")):
        shutil.copytree(os.path.join(HYD, "descriptions"), os.path.join(push, "descriptions"))
    shutil.copy(cells_path, os.path.join(push, "cells.json"))
    dirty_h = hashlib.sha1(diff.encode() + status.encode()).hexdigest()[:8] if status.strip() else ""
    with open(os.path.join(push, "COMMIT"), "w") as f:
        f.write(head + ("+dirty-" + dirty_h if dirty_h else "") + "\n")
    with open(os.path.join(push, "dirty.diff"), "w") as f:
        f.write("# git status --porcelain -- hydroid\n" + "".join("# " + l + "\n" for l in status.splitlines()) + diff)
    g = ["git", "-C", push]
    for c in (g + ["init", "-q"], g + ["add", "-A"],
              g + ["-c", "user.name=hydroid", "-c", "user.email=hydroid@local", "commit", "-qm", f"{campaign} @ {head[:12]}"]):
        r = sh(c)
        if r.returncode:
            raise SystemExit(f"push repo: {' '.join(c[3:])} failed: {r.stderr[-300:]}")
    sha = sh(g + ["rev-parse", "HEAD"]).stdout.strip()
    return base, push, sha, head, dirty_h


# ---------------------------------------------------------------- run line

def run_line(name, runner, job, threads, deps):
    req = " ".join(f"'{d}'" for d in deps)
    h = hashlib.sha1(" ".join(sorted(deps)).encode()).hexdigest()[:12]
    V = "$W/venv-hydroid"
    return (
        f'set -e; S="$PWD/src/{name}"; '
        f'test -f "$S/hydroid/__init__.py" || {{ echo "repo missing at $S" >&2; ls -la "$PWD" "$PWD/src" >&2; exit 3; }}; '
        f'T0=$(date +%s); mkdir -p "$CRANE_RUN_DIR/artifacts"; '
        # rented boxes: /workspace; a free worker without a writable /workspace: ~/.cache/hydroid-cluster
        f'W=/workspace; mkdir -p $W 2>/dev/null && [ -w $W ] || W="${{XDG_CACHE_HOME:-$HOME/.cache}}/hydroid-cluster"; '
        f'mkdir -p "$W"; '
        # one install per box per dependency set: concurrent jobs wait on the lock, then reuse the venv
        f'exec 9>"$W/venv-hydroid.lock"; flock 9; '
        f'if [ "$(cat {V}/.stamp 2>/dev/null)" != "{h}" ]; then '
        f'  [ -x {V}/bin/python ] || python3 -m venv {V} || python3 -m uv venv -q {V} '
        f'    || {{ python3 -m pip install -q --user uv && python3 -m uv venv -q {V}; }}; '
        f'  if python3 -m uv --version >/dev/null 2>&1; then python3 -m uv pip install -q --python {V}/bin/python {req}; '
        f'  else {V}/bin/python -m pip install -q --no-cache-dir {req}; fi; '
        f'  echo {h} > {V}/.stamp; INSTALLED=1; fi; '
        f'flock -u 9; exec 9>&-; T1=$(date +%s); '
        f'TH={threads}; export OMP_NUM_THREADS=$TH MKL_NUM_THREADS=$TH OPENBLAS_NUM_THREADS=$TH NUMBA_NUM_THREADS=$TH '
        f'HYDROID_THREADS=$TH JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false '
        f'XLA_FLAGS="--xla_cpu_multi_thread_eigen=false --xla_force_host_platform_device_count=1" '
        f'NUMBA_THREADING_LAYER=workqueue TF_NUM_INTEROP_THREADS=1 TF_NUM_INTRAOP_THREADS=$TH '
        f'JAX_COMPILATION_CACHE_DIR=$W/jaxcache-hydroid NUMBA_CACHE_DIR=$W/numbacache-hydroid '
        f'PYTHONPATH="$S" PYTHONUNBUFFERED=1; cd "$S"; '
        f'set +e; {V}/bin/python -m hydroid_research.cluster.launch {runner} --job {job} --cells cells.json --out "$CRANE_RUN_DIR/artifacts"; RC=$?; set -e; '
        f'T2=$(date +%s); '
        f'{V}/bin/python - "$CRANE_RUN_DIR" $((T1-T0)) $((T2-T1)) "${{INSTALLED:-0}}" $RC $T0 <<\'PYEOF\'\n'
        'import json, math, os, sys\n'
        'd, ins, run, fresh, rc, t0 = sys.argv[1], *map(float, sys.argv[2:])\n'
        'm = {}\n'
        'p = os.path.join(d, "artifacts", "metrics.json")\n'
        'if os.path.exists(p):\n'
        '    try:\n'
        '        m = {k: float(v) for k, v in json.load(open(p)).items() if isinstance(v, (int, float)) and math.isfinite(v)}\n'
        '    except Exception:\n'
        '        m = {}\n'
        'm.update(hyd_install_s=ins, hyd_run_s=run, hyd_fresh_install=fresh, hyd_rc=rc, hyd_t0=t0)\n'
        'json.dump(dict(list(m.items())[-1000:]), open(os.path.join(d, "metrics.json"), "w"))\n'
        'PYEOF\n'
        'exit $RC'
    )


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runner", required=True, help="module path in the hydroid package exposing main(argv)")
    ap.add_argument("--cells", required=True, help="JSON list of job specs (or {'jobs': [...]}); one job per element")
    ap.add_argument("--campaign", required=True, help="hydroid-<what>-<n>")
    ap.add_argument("--est", type=int, default=900, help="honest est_seconds per job, measured locally (limit 240 min)")
    ap.add_argument("--profile", choices=["cpu", "cpu_x"], default="cpu",
                    help="cpu: 1 core per job, many jobs per box; cpu_x: one job per box with every core and all RAM")
    ap.add_argument("--threads", default=None,
                    help="threads per job (default 1 on cpu, $CRANE_CPUS on cpu_x). On cpu boxes CRANE_CPUS is the "
                         "WHOLE box and each job holds one core slot, so more than 1 oversubscribes the box")
    ap.add_argument("--max-jobs", type=int, default=200, help="budget guard: refuse waves larger than this")
    ap.add_argument("--free-only", action="store_true",
                    help="free workers only: needs.tags ['cpu'] with NO 'cloud-ok' (every rented box requires cloud-ok, so "
                         "it can never lease these, whatever envelope is open; the free cpu hosts take them). Tagging "
                         "cloud-ok alone put dev-5 on boxes rented for another study (2026-12-05). Owner rule: hydroid "
                         "waves on free workers only")
    ap.add_argument("--rented-only", action="store_true",
                    help="add the 'vast' tag: only rented boxes take the jobs (default: free workers that advertise "
                         "cloud-ok/cpu/rented, e.g. harmony, take them first at no cost)")
    ap.add_argument("--capytaine", action="store_true", help="also install capytaine on the box")
    ap.add_argument("--no-canary-job", action="store_true", help="flag cell 0 as the canary instead of adding one")
    ap.add_argument("--allow-heldout", action="store_true", help="allow seeds in the TEST / UNSEEN reserved ranges")
    ap.add_argument("--priority", type=int, default=2)
    ap.add_argument("--purpose", default=None, help="one plain sentence on what this wave measures")
    ap.add_argument("--submitter", default="hydroid")
    ap.add_argument("--dry-run", action="store_true", help="build push repo + jobs.json, upload and submit nothing")
    ap.add_argument("--force", action="store_true", help="rebuild a campaign dir that was already submitted (dangerous)")
    a = ap.parse_args(argv)

    if not re.fullmatch(r"hydroid-[a-z0-9][a-z0-9_.]*(-[a-z0-9_.]+)*-\d+", a.campaign):
        raise SystemExit("campaign must be named hydroid-<what>-<n> (lowercase), e.g. hydroid-c1sparse-1")
    top, _, rest = a.runner.partition(".")
    mod = os.path.join(PACKAGES.get(top, top), rest.replace(".", "/"))
    if top not in PACKAGES or not (os.path.exists(os.path.join(HYD, mod + ".py"))
                                   or os.path.exists(os.path.join(HYD, mod, "__main__.py"))):
        raise SystemExit(f"runner {a.runner} not found under {HYD}")
    raw = json.load(open(a.cells))
    cells = raw.get("jobs") if isinstance(raw, dict) else raw
    if not isinstance(cells, list) or not cells:
        raise SystemExit("cells.json must be a non-empty list of job specs (or {'jobs': [...]})")
    hits = heldout_hits(raw)
    if hits and not a.allow_heldout:
        raise SystemExit(f"cells contain seeds in reserved held-out range(s) {hits}; pass --allow-heldout if intended")
    n = len(cells) + (0 if a.no_canary_job else 1)
    if n > a.max_jobs:
        raise SystemExit(f"{n} jobs > --max-jobs {a.max_jobs} (budget guard)")
    if a.est > 240 * 60:
        raise SystemExit("--est over the 240 min per-job limit: split the cells")

    base, push, sha, head, dirty = build_push(a.campaign, a.cells, a.force)
    name = "hydroid_" + a.campaign.replace("-", "_").replace(".", "_")
    threads = a.threads or ("${CRANE_CPUS:-1}" if a.profile == "cpu_x" else "1")
    deps = DEPS + (CAPYTAINE if a.capytaine else [])
    tags = ["cloud-ok", "cpu", "rented"] if a.profile == "cpu" else ["cloud-ok", "cpu_x", "rented"]
    if a.rented_only:
        tags.append("vast")
    if a.free_only:
        if a.rented_only:
            raise SystemExit("--free-only and --rented-only contradict each other")
        tags = ["cpu"]                     # no cloud-ok: rented boxes require it (push manager, 2026-12-05)
    purpose = a.purpose or f"hydroid {a.campaign}: {len(cells)} cells of {a.runner}"
    repos = [{"name": name, "url": push, "ref": sha}]

    def job(jid, runner, j, est, prio, canary, cell_seed):
        return {"schema": "rc-job/1", "job_id": jid, "kind": "py_command", "purpose": purpose, "est_seconds": est,
                "submitter": a.submitter, "campaign": a.campaign, "priority": prio, "seeds": [cell_seed],
                "repos": repos, "max_attempts": 3, "needs": {"os": ["linux"], "gpu": False, "tags": tags},
                "spec": {"run": run_line(name, runner, j, threads, deps), "lineage": f"hydroid:{a.runner}",
                         **({"canary": True} if canary else {})}}

    jobs = []
    if not a.no_canary_job:
        jobs.append(job(f"{a.campaign}.canary", CANARY_RUNNER, 0, 300, 0, True, 0))
    for j in range(len(cells)):
        c0 = a.no_canary_job and j == 0
        jobs.append(job(f"{a.campaign}.{j:04d}", a.runner, j, 300 if c0 and a.runner == CANARY_RUNNER else a.est,
                        0 if c0 else a.priority, c0, j))
    jp = os.path.join(base, "jobs.json")
    json.dump({"jobs": jobs}, open(jp, "w"), indent=1)
    meta = dict(campaign=a.campaign, runner=a.runner, jobs=[x["job_id"] for x in jobs], push=push, push_sha=sha,
                hydroid_head=head, dirty=dirty, profile=a.profile, threads=threads, deps=deps, est=a.est,
                cells=len(cells), created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    json.dump(meta, open(os.path.join(base, "campaign.json"), "w"), indent=1)
    print(f"{len(jobs)} jobs -> {jp}  (push {sha[:12]}, hydroid {head[:12]}{' +dirty ' + dirty if dirty else ''})")
    if a.dry_run:
        print("dry run: nothing uploaded or submitted")
        return 0
    r = sh([RESEARCH, "bundle", "push", "-p", PROJECT, name, push, sha], timeout=900)
    if r.returncode:
        raise SystemExit("bundle push failed: " + (r.stderr or r.stdout)[-400:])
    r = sh([RESEARCH, "submit", "-p", PROJECT, jp], timeout=900)
    out = (r.stdout or "") + (r.stderr or "")
    if r.returncode or any(w in out.lower() for w in ("refused", "rejected", "invalid", "error")):
        raise SystemExit(f"submit refused (exit {r.returncode}):\n{out[-2000:]}")
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    print("\n".join(lines[:3] + (["..."] if len(lines) > 4 else []) + lines[-1:] if len(lines) > 4 else lines))
    json.dump(dict(meta, submitted=time.time()), open(os.path.join(base, "submitted.json"), "w"), indent=1)
    print(f"watch:   python -m hydroid_research.cluster.collect --campaign {a.campaign} [--wait 1800]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
