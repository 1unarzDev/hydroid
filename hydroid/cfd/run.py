"""Run OpenFOAM steps locally (Docker image hydroid-foam:2412 = python:3.12-slim + OpenCFD openfoam2412 from
dl.openfoam.com, --cpus=2 --memory=3g, nice 15) or natively on a box (same apt install, ~35 s on trixie).
(The Debian `openfoam` package, v1912, installs in 16 s but every function object aborts with an IOstream "sha1"
error, so forces cannot be extracted with it.)

    ensure_foam()                         # native: install if simpleFoam is missing; returns install seconds
    sh(cdir, "blockMesh", docker=True)    # one OpenFOAM command in the case directory, log to cdir/log.<app>
    mesh(cdir, nproc)                     # blockMesh, surfaceFeatureExtract, snappyHexMesh -overwrite, checkMesh
    solve(cdir, nproc)                    # (decomposePar), simpleFoam in chunks until forces converge
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import time

IMAGE = "hydroid-foam:2412"
BASHRC = "/usr/lib/openfoam/openfoam2412/etc/bashrc"
ENV = dict(OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1", OMPI_MCA_btl_vader_single_copy_mechanism="none",
           OMPI_MCA_rmaps_base_oversubscribe="1")


def ensure_foam():
    """Install OpenFOAM v2412 (OpenCFD apt repo) once per box: flock-serialised (several jobs share a box and dpkg has
    one lock), dpkg lock timeout, 3 attempts, stderr kept in the error."""
    if os.path.exists(BASHRC):
        return 0.0
    import fcntl
    t0 = time.time()
    env = dict(os.environ, DEBIAN_FRONTEND="noninteractive")
    sudo = [] if os.geteuid() == 0 else ["sudo", "-E"]
    apt = "apt-get -o DPkg::Lock::Timeout=900 -o Acquire::Retries=3"
    cmd = (f"{apt} update -qq && {apt} install -y -qq --no-install-recommends curl ca-certificates gnupg && "
           "curl -fsSL https://dl.openfoam.com/add-debian-repo.sh -o /tmp/of-repo.sh && bash /tmp/of-repo.sh && "
           f"{apt} install -y -qq --no-install-recommends openfoam2412")
    lockdir = "/workspace" if os.path.isdir("/workspace") and os.access("/workspace", os.W_OK) else "/tmp"
    with open(os.path.join(lockdir, "hydroid-openfoam.lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        err = ""
        for attempt in range(3):
            if os.path.exists(BASHRC):
                break
            r = subprocess.run(sudo + ["bash", "-c", cmd], env=env, capture_output=True, text=True)
            if r.returncode == 0 and os.path.exists(BASHRC):
                break
            err = (r.stdout or "")[-800:] + (r.stderr or "")[-1500:]
            time.sleep(20 * (attempt + 1))
        fcntl.flock(lk, fcntl.LOCK_UN)
    if not os.path.exists(BASHRC):
        raise RuntimeError(f"OpenFOAM install failed (uid {os.geteuid()}):\n{err}")
    return time.time() - t0


def sh(cdir, cmd, docker=False, nproc=1, log=None, timeout=None):
    cdir = os.path.abspath(cdir)
    app = cmd.split()[0] if not cmd.startswith("mpirun") else cmd.split()[3]
    log = log or f"log.{app}"
    if docker:
        envs = sum([["-e", f"{k}={v}"] for k, v in ENV.items()], [])
        full = ["nice", "-n", "15", "docker", "run", "--rm", f"--cpus={max(nproc, 1)}", "--memory=3g",
                "-u", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp", *envs, "-v", f"{cdir}:/case", "-w", "/case",
                IMAGE, "bash", "-c", f"source {BASHRC} >/dev/null 2>&1; {cmd} > {log} 2>&1"]
    else:
        full = ["bash", "-c", f"source {BASHRC} >/dev/null 2>&1; cd '{cdir}' && {cmd} > {log} 2>&1"]
    env = dict(os.environ, **ENV)
    t0 = time.time()
    r = subprocess.run(full, env=env, timeout=timeout)
    dt = time.time() - t0
    if r.returncode:
        tail = open(os.path.join(cdir, log)).read()[-1500:] if os.path.exists(os.path.join(cdir, log)) else ""
        raise RuntimeError(f"{cmd} failed ({r.returncode}) in {cdir}:\n{tail}")
    return dt


def mesh(cdir, docker=False):
    t = {}
    t["blockMesh"] = sh(cdir, "blockMesh", docker)
    t["feat"] = sh(cdir, "surfaceFeatureExtract", docker)
    t["snappy"] = sh(cdir, "snappyHexMesh -overwrite", docker)
    t["topoSet"] = sh(cdir, "topoSet -constant", docker)      # cellZone "all" for the MRF (rotating-arm) cases
    t["check"] = sh(cdir, "checkMesh -constant", docker)
    txt = open(os.path.join(cdir, "log.checkMesh")).read()
    m = re.search(r"cells:\s+(\d+)", txt)
    ok = "Mesh OK" in txt
    return dict(times=t, cells=int(m.group(1)) if m else -1, mesh_ok=ok,
                failed_checks=re.findall(r"\*\*\*(.*)", txt)[:6])


def _set_end(cdir, end, chunk):
    p = os.path.join(cdir, "system", "controlDict")
    s = open(p).read()
    s = re.sub(r"endTime \d+;", f"endTime {end};", s)
    s = re.sub(r"writeInterval \d+; purgeWrite", f"writeInterval {chunk}; purgeWrite", s)
    open(p, "w").write(s)


def solve(cdir, nproc=1, docker=False, app=None, timeout=None, chunk=200, max_iter=2500, L=1.0, tol=0.002):
    """Run in chunks of `chunk` iterations (restart from the last written time) until the X, Y, N window means
    change by < tol (post.converged) or max_iter. Returns (seconds, convergence info)."""
    import json
    from . import post
    app = app or "simpleFoam"
    if os.path.exists(os.path.join(cdir, "system", "setExprFieldsDict")):
        sh(cdir, "setExprFields", docker)           # optional field initialisation
    if nproc > 1:
        sh(cdir, "decomposePar -force", docker)
    dt, end, k, info = 0.0, 0, 0, None
    while end < max_iter:
        end = min(end + chunk, max_iter)
        _set_end(cdir, end, chunk)
        log = f"log.{app}.{k}"
        if nproc > 1:
            dt += sh(cdir, f"mpirun -np {nproc} {app} -parallel", docker, nproc=nproc, log=log, timeout=timeout)
        else:
            dt += sh(cdir, app, docker, log=log, timeout=timeout)
        k += 1
        ok, info = post.converged(cdir, L, tol=tol)
        if ok:
            break
    return dt, dict(info or {}, n_end=end, converged=bool(info) and ok)
