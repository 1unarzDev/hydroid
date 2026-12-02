"""Run OpenFOAM steps locally (Docker image hydroid-foam:1912, --cpus=2 --memory=3g, nice 15) or natively on a box
(Debian/Ubuntu `apt-get install openfoam`, v1912 on python:3.12-slim / trixie).

    ensure_foam()                         # native: install if simpleFoam is missing; returns install seconds
    sh(cdir, "blockMesh", docker=True)    # one OpenFOAM command in the case directory, log to cdir/log.<app>
    mesh(cdir, nproc)                     # blockMesh, surfaceFeatureExtract, snappyHexMesh -overwrite, checkMesh
    solve(cdir, nproc)                    # (decomposePar), simpleFoam / SRFSimpleFoam
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import time

IMAGE = "hydroid-foam:1912"
ENV = dict(WM_PROJECT_DIR="/usr/share/openfoam", WM_PROJECT="OpenFOAM", WM_PROJECT_VERSION="v1912",
           OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1", OMPI_MCA_btl_vader_single_copy_mechanism="none",
           OMPI_MCA_rmaps_base_oversubscribe="1")


def ensure_foam():
    if shutil.which("simpleFoam"):
        return 0.0
    t0 = time.time()
    env = dict(os.environ, DEBIAN_FRONTEND="noninteractive")
    subprocess.run(["apt-get", "update", "-qq"], check=True, env=env, capture_output=True)
    subprocess.run(["apt-get", "install", "-y", "-qq", "--no-install-recommends", "openfoam"], check=True, env=env,
                   capture_output=True)
    return time.time() - t0


def sh(cdir, cmd, docker=False, nproc=1, log=None, timeout=None):
    cdir = os.path.abspath(cdir)
    app = cmd.split()[0] if not cmd.startswith("mpirun") else cmd.split()[3]
    log = log or f"log.{app}"
    if docker:
        envs = sum([["-e", f"{k}={v}"] for k, v in ENV.items()], [])
        full = ["nice", "-n", "15", "docker", "run", "--rm", f"--cpus={max(nproc, 1)}", "--memory=3g",
                "-u", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp", *envs, "-v", f"{cdir}:/case", "-w", "/case",
                IMAGE, "bash", "-c", f"{cmd} > {log} 2>&1"]
    else:
        full = ["bash", "-c", f"cd '{cdir}' && {cmd} > {log} 2>&1"]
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
    t["check"] = sh(cdir, "checkMesh -constant", docker)
    txt = open(os.path.join(cdir, "log.checkMesh")).read()
    m = re.search(r"cells:\s+(\d+)", txt)
    ok = "Mesh OK" in txt
    return dict(times=t, cells=int(m.group(1)) if m else -1, mesh_ok=ok,
                failed_checks=re.findall(r"\*\*\*(.*)", txt)[:6])


def solve(cdir, nproc=1, docker=False, app=None, timeout=None):
    import json
    app = app or ("SRFSimpleFoam" if json.load(open(os.path.join(cdir, "flowinfo.json")))["cond"]["kind"] == "srf"
                  else "simpleFoam")
    if nproc > 1:
        sh(cdir, "decomposePar -force", docker)
        dt = sh(cdir, f"mpirun -np {nproc} {app} -parallel", docker, nproc=nproc, log=f"log.{app}", timeout=timeout)
    else:
        dt = sh(cdir, app, docker, timeout=timeout)
    return dt
