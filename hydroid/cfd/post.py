"""Force histories -> converged planar forces (X, Y, N) with an iterative-convergence estimate.

    f = forces(cdir)        # dict X, Y, N (full body: x2 on half domains), iterative sd, drift, n_iter, histories
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np


def _read(path):
    rows = []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        vals = line.replace("(", " ").replace(")", " ").split()
        rows.append([float(v) for v in vals])
    return np.asarray(rows)


def _concat(cdir):
    """force.dat / moment.dat of every restart (postProcessing/forces/<startTime>/), later restarts win."""
    dirs = sorted(glob.glob(os.path.join(cdir, "postProcessing", "forces", "*")),
                  key=lambda d: float(os.path.basename(d)))
    Fs, Ms = [], []
    for d in dirs:
        if os.path.exists(os.path.join(d, "force.dat")):
            Fs.append(_read(os.path.join(d, "force.dat")))
            Ms.append(_read(os.path.join(d, "moment.dat")))
    F = np.concatenate([f for f in Fs if f.size]) if Fs else np.zeros((0, 10))
    M = np.concatenate([m for m in Ms if m.size]) if Ms else np.zeros((0, 10))
    _, iF = np.unique(F[::-1, 0], return_index=True)
    _, iM = np.unique(M[::-1, 0], return_index=True)
    F = F[::-1][iF]
    M = M[::-1][iM]
    return F, M


def converged(cdir, L, window=100, tol=0.002, min_iter=400):
    """Mean of the last `window` iterations vs the previous window: change < tol x scale for X, Y, N."""
    try:
        F, M = _concat(cdir)
    except Exception:
        return False, None
    n = min(len(F), len(M))
    if n < max(min_iter, 2 * window):
        return False, None
    X, Y, N = F[:n, 1], F[:n, 2], M[:n, 3]
    scale = max(abs(X[-window:].mean()), abs(Y[-window:].mean()), abs(N[-window:].mean()) / L, 1e-12)
    d = [abs(q[-window:].mean() - q[-2 * window:-window].mean()) / (scale * (L if k == 2 else 1.0))
         for k, q in enumerate((X, Y, N))]
    osc = [np.ptp(q[-window:]) / 2 / (scale * (L if k == 2 else 1.0)) for k, q in enumerate((X, Y, N))]
    return max(d) < tol and max(osc) < 5 * tol, dict(change=d, osc=osc, n=n)


def forces(cdir, tail=0.2):
    fi = json.load(open(os.path.join(cdir, "flowinfo.json")))
    F, M = _concat(cdir)
    n = min(len(F), len(M))
    F, M = F[:n], M[:n]
    it = F[:, 0]
    # half domain about z = 0: x2 restores the full body. Double-body hull (GENX-CFD fix): the domain z >= 0 IS the
    # wetted hull, the symmetry plane stands in for the free surface, so the patch force is the hull force (x1).
    fac = 2.0 if (fi["half"] and not fi.get("double_body")) else 1.0
    hist = dict(it=it, X=fac * F[:, 1], Y=fac * F[:, 2], N=fac * M[:, 3],
                Xp=fac * F[:, 4], Xv=fac * F[:, 7])
    k0 = int((1 - tail) * n)
    out = dict(n_iter=int(it[-1]) if n else 0)
    for key in ("X", "Y", "N", "Xp", "Xv"):
        h = hist[key][k0:]
        out[key] = float(np.mean(h))
        out[f"{key}_osc"] = float(np.ptp(h) / 2)                               # half peak-to-peak over the tail
        half = len(h) // 2
        out[f"{key}_drift"] = float(np.mean(h[half:]) - np.mean(h[:half])) if half else 0.0
    out["hist"] = {k: v[:: max(1, n // 400)].tolist() for k, v in hist.items()}
    return out


def residuals(cdir, app=None):
    """Last initial residuals from the solver log."""
    logs = sorted(glob.glob(os.path.join(cdir, "log.*Foam*")), key=os.path.getmtime)
    if not logs:
        return {}
    res = {}
    for line in open(logs[-1]):
        if "Solving for" in line and "Initial residual" in line:
            fld = line.split("Solving for")[1].split(",")[0].strip()
            res[fld] = float(line.split("Initial residual =")[1].split(",")[0])
    return res
