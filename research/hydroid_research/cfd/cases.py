"""Case matrices (bodies x conditions) and a one-case driver used both locally and by the cluster runner.

    body(name)                -> (tris, info) with mesh/fluid settings per body
    matrix(name)              -> list of condition dicts for that body (cfd_plan.txt §3, lean)
    run_case(name, level, cond, root, nproc, docker) -> result dict (forces, convergence, timings, mesh stats)
"""
from __future__ import annotations

import json
import math
import os
import shutil
import time

import numpy as np

from . import case as C
from . import geometry as G
from . import post
from . import run as R

# fluid: SUBOFF as in the DTRC basin (Re_L 1.2e7 at 3.05 m/s, L_oa 4.356 m -> nu 1.107e-6); pool vehicles fresh water
BODIES = {
    "suboff": dict(U_nom=3.34, nu=1.107e-6, rho=998.5, N0=24.0, surf_level=3, kind_hint="hull"),
    "remus100": dict(U_nom=1.0, nu=1.0e-6, rho=1000.0, N0=24.0, surf_level=3, feat_level=4, kind_hint="hull"),
    "roboboat_cat": dict(U_nom=0.6, nu=1.0e-6, rho=998.0, N0=24.0, surf_level=2, feat_level=3, kind_hint="hull"),
    "bluerov2_heavy": dict(U_nom=0.5, nu=1.0e-6, rho=1000.0, N0=24.0, surf_level=1, feat_level=2, kind_hint="frame"),
}
try:                                   # GENX-CFD generator bodies (hydroid_research.cfd.genx)
    from . import genx as _genx
    BODIES.update(_genx.bodies())
except Exception:                      # pragma: no cover - generator import must never break the CFD-LEAN bodies
    _genx = None


def body(name):
    if _genx is not None and name in _genx.GEN:
        T, info = _genx.geometry(name)
    else:
        T, info = G.suboff() if name == "suboff" else G.vehicle(name)
    b = BODIES[name]
    info.update(N0=b["N0"], surf_level=b["surf_level"])
    if "feat_level" in b:
        info["feat_level"] = b["feat_level"]
    return T, info


def _drift(U, beta_deg):
    b = math.radians(beta_deg)
    return dict(kind="drift", u=U * math.cos(b), v=U * math.sin(b), r=0.0, U=U, beta=beta_deg)


def _arm(U, rp, L, beta_deg=0.0):
    b = math.radians(beta_deg)
    return dict(kind="srf", u=U * math.cos(b), v=U * math.sin(b), r=rp * U / L, U=U, beta=beta_deg, rp=rp)


def _spin(r, u=0.0, v=0.0):
    return dict(kind="srf", u=u, v=v, r=r, U=math.hypot(u, v), beta=0.0, rp=None)


def matrix(name, L=None):
    """Lean condition list. Signs: FRD body axes; v > 0 = moving to starboard, r > 0 = turning to starboard."""
    if _genx is not None and name in _genx.GEN:
        return _genx.matrix(name)
    if name == "suboff":
        return ([dict(_drift(3.05, 0.0), tag="drag")] +
                [dict(_drift(3.34, b), tag="drift") for b in (2, 4, 6, 10, 14, 18)])
    if name == "remus100":
        L = L or 1.3327
        return ([dict(_drift(U, 0.0), tag="surge") for U in (0.5, 1.0, 2.0)] +
                [dict(_drift(1.0, b), tag="drift") for b in (2, 4, 8, 12, 16, 20)] +
                [dict(_arm(1.0, rp, L), tag="arm") for rp in (0.1, 0.2, 0.3, 0.4, 0.5)] +
                [dict(_arm(1.0, rp, L, b), tag="combined") for b, rp in ((4, 0.2), (4, -0.2), (8, 0.3), (8, -0.3))])
    if name == "roboboat_cat":
        L = L or 1.1
        return ([dict(_drift(U, 0.0), tag="surge") for U in (0.3, 0.6, 1.2)] +
                [dict(_drift(0.6, b), tag="drift") for b in (4, 8, 12, 20, 30)] +
                [dict(_drift(U, 90.0), tag="sway") for U in (0.15, 0.3)] +
                [dict(_arm(0.6, rp, L), tag="arm") for rp in (0.1, 0.2, 0.3, 0.5)] +
                [dict(_spin(r), tag="spin") for r in (0.25, 0.5)] +
                [dict(_arm(0.6, rp, L, b), tag="combined") for b, rp in ((8, 0.2), (8, -0.2), (20, 0.3))])
    if name == "bluerov2_heavy":
        return ([dict(_drift(U, 0.0), tag="surge") for U in (0.25, 0.5, 1.0)] +
                [dict(_drift(U, 180.0), tag="surge_rev") for U in (0.25, 0.5, 1.0)] +
                [dict(_drift(U, 90.0), tag="sway") for U in (0.25, 0.5)] +
                [dict(_drift(0.5, b), tag="oblique") for b in (15, 30, 45, 60)] +
                [dict(_spin(r), tag="spin") for r in (0.25, 0.5, 1.0)] +
                [dict(_spin(0.5, u=0.5), tag="combined"), dict(_spin(0.5, v=0.25), tag="combined")])
    raise KeyError(name)


def mesh_dir(root, name, level):
    return os.path.join(root, f"{name}_{level}_mesh")


def build_mesh(name, level, root, docker=False, nproc=1):
    T, info = body(name)
    b = BODIES[name]
    info["nproc"] = nproc
    mp = C.mesh_params(info, level, b["U_nom"], b["nu"], b["kind_hint"])
    md = mesh_dir(root, name, level)
    if os.path.exists(os.path.join(md, "mesh.json")):
        return json.load(open(os.path.join(md, "mesh.json")))
    shutil.rmtree(md, ignore_errors=True)
    C.write_mesh_case(md, T, info, mp)
    t0 = time.time()
    r = R.mesh(md, docker=docker)
    r.update(mesh_s=time.time() - t0, params=mp, info=info)
    json.dump(r, open(os.path.join(md, "mesh.json"), "w"), indent=1, default=float)
    return r


def case_id(name, level, cond):
    k = cond["kind"]
    s = f"{name}_{level}_{cond.get('tag', k)}_U{cond['U']:.3g}_b{cond.get('beta', 0):g}"
    if k == "srf":
        s += f"_r{cond['r']:.4g}"
    if cond.get("nut_wf"):                          # GENX-CFD deviation wave: wall-function variant in the case id
        s += "_" + cond["nut_wf"].replace("WallFunction", "")
    return s.replace("-", "m")


def run_case(name, level, cond, root, nproc=1, docker=False, n_iter=None, keep=False):
    T, info = body(name)
    b = BODIES[name]
    m = build_mesh(name, level, root, docker, nproc)
    cid = case_id(name, level, cond)
    cd = os.path.join(root, cid)
    shutil.rmtree(cd, ignore_errors=True)
    os.makedirs(cd)
    # bluff open frame: steady RANS force histories oscillate (no steady state); cap and use the tail mean, with the
    # half peak-to-peak oscillation entering the force uncertainty (report.vehicle)
    n_iter = n_iter or (1200 if b["kind_hint"] == "frame" else 3000)
    C.write_flow_case(cd, info, dict(cond, nproc=nproc), n_iter=n_iter, nu=b["nu"], rho=b["rho"])
    C.copy_mesh(mesh_dir(root, name, level), cd)
    t0 = time.time()
    err = None
    conv = None
    try:
        _, conv = R.solve(cd, nproc=nproc, docker=docker, max_iter=n_iter, L=info["L_ref"])
    except Exception as e:                       # keep partial force histories
        err = str(e)[-800:]
    dt = time.time() - t0
    res = dict(id=cid, body=name, level=level, cond=cond, cells=m["cells"], mesh_ok=m["mesh_ok"], solve_s=dt,
               nproc=nproc, error=err, cofr=info["cofr"], L_ref=info["L_ref"], rho=b["rho"], nu=b["nu"],
               layers=m["params"]["layers"], y1=m["params"]["y1"], convergence=conv)
    try:
        res["forces"] = post.forces(cd)
        res["residuals"] = post.residuals(cd)
        res["yplus"] = _yplus(cd)
    except Exception as e:
        res["post_error"] = str(e)[-400:]
    if not keep:
        for sub in os.listdir(cd):
            if sub.startswith("processor") or (sub.replace(".", "").isdigit() and sub != "0"):
                shutil.rmtree(os.path.join(cd, sub), ignore_errors=True)
        shutil.rmtree(os.path.join(cd, "constant", "polyMesh"), ignore_errors=True)
    json.dump(res, open(os.path.join(cd, "result.json"), "w"), indent=1, default=float)
    return res


def _yplus(cd):
    import glob
    f = glob.glob(os.path.join(cd, "postProcessing", "yplus", "*", "yPlus.dat"))
    if not f:
        return None
    last = [l for l in open(f[0]) if not l.startswith("#") and l.strip()][-1].split()
    return dict(min=float(last[2]), max=float(last[3]), mean=float(last[4]))
