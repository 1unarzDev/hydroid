"""L2 added mass by boundary-element potential flow (Capytaine 3.x; Ancellin & Dias 2019), TRUTH chain option only.

    A, meta = added_mass(design)      # 6x6 about the CG, FRD body axes, cached by card hash

Meshes are built from the grammar geometry:
  * torpedo: Myring surface of revolution + fins as thin boxes;
  * open frame: every wet part (boxes, cylinders, spheres); porous plates are tiled into solid tiles with gaps
    (open-area fraction = porosity), so the perforation is geometry, not a factor; overlapping parts are not
    booleaned (interior panels remain: a known error source, reported);
  * ASV hulls: immersed parametric hull surface; zero-frequency limit with the free surface (rigid lid, the
    manoeuvring convention). Submerged vehicles: infinite fluid (no free surface).
Capytaine uses z up; FRD tensors are T A T with T = diag(1, -1, -1, 1, -1, -1).
"""
from __future__ import annotations

import json
import os
import pathlib
import resource
import time

import numpy as np

from hydroid_research.gen import geom
from hydroid_research.gen.geom import gtype, mass_props, myring_table, wigley_section

CACHE = pathlib.Path(os.path.expanduser("~/.cache/marine-runs/2026-12/hydroid/gen_l2/bem_cache"))
TFLIP = np.diag([1.0, -1.0, -1.0, 1.0, -1.0, -1.0])
DOFS = ["Surge", "Sway", "Heave", "Roll", "Pitch", "Yaw"]


def _cpt():
    import capytaine as cpt
    try:
        cpt.set_logging("ERROR")
    except Exception:
        pass
    return cpt


def _to_cpt(v):
    v = np.asarray(v, float).copy()
    v[:, 1] *= -1
    v[:, 2] *= -1
    return v


def _grid_mesh(X, Y, Z, cpt, flip=False):
    """Quad mesh from structured (n, m) vertex grids (FRD); faces [i,j]-[i+1,j]-[i+1,j+1]-[i,j+1]."""
    n, m = X.shape
    V = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    idx = np.arange(n * m).reshape(n, m)
    F = np.stack([idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()], 1)
    if flip:
        F = F[:, ::-1]
    return V, F


def _box(center, dims, h, cpt):
    nres = tuple(int(max(1, np.ceil(s / h))) for s in dims)
    c = np.asarray(center, float)
    m = cpt.mesh_parallelepiped(size=tuple(dims), center=(c[0], -c[1], -c[2]), resolution=nres)
    return m


def _prim_meshes(p, h, cpt):
    c = np.asarray(p.pos, float)
    if p.kind == "box":
        e = np.asarray(p.dims, float)
        if p.porosity > 0:
            # tile the plane of the two largest dims into k1 x k2 solid tiles covering (1 - porosity) of the area
            o = np.argsort(e)
            thin, a1, a2 = o[0], o[1], o[2]
            k1, k2 = max(2, int(round(e[a1] / 0.08))), max(2, int(round(e[a2] / 0.08)))
            f = np.sqrt(1 - p.porosity)
            out = []
            for i in range(k1):
                for j in range(k2):
                    cc = c.copy()
                    cc[a1] += (i + 0.5) * e[a1] / k1 - e[a1] / 2
                    cc[a2] += (j + 0.5) * e[a2] / k2 - e[a2] / 2
                    dd = e.copy()
                    dd[a1] = f * e[a1] / k1
                    dd[a2] = f * e[a2] / k2
                    out.append(_box(cc, dd, h, cpt))
            return out
        return [_box(c, e, h, cpt)]
    if p.kind == "sph":
        r = p.dims[0]
        n = int(max(6, np.ceil(np.pi * r / h)))
        return [cpt.mesh_sphere(radius=r, center=(c[0], -c[1], -c[2]), resolution=(n, 2 * n))]
    r, L = p.dims
    m = cpt.mesh_horizontal_cylinder(length=L, radius=r, center=(0, 0, 0),
                                     resolution=(2, int(max(8, np.ceil(2 * np.pi * r / h))), int(max(2, np.ceil(L / h)))))
    if p.axis == 1:
        m = m.rotated_z(np.pi / 2)
    elif p.axis == 2:
        m = m.rotated_y(np.pi / 2)
    return [m.translated((c[0], -c[1], -c[2]))]


def _torpedo_mesh(d, h, cpt, gap=0.002):
    hh = d.hull
    L = hh["a"] + hh["b"] + hh["c"]
    nx = int(np.clip(np.ceil(L / h), 30, 70))
    t = np.linspace(0, np.pi, nx)
    s = 0.5 * (1 - np.cos(t)) * L                                    # cosine clustering at the tips
    r = geom.myring_radius(s, hh["a"], hh["b"], hh["c"], hh["d"], hh["n"], hh["theta"])
    x = L / 2 - s
    nth = int(np.clip(np.ceil(np.pi * hh["d"] / h), 16, 32))
    th = np.linspace(0, 2 * np.pi, nth + 1)
    X = np.repeat(x[:, None], nth + 1, 1)
    Y = r[:, None] * np.cos(th)[None, :]
    Z = r[:, None] * np.sin(th)[None, :]
    V, F = _grid_mesh(X, Y, Z, cpt)
    meshes = [cpt.Mesh(vertices=_to_cpt(V), faces=F)]
    for f in d.fins:
        tk = max(f.thickness * f.chord, 0.004)
        on = (x <= f.pos[0] + 0.25 * f.chord) & (x >= f.pos[0] - 0.75 * f.chord)
        rf = float(r[on].max() if on.any() else np.interp(f.pos[0], x[::-1], r[::-1])) + gap   # no penetration
        if f.orient == "x":
            ang = np.arctan2(f.pos[2], f.pos[1])
        elif f.orient == "v":
            ang = np.pi / 2 if f.pos[2] >= 0 else -np.pi / 2
        else:
            ang = 0.0 if f.pos[1] >= 0 else np.pi
        # box along +y radial (FRD), then rotate about x by ang
        bx = cpt.mesh_parallelepiped(size=(f.chord, f.span, tk),
                                     center=(f.pos[0] - 0.25 * f.chord + 0.5 * f.chord, 0, 0),
                                     resolution=(max(2, int(np.ceil(f.chord / h))), max(2, int(np.ceil(f.span / h))), 1))
        Vb = np.asarray(bx.vertices, float)
        Vb[:, 1] = -Vb[:, 1] + (rf + 0.5 * f.span)                    # to FRD radial position (y)
        Vb[:, 2] = -Vb[:, 2]
        ca, sa = np.cos(ang), np.sin(ang)
        Vr = Vb.copy()
        Vr[:, 1] = ca * Vb[:, 1] - sa * Vb[:, 2]
        Vr[:, 2] = sa * Vb[:, 1] + ca * Vb[:, 2]
        meshes.append(cpt.Mesh(vertices=_to_cpt(Vr), faces=np.asarray(bx.faces)))
    return meshes


def _hull_mesh(h, cpt, nx=36, nz=8):
    xs = np.linspace(-h["L"] / 2, h["L"] / 2, nx)
    Z = np.zeros((nx, nz))
    Yp = np.zeros((nx, nz))
    for i, x in enumerate(xs):
        z, y = wigley_section(h, x, nz)
        Z[i] = z
        Yp[i] = y
    X = np.repeat(xs[:, None], nz, 1)
    out = []
    for sgn, flip in ((1, True), (-1, False)):        # outward normals (checked: mean n.y sign(y) > 0)
        V, F = _grid_mesh(X, sgn * Yp + h["y"], Z, cpt, flip=flip)
        out.append(cpt.Mesh(vertices=_to_cpt(V), faces=F))
    return out


def build_mesh(d, h=None, jitter=0.0):
    """jitter (m): random per-part offset to break exactly coincident panels of touching parts (retry path)."""
    cpt = _cpt()
    if gtype(d) == "rev":
        h = h or d.hull["d"] / 5
        meshes = _torpedo_mesh(d, h, cpt, gap=0.002 + 3 * jitter)
    elif gtype(d) == "parts":
        lo, hi = geom.bounding_box(d.prims)
        h = h or float(np.max(hi - lo)) / 12
        meshes = []
        rng = np.random.default_rng(d.seed)
        for p in d.prims:
            if p.wet:
                ms = _prim_meshes(p, h, cpt)
                if jitter > 0:
                    off = tuple(rng.uniform(-jitter, jitter, 3))
                    ms = [m_.translated(off) for m_ in ms]
                meshes += ms
    else:
        meshes = []
        for hh in d.hull["hulls"]:
            meshes += _hull_mesh(hh, cpt)
    m = cpt.Mesh.join_meshes(*meshes) if len(meshes) > 1 else meshes[0]
    return m


def _fix_orientation(mesh, cpt):
    """Flip all faces if the mesh volume is negative (normals pointing inward)."""
    try:
        if mesh.volume < 0:
            return cpt.Mesh(vertices=mesh.vertices, faces=np.asarray(mesh.faces)[:, ::-1])
    except Exception:
        pass
    return mesh


def solve(d, mesh=None, omega=None):
    cpt = _cpt()
    mesh = mesh if mesh is not None else build_mesh(d)
    surface = gtype(d) == "hull"
    if not surface:
        mesh = _fix_orientation(mesh, cpt)
    cg = mass_props(d.prims)["cg"]
    body = cpt.FloatingBody(mesh=mesh, dofs=cpt.rigid_body_dofs(rotation_center=(cg[0], -cg[1], -cg[2])))
    solver = cpt.BEMSolver()
    A = np.zeros((6, 6))
    for i, dof in enumerate(DOFS):
        if surface:
            w = 0.0 if omega is None else omega
            pb = cpt.RadiationProblem(body=body, free_surface=0.0, water_depth=np.inf, omega=w, radiating_dof=dof,
                                      rho=d.rho)
        else:
            pb = cpt.RadiationProblem(body=body, free_surface=np.inf, water_depth=np.inf, omega=np.inf,
                                      radiating_dof=dof, rho=d.rho)
        r = solver.solve(pb, keep_details=False)
        A[:, i] = [r.added_masses[k] for k in DOFS]
    A = TFLIP @ (0.5 * (A + A.T)) @ TFLIP
    return A, int(mesh.nb_faces)


def added_mass(d, cache=True, omega=None):
    key = d.card_hash("L2" + ("" if omega is None else f"w{omega}"))
    path = CACHE / f"{key}.json"
    if cache and path.exists():
        z = json.loads(path.read_text())
        return np.array(z["A"]), z["meta"]
    t0 = time.time()
    retried = False
    try:
        A, nf = solve(d, omega=omega)
    except Exception as e:                      # coincident panels of touching parts -> NaN Green function
        if gtype(d) not in ("parts", "rev"):
            raise
        retried = True
        A, nf = solve(d, mesh=build_mesh(d, jitter=0.001), omega=omega)
    meta = dict(n_faces=nf, secs=time.time() - t0, peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                family=d.family, name=d.name, seed=d.seed, jitter_retry=retried)
    if cache:
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(A=A.tolist(), meta=meta)))
    return A, meta
