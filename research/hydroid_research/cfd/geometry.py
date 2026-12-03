"""Watertight STL surfaces for the RANS cases (FRD body axes: x forward, y starboard, z down; metres).

    tris, info = suboff()                      # DARPA SUBOFF AFF-1 bare hull (Groves, Huang & Chang 1989)
    tris, info = vehicle("remus100")           # from hydroid_research.gen.named geometry (Myring hull + cruciform fins)
    tris, info = vehicle("roboboat_cat")       # owner catamaran demihulls, double-body (z >= 0 wet, lid above z = 0)
    tris, info = vehicle("bluerov2_heavy")     # open frame: every wet grammar part (porous plates tiled)
    write_stl(path, tris, "body")

``info`` carries the reference length, the moment reference point (design CG, the planar card origin; SUBOFF: 2.013 m
aft of the nose, the DTRC moment centre), the bounding box and the symmetry flag (half domain about z = 0 allowed).
Overlapping closed shells (fins into hull, frame parts) are left un-booleaned: snappyHexMesh only needs the outside.
"""
from __future__ import annotations

import numpy as np

FT = 0.3048


# ----------------------------------------------------------------------------------------------- primitives
def _revolve(x, r, nth=96):
    """Closed surface of revolution about the x axis. x decreasing or increasing, r >= 0; tips (r = 0) are fans."""
    th = np.linspace(0, 2 * np.pi, nth + 1)[:-1]
    ring = lambda i: np.stack([np.full(nth, x[i]), r[i] * np.cos(th), r[i] * np.sin(th)], 1)
    tris = []
    for i in range(len(x) - 1):
        a, b = ring(i), ring(i + 1)
        if r[i] <= 1e-9 and r[i + 1] <= 1e-9:
            continue
        for j in range(nth):
            k = (j + 1) % nth
            if r[i] <= 1e-9:
                tris.append([a[0], b[k], b[j]])
            elif r[i + 1] <= 1e-9:
                tris.append([a[j], a[k], b[0]])
            else:
                tris.append([a[j], a[k], b[k]])
                tris.append([a[j], b[k], b[j]])
    T = np.asarray(tris)
    return _orient_out(T)


def _orient_out(T):
    """Flip all triangles if the enclosed signed volume is negative (outward normals)."""
    vol = np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])).sum() / 6.0
    return T[:, ::-1] if vol < 0 else T


def box(center, dims, R=None):
    c = np.asarray(center, float)
    e = np.asarray(dims, float) / 2
    V = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float) * e
    if R is not None:
        V = V @ np.asarray(R).T
    V = V + c
    F = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4),
         (1, 5, 7), (1, 7, 3)]
    return _orient_out(V[np.array(F)])


def cylinder(center, radius, length, axis=0, n=48):
    th = np.linspace(0, 2 * np.pi, n + 1)[:-1]
    ring = np.stack([np.zeros(n), radius * np.cos(th), radius * np.sin(th)], 1)
    a = ring + [-length / 2, 0, 0]
    b = ring + [length / 2, 0, 0]
    T = []
    ca, cb = np.array([-length / 2, 0, 0]), np.array([length / 2, 0, 0])
    for j in range(n):
        k = (j + 1) % n
        T += [[a[j], a[k], b[k]], [a[j], b[k], b[j]], [ca, a[k], a[j]], [cb, b[j], b[k]]]
    T = np.asarray(T)
    if axis != 0:
        T = _axis_map(T, axis)                           # local x -> global axis
    return _orient_out(T + np.asarray(center, float))


def _axis_map(T, axis):
    if axis == 1:      # local (x, y, z) -> global (z', x', y') with local x along global y
        return np.stack([T[..., 1], T[..., 0], T[..., 2]], -1)
    return np.stack([T[..., 1], T[..., 2], T[..., 0]], -1)


def sphere(center, radius, n=24):
    th = np.linspace(0, np.pi, n + 1)
    x = radius * np.cos(th)
    r = radius * np.sin(th)
    r[0] = r[-1] = 0.0
    return _revolve(x[::-1], r[::-1], nth=2 * n) + np.asarray(center, float)


def write_stl(path, tris, name="body"):
    T = np.asarray(tris, float)
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    a = np.linalg.norm(n, axis=1)
    keep = a > 1e-14
    T, n = T[keep], n[keep] / a[keep, None]
    with open(path, "w") as f:
        f.write(f"solid {name}\n")
        for t, nn in zip(T, n):
            f.write(f" facet normal {nn[0]:.6e} {nn[1]:.6e} {nn[2]:.6e}\n  outer loop\n")
            for v in t:
                f.write(f"   vertex {v[0]:.7e} {v[1]:.7e} {v[2]:.7e}\n")
            f.write("  endloop\n endfacet\n")
        f.write(f"endsolid {name}\n")
    return int(keep.sum())


def bbox(T):
    P = np.asarray(T).reshape(-1, 3)
    return P.min(0), P.max(0)


# ----------------------------------------------------------------------------------------------- SUBOFF
def suboff_radius(x_m):
    """AFF-1 bare-hull radius (m) at x (m) from the nose; Groves, Huang & Chang (1989) DTRC/SHD-1298-01 eqs. in ft."""
    x = np.asarray(x_m, float) / FT
    R = 5.0 / 6.0
    r = np.zeros_like(x)
    f = x < 3.333333
    xf = x[f]
    r[f] = R * np.clip(1.126395101 * xf * (0.3 * xf - 1) ** 4 + 0.442874707 * xf ** 2 * (0.3 * xf - 1) ** 3 + 1.0
                       - (0.3 * xf - 1) ** 4 * (1.2 * xf + 1), 0, None) ** (1 / 2.1)
    m = (x >= 3.333333) & (x < 10.645833)
    r[m] = R
    a = (x >= 10.645833) & (x < 13.979167)
    xi = (13.979167 - x[a]) / 3.333333
    rh, K0, K1 = 0.1175, 10.0, 44.6244
    r[a] = R * np.clip(rh ** 2 + rh * K0 * xi ** 2 + (20 - 20 * rh ** 2 - 4 * rh * K0 - K1 / 3) * xi ** 3
                       + (-45 + 45 * rh ** 2 + 6 * rh * K0 + K1) * xi ** 4
                       + (36 - 36 * rh ** 2 - 4 * rh * K0 - K1) * xi ** 5
                       + (-10 + 10 * rh ** 2 + rh * K0 + K1 / 3) * xi ** 6, 0, None) ** 0.5
    c = (x >= 13.979167) & (x <= 14.291667)
    r[c] = rh * R * np.clip(1 - (3.2 * x[c] - 44.733333) ** 2, 0, None) ** 0.5
    r[x > 14.291667] = 0.0
    return r * FT


def suboff(nx=260, nth=96):
    L = 14.291667 * FT                                   # 4.356 m overall
    t = np.linspace(0, np.pi, nx)
    s = 0.5 * (1 - np.cos(t)) * L
    r = suboff_radius(s)
    r[0] = r[-1] = 0.0
    xref = 2.013                                         # DTRC moment centre, m aft of the nose
    T = _revolve(xref - s, r, nth)
    lo, hi = bbox(T)
    info = dict(name="suboff", bbox=[lo.tolist(), hi.tolist()], L_ref=4.261, L_oa=L, D=2 * suboff_radius(np.array([2.0]))[0], cofr=[0.0, 0.0, 0.0],
                half=True, wetted_area=float(_area(T)), volume=float(_volume(T)))
    return T, info


def _area(T):
    return 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1).sum()


def _volume(T):
    return np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])).sum() / 6.0


# ----------------------------------------------------------------------------------------------- grammar vehicles
def _rotx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def torpedo_from_design(d, nx=200, nth=72):
    from hydroid_research.gen import geom
    hh = d.hull
    L = hh["a"] + hh["b"] + hh["c"]
    t = np.linspace(0, np.pi, nx)
    s = 0.5 * (1 - np.cos(t)) * L
    r = geom.myring_radius(s, hh["a"], hh["b"], hh["c"], hh["d"], hh["n"], hh["theta"])
    r[0] = r[-1] = 0.0
    x = L / 2 - s
    T = [_revolve(x, r, nth)]
    for f in d.fins:
        tk = max(f.thickness * f.chord, 0.004)
        on = (x <= f.pos[0] + 0.25 * f.chord) & (x >= f.pos[0] - 0.75 * f.chord)
        rmin = float(r[on].min() if on.any() else 0.02)
        root = max(rmin - 0.01, 0.0)                     # root buried in the hull (union, no gap)
        span = f.span + (rmin - root)
        if f.orient == "v":
            ang = np.pi / 2 if f.pos[2] >= 0 else -np.pi / 2
        elif f.orient == "x":
            ang = np.arctan2(f.pos[2], f.pos[1])
        else:
            ang = 0.0 if f.pos[1] >= 0 else np.pi
        R = _rotx(ang)
        c = np.array([f.pos[0] - 0.25 * f.chord + 0.5 * f.chord, root + 0.5 * span, 0.0])
        T.append(box(R @ c, (f.chord, span, tk), R))
    return np.concatenate(T)


def cat_hull(h, nx=161, nz=33, lid=0.03):
    """One demihull of the parametric ASV family, wet part z in [0, T] plus a vertical lid z in [-lid, 0] (cut by the
    symmetry plane z = 0 in the double-body domain). Ends and keel have zero breadth: both sides share those edges."""
    xs = 0.5 * h["L"] * np.sin(np.linspace(-np.pi / 2, np.pi / 2, nx))        # clustered at bow/stern
    zs = np.concatenate([np.linspace(-lid, 0, 4)[:-1], h["T"] * (1 - np.cos(np.linspace(0, np.pi / 2, nz))) ])
    Y = np.zeros((nx, len(zs)))
    for i, x in enumerate(xs):
        z = np.clip(zs, 0, None)
        Y[i] = 0.5 * h["B"] * max(1 - abs(2 * x / h["L"]) ** h["p"], 0) * (1 - (z / h["T"]) ** h["q"])
    Y[:, -1] = 0.0
    Y[0, :] = Y[-1, :] = 0.0
    tris = []
    for sg in (1, -1):
        P = np.stack([np.repeat(xs[:, None], len(zs), 1), h["y"] + sg * Y, np.repeat(zs[None, :], nx, 0)], -1)
        for i in range(nx - 1):
            for j in range(len(zs) - 1):
                t1 = [P[i, j], P[i + 1, j], P[i + 1, j + 1]]
                t2 = [P[i, j], P[i + 1, j + 1], P[i, j + 1]]
                tris += [t1[::-1], t2[::-1]] if sg == 1 else [t1, t2]
    # deck at z = -lid: fan between the two sides
    top_p = np.stack([xs, h["y"] + Y[:, 0], np.full(nx, -lid)], 1)
    top_s = np.stack([xs, h["y"] - Y[:, 0], np.full(nx, -lid)], 1)
    for i in range(nx - 1):
        tris.append([top_s[i + 1], top_s[i], top_p[i]])
        tris.append([top_p[i + 1], top_s[i + 1], top_p[i]])
    T = np.asarray(tris)
    keep = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) > 1e-14
    T = T[keep]
    # orientation: per-shell signed volume (one shell per side + deck forms one closed surface)
    return _orient_out(T)


def _prim_tris(p):
    c = np.asarray(p.pos, float)
    if p.kind == "box":
        e = np.asarray(p.dims, float)
        if p.porosity > 0:                               # tiles covering (1 - porosity) of the plate (as gen/bem.py)
            o = np.argsort(e)
            a1, a2 = o[1], o[2]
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
                    out.append(box(cc, dd))
            return out
        return [box(c, e)]
    if p.kind == "sph":
        return [sphere(c, p.dims[0])]
    r, L = p.dims
    return [cylinder(c, r, L, p.axis)]


def vehicle(name):
    from hydroid_research.gen import named
    return from_design(named.design(name), name)


def from_design(d, name):
    """Surface + info of any hydroid_research.gen Design (named vehicle or generator draw, e.g. hydroid_research.cfd.genx)."""
    from hydroid_research.gen import geom
    cg = np.asarray(geom.mass_props(d.prims)["cg"], float)
    if geom.gtype(d) == "rev":
        T = torpedo_from_design(d)
        L = d.hull["a"] + d.hull["b"] + d.hull["c"]
        info = dict(half=True, L_ref=L)
    elif geom.gtype(d) == "hull":
        T = np.concatenate([cat_hull(h) for h in d.hull["hulls"]])
        L = max(h["L"] for h in d.hull["hulls"])
        info = dict(half=True, L_ref=L, double_body=True)
    else:
        T = np.concatenate([t for p in d.prims if p.wet for t in _prim_tris(p)])
        lo, hi = bbox(T)
        L = float(hi[0] - lo[0])
        info = dict(half=False, L_ref=L)
    cofr = cg.copy()
    if info.get("double_body"):
        cofr[2] = 0.0
    if info["half"]:
        cofr[2] = 0.0
    lo, hi = bbox(T)
    info.update(name=name, cofr=cofr.tolist(), cg=cg.tolist(), bbox=[lo.tolist(), hi.tolist()],
                wetted_area=float(_area(T)), rho=float(d.rho))
    return T, info
