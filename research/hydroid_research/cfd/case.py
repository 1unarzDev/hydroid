"""OpenFOAM (v2412, OpenCFD apt package) case writer for steady RANS force cases.

Two case kinds share one mesh (built once per body x mesh level):
  * "drift": simpleFoam, body fixed, uniform free stream U_inf = -(u, v, 0) applied on every outer face through
    freestream BCs (any drift angle without remeshing);
  * "srf": simpleFoam with an MRF zone covering the whole domain, rotating about a z axis through
    o = cofr + (-v/r, u/r) (FRD, z down), so the body moves at (u, v) with yaw rate r relative to water at rest
    (rotating-arm equivalent, combined drift + yaw; absolute-velocity formulation, far field at rest).
Turbulence: k-omega SST with wall functions (target y+ ~ 50 at the nominal speed; layers only when the first layer is
thinner than ~0.6 surface cells). Forces: `forces` function object about the moment reference point (cofr).
Half domain (symmetry plane z = 0) for bodies symmetric about the x-y plane (and the double-body catamaran).
"""
from __future__ import annotations

import json
import math
import os
import shutil

import numpy as np

from . import geometry as G

HDR = """FoamFile
{{
    version     2.0;
    format      ascii;
    class       {cls};
    object      {obj};
}}
"""


def _w(path, cls, obj, body):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(HDR.format(cls=cls, obj=obj) + body)


def domain(info, kind_hint="hull"):
    """Outer box from the body bounding box and L_ref."""
    lo, hi = np.asarray(info["bbox"][0]), np.asarray(info["bbox"][1])
    L = info["L_ref"]
    c = 0.5 * (lo + hi)
    if kind_hint == "frame":
        a = [c[0] - 3.0 * L, c[1] - 3.0 * L, c[2] - 2.5 * L]
        b = [c[0] + 3.0 * L, c[1] + 3.0 * L, c[2] + 2.5 * L]
    else:
        a = [c[0] - 3.5 * L, c[1] - 2.0 * L, c[2] - 2.0 * L]
        b = [c[0] + 2.0 * L, c[1] + 2.0 * L, c[2] + 2.0 * L]
    if info["half"]:
        a[2] = 0.0
        b[2] = max(b[2], hi[2] + 2.0 * L)
    return np.array(a), np.array(b)


def mesh_params(info, level_name, U_nom, nu, kind_hint="hull"):
    """Body-region background spacing L/N (graded to ~L/4 at the outer boundary), refinement levels and layers.
    level_name: coarse | medium | fine (ratio sqrt2 in every direction: N = N0, sqrt2 N0, 2 N0); surface/box levels
    and the first-layer height are the same on all meshes (wall functions)."""
    N0 = info.get("N0", 24.0)
    N = {"coarse": N0, "medium": N0 * 2 ** 0.5, "fine": 2.0 * N0}[level_name]
    L = info["L_ref"]
    dx0 = L / N
    lev = info.get("surf_level", 3)
    h_surf = dx0 / 2 ** lev
    Re = U_nom * L / nu
    cf = 0.075 / (math.log10(Re) - 2) ** 2
    ut = U_nom * math.sqrt(cf / 2)
    y1 = 2 * info.get("yplus", 50.0) * nu / ut              # first-cell height for y+(centre) = target
    layers = 0
    h_med = L / (N0 * 2 ** 0.5) / 2 ** lev               # layer count from the MEDIUM mesh, same on all three
    if y1 < 0.6 * h_med:
        layers = max(2, min(8, int(math.ceil(math.log(0.6 * h_med / y1) / math.log(1.25)))))
    return dict(N=N, dx0=dx0, lev=lev, h_surf=h_surf, y1=y1, layers=layers, Re=Re, ut=ut,
                feat_level=info.get("feat_level", lev + 1), kind_hint=kind_hint, dx_far=L / 3.0)


def _grade_axis(a, b, lo, hi, dx, dx_far):
    """Three-section multi-grading for one axis: [a, lo] expanding outward, [lo, hi] uniform dx, [hi, b]."""
    secs = []
    total = 0
    for (s0, s1, kind) in ((a, lo, "in"), (lo, hi, "mid"), (hi, b, "out")):
        Ls = s1 - s0
        if Ls <= 1e-9:
            continue
        if kind == "mid":
            n = max(1, int(round(Ls / dx)))
            secs.append((Ls, n, 1.0))
        else:
            # geometric cells from dx (body side) towards dx_far; find n with sum ~ Ls
            best = None
            for n in range(1, 400):
                lo_q, hi_q = 1.0, 3.0
                for _ in range(80):
                    q = 0.5 * (lo_q + hi_q)
                    S = dx * n if abs(q - 1) < 1e-12 else dx * (q ** n - 1) / (q - 1)
                    lo_q, hi_q = (q, hi_q) if S < Ls else (lo_q, q)
                if dx * q ** (n - 1) <= dx_far * 1.05 or n > Ls / dx:
                    best = (n, q)
                    break
            n, q = best
            E = q ** (n - 1)
            secs.append((Ls, n, 1.0 / E if kind == "in" else E))
        total += secs[-1][1]
    Ltot = sum(s[0] for s in secs)
    spec = " ".join(f"({s[0] / Ltot:.8f} {s[1]} {s[2]:.8f})" for s in secs)
    return total, f"({spec})"


def write_mesh_case(cdir, tris, info, mp):
    os.makedirs(os.path.join(cdir, "constant", "triSurface"), exist_ok=True)
    G.write_stl(os.path.join(cdir, "constant", "triSurface", "body.stl"), tris, "body")
    a, b = domain(info, mp["kind_hint"])
    lo, hi = np.asarray(info["bbox"][0]), np.asarray(info["bbox"][1])
    L = info["L_ref"]
    pad = np.array([0.6 * L, 0.3 * L, 0.3 * L]) if mp["kind_hint"] != "frame" else np.full(3, 0.6 * L)
    glo = np.maximum(lo - pad * [2.5, 1, 1], a)
    ghi = np.minimum(hi + pad, b)
    if info["half"]:
        glo[2] = a[2]
    n, gr = [], []
    for k in range(3):
        nk, gk = _grade_axis(a[k], b[k], glo[k], ghi[k], mp["dx0"], mp["dx_far"])
        n.append(nk)
        gr.append(gk)
    n = np.array(n)
    half = info["half"]
    zlo_patch = "symZ" if half else "farfield"
    _w(f"{cdir}/system/blockMeshDict", "dictionary", "blockMeshDict", f"""
convertToMeters 1;
vertices
(
    ({a[0]} {a[1]} {a[2]}) ({b[0]} {a[1]} {a[2]}) ({b[0]} {b[1]} {a[2]}) ({a[0]} {b[1]} {a[2]})
    ({a[0]} {a[1]} {b[2]}) ({b[0]} {a[1]} {b[2]}) ({b[0]} {b[1]} {b[2]}) ({a[0]} {b[1]} {b[2]})
);
blocks ( hex (0 1 2 3 4 5 6 7) ({n[0]} {n[1]} {n[2]}) simpleGrading ({gr[0]} {gr[1]} {gr[2]}) );
edges ();
boundary
(
    farfield {{ type patch; faces ( (0 4 7 3) (1 2 6 5) (0 1 5 4) (3 7 6 2) {'' if half else '(0 3 2 1)'} (4 5 6 7) ); }}
    {'symZ { type symmetryPlane; faces ( (0 3 2 1) ); }' if half else ''}
);
""")
    e1 = 0.15 * L
    b1lo, b1hi = lo - e1, hi + e1
    b2lo, b2hi = lo - [1.6 * L, 0.35 * L, 0.35 * L], hi + [0.4 * L, 0.35 * L, 0.35 * L]
    if mp["kind_hint"] == "frame":
        b2lo, b2hi = lo - 0.6 * L, hi + 0.6 * L
    if half:
        b1lo[2] = b2lo[2] = -1.0
    lev = mp["lev"]
    inside = [float(x) for x in (0.5 * (a + b) + [0.0, 0.0, 0.0])]
    inside[0] = float(a[0] + 0.0137 * (b[0] - a[0]))         # a point surely outside the body, off cell faces
    inside[1] = float(a[1] + 0.0141 * (b[1] - a[1]))
    inside[2] = float(b[2] - 0.0143 * (b[2] - a[2]))
    lay = mp["layers"]
    _w(f"{cdir}/system/surfaceFeatureExtractDict", "dictionary", "surfaceFeatureExtractDict", """
body.stl { extractionMethod extractFromSurface; extractFromSurfaceCoeffs { includedAngle 150; } subsetFeatures { nonManifoldEdges no; openEdges yes; } writeObj no; }
""")
    _w(f"{cdir}/system/snappyHexMeshDict", "dictionary", "snappyHexMeshDict", f"""
castellatedMesh true;
snap            true;
addLayers       {'true' if lay else 'false'};
geometry
{{
    body.stl {{ type triSurfaceMesh; name body; }}
    box1 {{ type searchableBox; min ({b1lo[0]} {b1lo[1]} {b1lo[2]}); max ({b1hi[0]} {b1hi[1]} {b1hi[2]}); }}
    box2 {{ type searchableBox; min ({b2lo[0]} {b2lo[1]} {b2lo[2]}); max ({b2hi[0]} {b2hi[1]} {b2hi[2]}); }}
}}
castellatedMeshControls
{{
    maxLocalCells 4000000; maxGlobalCells 20000000; minRefinementCells 10; maxLoadUnbalance 0.10;
    nCellsBetweenLevels 3;
    features ( {{ file "body.eMesh"; level {mp['feat_level']}; }} );
    refinementSurfaces {{ body {{ level ({lev} {lev}); patchInfo {{ type wall; }} }} }}
    resolveFeatureAngle 30;
    refinementRegions
    {{
        box1 {{ mode inside; levels ((1e15 {max(lev - 1, 1)})); }}
        box2 {{ mode inside; levels ((1e15 {max(lev - 2, 0)})); }}
    }}
    locationInMesh ({inside[0]} {inside[1]} {inside[2]});
    allowFreeStandingZoneFaces true;
}}
snapControls
{{
    nSmoothPatch 3; tolerance 2.0; nSolveIter 50; nRelaxIter 5;
    nFeatureSnapIter 10; implicitFeatureSnap false; explicitFeatureSnap true; multiRegionFeatureSnap false;
}}
addLayersControls
{{
    relativeSizes false;
    layers {{ body {{ nSurfaceLayers {lay}; }} }}
    expansionRatio 1.25;
    firstLayerThickness {mp['y1']:.6g};
    minThickness {0.3 * mp['y1']:.6g};
    nGrow 0; featureAngle 130; slipFeatureAngle 30; nRelaxIter 3; nSmoothSurfaceNormals 1; nSmoothNormals 3;
    nSmoothThickness 10; maxFaceThicknessRatio 0.5; maxThicknessToMedialRatio 0.3; minMedialAxisAngle 90;
    nBufferCellsNoExtrude 0; nLayerIter 50;
}}
meshQualityControls
{{
    maxNonOrtho 65; maxBoundarySkewness 20; maxInternalSkewness 4; maxConcave 80; minVol 1e-13;
    minTetQuality 1e-15; minArea -1; minTwist 0.02; minDeterminant 0.001; minFaceWeight 0.05; minVolRatio 0.01;
    minTriangleTwist -1; nSmoothScale 4; errorReduction 0.75;
    relaxed {{ maxNonOrtho 75; }}
}}
mergeTolerance 1e-6;
""")
    _w(f"{cdir}/system/topoSetDict", "dictionary", "topoSetDict", """
actions ( { name all; type cellZoneSet; action new; source boxToCell; box (-1e9 -1e9 -1e9) (1e9 1e9 1e9); } );
""")
    _controldict(cdir, "snappyHexMesh", 1, None, None)
    _w(f"{cdir}/system/fvSchemes", "dictionary", "fvSchemes", "ddtSchemes{default steadyState;} gradSchemes{default Gauss linear;} divSchemes{default none;} laplacianSchemes{default Gauss linear corrected;} interpolationSchemes{default linear;} snGradSchemes{default corrected;}\n")
    _w(f"{cdir}/system/fvSolution", "dictionary", "fvSolution", "\n")
    _w(f"{cdir}/system/decomposeParDict", "dictionary", "decomposeParDict",
       _decomp(int(info.get('nproc', 2))))
    json.dump(dict(info=info, mesh=mp, domain=[a.tolist(), b.tolist()], n_block=n.tolist()),
              open(os.path.join(cdir, "meshinfo.json"), "w"), indent=1, default=float)


def _decomp(n):
    return f"numberOfSubdomains {n}; method scotch;\n"


def _controldict(cdir, app, n_iter, cofr, fo_extra, U="U", rho=1000.0, Lref=1.0, Aref=1.0, write=None):
    fo = ""
    if cofr is not None:
        fo = f"""
functions
{{
    forces
    {{
        type forces; libs ("libforces.so"); writeControl timeStep; writeInterval 1; log false;
        patches (body); rho rhoInf; rhoInf {rho}; CofR ({cofr[0]} {cofr[1]} {cofr[2]}); U {U}; p p;
    }}
    yplus {{ type yPlus; libs ("libfieldFunctionObjects.so"); writeControl writeTime; }}
    {fo_extra or ''}
}}
"""
    _w(f"{cdir}/system/controlDict", "dictionary", "controlDict", f"""
application {app};
startFrom latestTime; startTime 0; stopAt endTime; endTime {n_iter}; deltaT 1;
writeControl timeStep; writeInterval {write or n_iter}; purgeWrite 1; writeFormat binary; writePrecision 8;
writeCompression off; timeFormat general; timePrecision 6; runTimeModifiable false;
{fo}
""")


def write_flow_case(cdir, info, cond, n_iter=2000, nu=1.0e-6, rho=1000.0, I=0.005, visc_ratio=5.0, half=None):
    """cond: dict(kind="drift"|"srf", u, v, r). Mesh must already be in constant/polyMesh."""
    half = info["half"] if half is None else half
    u, v, r = float(cond["u"]), float(cond["v"]), float(cond.get("r", 0.0))
    srf = cond["kind"] == "srf"
    Uname = "U"
    cofr = info["cofr"]
    Uref = max(math.hypot(u, v), abs(r) * info["L_ref"] / 2, 1e-3)
    k = 1.5 * (Uref * I) ** 2
    om = k / (nu * visc_ratio)
    sym = "    symZ { type symmetryPlane; }\n" if half else ""
    if srf:
        # MRF over the whole domain (absolute-velocity formulation): fluid at rest in the far field, the body and the
        # frame rotate about o at r. (SRFSimpleFoam + SRFFreestreamVelocity diverged from iteration 1 in v2412.)
        o = [cofr[0] - v / r, cofr[1] + u / r, 0.0]
        _w(f"{cdir}/constant/MRFProperties", "dictionary", "MRFProperties", f"""
MRF1
{{
    cellZone all;
    active yes;
    nonRotatingPatches (farfield);
    origin ({o[0]!r} {o[1]!r} {o[2]!r});
    axis (0 0 1);
    omega {r!r};
}}
""")
        ubc = "farfield { type inletOutlet; inletValue uniform (0 0 0); value uniform (0 0 0); }"
        pbc = "farfield { type fixedValue; value uniform 0; }"
        Uin = (0.0, 0.0, 0.0)
    else:
        Uin = (-u, -v, 0.0)
        ubc = f"farfield {{ type freestreamVelocity; freestreamValue uniform ({Uin[0]} {Uin[1]} {Uin[2]}); value uniform ({Uin[0]} {Uin[1]} {Uin[2]}); }}"
        pbc = "farfield { type freestreamPressure; freestreamValue uniform 0; value uniform 0; }"
    _w(f"{cdir}/0/{Uname}", "volVectorField", Uname, f"""dimensions [0 1 -1 0 0 0 0];
internalField uniform ({Uin[0]} {Uin[1]} {Uin[2]});
boundaryField
{{
    {ubc}
    body {{ type noSlip; }}
{sym}}}
""")
    _w(f"{cdir}/0/p", "volScalarField", "p", f"""dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField
{{
    {pbc}
    body {{ type zeroGradient; }}
{sym}}}
""")
    for fld, val, wf, dim in (("k", k, "kqRWallFunction", "[0 2 -2 0 0 0 0]"),
                              ("omega", om, "omegaWallFunction", "[0 0 -1 0 0 0 0]"),
                              ("nut", 0.0, cond.get("nut_wf", "nutkWallFunction"), "[0 2 -1 0 0 0 0]")):
        far = "calculated" if fld == "nut" else "inletOutlet"
        farbc = (f"farfield {{ type calculated; value uniform 0; }}" if fld == "nut" else
                 f"farfield {{ type inletOutlet; inletValue uniform {val:.6g}; value uniform {val:.6g}; }}")
        _w(f"{cdir}/0/{fld}", "volScalarField", fld, f"""dimensions {dim};
internalField uniform {val:.6g};
boundaryField
{{
    {farbc}
    body {{ type {wf}; value uniform {max(val, 1e-12):.6g}; }}
{sym}}}
""")
    _w(f"{cdir}/constant/transportProperties", "dictionary", "transportProperties",
       f"transportModel Newtonian; nu {nu:.6g};\n")
    _w(f"{cdir}/constant/turbulenceProperties", "dictionary", "turbulenceProperties",
       "simulationType RAS; RAS { RASModel kOmegaSST; turbulence on; printCoeffs off; }\n")
    _w(f"{cdir}/system/fvSchemes", "dictionary", "fvSchemes", f"""
ddtSchemes {{ default steadyState; }}
gradSchemes {{ default Gauss linear; grad({Uname}) cellLimited Gauss linear 1; grad(k) cellLimited Gauss linear 1; grad(omega) cellLimited Gauss linear 1; }}
divSchemes
{{
    default none;
    div(phi,{Uname}) bounded Gauss linearUpwind grad({Uname});
    div(phi,k) bounded Gauss upwind;
    div(phi,omega) bounded Gauss upwind;
    div((nuEff*dev2(T(grad({Uname}))))) Gauss linear;
}}
laplacianSchemes {{ default Gauss linear limited 0.5; }}
interpolationSchemes {{ default linear; }}
snGradSchemes {{ default limited 0.5; }}
wallDist {{ method meshWave; }}
""")
    _w(f"{cdir}/system/fvSolution", "dictionary", "fvSolution", f"""
solvers
{{
    p {{ solver GAMG; smoother GaussSeidel; tolerance 1e-7; relTol 0.05; nCellsInCoarsestLevel 50; }}
    "({Uname}|k|omega)" {{ solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0.1; nSweeps 1; }}
}}
SIMPLE
{{
    nNonOrthogonalCorrectors 0; consistent yes;
    residualControl {{ p 1e-6; {Uname} 1e-7; "(k|omega)" 1e-7; }}
}}
relaxationFactors {{ fields {{ p 0.5; }} equations {{ {Uname} 0.7; k 0.6; omega 0.6; }} }}
""")
    _w(f"{cdir}/system/decomposeParDict", "dictionary", "decomposeParDict",
       _decomp(int(cond.get('nproc', 2))))
    _controldict(cdir, "simpleFoam", n_iter, cofr, None, U=Uname, rho=rho)
    json.dump(dict(cond=cond, nu=nu, rho=rho, cofr=cofr, half=half, double_body=bool(info.get("double_body")), k=k, omega=om), open(f"{cdir}/flowinfo.json", "w"),
              indent=1)


def copy_mesh(mesh_dir, cdir):
    src = os.path.join(mesh_dir, "constant", "polyMesh")
    dst = os.path.join(cdir, "constant", "polyMesh")
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
