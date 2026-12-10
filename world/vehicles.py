"""World vehicles: CRANE-schema profiles (``crane.underwater.vehicle_profile/v1``) with cited coefficients, plus a
``world`` extension block that the CRANE loader ignores (it reads only the keys it knows).

    veh = load('bluerov2_heavy')      # world/vehicles/bluerov2_heavy.json -> Vehicle
    generate()                        # rebuild every JSON from the builders below (the JSONs are their output)

Every numeric node is ``{"value", "source", "location"}`` and is checked against the profile's ``sources`` (the
CRANE rule: provenance cannot silently drop out). The extension block carries what the CRANE schema cannot
express (to be upstreamed): full inertia tensor, off-diagonal added mass and linear damping, cross-coupled and
speed-dependent damping terms, buoyancy-volume geometry (columns), contact points, a cross-flow strip, wave
resistance, wind areas, per-thruster ESC/motor data, fins, battery.

Vehicles (true plants; deliberately NOT the tool's prior structure: off-diagonal added mass, coupled and
non-polynomial damping, hydrostatics from geometry):
- ``bluerov2_heavy``: von Benzon et al. 2022 (JMSE 10:1898) Table A1 (experimental/CAD/empirical as labelled),
  8 x T200; sway/yaw and heave/pitch quadratic drag through cross-flow strips calibrated to the card.
- ``owner_cat``: a 4-thruster catamaran ASV like the owner's boat: geometry, mass, inertia tensor, thruster layout,
  deadband, delay from the owner corpus (config 10101; descriptive reference files only); hydrodynamics from a
  cited strip/cross-flow + Clarke et al. 1983 + ITTC-1957 estimate (labelled as such, NOT measured).
- ``epsilon_auv``: a 6-thruster positively buoyant hover AUV like Epsilon: mass, displacement, inertia, CB,
  thruster layout, pump envelope, deadband, lag from the owner corpus (config 40101); hydrodynamics from Lamb's
  ellipsoid added mass and a bluff-frame drag build-up (labelled estimates). Pitch is unactuated.
- ``remus_torpedo``: a REMUS-100-like torpedo AUV, Prestero 2001 coefficient set (secondary source,
  [UNVERIFIED] per docs/SOURCES.md), one propeller (T200 class, ASSUMED) and rudder/elevator servos.
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CRANE = Path(os.environ.get('CRANE_ML', Path.home() / 'crane_ml'))
if str(CRANE) not in sys.path:
    sys.path.append(str(CRANE))   # append: ~/crane_ml has its own `bench` package that must not shadow ours
from engine.kernels import marine6_profile as VP          # noqa: E402
from engine.kernels import marine6_ref as REF             # noqa: E402

from .battery import Battery                               # noqa: E402
from .thrusters import ThrusterSpec, scale_for_max         # noqa: E402

HERE = Path(__file__).resolve().parent / 'vehicles'
DOFS = ('u', 'v', 'w', 'p', 'q', 'r')
RHO_POOL = 997.0


# ============================================================================================================
# helpers
# ============================================================================================================
def C(value, source, location, **extra):
    d = {'value': value, 'source': source, 'location': location}
    d.update(extra)
    return d


def _v(node, sources, path):
    return VP._cited(node, sources, path)


def skew(a):
    return REF.skew(a)


def H_of(r):
    """Fossen 2011 eq. 3.?? system transformation H(r) = [[I, S(r)^T], [0, I]]: M_O = H^T M_c H."""
    H = np.eye(6)
    H[:3, 3:] = skew(r).T
    return H


def lamb_ellipsoid(a, b, c, rho):
    """Added mass (6,) of an ellipsoid with semi-axes a (x), b (y), c (z): Lamb 1932 §373 / Imlay 1961.
    m11 = alpha0/(2-alpha0) rho V, ... ; I44 = rho V/5 (b^2-c^2)^2 (g0-b0) / (2(b^2-c^2) + (b^2+c^2)(b0-g0)), cyclic."""
    from scipy.integrate import quad
    V = 4.0 / 3.0 * math.pi * a * b * c

    def I(s2):
        f = lambda lam: 1.0 / ((s2 + lam) * math.sqrt((a * a + lam) * (b * b + lam) * (c * c + lam)))
        return a * b * c * quad(f, 0, np.inf, limit=200)[0]
    al, be, ga = I(a * a), I(b * b), I(c * c)
    m = [al / (2 - al) * rho * V, be / (2 - be) * rho * V, ga / (2 - ga) * rho * V]

    def rot(p2, q2, x, y):          # axis whose transverse semi-axes squared are p2, q2 with integrals x (p), y (q)
        if abs(p2 - q2) < 1e-15:
            return 0.0
        return rho * V / 5.0 * (p2 - q2) ** 2 * (y - x) / (2 * (p2 - q2) + (p2 + q2) * (x - y))
    m += [rot(b * b, c * c, be, ga), rot(c * c, a * a, ga, al), rot(a * a, b * b, al, be)]
    return np.array(m), V


def clarke1983(L, B, T, CB, rho):
    """Clarke, Gedling & Hine 1983 (Trans. RINA 125) linear manoeuvring derivatives of one hull, dimensional
    (SNAME signs): added mass Yvd, Yrd, Nvd, Nrd and speed-proportional Yv, Yr, Nv, Nr (per unit surge speed),
    as reproduced in Fossen 2011 §7.? [verify formula transcription]."""
    k = math.pi * (T / L) ** 2
    q = 0.5 * rho
    Yvd = -k * (1 + 0.16 * CB * B / T - 5.1 * (B / L) ** 2) * q * L ** 3
    Yrd = -k * (0.67 * B / L - 0.0033 * (B / T) ** 2) * q * L ** 4
    Nvd = -k * (1.1 * B / L - 0.041 * B / T) * q * L ** 4
    Nrd = -k * (1 / 12 + 0.017 * CB * B / T - 0.33 * B / L) * q * L ** 5
    Yv = -k * (1 + 0.40 * CB * B / T) * q * L ** 2
    Yr = -k * (-0.5 + 2.2 * B / L - 0.080 * B / T) * q * L ** 3
    Nv = -k * (0.5 + 2.4 * T / L) * q * L ** 3
    Nr = -k * (0.25 + 0.039 * B / T - 0.56 * B / L) * q * L ** 4
    return dict(Yvd=Yvd, Yrd=Yrd, Nvd=Nvd, Nrd=Nrd, Yv=Yv, Yr=Yr, Nv=Nv, Nr=Nr)


def ittc57(U, L, nu=0.893e-6):
    Re = max(U * L / nu, 1e4)
    return 0.075 / (math.log10(Re) - 2.0) ** 2


# ============================================================================================================
# Vehicle (what the plant consumes)
# ============================================================================================================
@dataclass
class Vehicle:
    name: str
    data: dict
    mass: float
    inertia_cg: np.ndarray            # 3x3 about CG, body axes
    r_g: np.ndarray
    r_b: np.ndarray                   # profile CB (used to place the volume columns)
    volume: float                     # displaced volume when fully submerged (or design, ASV), m^3
    added_mass: np.ndarray            # 6x6 positive
    lin_damp: np.ndarray              # 6x6 positive
    quad_damp: np.ndarray             # (6,) positive
    gravity: float
    thrusters: list
    servos: list                      # dicts: name, row_a, coef_a, row_b, coef_b, max_rad, rate, us_per_rad
    columns: np.ndarray               # (E, 5) [cx, cy, cz, dA, H] body, column axis = body z
    columns_scale: bool               # True: columns rescaled to ``volume`` and centred on r_b (submerged craft)
    contact: np.ndarray               # (C, 3) body points
    strips: dict                      # {'lateral': n, 'vertical': n} or {}
    cross_terms: list                 # dicts: row, a, b, type ('ab'|'a|b|'), value, total (bool)
    wave_res: dict | None
    wind: dict | None
    tether_attach: np.ndarray | None
    battery: Battery
    surface: bool                     # ASV (floats at the free surface by design)
    extent: np.ndarray                # (3,) bounding-box size, m
    indep: dict | None = None         # independent-truth tier switch (world/indep.py); None = Fossen tier

    @property
    def n_thr(self):
        return len(self.thrusters)

    @property
    def n_srv(self):
        return len(self.servos)

    def params(self) -> REF.VehicleParams:
        """marine6_ref.VehicleParams (full matrices); buoyancy is 0 here: the plant's columns carry it."""
        M_A = 0.5 * (self.added_mass + self.added_mass.T)
        return REF.VehicleParams(self.mass, self.inertia_cg, self.r_g, self.r_b, 0.0, M_A, self.lin_damp,
                                 self.quad_damp, gravity=self.gravity, name=self.name)

    def copy(self):
        return copy.deepcopy(self)


def _box_columns(center, size, nx, ny, keel=None):
    """Columns tiling a box (body FRD center, size lx, ly, lz). ``keel``: (draft0, exponent) raises the bottom
    towards the ends as T(x) = draft0 (1 - |2x/L|^n) below the waterline for a box whose waterline is at
    center_z + lz/2 - draft0 ... (used for the catamaran hull rocker; see owner_cat)."""
    cx, cy, cz = center
    lx, ly, lz = size
    out = []
    for i in range(nx):
        x = cx - lx / 2 + (i + 0.5) * lx / nx
        for j in range(ny):
            y = cy - ly / 2 + (j + 0.5) * ly / ny
            top, bot = cz - lz / 2, cz + lz / 2
            if keel is not None:
                T0, n, zwl = keel
                xi = abs(2 * (x - cx) / lx)
                bot = zwl + T0 * (1 - xi ** n)
            H = bot - top
            out.append([x, y, 0.5 * (top + bot), lx * ly / (nx * ny), H])
    return out


def _myring_columns(a, b, c, n, theta, d, x_nose, nx, ny):
    """Columns of a Myring hull (Myring 1976; parameters as Prestero 2001 for REMUS), axis along body x,
    nose at body x = x_nose, decreasing x towards the tail."""
    Ltot = a + b + c
    out = []
    for i in range(nx):
        xi = (i + 0.5) * Ltot / nx                     # distance from the nose
        if xi < a:
            r = 0.5 * d * (1 - ((xi - a) / a) ** 2) ** (1.0 / n)
        elif xi < a + b:
            r = 0.5 * d
        else:
            s = xi - a - b
            r = 0.5 * d - (3 * d / (2 * c * c) - math.tan(theta) / c) * s * s + (d / c ** 3 - math.tan(theta) / c ** 2) * s ** 3
        r = max(r, 1e-3)
        for j in range(ny):
            y = -r + (j + 0.5) * 2 * r / ny
            hh = 2 * math.sqrt(max(r * r - y * y, 0.0))
            out.append([x_nose - xi, y, 0.0, (Ltot / nx) * (2 * r / ny), hh])
    return out


# ============================================================================================================
# loader
# ============================================================================================================
def load(name_or_path) -> Vehicle:
    p = Path(name_or_path)
    if not p.suffix:
        p = HERE / f'{name_or_path}.json'
    data = VP.load(p)
    return from_profile(data)


def from_profile(data: dict) -> Vehicle:
    src = data['sources']
    c = lambda path, node: _v(node, src, path)          # noqa: E731
    params = VP.to_params(data)                          # validates the CRANE part (diagonals, citations)
    w = data.get('world', {})
    rb = data['rigidBody']
    I = params.inertia_cg.copy()
    if 'inertiaOffDiagonal' in w:
        o = w['inertiaOffDiagonal']
        Ixy, Ixz, Iyz = (float(c(f'world.inertiaOffDiagonal.{k}', o[k])) for k in ('Ixy', 'Ixz', 'Iyz'))
        I[0, 1] = I[1, 0] = -Ixy                         # products of inertia, tensor = [[Ixx, -Ixy, -Ixz], ...]
        I[0, 2] = I[2, 0] = -Ixz
        I[1, 2] = I[2, 1] = -Iyz
    MA = params.added_mass.copy()
    DL = params.linear_damping.copy()
    for key, M in (('addedMassOffDiagonal', MA), ('linearDampingOffDiagonal', DL)):
        for k, e in enumerate(w.get(key, [])):
            i, j = DOFS.index(e['i']), DOFS.index(e['j'])
            val = float(c(f'world.{key}[{k}]', e))
            M[i, j] = val
            if key == 'addedMassOffDiagonal':
                M[j, i] = val
    if 'hydroCenter' in w:                               # coefficients given about a hydrodynamic centre
        r = np.asarray(c('world.hydroCenter', w['hydroCenter']), float)
        H = H_of(r)
        MA = H.T @ MA @ H
        DL = H.T @ DL @ H
    vol = float(c('world.volumeM3', w['volumeM3']))
    thr = []
    tdef = w.get('thrusterModel', {})
    for k, e in enumerate(w.get('thrusterLayout', {}).get('value', [])):
        spec = dict(tdef.get('value', {}))
        spec.update(e)
        thr.append(ThrusterSpec(**spec))
    if thr:
        c('world.thrusterLayout', w['thrusterLayout'])
        c('world.thrusterModel', tdef)
    servos = []
    if 'servos' in w:
        servos = list(c('world.servos', w['servos']))
    geo = w['volumeGeometry']
    gv = c('world.volumeGeometry', geo)
    cols = []
    for part in gv['parts']:
        if part['kind'] == 'box':
            keel = tuple(part['keel']) if part.get('keel') else None
            cols += _box_columns(part['center'], part['size'], part.get('nx', 4), part.get('ny', 4), keel)
        elif part['kind'] == 'myring':
            cols += _myring_columns(part['a'], part['b'], part['c'], part['n'], part['theta'], part['d'],
                                    part['x_nose'], part.get('nx', 16), part.get('ny', 3))
        elif part['kind'] == 'columns':                  # explicit [cx, cy, cz, dA, H] rows (world/from_labgen.py)
            cols += [list(map(float, c_)) for c_ in part['cols']]
    cols = np.array(cols, float)
    cbox = c('world.contactBox', w['contactBox'])
    ctr, sz = np.asarray(cbox['center'], float), np.asarray(cbox['size'], float)
    corners = np.array([[sx, sy, sz_] for sx in (-.5, .5) for sy in (-.5, .5) for sz_ in (-.5, .5)])
    contact = ctr + corners * sz
    strips = dict(c('world.crossflowStrip', w['crossflowStrip'])) if 'crossflowStrip' in w else {}
    xterms = []
    for k, e in enumerate(w.get('crossTerms', [])):
        xterms.append(dict(row=DOFS.index(e['row']), a=DOFS.index(e['a']), b=DOFS.index(e['b']), type=e['type'],
                           value=float(c(f'world.crossTerms[{k}]', e)), total=bool(e.get('includesAddedMassCoriolis'))))
    wres = dict(c('world.waveResistance', w['waveResistance'])) if 'waveResistance' in w else None
    wind = dict(c('world.windAreas', w['windAreas'])) if 'windAreas' in w else None
    tat = np.asarray(c('world.tetherAttach', w['tetherAttach']), float) if 'tetherAttach' in w else None
    bat = Battery(**c('world.battery', w['battery'])) if 'battery' in w else Battery()
    veh = Vehicle(name=data.get('vehicle', ''), data=data, mass=params.mass, inertia_cg=I, r_g=params.r_g,
                  r_b=params.r_b, volume=vol, added_mass=0.5 * (MA + MA.T), lin_damp=DL,
                  quad_damp=params.quadratic_damping.copy(), gravity=params.gravity, thrusters=thr, servos=servos,
                  columns=cols, columns_scale=bool(gv.get('scaleToVolume', True)), contact=contact, strips=strips,
                  cross_terms=xterms, wave_res=wres, wind=wind, tether_attach=tat, battery=bat,
                  surface=bool(w.get('surfaceVessel', False)), extent=sz)
    if 'independentTruth' in w:                          # world/indep.py switch (generated profiles)
        it = dict(c('world.independentTruth', w['independentTruth']))
        veh.indep = dict(knobs=it.get('knobs', 'all'), overrides=dict(it.get('overrides', {})))
    _resolve_totals(veh)
    return veh


def ca_bilinear(MA, i, a, b):
    """Coefficient of nu_a nu_b (a != b) or nu_a^2 in row i of -C_A(nu) nu (the force marine6 already applies)."""
    def F(nu):
        M = MA
        n1, n2 = nu[:3], nu[3:]
        A = M[:3, :3] @ n1 + M[:3, 3:] @ n2
        Bv = M[3:, :3] @ n1 + M[3:, 3:] @ n2
        return -np.concatenate([np.cross(n2, A), np.cross(n1, A) + np.cross(n2, Bv)])
    ea, eb = np.eye(6)[a], np.eye(6)[b]
    if a == b:
        return F(ea)[i]
    return (F(ea + eb) - F(ea) - F(eb))[i]


def _resolve_totals(veh: Vehicle):
    """Cross terms marked includesAddedMassCoriolis are *total* manoeuvring derivatives (captive-test or
    semi-empirical totals): subtract the part marine6's C_A(nu_r) nu_r already produces, so it is not counted twice."""
    for e in veh.cross_terms:
        if e['total'] and e['type'] == 'ab':
            e['value_total'] = e['value']
            e['value'] = e['value'] - ca_bilinear(veh.added_mass, e['row'], e['a'], e['b'])


# ============================================================================================================
# builders (the JSON files are their output)
# ============================================================================================================
SRC_VB = {
    'citation': "M. von Benzon, F. F. Sorensen, E. Uth, J. Jouffroy, J. Liniger, S. Pedersen, 'An Open-Source "
                "Benchmark Simulator: Control of a BlueROV2 Underwater Robot', J. Mar. Sci. Eng. 10(12):1898, 2022",
    'doi': '10.3390/jmse10121898', 'license': 'CC-BY-4.0 (paper); numeric facts cited'}
SRC_DERIVED = {'citation': 'Derived in this profile from the cited primary values; derivation in "location".',
               'license': 'this repository'}
SRC_ASSUMED = {'citation': 'ASSUMED: no source; value chosen as stated in "location", with a sweep range in '
                           '"sweep". Must be swept and reported (CLAUDE.md).'}
SRC_T200 = {'citation': 'Blue Robotics T200 public performance data 10-20 V (Sept 2019) and BESC30-R3 spec',
            'url': 'https://cad.bluerobotics.com/T200-Public-Performance-Data-10-20V-September-2019.xlsx'}
SRC_WU = {'citation': "C. Wu, '6-DoF Modelling and Control of a Remotely Operated Vehicle', M.Eng. thesis, "
                      "Flinders University, 2018 (geometry Table 4.2 only; its coefficients are NOT measurements)"}
SRC_CORPUS_BOAT = {'citation': 'Owner field corpus, boat: ~/field_corpus_real_evaluation/boat/configs.csv config '
                               '10101 and reference/{physical_context.md, mass_budget.csv, engineering_supplement.md,'
                               ' analysis_limits.md} (descriptive files; local only, never committed). Frames FLU '
                               'converted to FRD (y, z negated).'}
SRC_CORPUS_EPS = {'citation': 'Owner field corpus, Epsilon: ~/field_corpus_real_evaluation/epsilon/configs.csv '
                              'config 40101 and reference/physical_context.md (descriptive; local only). FLU -> FRD.'}
SRC_CLARKE = {'citation': 'D. Clarke, P. Gedling, G. Hine, The application of manoeuvring criteria in hull design '
                          'using linear theory, Trans. RINA 125 (1983) 45-68; formulas as in Fossen 2011 Handbook '
                          '[verify transcription]'}
SRC_ITTC = {'citation': 'ITTC 1957 model-ship correlation line C_F = 0.075/(log10 Re - 2)^2; form factor per '
                        'Molland, Turnock & Hudson 2011 Ship Resistance and Propulsion (catamaran demihull 1+beta k '
                        '~1.3-1.5)'}
SRC_HOERNER = {'citation': 'S. F. Hoerner, Fluid-Dynamic Drag, 1965, ch. 3 (2-D cross-flow and bluff-body C_D)'}
SRC_LAMB = {'citation': 'H. Lamb, Hydrodynamics, 6th ed. 1932, §373 (ellipsoid added mass; as in Imlay 1961 DTMB '
                        'Rep. 1528)'}
SRC_FOSSEN = {'citation': 'T. I. Fossen, Handbook of Marine Craft Hydrodynamics and Motion Control, Wiley 2011'}
SRC_PRESTERO = {'citation': 'T. Prestero, Verification of a six-degree of freedom simulation model for the REMUS '
                            'AUV, MS thesis MIT/WHOI 2001, ch. 4 and App. tables (values via a secondary source; '
                            '[UNVERIFIED] per docs/SOURCES.md until the thesis is read)',
                'url': 'https://hdl.handle.net/1912/3040'}
SRC_MOLLAND = {'citation': 'A. F. Molland, J. F. Wellicome, P. R. Couser, Resistance experiments on a systematic '
                           'series of high speed displacement catamaran forms, Trans. RINA 138 (1996): wave '
                           'resistance hump near Fn 0.4-0.5 (shape only; amplitude ASSUMED)'}
SRC_SOURCES_MD = {'citation': 'hydroid docs/SOURCES.md (lead-curated values with their primary sources)'}


def _hydro_block(src, am, ld, qd):
    """CRANE hydrodynamics block from {dof: (value, source, location)} dicts."""
    return {'addedMass': {k: C(*am[k]) for k in DOFS}, 'linearDamping': {k: C(*ld[k]) for k in DOFS},
            'quadraticDamping': {k: C(*qd[k]) for k in DOFS}}


def _crane_thrusters(fwd, rev, tau, layout, src_fwd, loc_fwd):
    """The CRANE thrusters block (nominal; the plant uses world.thrusterModel)."""
    return {'model': 'world.thrusterModel', 'maxForwardN': C(fwd, src_fwd, loc_fwd),
            'maxReverseN': C(rev, src_fwd, loc_fwd), 'timeConstantS': C(tau, 'crane_derived', 'world.thrusterModel'),
            'layout': C([{'name': e['name'], 'positionM': e['pos'], 'direction': e['dir']} for e in layout],
                        'crane_derived', 'world.thrusterLayout')}


def build_bluerov2_heavy():
    g = 9.82
    m, vol, rho = 13.5, 0.0134, 1000.0
    s = 0.70710678
    lay = [dict(name='T1', pos=[0.156, 0.111, 0.085], dir=[s, -s, 0.0]),
           dict(name='T2', pos=[0.156, -0.111, 0.085], dir=[s, s, 0.0]),
           dict(name='T3', pos=[-0.156, 0.111, 0.085], dir=[-s, -s, 0.0]),
           dict(name='T4', pos=[-0.156, -0.111, 0.085], dir=[-s, s, 0.0]),
           dict(name='T5', pos=[0.12, 0.218, 0.0], dir=[0.0, 0.0, -1.0]),
           dict(name='T6', pos=[0.12, -0.218, 0.0], dir=[0.0, 0.0, -1.0]),
           dict(name='T7', pos=[-0.12, 0.218, 0.0], dir=[0.0, 0.0, -1.0]),
           dict(name='T8', pos=[-0.12, -0.218, 0.0], dir=[0.0, 0.0, -1.0])]
    for k, e in enumerate(lay):                          # alternating propeller handedness (CW/CCW pairs)
        e['q_per_T'] = 0.01 * (1 if k % 2 == 0 else -1)
    T = 'Table A1'
    am = {'u': (6.36, 'vonbenzon2022', f'{T}, X_udot (Eidsvik empirical; paper §4.3: 10-20 % error lin)'),
          'v': (7.12, 'vonbenzon2022', f'{T}, Y_vdot (Eidsvik empirical)'),
          'w': (18.68, 'vonbenzon2022', f'{T}, Z_wdot (Eidsvik empirical)'),
          'p': (0.189, 'vonbenzon2022', f'{T}, K_pdot (Eidsvik empirical; 30-100 % error rot)'),
          'q': (0.135, 'vonbenzon2022', f'{T}, M_qdot (Eidsvik empirical)'),
          'r': (0.222, 'vonbenzon2022', f'{T}, N_rdot (Eidsvik empirical)')}
    ld = {k: (v, 'vonbenzon2022', f'{T}, {n} (Experimental)') for k, v, n in
          (('u', 13.7, 'X_u'), ('v', 0.0, 'Y_v'), ('w', 33.0, 'Z_w'), ('p', 0.0, 'K_p'), ('q', 0.8, 'M_q'), ('r', 0.0, 'N_r'))}
    qd = {k: (v, 'vonbenzon2022', f'{T}, {n} (Experimental)') for k, v, n in
          (('u', 141.0, 'X_u|u|'), ('v', 217.0, 'Y_v|v|'), ('w', 190.0, 'Z_w|w|'), ('p', 1.19, 'K_p|p|'),
           ('q', 0.47, 'M_q|q|'), ('r', 1.5, 'N_r|r|'))}
    tm = dict(kind='T200', db_lo=1475.0, db_hi=1525.0, dead_time=0.1, slew=5.0, tau=0.076, installed=0.64)
    data = {
        'schema': VP.SCHEMA, 'vehicle': 'bluerov2_heavy', 'evidenceLabel': 'UNKNOWN',
        'evidenceNote': 'World truth plant (hydroid world/). BlueROV2 Heavy from von Benzon 2022 Table A1; extension '
                        'block world.* for what the CRANE schema cannot express.',
        'frames': {'world': 'NED', 'body': 'FRD, origin at CO = CG (von Benzon)'},
        'sources': {'vonbenzon2022': SRC_VB, 'wu2018': SRC_WU, 'crane_derived': SRC_DERIVED, 'assumed': SRC_ASSUMED,
                    't200': SRC_T200, 'sources_md': SRC_SOURCES_MD, 'hoerner1965': SRC_HOERNER,
                    'fossen2011': SRC_FOSSEN},
        'rigidBody': {
            'massKg': C(m, 'vonbenzon2022', f'{T}, m (Experimental)'),
            'gravityMps2': C(g, 'vonbenzon2022', f'{T}, g'),
            'weightN': C(round(m * g, 3), 'crane_derived', 'W = m g'),
            'buoyancyN': C(round(rho * g * vol, 3), 'crane_derived', 'B = rho g nabla (von Benzon rho 1000, nabla '
                           '0.0134); the world uses its pool rho and the volume columns instead'),
            'inertiaCgKgM2': {'Ixx': C(0.26, 'vonbenzon2022', f'{T}, Ix (CAD)'),
                              'Iyy': C(0.23, 'vonbenzon2022', f'{T}, Iy (CAD)'),
                              'Izz': C(0.37, 'vonbenzon2022', f'{T}, Iz (CAD)')},
            'rGMeters': C([0.0, 0.0, 0.0], 'vonbenzon2022', f'{T}, r_g (Defined)'),
            'rBMeters': C([0.0, 0.0, -0.01], 'vonbenzon2022', f'{T}, r_b (CAD)')},
        'hydrodynamics': _hydro_block(None, am, ld, qd),
        'thrusters': _crane_thrusters(30.4, 23.8, 0.076, lay, 'crane_derived',
                                      'von Benzon eq. 18 at V=1 (30.4 N), reverse 0.78x (T200 data)'),
        'world': {
            'volumeM3': C(vol, 'vonbenzon2022', f'{T}, nabla (Experimental)'),
            'hydroCenter': C([0.0, 0.0, -0.01], 'assumed', 'added-mass/linear-damping centre at the CB (CAD r_b): '
                             'Fossen 2011 H(r) transform gives the off-diagonal couplings; sweep r_z -0.03..0', sweep=[-0.03, 0.0]),
            'crossflowStrip': C({'lateral': 20, 'vertical': 20}, 'fossen2011', '§6.4.3 cross-flow principle (strip '
                                'integral of -1/2 rho C_D w|w|), calibrated so pure sway/yaw (heave/pitch) reproduce '
                                'the card Y_v|v|, N_r|r| (Z_w|w|, M_q|q|) as lab/truth/f1b.py (a)'),
            'volumeGeometry': C({'scaleToVolume': True, 'parts': [
                {'kind': 'box', 'center': [0.0, 0.0, -0.01], 'size': [0.457, 0.575, 0.254], 'nx': 4, 'ny': 4}]},
                'sources_md', 'Heavy envelope L 0.457 (Blue Robotics), W 0.575, H 0.254 (docs/SOURCES.md / CRANE '
                'generic_rov8 dimensions); columns rescaled to nabla and centred on r_b'),
            'contactBox': C({'center': [0.0, 0.0, 0.0], 'size': [0.457, 0.575, 0.254]}, 'crane_derived', 'envelope'),
            'tetherAttach': C([-0.2, 0.0, -0.05], 'assumed', 'tether penetrator at the rear top (BlueROV2 layout)'),
            'thrusterModel': C(tm, 't200', 'T200 + BESC30 (world.thrusters, fitted to the xlsx); deadband 1500+-25 '
                               'us BESC spec; dead time 0.1 s ASSUMED (sweep 0.05-0.4); installed 0.64 BlueROV2 '
                               'evidence (docs/SOURCES.md, sweep 0.5-1.0); tau 0.076 s von Benzon eq. 19'),
            'thrusterLayout': C(lay, 'wu2018', 'Table 4.2 arms + von Benzon Table A1 directions (as CRANE '
                                'generic_rov8); handedness alternating (ASSUMED), reaction torque 0.01 m per N'),
            'battery': C({'cells': 4, 'capacity_ah': 15.6, 'R0': 0.03, 'R1': 0.015, 'tau1': 30.0, 'hotel_a': 1.5},
                         'assumed', 'Blue Robotics 14.8 V 15.6 Ah pack class (capacity), resistances ASSUMED '
                         '(world.battery SOURCES)'),
        },
    }
    return data


def build_owner_cat():
    """Catamaran ASV like the owner's boat (corpus config 10101). Body origin = base_link; FRD."""
    rho, g = 997.756, 9.80665
    m = 30.0
    L, B, T, s_h = 1.06, 0.16, 0.13, 0.3302
    CB = 0.682
    n_keel = CB / (1 - CB)                           # T(x) = T (1 - |2x/L|^n): volume fraction n/(n+1) = CB
    zwl = 0.30 - T                                   # waterline z (FRD) = keel 0.30 below base_link minus draft
    cg = [0.00419, -0.00073, 0.15603]                # FLU (0.00419, 0.00073, -0.15603) -> FRD
    Ixx, Iyy, Izz = 2.94505, 2.55364, 4.42967
    Ixy, Ixz, Iyz = -0.00293, 0.16833, 0.00233       # FLU products (0.00293, -0.16833, 0.00233) -> FRD (y,z flip)
    vol = m / rho
    # --- Clarke 1983 per demihull, two hulls (interaction ignored)
    cl = clarke1983(L, B, T, CB, rho)
    Yvd, Yrd, Nvd, Nrd = (2 * cl[k] for k in ('Yvd', 'Yrd', 'Nvd', 'Nrd'))
    Ymix = 0.5 * (Yrd + Nvd)                         # M_A must be symmetric (Fossen 2011 §6.3.1): average
    # surge added mass: 5 % of displaced mass per hull (slender body, Fossen 2011 §6.4 / Soding X_udot ~ 0.05 m)
    Xud = -0.05 * rho * vol
    # twin-hull yaw: own N_rdot plus surge added mass at the hull lever
    Nrd_cat = Nrd + Xud * s_h ** 2
    # heave/roll/pitch strip added mass: a33' = rho pi B^2/8 per length (2-D semicircle-equivalent, C = 1 ASSUMED)
    a33p = rho * math.pi * B ** 2 / 8.0 * CB
    Zwd = -2 * a33p * L
    Kpd = Zwd * s_h ** 2
    Mqd = Zwd * L ** 2 / 12.0
    # --- quadratic damping (strip/cross-flow + ITTC build-up), with appendages from mass_budget boxes
    A_side_hull = 2 * CB * L * T                     # both hulls' immersed lateral area
    S_wet = 2 * (2 * CB * L * T + L * B)
    Cv = 1.3 * ittc57(1.0, L)
    Xuu = 0.5 * rho * S_wet * Cv + 4 * 0.5 * rho * 0.00785 * 0.9 + 4 * 0.5 * rho * (0.02 * 0.19) * 1.2
    Yvv = 0.5 * rho * 1.0 * A_side_hull + 4 * 0.5 * rho * 1.0 * 0.011 + 4 * 0.5 * rho * 1.2 * (0.18 * 0.19)
    I3 = 2 * T * (L / 2) ** 4 * (0.25 - 1.0 / (n_keel + 4))      # int T(x)|x|^3 dx, one hull
    Nrr = 2 * 0.5 * rho * 1.0 * I3 + 4 * 0.5 * rho * 0.9 * 0.009 * 0.4344 ** 3 + 4 * 0.5 * rho * 1.2 * 0.0126 * 0.4975 ** 3
    Zww = 0.5 * rho * 1.0 * (2 * L * B)
    Kpp = Zww * s_h ** 3
    Mqq = 0.5 * rho * 1.0 * B * 2 * (2 * (L / 2) ** 4 / 4)
    # --- linear damping: heave/roll/pitch 15 % of critical from the waterplane springs (radiation, ASSUMED zeta)
    Awp = 2 * L * B
    k33 = rho * g * Awp
    IT = 2 * (L * B ** 3 / 12 + L * B * s_h ** 2)
    IL = 2 * B * L ** 3 / 12
    KB = 0.5 * T                                     # centre of buoyancy above the keel (wall-sided approx.)
    KG = 0.30 - cg[2]
    GMT = IT / vol + KB - KG
    GML = IL / vol + KB - KG
    zeta = 0.15
    Zw = 2 * zeta * math.sqrt(k33 * (m - Zwd))
    Kp = 2 * zeta * math.sqrt(rho * g * vol * GMT * (Ixx - Kpd))
    Mq = 2 * zeta * math.sqrt(rho * g * vol * GML * (Iyy - Mqd))
    r4 = lambda x: float(f'{x:.6g}')                       # noqa: E731
    am = {'u': (r4(-Xud), 'crane_derived', 'X_udot = 0.05 rho nabla (slender hull, Fossen 2011 §6.4; ASSUMED 0.05, '
                'sweep 0.02-0.1)'),
          'v': (r4(-Yvd), 'clarke1983', f'2 x Clarke Y_vdot(L={L}, B={B}, T={T}, C_B={CB}); interaction ignored'),
          'w': (r4(-Zwd), 'crane_derived', '2-D strip a33 = rho pi B^2/8 C_B per length x 2 hulls (C = 1 ASSUMED, '
                'sweep 0.6-1.5)'),
          'p': (r4(-Kpd), 'crane_derived', 'heave strip added mass x hull lever^2 (0.3302 m)'),
          'q': (r4(-Mqd), 'crane_derived', 'heave strip added mass x L^2/12'),
          'r': (r4(-Nrd_cat), 'clarke1983', '2 x Clarke N_rdot + surge added mass x hull lever^2')}
    ld = {'u': (2.0, 'assumed', 'low-speed floor (laminar/wave radiation), sweep 0-6'),
          'v': (5.0, 'assumed', 'low-speed floor, sweep 0-15'),
          'w': (r4(Zw), 'crane_derived', f'2 zeta sqrt(k33 (m + a33)), k33 = rho g A_wp, zeta {zeta} ASSUMED (sweep 0.05-0.3)'),
          'p': (r4(Kp), 'crane_derived', f'2 zeta sqrt(rho g nabla GM_T (Ixx + a44)), GM_T {GMT:.3f} m from the '
                'twin-hull waterplane, zeta 0.15 ASSUMED'),
          'q': (r4(Mq), 'crane_derived', f'2 zeta sqrt(rho g nabla GM_L (Iyy + a55)), GM_L {GML:.3f} m, zeta 0.15 ASSUMED'),
          'r': (1.0, 'assumed', 'low-speed floor, sweep 0-5')}
    qd = {'u': (r4(Xuu), 'ittc1957', f'1/2 rho S_wet (1+k) C_F(1 m/s), S_wet {S_wet:.3f}, 1+k 1.3 + 4 T200 pods '
                '(C_D 0.9, 0.00785 m2) + 4 struts (C_D 1.2, 0.0038 m2) (Hoerner 1965); sweep x0.6-1.6'),
          'v': (r4(Yvv), 'hoerner1965', f'cross-flow C_D 1.0 on both hulls ({A_side_hull:.4f} m2) + pods + struts '
                '(C_D 1.2, 0.0342 m2 each); C_D ASSUMED sweep 0.7-1.5'),
          'w': (r4(Zww), 'hoerner1965', 'flat-bottom C_D 1.0 on 2 L B (ASSUMED, sweep 0.7-2)'),
          'p': (r4(Kpp), 'crane_derived', 'Z_w|w| x hull lever^3'),
          'q': (r4(Mqq), 'crane_derived', '1/2 rho C_D B int|x|^3 dx x 2 hulls'),
          'r': (r4(Nrr), 'hoerner1965', 'cross-flow strip int T(x)|x|^3 dx x 2 hulls + pods/struts at their radii')}
    yaws = [2.356194490192345, -2.356194490192345, -0.7853981633974483, 0.7853981633974483]
    pos = [[0.2664, 0.3431, -0.3623], [0.2664, -0.3431, -0.3623], [-0.2663, -0.343, -0.3623], [-0.2663, 0.343, -0.3623]]
    lay = []
    for k, (nm, p_, ps) in enumerate(zip(['FL', 'FR', 'RR', 'RL'], pos, yaws)):
        lay.append(dict(name=nm, pos=[p_[0], -p_[1], -p_[2]], dir=[round(math.cos(ps), 8), round(-math.sin(ps), 8), 0.0],
                        q_per_T=0.01 * (1 if k % 2 == 0 else -1)))
    tm = dict(kind='T200', db_lo=1484.0, db_hi=1516.0, dead_time=0.2, slew=5.0, tau=0.1, installed=0.85)
    # Clarke speed-proportional derivatives (total, include the Munk part): cross terms u*v, u*r
    xt = [{'row': 'v', 'a': 'u', 'b': 'v', 'type': 'ab', 'includesAddedMassCoriolis': True,
           **C(r4(2 * cl['Yv']), 'clarke1983', '2 x Clarke Y_v (per unit u), total derivative')},
          {'row': 'v', 'a': 'u', 'b': 'r', 'type': 'ab', 'includesAddedMassCoriolis': True,
           **C(r4(2 * cl['Yr']), 'clarke1983', '2 x Clarke Y_r (per unit u)')},
          {'row': 'r', 'a': 'u', 'b': 'v', 'type': 'ab', 'includesAddedMassCoriolis': True,
           **C(r4(2 * cl['Nv']), 'clarke1983', '2 x Clarke N_v (per unit u)')},
          {'row': 'r', 'a': 'u', 'b': 'r', 'type': 'ab', 'includesAddedMassCoriolis': True,
           **C(r4(2 * cl['Nr']), 'clarke1983', '2 x Clarke N_r (per unit u)')}]
    data = {
        'schema': VP.SCHEMA, 'vehicle': 'owner_cat', 'evidenceLabel': 'estimated_from_components',
        'evidenceNote': 'World truth plant: a catamaran ASV like the owner boat. Geometry/mass/inertia/layout from the '
                        'owner corpus (descriptive files); ALL hydrodynamic coefficients are a cited strip/cross-flow '
                        '+ Clarke 1983 + ITTC-57 estimate, not measurements. Heave/roll/pitch springs come from the '
                        'volume columns (waterplane), not from coefficients.',
        'frames': {'world': 'NED', 'body': 'FRD, origin at base_link (corpus FLU base_link with y, z negated)'},
        'sources': {'corpus_boat': SRC_CORPUS_BOAT, 'clarke1983': SRC_CLARKE, 'ittc1957': SRC_ITTC,
                    'hoerner1965': SRC_HOERNER, 'fossen2011': SRC_FOSSEN, 'crane_derived': SRC_DERIVED,
                    'assumed': SRC_ASSUMED, 't200': SRC_T200, 'molland1996': SRC_MOLLAND},
        'rigidBody': {
            'massKg': C(m, 'corpus_boat', 'configs.csv 10101 mass_kg (weighed, 0.03 kg)'),
            'gravityMps2': C(g, 'crane_derived', 'standard gravity'),
            'buoyancyN': C(round(m * g, 3), 'crane_derived', 'design floating equilibrium B = W; the world computes '
                           'buoyancy from the hull columns'),
            'inertiaCgKgM2': {'Ixx': C(Ixx, 'corpus_boat', 'configs.csv inertia_xx_kgm2 (component budget)'),
                              'Iyy': C(Iyy, 'corpus_boat', 'configs.csv inertia_yy_kgm2'),
                              'Izz': C(Izz, 'corpus_boat', 'configs.csv inertia_zz_kgm2')},
            'rGMeters': C(cg, 'corpus_boat', 'configs.csv cg_x/y/z_m (FLU) -> FRD'),
            'rBMeters': C([0.0, 0.0, round(zwl + T * 0.5, 4)], 'crane_derived', 'nominal; columns decide')},
        'hydrodynamics': _hydro_block(None, am, ld, qd),
        'thrusters': _crane_thrusters(44.55, 35.25, 0.1, lay, 'corpus_boat', 'physical_context.md forward_n/reverse_n'),
        'world': {
            'surfaceVessel': True,
            'volumeM3': C(round(vol, 7), 'crane_derived', 'design displacement m / rho (corpus 0.0300675 m3)'),
            'inertiaOffDiagonal': {'Ixy': C(Ixy, 'corpus_boat', 'inertia_xy_kgm2 FLU -> FRD sign'),
                                   'Ixz': C(Ixz, 'corpus_boat', 'inertia_xz_kgm2 FLU -> FRD sign'),
                                   'Iyz': C(Iyz, 'corpus_boat', 'inertia_yz_kgm2')},
            'addedMassOffDiagonal': [
                {'i': 'v', 'j': 'r', **C(r4(-Ymix), 'clarke1983', f'-(Y_rdot + N_vdot)/2 x 2 hulls (Clarke gives '
                                         f'{-Yrd:.3f} vs {-Nvd:.3f}; symmetrised)')}],
            'crossTerms': xt,
            'crossflowStrip': C({'lateral': 24}, 'fossen2011', '§6.4.3 cross-flow principle; strip calibrated to the '
                                'card Y_v|v|, N_r|r| (f1b (a)), replaces those two entries'),
            'waveResistance': C({'S': round(S_wet, 4), 'L': L, 'cw': 0.008, 'fn0': 0.48, 'fnw': 0.15}, 'molland1996',
                                'C_W(Fn) = cw exp(-((Fn-fn0)/fnw)^2) on S_wet; hump at Fn 0.45-0.5 (shape), cw 0.008 '
                                'ASSUMED (sweep 0.003-0.015) for a fat demihull (L/nabla^1/3 ~ 4.3)'),
            'volumeGeometry': C({'scaleToVolume': False, 'parts': [
                {'kind': 'box', 'center': [0.0, s_h, 0.2], 'size': [L, B, 0.2], 'nx': 14, 'ny': 2,
                 'keel': [T, round(n_keel, 4), round(zwl, 4)]},
                {'kind': 'box', 'center': [0.0, -s_h, 0.2], 'size': [L, B, 0.2], 'nx': 14, 'ny': 2,
                 'keel': [T, round(n_keel, 4), round(zwl, 4)]}]},
                'corpus_boat', 'mass_budget.csv hull boxes 1.06 x 0.16 x 0.20 at y +-0.3302, z -0.2 (FLU); keel '
                'rocker T(x) = 0.13 (1 - |2x/L|^n), n = C_B/(1-C_B) so the immersed fullness is the corpus 0.682 at '
                'the corpus draft 0.13 m (analysis_limits.md); waterplane stays L x B'),
            'contactBox': C({'center': [0.0, 0.0, 0.2], 'size': [1.06, 0.86, 0.42]}, 'corpus_boat',
                            'hull footprint 1.06 x (2 x 0.3302 + 0.16 + struts) and keel/thruster depth'),
            'windAreas': C({'AF': 0.095, 'AL': 0.171, 'L': L}, 'crane_derived', 'above-water projections of the '
                           'mass_budget boxes (hull freeboard 0.07 m, electronics box, mast, lidar, camera)'),
            'thrusterModel': C(tm, 'corpus_boat', 'configs.csv pwm_db_lo/hi 1484/1516; physical_context '
                               'command_motion_delay_s 0.2, actuator_tau_s 0.1; installed 0.85 ~ corpus forward_n '
                               '44.55 N / T200 bench 52 N at 16 V (sweep 0.5-1.0)'),
            'thrusterLayout': C(lay, 'corpus_boat', 'configs.csv thr_i_x/y/z, thr_i_yaw (FLU) -> FRD; thrust direction '
                                '(cos yaw, sin yaw) FLU for a positive command; handedness ASSUMED alternating'),
            'battery': C({'cells': 4, 'capacity_ah': 20.0, 'R0': 0.02, 'R1': 0.01, 'tau1': 30.0, 'hotel_a': 2.0},
                         'assumed', 'two 2.4 kg packs (mass_budget.csv) as 4S 10 Ah each in parallel (ASSUMED)'),
        },
    }
    return data


def build_epsilon_auv():
    rho, g = 997.0, 9.80665
    m, vol = 7.4885, 0.0080126
    frame = (0.318, 0.242, 0.203)
    cbm = [0.000279, 0.0, -0.022685]                  # CB - CG, FLU (0.000279, 0, 0.022685) -> FRD
    a, b, c = (x / 2 for x in frame)
    am6, Ve = lamb_ellipsoid(a, b, c, rho)
    CD, phi = 1.0, 0.5
    q = 0.5 * rho * CD * phi
    L, W, Hh = 0.54, 0.405, 0.279                      # envelope
    Xuu, Yvv, Zww = q * W * Hh, q * L * Hh, q * L * W
    Kpp = q * L * (W ** 4 + Hh ** 4) / 32
    Mqq = q * W * (L ** 4 + Hh ** 4) / 32
    Nrr = q * Hh * (L ** 4 + W ** 4) / 32
    r4 = lambda x: float(f'{x:.6g}')                   # noqa: E731
    lamb = f'Lamb ellipsoid inscribed in the corpus frame box {frame} m (semi-axes a, b, c), rho {rho}'
    am = {k: (r4(v), 'lamb1932', f'{lamb}, {k} entry') for k, v in zip(DOFS, am6)}
    bu = f'1/2 rho C_D phi A, C_D {CD} (Hoerner 1965 bluff open frame; sweep 0.7-1.4), solid fraction phi {phi} ASSUMED (sweep 0.3-0.8), envelope {L}x{W}x{Hh} m'
    qd = {'u': (r4(Xuu), 'hoerner1965', bu), 'v': (r4(Yvv), 'hoerner1965', bu), 'w': (r4(Zww), 'hoerner1965', bu),
          'p': (r4(Kpp), 'hoerner1965', 'rotating faces: 1/2 rho C_D phi L (W^4 + H^4)/32'),
          'q': (r4(Mqq), 'hoerner1965', '1/2 rho C_D phi W (L^4 + H^4)/32'),
          'r': (r4(Nrr), 'hoerner1965', '1/2 rho C_D phi H (L^4 + W^4)/32')}
    ld = {k: (r4(0.1 * qd[k][0]), 'assumed', 'low-speed floor = quadratic x 0.1 m/s (sweep 0-0.3 m/s)') for k in DOFS}
    flu_pos = [[0.20532, 0.11067, -0.00613], [0.20532, -0.11067, -0.00613], [-0.20436, 0.11067, -0.00613],
               [-0.20436, -0.11067, -0.00613], [0.00048, 0.15925, 0.02616], [0.00048, -0.15925, 0.02616]]
    s = 0.70710678
    flu_dir = [[s, -s, 0], [s, s, 0], [-s, -s, 0], [-s, s, 0], [0, 0, 1], [0, 0, 1]]
    lay = [dict(name=nm, pos=[p_[0], -p_[1], -p_[2]], dir=[d[0], -d[1], -d[2]] if d[2] else [d[0], -d[1], 0.0])
           for nm, p_, d in zip(['FL', 'FR', 'RL', 'RR', 'VL', 'VR'], flu_pos, flu_dir)]
    sc = scale_for_max(5.15, 14.8)
    tm = dict(kind='pump', db_lo=1460.0, db_hi=1540.0, dead_time=0.1, slew=5.0, tau=0.15, installed=1.0,
              thrust_scale=round(sc, 6), rev_ratio=round(4.14 / 5.15, 6), current_scale=0.12, D=0.03, J0=0.6,
              vent_onset_D=1.0)
    data = {
        'schema': VP.SCHEMA, 'vehicle': 'epsilon_auv', 'evidenceLabel': 'estimated_from_components',
        'evidenceNote': 'World truth plant: a six-pump positively buoyant hover AUV like Epsilon. Mass/volume/inertia/'
                        'CB/layout/pump envelope from the owner corpus; hydrodynamics are a Lamb-ellipsoid + bluff-'
                        'frame build-up (labelled estimates), independent of the corpus engineering priors.',
        'frames': {'world': 'NED', 'body': 'FRD, origin at CG (corpus FLU with y, z negated)'},
        'sources': {'corpus_eps': SRC_CORPUS_EPS, 'lamb1932': SRC_LAMB, 'hoerner1965': SRC_HOERNER,
                    'fossen2011': SRC_FOSSEN, 'crane_derived': SRC_DERIVED, 'assumed': SRC_ASSUMED, 't200': SRC_T200},
        'rigidBody': {
            'massKg': C(m, 'corpus_eps', 'configs.csv 40101 mass_kg'),
            'gravityMps2': C(g, 'crane_derived', 'standard gravity'),
            'buoyancyN': C(round(rho * g * vol, 4), 'crane_derived', 'rho g displacement (corpus 0.0080126 m3, '
                           'rho 997): net +4.90 N up (corpus neutral_heave_n -4.904 N)'),
            'inertiaCgKgM2': {'Ixx': C(0.087603, 'corpus_eps', 'physical_context inertia_kgm2[0]'),
                              'Iyy': C(0.132485, 'corpus_eps', 'inertia_kgm2[1]'),
                              'Izz': C(0.1467, 'corpus_eps', 'inertia_kgm2[2]')},
            'rGMeters': C([0.0, 0.0, 0.0], 'corpus_eps', 'origin at CG'),
            'rBMeters': C(cbm, 'corpus_eps', 'cb_minus_cg_flu_m -> FRD (CB 2.27 cm above CG)')},
        'hydrodynamics': _hydro_block(None, am, ld, qd),
        'thrusters': _crane_thrusters(5.15, 4.14, 0.15, lay, 'corpus_eps', 'configs.csv thrust_forward_n/reverse_n'),
        'world': {
            'volumeM3': C(vol, 'corpus_eps', 'configs.csv displacement_m3'),
            'hydroCenter': C(cbm, 'crane_derived', 'added mass/linear damping about the volume centroid (CB); '
                             'Fossen 2011 H(r) transform to the CG origin gives the off-diagonal couplings'),
            'volumeGeometry': C({'scaleToVolume': True, 'parts': [
                {'kind': 'box', 'center': cbm, 'size': list(frame), 'nx': 4, 'ny': 4}]}, 'corpus_eps',
                'frame box 0.318 x 0.242 x 0.203 (physical_context frame_m); columns rescaled to the displacement '
                'and centred on the CB'),
            'contactBox': C({'center': [0.0, 0.0, 0.0], 'size': [L, W, Hh]}, 'corpus_eps', 'envelope_m'),
            'thrusterModel': C(tm, 'corpus_eps', 'pumps: T200 law rescaled to 5.15 N fwd at 14.8 V (ASSUMED pack), '
                               'reverse 4.14 N (corpus engineering envelope); deadband 1460-1540 us, actuator_tau_s '
                               '0.15 (corpus); dead time 0.1 s, current_scale 0.12, D 0.03 m, J0 0.6 ASSUMED'),
            'thrusterLayout': C(lay, 'corpus_eps', 'thruster_xyz_flu_m / thruster_directions_flu -> FRD; pitch '
                                'unactuated (allocation rank 5)'),
            'battery': C({'cells': 4, 'capacity_ah': 5.0, 'R0': 0.04, 'R1': 0.02, 'tau1': 30.0, 'hotel_a': 1.0},
                         'assumed', '4S 5 Ah pack class for a 7.5 kg AUV (ASSUMED)'),
        },
    }
    return data


def build_remus_torpedo():
    m, W, Bn = 30.51, 299.0, 306.0
    g = W / m
    rho = 1025.0                                       # Prestero's seawater; the world uses its pool rho
    vol = Bn / (rho * g)
    P = 'Prestero 2001'
    am = {'u': (0.93, 'prestero2001', f'{P} X_udot = -0.93 kg'), 'v': (35.5, 'prestero2001', f'{P} Y_vdot = -35.5 kg'),
          'w': (35.5, 'prestero2001', f'{P} Z_wdot = -35.5 kg'), 'p': (0.0704, 'prestero2001', f'{P} K_pdot = -0.0704 kg m2'),
          'q': (4.88, 'prestero2001', f'{P} M_qdot = -4.88 kg m2'), 'r': (4.88, 'prestero2001', f'{P} N_rdot = -4.88 kg m2')}
    ld = {k: (0.0, 'prestero2001', f'{P}: no linear damping terms (lift terms are in world.crossTerms)') for k in DOFS}
    qd = {'u': (1.62, 'prestero2001', f'{P} X_u|u| = -1.62 kg/m (conflict -3.87 in docs/SOURCES.md; sweep 1.62-3.87)'),
          'v': (131.0, 'prestero2001', f'{P} Y_v|v| = -131 kg/m'), 'w': (131.0, 'prestero2001', f'{P} Z_w|w| = -131 kg/m'),
          'p': (0.13, 'prestero2001', f'{P} K_p|p| = -0.130 kg m2/rad2 [verify; sweep 0.0013-0.13]'),
          'q': (188.0, 'prestero2001', f'{P} M_q|q| = -188 kg m2/rad2'), 'r': (94.0, 'prestero2001', f'{P} N_r|r| = -94 kg m2/rad2')}
    xt = []

    def X(row, a_, b_, typ, val, loc, total=False):
        xt.append({'row': row, 'a': a_, 'b': b_, 'type': typ, 'includesAddedMassCoriolis': total,
                   **C(val, 'prestero2001', f'{P} {loc}')})
    X('v', 'r', 'r', 'a|b|', 0.632, 'Y_r|r| = 0.632 kg m/rad2')
    X('w', 'q', 'q', 'a|b|', -0.632, 'Z_q|q| = -0.632 kg m/rad2')
    X('q', 'w', 'w', 'a|b|', 3.18, 'M_w|w| = 3.18 kg')
    X('r', 'v', 'v', 'a|b|', -3.18, 'N_v|v| = -3.18 kg')
    X('v', 'u', 'v', 'ab', -28.6, 'Y_uv = -28.6 kg/m (body + fin lift; total)', True)
    X('v', 'u', 'r', 'ab', 5.22, 'Y_ur = 5.22 kg/rad (incl. added mass X_udot; total)', True)
    X('w', 'u', 'w', 'ab', -28.6, 'Z_uw = -28.6 kg/m (total)', True)
    X('w', 'u', 'q', 'ab', -5.22, 'Z_uq = -5.22 kg/rad (total)', True)
    X('q', 'u', 'w', 'ab', 24.0, 'M_uw = 24.0 kg (incl. Munk moment; total)', True)
    X('q', 'u', 'q', 'ab', -2.0, 'M_uq = -2.0 kg m/rad (total)', True)
    X('r', 'u', 'v', 'ab', -24.0, 'N_uv = -24.0 kg (incl. Munk moment; total)', True)
    X('r', 'u', 'r', 'ab', -2.0, 'N_ur = -2.0 kg m/rad (total)', True)
    servos = [dict(name='rudder', row_a=1, coef_a=9.64, row_b=5, coef_b=-6.15, max_rad=0.2374, rate=3.0,
                   rad_per_us=0.2374 / 400.0),
              dict(name='elevator', row_a=2, coef_a=-9.64, row_b=4, coef_b=-6.15, max_rad=0.2374, rate=3.0,
                   rad_per_us=0.2374 / 400.0)]
    lay = [dict(name='prop', pos=[-0.72, 0.0, 0.0], dir=[1.0, 0.0, 0.0], q_per_T=-0.543 / 3.86, vent=True)]
    tm = dict(kind='T200', db_lo=1475.0, db_hi=1525.0, dead_time=0.1, slew=5.0, tau=0.1, installed=0.8, J0=0.78)
    data = {
        'schema': VP.SCHEMA, 'vehicle': 'remus_torpedo', 'evidenceLabel': 'UNKNOWN',
        'evidenceNote': 'World truth plant: REMUS-100-like torpedo, Prestero 2001 coefficients (secondary source, '
                        '[UNVERIFIED]); T200-class propeller and RC servos ASSUMED (a hobby-scale torpedo).',
        'frames': {'world': 'NED', 'body': 'FRD, origin at CB (Prestero)'},
        'sources': {'prestero2001': SRC_PRESTERO, 'crane_derived': SRC_DERIVED, 'assumed': SRC_ASSUMED, 't200': SRC_T200},
        'rigidBody': {
            'massKg': C(m, 'prestero2001', f'{P} m = 30.51 kg'),
            'gravityMps2': C(round(g, 5), 'crane_derived', 'W/m = 299/30.51 (Prestero W, m)'),
            'weightN': C(W, 'prestero2001', f'{P} W = 299 N'),
            'buoyancyN': C(Bn, 'prestero2001', f'{P} B = 306 N (seawater); world: rho_pool g nabla'),
            'inertiaCgKgM2': {'Ixx': C(0.177, 'prestero2001', f'{P} Ixx'), 'Iyy': C(3.45, 'prestero2001', f'{P} Iyy'),
                              'Izz': C(3.45, 'prestero2001', f'{P} Izz')},
            'rGMeters': C([0.0, 0.0, 0.0196], 'prestero2001', f'{P} z_g = 1.96 cm below CB'),
            'rBMeters': C([0.0, 0.0, 0.0], 'prestero2001', f'{P} origin at CB')},
        'hydrodynamics': _hydro_block(None, am, ld, qd),
        'thrusters': _crane_thrusters(40.0, 31.0, 0.1, lay, 'assumed', 'T200-class propeller (ASSUMED)'),
        'world': {
            'volumeM3': C(round(vol, 7), 'crane_derived', 'B / (rho_sea g) = 306 / (1025 x 9.8); the world uses the '
                          'pool density, so in fresh water the vehicle is ~0.6 % less buoyant than in Prestero'),
            'addedMassOffDiagonal': [
                {'i': 'v', 'j': 'r', **C(-1.93, 'prestero2001', f'{P} Y_rdot = N_vdot = 1.93 kg m -> M_A = -1.93')},
                {'i': 'w', 'j': 'q', **C(1.93, 'prestero2001', f'{P} Z_qdot = M_wdot = -1.93 kg m -> M_A = 1.93')}],
            'crossTerms': xt,
            'volumeGeometry': C({'scaleToVolume': True, 'parts': [
                {'kind': 'myring', 'a': 0.191, 'b': 0.654, 'c': 0.541, 'n': 2.0, 'theta': 0.436, 'd': 0.191,
                 'x_nose': 0.611, 'nx': 16, 'ny': 3}]}, 'prestero2001',
                f'{P} Myring hull a 0.191, b 0.654, c 0.541, n 2, theta 0.436 rad, d 0.191, CB 0.611 m aft of the '
                'nose [UNVERIFIED]; columns rescaled to nabla and centred on the CB'),
            'contactBox': C({'center': [-0.08, 0.0, 0.0], 'size': [1.33, 0.191, 0.191]}, 'prestero2001',
                            'length 1.33 m, diameter 0.191 m'),
            'servos': C(servos, 'prestero2001', f'{P} Y_uudr 9.64, N_uudr -6.15, Z_uuds -9.64, M_uuds -6.15 '
                        '(force = coef u|u| delta); max fin angle 13.6 deg [verify]; servo 3 rad/s and 400 us per '
                        'full deflection ASSUMED'),
            'thrusterModel': C(tm, 'assumed', 'T200-class prop (ASSUMED), reaction torque per thrust from Prestero '
                               'K_prop/X_prop = -0.543/3.86 m'),
            'thrusterLayout': C(lay, 'prestero2001', 'propeller at the tail (x = -0.72 m from the CB)'),
            'battery': C({'cells': 4, 'capacity_ah': 10.0, 'R0': 0.03, 'R1': 0.015, 'tau1': 30.0, 'hotel_a': 1.0},
                         'assumed', 'world.battery defaults'),
        },
    }
    return data


BUILDERS = {'bluerov2_heavy': build_bluerov2_heavy, 'owner_cat': build_owner_cat, 'epsilon_auv': build_epsilon_auv,
            'remus_torpedo': build_remus_torpedo}
NAMES = tuple(BUILDERS)


def generate(out=HERE):
    """Write every vehicle JSON from its builder (the JSONs are generated artifacts; edit the builders)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in BUILDERS.items():
        (out / f'{name}.json').write_text(json.dumps(fn(), indent=1) + '\n')
    return [out / f'{n}.json' for n in BUILDERS]
