"""Procedural vehicle configurations for the generality benchmark (bench/generality.py).

    prof = profile(17)                       # family picked from the seed; or profile(17, 'rov_work')
    veh = world.vehicles.from_profile(prof)  # the TRUE plant (hidden from the tool)
    flt = faults(prof)                       # hidden assembly faults (world.faults.Faults), same in every session
    spec = description(prof, pool)           # the team's rough, possibly wrong VehicleSpec (what the tool gets)

Every draw is reproducible from (seed, family) and physically consistent:
- geometry first (hull/frame dimensions per family), then the displacement, then the mass: ASVs float at their
  design waterline (mass = rho x immersed volume of the hull columns), submerged vehicles are 0.3-3 % positively
  buoyant (field practice: trimmed slightly light so a dead vehicle surfaces);
- mass, CG and inertia tensor (with products of inertia) from a lumped component build-up (hull/frame shell,
  electronics, batteries, ballast, thrusters) with the parallel-axis theorem; CB above CG by a drawn BG for
  submerged vehicles; monohulls are ballasted until GM_T >= max(6 % of the beam, 2 cm); CG faults never capsize an ASV;
- added mass from the cited helpers already used by the hand-built vehicles: Lamb's ellipsoid (frames, torpedoes)
  and Clarke et al. 1983 + strip theory (ASV hulls); drag from Hoerner bluff-body / cross-flow build-ups and the
  ITTC-57 line; torpedo lift/Munk terms scaled from Prestero's REMUS set by dimensional similarity;
- thrusters sized so the vehicle reaches a drawn top speed (and its vertical thrusters beat its net buoyancy 4x),
  then snapped to a class: T200 (the world's fitted T200 law), smaller (T100/pump-like) or larger (T500-like)
  curves, with drawn reverse/forward ratio, asymmetric deadband, dead time, ESC ramp, rotor lag, installed factor;
- faults per REALITY.md at world.faults.draw's rates (reversed, misoriented, swapped, dead, derated thrusters, CG and
  buoyancy error); description errors: weighed mass off by a few % (sometimes 15-30 %: payload or battery forgotten),
  CAD inertia off by ~15 %, CG from CAD, one thruster's position mis-described with probability 0.15.

Ranges and their sources: docs/SOURCES.md §"Generated vehicles". The truth structure differs from the tool's card on
purpose (off-diagonal added mass from the hydrodynamic-centre transform, cross-flow strips, Clarke/Prestero speed
terms, hydrostatics from geometry, the world's thruster pipeline): REALITY.md §2, no circular truths.
"""
from __future__ import annotations

import math
import zlib

import numpy as np

from . import faults as WF
from . import thrusters as TH
from .vehicles import (C, DOFS, SRC_CLARKE, SRC_DERIVED, SRC_FOSSEN, SRC_HOERNER, SRC_ITTC, SRC_LAMB,
                       SRC_PRESTERO, SRC_T200, VP, _crane_thrusters, _hydro_block, _myring_columns, clarke1983,
                       ittc57, lamb_ellipsoid)

FAMILIES = ('cat_asv', 'mono_asv', 'rov_small', 'rov_work', 'torpedo_auv', 'hover_auv')
LAYOUTS = {
    'cat_asv': ('x4', 'diff2', 'diff2_tunnel', 'diff3_asym'),
    'mono_asv': ('diff2', 'diff2_tunnel', 'x4', 'single_tunnel2'),
    'rov_small': ('vec6', 'vec8', 'diff3', 'plus5'),
    'rov_work': ('vec5', 'vec8', 'vec7_asym'),
    'torpedo_auv': ('fins', 'twin_vert', 'tunnel4'),
    'hover_auv': ('eps6', 'robosub8', 'girona5', 'plus6'),
}
SUBMERGED = ('rov_small', 'rov_work', 'torpedo_auv', 'hover_auv')
RHO, G = 997.0, 9.80665
T_FULL = float(TH.bench_thrust(1900, 16.0))      # T200 surrogate bench thrust at full forward, 16 V (~51 N)
SRC_GEN = {'citation': 'hydroid world/generate.py procedural draw; every range is listed with its source in '
                       'docs/SOURCES.md "Generated vehicles" (ASSUMED ranges are swept by construction: each draw '
                       'is one point of the sweep)'}
SRC_MYRING = {'citation': 'D. F. Myring, A theoretical study of body drag in subcritical axisymmetric flow, '
                          'Aeronautical Quarterly 27 (1976) 186-194 (hull profile, as Prestero 2001)'}
SOURCES = {'generator': SRC_GEN, 'crane_derived': SRC_DERIVED, 'lamb1932': SRC_LAMB, 'clarke1983': SRC_CLARKE,
           'hoerner1965': SRC_HOERNER, 'ittc1957': SRC_ITTC, 'fossen2011': SRC_FOSSEN, 'prestero2001': SRC_PRESTERO,
           't200': SRC_T200, 'myring1976': SRC_MYRING}
GEN = 'generator'


def _rng(seed, family):
    return np.random.default_rng([int(seed), zlib.crc32(family.encode())])


def _u(g, lo, hi):
    return float(g.uniform(lo, hi))


def _logu(g, lo, hi):
    return float(math.exp(g.uniform(math.log(lo), math.log(hi))))


def r6(x):
    return float(f'{float(x):.6g}')


def family_of(seed):
    """Default family for a seed (round-robin, so any run of 6 consecutive seeds covers every family)."""
    return FAMILIES[int(seed) % len(FAMILIES)]


# ============================================================================================ mass properties
def mass_props(parts):
    """Lumped boxes [(m, centre (3,), size (3,))] -> (mass, CG (3,), inertia about CG (3x3), full tensor)."""
    m = sum(p[0] for p in parts)
    cg = sum(p[0] * np.asarray(p[1], float) for p in parts) / m
    I = np.zeros((3, 3))
    for mi, c, s in parts:
        s = np.asarray(s, float)
        I += np.diag(mi / 12.0 * np.array([s[1] ** 2 + s[2] ** 2, s[0] ** 2 + s[2] ** 2, s[0] ** 2 + s[1] ** 2]))
        r = np.asarray(c, float) - cg
        I += mi * (r @ r * np.eye(3) - np.outer(r, r))
    return m, cg, I


def _inertia_nodes(I, loc):
    rb = {'Ixx': C(r6(I[0, 0]), 'crane_derived', loc), 'Iyy': C(r6(I[1, 1]), 'crane_derived', loc),
          'Izz': C(r6(I[2, 2]), 'crane_derived', loc)}
    # tensor = [[Ixx, -Ixy, -Ixz], ...] (world.vehicles.from_profile)
    off = {'Ixy': C(r6(-I[0, 1]), 'crane_derived', loc), 'Ixz': C(r6(-I[0, 2]), 'crane_derived', loc),
           'Iyz': C(r6(-I[1, 2]), 'crane_derived', loc)}
    return rb, off


# ============================================================================================ thrusters
CLASSES = ('small', 'T200', 'large')


def thruster_class(g, F_need, aux=False):
    """A thruster model (ThrusterSpec fields) whose installed full-forward thrust is about ``F_need`` N.

    T200 class: the world's fitted T200 law (thrust_scale 1, reverse 0.785, BESC deadband 1475-1525). Other classes
    rescale the same motor law (as the Epsilon pump does) with their own reverse ratio, deadband, prop size, lag."""
    installed = _u(g, 0.55, 0.95)
    s = F_need / (installed * T_FULL)
    if 0.6 <= s <= 1.5 and g.random() < 0.7:
        s = 1.0
    s = float(np.clip(s, 0.06, 4.0))
    if s == 1.0:
        cls = 'T200'
        tm = dict(kind='T200', db_lo=1475.0, db_hi=1525.0, thrust_scale=1.0, rev_ratio=None, D=0.076,
                  current_scale=1.0)
    else:
        cls = 'small' if s < 1.0 else 'large'
        half = _u(g, 10.0, 60.0)
        off = _u(g, -8.0, 8.0)
        tm = dict(kind=cls, db_lo=round(1500.0 - half + off, 1), db_hi=round(1500.0 + half + off, 1),
                  thrust_scale=r6(s), rev_ratio=r6(_u(g, 0.55, 0.95)), D=r6(0.076 * math.sqrt(s)),
                  current_scale=r6(s ** 1.25))
    size = math.sqrt(max(s, 0.06))
    tm.update(installed=r6(installed), dead_time=r6(_u(g, 0.05, 0.4)), slew=r6(_logu(g, 2.0, 20.0)),
              tau=r6(_u(g, 0.04, 0.12) * (0.7 + 0.6 * size)),
              J0=r6(_u(g, 0.65, 0.95)), kx=r6(_u(g, 0.1, 0.3)))
    tm['cls'] = cls
    if aux:
        tm['tunnel'] = True
    return tm


def datasheet(tm, volt=16.0):
    """(kf, kr) N at full forward / reverse on the vendor bench at ``volt`` (no installed factor): what a team copies
    from the datasheet of its thruster class."""
    s = tm['thrust_scale']
    kTf = TH.T200['kTf'] * s
    kTr = kTf * tm['rev_ratio'] if tm.get('rev_ratio') is not None else TH.T200['kTr'] * s
    wf = float(TH.rotor_ss(TH.duty_of_pwm(1900.0, tm['db_lo'], tm['db_hi']), volt))
    wr = float(TH.rotor_ss(TH.duty_of_pwm(1100.0, tm['db_lo'], tm['db_hi']), volt))
    return kTf * wf * wf, kTr * wr * wr


def _norm(d):
    d = np.asarray(d, float)
    return (d / np.linalg.norm(d)).round(8).tolist()


def layout_geometry(layout, Lx, Ly, Lz, g, zc=0.0, x_aft=None):
    """Thruster (name, pos, dir, role) for a layout on a body of extent Lx x Ly x Lz (FRD, origin at the
    geometric centre; ``zc`` the z of the horizontal thrusters). Roles: 'h' horizontal main, 'v' vertical,
    't' tunnel/auxiliary."""
    s = math.sqrt(0.5)
    ax, ay = 0.36 * Lx, 0.36 * Ly
    out = []
    jit = lambda: float(g.normal(0, 0.01 * Lx))   # noqa: E731  build tolerance of the frame
    if layout in ('x4', 'vec6', 'vec8', 'vec5', 'vec7_asym', 'eps6', 'robosub8'):
        # four vectored horizontal thrusters at 45 deg (BlueROV2 / owner boat / Epsilon / most RoboSub frames)
        ang = math.radians(_u(g, 30.0, 50.0)) if layout != 'x4' or g.random() < 0.5 else math.radians(45.0)
        c, sn = math.cos(ang), math.sin(ang)
        for nm, sx, sy in (('FL', 1, -1), ('FR', 1, 1), ('RL', -1, -1), ('RR', -1, 1)):
            # front pair thrusts forward-inward, rear pair backward-inward (BlueROV2 convention)
            d = [sx * c, -sx * sy * sn, 0.0]
            out.append((nm, [sx * ax + jit(), sy * ay + jit(), zc], d, 'h'))
        nv = {'x4': 0, 'vec6': 2, 'vec8': 4, 'vec5': 1, 'vec7_asym': 3, 'eps6': 2, 'robosub8': 4}[layout]
        zv = zc - 0.25 * Lz
        if nv == 1:
            out.append(('V', [0.05 * Lx, 0.0, zv], [0, 0, -1.0], 'v'))
        elif nv == 2:
            for nm, sy in (('VL', -1), ('VR', 1)):
                out.append((nm, [0.02 * Lx + jit(), sy * 0.45 * Ly, zv], [0, 0, -1.0], 'v'))
        elif nv == 3:      # asymmetric: two forward, one aft on the centreline (work-class layouts)
            out += [('VFL', [0.3 * Lx, -0.3 * Ly, zv], [0, 0, -1.0], 'v'),
                    ('VFR', [0.3 * Lx, 0.3 * Ly, zv], [0, 0, -1.0], 'v'),
                    ('VA', [-0.38 * Lx, 0.0, zv], [0, 0, -1.0], 'v')]
        elif nv == 4:
            for nm, sx, sy in (('VFL', 1, -1), ('VFR', 1, 1), ('VRL', -1, -1), ('VRR', -1, 1)):
                out.append((nm, [sx * 0.3 * Lx + jit(), sy * 0.45 * Ly, zv], [0, 0, -1.0], 'v'))
    elif layout in ('diff2', 'diff2_tunnel', 'diff3_asym', 'single_tunnel2', 'diff3', 'plus5', 'girona5', 'plus6',
                    'twin_vert'):
        xa = -0.45 * Lx if x_aft is None else x_aft
        if layout == 'single_tunnel2':
            out.append(('M', [xa, 0.0, zc], [1.0, 0, 0], 'h'))
        else:
            for nm, sy in (('AL', -1), ('AR', 1)):
                out.append((nm, [xa + jit(), sy * ay + jit(), zc], [1.0, 0, 0], 'h'))
        if layout in ('diff2_tunnel', 'plus5', 'girona5', 'plus6'):
            out.append(('TB', [0.38 * Lx, 0.0, zc], [0, 1.0, 0], 't'))
        if layout == 'single_tunnel2':
            out += [('TB', [0.38 * Lx, 0.0, zc], [0, 1.0, 0], 't'), ('TS', [-0.3 * Lx, 0.0, zc], [0, 1.0, 0], 't')]
        if layout == 'diff3_asym':       # one lateral thruster off the centreline, partly redundant in yaw
            out.append(('TL', [0.25 * Lx, -0.3 * Ly, zc], _norm([0.2, 1.0, 0]), 't'))
        if layout in ('diff3', 'twin_vert'):
            out.append(('V', [0.0, 0.0, zc - 0.3 * Lz], [0, 0, -1.0], 'v'))
        if layout == 'plus5':
            out += [('VL', [0.0, -0.4 * Ly, zc - 0.3 * Lz], [0, 0, -1.0], 'v'),
                    ('VR', [0.0, 0.4 * Ly, zc - 0.3 * Lz], [0, 0, -1.0], 'v')]
        if layout == 'girona5':
            out += [('VF', [0.32 * Lx, 0.0, zc - 0.3 * Lz], [0, 0, -1.0], 'v'),
                    ('VA', [-0.32 * Lx, 0.0, zc - 0.3 * Lz], [0, 0, -1.0], 'v')]
        if layout == 'plus6':
            out += [('VF', [0.35 * Lx, 0.0, zc - 0.3 * Lz], [0, 0, -1.0], 'v'),
                    ('VL', [-0.3 * Lx, -0.4 * Ly, zc - 0.3 * Lz], [0, 0, -1.0], 'v'),
                    ('VR', [-0.3 * Lx, 0.4 * Ly, zc - 0.3 * Lz], [0, 0, -1.0], 'v')]
    elif layout == 'fins':
        xa = -0.5 * Lx if x_aft is None else x_aft
        out.append(('prop', [xa, 0.0, 0.0], [1.0, 0, 0], 'h'))
    elif layout == 'tunnel4':        # Delphin2-like: aft prop + two lateral and two vertical tunnels
        xa = -0.5 * Lx if x_aft is None else x_aft
        out += [('prop', [xa, 0.0, 0.0], [1.0, 0, 0], 'h'),
                ('TLF', [0.3 * Lx, 0.0, 0.0], [0, 1.0, 0], 't'), ('TLA', [-0.3 * Lx, 0.0, 0.0], [0, 1.0, 0], 't'),
                ('TVF', [0.3 * Lx, 0.0, 0.0], [0, 0, -1.0], 't'), ('TVA', [-0.3 * Lx, 0.0, 0.0], [0, 0, -1.0], 't')]
    else:
        raise ValueError(f'unknown layout {layout}')
    return out


def _size_thrusters(g, geo, F_h, F_v, F_t, wet_n):
    """Per-thruster ThrusterSpec dicts: main horizontal class for F_h (total surge force needed), vertical class
    (beats 4x the net buoyancy and the heave drag), tunnel class for F_t. Handedness alternates (q_per_T 0.01 m per
    T200 class, Carlton 2012 K_Q/K_T)."""
    roles = [r for *_, r in geo]
    hx = sum(abs(d[0]) for (_, _, d, r) in geo if r == 'h') or 1.0
    main = thruster_class(g, F_h / hx)
    nv = roles.count('v')
    vert = thruster_class(g, max(F_v, 4.0 * abs(wet_n)) / max(nv, 1)) if nv else None
    if vert is not None and g.random() < 0.5 and main['cls'] == 'T200':
        vert = dict(main)                          # one thruster model for the whole vehicle (common practice)
    nt = roles.count('t')
    tun = thruster_class(g, F_t, aux=True) if nt else None
    out = []
    for k, (nm, pos, d, r) in enumerate(geo):
        tm = dict({'h': main, 'v': vert, 't': tun}[r])
        cls = tm.pop('cls')
        tm.pop('tunnel', None)
        e = dict(name=nm, pos=[r6(x) for x in pos], dir=_norm(d), q_per_T=r6(0.01 * math.sqrt(tm['thrust_scale'])
                                                                           * (1 if k % 2 == 0 else -1)), **tm)
        e['vent'] = True
        e['_cls'] = cls
        e['_role'] = r
        out.append(e)
    return out


def _battery(g, m_total):
    cap = r6(max(4.0, 0.25 * m_total * _u(g, 0.7, 1.4)))
    return {'cells': 4, 'capacity_ah': cap, 'R0': r6(_u(g, 0.015, 0.05)), 'R1': r6(_u(g, 0.008, 0.025)),
            'tau1': 30.0, 'hotel_a': r6(_u(g, 0.5, 0.05 * m_total + 1.0))}


# ============================================================================================ families
def _asv(g, family, layout, version=2):
    """Catamaran or monohull ASV. Body origin: midship on the design waterline (FRD), so z = 0 floats."""
    cat = family == 'cat_asv'
    L = _logu(g, 0.8, 2.5) if cat else _logu(g, 0.6, 2.5)
    k_m = _u(g, 6.0, 25.0) if cat else _u(g, 8.0, 30.0)         # mass / L^3, kg/m^3 (Heron 11, Otter 7, owner 25)
    m = float(np.clip(k_m * L ** 3, 3.0, 150.0))
    vol = m / RHO
    CB = _u(g, 0.5, 0.7) if cat else _u(g, 0.45, 0.65)
    n_keel = CB / (1 - CB)
    r_tb = _u(g, 0.5, 1.0) if cat else _u(g, 0.3, 0.55)           # draft / beam of a hull
    nh = 2 if cat else 1
    B = math.sqrt(vol / (nh * CB * L * r_tb))                      # hull beam so nh x CB L B T = displacement
    T = r_tb * B
    if not (0.07 <= B / L <= (0.2 if cat else 0.38)):
        raise ValueError('hull beam ratio out of the Clarke 1983 range')
    s_h = L * _u(g, 0.22, 0.35) if cat else 0.0                    # half the hull spacing
    fb = T * _u(g, 0.5, 1.0) + 0.03                                # freeboard
    Bt = 2 * s_h + B if cat else B
    deck_h = _u(g, 0.05, 0.25) * L
    # --- components (FRD, origin midship waterline)
    hz = (T - fb) / 2.0
    f_hull, f_deck, f_bat = _u(g, 0.3, 0.5), _u(g, 0.15, 0.35), _u(g, 0.15, 0.3)
    f_thr = max(0.02, 1.0 - f_hull - f_deck - f_bat)
    parts = []
    ys = (-s_h, s_h) if cat else (0.0,)
    for y in ys:
        parts.append((f_hull * m / nh, [0.0, y, hz], [L, B, T + fb]))
        parts.append((f_bat * m / nh, [_u(g, -0.1, 0.1) * L, y, 0.3 * T], [0.15 * L, 0.6 * B, 0.4 * T]))
    parts.append((f_deck * m, [_u(g, -0.08, 0.08) * L, _u(g, -0.01, 0.01) * Bt, -fb - deck_h / 2],
                  [0.5 * L, 0.6 * Bt, deck_h]))
    parts.append((f_thr * m, [-0.3 * L, 0.0, T], [0.3 * L, Bt, 0.1]))
    m_, cg, I = mass_props(parts)
    # --- hydrostatics check (monohull: ballast down until GM_T >= 4 % of the beam)
    IT = (2 * (L * B ** 3 / 12 + L * B * s_h ** 2)) if cat else L * B ** 3 / 12
    # centroid depth of the rocker hull: int h^2/2 / int h with h = T (1 - xi^n)
    zb = 0.5 * T * (1 - 2 / (n_keel + 1) + 1 / (2 * n_keel + 1)) / (n_keel / (n_keel + 1))
    GM = IT / vol - (zb - cg[2])
    tries = 0
    while GM < max(0.06 * B, 0.02) and tries < 30:
        parts.append((0.03 * m, [0.0, 0.0, 0.9 * T], [0.3 * L, 0.5 * B, 0.1 * T]))
        parts = [(p[0] * (m / (m + 0.03 * m)), p[1], p[2]) for p in parts]
        m_, cg, I = mass_props(parts)
        GM = IT / vol - (zb - cg[2])
        tries += 1
    if GM < max(0.06 * B, 0.02):
        raise ValueError('unstable monohull draw')
    # --- hydrodynamics (as world.vehicles.build_owner_cat, generalised)
    cl = clarke1983(L, B, T, CB, RHO)
    Yvd, Yrd, Nvd, Nrd = (nh * cl[k] for k in ('Yvd', 'Yrd', 'Nvd', 'Nrd'))
    Ymix = 0.5 * (Yrd + Nvd)
    lim = 0.7 * math.sqrt(abs(Yvd * (Nrd + (-0.1 * RHO * vol * s_h ** 2 if cat else 0.0))))
    Ymix = float(np.clip(Ymix, -lim, lim))        # keep M_A positive definite (Clarke's two values disagree)
    k_xu = _u(g, 0.02, 0.1)
    Xud = -k_xu * RHO * vol
    Nrd_t = Nrd + (Xud * s_h ** 2 if cat else 0.0)
    a33p = RHO * math.pi * B ** 2 / 8.0 * CB * _u(g, 0.6, 1.5)
    Zwd = -nh * a33p * L
    Kpd = Zwd * s_h ** 2 if cat else -_u(g, 0.1, 0.3) * I[0, 0]
    Mqd = Zwd * L ** 2 / 12.0
    S_wet = nh * (2 * CB * L * T + L * B)
    ff = _u(g, 1.15, 1.5)
    Cv = ff * ittc57(1.0, L)
    nthr_est = 4
    Xuu = 0.5 * RHO * S_wet * Cv + nthr_est * 0.5 * RHO * 0.9 * 0.0079 * (L / 1.0)
    CDy = _u(g, 0.7, 1.5)
    A_side = nh * CB * L * T
    Yvv = 0.5 * RHO * CDy * A_side * 1.1
    I3 = nh * T * (L / 2) ** 4 * (0.25 - 1.0 / (n_keel + 4)) * 2
    Nrr = 0.5 * RHO * CDy * I3
    CDz = _u(g, 0.7, 2.0)
    Zww = 0.5 * RHO * CDz * (nh * L * B)
    Kpp = Zww * s_h ** 3 if cat else 0.5 * RHO * CDz * L * B ** 4 / 32
    Mqq = 0.5 * RHO * CDz * B * nh * (2 * (L / 2) ** 4 / 4)
    Awp = nh * L * B
    k33 = RHO * G * Awp
    IL = nh * B * L ** 3 / 12
    GML = IL / vol - (zb - cg[2])
    zeta = _u(g, 0.08, 0.25) if cat else _u(g, 0.04, 0.15)
    Zw = 2 * zeta * math.sqrt(k33 * (m - Zwd))
    Kp = 2 * zeta * math.sqrt(RHO * G * vol * max(GM, 1e-3) * (I[0, 0] - Kpd))
    Mq = 2 * zeta * math.sqrt(RHO * G * vol * max(GML, 1e-3) * (I[1, 1] - Mqd))
    lin_u, lin_v, lin_r = _u(g, 0.5, 4.0) * L, _u(g, 1.0, 10.0) * L, _u(g, 0.3, 3.0) * L ** 2
    src_hull = f'{"2 x " if cat else ""}Clarke(L={L:.3f}, B={B:.3f}, T={T:.3f}, CB={CB:.3f})'
    am = {'u': (r6(-Xud), GEN, f'X_udot = {k_xu:.3f} rho nabla (Fossen 2011 §6.4 slender hull 0.02-0.1)'),
          'v': (r6(-Yvd), 'clarke1983', f'{src_hull} Y_vdot'),
          'w': (r6(-Zwd), 'crane_derived', '2-D strip a33 = C rho pi B^2/8 C_B per length, C 0.6-1.5'),
          'p': (r6(-Kpd), 'crane_derived', 'heave strip x hull lever^2' if cat else '0.1-0.3 Ixx (ASSUMED)'),
          'q': (r6(-Mqd), 'crane_derived', 'heave strip x L^2/12'),
          'r': (r6(-Nrd_t), 'clarke1983', f'{src_hull} N_rdot (+ X_udot x lever^2)')}
    ld = {'u': (r6(lin_u), GEN, 'low-speed floor 0.5-4 N s/m per m length'),
          'v': (r6(lin_v), GEN, 'low-speed floor 1-10 N s/m per m'),
          'w': (r6(Zw), 'crane_derived', f'2 zeta sqrt(k33 (m + a33)), zeta {zeta:.3f}'),
          'p': (r6(Kp), 'crane_derived', f'2 zeta sqrt(rho g nabla GM_T (Ixx + a44)), GM_T {GM:.3f} m'),
          'q': (r6(Mq), 'crane_derived', f'2 zeta sqrt(rho g nabla GM_L (Iyy + a55)), GM_L {GML:.3f} m'),
          'r': (r6(lin_r), GEN, 'low-speed floor 0.3-3 N m s per m^2')}
    qd = {'u': (r6(Xuu), 'ittc1957', f'1/2 rho S_wet (1+k) C_F(1 m/s), 1+k {ff:.2f}, + pods'),
          'v': (r6(Yvv), 'hoerner1965', f'cross-flow C_D {CDy:.2f} on the immersed lateral area'),
          'w': (r6(Zww), 'hoerner1965', f'flat-bottom C_D {CDz:.2f}'),
          'p': (r6(Kpp), 'crane_derived', 'Z_w|w| strip x lever^3'),
          'q': (r6(Mqq), 'crane_derived', '1/2 rho C_D B int |x|^3 dx'),
          'r': (r6(Nrr), 'hoerner1965', 'cross-flow strip int T(x)|x|^3 dx')}
    xt = []
    for row, a_, b_, key in (('v', 'u', 'v', 'Yv'), ('v', 'u', 'r', 'Yr'), ('r', 'u', 'v', 'Nv'), ('r', 'u', 'r', 'Nr')):
        xt.append({'row': row, 'a': a_, 'b': b_, 'type': 'ab', 'includesAddedMassCoriolis': True,
                   **C(r6(nh * cl[key]), 'clarke1983', f'{src_hull} {key} per unit u (total derivative)')})
    U_top = _u(g, 1.0, 2.0)
    F_h = Xuu * U_top ** 2 + lin_u * U_top
    F_t = Yvv * 0.3 ** 2 + lin_v * 0.3 + 2.0
    zc = T + 0.05 * L                                              # thrusters below the hull bottom
    geo = layout_geometry(layout, L, Bt, T + fb, g, zc=zc, x_aft=-0.45 * L)
    thr = _size_thrusters(g, geo, F_h, 0.0, F_t, 0.0)
    for e in thr:
        e['vent_onset_D'] = 1.0
    parts_geo = []
    for y in ys:
        parts_geo.append({'kind': 'box', 'center': [0.0, r6(y), r6(hz)], 'size': [r6(L), r6(B), r6(T + fb)],
                          'nx': 14, 'ny': 2 if cat else 4, 'keel': [r6(T), r6(n_keel), 0.0]})
    hull = dict(L=L, B=B, T=T, CB=CB, s_h=s_h, fb=fb, Bt=Bt, deck_h=deck_h, U_top=U_top, GM_T=GM, GM_L=GML)
    world = {
        'surfaceVessel': True,
        'volumeM3': C(r6(vol), 'crane_derived', 'design displacement m / rho = immersed hull columns at z = 0'),
        'addedMassOffDiagonal': [{'i': 'v', 'j': 'r', **C(r6(-Ymix), 'clarke1983', '-(Y_rdot + N_vdot)/2 symmetrised')}],
        'crossTerms': xt,
        'volumeGeometry': C({'scaleToVolume': False, 'parts': parts_geo}, GEN,
                            f'box hull(s) with keel rocker T(x) = T (1 - |2x/L|^n), n = C_B/(1 - C_B)'),
        'contactBox': C({'center': [0.0, 0.0, r6((zc + 0.05 - fb - deck_h) / 2)],
                         'size': [r6(L), r6(Bt), r6(zc + 0.05 + fb + deck_h)]}, GEN, 'hull envelope'),
        'windAreas': C({'AF': r6(Bt * (fb + 0.5 * deck_h)), 'AL': r6(L * (fb + 0.5 * deck_h)), 'L': r6(L)}, GEN,
                       'freeboard + half the deck structure'),
    }
    if g.random() < 0.6:
        world['crossflowStrip'] = C({'lateral': 24}, 'fossen2011', '§6.4.3 cross-flow strip calibrated to Y_v|v|, '
                                    'N_r|r| (replaces them)')
    return dict(m=m, cg=cg, I=I, vol=vol, rb=[0.0, 0.0, r6(zb)], am=am, ld=ld, qd=qd, thr=thr, world=world,
                extent=[L, Bt, T + fb], dims=hull, wet_n=0.0)


def _frame(g, family, layout, version=2):
    """Open-frame ROV or box/hover AUV. Body origin at the frame's geometric centre (FRD)."""
    if family == 'rov_small':
        Lx = _logu(g, 0.35, 0.75)
        Ly, Lz = Lx * _u(g, 0.65, 1.3), Lx * _u(g, 0.45, 0.7)
        fill = _u(g, 0.2, 0.45)
    elif family == 'rov_work':
        Lx = _logu(g, 0.8, 1.6)
        Ly, Lz = Lx * _u(g, 0.55, 0.8), Lx * _u(g, 0.45, 0.65)
        fill = _u(g, 0.12, 0.3)
    else:  # hover_auv
        Lx = _logu(g, 0.4, 1.5)
        Ly, Lz = Lx * _u(g, 0.5, 0.85), Lx * _u(g, 0.4, 0.7)
        fill = _u(g, 0.25, 0.5)
    box = Lx * Ly * Lz
    vol = fill * box
    nb = _u(g, 0.003, 0.03)                                       # net buoyancy fraction (positive = light)
    m = RHO * vol / (1 + nb)
    if m > 150.0:                                                 # cap the mass by shrinking the fill
        vol *= 150.0 / m
        m = 150.0
    if m < 3.0:
        vol *= 3.0 / m
        m = 3.0
    parts = [(0.3 * m, [0, 0, 0], [Lx, Ly, Lz]),                   # frame/shell
             (0.2 * m, [_u(g, -0.05, 0.05) * Lx, 0.0, -0.15 * Lz], [0.6 * Lx, 0.3 * Ly, 0.3 * Lz]),   # electronics
             (0.25 * m, [_u(g, -0.1, 0.1) * Lx, _u(g, -0.03, 0.03) * Ly, 0.25 * Lz], [0.4 * Lx, 0.4 * Ly, 0.2 * Lz]),
             (0.15 * m, [0.0, 0.0, 0.0], [0.9 * Lx, 0.9 * Ly, 0.4 * Lz]),                            # thrusters
             (0.1 * m, [_u(g, -0.1, 0.1) * Lx, _u(g, -0.05, 0.05) * Ly, 0.45 * Lz], [0.3 * Lx, 0.3 * Ly, 0.1 * Lz])]
    m_, cg, I = mass_props(parts)
    BG = _u(g, 0.005, 0.06) * (Lz / 0.3) ** 0.5
    trim = np.clip(g.normal(0, 0.05, 2), -0.1, 0.1) * BG              # static trim within ~6 deg (team ballasts)
    rb = cg + np.array([trim[0], trim[1], -BG])
    a_, b_, c_ = Lx / 2, Ly / 2, Lz / 2
    am6, _ = lamb_ellipsoid(a_, b_, c_, RHO)
    k_am = _u(g, 0.7, 1.6)
    am6 = am6 * k_am
    CD, phi = _u(g, 0.8, 1.4), (_u(g, 0.4, 0.8) if family != 'hover_auv' else _u(g, 0.6, 0.9))
    q = 0.5 * RHO * CD * phi
    Xuu, Yvv, Zww = q * Ly * Lz, q * Lx * Lz, q * Lx * Ly
    Kpp = q * Lx * (Ly ** 4 + Lz ** 4) / 32
    Mqq = q * Ly * (Lx ** 4 + Lz ** 4) / 32
    Nrr = q * Lz * (Lx ** 4 + Ly ** 4) / 32
    vlin = _u(g, 0.05, 0.25)
    lamb = f'Lamb ellipsoid inscribed in the frame {Lx:.3f} x {Ly:.3f} x {Lz:.3f} m x {k_am:.2f} (open-frame spread)'
    am = {k: (r6(v), 'lamb1932', f'{lamb}, {k}') for k, v in zip(DOFS, am6)}
    bu = f'1/2 rho C_D phi A, C_D {CD:.2f}, solid fraction {phi:.2f}'
    qd = {'u': (r6(Xuu), 'hoerner1965', bu), 'v': (r6(Yvv), 'hoerner1965', bu), 'w': (r6(Zww), 'hoerner1965', bu),
          'p': (r6(Kpp), 'hoerner1965', 'rotating faces'), 'q': (r6(Mqq), 'hoerner1965', 'rotating faces'),
          'r': (r6(Nrr), 'hoerner1965', 'rotating faces')}
    ld = {k: (r6(vlin * qd[k][0]), GEN, f'low-speed floor = quadratic x {vlin:.3f} m/s') for k in DOFS}
    U_top = _u(g, 0.6, 1.5)
    F_h = Xuu * U_top ** 2 + ld['u'][0] * U_top
    F_v = Zww * 0.5 ** 2 + ld['w'][0] * 0.5
    F_t = Yvv * 0.5 ** 2
    wet_n = -nb * m * G                                           # W - B (negative: light)
    geo = layout_geometry(layout, Lx, Ly, Lz, g, zc=0.1 * Lz)
    thr = _size_thrusters(g, geo, F_h, F_v, F_t, wet_n)
    world = {
        'volumeM3': C(r6(vol), 'crane_derived', f'fill {fill:.3f} of the frame box'),
        'hydroCenter': C([r6(x) for x in rb], 'crane_derived', 'added mass / linear damping about the CB (Fossen '
                         '2011 H(r) transform gives the couplings)'),
        'volumeGeometry': C({'scaleToVolume': True, 'parts': [
            {'kind': 'box', 'center': [r6(x) for x in rb], 'size': [r6(Lx), r6(Ly), r6(Lz)], 'nx': 4, 'ny': 4}]},
            GEN, 'frame box; columns rescaled to the displacement and centred on the CB'),
        'contactBox': C({'center': [0.0, 0.0, 0.0], 'size': [r6(Lx), r6(Ly), r6(Lz)]}, GEN, 'frame envelope'),
    }
    if g.random() < 0.5:
        world['crossflowStrip'] = C({'lateral': 20, 'vertical': 20}, 'fossen2011', '§6.4.3 cross-flow strips '
                                    'calibrated to the card Y_v|v|, N_r|r|, Z_w|w|, M_q|q| (replace them)')
    if family != 'hover_auv':
        world['tetherAttach'] = C([r6(-0.45 * Lx), 0.0, r6(-0.4 * Lz)], GEN, 'tether penetrator rear top')
    k_rot = 1.0
    if version >= 2:
        # v2: rotational drag calibrated to the BlueROV2 measurements. The rotating-face build-up above gives
        # K_p|p| 0.40, M_q|q| 0.21, N_r|r| 0.30 for the BlueROV2 Heavy frame against von Benzon 2022 Table A1
        # 1.19, 0.47, 1.5 (x3.0, x2.2, x5.0: thrusters, foam blocks and electronics tube add rotating area);
        # generator v1 (no factor) made small frames spin 1.5-2x faster than the hand-built BlueROV2 (generality
        # benchmark 12-06). Drawn per vehicle in the measured spread.
        k_rot = _u(g, 2.0, 5.0)
        for kk in ('p', 'q', 'r'):
            v, src, loc = qd[kk]
            qd[kk] = (r6(v * k_rot), 'crane_derived', f'{loc} x {k_rot:.2f} (von Benzon 2022 Table A1 calibration)')
            v, src, loc = ld[kk]
            ld[kk] = (r6(v * k_rot), src, f'{loc} x {k_rot:.2f}')
    return dict(m=m, cg=cg, I=I, vol=vol, rb=[r6(x) for x in rb], am=am, ld=ld, qd=qd, thr=thr, world=world,
                extent=[Lx, Ly, Lz], dims=dict(Lx=Lx, Ly=Ly, Lz=Lz, fill=fill, nb=nb, BG=BG, U_top=U_top,
                                               k_rot=k_rot), wet_n=wet_n)


REMUS = dict(L=1.33, D=0.191)


def _torpedo(g, family, layout, version=2):
    """Torpedo AUV: Myring hull, Lamb prolate-spheroid added mass, cross-flow drag, Prestero's REMUS lift/Munk
    terms scaled by dimensional similarity; fins (rudder + elevator) or thrusters for steering. Body origin at the
    CB (as Prestero)."""
    L = _logu(g, 0.6, 2.0)
    D = L / _u(g, 6.0, 11.0)
    an, ct = _u(g, 0.12, 0.2) * L, _u(g, 0.3, 0.45) * L
    bm = L - an - ct
    ntheta = _u(g, 0.35, 0.5)
    x_nose = _u(g, 0.42, 0.5) * L
    cols = _myring_columns(an, bm, ct, 2.0, ntheta, D, x_nose, 16, 3)
    vol = float(sum(c[3] * c[4] for c in cols))
    nb = _u(g, 0.002, 0.02)
    m = RHO * vol / (1 + nb)
    if not 3.0 <= m <= 150.0:
        raise ValueError('torpedo mass out of range')
    BG = _u(g, 0.005, 0.03)
    xg = float(np.clip(g.normal(0, 0.04), -0.08, 0.08)) * BG        # trimmed to within ~5 deg pitch
    cg = np.array([xg, 0.0, BG])
    # inertia: a solid cylinder of the hull's mean radius, ballast shifted down by BG (Prestero Ixx 0.177 for REMUS)
    rr = 0.5 * D * _u(g, 0.7, 0.9)
    I = np.diag([0.5 * m * rr ** 2 * _u(g, 0.8, 1.3), m * (3 * rr ** 2 + L ** 2) / 12 * _u(g, 0.6, 0.9), 0.0])
    I[2, 2] = I[1, 1]
    s_l, s_d = L / REMUS['L'], D / REMUS['D']
    am6, _ = lamb_ellipsoid(L / 2, D / 2, D / 2, RHO)
    am6[3] = max(am6[3], 0.0704 * s_l * s_d ** 4)                 # roll added mass from the fins (REMUS K_pdot scaled)
    am = {k: (r6(v), 'lamb1932', f'Lamb prolate spheroid a {L / 2:.3f}, b = c {D / 2:.3f}') for k, v in zip(DOFS, am6)}
    CDa = _u(g, 0.15, 0.4)
    CDc = _u(g, 0.9, 1.3)
    Xuu = 0.5 * RHO * CDa * math.pi * D ** 2 / 4
    Yvv = 0.5 * RHO * CDc * D * L * 0.85
    Nrr = 0.5 * RHO * CDc * D * 2 * (L / 2) ** 4 / 4
    Kpp = 0.13 * s_l * s_d ** 4
    qd = {'u': (r6(Xuu), 'hoerner1965', f'axial C_D {CDa:.2f} on the frontal area (streamlined body + appendages)'),
          'v': (r6(Yvv), 'hoerner1965', f'cross-flow C_Dc {CDc:.2f} on 0.85 L D'),
          'w': (r6(Yvv), 'hoerner1965', 'as sway (axisymmetric)'),
          'p': (r6(Kpp), 'prestero2001', 'REMUS K_p|p| 0.13 scaled by L D^4'),
          'q': (r6(Nrr), 'hoerner1965', 'cross-flow strip int |x|^3 dx'),
          'r': (r6(Nrr), 'hoerner1965', 'cross-flow strip int |x|^3 dx')}
    vlin = _u(g, 0.0, 0.1)
    ld = {k: (r6(vlin * qd[k][0]), GEN, f'low-speed floor = quadratic x {vlin:.3f} m/s (Prestero: none)')
          for k in DOFS}
    k_lift = _u(g, 0.7, 1.3)
    sY = s_l * s_d * k_lift                                       # force per (u v): rho x area ~ L D
    sN = s_l ** 2 * s_d * k_lift                                  # moment per (u v), force per (u r)
    sNr = s_l ** 3 * s_d * k_lift
    xt = []

    def X(row, a_, b_, typ, val, loc, total=False):
        xt.append({'row': row, 'a': a_, 'b': b_, 'type': typ, 'includesAddedMassCoriolis': total,
                   **C(r6(val), 'prestero2001', f'REMUS {loc} x similarity scale (k_lift {k_lift:.2f})')})
    X('v', 'u', 'v', 'ab', -28.6 * sY, 'Y_uv -28.6', True)
    X('v', 'u', 'r', 'ab', 5.22 * sN, 'Y_ur 5.22', True)
    X('w', 'u', 'w', 'ab', -28.6 * sY, 'Z_uw -28.6', True)
    X('w', 'u', 'q', 'ab', -5.22 * sN, 'Z_uq -5.22', True)
    X('q', 'u', 'w', 'ab', 24.0 * sN, 'M_uw 24.0', True)
    X('q', 'u', 'q', 'ab', -2.0 * sNr, 'M_uq -2.0', True)
    X('r', 'u', 'v', 'ab', -24.0 * sN, 'N_uv -24.0', True)
    X('r', 'u', 'r', 'ab', -2.0 * sNr, 'N_ur -2.0', True)
    U_top = _u(g, 1.0, 2.0)
    F_h = Xuu * U_top ** 2
    F_t = Yvv * 0.25 ** 2 + 1.0
    x_aft = x_nose - L
    geo = layout_geometry(layout, L, D, D, g, zc=0.0, x_aft=x_aft + 0.02)
    if layout == 'twin_vert':                                      # side pods aft (Sparus II-like) + a mid vertical
        geo = [(nm, [p[0], (0.5 * D + 0.06) * np.sign(p[1]) if r == 'h' else p[1], p[2]], d, r)
               for (nm, p, d, r) in geo]
    thr = _size_thrusters(g, geo, F_h, Yvv * 0.3 ** 2, F_t, -nb * m * G)
    world = {
        'volumeM3': C(r6(vol), 'myring1976', 'Myring hull volume (columns)'),
        'addedMassOffDiagonal': [
            {'i': 'v', 'j': 'r', **C(r6(-1.93 * s_l ** 2 * s_d), 'prestero2001', 'REMUS Y_rdot 1.93 scaled')},
            {'i': 'w', 'j': 'q', **C(r6(1.93 * s_l ** 2 * s_d), 'prestero2001', 'REMUS Z_qdot -1.93 scaled')}],
        'crossTerms': xt,
        'volumeGeometry': C({'scaleToVolume': True, 'parts': [
            {'kind': 'myring', 'a': r6(an), 'b': r6(bm), 'c': r6(ct), 'n': 2.0, 'theta': r6(ntheta), 'd': r6(D),
             'x_nose': r6(x_nose), 'nx': 16, 'ny': 3}]}, 'myring1976', 'Myring profile, CB at the origin'),
        'contactBox': C({'center': [r6(x_nose - L / 2), 0.0, 0.0], 'size': [r6(L), r6(D), r6(D)]}, GEN, 'hull'),
    }
    servos = []
    if layout == 'fins':
        cf = 9.64 * s_d ** 2 * _u(g, 0.7, 1.3)
        x_fin = x_aft + 0.1 * L
        mx = math.radians(_u(g, 12.0, 25.0))
        servos = [dict(name='rudder', row_a=1, coef_a=r6(cf), row_b=5, coef_b=r6(cf * x_fin), max_rad=r6(mx),
                       rate=r6(_u(g, 2.0, 6.0)), rad_per_us=r6(mx / 400.0)),
                  dict(name='elevator', row_a=2, coef_a=r6(-cf), row_b=4, coef_b=r6(cf * x_fin), max_rad=r6(mx),
                       rate=r6(_u(g, 2.0, 6.0)), rad_per_us=r6(mx / 400.0))]
        world['servos'] = C(servos, 'prestero2001', f'REMUS Y_uudr 9.64 x (D/0.191)^2, fin post x {x_fin:.3f} m')
    return dict(m=m, cg=cg, I=I, vol=vol, rb=[0.0, 0.0, 0.0], am=am, ld=ld, qd=qd, thr=thr, world=world,
                extent=[L, D, D], dims=dict(L=L, D=D, nb=nb, BG=BG, U_top=U_top, x_fin=(x_aft + 0.1 * L),
                                             fin_area=r6(6.65e-3 * s_d ** 2)), wet_n=-nb * m * G)


BUILD = {'cat_asv': _asv, 'mono_asv': _asv, 'rov_small': _frame, 'rov_work': _frame, 'hover_auv': _frame,
         'torpedo_auv': _torpedo}


# ============================================================================================ profile
def profile(seed, family=None, layout=None, version=2, truth=None, knobs='all') -> dict:
    """A vehicle profile (CRANE schema + world block) that world.vehicles.from_profile accepts, plus a 'generator'
    block (family, layout, fault and description-error draws, summary numbers). Reproducible from (seed, family);
    ``layout`` forces one of LAYOUTS[family] (else drawn). ``version``: 1 = the first generality run (frame
    rotational drag from the rotating-face build-up alone), 2 = rotational drag calibrated to BlueROV2 (default)."""
    family = family or family_of(seed)
    if family not in FAMILIES:
        raise ValueError(f'unknown family {family}')
    from .vehicles import from_profile
    for attempt in range(30):
        g = _rng(seed + 1000003 * attempt, family)
        lay = layout or LAYOUTS[family][int(g.integers(len(LAYOUTS[family])))]
        try:
            data = _assemble(g, seed, family, lay, BUILD[family](g, family, lay, version))
            data['generator']['version'] = int(version)
            from_profile(data)                     # CRANE validation (positive definite M_A, citations, ...)
            if truth == 'indep':                   # world/indep.py tier; the draw itself is unchanged
                set_truth(data, knobs)
            elif truth not in (None, 'fossen'):
                raise ValueError(f'truth {truth!r}: fossen or indep')
            return data
        except ValueError:
            continue
    raise RuntimeError(f'no valid draw for seed {seed}, family {family}')


SRC_INDEP = {'citation': 'hydroid world/indep.py independent-truth tier (strip-integrated cross-flow, resultant-velocity '
                         'Reynolds-dependent damping, Cummins memory, thruster-hull/jet interaction, multi-segment '
                         'images); every default and sweep range in docs/SOURCES.md §10'}


def set_truth(data, knobs='all', overrides=None):
    """Switch a profile (in place) to the independent-truth tier (world/indep.py) with the given knobs."""
    from . import indep as IND
    kn = IND.parse_knobs(knobs)
    data['sources']['indep'] = SRC_INDEP
    data['world']['independentTruth'] = C({'knobs': kn, 'overrides': dict(overrides or {})}, 'indep',
                                          'world/indep.py DEFAULTS by body class')
    data['generator']['truth'] = {'tier': 'indep', 'knobs': kn}
    return data


def _assemble(g, seed, family, lay, b):
    m, cg, I, vol = b['m'], b['cg'], b['I'], b['vol']
    rbn, off = _inertia_nodes(I, 'lumped component build-up (parallel axis), generate.mass_props')
    thr = b['thr']
    lay_public = [{k: v for k, v in e.items() if not k.startswith('_')} for e in thr]
    main = next(e for e in lay_public)
    kf, kr = datasheet(main)
    tm_default = {k: main[k] for k in ('dead_time', 'slew', 'tau', 'installed')}
    name = f'gen_{family}_{seed}'
    world = dict(b['world'])
    world['thrusterModel'] = C(tm_default, GEN, 'class defaults; per-thruster values in thrusterLayout')
    world['thrusterLayout'] = C(lay_public, GEN, f'layout {lay}; classes {[e["_cls"] for e in thr]}')
    world['battery'] = C(_battery(g, m), GEN, '4S pack sized 0.25 Ah/kg (x0.7-1.4), R0 15-50 mOhm')
    world['inertiaOffDiagonal'] = off
    gw = assembly_faults(g, len(thr), lay, [e['_role'] for e in thr])
    if family not in SUBMERGED:
        # an ASV goes in the water only if it floats upright: the residual CG error keeps half the transverse
        # metacentric height and a static heel/trim under ~9 deg
        GT, GL = b['dims']['GM_T'], b['dims']['GM_L']
        cx, cy, cz = gw['cg_offset']
        gw['cg_offset'] = [r6(float(np.clip(cx, -0.15 * GL, 0.15 * GL))), r6(float(np.clip(cy, -0.15 * GT, 0.15 * GT))),
                           r6(float(max(cz, -0.5 * GT)))]
    if family in SUBMERGED:
        # the team trims in the water before any test: the residual CG error stays within 0.15 BG (static heel
        # <~9 deg) and the vehicle stays light (a buoyancy error never eats more than half the reserve)
        BG, nb = b['dims']['BG'], b['dims']['nb']
        gw['cg_offset'] = [r6(float(np.clip(x, -0.15 * BG, 0.15 * BG))) for x in gw['cg_offset']]
        gw['buoyancy_scale'] = r6(max(gw['buoyancy_scale'], 1.0 - 0.5 * nb))
    desc = description_errors(g, len(thr))
    data = {
        'schema': VP.SCHEMA, 'vehicle': name, 'evidenceLabel': 'UNKNOWN',
        'evidenceNote': f'Generated {family} ({lay}) from world/generate.py seed {seed}.',
        'frames': {'world': 'NED', 'body': 'FRD'},
        'sources': dict(SOURCES),
        'rigidBody': {
            'massKg': C(r6(m), GEN, 'from the displacement (ASV floats at z = 0; submerged: light by nb)'),
            'gravityMps2': C(G, 'crane_derived', 'standard gravity'),
            'buoyancyN': C(r6(RHO * G * vol), 'crane_derived', 'rho g nabla; the world uses its columns'),
            'inertiaCgKgM2': rbn,
            'rGMeters': C([r6(x) for x in cg], 'crane_derived', 'lumped components'),
            'rBMeters': C([r6(x) for x in b['rb']], 'crane_derived', 'volume centroid')},
        'hydrodynamics': _hydro_block(None, b['am'], b['ld'], b['qd']),
        'thrusters': _crane_thrusters(r6(kf), r6(kr), r6(main['tau']), lay_public, GEN, 'main class datasheet'),
        'world': world,
        'generator': {'seed': int(seed), 'family': family, 'layout': lay, 'submerged': family in SUBMERGED,
                      'classes': [e['_cls'] for e in thr], 'roles': [e['_role'] for e in thr],
                      'dims': {k: r6(v) for k, v in b['dims'].items()}, 'extent': [r6(x) for x in b['extent']],
                      'wet_weight_n': r6(b['wet_n']), 'faults': gw, 'description': desc},
    }
    return data


# ============================================================================================ faults + description
def assembly_faults(g, n, layout, roles):
    """Hidden assembly faults at world.faults.draw's rates (REALITY.md: reversed, misoriented, swapped, dead,
    derated; CG and buoyancy error). Dropouts are operational and drawn per session (``faults(prof, session=...)``).
    A dead thruster is not drawn where it would leave an axis with no actuator at all (n <= 2 or a single-thruster
    role): a team would not launch such a vehicle."""
    f = WF.draw(n, int(g.integers(2 ** 31)), p_dropout=0.0)
    dead = sorted(i for i in f.dead if n > 2 and roles.count(roles[i]) > 1)
    return {'sign': {str(i): -1 for i in f.sign}, 'rot': {str(i): [r6(x) for x in v] for i, v in f.rot.items()},
            'perm': list(f.perm) if f.perm is not None else None, 'dead': dead,
            'derate': {str(i): r6(v) for i, v in f.derate.items()},
            'cg_offset': [r6(x) for x in f.cg_offset], 'buoyancy_scale': r6(f.buoyancy_scale)}


def description_errors(g, n):
    """What the team's description gets wrong (ASSUMED rates, docs/SOURCES.md): weighed mass sd 3 %, with
    probability 0.2 a 15-30 % error (payload/battery forgotten or double counted); CAD inertia sd 15 %; CAD CG sd 1 cm;
    with probability 0.15 one thruster's position off by 3-10 cm (mis-measured / moved mount)."""
    mf = 1.0 + 0.03 * g.standard_normal()
    if g.random() < 0.2:
        mf *= 1.0 + float(g.choice([-1, 1])) * _u(g, 0.15, 0.3)
    pos = {}
    if g.random() < 0.15:
        i = int(g.integers(n))
        d = g.standard_normal(3)
        d[2] *= 0.3
        pos[str(i)] = [r6(x) for x in d / np.linalg.norm(d) * _u(g, 0.03, 0.1)]
    return {'mass_factor': r6(mf), 'inertia_factor': [r6(math.exp(0.15 * g.standard_normal())) for _ in range(3)],
            'cg_err': [r6(0.01 * x) for x in g.standard_normal(3)], 'pos_err': pos}


def faults(prof, session_seed=None, session_s=600.0, p_dropout=0.1) -> WF.Faults:
    """The hidden faults of a generated vehicle: its assembly faults plus, with ``session_seed``, a pulse-dropout
    window drawn for that session (world.faults.draw's rate and duration)."""
    a = prof['generator']['faults']
    f = WF.Faults(sign={int(i): v for i, v in a['sign'].items()}, rot={int(i): tuple(v) for i, v in a['rot'].items()},
                  perm=tuple(a['perm']) if a['perm'] is not None else None, dead=frozenset(a['dead']),
                  derate={int(i): v for i, v in a['derate'].items()}, cg_offset=tuple(a['cg_offset']),
                  buoyancy_scale=a['buoyancy_scale'])
    if session_seed is not None:
        g = np.random.default_rng([int(session_seed), 77])
        if g.random() < p_dropout:
            t0 = float(g.uniform(0, session_s))
            f.dropouts = [(t0, t0 + float(g.uniform(0.5, 20.0)), None)]
    return f


def fault_summary(prof):
    a = prof['generator']['faults']
    out = []
    for i in a['sign']:
        out.append(f'rev{i}')
    for i in a['rot']:
        out.append(f'rot{i}')
    if a['perm'] is not None:
        out.append('perm' + ''.join(str(i) for i, p in enumerate(a['perm']) if p != i))
    for i in a['dead']:
        out.append(f'dead{i}')
    for i, v in a['derate'].items():
        out.append(f'der{i}={v:.2f}')
    d = prof['generator']['description']
    if abs(d['mass_factor'] - 1) > 0.1:
        out.append(f'mass{d["mass_factor"]:.2f}')
    for i in d['pos_err']:
        out.append(f'pos{i}')
    return ' '.join(out) or 'none'


def description(prof, pool=None, name=None):
    """The team's rough VehicleSpec (hydroid.describe.spec) of a generated vehicle: as world.describe.describe
    (CAD CG and inertia diagonal rounded, positions to the cm, datasheet thrust at 16 V, configured deadband,
    generic lag) plus the drawn description errors (mass, inertia, CG, one mis-described thruster position). It
    knows nothing of faults, unit spread, installed factor, battery sag, added mass or damping."""
    from hydroid.actuate.surface import Surface
    from hydroid.describe.spec import Thruster, VehicleSpec
    from .describe import HALF, LAG_GUESS, _sig
    from .vehicles import from_profile
    veh = from_profile(prof)
    gen = prof['generator']
    de = gen['description']
    cg = np.round(np.asarray(veh.r_g, float) + np.asarray(de['cg_err']), 2)
    lay = prof['world']['thrusterLayout']['value']
    thr = []
    for i, (t, e) in enumerate(zip(veh.thrusters, lay)):
        d = np.round(np.asarray(t.dir, float), 3)
        d = d / np.linalg.norm(d)
        kf, kr = datasheet(e)
        db = round((t.db_hi - t.db_lo) / 2.0 / HALF, 4)
        p = np.asarray(t.pos, float) + np.asarray(de['pos_err'].get(str(i), [0, 0, 0]), float)
        thr.append(Thruster(t.name, np.round(p - cg, 2), d, round(kf, 1), round(kr, 1), db, LAG_GUESS))
    surfaces = []
    for s in veh.servos:
        if s['row_a'] == 1:
            hinge, normal = np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])
        else:
            hinge, normal = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, -1.0])
        lim = round(float(s['max_rad']), 2)
        surfaces.append(Surface(s['name'], np.array([gen['dims']['x_fin'] - cg[0], 0.0, -cg[2]]), hinge, normal,
                                round(2 * gen['dims']['fin_area'], 4), -lim, lim))
    ext = np.asarray(veh.extent, float)
    hull_box = (round(-ext[0] / 2 - cg[0], 2), round(ext[0] / 2 - cg[0], 2), round(ext[1], 2))
    arena = {}
    if pool is not None:
        lo, hi = pool.extent
        arena = {'x': float(hi[0] - lo[0]), 'y': float(hi[1] - lo[1]), 'depth': float(pool.depth)}
    I = np.diag([_sig(x * f) for x, f in zip(np.diag(veh.inertia_cg), de['inertia_factor'])])
    prior = {}
    return VehicleSpec(name or veh.name, 'surface' if veh.surface else 'submerged', _sig(veh.mass * de['mass_factor']),
                       I, thr, io={'command': '/hydroid/cmd', 'odom': '/odom'}, arena=arena,
                       cg_urdf=np.array([cg[0], -cg[1], -cg[2]]), source=f'world.generate.description({veh.name})',
                       surfaces=surfaces, slender=bool(ext[0] / max(ext[1], 1e-9) > 4.0), hull_box=hull_box,
                       prior=prior)


def summary(prof):
    """One flat dict of the draw (for benchmark rows)."""
    gen = prof['generator']
    rb = prof['rigidBody']
    return dict(family=gen['family'], layout=gen['layout'], n_thr=len(gen['roles']),
                mass=float(rb['massKg']['value']), length=float(gen['extent'][0]),
                classes='/'.join(sorted(set(gen['classes']))), faults=fault_summary(prof),
                submerged=bool(gen['submerged']))
