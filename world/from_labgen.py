"""lab/gen (HydroGen) designs as world vehicles: the bridge that lets bench/generality.py run grammar vehicles.

    prof = profile('sphere', 17)              # world profile (CRANE schema + world block), truth from the TRUTH chain
    veh = world.vehicles.from_profile(prof)   # the TRUE plant (hidden from the tool)
    spec = description(prof, pool)            # what hydroid gets: the PRIOR chain + the design geometry
    flt = world.generate.faults(prof, ...)    # hidden faults (same machinery as world/generate.py)

Families: lab/gen/grammar.py FAMILIES (rov, torpedo, mono, multi) and UNSEEN (sphere, glider, workclass), plus the
named real vehicles of lab/gen/named.py (``profile('named', s, name='bluerov2_heavy')``).

Truth (what the plant simulates) comes ONLY from the lab/gen truth chain (lab/gen/truth.py + perturb.py, assembled by
coeffs.vehicle_card, bench_version 2 = mirror-balanced projection):
- rigid body: mass, CG, full inertia tensor (lab/gen geom.mass_props of the part list);
- added mass: the truth chain's full 6x6 M_A (about the CG) moved to the body origin (geom.transfer);
- damping: the element model's diagonal D_l, D_q (truth.element_diag, perturbed), plus its planar coupling: the
  off-diagonal entries of the truth chain's planar damping projection (Theta_damp minus lift; linear entries ->
  world linearDampingOffDiagonal, quadratic entries -> world crossTerms), plus lift (yaw plane from the chain; the
  pitch plane of bodies of revolution by the axisymmetric image with the horizontal fins' area: Z_uw <- Y_uv form,
  Z_uq = -Y_ur form, M_uw = -N_uv form, M_uq = N_ur form, the sign map world/generate.py uses for REMUS);
- restoring: buoyancy columns of the actual geometry (Myring profile, exact parametric ASV hull sections, frame box
  centred on the CB), displaced volume scaled by rho_design / rho_pool so the design's trim (net buoyancy, design
  waterline) holds in the pool's water (a team trims in the water it tests in); a submerged draw that comes out
  heavy (fins / appendages added after the grammar trimmed the hull) gets foam to 0.2 % light (``trim_volume_factor``);
- thrusters: the world's thruster pipeline (T200 motor law rescaled per unit) set so full forward at the 4S pack
  gives the truth chain's open-water bollard thrust x thrust deduction (truth.thrust_truth; ASV ventilation is left to
  the world's own depth-dependent model), reverse/forward ratio from the chain, rotor lag = the chain's time
  constant, PWM deadband half-width = 400 us x the catalog thrust deadband fraction (T200 0.06 -> 24 us ~ BESC30's
  25 us), dead time / ESC ramp / J0 / kx drawn in world/generate.py's ranges; lab/gen thruster health -> world
  faults (0 -> dead, (0,1) -> derate), on top of world/generate.py's assembly-fault draw (same rates);
- control surfaces: fin-steered (``stern``) torpedoes / gliders -> world servos (rudder: the chain's G_delta; elevator:
  the same lift slope x the movable horizontal area); thruster-steered (``hover``) ones keep their fins as fixed
  surfaces (passive lift in the lift terms), so they are thruster-only vehicles;
- not bridged: steerable (azimuth) thrusters are locked at 0 (the world has no azimuth drive); designs with > 8
  thrusters (world.plant NT) or failing any lab/gen physical filter are redrawn deterministically (parameter salt
  1000 + attempt), and the attempt count is recorded; the design's own sensor list is not used (the bench's suites).

The description (VehicleSpec) is built from the PRIOR chain (lab/gen/prior.py: weighed mass, radius-of-gyration
inertia, momentum-theory thrust, datasheet lag and deadband) and the design geometry (thruster poses, CG from the part
list, envelope), plus world/generate.py's team description errors (weighed mass, CAD inertia, CG, one mis-measured
thruster position), drawn with the same rates. No truth-chain number reaches it (REALITY.md §2: no circular truths).

Seed blocks (bench/generality.py LABGEN_*): dev 0-999 (every family and named vehicle); fresh core 6,000,000-6,000,127
(family = seed % 4 over FAMILIES), fresh UNSEEN 7,000,000-7,000,095 (family = seed % 3 over UNSEEN), named fresh
instance seeds 6,000,000-6,000,127 (one design each; the instance seed draws faults, description errors, ESC spread
and the sessions).
"""
from __future__ import annotations

import copy
import math

import numpy as np

from . import generate as GN
from . import thrusters as TH
from .vehicles import C, DOFS, RHO_POOL, SRC_DERIVED, VP, _crane_thrusters, _hydro_block

LG = 'labgen'
SRC_LABGEN = {'citation': 'hydroid lab/gen HydroGen v0: grammar (geometry, parts, masses), TRUTH chain lab/gen/truth.py '
                          '(Lamb per-component / strip / ring-source added mass, Hoerner build-up + element damping, '
                          'Holtrop/ITTC resistance, Whicker-Fehlner fin lift, open-water Kt thrust) with the perturb.py '
                          'layer; references in those modules'}
SRC_BRIDGE = {'citation': 'hydroid world/from_labgen.py bridge choices (docstring): volume scaled to the pool water, '
                          'deadband 400 us x catalog fraction, ESC/rotor ranges of world/generate.py, axisymmetric '
                          'pitch-plane lift image'}
SOURCES = {'labgen': SRC_LABGEN, 'bridge': SRC_BRIDGE, 'crane_derived': SRC_DERIVED, 'generator': GN.SRC_GEN}
NAMED_FAMILY = 'named'
MAX_ATTEMPTS = 30
SALT_PARAMS = 1000
SALT_WORLD = 4242
SUBMERGED_GT = ('parts', 'rev')
NT_MAX, NS_MAX = 8, 4
NB_MIN = 0.002                       # minimum net buoyancy fraction of a submerged draw (trimmed light)


def r6(x):
    return float(f'{float(x):.6g}')


# ============================================================================================ design draw
def _design(family, seed, name=None):
    """(Design, card, attempts, rejections): the first draw that passes every lab/gen filter and fits the world
    (<= 8 thrusters). Attempt 0 is the canonical grammar.generate(family, seed)."""
    from lab.gen import coeffs, grammar, named
    rej = {}
    if family == NAMED_FAMILY:
        d = named.design(name)
        card = coeffs.vehicle_card(d, bench_version=2)
        bad = [k for k, v in card['filters'].items() if not v]
        if bad or len(d.thrusters) > NT_MAX:
            raise ValueError(f'named {name}: filters {bad}, {len(d.thrusters)} thrusters')
        return d, card, 1, rej
    for k in range(MAX_ATTEMPTS):
        p = grammar.sample_params(family, seed) if k == 0 else \
            grammar.SAMPLERS[family](grammar._rng(family, seed, SALT_PARAMS + k))
        d = grammar.build(family, p, seed)
        if len(d.thrusters) > NT_MAX:
            rej['n_thr>8'] = rej.get('n_thr>8', 0) + 1
            continue
        try:
            card = coeffs.vehicle_card(d, bench_version=2)
        except Exception as e:                                       # ProjectionGuardError and friends
            rej[type(e).__name__] = rej.get(type(e).__name__, 0) + 1
            continue
        bad = [kk for kk, v in card['filters'].items() if not v]
        if bad:
            for kk in bad:
                rej[kk] = rej.get(kk, 0) + 1
            continue
        return d, card, k + 1, rej
    raise RuntimeError(f'no valid lab/gen draw for {family} seed {seed}: {rej}')


# ============================================================================================ geometry helpers
def _hull_columns(h, O, fb, scale, nx=16, ny=6):
    """Columns of one parametric ASV hull (lab/gen geom.wigley_section: half-breadth b(x) (1 - (z/T)^q)), from the
    deck (z = -fb) to the hull bottom at each (x, y); body coordinates relative to the origin O."""
    L, B, T, p, q, y0 = h['L'], h['B'], h['T'], h['p'], h['q'], h['y']
    out = []
    dx = L / nx
    for i in range(nx):
        x = -L / 2 + (i + 0.5) * dx
        b = 0.5 * B * max(1.0 - abs(2 * x / L) ** p, 0.0)
        if b < 1e-4:
            continue
        dy = 2 * b / ny
        for j in range(ny):
            y = -b + (j + 0.5) * dy
            zb = T * max(1.0 - abs(y) / b, 0.0) ** (1.0 / q)
            top, bot = -fb, zb
            out.append([r6(x - O[0]), r6(y0 + y - O[1]), r6(0.5 * (top + bot) - O[2]), r6(dx * dy * scale),
                        r6(bot - top)])
    return out


def _envelope(prims, wet_only=False):
    from lab.gen import geom
    lo, hi = geom.bounding_box(prims, wet_only=wet_only)
    return lo, hi


# ============================================================================================ thrusters
def _healthy_thrust(d, cg):
    """Truth-chain (fmax, fmin, tc, db) with every unit healthy and, for ASV props, the static ventilation factor
    divided out (the world applies its own depth-dependent ventilation)."""
    from lab.gen import truth
    from lab.gen.geom import gtype
    from lab.gen.grammar import CATALOG
    dh = copy.deepcopy(d)
    for t in dh.thrusters:
        t.health = 1.0
    fmax, fmin, tc, db = truth.thrust_truth(dh, cg, CATALOG)
    if gtype(d) == 'hull':
        for i, t in enumerate(dh.thrusters):
            D = t.prop_d or CATALOG[t.model]['D']
            vent = float(np.clip(t.depth / max(D, 1e-3), 0.0, 1.5))
            vf = 1.0 if vent >= 1.0 else max(0.4, math.sqrt(vent))
            fmax[i] /= vf
            fmin[i] /= vf
    return fmax, fmin, tc, db


def _thrusters(d, O, g, fmax, fmin, tc):
    """world ThrusterSpec dicts (thrusterLayout entries)."""
    from lab.gen.grammar import CATALOG
    full16 = float(TH.bench_thrust(1900, 16.0))
    out = []
    for i, t in enumerate(d.thrusters):
        c = CATALOG[t.model]
        D = float(t.prop_d or c['D'])
        s = float(fmax[i]) / full16
        half = 400.0 * c['db']
        off = 0.0 if t.model == 'T200' else float(g.uniform(-8.0, 8.0))
        dirv = np.asarray(t.dir, float)
        dirv = dirv / np.linalg.norm(dirv)
        e = dict(name=t.name, pos=[r6(x) for x in np.asarray(t.pos, float) - O], dir=dirv.round(8).tolist(),
                 kind=t.model, db_lo=round(1500.0 - half + off, 1), db_hi=round(1500.0 + half + off, 1),
                 thrust_scale=r6(s), rev_ratio=r6(-float(fmin[i]) / max(float(fmax[i]), 1e-9)), D=r6(D),
                 current_scale=r6(max(s, 1e-3)), i_max=r6(40.0 * max(s, 1.0)), installed=1.0,
                 dead_time=r6(g.uniform(0.05, 0.4)), slew=r6(math.exp(g.uniform(math.log(2.0), math.log(20.0)))),
                 tau=r6(max(float(tc[i]), 0.02)), J0=r6(g.uniform(0.65, 0.95)), kx=r6(g.uniform(0.1, 0.3)),
                 q_per_T=r6(0.13 * D * (1 if i % 2 == 0 else -1)), vent=True, vent_onset_D=1.0)
        out.append(e)
    return out


def fin_steered(d):
    """True for a design steered by control surfaces (a stern-actuated body of revolution with fins): the world
    gives it servos; hydroid's six.Card cannot fit them (PEM 'unsupported')."""
    from lab.gen.geom import gtype
    return bool(gtype(d) == 'rev' and d.layout == 'stern' and d.fins)


def _roles(d):
    out = []
    for t in d.thrusters:
        dv = np.abs(np.asarray(t.dir, float))
        out.append('v' if dv[2] > 0.7 else ('h' if dv[0] >= dv[1] else 't'))
    return out


# ============================================================================================ lift / coupling
def _planar_terms(card, d):
    """crossTerms + linear off-diagonal damping from the truth chain's planar damping (element projection, lift)."""
    from lab.gen.coeffs import IDX
    from lab.gen.geom import gtype
    pl = card['truth']['planar']
    raw = card['truth_raw']
    th = np.array(pl['Theta_damp'], float)
    lift = raw.get('lift') or {}
    for (k, b), v in lift.items():
        th[k, IDX[b]] -= v                                   # element projection only
    row = {0: 'u', 1: 'v', 2: 'r'}
    diag = {0: ('u', 'u|u|'), 1: ('v', 'v|v|'), 2: ('r', 'r|r|')}
    quad = {'u|u|': ('u', 'u'), 'v|v|': ('v', 'v'), 'r|r|': ('r', 'r'), '|v|r': ('r', 'v'), '|r|v': ('v', 'r')}
    xt, lin_off = [], []
    for k in range(3):
        for b in ('u', 'v', 'r', 'u|u|', 'v|v|', 'r|r|', '|v|r', '|r|v'):
            if b in diag[k]:
                continue
            v = float(th[k, IDX[b]])
            if abs(v) < 1e-9:
                continue
            if b in ('u', 'v', 'r'):
                lin_off.append({'i': row[k], 'j': b, **C(r6(-v), 'labgen', f'truth element projection, {row[k]} row '
                                                                        f'on {b} (force = -D nu)')})
            else:
                a_, b_ = quad[b]
                xt.append({'row': row[k], 'a': a_, 'b': b_, 'type': 'a|b|', 'includesAddedMassCoriolis': False,
                           **C(r6(v), 'labgen', f'truth element projection, {row[k]} row on {b}')})
    for (k, b), v in lift.items():
        if abs(v) < 1e-12:
            continue
        a_, b_ = b[0], b[1]
        xt.append({'row': row[k], 'a': a_, 'b': b_, 'type': 'ab', 'includesAddedMassCoriolis': False,
                   **C(r6(v), 'labgen', f'truth lift {row[k]} row on {b}')})
    if gtype(d) == 'rev':
        xt += _pitch_lift(card, d)
    return xt, lin_off


def _dissipative(diag, lin_off):
    """Scale the linear off-diagonal coupling (projection entries and the origin transfer) by the largest alpha in
    [0, 1] (to 1 %) that keeps the symmetric part of the full linear damping, as world.vehicles.from_profile will
    assemble it from the 6-digit values, positive semi-definite: the plant requires a dissipative D_l, and a planar
    least-squares projection of the element model can leak a small non-dissipative linear coupling."""
    def build(a):
        D = np.diag(np.asarray(diag, float))
        ents = [dict(e, value=r6(a * float(e['value']))) for e in lin_off]
        for e in ents:
            D[DOFS.index(e['i']), DOFS.index(e['j'])] = e['value']
        return D, ents

    def ok(a):
        D, _ = build(a)
        return np.linalg.eigvalsh(0.5 * (D + D.T)).min() >= 0.0
    a = 1.0
    while a > 0.0 and not ok(a):
        a = round(a - 0.01, 2)
    a = max(a, 0.0)
    _, ents = build(a)
    if a < 1.0:
        ents = [dict(e, location=e['location'] + f' x {a:.2f} (dissipative D_l)') for e in ents]
    return ents, a


def _fin_lift_params(d, cg):
    """(lift slope, body interference, x_fin) as the truth chain computes them for its yaw plane."""
    from lab.gen.geom import myring_table
    x, r = myring_table(d.hull, 401)
    xf_m = rf_m = sp_m = ch_m = 0.0
    for f in d.fins:
        pv = 1.0 if f.orient == 'v' else (0.0 if f.orient == 'h' else 0.5)
        if pv > 0 or not xf_m:
            xf_m = f.pos[0] - cg[0]
            rf_m = float(np.interp(f.pos[0], x[::-1], r[::-1]))
            sp_m, ch_m = f.span, f.chord
    ar_eff = 2 * sp_m / max(ch_m, 1e-6)
    cla = 1.8 * np.pi * ar_eff / (1.8 + np.sqrt(ar_eff ** 2 + 4))
    kwb = 1 + rf_m / max(rf_m + sp_m, 1e-6)
    return cla, kwb, xf_m


def _pitch_lift(card, d):
    """Pitch-plane image of the truth chain's yaw-plane lift for a body of revolution: same body lift, fin term with
    the horizontal (and half the X) fin area at its own station, perturbation factors of the yaw plane."""
    raw = card['truth_raw']
    base = card['truth_base_raw']
    cg = raw['cg']
    rho = d.rho
    h = d.hull
    L, D = h['a'] + h['b'] + h['c'], h['d']
    cla, kwb, _ = _fin_lift_params(d, cg)
    S_h, xs = 0.0, 0.0
    for f in d.fins:
        ph = 1.0 if f.orient == 'h' else (0.0 if f.orient == 'v' else 0.5)
        S = f.span * f.chord * ph
        S_h += S
        xs += S * (f.pos[0] - cg[0])
    xf_h = xs / S_h if S_h > 0 else 0.0
    kf_h = 0.5 * rho * kwb * cla * S_h
    yuv_b = -0.5 * rho * 0.10 * L * D
    xcp = -0.1 * L
    an = {'uv': -kf_h + yuv_b, 'ur': -kf_h * xf_h + yuv_b * xcp}
    an2 = {'uv': -kf_h * xf_h + yuv_b * xcp, 'ur': -kf_h * xf_h ** 2 + yuv_b * xcp ** 2}
    # yaw-plane perturbation factors (raw / base) carried over to the image
    fac = {}
    for key in ((1, 'uv'), (1, 'ur'), (2, 'uv'), (2, 'ur')):
        b0 = (base.get('lift') or {}).get(key, 0.0)
        fac[key] = (raw['lift'][key] / b0) if abs(b0) > 1e-12 else 1.0
    out = []
    for rw, a_, b_, val, why in (('w', 'u', 'w', an['uv'] * fac[(1, 'uv')], 'Z_uw image of Y_uv'),
                                 ('w', 'u', 'q', -an['ur'] * fac[(1, 'ur')], 'Z_uq image of -Y_ur'),
                                 ('q', 'u', 'w', -an2['uv'] * fac[(2, 'uv')], 'M_uw image of -N_uv'),
                                 ('q', 'u', 'q', an2['ur'] * fac[(2, 'ur')], 'M_uq image of N_ur')):
        out.append({'row': rw, 'a': a_, 'b': b_, 'type': 'ab', 'includesAddedMassCoriolis': False,
                    **C(r6(val), 'bridge', f'{why} (horizontal fin area {S_h:.4f} m^2 at x {xf_h:.3f} m)')})
    return out


def _servos(card, d, g):
    """Stern (fin-steered) bodies of revolution: rudder from the chain's G_delta, elevator from the same lift slope
    on the movable horizontal area (generate.py's servo convention: rudder rows v/r, elevator rows w/q)."""
    raw = card['truth_raw']
    cg = raw['cg']
    Gd = np.asarray(raw['Gd'], float)
    cla, kwb, xf_m = _fin_lift_params(d, cg)
    S_h = sum(f.span * f.chord * (1.0 if f.orient == 'h' else 0.5) for f in d.fins
              if f.movable and f.orient in ('h', 'x'))
    gb = card['truth_base_raw'].get('Gd')
    fac = float(Gd[1] / gb[1]) if gb is not None and abs(gb[1]) > 1e-12 else 1.0     # perturb.py fin factor
    cf_h = 0.5 * d.rho * kwb * cla * S_h * fac
    mx = math.radians(g.uniform(12.0, 25.0))
    out = [dict(name='rudder', row_a=1, coef_a=r6(Gd[1]), row_b=5, coef_b=r6(Gd[2]), max_rad=r6(mx),
                rate=r6(g.uniform(2.0, 6.0)), rad_per_us=r6(mx / 400.0))]
    if S_h > 0:
        out.append(dict(name='elevator', row_a=2, coef_a=r6(-cf_h), row_b=4, coef_b=r6(cf_h * xf_m), max_rad=r6(mx),
                        rate=r6(g.uniform(2.0, 6.0)), rad_per_us=r6(mx / 400.0)))
    return out, dict(x_fin=float(xf_m), fin_area=float(sum(f.span * f.chord for f in d.fins if f.movable) / 2))


# ============================================================================================ profile
def family_index(family, name=None):
    from lab.gen import grammar, named
    if family == NAMED_FAMILY:
        return 90 + list(named.NAMED).index(name)
    return grammar.FAMILY_CODE[family]


def profile(family, seed, name=None) -> dict:
    """World profile of a lab/gen design (see the module docstring). ``family`` one of grammar.ALL_FAMILIES or
    'named' (then ``name`` from lab/gen/named.py NAMED and ``seed`` is the instance seed)."""
    from lab.gen.geom import gtype
    from .vehicles import from_profile
    d, card, attempts, rej = _design(family, seed, name)
    raw = card['truth_raw']
    gt = gtype(d)
    sub = gt in SUBMERGED_GT
    cg = np.asarray(raw['cg'], float)
    cb = np.asarray(raw['cb'], float)
    O = cg.copy() if sub else np.array([cg[0], cg[1], 0.0])            # body origin (ASV: on the waterline)
    rg = cg - O
    g = np.random.default_rng([family_index(family, name), int(seed), SALT_WORLD])
    from lab.gen import geom
    m = float(raw['m'])
    I = np.asarray(raw['I'], float)
    Ma = geom.transfer(np.asarray(card['truth']['marine6']['Ma'], float), rg)
    Dl6 = geom.transfer(np.diag(np.asarray(raw['Dl'], float)), rg)
    Dq = np.asarray(raw['Dq'], float)
    scale = d.rho / RHO_POOL                                          # trim holds in the pool's water
    V = float(raw['V'])
    trim = 1.0
    if sub and d.rho * V < (1.0 + NB_MIN) * m:
        # a grammar draw can come out heavy (fins / appendages added after the hull was trimmed): the team trims it
        # light before any test (field practice; world/generate.py draws 0.2-3 % light) -> foam to NB_MIN
        trim = (1.0 + NB_MIN) * m / (d.rho * V)
    scale *= trim
    vol_w = V * scale
    loc = f'lab/gen {d.family} seed {d.seed} ({d.name}), truth chain, perturbed, bench v2'
    am = {k: (r6(Ma[i, i]), LG, f'{loc}: M_A[{k}] about the origin') for i, k in enumerate(DOFS)}
    ld = {k: (r6(max(Dl6[i, i], 0.0)), LG, f'{loc}: element D_l[{k}]') for i, k in enumerate(DOFS)}
    qd = {k: (r6(max(Dq[i], 0.0)), LG, f'{loc}: element D_q[{k}]') for i, k in enumerate(DOFS)}
    am_off = [{'i': DOFS[i], 'j': DOFS[j], **C(r6(Ma[i, j]), LG, f'{loc}: M_A off-diagonal')}
              for i in range(6) for j in range(i + 1, 6) if abs(Ma[i, j]) > 1e-9 * max(1.0, abs(Ma).max())]
    xt, lin_off = _planar_terms(card, d)
    lin_off += [{'i': DOFS[i], 'j': DOFS[j], **C(r6(Dl6[i, j]), LG, f'{loc}: D_l moved to the origin')}
                for i in range(6) for j in range(6) if i != j and abs(Dl6[i, j]) > 1e-9
                and not any(e['i'] == DOFS[i] and e['j'] == DOFS[j] for e in lin_off)]
    lin_off, alpha_lin = _dissipative([ld[k][0] for k in DOFS], lin_off)
    fmax, fmin, tc, _ = _healthy_thrust(d, cg)
    lay = _thrusters(d, O, g, fmax, fmin, tc)
    roles = _roles(d)
    lo, hi = _envelope(d.prims, wet_only=False)
    ext = hi - lo
    ctr = 0.5 * (lo + hi) - O
    world = {'volumeM3': C(r6(vol_w), 'bridge', f'design displacement {V:.5g} m^3 x rho_design/rho_pool '
                                                 f'{d.rho:.0f}/{RHO_POOL:.0f}'),
             'addedMassOffDiagonal': am_off, 'crossTerms': xt, 'linearDampingOffDiagonal': lin_off,
             'contactBox': C({'center': [r6(x) for x in ctr], 'size': [r6(x) for x in ext]}, LG, 'part envelope')}
    dims = dict(L=float(ext[0]), B=float(ext[1]), H=float(ext[2]))
    servos, fin_dims = [], {}
    if gt == 'rev':
        h = d.hull
        L = h['a'] + h['b'] + h['c']
        world['volumeGeometry'] = C({'scaleToVolume': True, 'parts': [
            {'kind': 'myring', 'a': r6(h['a']), 'b': r6(h['b']), 'c': r6(h['c']), 'n': r6(h['n']),
             'theta': r6(h['theta']), 'd': r6(h['d']), 'x_nose': r6(L / 2 - O[0]), 'nx': 16, 'ny': 3}]}, LG,
            'Myring profile of the design')
        if fin_steered(d):
            servos, fin_dims = _servos(card, d, g)
            world['servos'] = C(servos, LG, 'rudder G_delta of the truth chain; elevator by the same lift slope')
    elif gt == 'parts':
        lo_w, hi_w = _envelope(d.prims, wet_only=True)
        e = hi_w - lo_w
        world['volumeGeometry'] = C({'scaleToVolume': True, 'parts': [
            {'kind': 'box', 'center': [r6(x) for x in cb - O], 'size': [r6(x) for x in e], 'nx': 4, 'ny': 4}]}, LG,
            'wet-part envelope; columns rescaled to the displacement and centred on the CB')
        if d.family in ('rov', 'workclass') or (family == NAMED_FAMILY and d.family == 'rov'):
            world['tetherAttach'] = C([r6(lo_w[0] - O[0] + 0.05 * e[0]), 0.0, r6(lo_w[2] - O[2] + 0.1 * e[2])],
                                      LG, 'tether penetrator rear top')
    else:
        fb = d.hull['freeboard']
        cols = []
        for h in d.hull['hulls']:
            cols += _hull_columns(h, O, fb, scale)
        world['surfaceVessel'] = True
        world['volumeGeometry'] = C({'scaleToVolume': False, 'parts': [{'kind': 'columns', 'cols': cols}]}, LG,
                                    'parametric hull sections (lab/gen geom.wigley_section), deck to keel; area x '
                                    'rho_design/rho_pool')
        sh = float(next((p.dims[2] for p in d.prims if p.name == 'deck'), 0.1))
        world['windAreas'] = C({'AF': r6(ext[1] * (fb + 0.5 * sh)), 'AL': r6(ext[0] * (fb + 0.5 * sh)),
                                'L': r6(ext[0])}, LG, 'freeboard + half the deck structure')
        dims.update(GM_T=float(raw['extra']['GMT']), GM_L=float(raw['extra']['GML']))
    if sub:
        dims.update(BG=float(cg[2] - cb[2]), nb=float((d.rho * V * trim - m) / m))
    main = lay[0]
    world['thrusterModel'] = C({k: main[k] for k in ('dead_time', 'slew', 'tau', 'installed')}, 'bridge',
                               'defaults; per-unit values in thrusterLayout')
    world['thrusterLayout'] = C(lay, LG, f'layout {d.layout}; models {[t.model for t in d.thrusters]}')
    bat = GN._battery(g, min(m, 150.0))
    k_par = max(1.0, float(np.mean([e['current_scale'] for e in lay])))
    bat['R0'], bat['R1'] = r6(bat['R0'] / k_par), r6(bat['R1'] / k_par)    # pack sized to the propulsion
    bat['capacity_ah'] = r6(bat['capacity_ah'] * k_par)
    world['battery'] = C(bat, 'bridge', '4S pack as world/generate.py, parallel strings x mean current scale')
    _, off = GN._inertia_nodes(I, 'lab/gen geom.mass_props (parallel axis)')
    world['inertiaOffDiagonal'] = off
    rbn = {k: C(r6(I[i, i]), LG, 'lab/gen geom.mass_props') for i, k in enumerate(('Ixx', 'Iyy', 'Izz'))}
    # ---- hidden faults: world/generate.py's assembly draw + the design's own thruster health
    n = len(lay)
    gw = GN.assembly_faults(g, n, d.layout, roles)
    for i, t in enumerate(d.thrusters):
        if t.health <= 0.0:
            gw['dead'] = sorted(set(gw['dead']) | {i})
            gw['derate'].pop(str(i), None)
        elif t.health < 1.0:
            gw['derate'][str(i)] = r6(t.health)
    if sub:
        BG, nb = max(dims['BG'], 1e-3), max(dims['nb'], 1e-3)
        gw['cg_offset'] = [r6(float(np.clip(x, -0.15 * BG, 0.15 * BG))) for x in gw['cg_offset']]
        gw['buoyancy_scale'] = r6(max(gw['buoyancy_scale'], 1.0 - 0.5 * nb))
    else:
        GT, GL = dims['GM_T'], dims['GM_L']
        cx, cy, cz = gw['cg_offset']
        gw['cg_offset'] = [r6(float(np.clip(cx, -0.15 * GL, 0.15 * GL))), r6(float(np.clip(cy, -0.15 * GT, 0.15 * GT))),
                           r6(float(max(cz, -0.5 * GT)))]
    desc = GN.description_errors(g, n)
    fam_tag = d.family if family != NAMED_FAMILY else f'named:{name}'
    vname = f'labgen_{family if family != NAMED_FAMILY else name}_{seed}'
    data = {
        'schema': VP.SCHEMA, 'vehicle': vname, 'evidenceLabel': 'UNKNOWN',
        'evidenceNote': f'lab/gen {fam_tag} ({d.layout}) seed {seed} through world/from_labgen.py.',
        'frames': {'world': 'NED', 'body': 'FRD, origin at the CG (submerged) / CG over the waterline (ASV)'},
        'sources': dict(SOURCES),
        'rigidBody': {
            'massKg': C(r6(m), LG, 'part list mass'),
            'gravityMps2': C(GN.G, 'crane_derived', 'standard gravity'),
            'buoyancyN': C(r6(RHO_POOL * GN.G * vol_w), 'crane_derived', 'rho g nabla; the world uses its columns'),
            'inertiaCgKgM2': rbn,
            'rGMeters': C([r6(x) for x in rg], LG, 'part-list CG relative to the origin'),
            'rBMeters': C([r6(x) for x in cb - O], LG, 'part-list CB relative to the origin')},
        'hydrodynamics': _hydro_block(None, am, ld, qd),
        'thrusters': _crane_thrusters(r6(fmax[0]), r6(-fmin[0]), r6(tc[0]), lay, LG, 'truth chain unit 0'),
        'world': world,
        'generator': {'seed': int(seed), 'family': d.family if family != NAMED_FAMILY else f'named:{name}',
                      'source': 'labgen', 'labgen_family': family, 'named': name, 'layout': d.layout,
                      'submerged': bool(sub), 'gtype': gt, 'classes': [t.model for t in d.thrusters], 'roles': roles,
                      'dims': {k: r6(v) for k, v in {**dims, **fin_dims}.items()}, 'extent': [r6(x) for x in ext],
                      'wet_weight_n': r6((m - d.rho * V * trim) * GN.G) if sub else 0.0, 'faults': gw,
                      'description': desc, 'attempts': attempts, 'rejections': rej, 'card_hash': d.card_hash(),
                      'origin_design': [r6(x) for x in O], 'rho_design': d.rho,
                      'steer_locked': [t.name for t in d.thrusters if tuple(t.steer) != (0.0, 0.0)],
                      'fins': 'servos' if servos else ('passive' if d.fins else 'none'),
                      'steering': 'fin_steered' if servos else 'thruster_steered',
                      'lin_coupling_scale': r6(alpha_lin), 'trim_volume_factor': r6(trim)},
    }
    from_profile(data)                                                # CRANE / world validation
    _CACHE[(family, int(seed), name)] = (d, card)
    return data


_CACHE: dict = {}


def design_of(prof):
    """(Design, card) of a profile made by ``profile`` (rebuilt when not cached)."""
    gen = prof['generator']
    key = (gen['labgen_family'], int(gen['seed']), gen['named'])
    if key not in _CACHE:
        profile(*key)
    return _CACHE[key]


# ============================================================================================ description
def description(prof, pool=None, name=None):
    """The team's VehicleSpec from the PRIOR chain + design geometry (+ world/generate.py description errors)."""
    from hydroid.actuate.surface import Surface
    from hydroid.describe.spec import Thruster, VehicleSpec
    from lab.gen.grammar import CATALOG
    from .describe import _sig
    d, card = design_of(prof)
    pc = card['prior_raw']
    gen = prof['generator']
    de = gen['description']
    O = np.asarray(gen['origin_design'], float)
    cg_p = np.asarray(pc['cg'], float) - O                           # prior (part-list) CG relative to the origin
    cg = np.round(cg_p + np.asarray(de['cg_err']), 2)
    thr = []
    for i, t in enumerate(d.thrusters):
        dv = np.round(np.asarray(t.dir, float), 3)
        dv = dv / np.linalg.norm(dv)
        p = np.asarray(t.pos, float) - O + np.asarray(de['pos_err'].get(str(i), [0, 0, 0]), float)
        kf, kr = float(pc['fmax'][i]), float(-pc['fmin'][i])
        thr.append(Thruster(t.name, np.round(p - cg, 2), dv, round(kf, 1), round(kr, 1),
                            round(float(CATALOG[t.model]['db']), 4), round(float(pc['tc'][i]), 3)))
    surfaces = []
    for s in prof['world'].get('servos', {}).get('value', []):
        if s['row_a'] == 1:
            hinge, normal = np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])
        else:
            hinge, normal = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, -1.0])
        lim = round(float(s['max_rad']), 2)
        surfaces.append(Surface(s['name'], np.array([gen['dims']['x_fin'] - cg[0], 0.0, -cg[2]]), hinge, normal,
                                round(2 * gen['dims']['fin_area'], 4), -lim, lim))
    ext = np.asarray(gen['extent'], float)
    lo = np.asarray(prof['world']['contactBox']['value']['center'], float) - ext / 2
    hull_box = (round(lo[0] - cg[0], 2), round(lo[0] + ext[0] - cg[0], 2), round(ext[1], 2))
    arena = {}
    if pool is not None:
        plo, phi = pool.extent
        arena = {'x': float(phi[0] - plo[0]), 'y': float(phi[1] - plo[1]), 'depth': float(pool.depth)}
    Ip = np.diag(np.asarray(pc['I'], float))
    I = np.diag([_sig(x * f) for x, f in zip(Ip, de['inertia_factor'])])
    return VehicleSpec(name or prof['vehicle'], 'submerged' if gen['submerged'] else 'surface',
                       _sig(float(pc['m']) * de['mass_factor']), I, thr, io={'command': '/hydroid/cmd', 'odom': '/odom'},
                       arena=arena, cg_urdf=np.array([cg[0], -cg[1], -cg[2]]),
                       source=f'world.from_labgen.description({prof["vehicle"]}): lab/gen prior chain + geometry',
                       surfaces=surfaces, slender=bool(ext[0] / max(ext[1], 1e-9) > 4.0), hull_box=hull_box, prior={})
