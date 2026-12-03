"""HydroGen TRUTH chain (L0 + L1): the coefficients a truth simulator uses. Shares no physics code with prior.py.

References used here (and NOT in prior.py, except where flagged):
  * Added mass
      - Lamb (1932) §114-115 ellipsoid coefficients alpha0/beta0/gamma0 by direct quadrature, applied PER COMPONENT
        (equal-volume ellipsoid) and summed with the 6x6 rigid transfer (ROV); porous plates scaled by (1-p)^2.
      - Strip theory on the ACTUAL Myring profile (torpedo sway/heave/yaw/pitch), with the exact 2-D added mass of a
        circle with two radial fins, rho*pi*(s^2 - r^2 + r^4/s^2) (Bryson 1954; Blevins 1979 table 14-2).
      - Lewis (1929) two-parameter conformal sections, infinite-frequency limit (ASV sway/heave strips).
      - Axial added mass: torpedo by an axisymmetric ring-source panel method on the actual profile (Hess & Smith
        1967 style; GEN-V0b, replaces the spheroid formula shared in spirit with the prior); ASV hulls: Lamb k1 of
        the equal-volume double-body spheroid (prior uses Soding's regression).
  * Damping
      - Hoerner (1965) "Fluid-Dynamic Drag" component build-up: blunt/cross cylinders, plates and blocks, finite-
        length factor, tandem shielding (raster over the frontal plane), with a low-Re correction (1 + 8/sqrt(Re)).
      - Turbulent friction Prandtl-Schlichting with transition term, Hoerner body form factor
        1 + 1.5 (D/L)^1.5 + 7 (D/L)^3, fin section factor 1 + 2 t/c + 60 (t/c)^4 (Hoerner ch. 6).
      - Laminar Blasius friction for open-frame parts (gives the linear term together with the low-Re correction).
      - Cross-flow drag with Jorgensen (1977) cross-flow efficiency eta(L/D); fin lift slope Whicker & Fehlner (1958),
        body-interference factor 1 + r/s_tip (Pitts, Nielsen & Kaattari 1957, linearised).
      - ASV resistance: ITTC-57 friction x Holtrop & Mennen (1982/84) form factor and wave resistance R_W (low-Fn
        formula), catamaran viscous interference 1 + beta k (Insel & Molland 1992 trend); 2-D cross-flow Cd(B/2T)
        (own coarse digitisation of Hoerner's curve); hull lift by slender-body theory with stern vortex shedding
        (Newman 1977), replacing Inoue (1981) in GEN-V0b because Inoue and the prior's Clarke regression share the
        Jones low-aspect-ratio core term. Holtrop R_W now includes the Fn >= 0.55 branch.
        Holtrop's R_W is extrapolated beyond its fitted range (slender demihulls, Fn > 0.45): plausible, not validated.
  * Thrust: open-water bollard Kt (T = Kt rho n^2 D^4), rpm ~ V^0.6, thrust deduction from parts in the jet,
    surface ventilation loss, health (failure/derate).
  * L1: coupled planar damping obtained by evaluating the element model exactly at sampled (u, v, r) and projecting
    onto the planar BASIS (cross terms |v|r, |r|v, r|r| in Y, v|v| in N appear naturally).
"""
from __future__ import annotations

import numpy as np

from hydroid_research.gen import geom
from hydroid_research.gen.geom import gtype, G, mass_props, myring_table, wigley_section, hull_block_coef, hull_displacement, \
    hull_waterplane, hull_wetted_area, allocation6

NU = 1.0e-6
_GL_X, _GL_W = np.polynomial.legendre.leggauss(160)
_GL_U = 0.5 * (_GL_X + 1.0)
_GL_WU = 0.5 * _GL_W


# --------------------------------------------------------------------------------------------------------------- #
# Lamb ellipsoid
# --------------------------------------------------------------------------------------------------------------- #
def lamb_abc(a, b, c):
    """alpha0, beta0, gamma0 = abc * int_0^inf dl / ((s^2 + l) Delta), s = a, b, c."""
    m = max(a, b, c)
    # l = m^2 (u/(1-u))^2, dl = m^2 2u/(1-u)^3 du
    u = _GL_U
    lam = m * m * (u / (1 - u)) ** 2
    dl = m * m * 2 * u / (1 - u) ** 3
    Dl = np.sqrt((a * a + lam) * (b * b + lam) * (c * c + lam))
    base = a * b * c * dl * _GL_WU / Dl
    return (np.sum(base / (a * a + lam)), np.sum(base / (b * b + lam)), np.sum(base / (c * c + lam)))


def ellipsoid_added_mass(a, b, c, rho):
    """Diagonal 6 added-mass terms of an ellipsoid with semi-axes a (x), b (y), c (z)."""
    al, be, ga = lamb_abc(a, b, c)
    V = 4.0 / 3.0 * np.pi * a * b * c
    tr = [al / (2 - al), be / (2 - be), ga / (2 - ga)]

    def rot(p, q, gp, gq):            # rotation about the axis normal to semi-axes p, q
        num = (p * p - q * q) ** 2 * (gq - gp)
        den = 2 * (p * p - q * q) + (p * p + q * q) * (gp - gq)
        if abs(p - q) < 1e-9 * max(p, q) or abs(den) < 1e-15:
            return 0.0
        return rho * V / 5.0 * num / den

    return np.array([rho * V * tr[0], rho * V * tr[1], rho * V * tr[2],
                     rot(b, c, be, ga), rot(c, a, ga, al), rot(a, b, al, be)])


def _prim_ellipsoid(p):
    """Equal-volume ellipsoid semi-axes (body axes) of a primitive."""
    if p.kind == "sph":
        return np.full(3, p.dims[0])
    if p.kind == "box":
        # planform-area-equal ellipse in the two largest dimensions, third semi-axis keeps the volume
        e = np.asarray(p.dims, float)
        o = np.argsort(e)
        s = e / 2 * np.sqrt(4 / np.pi)
        s[o[0]] = 3 * np.prod(e) / (4 * np.pi * s[o[1]] * s[o[2]])
        return s
    r, L = p.dims
    s = np.full(3, r)
    s[p.axis] = L / 2
    return s * 1.5 ** (1 / 3)


# --------------------------------------------------------------------------------------------------------------- #
# Hoerner component drag
# --------------------------------------------------------------------------------------------------------------- #
_KAPPA_LD = np.array([1.0, 2.0, 5.0, 10.0, 20.0, 40.0])
_KAPPA = np.array([0.55, 0.58, 0.62, 0.68, 0.74, 0.82])


def _cd_component(p, j):
    """(Cd, frontal area, shape factor) of a primitive for flow along body axis j (Hoerner build-up)."""
    e = p.extents()
    o = [k for k in range(3) if k != j]
    A = e[o[0]] * e[o[1]]
    if p.kind == "sph":
        return 0.47, A, np.pi / 4
    if p.kind == "cyl":
        r, L = p.dims
        if j == p.axis:
            cd = float(np.interp(L / (2 * r), [0.5, 1, 2, 4, 8], [1.15, 0.90, 0.85, 0.87, 0.99]))
            if p.end == "dome":
                cd *= 0.6
            return cd, A, np.pi / 4
        return 1.1 * float(np.interp(L / (2 * r), _KAPPA_LD, _KAPPA)), A, 1.0
    l = e[j]
    w = np.sqrt(A)
    ar = max(e[o[0]], e[o[1]]) / max(min(e[o[0]], e[o[1]]), 1e-6)
    cd_plate = float(np.interp(ar, [1, 5, 10, 20, 50], [1.18, 1.2, 1.3, 1.5, 1.9]))
    cd = float(np.interp(l / w, [0.0, 0.05, 0.5, 1.0, 2.0, 4.0], [cd_plate, cd_plate, 1.15, 1.05, 0.9, 0.85]))
    if p.porosity > 0:
        cd *= (1 - p.porosity) ** 1.5
    return cd, A, 1.0


def shielded_cda(prims, j, sign=1, n=72, eta=0.4):
    """Per-primitive shielded CdA for flow along body axis j coming from the +j side (sign=+1: body moves +j).
    Frontal plane rasterised; a cell already covered by an upstream part gives eta x Cd (Hoerner tandem shielding)."""
    wet = [p for p in prims if p.wet]
    o = [k for k in range(3) if k != j]
    lo, hi = geom.bounding_box(wet)
    xs = np.linspace(lo[o[0]], hi[o[0]], n + 1)
    ys = np.linspace(lo[o[1]], hi[o[1]], n + 1)
    cx, cy = 0.5 * (xs[:-1] + xs[1:]), 0.5 * (ys[:-1] + ys[1:])
    dA = (xs[1] - xs[0]) * (ys[1] - ys[0])
    covered = np.zeros((n, n), bool)
    order = sorted(range(len(wet)), key=lambda i: -sign * wet[i].pos[j])
    out = np.zeros(len(wet))
    for i in order:
        p = wet[i]
        cd, A, shape = _cd_component(p, j)
        e = p.extents() / 2
        c = np.asarray(p.pos, float)
        mx = (cx >= c[o[0]] - e[o[0]]) & (cx <= c[o[0]] + e[o[0]])
        my = (cy >= c[o[1]] - e[o[1]]) & (cy <= c[o[1]] + e[o[1]])
        cells = np.outer(mx, my)
        ncell = cells.sum()
        if ncell == 0:          # thinner than a cell: unshielded
            out[i] = cd * A * shape
            continue
        free = (cells & ~covered).sum()
        frac_free = free / ncell
        out[i] = cd * A * shape * (frac_free + eta * (1 - frac_free))
        covered |= cells
    return wet, out


def _fit_lin_quad(Us, F):
    """Non-negative least squares F = d1 U + d2 U^2 over the speed grid."""
    A = np.stack([Us, Us ** 2], 1)
    sol, *_ = np.linalg.lstsq(A, F, rcond=None)
    if sol[0] < 0:
        return 0.0, float(np.sum(F * Us ** 2) / np.sum(Us ** 4))
    if sol[1] < 0:
        return float(np.sum(F * Us) / np.sum(Us ** 2)), 0.0
    return float(sol[0]), float(sol[1])


def _form_force(U, cda, rho):
    """Quadratic form drag with a low-Re correction, Re on sqrt(CdA)."""
    ell = np.sqrt(max(cda, 1e-8))
    Re = np.maximum(U * ell / NU, 50.0)
    return 0.5 * rho * cda * U ** 2 * (1 + 8.0 / np.sqrt(Re))


def _blasius(U, swet, length, rho):
    Re = np.maximum(U * length / NU, 50.0)
    return 0.5 * rho * U ** 2 * swet * 1.328 / np.sqrt(Re)


def _ps_cf(Re):
    Re = np.maximum(Re, 1e4)
    return 0.455 / np.log10(Re) ** 2.58 - 1700.0 / Re


def _ittc(Re):
    return 0.075 / (np.log10(np.maximum(Re, 1e4)) - 2) ** 2


# --------------------------------------------------------------------------------------------------------------- #
# Thrust (truth)
# --------------------------------------------------------------------------------------------------------------- #
def thrust_truth(d, cg, catalog):
    n = len(d.thrusters)
    fmax, fmin, tc, db = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    wet = [p for p in d.prims if p.wet and p.role != "thruster"]
    for i, t in enumerate(d.thrusters):
        c = catalog[t.model]
        D = t.prop_d or c["D"]
        nrev = c["n_nom"] * (d.voltage / c["V_nom"]) ** 0.6
        if t.prop_d:
            nrev *= c["D"] / D                      # constant tip speed for grammar-scaled propellers
        Tf = c["Kt0"] * d.rho * nrev ** 2 * D ** 4
        Tr = c["Kt_rev"] * d.rho * nrev ** 2 * D ** 4
        pos, dirv = np.asarray(t.pos, float), np.asarray(t.dir, float)

        def blocked(sgn):
            hits = 0
            for p in wet:
                rel = np.asarray(p.pos, float) - pos
                along = -sgn * rel @ dirv           # jet goes opposite to thrust
                perp = np.linalg.norm(rel - (rel @ dirv) * dirv)
                if 0 < along < 3 * D + 0.5 * np.max(p.extents()) and perp < D + 0.5 * np.max(p.extents()):
                    hits += 1
            return min(0.02 + 0.05 * hits, 0.25)

        if gtype(d) == "rev":
            tf_, tr_ = 0.10, 0.15
        elif gtype(d) == "hull":
            tf_ = tr_ = 0.06
            vent = float(np.clip(t.depth / max(D, 1e-3), 0.0, 1.5))
            vf = 1.0 if vent >= 1.0 else max(0.4, np.sqrt(vent))
            Tf, Tr = Tf * vf, Tr * vf
        else:
            tf_, tr_ = blocked(+1), blocked(-1)
        fmax[i] = Tf * (1 - tf_) * t.health * t.limit
        fmin[i] = -Tr * (1 - tr_) * t.health * t.limit
        tc[i] = c["tau"] * np.sqrt(c["V_nom"] / d.voltage)
        db[i] = c["db"] * fmax[i]
    return fmax, fmin, tc, db


# --------------------------------------------------------------------------------------------------------------- #
# Element model: list of (pos(3), CdA(3), d1(3)) evaluated exactly for L1 projections
# --------------------------------------------------------------------------------------------------------------- #
def element_forces(elems, nu6, rho):
    """Body-frame damping wrench (6,) of quadratic+linear point elements for velocity nu6 (about the CG)."""
    F = np.zeros(6)
    v, w = nu6[:3], nu6[3:]
    for pos, cda, d1 in elems:
        ve = v + np.cross(w, pos)
        f = -0.5 * rho * cda * np.abs(ve) * ve - d1 * ve
        F[:3] += f
        F[3:] += np.cross(pos, f)
    return F


def element_diag(elems, rho):
    """Diagonal quadratic (Dq) and linear (Dl) damping implied by the elements (pure unit motion in each DOF)."""
    q_only = [(p, c, np.zeros(3)) for p, c, _ in elems]
    l_only = [(p, np.zeros(3), l) for p, _, l in elems]
    Dq, Dl = np.zeros(6), np.zeros(6)
    for k in range(6):
        nu = np.zeros(6)
        nu[k] = 1.0
        Dq[k] = -element_forces(q_only, nu, rho)[k]
        Dl[k] = -element_forces(l_only, nu, rho)[k]
    return Dq, Dl


# --------------------------------------------------------------------------------------------------------------- #
# Family-specific truth
# --------------------------------------------------------------------------------------------------------------- #
def _rov(d, mp, catalog):
    rho, cg = d.rho, mp["cg"]
    Ma = np.zeros((6, 6))
    for p in d.prims:
        if not p.wet:
            continue
        s = _prim_ellipsoid(p)
        loc = ellipsoid_added_mass(s[0], s[1], s[2], rho)
        f = (1 - p.porosity) ** 2
        Ma += geom.transfer(np.diag(loc * f), np.asarray(p.pos, float) - cg)
    Ma = 0.5 * (Ma + Ma.T)
    # shielded CdA per part, averaged over +/- flow, per axis; linear part from Blasius + low-Re correction
    wet = [p for p in d.prims if p.wet]
    cda = np.zeros((len(wet), 3))
    for j in range(3):
        _, a = shielded_cda(d.prims, j, +1)
        _, b = shielded_cda(d.prims, j, -1)
        cda[:, j] = 0.5 * (a + b)
    Us = np.linspace(0.02, 1.0, 30)
    elems = []
    for i, p in enumerate(wet):
        e = p.extents()
        q2, q1 = np.zeros(3), np.zeros(3)
        for j in range(3):
            o = [k for k in range(3) if k != j]
            swet = 2 * (e[o[0]] * e[j] + e[o[1]] * e[j])           # faces parallel to the flow
            F = _form_force(Us, cda[i, j], rho) + _blasius(Us, swet, max(e[j], 0.01), rho)
            q1[j], dq = _fit_lin_quad(Us, F)
            q2[j] = dq / (0.5 * rho)
        elems.append((np.asarray(p.pos, float) - cg, q2, q1))
    return Ma, elems, {}


def _torpedo(d, mp, catalog):
    rho, cg = d.rho, mp["cg"]
    h = d.hull
    x, r = myring_table(h, 401)
    x = x - cg[0]
    L = h["a"] + h["b"] + h["c"]
    D = h["d"]
    V = mp["V"]
    # sway strip with fins (vertical fins act in sway, horizontal in heave; X fins in both at 1/2 projection)
    a22 = rho * np.pi * r ** 2
    a33 = a22.copy()
    roll = np.zeros_like(x)
    for f in d.fins:
        xf = f.pos[0] - cg[0]
        on = (x <= xf + 0.25 * f.chord) & (x >= xf - 0.75 * f.chord)
        rr = r[on]
        st = rr + f.span
        sec2 = rho * np.pi * (st ** 2 - rr ** 2 + rr ** 4 / st ** 2)
        extra = np.clip(sec2 - rho * np.pi * rr ** 2, 0, None) / 2       # per fin (two fins make a section)
        if f.orient == "v":
            a22[on] += extra
        elif f.orient == "h":
            a33[on] += extra
        else:
            a22[on] += 0.5 * extra
            a33[on] += 0.5 * extra
        roll[on] += rho * (2 / np.pi) * st ** 4 / 4                      # per fin, Blevins cruciform / 4
    dx = np.abs(np.gradient(x))
    A11 = axisym_added_mass(x, r, rho, n_panels=80)                 # ring-source panel method on the actual Myring profile
    Ma = np.zeros((6, 6))
    Ma[0, 0] = A11
    Ma[1, 1] = np.sum(a22 * dx)
    Ma[2, 2] = np.sum(a33 * dx)
    Ma[3, 3] = np.sum(roll * dx)
    Ma[4, 4] = np.sum(a33 * x ** 2 * dx)
    Ma[5, 5] = np.sum(a22 * x ** 2 * dx)
    Ma[1, 5] = Ma[5, 1] = np.sum(a22 * x * dx)
    Ma[2, 4] = Ma[4, 2] = -np.sum(a33 * x * dx)
    # ---- damping ----
    LD = L / D
    eta = float(np.interp(LD, [4, 8, 12, 20], [0.60, 0.65, 0.70, 0.75]))
    cdc = 1.1 * eta
    swet = np.sum(2 * np.pi * r * dx)
    ff = 1 + 1.5 * (D / L) ** 1.5 + 7 * (D / L) ** 3
    Us = np.linspace(0.05, 2.5, 40)
    Fx = 0.5 * rho * Us ** 2 * swet * _ps_cf(Us * L / NU) * ff
    S_fin_v = S_fin_h = 0.0
    xf_m, rf_m, sp_m, ch_m, ar_m = 0.0, 0.0, 0.0, 0.0, 0.0
    for f in d.fins:
        S = f.span * f.chord
        Fx = Fx + 2 * 0.5 * rho * Us ** 2 * S * _ps_cf(Us * f.chord / NU) * (1 + 2 * f.thickness + 60 * f.thickness ** 4)
        pv = 1.0 if f.orient == "v" else (0.0 if f.orient == "h" else 0.5)
        S_fin_v += pv * S
        S_fin_h += (1 - pv) * S
        if pv > 0 or not xf_m:      # yaw-plane lift parameters from vertical-plane fins (wings are 'h')
            xf_m = f.pos[0] - cg[0]
            rf_m = float(np.interp(f.pos[0], (x + cg[0])[::-1], r[::-1]))
            sp_m, ch_m = f.span, f.chord
    for p in d.prims:
        if p.role == "appendage":
            Fx = Fx + 0.5 * rho * Us ** 2 * 0.8 * p.extents()[1] * p.extents()[2]
    d1u, d2u = _fit_lin_quad(Us, Fx)
    # fin lift slope (Whicker-Fehlner), effective AR doubled by the body (reflection plane), interference
    ar_eff = 2 * sp_m / max(ch_m, 1e-6)
    cla = 1.8 * np.pi * ar_eff / (1.8 + np.sqrt(ar_eff ** 2 + 4))
    kwb = 1 + rf_m / max(rf_m + sp_m, 1e-6)
    kf_v = 0.5 * rho * kwb * cla * S_fin_v
    # viscous body lift (linear part), acting aft of mid-length
    yuv_b = -0.5 * rho * 0.10 * L * D
    xcp = -0.1 * L
    lift = {(1, "uv"): -kf_v + yuv_b, (1, "ur"): -kf_v * xf_m + yuv_b * xcp,
            (2, "uv"): -kf_v * xf_m + yuv_b * xcp, (2, "ur"): -kf_v * xf_m ** 2 + yuv_b * xcp ** 2}
    mov = [f for f in d.fins if f.movable and f.orient in ("v", "x")]
    S_mov = sum(f.span * f.chord * (1.0 if f.orient == "v" else 0.5) for f in mov)
    Gd = np.array([0.0, 0.5 * rho * kwb * cla * S_mov, xf_m * 0.5 * rho * kwb * cla * S_mov])
    # elements: strips with cross-flow CdA in y and z, axial element at CG; fins as plates in cross-flow
    elems = []
    w2 = cdc * 2 * r * dx
    vs = np.linspace(0.01, 0.4, 20)
    for xi, wi, ri in zip(x[::8], np.add.reduceat(w2, np.arange(0, len(x), 8)), r[::8]):
        lin = _fit_lin_quad(vs, _form_force(vs, wi, rho) - 0.5 * rho * wi * vs ** 2)[0]
        elems.append((np.array([xi, 0.0, 0.0]), np.array([0.0, wi, wi]), np.array([0.0, lin, lin])))
    elems.append((np.zeros(3), np.array([d2u / (0.5 * rho), 0.0, 0.0]), np.array([d1u, 0.0, 0.0])))
    if d.fins:
        elems.append((np.array([xf_m, 0.0, 0.0]), np.array([0.0, 1.17 * S_fin_v, 1.17 * S_fin_h]), np.zeros(3)))
        # roll damping of fins as plates rotating about x
        kp = sum(0.5 * rho * 1.17 * f.chord * ((0.5 * D + f.span) ** 4 - (0.5 * D) ** 4) / 4 for f in d.fins)
    else:
        kp = 0.0
    extra = dict(lift=lift, Gd=Gd, roll_q=kp, cla=cla, U_fit=Us)
    return Ma, elems, extra


def _lewis_c(H0, sigma):
    sigma = float(np.clip(sigma, 0.55, 0.95))
    H0 = float(np.clip(H0, 0.2, 5.0))
    k = (H0 - 1) / (H0 + 1)
    C1 = (3 + 4 * sigma / np.pi) + (1 - 4 * sigma / np.pi) * k * k
    C1 = min(C1, 4.5)
    a3 = (-C1 + 3 + np.sqrt(9 - 2 * C1)) / C1
    a1 = k * (1 + a3)
    return ((1 + a1) ** 2 + 3 * a3 ** 2) / (1 + a1 + a3) ** 2


_HOERNER_B2T = np.array([0.05, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0])
_HOERNER_CD = np.array([1.96, 1.93, 1.20, 0.96, 0.83, 0.72, 0.65, 0.59, 0.56])


def holtrop_form_factor(L, B, T, V, Cp):
    LR = L * (1 - Cp)
    return 0.93 + 0.487118 * (B / L) ** 1.06806 * (T / L) ** 0.46106 * (L / LR) ** 0.121563 * \
        (L ** 3 / V) ** 0.36486 * (1 - Cp) ** -0.604247


def holtrop_rw(U, L, B, T, V, Cp, Cwp, rho, CM=0.9):
    """Holtrop & Mennen (1984) wave resistance (no bulb, no transom): R_Wa for Fn <= 0.4, R_Wb for Fn >= 0.55 and
    Holtrop's linear interpolation in between. Extrapolated beyond the fitted hull range for slender demihulls."""
    U = np.atleast_1d(np.asarray(U, float))
    Fn = np.maximum(U / np.sqrt(G * L), 0.05)
    BL = B / L
    c7 = BL if 0.11 < BL < 0.25 else (0.229577 * BL ** (1 / 3) if BL <= 0.11 else 0.5 - 0.0625 * L / B)
    LR = L * (1 - Cp)
    iE = 1 + 89 * np.exp(-(L / B) ** 0.80856 * (1 - Cwp) ** 0.30484 * (1 - Cp) ** 0.6367 * (LR / B) ** 0.34574 *
                         (100 * V / L ** 3) ** 0.16302)
    iE = min(iE, 85.0)
    c1 = 2223105 * c7 ** 3.78613 * (T / B) ** 1.07961 * (90 - iE) ** -1.37565
    lam = 1.446 * Cp - 0.03 * L / B if L / B < 12 else 1.446 * Cp - 0.36
    c16 = 8.07981 * Cp - 13.8673 * Cp ** 2 + 6.984388 * Cp ** 3 if Cp < 0.8 else 1.73014 - 0.7067 * Cp
    m1 = 0.0140407 * L / T - 1.75254 * V ** (1 / 3) / L - 4.79323 * B / L - c16
    c15 = -1.69385
    c17 = 6919.3 * CM ** -1.3346 * (V / L ** 3) ** 2.00977 * max(L / B - 2, 0.5) ** 1.40692
    m3 = -7.2035 * BL ** 0.326869 * (T / B) ** 0.605375
    m4 = lambda f: c15 * 0.4 * np.exp(-0.034 * f ** -3.29)
    Rwa = lambda f: c1 * V * rho * G * np.exp(m1 * f ** -0.9 + m4(f) * np.cos(lam * f ** -2))
    Rwb = lambda f: c17 * V * rho * G * np.exp(m3 * f ** -0.9 + m4(f) * np.cos(lam * f ** -2))
    out = np.where(Fn <= 0.4, Rwa(Fn), np.where(Fn >= 0.55, Rwb(Fn),
                                                Rwa(0.4) + (20 * Fn - 8) * (Rwb(0.55) - Rwa(0.4)) / 3))
    return out


def axisym_added_mass(x, r, rho, n_panels=60, n_theta=48):
    """Axial added mass of a body of revolution by a ring-source panel method (Hess & Smith 1967 style, constant
    strength per band, bands split into n_theta flat sub-elements; the self element uses the analytic rectangle
    potential 2a asinh(b/a) + 2b asinh(a/b) and the sheet jump sigma/2). x: stations (+ forward), r: radii.
    Independent of Lamb's ellipsoid formulas (validated against them for spheroids in tests)."""
    # resample by arc length
    s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(r)))]
    sn = np.linspace(0, s[-1], n_panels + 1)
    xn, rn = np.interp(sn, s, x), np.interp(sn, s, r)
    xc, rc = 0.5 * (xn[1:] + xn[:-1]), 0.5 * (rn[1:] + rn[:-1])
    dxp, drp = np.diff(xn), np.diff(rn)
    w = np.hypot(dxp, drp)
    keep = rc > 1e-6
    xc, rc, dxp, drp, w = xc[keep], rc[keep], dxp[keep], drp[keep], w[keep]
    N = len(xc)
    # outward normal in the meridian plane (x, r): tangent (dx, dr) -> normal (dr, -dx)/w, sign so n_r >= 0 mid-body
    nx, nr = drp / w, -dxp / w
    if np.sum(nr * rc) < 0:
        nx, nr = -nx, -nr
    th = (np.arange(n_theta) + 0.5) * 2 * np.pi / n_theta
    # sub-element centres of every band
    Px = np.repeat(xc, n_theta)
    Py = np.outer(rc, np.cos(th)).ravel()
    Pz = np.outer(rc, np.sin(th)).ravel()
    dA = np.repeat(w * 2 * np.pi * rc / n_theta, n_theta)
    # control points: theta = th[0] sub-element of each band
    Cx, Cy, Cz = xc, rc * np.cos(th[0]), rc * np.sin(th[0])
    Nx, Ny, Nz = nx, nr * np.cos(th[0]), nr * np.sin(th[0])
    Rx = Cx[:, None] - Px[None, :]
    Ry = Cy[:, None] - Py[None, :]
    Rz = Cz[:, None] - Pz[None, :]
    R = np.sqrt(Rx ** 2 + Ry ** 2 + Rz ** 2)
    self_idx = np.arange(N) * n_theta
    R[np.arange(N), self_idx] = np.inf
    vn = (Rx * Nx[:, None] + Ry * Ny[:, None] + Rz * Nz[:, None]) / (4 * np.pi * R ** 3) * dA[None, :]
    ph = -dA[None, :] / (4 * np.pi * R)
    An = vn.reshape(N, N, n_theta).sum(2) + 0.5 * np.eye(N)
    a_, b_ = w, 2 * np.pi * rc / n_theta
    self_phi = -(2 * a_ * np.arcsinh(b_ / a_) + 2 * b_ * np.arcsinh(a_ / b_)) / (4 * np.pi) / 2
    Ap = ph.reshape(N, N, n_theta).sum(2) + np.diag(self_phi)
    sigma = np.linalg.solve(An, nx)            # body moving with unit speed along +x
    phi = Ap @ sigma
    return float(-rho * np.sum(phi * nx * w * 2 * np.pi * rc))


def _asv(d, mp, catalog):
    rho, cg = d.rho, mp["cg"]
    hulls = d.hull["hulls"]
    Ma = np.zeros((6, 6))
    elems = []
    lift = {(1, "uv"): 0.0, (1, "ur"): 0.0, (2, "uv"): 0.0, (2, "ur"): 0.0}
    Lmax = max(h["L"] for h in hulls)
    Us = np.linspace(0.05, 1.1 * np.sqrt(G * Lmax), 60)
    Rx = np.zeros_like(Us)
    yspan = max(abs(h["y"]) for h in hulls)
    A11s = []
    for h in hulls:
        L, B, T = h["L"], h["B"], h["T"]
        V = hull_displacement(h)
        CB = hull_block_coef(h)
        sigma = h["q"] / (h["q"] + 1)
        Cp = h["p"] / (h["p"] + 1)
        Cwp = Cp
        xs = np.linspace(-L / 2, L / 2, 81)
        dx = xs[1] - xs[0]
        b = 0.5 * B * np.clip(1 - np.abs(2 * xs / L) ** h["p"], 0, None)
        a22 = np.array([rho * np.pi * T ** 2 / 2 * _lewis_c(T / max(bi, 1e-4), sigma) if bi > 1e-4 else 0.0 for bi in b])
        a33 = np.array([rho * np.pi * bi ** 2 / 2 * _lewis_c(bi / T, sigma) for bi in b])
        semi = np.sqrt(2 * V / (4 / 3 * np.pi * L / 2))
        A11 = 0.5 * ellipsoid_added_mass(L / 2, semi, semi, rho)[0]
        A11s.append(A11)
        xr = xs - cg[0]
        yh = h["y"] - cg[1]
        loc = np.zeros((6, 6))
        loc[0, 0] = A11
        loc[1, 1] = np.sum(a22) * dx
        loc[2, 2] = np.sum(a33) * dx
        loc[3, 3] = np.sum(a33 * (0.25 * b ** 2)) * dx + np.sum(a22 * (0.4 * T) ** 2) * dx
        loc[4, 4] = np.sum(a33 * xr ** 2) * dx
        loc[5, 5] = np.sum(a22 * xr ** 2) * dx
        loc[1, 5] = loc[5, 1] = np.sum(a22 * xr) * dx
        loc[2, 4] = loc[4, 2] = -np.sum(a33 * xr) * dx
        # hull offset in y: surge/heave of the hull couple into yaw/roll (transfer of the translational part)
        S = np.zeros((6, 6))
        S[0, 5] = S[5, 0] = -A11 * yh
        S[5, 5] = A11 * yh ** 2
        S[2, 3] = S[3, 2] = loc[2, 2] * yh
        S[3, 3] = loc[2, 2] * yh ** 2
        Ma += loc + S
        # resistance
        Sw = hull_wetted_area(h)
        k1 = holtrop_form_factor(L, B, T, V, Cp) - 1
        beta = 1.0 if abs(h["y"]) < 1e-9 else float(np.clip(1 + 0.25 / max(2 * abs(h["y"]) / L, 0.1), 1.0, 1.6))
        Rf = 0.5 * rho * Us ** 2 * Sw * _ittc(Us * L / NU) * (1 + beta * k1)
        Rw = holtrop_rw(Us, L, B, T, V, Cp, Cwp, rho, CM=sigma)
        Rh = Rf + Rw
        Rx += Rh
        op = Us <= (1.0 if len(hulls) > 1 else 0.7) * np.sqrt(G * Lmax)     # fit over the operating range only
        d1h, d2h = _fit_lin_quad(Us[op], Rh[op])
        # cross-flow strips (sway/yaw), Hoerner 2-D Cd(B/2T); hull surge element at its own y
        cd2 = float(np.interp(B / (2 * T), _HOERNER_B2T, _HOERNER_CD))
        vs = np.linspace(0.01, 0.4, 20)
        for xi in np.linspace(-L / 2 + L / 20, L / 2 - L / 20, 10):
            wi = cd2 * T * L / 10
            lin = _fit_lin_quad(vs, _form_force(vs, wi, rho) - 0.5 * rho * wi * vs ** 2)[0]
            elems.append((np.array([xi - cg[0], yh, 0.0]), np.array([0.0, wi, 0.0]), np.array([0.0, lin, 0.0])))
        elems.append((np.array([0.0, yh, 0.0]), np.array([d2h / (0.5 * rho), 0.0, 0.0]), np.array([d1h, 0.0, 0.0])))
        # Hull lift: slender-body theory with vortex shedding at the aft separation station (Newman 1977, Marine
        # Hydrodynamics ch. 7): Y = -U a22(x_s) (v + x_s r), N = x_s Y. a22 from this chain's Lewis sections; x_s is
        # the most aft station whose half-breadth is >= 60% of the maximum (assumed separation criterion). This is
        # independent of the prior's regression (Clarke 1983, whose core is the Jones low-AR term pi T^2).
        bmax = b.max()
        aft = np.where((xs < 0) & (b >= 0.6 * bmax))[0]
        js = aft[0] if len(aft) else int(np.argmax(b))
        a22s = a22[js]
        x_s = xs[js] - cg[0]
        lift[(1, "uv")] += -a22s
        lift[(1, "ur")] += -a22s * x_s
        lift[(2, "uv")] += -a22s * x_s
        lift[(2, "ur")] += -a22s * x_s ** 2
    Ma = 0.5 * (Ma + Ma.T)
    # hydrostatics
    V = mp["V"]
    IT = IL = Aw_t = 0.0
    for h in hulls:
        Aw, it, il = hull_waterplane(h)
        IT += it + Aw * (h["y"] - cg[1]) ** 2
        IL += il
        Aw_t += Aw
    zB = mp["cb"][2]
    GMT = cg[2] - zB + IT / V
    GML = cg[2] - zB + IL / V
    Gm = np.diag([0, 0, rho * G * Aw_t, rho * G * V * GMT, rho * G * V * GML, 0])
    d1u, d2u = _fit_lin_quad(Us, Rx)
    extra = dict(lift=lift, Gd=None, G=Gm, GMT=GMT, GML=GML, Rx=Rx, U_fit=Us, Fn_cap=(1.0 if len(hulls) > 1 else 0.7) * np.sqrt(G * Lmax),
                 surge_fit=(d1u, d2u))
    return Ma, elems, extra


# --------------------------------------------------------------------------------------------------------------- #
def coefficients(d, catalog):
    """Truth coefficients of a design (see coeffs.assemble for the output layout)."""
    mp = mass_props(d.prims)
    if gtype(d) == "parts":
        Ma, elems, extra = _rov(d, mp, catalog)
    elif gtype(d) == "rev":
        Ma, elems, extra = _torpedo(d, mp, catalog)
    else:
        Ma, elems, extra = _asv(d, mp, catalog)
    Dq, Dl = element_diag(elems, d.rho)
    if gtype(d) == "rev":
        Dq[3] += extra["roll_q"]
        Dl[3] += 0.1 * extra["roll_q"]
    if gtype(d) == "hull":
        Gm = extra["G"]
        Mt = mp["m"] + Ma[2, 2]
        Dl[2] = 2 * 0.25 * np.sqrt(Gm[2, 2] * Mt)
        Dl[3] = 2 * 0.08 * np.sqrt(max(Gm[3, 3], 0) * (mp["I"][0, 0] + Ma[3, 3]))
        Dl[4] = 2 * 0.25 * np.sqrt(max(Gm[4, 4], 0) * (mp["I"][1, 1] + Ma[4, 4]))
    fmax, fmin, tc, db = thrust_truth(d, mp["cg"], catalog)
    return dict(chain="truth", m=mp["m"], I=mp["I"], cg=mp["cg"], cb=mp["cb"], V=mp["V"], Ma=Ma, Dl=Dl, Dq=Dq,
                lift=extra.get("lift", {}), Gd=extra.get("Gd"), G=extra.get("G"), elems=elems, fmax=fmax, fmin=fmin,
                tc=tc, db=db, extra={k: v for k, v in extra.items() if k not in ("lift", "Gd", "G")})
