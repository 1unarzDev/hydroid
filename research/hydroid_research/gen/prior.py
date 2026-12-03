"""HydroGen PRIOR chain (L0): what an identifier may know from geometry, with stated uncertainty.

Implemented independently of truth.py (no imports from it, different references and coarser geometry):
the prior sees only envelope dimensions, displaced volume, weighed mass, part counts and datasheet facts.
It never sees thruster health, per-part layout for drag, shielding, Kt curves or hull section shapes.

References used here (and NOT in truth.py):
  * Rigid body: weighed mass exact; inertia from radius-of-gyration rules (Fossen 2021 §3.3 / PythonVehicleSimulator
    conventions: R66 = R55 = 0.25 L, R44 = 0.4 B for ASVs; uniform box for open frames; cylinder for torpedoes).
  * Added mass
      - Open frame: DNV-RP-H103 (2011) Table A-2 rectangular-block coefficients on the bounding box (power-law fit of
        the table), scaled by the solid volume fraction phi (Eidsvik-style "parts fill the box" scaling).
      - Torpedo: Blevins (1979) Table 14-1 spheroid axial coefficient vs L/D on the ENVELOPE spheroid (as Prestero
        2001 does); transverse: displaced volume x Blevins transverse spheroid coefficient (end-corrected), plus
        fins as DNV flat plates; rotational: Blevins/Imlay k'(L/D) on the fluid spheroid inertia.
      - Ship-like hulls: Clarke, Gedling & Hine (1983) regressions for Yvdot, Yrdot, Nvdot, Nrdot (and linear
        derivatives Yv, Yr, Nv, Nr); Soding (1982) Xudot = -2.7 rho V^(5/3) / L^2; heave/roll/pitch from the Otter
        rules (Fossen 2021: 1.0 m, 0.2 Ix, 0.8 Iy).
  * Damping
      - Open frame: one bluff block, DNV-RP-C205 Cd = 1.1 on the envelope frontal area x phi^(2/3); rotation from
        the box-face integral; linear term = quadratic x U_x (crossover speed rule, U_x = 0.15 m/s).
      - Torpedo: ITTC-57 friction at one cruise Re with the Raymer/DATCOM fuselage form factor
        1 + 60/f^3 + 0.0025 f on an ENVELOPE wetted area (0.75 pi D L); Prestero cross-flow Cdc = 1.1 on an envelope
        planform; body lift c_ydbeta = 1.2 on D^2 at x_cp = -0.15 L (Prestero/Hoerner); fins Helmbold lift slope on
        the geometric aspect ratio, no body interference.
      - Ship-like hulls: ITTC-57 at Fn = 0.25 with constant 1 + k = 1.2, no wave resistance; Denny-Mumford wetted area
        S = 1.7 L T + V/T; cross-flow Cd = 1.0 (Faltinsen constant); Clarke linear derivatives.
  * Thrust: actuator-disk momentum theory from rated electrical power, T = (eta P)^(2/3) (2 rho A)^(1/3), eta = 0.32,
    P ~ V^2 (ohmic), datasheet reverse ratio, healthy assumed; lag = datasheet class.
Each coefficient group carries a log-normal standard deviation ``sigma`` (the prior's stated uncertainty).
"""
from __future__ import annotations

import numpy as np

from hydroid_research.gen.geom import gtype

G = 9.81
SIGMA = dict(m=0.0, I=0.15, Ma_t=0.30, Ma_r=0.45, Dq=0.55, Dl=1.0, lift=0.35, thrust=0.25, tc=0.4)
SIGMA_FAMILY = {"torpedo": dict(Ma_t=0.15, Ma_r=0.25, Dq=0.40, lift=0.30),
                "mono": dict(Ma_t=0.30, lift=0.30, Dq=0.45), "multi": dict(Ma_t=0.35, lift=0.40, Dq=0.50)}

_BLEVINS_LD = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0])
_BLEVINS_AX = np.array([0.500, 0.305, 0.209, 0.156, 0.122, 0.082, 0.059, 0.045, 0.029, 0.021, 0.011])
_BLEVINS_TR = np.array([0.500, 0.621, 0.702, 0.763, 0.803, 0.860, 0.895, 0.918, 0.945, 0.960, 0.978])
_KPRIME = np.array([0.0, 0.094, 0.240, 0.367, 0.465, 0.608, 0.701, 0.764, 0.840, 0.883, 0.940])


def _envelope(d):
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    for p in d.prims:
        if not p.wet:
            continue
        if p.kind == "box":
            e = np.asarray(p.dims, float)
        elif p.kind == "sph":
            e = np.full(3, 2 * p.dims[0])
        else:
            e = np.full(3, 2 * p.dims[0])
            e[p.axis] = p.dims[1]
        c = np.asarray(p.pos, float)
        lo, hi = np.minimum(lo, c - e / 2), np.maximum(hi, c + e / 2)
    return hi - lo


def _weighed(d):
    m = sum(p.mass for p in d.prims)
    V = sum(p.disp for p in d.prims)
    return m, V


def _block_ma(lf, lw, rho, Vbox):
    """DNV-RP-H103 Table A-2 rectangular block, power-law fit: Ca(lf/lw) on the box volume; thin-plate limit
    rho * lw^2 (0.455 lw + 0.225 lf) for lf < lw (square plate Ca = 0.579 on pi/4 a^3)."""
    r = lf / lw
    if r >= 1:
        return 0.68 * r ** -0.95 * rho * Vbox
    return rho * lw ** 2 * (0.455 * lw + 0.225 * lf)


def _momentum_thrust(d, catalog):
    n = len(d.thrusters)
    fmax, fmin, tc = np.zeros(n), np.zeros(n), np.zeros(n)
    for i, t in enumerate(d.thrusters):
        c = catalog[t.model]
        D = t.prop_d or c["D"]
        P = c["P_e"] * (d.voltage / c["V_nom"]) ** 2
        if t.model == "auv_prop":
            P *= (D / c["D"]) ** 2
        A = np.pi * D * D / 4
        T = (0.32 * P) ** (2 / 3) * (2 * d.rho * A) ** (1 / 3)
        T *= t.limit                                # configured cap is known; health is not
        fmax[i], fmin[i], tc[i] = T, -c["rev_ratio_sheet"] * T, c["tau"]
    return fmax, fmin, tc


def _rov(d, m, V):
    rho = d.rho
    Lx, Ly, Lz = _envelope(d)
    Vb = Lx * Ly * Lz
    phi = min(V / Vb, 1.0)
    I = m / 12 * np.array([Ly ** 2 + Lz ** 2, Lx ** 2 + Lz ** 2, Lx ** 2 + Ly ** 2])
    A = [_block_ma(Lx, np.sqrt(Ly * Lz), rho, Vb) * phi, _block_ma(Ly, np.sqrt(Lx * Lz), rho, Vb) * phi,
         _block_ma(Lz, np.sqrt(Lx * Ly), rho, Vb) * phi]
    Ar = [(A[1] * Lz ** 2 + A[2] * Ly ** 2) / 12, (A[0] * Lz ** 2 + A[2] * Lx ** 2) / 12,
          (A[0] * Ly ** 2 + A[1] * Lx ** 2) / 12]
    Ma = np.diag(A + Ar)
    f = phi ** (2 / 3)
    q = 0.5 * rho * 1.1 * f
    Dq = np.array([q * Ly * Lz, q * Lx * Lz, q * Lx * Ly,
                   q * (Lx * (Ly ** 4 + Lz ** 4) / 32), q * (Ly * (Lx ** 4 + Lz ** 4) / 32),
                   q * (Lz * (Lx ** 4 + Ly ** 4) / 32)])
    Dl = 0.15 * Dq
    return I, Ma, Dq, Dl, {}, None


def _torpedo(d, m, V):
    rho = d.rho
    h = d.hull
    L = h["a"] + h["b"] + h["c"]
    D = h["d"]
    LD = L / D
    I = np.array([0.5 * m * (D / 2) ** 2 * 0.8, m * (0.25 * L) ** 2, m * (0.25 * L) ** 2])
    Venv = 4 / 3 * np.pi * (L / 2) * (D / 2) ** 2
    A11 = float(np.interp(LD, _BLEVINS_LD, _BLEVINS_AX)) * rho * Venv
    A22 = float(np.interp(LD, _BLEVINS_LD, _BLEVINS_TR)) * rho * V
    Ifl = rho * V * ((L / 2) ** 2 + (D / 2) ** 2) / 5
    A66 = float(np.interp(LD, _BLEVINS_LD, _KPRIME)) * Ifl
    fins_v = [f for f in d.fins if f.orient in ("v", "x")]
    fins_h = [f for f in d.fins if f.orient in ("h", "x")]
    xf = d.fins[0].pos[0] if d.fins else -0.45 * L
    plate = lambda f: rho * 0.579 * np.pi / 4 * f.span ** 2 * f.chord * (0.5 if f.orient == "x" else 1.0)
    Af_v = sum(plate(f) for f in fins_v)
    Af_h = sum(plate(f) for f in fins_h)
    Ma = np.diag([A11, A22 + Af_v, A22 + Af_h, sum(rho * f.span ** 4 * 0.1 for f in d.fins),
                  A66 + Af_h * xf ** 2, A66 + Af_v * xf ** 2])
    # damping
    Ure = 1.5
    Cf = 0.075 / (np.log10(Ure * L / 1e-6) - 2) ** 2
    Swet = 0.75 * np.pi * D * L
    k_form = 1 + 60 / LD ** 3 + 0.0025 * LD
    Sf = sum(f.span * f.chord for f in d.fins)
    tcm = np.mean([f.thickness for f in d.fins]) if d.fins else 0.1
    Xuu = 0.5 * rho * Cf * (Swet * k_form + 2 * Sf * (1 + 2 * tcm))
    Aplan = D * (h["b"] + 0.67 * h["a"] + 0.5 * h["c"])
    cdc = 1.1
    Yvv = 0.5 * rho * cdc * Aplan + 0.5 * rho * 1.17 * sum(f.span * f.chord for f in fins_v)
    Nrr = 0.5 * rho * cdc * (Aplan / L) * L ** 4 / 32 + 0.5 * rho * 1.17 * sum(f.span * f.chord for f in fins_v) * abs(xf) ** 3
    Kpp = 0.5 * rho * 1.17 * sum(f.chord * ((D / 2 + f.span) ** 4 - (D / 2) ** 4) / 4 for f in d.fins)
    Dq = np.array([Xuu, Yvv, Yvv, Kpp, Nrr, Nrr])
    Dl = np.array([0.1 * Xuu, 0.1 * Yvv, 0.1 * Yvv, 0.1 * Kpp, 0.1 * Nrr, 0.1 * Nrr])
    # lift: body (Prestero) + fins (Helmbold, no interference)
    ybl = -0.5 * rho * D ** 2 * 1.2
    xcp = -0.15 * L
    if d.fins:
        f0 = d.fins[0]
        AR = f0.span / f0.chord
        cla = 2 * np.pi * AR / (2 + np.sqrt(AR ** 2 + 4))
    else:
        cla = 0.0
    Sv = sum(f.span * f.chord * (0.5 if f.orient == "x" else 1.0) for f in fins_v)
    kf = 0.5 * rho * cla * Sv
    lift = {(1, "uv"): ybl - kf, (1, "ur"): ybl * xcp - kf * xf, (2, "uv"): ybl * xcp - kf * xf,
            (2, "ur"): ybl * xcp ** 2 - kf * xf ** 2}
    Smov = sum(f.span * f.chord * (0.5 if f.orient == "x" else 1.0) for f in fins_v if f.movable)
    Gd = np.array([0.0, 0.5 * rho * cla * Smov, xf * 0.5 * rho * cla * Smov])
    return I, Ma, Dq, Dl, lift, Gd


def _clarke(L, B, T, CB, rho):
    """Clarke, Gedling & Hine (1983): dimensional added mass and linear derivatives (on u v, u r)."""
    k = np.pi * (T / L) ** 2
    # brackets floored where the regression leaves its fitted range (B/L > ~0.2): A22 >= 0.25, A66 >= 1/24
    Yvd = -k * max(1 + 0.16 * CB * B / T - 5.1 * (B / L) ** 2, 0.25)
    Yrd = -k * (0.67 * B / L - 0.0033 * (B / T) ** 2)
    Nvd = -k * (1.1 * B / L - 0.041 * B / T)
    Nrd = -k * max(1 / 12 + 0.017 * CB * B / T - 0.33 * B / L, 1 / 24)
    Yv = -k * (1 + 0.4 * CB * B / T)
    Yr = -k * (-0.5 + 2.2 * B / L - 0.08 * B / T)
    Nv = -k * (0.5 + 2.4 * T / L)
    Nr = -k * (0.25 + 0.039 * B / T - 0.56 * B / L)
    q = 0.5 * rho
    return dict(A22=-Yvd * q * L ** 3, A26=-Yrd * q * L ** 4, A62=-Nvd * q * L ** 4, A66=-Nrd * q * L ** 5,
                Yuv=Yv * q * L ** 2, Yur=Yr * q * L ** 3, Nuv=Nv * q * L ** 3, Nur=Nr * q * L ** 4)


def _asv(d, m, V):
    rho = d.rho
    hulls = d.hull["hulls"]
    L = max(h["L"] for h in hulls)
    span = max(abs(h["y"]) + h["B"] / 2 for h in hulls) * 2
    I = m * np.array([(0.4 * span) ** 2, (0.25 * L) ** 2, (0.25 * L) ** 2])
    Ma = np.zeros((6, 6))
    Dq, Dl = np.zeros(6), np.zeros(6)
    lift = {(1, "uv"): 0.0, (1, "ur"): 0.0, (2, "uv"): 0.0, (2, "ur"): 0.0}
    for h in hulls:
        Lh, B, T, y = h["L"], h["B"], h["T"], h["y"]
        Vh = V * (Lh * B * T) / sum(g["L"] * g["B"] * g["T"] for g in hulls)   # envelope share of measured volume
        CB = Vh / (Lh * B * T)
        c = _clarke(Lh, B, T, CB, rho)
        A11 = 2.7 * rho * Vh ** (5 / 3) / Lh ** 2
        Ma[0, 0] += A11
        Ma[1, 1] += c["A22"]
        Ma[5, 5] += c["A66"] + A11 * y * y
        Ma[1, 5] += 0.5 * (c["A26"] + c["A62"])
        Ma[0, 5] += -A11 * y
        S = 1.7 * Lh * T + Vh / T
        Ure = 0.25 * np.sqrt(G * Lh)
        Cf = 0.075 / (np.log10(Ure * Lh / 1e-6) - 2) ** 2
        dq = 0.5 * rho * S * Cf * 1.2
        Dq[0] += dq
        Dq[1] += 0.5 * rho * 1.0 * Lh * T
        Dq[5] += 0.5 * rho * 1.0 * T * Lh ** 4 / 32 + dq * abs(y) ** 3
        Dl[5] += 0.05 * dq * y * y
        lift[(1, "uv")] += c["Yuv"]
        lift[(1, "ur")] += c["Yur"] + A11
        lift[(2, "uv")] += c["Nuv"] + (c["A22"] - A11)
        lift[(2, "ur")] += c["Nur"] + 0.5 * (c["A26"] + c["A62"])
    Ma[5, 1] = Ma[1, 5]
    Ma[5, 0] = Ma[0, 5]
    Ma[2, 2] = 1.0 * m
    Ma[3, 3] = 0.2 * I[0]
    Ma[4, 4] = 0.8 * I[1]
    Dl[0] = 0.05 * Dq[0]
    Dl[1] = 0.1 * Dq[1]
    Dl[5] += 0.1 * Dq[5]
    # heave/roll/pitch (Otter rules: relative damping 0.3, 0.2, 0.4 of critical) need restoring; the prior uses the
    # envelope waterplane (rectangles, C_wp = 0.75)
    Aw = sum(0.75 * h["L"] * h["B"] for h in hulls)
    G33 = rho * G * Aw
    Dl[2] = 2 * 0.3 * np.sqrt(G33 * (m + Ma[2, 2]))
    Dl[3] = 2 * 0.2 * np.sqrt(G33 * span ** 2 / 12 * (I[0] + Ma[3, 3]))
    Dl[4] = 2 * 0.4 * np.sqrt(G33 * L ** 2 / 12 * (I[1] + Ma[4, 4]))
    return I, Ma, Dq, Dl, lift, None


def coefficients(d, catalog):
    m, V = _weighed(d)
    if gtype(d) == "parts":
        I, Ma, Dq, Dl, lift, Gd = _rov(d, m, V)
    elif gtype(d) == "rev":
        I, Ma, Dq, Dl, lift, Gd = _torpedo(d, m, V)
    else:
        I, Ma, Dq, Dl, lift, Gd = _asv(d, m, V)
    fmax, fmin, tc = _momentum_thrust(d, catalog)
    sig = dict(SIGMA)
    sig.update(SIGMA_FAMILY.get(d.family, SIGMA_FAMILY.get({"rev": "torpedo", "hull": "mono"}.get(gtype(d), ""), {})))
    cg = sum(p.mass * np.asarray(p.pos, float) for p in d.prims) / m
    cb = sum(p.disp * np.asarray(p.pos, float) for p in d.prims) / V
    return dict(chain="prior", m=m, I=np.diag(I), cg=cg, cb=cb, V=V, Ma=Ma, Dl=Dl, Dq=Dq, lift=lift, Gd=Gd, G=None,
                elems=None, fmax=fmax, fmin=fmin, tc=tc, db=np.zeros(len(fmax)), sigma=sig, extra={})
