"""f1b_alt: alternate-formula planar truth for fin vehicles (torpedo/stern, glider/stern). D0156 (a);
frozen formula table, parameter ranges and validity checks: docs/experiments/FIN-ALT-TRUTH/plan.json.

Same state / command / actuator conventions as the F1b truth (lab.truth.f1b): planar x = [x, y, psi, u, v, r],
command a = [propeller (motor voltage fraction, [-1, 1]), fin deflection delta (rad)], first-order actuator lag solved
exactly inside RK4, constant world current. Hidden states: a second-order fluid-memory filter of the sway / yaw
velocity, X = [x, y, psi, u, v, r, vf, rf, vf', rf'] (NH = 4).

Every force comes from a literature chain that differs from the F1b truth / GEN-X coefficient chain:
  thrust    shaft speed n from a quasi-static motor torque balance Q_s (a - n/n_free) = Q_prop(n, V_a); thrust and
            torque from one smooth four-quadrant fit C_T*(beta), C_Q*(beta) (Fourier, 8 harmonics), whose first
            quadrant reproduces a quadratic Wageningen-B-style K_T(J), K_Q(J) (Oosterveld & van Oossanen 1975; van
            Lammeren et al. 1969; Roddy, Hess & Faller 2006; Carlton 2012 ch. 6). V_a = (1 - w) u, X = (1 - t) T.
  fins      MMG inflow (Yasukawa & Yoshimura 2015) u_R = eps sqrt(eta u_a^2 + (1 - eta) u_P^2),
            u_a = u_P + kappa (sqrt(u_P^2 + 8 T+/(rho pi D^2)) - |u_P|) (the MMG bracket written regular at J -> 0),
            v_R = gamma_R (v + l_R r); Fujii lift slope f_alpha = 6.13 L/(L + 2.25); Viterna-Corrigan post-stall with
            alpha_s ~ U(14, 18) deg; reversed-flow mirror (flat plate) beyond 90 deg.
  hull      Jorgensen (1977) C_N = sin2a cos(a/2) + eta C_dc sin^2 a: viscous cross-flow integrated over the Myring
            profile D(x) with a Reynolds-dependent drag crisis in C_dc; potential part = Kirchhoff C_A(nu) nu of the
            strip-theory added mass plus a strip correction with the Jorgensen cos(a/2) factor and viscous afterbody
            decay (Allen & Perkins 1951; Hopkins 1951). Axial: ITTC-1957 friction x Hoerner form factor.
  memory    second-order filter (reduced natural frequency k_n in 0.2-0.4 on the convective time (L/2)/U; R.T. Jones
            1940 Wagner approximation) of the sway / yaw velocity feeding the VISCOUS hull loads.
  mass      M = M_RB (GEN-X draw, shared) + strip-theory added mass over the Myring profile + Blevins fin sections,
            m11 from Lamb's prolate spheroid at the hull L/D.

Shared with the GEN-X draw by design (disclosed): hull Myring parameters, CG, volume, rigid-body mass / inertia, fin
geometry, propeller diameter / station, bollard thrust rating kf (a = +1), lag, delay, command bounds. The reverse
thrust (kr), Gd, Theta and M of the card are NOT used by the dynamics (kept in tp for the interface only).
No confined-water / tether effect (open-water truth; wall_gain / pool_half are interface keys only).
"""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

RHO = 1000.0
NU_W = 1.0e-6               # kinematic viscosity (fresh water ~20 C)
N_HULL = 48                 # hull strips
N_FOURIER = 8               # four-quadrant harmonics
N_BISECT = 30               # motor/propeller torque balance
NH = 4
FIN_C2 = {"v": 1.0, "x": 0.5, "h": 0.0}       # cos^2 of the fin dihedral from vertical (planar yaw share)
FAMILY_CODE = {"torpedo": 3, "glider": 22}

# literature ranges (plan.json parameter_ranges); value = (lo, hi)
RANGES = dict(
    KT0=(0.30, 0.50), J0=(0.80, 1.20), c1=(0.60, 1.00), KQ0=(0.040, 0.075), JQ0_rel=(1.05, 1.20), q1=(0.60, 1.00),
    nfree_rel=(1.20, 1.60), rev_ratio=(0.50, 0.75), crash_ratio=(1.20, 1.60), locked=(0.05, 0.15),
    q4_ratio=(1.10, 1.40), cq_node=(0.90, 1.10), wake=(0.10, 0.30), thrust_ded=(0.05, 0.20),
    eps=(0.95, 1.15), kappa_f=(0.90, 1.10), gamma_R=(0.35, 0.65), lR_rel=(1.00, 1.50), alpha_s_deg=(14.0, 18.0),
    CD0=(0.008, 0.020), e_osw=(0.70, 0.90), eta_j_d=(-0.05, 0.05), Cdc_sub=(1.10, 1.25), Cdc_sup=(0.30, 0.50),
    Re_crit=(2.5e5, 4.0e5), alpha_v_deg=(8.0, 15.0), c_app=(0.05, 0.30), k_n=(0.2, 0.4), f_mem=(0.35, 0.50),
    zeta=(0.6, 1.0))
ETA_TAB = (np.array([4.0, 8.0, 12.0, 20.0]), np.array([0.60, 0.66, 0.70, 0.75]))   # Jorgensen eta(L/D)


# --------------------------------------------------------------------------------------------------------------- #
# per-vehicle parameter draw
# --------------------------------------------------------------------------------------------------------------- #
def draw_params(seed, family):
    """Per-vehicle literature parameters, rng [seed, family code, 917] (independent of every GEN-X stream)."""
    rng = np.random.default_rng([int(seed), FAMILY_CODE.get(family, 99), 917])
    out = {k: float(rng.uniform(lo, hi)) for k, (lo, hi) in RANGES.items() if k != "cq_node"}
    for i in range(5):                                   # per-node C_Q* / C_T* scatter (quadrants 2-4)
        out[f"cqn{i}"] = float(rng.uniform(*RANGES["cq_node"]))
    return out


# --------------------------------------------------------------------------------------------------------------- #
# geometry
# --------------------------------------------------------------------------------------------------------------- #
def myring(h, s):
    from lab.gen.geom import myring_radius
    return myring_radius(s, h["a"], h["b"], h["c"], h["d"], h["n"], h["theta"])


def hull_strips(h, cg_x, n=N_HULL):
    """Strip stations x (CG frame, + forward), radius r, area S, dS/dx, width dx, and the fine-grid wetted area."""
    L = h["a"] + h["b"] + h["c"]
    sf = np.linspace(0.0, L, 4001)
    rf = myring(h, sf)
    Sf = np.pi * rf ** 2
    dSds = np.gradient(Sf, sf)
    s = (np.arange(n) + 0.5) / n * L
    r = np.interp(s, sf, rf)
    S = np.pi * r ** 2
    dSdx = -np.interp(s, sf, dSds)                      # x = L/2 - s - cg_x
    x = L / 2 - s - cg_x
    dl = np.sqrt(np.gradient(rf, sf) ** 2 + 1.0)
    Sw = float(np.trapezoid(2 * np.pi * rf * dl, sf))
    vol = float(np.trapezoid(Sf, sf))
    return dict(L=L, x=x, r=r, S=S, Sp=dSdx, dx=L / n, Sw=Sw, vol=vol)


def fin_geometry(fins, cg, h, prop_x):
    """Planar-equivalent fin set: movable area, station (CG frame), aspect ratio, hull radius at the fin."""
    L = h["a"] + h["b"] + h["c"]
    mov = [f for f in fins if f.movable and FIN_C2.get(f.orient, 0.0) > 0]
    fix = [f for f in fins if (not f.movable) and FIN_C2.get(f.orient, 0.0) > 0]
    if not mov:
        raise ValueError("no planar-effective movable fin")

    def agg(fs):
        w = np.array([FIN_C2[f.orient] * f.span * f.chord for f in fs])
        x = np.array([f.pos[0] for f in fs]) - cg[0]
        return float(w.sum()), float((w * x).sum() / w.sum())
    A, xf = agg(mov)
    span = float(np.mean([f.span for f in mov]))
    chord = float(np.mean([f.chord for f in mov]))
    c2sum = float(sum(FIN_C2[f.orient] for f in mov))
    r_at = float(myring(h, np.array([L / 2 - (xf + cg[0])]))[0])
    out = dict(A=A, x=xf, span=span, chord=chord, Lam=2.0 * span / chord, c2sum=c2sum, r_hull=r_at,
               A_fix=0.0, x_fix=0.0, prop_x=float(prop_x))
    if fix:
        out["A_fix"], out["x_fix"] = agg(fix)
    return out


def hopkins_zones(x, Sp):
    """Afterbody potential-load zones (Hopkins 1951): in the flow direction, stations aft of x0 (the station of the
    steepest contraction) carry no potential load (hz = 0); stations between the maximum section and x0 decay with
    incidence (hd = 1); forebody hd = 0, hz = 1. Forward flow (u >= 0, afterbody S' > 0) and reverse (S' < 0)."""
    out = {}
    for tag, sg in (("f", 1.0), ("r", -1.0)):
        a = sg * Sp
        i0 = int(np.argmax(a))
        beyond = (sg * (x - x[i0]) < 0) & (a > 0)           # aft of x0 in the flow direction
        dec = (a > 0) & ~beyond
        out[f"hz_{tag}"] = np.where(beyond, 0.0, 1.0)
        out[f"hd_{tag}"] = np.where(dec, 1.0, 0.0)
    return out


def lamb_k1(L, D):
    e = np.sqrt(1.0 - (D / L) ** 2)
    a0 = 2 * (1 - e * e) / e ** 3 * (0.5 * np.log((1 + e) / (1 - e)) - e)
    return float(a0 / (2 - a0))


def added_mass(hs, fg, D):
    """Strip-theory added mass about the CG (Newman 1977 sec. 4.13; Blevins fin sections; Lamb k1)."""
    x, r, dx = hs["x"], hs["r"], hs["dx"]
    m = RHO * np.pi * r ** 2
    on = np.abs(x - fg["x"]) <= fg["chord"] / 2 + 0.5 * dx      # stations under the fin chord
    a = r + fg["span"]
    ring = RHO * np.pi * (a ** 2 - 2 * r ** 2 + r ** 4 / a ** 2)   # pair-equivalent increment over the bare section
    m = m + np.where(on, 0.5 * fg["c2sum"] * ring * np.minimum(1.0, fg["chord"] / (np.sum(on) * dx + 1e-12)), 0.0)
    m22 = float(np.sum(m) * dx)
    m26 = float(np.sum(m * x) * dx)
    m66 = float(np.sum(m * x * x) * dx)
    m11 = lamb_k1(hs["L"], D) * RHO * hs["vol"]
    return np.array([[m11, 0.0, 0.0], [0.0, m22, m26], [0.0, m26, m66]])


# --------------------------------------------------------------------------------------------------------------- #
# four-quadrant propeller fit
# --------------------------------------------------------------------------------------------------------------- #
def _kq(J, K0, Jz, c):
    z = J / Jz
    return K0 * (1.0 - c * z - (1.0 - c) * z * z)


def fourier_basis(beta, n=N_FOURIER):
    k = np.arange(1, n + 1)
    return np.concatenate([np.ones((len(beta), 1)), np.cos(beta[:, None] * k), np.sin(beta[:, None] * k)], 1)


def four_quadrant(p, n=N_FOURIER):
    """Fourier coefficients (2n+1,) of C_T*(beta), C_Q*(beta) and the fit table. Quadrant 1 (J in [0, 1.3 J0]) from
    the quadratic K_T / K_Q; other quadrants from node values (reverse bollard, crash-back peak, locked rotor, Q4),
    pchip in beta, then least squares on a 720-point grid."""
    from scipy.interpolate import PchipInterpolator
    k07 = 0.7 * np.pi
    J = np.linspace(0.0, 1.3 * p["J0"], 40)
    bq = np.arctan2(J, k07)
    fac = 8.0 / (np.pi * (J ** 2 + k07 ** 2))
    ct_q1 = _kq(J, p["KT0"], p["J0"], p["c1"]) * fac
    cq_q1 = _kq(J, p["KQ0"], p["JQ0_rel"] * p["J0"], p["q1"]) * fac
    C0t, C0q = ct_q1[0], cq_q1[0]
    rq = p["KQ0"] / p["KT0"]
    sc = [p[f"cqn{i}"] for i in range(5)]
    nodes_b = np.deg2rad([90.0, 140.0, 180.0, 270.0, 320.0])
    rev = -p["rev_ratio"] * C0t
    nodes_t = np.array([-p["locked"] * C0t / 0.25, p["crash_ratio"] * rev, rev, p["locked"] * C0t / 0.25,
                        p["q4_ratio"] * C0t])
    nodes_q = np.array([-p["locked"] * C0q / 0.25 * sc[0], p["crash_ratio"] * (-p["rev_ratio"] * C0q) * sc[1],
                        -p["rev_ratio"] * C0q * sc[2], p["locked"] * C0q / 0.25 * sc[3], p["q4_ratio"] * C0q * sc[4]])
    # locked-rotor nodes: |C_T*(90)| = locked x (C_T*(0) / 0.25) keeps the published ~0.05-0.15 scale at C_T*(0) ~ 0.25
    bb = np.concatenate([bq, nodes_b, [2 * np.pi]])
    out = {}
    for nm, q1, nd, c0 in (("T", ct_q1, nodes_t, C0t), ("Q", cq_q1, nodes_q, C0q)):
        yy = np.concatenate([q1, nd, [c0]])
        f = PchipInterpolator(bb, yy)
        g = np.linspace(0.0, 2 * np.pi, 720, endpoint=False)
        Phi = fourier_basis(g, n)
        w = np.where(g <= bq[-1], 10.0, 1.0)                  # weight quadrant 1 (the B-series curve) in the fit
        coef = np.linalg.lstsq(Phi * w[:, None], f(g) * w, rcond=None)[0]
        out[nm] = coef
    return out["T"], out["Q"], dict(C0t=float(C0t), C0q=float(C0q), rq=float(rq))


def cstar(coef, cb, sb):
    """Fourier series at beta given cos/sin (jax; recurrence, no atan)."""
    n = (coef.shape[0] - 1) // 2
    c, s = cb, sb
    acc = coef[0] + coef[1] * c + coef[n + 1] * s
    for k in range(2, n + 1):
        c, s = c * cb - s * sb, s * cb + c * sb
        acc = acc + coef[k] * c + coef[n + k] * s
    return acc


# --------------------------------------------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------------------------------------------- #
def build(v, geo, params):
    """(flags, tp numpy pytree, info). ``geo``: hull (Myring dict), cg (3,), fins (geom.Fin list), prop_x (design
    frame), D, U_max, family. ``params``: draw_params(...) (optionally overridden)."""
    p = dict(params)
    h, cg = geo["hull"], np.asarray(geo["cg"], float)
    hs = hull_strips(h, cg[0])
    fg = fin_geometry(geo["fins"], cg, h, geo["prop_x"])
    D = float(geo["D"])
    L, Dh = hs["L"], float(h["d"])
    MA = added_mass(hs, fg, Dh)
    mrb = np.asarray(getattr(v, "mrb_true", v.mrb), float)
    M = mrb + MA
    cT, cQ, fq = four_quadrant(p)
    kf = float(np.asarray(v.params["kf"], float)[0])
    k07 = 0.7 * np.pi
    # bollard (a = +1, V_a = 0): T = 1/2 rho (0.7 pi n D)^2 (pi/4) D^2 C_T*(0) = kf
    ct0 = float((fourier_basis(np.zeros(1)) @ cT)[0])
    cq0 = float((fourier_basis(np.zeros(1)) @ cQ)[0])
    if ct0 <= 0 or cq0 <= 0:
        raise ValueError("four-quadrant fit has non-positive bollard coefficients")
    n_b = np.sqrt(kf / (0.5 * RHO * (k07 * D) ** 2 * np.pi / 4 * D ** 2 * ct0))
    n_f = p["nfree_rel"] * n_b
    Qb = 0.5 * RHO * (k07 * n_b * D) ** 2 * np.pi / 4 * D ** 3 * cq0
    Q_s = Qb / (1.0 - n_b / n_f)
    # fins
    R = D / 2
    s_dn = fg["prop_x"] - fg["x"]                          # fin distance downstream of the disk (+ = aft of it)
    kappa = float(np.clip(0.5 * (1 + s_dn / np.sqrt(s_dn ** 2 + R ** 2)) * p["kappa_f"], 0.0, 1.0))
    eta_s = float(np.clip((R - fg["r_hull"]) / fg["span"], 0.0, 1.0))
    Lam = fg["Lam"]
    f_a = 6.13 * Lam / (Lam + 2.25)
    a_s = np.deg2rad(p["alpha_s_deg"])
    CLs = f_a * a_s
    CDs = p["CD0"] + CLs ** 2 / (np.pi * p["e_osw"] * Lam)
    CDmax = 1.11 + 0.018 * Lam
    B1 = CDmax
    A1 = B1 / 2
    A2 = (CLs - CDmax * np.sin(a_s) * np.cos(a_s)) * np.sin(a_s) / np.cos(a_s) ** 2
    B2 = (CDs - CDmax * np.sin(a_s) ** 2) / np.cos(a_s)
    # hull
    LD = L / Dh
    eta_j = float(np.interp(LD, *ETA_TAB) + p["eta_j_d"])
    kform = 1 + 1.5 * (Dh / L) ** 1.5 + 7 * (Dh / L) ** 3
    kX = 0.5 * RHO * hs["Sw"] * kform * (1 + p["c_app"])
    U_max = float(geo["U_max"])
    tp = dict(
        M=M, MA=MA, lag=np.asarray(v.params["lag"], float).copy(), kf=np.asarray(v.params["kf"], float).copy(),
        kr=np.asarray(v.params["kr"], float).copy(), Gd=np.asarray(v.params["Gd"], float).copy(),
        cT=cT, cQ=cQ, D=np.array(D), n_f=np.array(n_f), Q_s=np.array(Q_s), wake=np.array(p["wake"]),
        tded=np.array(p["thrust_ded"]),
        finA=np.array(fg["A"]), fin_x=np.array(fg["x"]), finA_fix=np.array(fg["A_fix"]), fin_xfix=np.array(fg["x_fix"]),
        l_R=np.array(p["lR_rel"] * fg["x"]), gamma_R=np.array(p["gamma_R"]), eps=np.array(p["eps"]),
        kappa=np.array(kappa), eta_s=np.array(eta_s),
        K_int=np.array((1.0 + fg["r_hull"] / (fg["r_hull"] + fg["span"])) ** 2), f_a=np.array(f_a), Lam=np.array(Lam),
        e_osw=np.array(p["e_osw"]), CD0=np.array(p["CD0"]), a_s=np.array(a_s), vA1=np.array(A1), vA2=np.array(A2),
        vB1=np.array(B1), vB2=np.array(B2),
        hx=hs["x"], hS=hs["S"], hSp=hs["Sp"], **hopkins_zones(hs["x"], hs["Sp"]), hD=2 * hs["r"], hdx=np.array(hs["dx"]), eta_j=np.array(eta_j),
        Cdc_sub=np.array(p["Cdc_sub"]), Cdc_sup=np.array(p["Cdc_sup"]), Re_crit=np.array(p["Re_crit"]),
        a_v=np.array(np.deg2rad(p["alpha_v_deg"])), kX=np.array(kX), L=np.array(L),
        k_n=np.array(p["k_n"]), f_mem=np.array(p["f_mem"]), zeta=np.array(p["zeta"]), U_min=np.array(0.1 * U_max),
        wall_gain=np.array(1.0), pool_half=np.asarray(v.arena, float) / 2)
    flags = dict(bseries=True, mmg=True, stall=True, crossflow=True, munk=True, memory=True, wall=False,
                 tether=False)
    info = dict(family=geo.get("family"), length=float(L), params=p, n_b=float(n_b), n_f=float(n_f),
                Q_s=float(Q_s), kappa=kappa, eta_s=eta_s, fin=fg, eta_j=eta_j, kform=float(kform),
                Sw=hs["Sw"], vol_strip=hs["vol"], MA=MA.tolist(), fq=fq, ct0=ct0, cq0=cq0, LD=float(LD))
    return flags, tp, info


# --------------------------------------------------------------------------------------------------------------- #
# forces (jax)
# --------------------------------------------------------------------------------------------------------------- #
def _sabs(x, e=1e-6):
    return jnp.sqrt(x * x + e * e)


def _cb_sb(Va, n, D):
    w = 0.7 * jnp.pi * n * D
    R = jnp.sqrt(Va * Va + w * w + 1e-12)
    return w / R, Va / R, R * R


def prop_state(tp, a0, Va):
    """(n, T, Q): shaft speed from the motor torque balance (bisection), thrust / torque from the 4-quadrant fit."""
    D, nf, Qs = tp["D"], tp["n_f"], tp["Q_s"]
    kq = 0.5 * RHO * jnp.pi / 4 * D ** 3

    def resid(n):
        cb, sb, R2 = _cb_sb(Va, n, D)
        return Qs * (a0 - n / nf) - kq * R2 * cstar(tp["cQ"], cb, sb)

    def body(_, lohi):
        lo, hi = lohi
        mid = 0.5 * (lo + hi)
        pos = resid(mid) > 0                              # residual decreasing in n: root above mid
        return jnp.where(pos, mid, lo), jnp.where(pos, hi, mid)
    lo, hi = jax.lax.fori_loop(0, N_BISECT, body, (-1.5 * nf + 0.0 * a0, 1.5 * nf + 0.0 * a0))
    n = 0.5 * (lo + hi)
    cb, sb, R2 = _cb_sb(Va, n, D)
    T = 0.5 * RHO * R2 * jnp.pi / 4 * D ** 2 * cstar(tp["cT"], cb, sb)
    Q = kq * R2 * cstar(tp["cQ"], cb, sb)
    return n, T, Q


def fin_coeffs(tp, alpha):
    """(C_L, C_D) over the full circle: Fujii linear + induced drag pre-stall, Viterna-Corrigan post-stall,
    reversed-flow mirror (C_L(a) = -0.7 C_L(180 - a)) beyond 90 deg."""
    a = jnp.abs(alpha)
    rev = a > jnp.pi / 2
    ab = jnp.where(rev, jnp.pi - a, a)
    a_s = tp["a_s"]
    cl_lin = tp["f_a"] * ab
    cd_lin = tp["CD0"] + cl_lin ** 2 / (jnp.pi * tp["e_osw"] * tp["Lam"])
    ap = jnp.maximum(ab, a_s)
    cl_v = tp["vA1"] * jnp.sin(2 * ap) + tp["vA2"] * jnp.cos(ap) ** 2 / jnp.sin(ap)
    cd_v = tp["vB1"] * jnp.sin(ap) ** 2 + tp["vB2"] * jnp.cos(ap)
    st = ab >= a_s
    cl = jnp.where(st, cl_v, cl_lin)
    cd = jnp.where(st, cd_v, cd_lin)
    cl = jnp.where(rev, -0.7 * cl, cl)
    cl = jnp.where(st | rev, jnp.sign(alpha) * cl, tp["f_a"] * alpha)      # signed linear branch (smooth at 0)
    cd = jnp.where(st | rev, cd, tp["CD0"] + (tp["f_a"] * alpha) ** 2 / (jnp.pi * tp["e_osw"] * tp["Lam"]))
    return cl, cd


def fin_force(tp, u, v, r, delta, T):
    """Body force (3,) of the planar-equivalent fin set (movable at delta, fixed at 0)."""
    uP = (1.0 - tp["wake"]) * u
    T_pos = jnp.maximum(T, 0.0)
    ua = uP + tp["kappa"] * (jnp.sqrt(uP * uP + 8.0 * T_pos / (RHO * jnp.pi * tp["D"] ** 2) + 1e-12) - _sabs(uP))
    eta = tp["eta_s"]
    mix = eta * ua + (1.0 - eta) * uP
    sgn = mix / jnp.sqrt(mix * mix + 1e-6)
    uR = tp["eps"] * sgn * jnp.sqrt(eta * ua * ua + (1.0 - eta) * uP * uP + 1e-12)
    out = jnp.zeros(3, u.dtype) if hasattr(u, "dtype") else jnp.zeros(3)
    for A, x, d in ((tp["finA"], tp["fin_x"], delta), (tp["finA_fix"], tp["fin_xfix"], 0.0 * delta)):
        vR = tp["gamma_R"] * (v + tp["l_R"] * x / jnp.where(tp["fin_x"] != 0, tp["fin_x"], 1.0) * r)
        phi = jnp.arctan2(vR, uR)
        al = d - phi
        al = jnp.arctan2(jnp.sin(al), jnp.cos(al))        # wrap to (-pi, pi]
        cl, cd = fin_coeffs(tp, al)
        cl = cl * tp["K_int"]                               # fin-body interference K_W + K_B = (1 + tau)^2
        q = 0.5 * RHO * (uR * uR + vR * vR)
        cphi, sphi = jnp.cos(phi), jnp.sin(phi)
        Fx = q * A * (-cl * sphi - cd * cphi)
        Fy = q * A * (cl * cphi - cd * sphi)
        out = out + jnp.stack([Fx, Fy, x * Fy])
    return out


def cdc(tp, Re):
    return tp["Cdc_sup"] + (tp["Cdc_sub"] - tp["Cdc_sup"]) / (1.0 + (Re / tp["Re_crit"]) ** 6)


def hull_force(tp, u, v, r, ve, re_):
    """Hull loads (3,): Kirchhoff handled in the EoM; here the Jorgensen viscous cross-flow on (ve, re), the
    nonlinear slender-body correction (cos(a/2), afterbody decay) and the ITTC axial resistance."""
    x, S, Sp, Dx, dx = tp["hx"], tp["hS"], tp["hSp"], tp["hD"], tp["hdx"]
    # viscous cross-flow (memory-filtered velocities)
    we = ve + x * re_
    wa = _sabs(we)
    Re = wa * Dx / NU_W
    fv = -0.5 * RHO * tp["eta_j"] * cdc(tp, Re) * Dx * we * wa * dx
    # potential correction: rho u w S' (cos(a/2) e - 1); afterbody (S' sgn(u) > 0) decays with the filtered incidence
    w = v + x * r
    ua = _sabs(u, 1e-4)
    al = jnp.arctan2(_sabs(w, 1e-9), ua)
    ale = jnp.arctan2(wa, ua)
    fwd = u >= 0
    dec = jnp.exp(-(ale / tp["a_v"]) ** 2)
    e = jnp.where(fwd, tp["hz_f"] * (1.0 - tp["hd_f"] + tp["hd_f"] * dec),
                  tp["hz_r"] * (1.0 - tp["hd_r"] + tp["hd_r"] * dec))
    fp = RHO * u * w * Sp * (jnp.cos(al / 2) * e - 1.0) * dx
    f = fv + fp
    ReL = _sabs(u, 1e-4) * tp["L"] / NU_W
    ReE = jnp.sqrt(ReL * ReL + 1e10)
    CF = 0.075 / (jnp.log10(ReE) - 2.0) ** 2
    X = -tp["kX"] * CF * u * _sabs(u, 1e-4)
    return jnp.stack([X, jnp.sum(f), jnp.sum(x * f)])


def coriolis(tp, nu):
    """-C(nu) nu of the total (rigid + added) mass, Kirchhoff planar form: p = M nu."""
    p = tp["M"] @ nu
    u, v, r = nu[0], nu[1], nu[2]
    return jnp.stack([r * p[1], -r * p[0], -(u * p[1] - v * p[0])])


def act_force(tp, nu_r, a):
    """Propeller + fin body force (3,) at relative velocity nu_r and actuator state a = [prop, delta]."""
    u, v, r = nu_r[0], nu_r[1], nu_r[2]
    Va = (1.0 - tp["wake"]) * u
    _, T, _ = prop_state(tp, a[0], Va)
    return jnp.stack([(1.0 - tp["tded"]) * T, 0.0 * T, 0.0 * T]) + fin_force(tp, u, v, r, a[1], T)


def body_force(tp, nu_r, h, a):
    u, v, r = nu_r[0], nu_r[1], nu_r[2]
    f = tp["f_mem"]
    ve = (1.0 - f) * v + f * h[0]
    re_ = (1.0 - f) * r + f * h[1]
    return coriolis(tp, nu_r) + hull_force(tp, u, v, r, ve, re_) + act_force(tp, nu_r, a)


def mem_rate(tp, nu_r, h):
    wn = tp["k_n"] * jnp.sqrt(nu_r[0] ** 2 + tp["U_min"] ** 2) / (tp["L"] / 2)
    hv, hr, dv, dr = h[0], h[1], h[2], h[3]
    ddv = wn * wn * (nu_r[1] - hv) - 2 * tp["zeta"] * wn * dv
    ddr = wn * wn * (nu_r[2] - hr) - 2 * tp["zeta"] * wn * dr
    return jnp.stack([dv, dr, ddv, ddr])


def make_dynamics(flags, kind="fin"):
    """(deriv, step, body_accel, energy), same signatures as truth.f1b.make_dynamics."""
    if kind != "fin":
        raise ValueError("f1b_alt is a fin-vehicle truth")

    def accel(tp, X, a, cur_n, ext=None):
        x = X[:6]
        psi = x[2]
        nu = x[3:6]
        c, s = jnp.cos(psi), jnp.sin(psi)
        vcx = c * cur_n[0] + s * cur_n[1]
        vcy = -s * cur_n[0] + c * cur_n[1]
        nu_r = nu - jnp.stack([vcx, vcy, 0.0 * vcx])
        rhs = body_force(tp, nu_r, X[6:10], a)
        if ext is not None:
            rhs = rhs + ext
        nur_dot = jnp.linalg.solve(tp["M"], rhs)
        r = nu[2]
        return nur_dot + jnp.stack([r * vcy, -r * vcx, 0.0 * r]), nu_r

    def deriv(tp, X, a, cur_n, ext=None):
        x = X[:6]
        psi = x[2]
        nu = x[3:6]
        c, s = jnp.cos(psi), jnp.sin(psi)
        eta_dot = jnp.stack([c * nu[0] - s * nu[1], s * nu[0] + c * nu[1], nu[2]])
        nud, nu_r = accel(tp, X, a, cur_n, ext)
        return jnp.concatenate([eta_dot, nud, mem_rate(tp, nu_r, X[6:10])])

    def step(tp, X, a, c, cur_n, dt, ext=None):
        a = jnp.where(tp["lag"] > 0, a, c)
        a_half = c + (a - c) * jnp.exp(-0.5 * dt / tp["lag"])
        a_full = c + (a - c) * jnp.exp(-dt / tp["lag"])
        k1 = deriv(tp, X, a, cur_n, ext)
        k2 = deriv(tp, X + 0.5 * dt * k1, a_half, cur_n, ext)
        k3 = deriv(tp, X + 0.5 * dt * k2, a_half, cur_n, ext)
        k4 = deriv(tp, X + dt * k3, a_full, cur_n, ext)
        return X + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4), a_full

    def body_accel(tp, X, a, cur_n, ext=None):
        return accel(tp, X, a, cur_n, ext)[0]

    def energy(tp, X):
        """Kinetic energy of rigid body + added mass (no current); the memory filter stores no mechanical energy."""
        nu = X[3:6]
        return 0.5 * nu @ tp["M"] @ nu
    return deriv, step, body_accel, energy


# --------------------------------------------------------------------------------------------------------------- #
# Truth object
# --------------------------------------------------------------------------------------------------------------- #
def _truth_class():
    from .core import Truth

    class AltTruth(Truth):
        """lab.truth.Truth on the f1b_alt dynamics (10-state X, NH = 4). mpc_true is not supported."""
        NH = NH

        def __init__(self, v, geo, params):
            self.name = "F1b_alt"
            self.v = v
            self.kind = v.kind
            self.geo = geo
            self.flags, tp, self.info = build(v, geo, params)
            self.tp_np = tp
            self.deriv, self.step, self.body_accel, self.energy = make_dynamics(self.flags, v.kind)
            self._jstep = None
            self._cache = {}

        @property
        def tier(self):
            return "F1b_alt"

        def augment(self, x0, cur_n=(0.0, 0.0)):
            x0 = jnp.asarray(x0)
            if x0.shape[-1] == 6 + NH:
                return x0
            psi = x0[2]
            c, s = jnp.cos(psi), jnp.sin(psi)
            cur = jnp.asarray(cur_n, x0.dtype)
            vr = x0[4] - (-s * cur[0] + c * cur[1])
            return jnp.concatenate([x0, jnp.stack([vr, x0[5], 0.0 * vr, 0.0 * vr]).astype(x0.dtype)])

        def make_episode(self, recipe, traj=False, noisy=False):
            if recipe == "mpc_true":
                raise NotImplementedError("f1b_alt: mpc_true (truth-model MPC) is not implemented")
            return super().make_episode(recipe, traj=traj, noisy=noisy)

        def _hidden_pool(self, seed=0, T=3000):
            """Stationary draws of (v - vf, r - rf, vf', rf') from random-command open-water rollouts."""
            key = ("hpool", seed)
            if key in self._cache:
                return self._cache[key]
            rng = np.random.default_rng(seed + 991)
            v = self.v
            lv = rng.uniform(0.7 * v.cmd_lo, 0.7 * v.cmd_hi, size=(T // 15 + 1, v.n_act))
            lv[:, 0] = np.abs(lv[:, 0]) * 0.6 + 0.3
            cmds = np.repeat(lv, 15, 0)[:T]
            r = self.rollout(np.zeros(6), cmds)
            nu, h = r["x"][:, 3:6], r["h"]
            out = np.concatenate([nu[:, 1:3] - h[:, :2], h[:, 2:4]], 1)[200:]
            self._cache[key] = out
            return out

        def truth_samples(self, n=20000, seed=0, envelope=None, margin=None):
            """fit.truth_samples twin (same (nu, a) stream); heading / position from an independent stream as F1b;
            memory state resampled from stationary random-command rollouts."""
            from .. import fit as F
            from . import f1b as B
            nu, a, ph, _ = F.truth_samples(self.v, n, seed, envelope)
            rng = np.random.default_rng([int(seed), 4242])
            Lx, Ly = self.tp_np["pool_half"]
            m = (B.geom_of(self.v)["length"] / 2 + 0.5) if margin is None else margin
            pos = np.stack([rng.uniform(-Lx + m, Lx - m, n), rng.uniform(-Ly + m, Ly - m, n)], 1)
            psi = rng.uniform(0, 2 * np.pi, n)
            hp = self._hidden_pool()
            lag = hp[rng.integers(len(hp), size=n)]
            X = np.concatenate([pos, psi[:, None], nu, nu[:, 1:3] - lag[:, :2], lag[:, 2:4]], 1)
            nd = self.batch_accel(X, a)
            return nu, a, ph, nd

        # ---- force probes used by the pipelines (bollard load cell, straight-line top speed)
        def actuator_force(self, tp, nu_r, c):
            return act_force(tp, jnp.asarray(nu_r), jnp.asarray(c))

        def straight_force(self, tp, nu, c):
            """Total surge force at (u, 0, 0) under constant command c, memory at steady state."""
            nu = jnp.asarray(nu)
            h = jnp.stack([nu[1], nu[2], 0.0 * nu[0], 0.0 * nu[0]])
            return body_force(tp, nu, h, jnp.asarray(c))[0]

    return AltTruth


_CLS = {}


def factory(v, geo, params):
    if "cls" not in _CLS:
        _CLS["cls"] = _truth_class()
    return _CLS["cls"](v, geo, params)
