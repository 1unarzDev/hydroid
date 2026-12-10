"""F1b: out-of-class planar truth (first slice of HydroTruth T1, sim_architecture.md §3).

Same state / command / actuator conventions as lab.planar (x = [x, y, psi, u, v, r], first-order actuator lag
solved exactly inside RK4, constant world current), plus a 3-vector of hidden fluid-memory states. The augmented
state is X = [x, y, psi, u, v, r, uf, vf, rf]. Effects that no identifier basis can represent (goal.md §6):

(a) crossflow   Strip-integrated cross-flow drag: each station x_j of an effective strip sees the relative
                cross velocity w_j = v_r + x_j r, force -k w_j|w_j| dx (Faltinsen 1990 §6 / Fossen 2011 §6.4.3
                eq. 6.63 cross-flow principle; Hoerner 1965 ch. 3 for C_D). The strip (k, L, x_c) is calibrated so
                pure sway / pure yaw reproduce the card's Y_v|v|, N_r|r| (and N_v|v| through x_c), and replaces the
                card's sway/yaw quadratic cross-flow entries (v|v|, r|r|, |v|r, |r|v in rows Y, N). Non-polynomial:
                for |v| > |r| L/2 it gives L v|v| + sign(v) r^2 L^3/12, otherwise a cubic / r form.
(b) thrusters   advance  : advance-ratio thrust loss, linear K_T(J): T = k (a|a| - alpha (1-w) |a| V_a),
                           alpha = 1 / V0, V0 = zero-thrust advance speed at full command (Fossen 2011 eqs.
                           6.103-6.105; Carlton 2012 ch. 6 B-series K_T(J); wake fraction w: Harvald 1983).
                xflow    : thruster-hull / cross-flow thrust deduction, T *= 1 - k_x tanh(|V_perp| / V_jet),
                           V_jet = sqrt(2|T| / (rho A)) (Saunders & Nahon 2002 tunnel-thruster losses up to ~50 %
                           at U/U_jet ~ 0.5; Palmer, Hearn & Stevenson 2009; Bachmayer & Whitcomb 2001 ambient-flow
                           thruster model).
                jet      : thruster-thruster interaction, downstream thrust loss 0.75^((s/D)^(2/3)) for a thruster in
                           another's jet (Dang & Laheij 2004 / DNV-RP-E307 in-line formula), Gaussian angular
                           attenuation (jet half-angle ~ 12 deg, Albertson 1950), weighted by relative command.
                coanda   : Coanda jet-hull attachment loss k_co * h_i, h_i = fraction of the jet path along the hull,
                           relaxed when cross-flow detaches the jet, exp(-(V_perp/V_jet)^2) (Lehn 1980 NSFI
                           R-102.80; Nienhuis 1992 PhD Delft, losses up to ~30 %).
                prop_rudder (fin): rudder inflow augmented by the propeller slipstream,
                           u_R^2 = u|u| + eta 8 T+ / (rho pi D^2) (Soding 1982; MMG, Yasukawa & Yoshimura 2015).
(c) wall        Confined water by the method of images: each body segment is a sphere-equivalent dipole whose
                added mass grows near a wall, parallel m_a (1 + 3/16 (a/h)^3), normal m_a (1 + 3/8 (a/h)^3)
                (Milne-Thomson 1968 §16; Brennen 1982 NSWC report). Forces follow from the Lagrangian of the
                configuration-dependent fluid kinetic energy (gives bank suction 3 pi rho a^6 U^2 / (16 h^4) toward
                the wall for parallel motion, the cushion repulsion on approach and a bow-out yaw moment for
                multi-segment bodies). Conservative by construction. Walls at x = +-L/2, y = +-W/2 (arena frame).
(d) memory      Frequency-dependent added mass, first-order radiation / viscous-memory approximation: a fraction
                f of the low-frequency added mass acts through a filter with corner beta,
                A(w) = A_inf + dA beta^2 / (beta^2 + w^2), B(w) = dA beta w^2 / (beta^2 + w^2) >= 0 (Cummins 1962;
                Perez & Fossen 2008 low-order radiation models; Eidsvik & Schjolberg 2016 open-frame ROV forced
                oscillation: added mass varies ~2x with frequency / KC). Low-frequency mass = the card's M.
(e) tether      ROV umbilical: straight tether from a pool-side anchor, cross-flow drag of a cylinder,
                F = -1/2 rho C_D d (l/3) |V_perp| V_perp at the attach point (Hoerner 1965 C_D ~ 1.2 subcritical
                cylinder; l/3 from the linear velocity profile along a tether pivoting at the anchor).

Knobs: each effect has a magnitude knob, a multiplier on its physically justified family default (DEFAULTS); 0 turns
the effect off, 1 is the default. With every knob at 0 the model is the F1 truth (lab.planar) exactly: disabled
effects are skipped at trace time, not multiplied by zero.
"""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from .. import planar as P

RHO = 1000.0
N_STRIP = 40
KNOBS = ("crossflow", "advance", "xflow", "jet", "coanda", "prop_rudder", "wall", "memory", "tether")
CF_KEYS = [(1, "v|v|"), (1, "r|r|"), (1, "|v|r"), (1, "|r|v"), (2, "v|v|"), (2, "r|r|"), (2, "|v|r"), (2, "|r|v")]

# geometry (body length / beam, displaced volume, hull rectangles for Coanda, thruster layout, prop diameter)
GEOM = {
    "rov": dict(length=0.457, beam=0.338, disp=13.665 / RHO, surface=False, n_seg=1,       # BlueROV2 Heavy spec
                hulls=[(0.0, 0.0, 0.457, 0.338)],
                layout=[(0.1342, 0.098, 0.7431, -0.6691), (0.1342, -0.0973, 0.7431, 0.6691),
                        (-0.1534, 0.0969, -0.6691, -0.7431), (-0.1534, -0.0963, -0.6691, 0.7431)],
                D=0.076, tether_attach=(-0.2, 0.0)),                                    # T200: 76 mm prop
    "cat": dict(length=1.0, beam=0.682, disp=31.0 / RHO, surface=True, n_seg=2,            # length: assumed
                hulls=[(0.0, 0.266, 1.0, 0.15), (0.0, -0.266, 1.0, 0.15)],
                layout=[(0.343, 0.266, np.cos(np.pi / 4), -np.cos(np.pi / 4)),
                        (0.343, -0.266, np.cos(np.pi / 4), np.cos(np.pi / 4)),
                        (-0.343, 0.266, np.cos(np.pi / 4), np.cos(np.pi / 4)),
                        (-0.343, -0.266, np.cos(np.pi / 4), -np.cos(np.pi / 4))],
                D=0.076, tether_attach=None),
    "torpedo": dict(length=1.6, beam=0.19, disp=30.51 / RHO, surface=False, n_seg=4,       # REMUS 100
                    hulls=[(0.0, 0.0, 1.6, 0.19)], layout=None, D=0.12, prop_x=-0.8, tether_attach=None),
}

# physically justified defaults (knob = 1). Ranges in RANGES are the published spans used for strengthening.
DEFAULTS = {
    "rov": dict(V0=3.5, wake=0.0, kx=0.2, ktt=1.0, kco=0.10, eta_pr=0.0, kwall=1.0, f_mem=0.3, beta_mem=1.0,
                teth=1.0, teth_cd=1.2, teth_d=0.0076, teth_slack=2.0, cf=1.0),
    "cat": dict(V0=4.0, wake=0.05, kx=0.2, ktt=1.0, kco=0.15, eta_pr=0.0, kwall=1.0, f_mem=0.3, beta_mem=2.0,
                teth=0.0, teth_cd=1.2, teth_d=0.0076, teth_slack=2.0, cf=1.0),
    "torpedo": dict(V0=3.0, wake=0.2, kx=0.0, ktt=0.0, kco=0.0, eta_pr=0.15, kwall=1.0, f_mem=0.1, beta_mem=1.0,
                    teth=0.0, teth_cd=1.2, teth_d=0.0076, teth_slack=2.0, cf=1.0),
}
RANGES = {   # knob multiplier spans implied by the cited literature (upper end used only if the default is too weak)
    "crossflow": (0.0, 1.4, "strip blend <= 1; k x up to 1.4 = Hoerner 2-D C_D scatter 0.8-1.2 vs 1.2-1.7 at pool Re"),
    "advance": (0.0, 1.35, "J0 0.6-1.1 for small ROV/ASV props (V0 3.5 -> 2.6 m/s)"),
    "xflow": (0.0, 2.5, "k_x 0.2 -> 0.5 (tunnel-thruster losses, Saunders & Nahon 2002)"),
    "jet": (0.0, 1.0, "published formula is the upper bound (in-line, fully developed jet)"),
    "coanda": (0.0, 3.0, "k_co 0.1 -> 0.3 (Nienhuis 1992)"),
    "prop_rudder": (0.0, 4.0, "eta 0.15 -> 0.6 (rudder fully in slipstream)"),
    "wall": (0.0, 3.0, "sphere-equivalent is a lower bound for slender bodies; slender-body/bank fits ~2-3x"),
    "memory": (0.0, 1.67, "f 0.3 -> 0.5 (Eidsvik & Schjolberg 2016 ~2x added-mass variation)"),
    "tether": (0.0, 2.0, "C_D d: 1.2 x 7.6 mm -> faired/strummed 2x"),
}


def family_of(v):
    if v.name in GEOM:
        return v.name
    return "rov" if v.kind == "thr" else "torpedo"


def geom_of(v):
    """Per-vehicle F1b geometry: ``v.f1b_geom`` when the card carries one (generator draws, lab.gen.genx),
    otherwise the fixed named-vehicle GEOM of its family (every earlier caller; unchanged). Same keys as GEOM; a
    generator geometry may give ``D`` per thruster (array, one entry per planar B column)."""
    g = getattr(v, "f1b_geom", None)
    return g if g is not None else GEOM[family_of(v)]


def _strip_calibration(theta):
    """(k, x_c, L, stations) so the midpoint strip reproduces Y_v|v|, N_r|r| exactly and N_v|v| via x_c."""
    from scipy.optimize import brentq
    Dvv = -theta[1, P.IDX["v|v|"]]
    Drr = -theta[2, P.IDX["r|r|"]]
    if Dvv <= 0 or Drr <= 0:
        return None
    xc = theta[2, P.IDX["v|v|"]] / theta[1, P.IDX["v|v|"]]
    u = (np.arange(N_STRIP) + 0.5) / N_STRIP - 0.5           # unit stations

    def g(L):                                                 # discrete N_r|r| / Y_v|v| ratio minus target
        x = xc + u * L
        return np.sum(np.abs(x) ** 3) / N_STRIP - Drr / Dvv
    L = brentq(g, 1e-3, 100.0, xtol=1e-14)
    k = Dvv / L
    return dict(k=k, xc=xc, L=L, x=xc + u * L, dx=L / N_STRIP)


def _ray_in_hulls(p, e, hulls, smax=1.0, n=400):
    """Length of the ray p + s e, s in [0, smax], inside the union of hull rectangles (cx, cy, length, beam)."""
    s = (np.arange(n) + 0.5) / n * smax
    pts = p[None, :] + s[:, None] * e[None, :]
    inside = np.zeros(n, bool)
    for cx, cy, Lh, Bh in hulls:
        inside |= (np.abs(pts[:, 0] - cx) <= Lh / 2) & (np.abs(pts[:, 1] - cy) <= Bh / 2)
    return inside.sum() * smax / n


def _thruster_geometry(v, geom):
    """Positions (n,2), unit directions (n,2), Coanda attachment h (n,2: fwd, rev), jet interaction G (n,n,2)."""
    B = np.asarray(v.params["B"], float)
    n = B.shape[1]
    if geom.get("layout") is not None and len(geom["layout"]) == n and \
            np.allclose(P._alloc(geom["layout"]), B, atol=1e-6):
        lay = np.asarray(geom["layout"], float)
        pos, d = lay[:, :2], lay[:, 2:]
    else:                                                     # generic card: minimal-norm moment arm
        d = B[:2].T / np.maximum(np.linalg.norm(B[:2].T, axis=1, keepdims=True), 1e-12)
        pos = (B[2] / np.maximum(np.sum(d ** 2, 1), 1e-12))[:, None] * np.stack([d[:, 1], -d[:, 0]], 1)
    Dv = np.broadcast_to(np.asarray(geom["D"], float), (n,))     # per-thruster prop diameter (scalar: all equal)
    h = np.zeros((n, 2))
    G = np.zeros((n, n, 2))
    phic = np.deg2rad(12.0)
    for i in range(n):
        for si, sg in enumerate((1.0, -1.0)):
            e = -sg * d[i]                                    # jet direction for thrust sign sg
            h[i, si] = min(_ray_in_hulls(pos[i] + 0.5 * Dv[i] * e, e, geom["hulls"]) / max(geom["length"], 1e-3),
                           1.0)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            for sj, sg in enumerate((1.0, -1.0)):
                e = -sg * d[j]
                dv = pos[i] - pos[j]
                s = np.linalg.norm(dv)
                cosang = np.clip(dv @ e / max(s, 1e-9), -1, 1)
                ang = np.arccos(cosang)
                G[i, j, sj] = 0.75 ** ((s / Dv[j]) ** (2 / 3)) * np.exp(-(ang / phic) ** 2)
    return pos, d, h, G


def _segments(v, geom):
    """Sphere-equivalent segments for the image model: body-x offsets l_k, radii a_k, m_eq,k * a_k^3."""
    ns = geom["n_seg"]
    V = geom["disp"] * (2.0 if geom["surface"] else 1.0)    # double body for a surface vessel (rigid lid)
    Vk = V / ns
    a = (3 * Vk / (4 * np.pi)) ** (1 / 3)
    m_eq = 0.5 * RHO * Vk * (0.5 if geom["surface"] else 1.0)
    l = ((np.arange(ns) + 0.5) / ns - 0.5) * geom["length"]
    return l, np.full(ns, a), np.full(ns, m_eq)


def build(v, knobs=None, pool=None, overrides=None):
    """Static flags + parameter pytree (numpy) for vehicle card v. ``knobs``: {name: multiplier}; missing -> 1
    (default on). ``pool``: (L, W) arena for the walls (default v.arena). ``overrides``: replace DEFAULTS entries.
    Generator draws (lab.gen.genx) carry ``v.f1b_geom`` (own geometry, see geom_of) and ``v.f1b_defaults``
    (per-draw physical values, e.g. V0 per thruster from its own propeller); cards without them are unchanged."""
    fam = family_of(v)
    geom = geom_of(v)
    dfl = dict(DEFAULTS[fam])
    dfl.update(getattr(v, "f1b_defaults", None) or {})
    dfl.update(overrides or {})
    kn = {k: 1.0 for k in KNOBS}
    kn.update(knobs or {})
    bad = set(kn) - set(KNOBS)
    if bad:
        raise ValueError(f"unknown knobs {sorted(bad)}; valid: {KNOBS}")
    p = {k: np.array(val, dtype=float, copy=True) for k, val in v.params.items() if val is not None}
    tp = dict(p)
    flags = {}
    # (a) cross-flow strip
    s_cf = min(kn["crossflow"], 1.0) * dfl["cf"]
    cal = _strip_calibration(p["Theta"]) if s_cf > 0 else None
    flags["crossflow"] = cal is not None
    th_eff = p["Theta"].copy()
    if flags["crossflow"]:
        for d, b in CF_KEYS:
            th_eff[d, P.IDX[b]] = (1.0 - s_cf) * p["Theta"][d, P.IDX[b]]
        tp["strip_x"] = cal["x"]
        tp["strip_k"] = np.array(s_cf * max(kn["crossflow"], 1.0) * cal["k"] * cal["dx"])
    tp["Theta"] = th_eff
    # (b) thrusters
    if v.kind == "thr":
        pos, d, h, G = _thruster_geometry(v, geom)
        tp["thr_pos"], tp["thr_dir"], tp["coanda_h"], tp["jet_G"] = pos, d, h, G
        tp["thr_area"] = np.array(np.pi * geom["D"] ** 2 / 4)
    flags["advance"] = bool(np.all(kn["advance"] * (1.0 / np.asarray(dfl["V0"], float)) > 0))
    tp["adv_alpha"] = np.array(kn["advance"] * (1.0 - dfl["wake"]) / np.asarray(dfl["V0"], float))
    flags["xflow"] = v.kind == "thr" and kn["xflow"] * dfl["kx"] > 0
    tp["kx"] = np.array(kn["xflow"] * dfl["kx"])
    flags["jet"] = v.kind == "thr" and kn["jet"] * dfl["ktt"] > 0
    tp["ktt"] = np.array(kn["jet"] * dfl["ktt"])
    flags["coanda"] = v.kind == "thr" and kn["coanda"] * dfl["kco"] > 0
    tp["kco"] = np.array(kn["coanda"] * dfl["kco"])
    flags["prop_rudder"] = v.kind == "fin" and kn["prop_rudder"] * dfl["eta_pr"] > 0
    tp["eta_pr"] = np.array(kn["prop_rudder"] * dfl["eta_pr"])
    if v.kind == "fin":
        tp["prop_area"] = np.array(np.pi * geom["D"] ** 2 / 4)
    # (c) walls
    flags["wall"] = kn["wall"] * dfl["kwall"] > 0
    L, W = pool if pool is not None else v.arena
    l, a, m_eq = _segments(v, geom)
    tp["wall_l"], tp["wall_a"] = l, a
    tp["wall_c"] = kn["wall"] * dfl["kwall"] * m_eq * a ** 3
    tp["pool_half"] = np.array([L / 2, W / 2], float)
    tp["wall_gain"] = np.array(1.0)              # per-episode switch (0 for open-water tasks)
    # (d) memory
    flags["memory"] = kn["memory"] * dfl["f_mem"] > 0
    MA = np.diag(np.diag(p["M"] - getattr(v, "mrb_true", v.mrb)))     # mrb_true: truth.izz (absent = v.mrb)
    f = min(kn["memory"] * dfl["f_mem"], 0.95)
    tp["mem_dA"] = f * np.maximum(np.diag(MA), 0.0)
    tp["mem_beta"] = np.array(dfl["beta_mem"])
    tp["M_hi"] = p["M"] - np.diag(tp["mem_dA"]) if flags["memory"] else p["M"].copy()
    if np.linalg.eigvalsh(0.5 * (tp["M_hi"] + tp["M_hi"].T)).min() <= 0:
        raise ValueError("memory fraction makes the high-frequency mass matrix indefinite")
    # (e) tether
    flags["tether"] = geom.get("tether_attach") is not None and kn["tether"] * dfl["teth"] > 0
    tp["teth_c"] = np.array(0.5 * RHO * dfl["teth_cd"] * dfl["teth_d"] * kn["tether"] * dfl["teth"] / 3.0)
    tp["teth_attach"] = np.asarray(geom.get("tether_attach") or (0.0, 0.0), float)
    tp["teth_anchor"] = np.array([-L / 2, 0.0])
    tp["teth_slack"] = np.array(dfl["teth_slack"])
    info = dict(family=fam, knobs=kn, defaults=dfl, strip=None if cal is None else
                dict(k=float(cal["k"]), xc=float(cal["xc"]), L=float(cal["L"])), pool=(L, W))
    return flags, tp, info


# --------------------------------------------------------------------------------------------------------------- #
# dynamics
# --------------------------------------------------------------------------------------------------------------- #
def _sabs(x, e=1e-6):
    return jnp.sqrt(x * x + e * e)


def tau_thr(flags, tp, nu_r, a):
    shape = a * jnp.abs(a)
    k = jnp.where(a >= 0, tp["kf"], tp["kr"])
    if not (flags["advance"] or flags["xflow"] or flags["jet"] or flags["coanda"]):
        return tp["B"] @ (k * shape)                          # F1 thrust law (identical operations)
    pos, d = tp["thr_pos"], tp["thr_dir"]
    u, v, r = nu_r[0], nu_r[1], nu_r[2]
    Vx = u - pos[:, 1] * r
    Vy = v + pos[:, 0] * r
    Va = Vx * d[:, 0] + Vy * d[:, 1]
    Vp = Vx * d[:, 1] - Vy * d[:, 0]
    T0 = k * shape
    T = T0
    if flags["advance"]:
        T = T - k * tp["adv_alpha"] * jnp.abs(a) * Va
    Vj = jnp.sqrt(2.0 * jnp.abs(T0) / (RHO * tp["thr_area"]) + 0.05 ** 2)
    q = _sabs(Vp) / Vj
    fac = 1.0
    if flags["xflow"]:
        fac = fac * (1.0 - tp["kx"] * jnp.tanh(q))
    if flags["coanda"]:
        h = jnp.where(a >= 0, tp["coanda_h"][:, 0], tp["coanda_h"][:, 1])
        fac = fac * (1.0 - tp["kco"] * h * jnp.exp(-q * q))
    if flags["jet"]:
        Gs = jnp.where((a >= 0)[None, :], tp["jet_G"][:, :, 0], tp["jet_G"][:, :, 1])       # (i, j) by sign of a_j
        w = jnp.tanh(2.0 * (a * a)[None, :] / ((a * a)[:, None] + 1e-2))
        loss = tp["ktt"] * jnp.sum(Gs * w, axis=1)
        fac = fac * (1.0 - 0.8 * jnp.tanh(loss / 0.8))
    return tp["B"] @ (T * fac)


def tau_fin(flags, tp, nu_r, a):
    k0 = jnp.where(a[0] >= 0, tp["kf"][0], tp["kr"][0])
    prop = a[0] * jnp.abs(a[0]) * k0
    u = nu_r[0]
    if not (flags["advance"] or flags["prop_rudder"]):
        return jnp.array([prop, 0.0, 0.0]) + tp["Gd"] * (u * jnp.abs(u)) * a[1]
    T = prop
    if flags["advance"]:
        T = T - k0 * tp["adv_alpha"] * jnp.abs(a[0]) * u
    uR2 = u * jnp.abs(u)
    if flags["prop_rudder"]:
        uR2 = uR2 + tp["eta_pr"] * 2.0 * jnp.maximum(T, 0.0) / (RHO * tp["prop_area"])   # 8T/(rho pi D^2)
    return jnp.array([T, 0.0, 0.0]) + tp["Gd"] * uR2 * a[1]


def strip_force(tp, nu_r):
    x = tp["strip_x"]
    w = nu_r[1] + x * nu_r[2]
    f = -tp["strip_k"] * w * jnp.abs(w)
    return jnp.array([0.0, jnp.sum(f), jnp.sum(x * f)])


def _smax(h, hmin, e=0.01):
    return 0.5 * (h + hmin + jnp.sqrt((h - hmin) ** 2 + e * e))


def wall_T(tp, q, qd):
    """Fluid kinetic energy increment from wall images. q = (X, Y, psi) world, qd = (Xd, Yd, r) relative to water."""
    c, s = jnp.cos(q[2]), jnp.sin(q[2])
    Lx, Ly = tp["pool_half"][0], tp["pool_half"][1]
    T = 0.0
    l, a, cc = tp["wall_l"], tp["wall_a"], tp["wall_c"]
    px = q[0] + c * l
    py = q[1] + s * l
    vx = qd[0] - s * l * qd[2]
    vy = qd[1] + c * l * qd[2]
    hmin = 1.5 * a
    gx = _smax(Lx - px, hmin) ** -3 + _smax(Lx + px, hmin) ** -3
    gy = _smax(Ly - py, hmin) ** -3 + _smax(Ly + py, hmin) ** -3
    Dx = cc * (0.375 * gx + 0.1875 * gy)
    Dy = cc * (0.1875 * gx + 0.375 * gy)
    T = 0.5 * jnp.sum(Dx * vx * vx + Dy * vy * vy)
    return tp["wall_gain"] * T


def _wall_terms_ad(tp, x, nu, nu_r):
    """Reference implementation by automatic differentiation of wall_T (tests compare _wall_terms against it)."""
    psi = x[2]
    c, s = jnp.cos(psi), jnp.sin(psi)
    Jb = jnp.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    q = jnp.array([x[0], x[1], psi])
    qd_r = Jb @ nu_r
    qd = Jb @ nu
    Mw = jax.hessian(lambda z: wall_T(tp, q, z))(qd_r)
    dMq = jax.jvp(lambda qq: jax.grad(lambda z: wall_T(tp, qq, z))(qd_r), (q,), (qd,))[1]    # (dM/dt) qd_r
    dTdq = jax.grad(lambda qq: wall_T(tp, qq, qd_r))(q)
    rot = Jb @ jnp.array([-nu_r[2] * nu_r[1], nu_r[2] * nu_r[0], 0.0])          # d(Jb)/dt nu_r
    Mb = Jb.T @ Mw @ Jb
    Fb = -Jb.T @ (Mw @ rot + dMq - dTdq)
    return Mb, Fb


def _g3(h, hmin, e=0.01):
    """smax(h)^-3 and its derivative wrt h."""
    d = h - hmin
    sq = jnp.sqrt(d * d + e * e)
    m = 0.5 * (h + hmin + sq)
    return m ** -3, -3.0 * m ** -4 * 0.5 * (1.0 + d / sq)


def _wall_terms(tp, x, nu, nu_r):
    """Body-frame added mass (3,3) and generalised force (3,) from the wall Lagrangian
    d/dt dT/dqd - dT/dq (q = world pose, qd relative to the water), written out in closed form."""
    psi = x[2]
    c, s = jnp.cos(psi), jnp.sin(psi)
    Jb = jnp.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    qr = Jb @ nu_r
    qa = Jb @ nu
    Lx, Ly = tp["pool_half"][0], tp["pool_half"][1]
    l, a, cc = tp["wall_l"], tp["wall_a"], tp["wall_c"] * tp["wall_gain"]
    hmin = 1.5 * a
    px, py = x[0] + c * l, x[1] + s * l
    g1, g1p = _g3(Lx - px, hmin)
    g2, g2p = _g3(Lx + px, hmin)
    g3, g3p = _g3(Ly - py, hmin)
    g4, g4p = _g3(Ly + py, hmin)
    gx, gxp = g1 + g2, -g1p + g2p
    gy, gyp = g3 + g4, -g3p + g4p
    Dx, Dy = cc * (0.375 * gx + 0.1875 * gy), cc * (0.1875 * gx + 0.375 * gy)
    Dxx, Dxy, Dyx, Dyy = cc * 0.375 * gxp, cc * 0.1875 * gyp, cc * 0.1875 * gxp, cc * 0.375 * gyp
    rr, ra = qr[2], qa[2]
    vx, vy = qr[0] - s * l * rr, qr[1] + c * l * rr                 # segment velocity rel. water
    pdx, pdy = qa[0] - s * l * ra, qa[1] + c * l * ra                # segment velocity (position rate)
    # mass matrix sum_k J_k^T D_k J_k, J_k = [[1, 0, -s l], [0, 1, c l]]
    Mw = jnp.array([[jnp.sum(Dx), 0.0, jnp.sum(-s * l * Dx)],
                    [0.0, jnp.sum(Dy), jnp.sum(c * l * Dy)],
                    [jnp.sum(-s * l * Dx), jnp.sum(c * l * Dy), jnp.sum(l * l * (s * s * Dx + c * c * Dy))]])
    hx = 0.5 * (Dxx * vx * vx + Dyx * vy * vy)
    hy = 0.5 * (Dxy * vx * vx + Dyy * vy * vy)
    dTdq = jnp.array([jnp.sum(hx), jnp.sum(hy),
                      jnp.sum(-s * l * hx + c * l * hy - Dx * vx * c * l * rr - Dy * vy * s * l * rr)])
    Dxd, Dyd = Dxx * pdx + Dxy * pdy, Dyx * pdx + Dyy * pdy
    jx, jy = -c * l * ra * rr, -s * l * ra * rr                      # Jdot_k qd_r
    wx, wy = Dxd * vx + Dx * jx, Dyd * vy + Dy * jy                  # (Ddot v + D Jdot qd)
    ux, uy = Dx * vx, Dy * vy
    dMq = jnp.array([jnp.sum(wx), jnp.sum(wy),
                     jnp.sum(-s * l * wx + c * l * wy - c * l * ra * ux - s * l * ra * uy)])
    rot = Jb @ jnp.array([-nu_r[2] * nu_r[1], nu_r[2] * nu_r[0], 0.0])
    Mb = Jb.T @ Mw @ Jb
    Fb = -Jb.T @ (Mw @ rot + dMq - dTdq)
    return Mb, Fb


def tether_force(tp, x, nu_r):
    psi = x[2]
    c, s = jnp.cos(psi), jnp.sin(psi)
    lt = tp["teth_attach"]
    Pt = jnp.array([x[0] + c * lt[0] - s * lt[1], x[1] + s * lt[0] + c * lt[1]])
    vb = jnp.array([nu_r[0] - lt[1] * nu_r[2], nu_r[1] + lt[0] * nu_r[2]])        # body-frame attach velocity
    Vt = jnp.array([c * vb[0] - s * vb[1], s * vb[0] + c * vb[1]])
    tv = Pt - tp["teth_anchor"]
    dist = jnp.sqrt(tv @ tv + 1e-6)
    th = tv / dist
    Vp = Vt - (Vt @ th) * th
    Fw = -tp["teth_c"] * (dist + tp["teth_slack"]) * jnp.sqrt(Vp @ Vp + 1e-8) * Vp
    Fb = jnp.array([c * Fw[0] + s * Fw[1], -s * Fw[0] + c * Fw[1]])
    return jnp.array([Fb[0], Fb[1], lt[0] * Fb[1] - lt[1] * Fb[0]])


def make_dynamics(flags, kind):
    """Returns (deriv, step, body_accel, energy) closed over the static flags."""

    def accel(tp, X, a, cur_n, ext=None):
        x = X[:6]
        psi = x[2]
        nu = x[3:6]
        c, s = jnp.cos(psi), jnp.sin(psi)
        vcx = c * cur_n[0] + s * cur_n[1]
        vcy = -s * cur_n[0] + c * cur_n[1]
        nu_c = jnp.array([vcx, vcy, 0.0])
        nu_r = nu - nu_c
        tau = tau_thr(flags, tp, nu_r, a) if kind == "thr" else tau_fin(flags, tp, nu_r, a)
        rhs = tp["Theta"] @ P.phi(nu_r) + tau
        M = tp["M_hi"]
        if flags["crossflow"]:
            rhs = rhs + strip_force(tp, nu_r)
        if flags["memory"]:
            rhs = rhs - tp["mem_dA"] * tp["mem_beta"] * (nu_r - X[6:9])
        if flags["tether"]:
            rhs = rhs + tether_force(tp, x, nu_r)
        if flags["wall"]:
            Mb, Fb = _wall_terms(tp, x, nu, nu_r)
            M = M + Mb
            rhs = rhs + Fb
        if ext is not None:
            rhs = rhs + ext
        nur_dot = jnp.linalg.solve(M, rhs)
        r = nu[2]
        return nur_dot + jnp.array([r * vcy, -r * vcx, 0.0]), nu_r

    def deriv(tp, X, a, cur_n, ext=None):
        x = X[:6]
        psi = x[2]
        nu = x[3:6]
        c, s = jnp.cos(psi), jnp.sin(psi)
        eta_dot = jnp.array([c * nu[0] - s * nu[1], s * nu[0] + c * nu[1], nu[2]])
        nud, nu_r = accel(tp, X, a, cur_n, ext)
        hd = tp["mem_beta"] * (nu_r - X[6:9]) if flags["memory"] else jnp.zeros(3, X.dtype)
        return jnp.concatenate([eta_dot, nud, hd])

    def step(tp, X, a, c, cur_n, dt, ext=None):
        """planar.rk4_lag on the augmented state (exact lag at the RK4 stage times)."""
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
        """Kinetic energy incl. wall images + memory storage (no current)."""
        nu = X[3:6]
        E = 0.5 * nu @ tp["M_hi"] @ nu
        if flags["memory"]:
            E = E + 0.5 * jnp.sum(tp["mem_dA"] * X[6:9] ** 2)
        if flags["wall"]:
            psi = X[2]
            c, s = jnp.cos(psi), jnp.sin(psi)
            qd = jnp.array([c * nu[0] - s * nu[1], s * nu[0] + c * nu[1], nu[2]])
            E = E + wall_T(tp, X[:3], qd)
        return E
    return deriv, step, body_accel, energy
