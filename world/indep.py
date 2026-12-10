"""Independent-truth tier: physics the model card's structure cannot represent exactly (REALITY.md §2, §5).

The world's default ("Fossen") truth is CRANE marine6 (Fossen 2011 eq. 10.1) plus the plant's external wrenches.
That is the same structure family as hydroid's card (M nu_dot + C nu + D(nu) nu + g = tau), so a fit that wins on
it may win partly because truth and card share a form (a circular check). This tier switches on, per vehicle, five
effects with a different functional form, each with a cited default and a sweep range (docs/SOURCES.md §10):

  strip     cross-flow drag integrated over the hull on EVERY vehicle (lateral v, r, p and vertical w, q):
            station weights from the body's own volume columns (immersed sectional area S(x) for box hulls,
            sqrt(S) = local diameter for bodies of revolution), the scale chosen so pure sway / pure yaw (heave /
            pitch) reproduce the card's Y_v|v|, N_r|r| (Z_w|w|, M_q|q|); the lateral strip acts at the height of
            the lateral-area centroid (heel moment in turns). Couples v and r as sum_j k_j (v + x_j r)|v + x_j r|:
            not a polynomial in v, r. Faltinsen 1990 §6; Fossen 2011 §6.4.3 eq. 6.63; lab/truth/f1b.py (a).
  damping   an alternative damping-formula family for the translational axes: drag on the resultant relative
            velocity, F_i = -c_i f(Re) u_i sqrt(u_i^2 + kappa sum_{j!=i} u_j^2) (Morison drag on the resultant
            velocity, Sarpkaya & Isaacson 1981 ch. 5; Hoerner 1965 ch. 3: bluff 3-D bodies in oblique flow;
            kappa = 0 is the cross-flow/independence principle of slender hulls) with Reynolds-dependent
            coefficients: streamlined surge (ASV, torpedo) = skin friction max(Blasius 1.328/sqrt(Re),
            Prandtl-Schlichting 0.455/(log10 Re)^2.58 - 1700/Re) (Schlichting & Gersten 2017 ch. 18); bluff axes
            C_D(Re_d) = C_inf (1 + 10 Re_d^(-2/3)) (White 2006, Viscous Fluid Flow, cylinder fit) on a member size
            d. Replaces the card's linear floor + quadratic term of those axes (calibrated equal at U_ref on a pure
            axis motion); on strip axes the Re factor and kappa act on each station.
  memory    frequency-dependent added mass (Cummins 1962), first-order approximation per DOF: a fraction f of the
            added mass acts through a filter of corner beta, A(w) = A_inf + dA beta^2/(beta^2 + w^2),
            B(w) = dA beta w^2/(beta^2 + w^2) >= 0 (Perez & Fossen 2008 low-order radiation models; Eidsvik &
            Schjolberg 2016: open-frame ROV added mass varies ~2x with frequency / KC). Hidden states h (6):
            tau_mem = -dA beta (nu_r - h), h_dot = beta (nu_r - h); the kernel carries M - dA. Low-frequency mass
            = the Fossen truth's M.
  thruster  thruster-hull and thruster-thruster interaction that depend on vehicle velocity and on the other
            thrusters' commands (on top of the Fossen tier's linear K_T(J) and cross-flow loss):
            Coanda jet-hull attachment loss k_co h_i exp(-(V_perp/V_jet)^2), h_i = fraction of the jet path
            (one body length) within D/2 of the hull columns (Lehn 1980 NSFI R-102.80; Nienhuis 1992, losses up
            to ~30 %), relaxed as cross-flow detaches the jet; jet interaction: a thruster in another's slipstream
            loses 0.75^((s/D)^(2/3)) x exp(-(angle/12 deg)^2), weighted by the relative thrust (Dang & Laheij 2004;
            DNV-RP-E307; Albertson et al. 1950 jet half-angle), loss = 0.8 tanh(k_tt sum / 0.8).
  wall      confined water by images on several sphere-equivalent segments instead of one (Milne-Thomson 1968
            §16; Brennen 1982): per segment, added mass m_k (1 + 3/8 (a/h)^3) normal / (1 + 3/16 (a/h)^3)
            parallel to each wall and the floor (and the free surface for submerged vehicles; ASVs: double body,
            rigid lid), forces from the Lagrangian of the configuration-dependent fluid kinetic energy (bank
            suction 3 pi rho a^6 U^2 / (16 h^4) for a sphere, cushion on approach, bow-out yaw moment from the
            segment lever arms; conservative). Replaces the Fossen tier's single-sphere image.

Use: ``veh = indep.apply(vehicles.load('owner_cat'))`` (all knobs at their defaults) or
``indep.apply(veh, {'memory': 1, 'wall': 2})``; generated vehicles: ``generate.profile(seed, truth='indep')``.
The plant reads ``veh.indep``; ``None`` (default) is the Fossen tier, bit-identical to before.
"""
from __future__ import annotations

import math

import numpy as np

KNOBS = ('strip', 'damping', 'memory', 'thruster', 'wall')
NU_W = 0.893e-6          # kinematic viscosity, fresh water 25 C (as vehicles.ittc57)

# defaults per body class; each value: (default, sweep range, source) — copied to docs/SOURCES.md §10
DEFAULTS = {
    'asv': dict(kappa=0.0, d_member=None, f_mem=0.3, beta=2.0, k_co=0.15, k_tt=1.0, n_seg_x=3, wall_gain=1.0,
                U_ref_u=0.5, U_ref_t=0.25),
    'frame': dict(kappa=1.0, d_member=0.03, f_mem=0.3, beta=1.0, k_co=0.10, k_tt=1.0, n_seg_x=2, wall_gain=1.0,
                  U_ref_u=0.5, U_ref_t=0.25),
    'torpedo': dict(kappa=0.0, d_member=None, f_mem=0.1, beta=1.0, k_co=0.0, k_tt=0.0, n_seg_x=4, wall_gain=1.0,
                    U_ref_u=0.5, U_ref_t=0.25),
}
RANGES = {
    'kappa': ((0.0, 1.0), 'Hoerner 1965 ch. 3 / Sarpkaya & Isaacson 1981: 0 = independence principle (slender), '
                          '1 = drag on the resultant velocity (bluff frame)'),
    'd_member': ((0.01, 0.1), 'ASSUMED frame member / thruster-duct size for Re_d (m)'),
    'f_mem': ((0.1, 0.5), 'Eidsvik & Schjolberg 2016 (~2x added-mass variation with KC/frequency); f1b DEFAULTS'),
    'beta': ((0.5, 4.0), 'Perez & Fossen 2008 low-order radiation fits (corner ~ 1-2 rad/s for 1 m craft); f1b'),
    'k_co': ((0.0, 0.3), 'Lehn 1980; Nienhuis 1992 (Coanda losses up to ~30 %)'),
    'k_tt': ((0.0, 1.0), 'Dang & Laheij 2004 / DNV-RP-E307 in-line formula is the upper bound'),
    'n_seg_x': ((1, 6), 'segments along x per hull (ASSUMED discretisation)'),
    'wall_gain': ((1.0, 3.0), 'sphere-equivalent is a lower bound for slender bodies (bank-effect fits ~2-3x); f1b'),
    'U_ref_u': ((0.3, 1.0), 'ASSUMED calibration speed (alt damping = card damping at U_ref, pure surge)'),
    'U_ref_t': ((0.1, 0.5), 'ASSUMED calibration speed for sway / heave'),
}


def body_class(veh) -> str:
    if veh.surface:
        return 'asv'
    parts = veh.data.get('world', {}).get('volumeGeometry', {}).get('value', {}).get('parts', [])
    if any(p.get('kind') == 'myring' for p in parts):
        return 'torpedo'
    return 'frame'


def parse_knobs(knobs) -> dict:
    """'all' / None -> every knob 1; 'none' -> every knob 0; 'strip,memory' -> those at 1; dict -> as given."""
    if knobs is None or knobs == 'all':
        return {k: 1.0 for k in KNOBS}
    if knobs == 'none':
        return {k: 0.0 for k in KNOBS}
    if isinstance(knobs, str):
        names = [s.strip() for s in knobs.split(',') if s.strip()]
        bad = set(names) - set(KNOBS)
        if bad:
            raise ValueError(f'unknown knobs {sorted(bad)}; valid {KNOBS}')
        return {k: (1.0 if k in names else 0.0) for k in KNOBS}
    kn = {k: 0.0 for k in KNOBS}
    for k, v in dict(knobs).items():
        if k not in KNOBS:
            raise ValueError(f'unknown knob {k}; valid {KNOBS}')
        kn[k] = float(v)
    return kn


def apply(veh, knobs='all', overrides=None):
    """A copy of the vehicle carrying the independent-truth switch (``veh.indep``)."""
    v = veh.copy()
    v.indep = dict(knobs=parse_knobs(knobs), overrides=dict(overrides or {}))
    return v


def params(veh) -> dict:
    """Effective parameters (class defaults, overrides)."""
    p = dict(DEFAULTS[body_class(veh)])
    p.update((veh.indep or {}).get('overrides', {}))
    return p


# ============================================================================================ geometry helpers
def immersed_columns(cols, volume, surface):
    """Per column immersed height at rest: submerged craft all of it; ASV at the waterline z_w that displaces
    ``volume`` (bisection on the column bottoms)."""
    cols = np.asarray(cols, float)
    H = cols[:, 4]
    if not surface:
        return H.copy(), None
    bot = cols[:, 2] + 0.5 * H
    top = cols[:, 2] - 0.5 * H

    def vol(zw):
        return float(np.sum(cols[:, 3] * np.clip(bot - np.maximum(zw, top), 0.0, H)))
    lo, hi = float(top.min()), float(bot.max())
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if vol(mid) > volume:
            lo = mid
        else:
            hi = mid
    zw = 0.5 * (lo + hi)
    return np.clip(bot - np.maximum(zw, top), 0.0, H), zw


def strip_geometry(veh, cols, n, which):
    """(unit stations u_j (centred on the weighted centroid, span 1), weights w_j (mean 1), lever z of the area
    centroid) of the lateral ('lateral') or vertical strip from the body's columns."""
    cls = body_class(veh)
    hi_, zw = immersed_columns(cols, veh.volume, veh.surface)
    cx = cols[:, 0]
    m = hi_ > 1e-9
    ux = np.unique(np.round(cx[m], 6))
    dxc = float(np.min(np.diff(ux))) if len(ux) > 1 else float(np.sqrt(cols[m, 3]).max())
    x0, x1 = float(cx[m].min() - 0.5 * dxc), float(cx[m].max() + 0.5 * dxc)
    edges = np.linspace(x0, x1, n + 1)
    xc = 0.5 * (edges[:-1] + edges[1:])
    Vc = cols[:, 3] * hi_
    zc_col = (zw + 0.5 * hi_) if veh.surface else cols[:, 2]
    # each column's volume spread uniformly over its own x extent [cx - dx/2, cx + dx/2] (overlap with stations)
    lo_c, hi_c = cx - 0.5 * dxc, cx + 0.5 * dxc
    ov = np.clip(np.minimum(hi_c[:, None], edges[None, 1:]) - np.maximum(lo_c[:, None], edges[None, :-1]), 0.0, None)
    ov = ov / dxc
    S = (Vc[:, None] * ov).sum(axis=0)
    zsum = ((Vc * zc_col)[:, None] * ov).sum(axis=0)
    if cls == 'torpedo':
        w = np.sqrt(np.maximum(S, 0.0))
    elif which == 'lateral':
        w = S.copy()
    else:
        w = (S > 1e-12).astype(float)
    if w.sum() <= 0:
        w = np.ones(n)
    w = w / w.mean()
    xbar = float(np.sum(w * xc) / np.sum(w))
    u = (xc - xbar) / (x1 - x0)
    zbar = float(np.sum(zsum) / max(np.sum(S), 1e-12))
    return u, w, zbar


def segments(veh, cols, n_x):
    """Sphere-equivalent image segments: rows [lx, ly, lz, a, mass_share]. Columns are split by hull (gaps in y
    for multi-hull ASVs) and into ``n_x`` slices along x; each segment's volume -> radius (ASV: double body)."""
    hi_, zw = immersed_columns(cols, veh.volume, veh.surface)
    m = hi_ > 1e-9
    C = cols[m]
    V = C[:, 3] * hi_[m]
    zc = (zw + 0.5 * hi_[m]) if veh.surface else C[:, 2]
    ys = np.sort(np.unique(np.round(C[:, 1], 4)))
    w_typ = float(np.sqrt(C[:, 3]).max())
    groups = np.zeros(len(C), int)
    gid = 0
    edges = [ys[0]]
    for a, b in zip(ys[:-1], ys[1:]):
        if b - a > 2.5 * w_typ:
            gid += 1
            edges.append(b)
    gy = np.searchsorted(np.array(edges), np.round(C[:, 1], 4), side='right') - 1
    groups = gy
    out = []
    Vt = float(V.sum())
    for gi in np.unique(groups):
        s = groups == gi
        x = C[s, 0]
        xe = np.linspace(x.min() - 1e-9, x.max() + 1e-9, n_x + 1)
        kx = np.clip(np.searchsorted(xe, x, side='right') - 1, 0, n_x - 1)
        for j in range(n_x):
            t = kx == j
            if not np.any(t):
                continue
            Vs = float(V[s][t].sum())
            if Vs <= 0:
                continue
            c = np.array([np.sum(V[s][t] * C[s][t, 0]), np.sum(V[s][t] * C[s][t, 1]), np.sum(V[s][t] * zc[s][t])]) / Vs
            Vr = 2.0 * Vs if veh.surface else Vs
            a = (3.0 * Vr / (4.0 * math.pi)) ** (1.0 / 3.0)
            out.append([c[0], c[1], c[2], a, Vs / Vt])
    return np.array(out, float)


def _box_dist(p, lo, hi):
    d = np.maximum(np.maximum(lo - p, 0.0), p - hi)
    return np.sqrt(np.sum(d * d, axis=-1))


def coanda_h(pos, d, D, cols, length, n=200):
    """Fraction of the jet path (length ``length``) of a thruster at ``pos`` blowing along ``-sign d`` that runs
    within D/2 of the hull columns, for forward (positive thrust) and reverse thrust."""
    cols = np.asarray(cols, float)
    w = np.sqrt(cols[:, 3])
    lo = np.column_stack([cols[:, 0] - w / 2, cols[:, 1] - w / 2, cols[:, 2] - cols[:, 4] / 2])
    hi = np.column_stack([cols[:, 0] + w / 2, cols[:, 1] + w / 2, cols[:, 2] + cols[:, 4] / 2])
    out = []
    s = (np.arange(n) + 0.5) / n * length
    for sg in (1.0, -1.0):
        e = -sg * np.asarray(d, float)
        pts = np.asarray(pos, float)[None, :] + (0.5 * D + s)[:, None] * e[None, :]
        near = np.zeros(n, bool)
        for i in range(len(cols)):
            near |= _box_dist(pts, lo[i], hi[i]) <= 0.5 * D
        out.append(float(near.mean()))
    return out


def jet_matrix(P, Dd, Dv):
    """G[i, j, s]: in-line jet loss factor of thruster i in thruster j's slipstream (s = 0 forward, 1 reverse
    thrust of j): 0.75^((s/D_j)^(2/3)) exp(-(angle/12 deg)^2) (Dang & Laheij 2004; DNV-RP-E307; Albertson 1950)."""
    n = len(P)
    G = np.zeros((n, n, 2))
    phic = math.radians(12.0)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            for k, sg in enumerate((1.0, -1.0)):
                e = -sg * Dd[j]
                dv = P[i] - P[j]
                s = float(np.linalg.norm(dv))
                if s < 1e-9:
                    continue
                ang = math.acos(float(np.clip(dv @ e / s, -1.0, 1.0)))
                G[i, j, k] = 0.75 ** ((s / Dv[j]) ** (2.0 / 3.0)) * math.exp(-(ang / phic) ** 2)
    return G


# ============================================================================================ friction / drag laws
def cf_friction(Re):
    """Skin friction of a flat plate through transition: max(Blasius laminar, Prandtl-Schlichting)."""
    Re = max(float(Re), 1e3)
    return max(1.328 / math.sqrt(Re), 0.455 / math.log10(Re) ** 2.58 - 1700.0 / Re)


def cd_bluff(Re):
    """Bluff-member drag shape C_D / C_inf = 1 + 10 Re^(-2/3) (White 2006 cylinder fit, 1 < Re < 2e5)."""
    Re = max(float(Re), 1.0)
    return 1.0 + 10.0 * Re ** (-2.0 / 3.0)
