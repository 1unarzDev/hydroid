"""HydroGen v0 grammar: the four core families of sim_architecture.md §2, deterministic from (family, seed).

    p = sample_params("rov", 17)        # grammar parameters (a plain dict; named vehicles supply their own)
    d = build("rov", p, seed=17)        # Design: parts, thrusters, fins, hull, sensors
    d = generate("rov", 17)             # both steps

Families: ``rov`` (open-frame ROV), ``torpedo`` (torpedo AUV), ``mono`` (monohull ASV), ``multi`` (catamaran /
trimaran ASV). Actuation covers fixed, steerable (azimuth), redundant (10-thruster ROV, 8-thruster heavy),
asymmetric (pose jitter, one-sided payload) and failed/derated thrusters. Coefficients are never sampled here: the
grammar only produces geometry, parts and masses, from which both chains derive hydrodynamics.
"""
from __future__ import annotations

import numpy as np

from hydroid_research.gen.geom import (Design, Fin, Prim, Thruster, G, RHO_FRESH, RHO_SEA, hull_displacement,
                              mass_props, myring_table)

FAMILIES = ("rov", "torpedo", "mono", "multi")                 # core (DEV / ID / UNUSUAL)
UNSEEN = ("sphere", "glider", "workclass")                     # held-out families (UNSEEN-FAM split only)
ALL_FAMILIES = FAMILIES + UNSEEN
FAMILY_CODE = {"rov": 11, "torpedo": 12, "mono": 13, "multi": 14, "sphere": 21, "glider": 22, "workclass": 23}

# Thruster catalog. Truth-chain fields: Kt0/Kt_rev (bollard open-water thrust coefficients, T = Kt rho n^2 D^4),
# n_nom (rev/s at V_nom). Prior-chain fields: P_e (rated electrical power at V_nom, W; datasheet-class number) and
# rev_ratio_sheet (datasheet reverse/forward ratio). Mass/volume/lag/deadband are shared datasheet facts.
# T200/T500 numbers: Blue Robotics product pages (T200 16 V 5.25/4.10 kgf; ~390 W) [vendor, cite facts only];
# Kt0 back-solved once from the T200 16 V forward value and reused for the family (truth-only). T_sheet
# (datasheet bollard thrust at V_nom) is used ONLY by the grammar to size propulsion (thrust-to-weight rule).
# auv_prop: constant tip speed when the grammar scales the diameter (n ~ 1/D).
CATALOG = {
    "bilge":    dict(D=0.035, n_nom=50.0, V_nom=12.0, Kt0=0.25, Kt_rev=0.15, P_e=24.0, T_sheet=1.2, rev_ratio_sheet=0.6,
                     mass=0.30, vol=1.6e-4, tau=0.15, db=0.10),
    "T200":     dict(D=0.076, n_nom=63.3, V_nom=16.0, Kt0=0.384, Kt_rev=0.30, P_e=390.0, T_sheet=51.5, rev_ratio_sheet=0.78,
                     mass=0.344, vol=1.9e-4, tau=0.05, db=0.06),
    "T500":     dict(D=0.105, n_nom=58.3, V_nom=24.0, Kt0=0.38, Kt_rev=0.285, P_e=1100.0, T_sheet=157.0, rev_ratio_sheet=0.75,
                     mass=0.75, vol=4.2e-4, tau=0.08, db=0.06),
    "auv_prop": dict(D=0.086, n_nom=25.0, V_nom=30.0, Kt0=0.30, Kt_rev=0.15, P_e=60.0, T_sheet=10.0, rev_ratio_sheet=0.5,
                     mass=0.6, vol=3.0e-4, tau=0.30, db=0.03),
    "hyd":      dict(D=0.38, n_nom=25.0, V_nom=1.0, Kt0=0.14, Kt_rev=0.10, P_e=6000.0, T_sheet=1800.0,
                     rev_ratio_sheet=0.7, mass=40.0, vol=0.02, tau=0.3, db=0.05),     # work-class hydraulic (generic;
    # sized so work-class top speeds land near the typical 1-3 kn, not tuned on any downstream result)
    "trolling": dict(D=0.20, n_nom=15.0, V_nom=12.0, Kt0=0.35, Kt_rev=0.21, P_e=360.0, T_sheet=133.0, rev_ratio_sheet=0.6,
                     mass=4.5, vol=1.5e-3, tau=0.30, db=0.05),
    "outboard": dict(D=0.18, n_nom=25.0, V_nom=24.0, Kt0=0.30, Kt_rev=0.165, P_e=1000.0, T_sheet=200.0, rev_ratio_sheet=0.55,
                     mass=6.0, vol=2.0e-3, tau=0.30, db=0.05),
}

SENSOR_CATALOG = {
    "imu_consumer": dict(rate=100, gyro_noise=3e-3, gyro_bias=1e-3, acc_noise=0.03, latency=0.01),
    "imu_tactical": dict(rate=200, gyro_noise=3e-4, gyro_bias=1e-5, acc_noise=0.005, latency=0.005),
    "pressure": dict(rate=20, noise=0.005, latency=0.02),
    "compass": dict(rate=20, noise=0.03, bias=0.05, latency=0.02),
    "gnss": dict(rate=5, noise=0.5, latency=0.1),
    "gnss_rtk": dict(rate=10, noise=0.02, latency=0.1),
    "usbl": dict(rate=1, noise=0.1, latency=0.5, dropout=0.1),
    "optical_track": dict(rate=50, noise=0.003, latency=0.02, dropout=0.02),
    "dvl": dict(rate=8, noise=0.01, min_alt=0.3, latency=0.1),
    "wall_sonar": dict(rate=10, noise=0.02, max_range=30.0),
}


def _rng(family, seed, salt=0):
    return np.random.default_rng([FAMILY_CODE[family], int(seed), salt])


def _lu(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def _sensors(rng, underwater):
    s = ["imu_tactical" if rng.random() < 0.3 else "imu_consumer", "compass"]
    if underwater:
        s += ["pressure"]
        s += ["optical_track" if rng.random() < 0.5 else "usbl"]
        if rng.random() < 0.3:
            s += ["dvl"]
        if rng.random() < 0.5:
            s += ["wall_sonar"]
    else:
        s += ["gnss_rtk" if rng.random() < 0.4 else "gnss"]
        if rng.random() < 0.3:
            s += ["wall_sonar"]
    out = []
    for k in s:
        spec = dict(SENSOR_CATALOG[k])
        spec["type"] = k
        spec["pos"] = [float(rng.uniform(-0.1, 0.1)), float(rng.uniform(-0.05, 0.05)), float(rng.uniform(-0.05, 0.05))]
        out.append(spec)
    return out


def _faults(rng, p_fail=0.12, p_derate=0.12):
    u = rng.random()
    if u < p_fail:
        return "fail", 0.0
    if u < p_fail + p_derate:
        return "derate", float(rng.uniform(0.4, 0.8))
    return "none", 1.0


def _thr_prim(t: Thruster, cat):
    D = t.prop_d or cat["D"]
    ax = int(np.argmax(np.abs(t.dir)))
    return Prim(f"thr_{t.name}", "cyl", t.pos, (0.65 * D, 1.2 * D), cat["mass"], cat["vol"], axis=ax,
                role="thruster")


# =============================================================================================================== #
# Open-frame ROV
# =============================================================================================================== #
ROV_LAYOUTS = ("vectored6", "heavy8", "eps6", "simple4", "red10")


def sample_rov(rng):
    Lx = _lu(rng, 0.30, 1.10)
    p = dict(
        Lx=Lx, Ly=Lx * rng.uniform(0.75, 1.40), Lz=Lx * rng.uniform(0.45, 0.85),
        frame=str(rng.choice(["plates", "tubes"])), plate_t=rng.uniform(0.008, 0.016),
        porosity=rng.uniform(0.3, 0.7), rail_r=rng.uniform(0.008, 0.02),
        tube_D=float(np.clip(rng.uniform(0.18, 0.40) * Lx, 0.07, 0.30)), tube_L=rng.uniform(0.45, 0.75),
        tube_rho=rng.uniform(450, 750), batt_frac=rng.uniform(0.6, 0.9), batt_L=rng.uniform(0.35, 0.6),
        batt_rho=rng.uniform(1000, 1500), second_tube=bool(rng.random() < 0.3),
        manipulator=bool(rng.random() < 0.25), skid=bool(rng.random() < 0.2), n_lights=int(rng.integers(0, 5)),
        layout=str(rng.choice(ROV_LAYOUTS, p=[0.3, 0.25, 0.2, 0.15, 0.1])), vec_angle=rng.uniform(30, 60),
        asym=bool(rng.random() < 0.3), jitter_seed=int(rng.integers(1 << 30)), ballast_frac=rng.uniform(0.02, 0.08),
        net_buoy=rng.uniform(0.005, 0.03), foam_rho=rng.uniform(250, 420), voltage=float(rng.choice([12.0, 14.8, 16.0])),
        rho=RHO_FRESH)
    p["fault"], p["health"] = _faults(rng)
    p["fault_idx_u"] = rng.random()
    return p


def _rov_thrusters(p, model):
    hx, hy, hz = p["Lx"] / 2, p["Ly"] / 2, p["Lz"] / 2
    a = np.deg2rad(p["vec_angle"])
    ca, sa = np.cos(a), np.sin(a)
    horiz = []
    for sx in (1, -1):
        for sy in (1, -1):
            d = (ca, -sy * sa, 0.0) if sx > 0 else (-ca, -sy * sa, 0.0)
            horiz.append(((0.75 * sx * hx, 0.8 * sy * hy, 0.0), d))
    vert4 = [((0.6 * sx * hx, 0.75 * sy * hy, -0.3 * hz), (0.0, 0.0, 1.0)) for sx in (1, -1) for sy in (1, -1)]
    vert2 = [((0.0, 0.75 * sy * hy, -0.3 * hz), (0.0, 0.0, 1.0)) for sy in (1, -1)]
    lay = p["layout"]
    if lay == "vectored6":
        spec, dofs = horiz + vert2, (0, 1, 2, 3, 5)
    elif lay == "heavy8":
        spec, dofs = horiz + vert4, (0, 1, 2, 3, 4, 5)
    elif lay == "eps6":
        spec = [((0.0, 0.85 * sy * hy, 0.0), (1.0, 0.0, 0.0)) for sy in (1, -1)]
        spec += [((0.7 * sx * hx, 0.0, 0.2 * hz), (0.0, 1.0, 0.0)) for sx in (1, -1)] + vert2
        dofs = (0, 1, 2, 3, 5)
    elif lay == "simple4":
        spec = [((0.0, 0.85 * sy * hy, 0.0), (1.0, 0.0, 0.0)) for sy in (1, -1)]
        spec += [((0.0, 0.0, -0.3 * hz), (0.0, 0.0, 1.0)), ((0.0, 0.0, 0.3 * hz), (0.0, 1.0, 0.0))]
        dofs = (0, 1, 2, 5)
    elif lay == "red10":
        spec = horiz + vert4 + [((0.0, 0.92 * sy * hy, 0.3 * hz), (1.0, 0.0, 0.0)) for sy in (1, -1)]
        dofs = (0, 1, 2, 3, 4, 5)
    else:
        raise ValueError(lay)
    jr = np.random.default_rng(p["jitter_seed"])
    out = []
    for i, (pos, d) in enumerate(spec):
        pos, d = np.array(pos, float), np.array(d, float)
        if p["asym"]:
            pos = pos + jr.uniform(-0.12, 0.12, 3) * np.array([hx, hy, hz])
            ang = np.deg2rad(jr.uniform(-10, 10))
            c, s = np.cos(ang), np.sin(ang)
            d = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1], d[2]])
            d /= np.linalg.norm(d)
        out.append(Thruster(f"T{i + 1}", model, tuple(pos), tuple(d)))
    if p["fault"] != "none":
        k = int(p["fault_idx_u"] * len(out)) % len(out)
        out[k].health = p["health"]
    return out, dofs


def build_rov(p, seed=0, name=None):
    rho = p["rho"]
    Lx, Ly, Lz = p["Lx"], p["Ly"], p["Lz"]
    hx, hy, hz = Lx / 2, Ly / 2, Lz / 2
    prims = []
    if p["frame"] == "plates":
        t = p["plate_t"]
        for sy in (1, -1):
            vol = Lx * 0.92 * Lz * t * (1 - p["porosity"])
            prims.append(Prim(f"plate_{sy}", "box", (0.0, sy * (hy - t / 2), 0.0), (Lx, t, 0.92 * Lz), 960 * vol, vol,
                              porosity=p["porosity"], role="plate"))
        for sx in (1, -1):
            for sz in (1, -1):
                vol = 0.02 * Lz * 0.02 * Ly
                prims.append(Prim(f"bar_{sx}{sz}", "box", (sx * 0.85 * hx, 0.0, sz * 0.85 * hz),
                                  (0.02 * Lz + 0.01, Ly - 2 * t, 0.02 * Lz + 0.01), 960 * vol, vol, role="frame"))
    else:
        r = p["rail_r"]
        ri = 0.8 * r
        for ax, L in ((0, Lx), (1, Ly), (2, Lz)):
            others = [i for i in range(3) if i != ax]
            for s1 in (1, -1):
                for s2 in (1, -1):
                    pos = np.zeros(3)
                    pos[others[0]] = s1 * [hx, hy, hz][others[0]]
                    pos[others[1]] = s2 * [hx, hy, hz][others[1]]
                    solid = np.pi * (r * r - ri * ri) * L
                    prims.append(Prim(f"rail{ax}{s1}{s2}", "cyl", tuple(pos), (r, L), 1400 * solid, solid, axis=ax,
                                      role="frame"))
    # sealed tubes
    De, Le = p["tube_D"], p["tube_L"] * Lx
    Ve = np.pi * De ** 2 / 4 * Le
    prims.append(Prim("elec_tube", "cyl", (0.0, 0.0, -0.1 * hz), (De / 2, Le), p["tube_rho"] * Ve, Ve, role="tube",
                      end="dome"))
    prims.append(Prim("dome", "sph", (Le / 2, 0.0, -0.1 * hz), (0.5 * De,), 0.1 * p["tube_rho"] * Ve,
                      2.0 / 3.0 * np.pi * (0.5 * De) ** 3, role="dome"))
    Db, Lb = p["batt_frac"] * De, p["batt_L"] * Lx
    Vb = np.pi * Db ** 2 / 4 * Lb
    prims.append(Prim("batt_tube", "cyl", (-0.05 * Lx, 0.0, 0.6 * hz), (Db / 2, Lb), p["batt_rho"] * Vb, Vb,
                      role="tube"))
    if p["second_tube"]:
        prims.append(Prim("aux_tube", "cyl", (0.0, 0.55 * hy, 0.45 * hz), (0.3 * De, 0.5 * Le),
                          700 * np.pi * (0.3 * De) ** 2 * 0.5 * Le, np.pi * (0.3 * De) ** 2 * 0.5 * Le, role="tube"))
    for i in range(p["n_lights"]):
        y = (-1) ** i * (0.3 + 0.15 * (i // 2)) * hy
        prims.append(Prim(f"light{i}", "cyl", (0.95 * hx, y, -0.5 * hz), (0.02, 0.06), 0.15, 7.5e-5, axis=0))
    if p["manipulator"]:
        side = 0.35 * hy if p["asym"] else 0.0
        dims = (0.45 * Lx, 0.12 * Ly, 0.12 * Lz)
        vol = 0.5 * np.prod(dims)
        prims.append(Prim("manip", "box", (hx + 0.1 * Lx, side, 0.7 * hz), dims, 2500 * vol, vol, role="payload"))
    if p["skid"]:
        dims = (0.8 * Lx, 0.8 * Ly, 0.25 * Lz)
        vol = 0.15 * np.prod(dims)
        prims.append(Prim("skid", "box", (0.0, 0.0, hz + dims[2] / 2), dims, 1800 * vol, vol, role="skid",
                          porosity=0.6))
    V_est = sum(q.disp for q in prims) * rho
    model = p.get("thruster_model") or \
        ("bilge" if V_est < 2.5 else ("T200" if V_est < 45 else ("T500" if V_est < 400 else "hyd")))
    cat = CATALOG[model]
    thr, dofs = _rov_thrusters(p, model)
    prims += [_thr_prim(t, cat) for t in thr]
    # ballast (lead, low) then foam (top) for target net buoyancy
    mp0 = mass_props(prims)
    mb = p["ballast_frac"] * mp0["m"]
    lead = [Prim(f"lead{i}", "box", (0.6 * sx * hx, 0.6 * sy * hy, 0.95 * hz), (0.04, 0.04, (mb / 4 / 11340) / 0.0016),
                 mb / 4, mb / 4 / 11340, role="ballast") for i, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)])]
    prims += lead
    mp1 = mass_props(prims)
    W = mp1["m"]
    Bm = rho * mp1["V"]
    # (rho - rho_f) Vf = (1 + net) W - Bm   (masses in kg)
    need = (1 + p["net_buoy"]) * W - Bm
    rf = p["foam_rho"]
    Vf = max(need, 0.0) / (rho - rf) if need > 0 else 0.0
    # if already too buoyant, more lead: (11340-rho) Vl = Bm - (1+net) W -> lead mass
    if need < 0:
        extra = -need / (1 - rho / 11340) / (1 + p["net_buoy"])
        prims.append(Prim("lead_extra", "box", (0.0, 0.0, 0.95 * hz), (0.05, 0.05, 0.05), extra, extra / 11340,
                          role="ballast"))
        Vf = 0.0
    hf = Vf / (0.8 * Lx * 0.8 * Ly) if Vf > 0 else 0.0
    if Vf > 0:
        prims.append(Prim("foam", "box", (0.0, 0.0, -hz + hf / 2), (0.8 * Lx, 0.8 * Ly, hf), rf * Vf, Vf, role="foam"))
    tags = dict(layout=p["layout"], fault=p["fault"], asym=p["asym"], foam_h_over_Lz=hf / Lz, thruster_model=model)
    return Design("rov", seed, name or f"rov_{seed}", rho, p["voltage"], prims, thr, [], {}, [], p["layout"],
                  dofs, tags)


# =============================================================================================================== #
# Torpedo AUV
# =============================================================================================================== #
def sample_torpedo(rng):
    D = _lu(rng, 0.10, 0.50)
    LD = rng.uniform(4.0, 12.0)
    L = LD * D
    fa, fc = rng.uniform(0.10, 0.20), rng.uniform(0.20, 0.35)
    p = dict(D=D, a=fa * L, c=fc * L, b=(1 - fa - fc) * L, n=rng.uniform(1.5, 3.0), theta=rng.uniform(0.2, 0.5),
             fin_cfg=str(rng.choice(["cruciform", "x"], p=[0.75, 0.25])), fin_span=rng.uniform(0.3, 0.6) * D,
             fin_chord=rng.uniform(0.3, 0.6) * D, fin_tc=rng.uniform(0.08, 0.15), fin_x=rng.uniform(0.04, 0.10),
             actuation=str(rng.choice(["stern", "hover"], p=[0.7, 0.3])), prop_scale=rng.uniform(0.8, 1.1),
             mass_jitter=int(rng.integers(1 << 30)), keel_frac=rng.uniform(0.03, 0.08), bg_frac=rng.uniform(0.02, 0.08),
             net_buoy=rng.uniform(0.003, 0.02), voltage=float(rng.choice([24.0, 30.0])), rho=RHO_FRESH,
             appendages=int(rng.integers(0, 4)))
    p["fault"], p["health"] = _faults(rng, 0.08, 0.10)
    p["fault_idx_u"] = rng.random()
    return p


def rf_mid(x, r, xq):
    return float(np.interp(xq, x[::-1], r[::-1]))


def _retrim_keel(prims, L):
    """Move the keel so that x_G = x_B with every part present (static pitch trim)."""
    mp_ = mass_props(prims)
    k_i = [i for i, q in enumerate(prims) if q.name == "keel"][0]
    kq = prims[k_i]
    xk_new = kq.pos[0] + (mp_["m"] * (mp_["cb"][0] - mp_["cg"][0])) / kq.mass
    prims[k_i] = Prim("keel", "box", (float(np.clip(xk_new, -0.4 * L, 0.4 * L)), 0.0, kq.pos[2]), kq.dims, kq.mass,
                      0.0, role="ballast", wet=False)


def build_torpedo(p, seed=0, name=None):
    rho = p["rho"]
    h = dict(a=p["a"], b=p["b"], c=p["c"], d=p["D"], n=p["n"], theta=p["theta"])
    L = h["a"] + h["b"] + h["c"]
    x, r = myring_table(h, 25)
    xm = 0.5 * (x[:-1] + x[1:])
    rm = 0.5 * (r[:-1] + r[1:])
    dx = abs(x[1] - x[0])
    vol = np.pi * rm ** 2 * dx
    V = vol.sum()
    m_tot = rho * V / (1 + p["net_buoy"])
    jr = np.random.default_rng(p["mass_jitter"])
    w = vol * jr.uniform(0.6, 1.4, len(vol))
    xB = float(np.sum(vol * xm) / V)
    # keel/trim ballast: placed to give the target BG and zero static pitch trim (x_G = x_B), within the hull
    bg = p["bg_frac"] * p["D"]
    keel = p["keel_frac"] * m_tot
    zk = bg * m_tot / keel
    if zk > 0.42 * p["D"]:
        zk = 0.42 * p["D"]
        keel = bg * m_tot / zk
    w = w / w.sum() * (m_tot - keel)
    xk = (m_tot * xB - float(np.sum(w * xm))) / keel
    xk = float(np.clip(xk, -0.4 * L, 0.4 * L))
    prims = [Prim(f"seg{i}", "cyl", (float(xm[i]), 0.0, 0.0), (max(float(rm[i]), 1e-4), dx), float(w[i]),
                  float(vol[i]), axis=0, role="hull", wet=False) for i in range(len(vol))]
    prims.append(Prim("keel", "box", (xk, 0.0, zk), (0.1 * L, 0.2 * p["D"], 0.05 * p["D"]), keel, 0.0,
                      role="ballast", wet=False))
    fins = []
    xf = -L / 2 + p["fin_x"] * L + 0.25 * p["fin_chord"]
    rf = float(np.interp(xf, x[::-1], r[::-1]))
    s, c = p["fin_span"], p["fin_chord"]
    if p["fin_cfg"] == "cruciform":
        for nm, o, pos in (("rud_t", "v", (xf, 0, -rf)), ("rud_b", "v", (xf, 0, rf)), ("elev_p", "h", (xf, -rf, 0)),
                           ("elev_s", "h", (xf, rf, 0))):
            fins.append(Fin(nm, pos, s, c, p["fin_tc"], o))
    else:
        k = rf / np.sqrt(2)
        for i, (sy, sz) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
            fins.append(Fin(f"xfin{i}", (xf, sy * k, sz * k), s, c, p["fin_tc"], "x"))
    for f in fins:
        fm = 1200 * f.span * f.chord * f.thickness * f.chord * 0.7
        prims.append(Prim(f"fin_{f.name}", "box", f.pos, (f.chord, 0.01, f.span), fm, fm / 1200, role="fin", wet=False))
    for i in range(p["appendages"]):
        prims.append(Prim(f"app{i}", "box", (float(jr.uniform(-0.3, 0.3) * L), 0.0, -0.5 * p["D"] - 0.01),
                          (0.06 * p["D"] + 0.02, 0.03, 0.03 + 0.05 * p["D"]), 0.05, 2e-5, role="appendage"))
    if p.get("wings"):
        w = p["wings"]
        for sy in (1, -1):
            fins.append(Fin(f"wing_{sy}", (w["x"] * L, sy * rf_mid(x, r, w["x"] * L), 0.0), w["span"], w["chord"],
                            0.12, "h", movable=False))
            fm = 1500 * w["span"] * w["chord"] * 0.12 * w["chord"] * 0.7
            prims.append(Prim(f"fin_wing_{sy}", "box", (w["x"] * L, sy * (0.5 * p["D"] + 0.5 * w["span"]), 0.0),
                              (w["chord"], w["span"], 0.01), fm, fm / 1500, role="fin", wet=False))
    _retrim_keel(prims, L)
    Dp = CATALOG["auv_prop"]["D"] * (p["D"] / 0.19) * p["prop_scale"]
    Dp = float(np.clip(Dp, 0.04, 0.25))
    thr = [Thruster("prop", "auv_prop", (-L / 2 - 0.03, 0.0, 0.0), (1.0, 0.0, 0.0), prop_d=Dp)]
    dofs = (0, 5, 4)          # surge, yaw and pitch through fins (speed dependent)
    if p["actuation"] == "hover":
        tm = "T200" if p["D"] > 0.18 else "bilge"
        for xs in (0.3 * L, -0.3 * L):
            thr.append(Thruster(f"tun_v{xs:+.2f}", tm, (xs, 0.0, 0.0), (0.0, 0.0, 1.0)))
            thr.append(Thruster(f"tun_h{xs:+.2f}", tm, (xs, 0.0, 0.0), (0.0, 1.0, 0.0)))
        dofs = (0, 1, 2, 4, 5)
        if p["fault"] != "none":
            k = 1 + int(p["fault_idx_u"] * 4) % 4
            thr[k].health = p["health"]
    elif p["fault"] == "derate":
        thr[0].health = p["health"]
    tags = dict(layout=p["actuation"], fault=p["fault"] if (p["actuation"] == "hover" or p["fault"] == "derate")
                else "none", fin_cfg=p["fin_cfg"], L_over_D=L / p["D"])
    return Design("torpedo", seed, name or f"torpedo_{seed}", rho, p["voltage"], prims, thr, fins, h, [],
                  p["actuation"], dofs, tags)


# =============================================================================================================== #
# ASVs (monohull, multihull) share one hull builder
# =============================================================================================================== #
def sample_mono(rng):
    L = _lu(rng, 0.8, 3.0)
    B = L * rng.uniform(0.18, 0.35)
    p = dict(hulls=[dict(L=L, B=B, T=B * rng.uniform(0.15, 0.45), p=rng.uniform(1.6, 5.0), q=rng.uniform(1.5, 8.0),
                         y=0.0)],
             freeboard_k=rng.uniform(0.5, 1.2), super_h=rng.uniform(0.05, 0.15) * L, struct_frac=rng.uniform(0.3, 0.5), inhull_frac=rng.uniform(0.4, 0.8),
             batt_frac=rng.uniform(0.15, 0.3), payload_y=rng.uniform(-0.1, 0.1) if rng.random() < 0.3 else 0.0,
             actuation=str(rng.choice(["twin", "azimuth", "diff_bow"], p=[0.45, 0.3, 0.25])),
             voltage=12.0, tw=_lu(rng, 0.05, 0.25), rho=RHO_FRESH if rng.random() < 0.6 else RHO_SEA)
    p["fault"], p["health"] = _faults(rng, 0.08, 0.12)
    p["fault_idx_u"] = rng.random()
    return p


def sample_multi(rng):
    L = _lu(rng, 0.8, 3.0)
    Bh = L * rng.uniform(0.07, 0.15)
    T = Bh * rng.uniform(0.4, 1.0)
    pp, qq = rng.uniform(1.6, 5.0), rng.uniform(1.5, 8.0)
    yh = 0.5 * L * rng.uniform(0.25, 0.55)
    if rng.random() < 0.2:      # trimaran: centre main hull + two small amas
        hulls = [dict(L=L, B=1.3 * Bh, T=1.2 * T, p=pp, q=qq, y=0.0)]
        hulls += [dict(L=0.6 * L, B=0.5 * Bh, T=0.6 * T, p=pp, q=qq, y=s * yh) for s in (1, -1)]
        kind = "trimaran"
    else:
        hulls = [dict(L=L, B=Bh, T=T, p=pp, q=qq, y=s * yh) for s in (1, -1)]
        kind = "catamaran"
    p = dict(hulls=hulls, kind=kind, freeboard_k=rng.uniform(0.8, 1.6), super_h=rng.uniform(0.05, 0.15) * L,
             struct_frac=rng.uniform(0.3, 0.5), batt_frac=rng.uniform(0.15, 0.3), inhull_frac=rng.uniform(0.2, 0.6),
             payload_y=rng.uniform(-0.1, 0.1) if rng.random() < 0.3 else 0.0,
             actuation=str(rng.choice(["x4", "twin", "azimuth"], p=[0.4, 0.4, 0.2])),
             voltage=12.0, tw=_lu(rng, 0.05, 0.25), rho=RHO_FRESH if rng.random() < 0.6 else RHO_SEA)
    p["fault"], p["health"] = _faults(rng, 0.08, 0.12)
    p["fault_idx_u"] = rng.random()
    return p


def _asv_model(L, voltage):
    if L < 1.6:
        return "T200"
    return "outboard" if (L > 2.3 and voltage >= 24) else "trolling"


def _asv_propulsion(m, n_thr, tw):
    """(model, voltage) whose datasheet bollard thrust gives installed thrust/weight closest to ``tw``
    (grammar sizing rule; real small ASVs sit around 0.05-0.25)."""
    best = None
    for model in ("T200", "trolling", "outboard"):
        c = CATALOG[model]
        for v in (12.0, 14.8, 16.0, 24.0):
            if v > 1.6 * c["V_nom"]:
                continue
            tw_ = n_thr * c["T_sheet"] * (v / c["V_nom"]) ** 1.2 / (m * G)
            err = abs(np.log(tw_ / tw))
            if best is None or err < best[0]:
                best = (err, model, v)
    c = CATALOG[best[1]]
    tw_ = n_thr * c["T_sheet"] * (best[2] / c["V_nom"]) ** 1.2 / (m * G)
    return best[1], best[2], float(min(1.0, tw / tw_))


def build_asv(family, p, seed=0, name=None):
    rho = p["rho"]
    hulls = p["hulls"]
    Vtot = sum(hull_displacement(h) for h in hulls)
    m = rho * Vtot
    L = max(h["L"] for h in hulls)
    T0 = max(h["T"] for h in hulls)
    fb = p["freeboard_k"] * T0 + 0.03
    span = max(abs(h["y"]) + h["B"] / 2 for h in hulls)
    prims = []
    # displaced volume as hull stations (CB), structure mass along the hulls near the waterline
    for j, h in enumerate(hulls):
        xs = np.linspace(-h["L"] / 2, h["L"] / 2, 13)
        xm, dx = 0.5 * (xs[:-1] + xs[1:]), xs[1] - xs[0]
        sec = h["B"] * h["T"] * h["q"] / (h["q"] + 1) * np.clip(1 - np.abs(2 * xm / h["L"]) ** h["p"], 0, None)
        vol = sec * dx
        Vh = hull_displacement(h)
        ms = p["struct_frac"] * m * Vh / Vtot
        for i in range(len(xm)):
            prims.append(Prim(f"h{j}s{i}", "box", (float(xm[i]), h["y"], 0.5 * h["T"] - 0.5 * fb),
                              (dx, h["B"], h["T"] + fb), float(ms * vol[i] / vol.sum()), 0.0, role="hull", wet=False))
            prims.append(Prim(f"h{j}v{i}", "box", (float(xm[i]), h["y"], h["T"] * (h["q"] + 1) / (2 * h["q"] + 4)),
                              (dx, h["B"], 1e-3), 0.0, float(vol[i]), role="hullvol", wet=False))
    n_thr = {"twin": 2, "azimuth": 2, "diff_bow": 2, "x4": 4}[p["actuation"]]
    model, volt, cap = _asv_propulsion(m, n_thr, p["tw"])
    if "model" in p:          # named-vehicle overrides (known hardware)
        model, volt, cap = p["model"], p["volt"], p.get("cap", 1.0)
    cat = CATALOG[model]
    act = p["actuation"]
    thr = []
    xs_ = -0.45 * L
    if family == "mono":
        h = hulls[0]
        dep = min(0.8 * h["T"], 0.6 * h["T"] + 0.5 * cat["D"])
        if act in ("twin", "diff_bow"):
            thr = [Thruster(f"T{i}", model, (xs_, s * 0.3 * h["B"], dep), (1.0, 0.0, 0.0), depth=dep)
                   for i, s in enumerate((1, -1))]
            dofs = (0, 5)
            if act == "diff_bow":
                tb = "T200" if L > 1.0 else "bilge"
                thr.append(Thruster("bow", tb, (0.35 * L, 0.0, 0.5 * h["T"]), (0.0, 1.0, 0.0), depth=0.5 * h["T"]))
                dofs = (0, 1, 5)
        else:
            thr = [Thruster(f"Az{i}", model, (xs_, s * 0.3 * h["B"], dep), (1.0, 0.0, 0.0), steer=(-np.pi / 2, np.pi / 2),
                            depth=dep) for i, s in enumerate((1, -1))]
            dofs = (0, 1, 5)
    else:
        outer = [h for h in hulls if h["y"] != 0.0]
        dep = min(0.9 * outer[0]["T"] + 0.3 * cat["D"], 1.5 * outer[0]["T"])
        if act == "x4":
            c45 = np.cos(np.pi / 4)
            for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
                y = sy * abs(outer[0]["y"])
                xt = sx * 0.35 * L
                if "thr_xy" in p:
                    xt, y = sx * p["thr_xy"][0], sy * p["thr_xy"][1]
                d = (c45, -sy * c45 * sx, 0.0)
                thr.append(Thruster(f"X{i}", model, (xt, y, dep), d, depth=dep))
            dofs = (0, 1, 5)
        elif act == "twin":
            thr = [Thruster(f"T{i}", model, (xs_, h["y"], dep), (1.0, 0.0, 0.0), depth=dep) for i, h in enumerate(outer)]
            dofs = (0, 5)
        else:
            thr = [Thruster(f"Az{i}", model, (xs_, h["y"], dep), (1.0, 0.0, 0.0), steer=(-np.pi / 2, np.pi / 2),
                            depth=dep) for i, h in enumerate(outer)]
            dofs = (0, 1, 5)
    prims += [_thr_prim(t, cat) for t in thr]
    used = sum(q.mass for q in prims)
    mb = p["batt_frac"] * m
    if family == "mono":
        prims.append(Prim("batt", "box", (-0.05 * L, 0.0, 0.25 * T0), (0.25 * L, 0.4 * hulls[0]["B"], 0.4 * T0), mb,
                          0.0, role="battery", wet=False))
    else:
        for j, h in enumerate(hulls):
            share = mb * hull_displacement(h) / Vtot
            prims.append(Prim(f"batt{j}", "box", (-0.05 * L, h["y"], 0.2 * h["T"]), (0.2 * L, 0.5 * h["B"], 0.4 * h["T"]),
                              share, 0.0, role="battery", wet=False))
    rest = m - used - mb
    if rest <= 0:
        rest = 0.02 * m
    sh = p["super_h"]
    inner = p["inhull_frac"] * rest
    for j, h in enumerate(hulls):
        share = inner * hull_displacement(h) / Vtot
        prims.append(Prim(f"inner{j}", "box", (0.05 * L, h["y"], 0.15 * h["T"]), (0.3 * L, 0.5 * h["B"], 0.3 * h["T"]),
                          share, 0.0, role="payload", wet=False))
    prims.append(Prim("deck", "box", (0.0, p["payload_y"] * span, -fb - sh / 2), (0.5 * L, 1.2 * span, sh),
                      rest - inner, 0.0, role="payload", wet=False))
    for t_ in thr:
        if t_.model == model:
            t_.limit = cap
    if p["fault"] != "none" and thr:
        k = int(p["fault_idx_u"] * len(thr)) % len(thr)
        thr[k].health = p["health"]
    hull = dict(hulls=hulls, freeboard=fb, kind=p.get("kind", "mono"))
    tags = dict(layout=act, fault=p["fault"], kind=hull["kind"], thruster_model=model, mass_closure=m)
    return Design(family, seed, name or f"{family}_{seed}", rho, volt, prims, thr, [], hull, [], act, dofs, tags)


# =============================================================================================================== #
# Held-out families (UNSEEN-FAM). Same parts / revolution physics types, different morphology grammar.
# =============================================================================================================== #
def sample_sphere(rng):
    p = dict(D=_lu(rng, 0.3, 1.2), shell_frac=rng.uniform(0.25, 0.4), batt_frac=rng.uniform(0.2, 0.35),
             n_eq=int(rng.choice([4, 6, 8])), n_vert=int(rng.choice([2, 4])), vec_angle=rng.uniform(20, 70),
             net_buoy=rng.uniform(0.005, 0.02), voltage=float(rng.choice([16.0, 24.0])), rho=RHO_FRESH)
    p["fault"], p["health"] = _faults(rng, 0.10, 0.10)
    p["fault_idx_u"] = rng.random()
    return p


def build_sphere(p, seed=0, name=None):
    rho, D = p["rho"], p["D"]
    R = D / 2
    V = 4 / 3 * np.pi * R ** 3
    model = "T200" if D < 0.6 else "T500"
    cat = CATALOG[model]
    thr = []
    for i in range(p["n_eq"]):
        th = 2 * np.pi * i / p["n_eq"]
        a = np.deg2rad(p["vec_angle"]) * (1 if i % 2 == 0 else -1)
        pos = ((R + 0.6 * cat["D"]) * np.cos(th), (R + 0.6 * cat["D"]) * np.sin(th), 0.0)
        tang = np.array([-np.sin(th), np.cos(th), 0.0])
        rad = np.array([np.cos(th), np.sin(th), 0.0])
        d_ = np.cos(a) * tang + np.sin(a) * rad
        thr.append(Thruster(f"E{i}", model, pos, tuple(d_ / np.linalg.norm(d_))))
    vy = [(0.0, s * 0.6 * R) for s in (1, -1)] if p["n_vert"] == 2 else \
        [(sx * 0.5 * R, sy * 0.5 * R) for sx in (1, -1) for sy in (1, -1)]
    for j, (x, y) in enumerate(vy):
        thr.append(Thruster(f"V{j}", model, (x, y, -R - 0.6 * cat["D"]), (0.0, 0.0, 1.0)))
    if p["fault"] != "none":
        thr[int(p["fault_idx_u"] * len(thr)) % len(thr)].health = p["health"]
    m_tot = rho * (V + len(thr) * cat["vol"]) / (1 + p["net_buoy"])
    m_thr = len(thr) * cat["mass"]
    m_shell = p["shell_frac"] * m_tot
    m_batt = p["batt_frac"] * m_tot
    m_rest = max(m_tot - m_thr - m_shell - m_batt, 0.01 * m_tot)
    prims = [Prim("hull", "sph", (0.0, 0.0, 0.0), (R,), m_shell, V, role="hull"),
             Prim("batt", "box", (0.0, 0.0, 0.45 * R), (0.6 * R, 0.6 * R, 0.3 * R), m_batt, 0.0, role="battery", wet=False),
             Prim("elec", "box", (0.0, 0.0, -0.1 * R), (0.8 * R, 0.8 * R, 0.4 * R), m_rest, 0.0, role="payload", wet=False)]
    prims += [_thr_prim(t, cat) for t in thr]
    dofs = (0, 1, 2, 5) if p["n_vert"] == 2 else (0, 1, 2, 3, 4, 5)
    tags = dict(layout=f"eq{p['n_eq']}v{p['n_vert']}", fault=p["fault"], thruster_model=model, foam_h_over_Lz=0.0)
    return Design("sphere", seed, name or f"sphere_{seed}", rho, p["voltage"], prims, thr, [], {}, [], "sphere", dofs,
                  tags)


def sample_glider(rng):
    p = sample_torpedo(rng)
    D = _lu(rng, 0.15, 0.35)
    L = rng.uniform(8.0, 14.0) * D
    fa, fc = rng.uniform(0.12, 0.2), rng.uniform(0.25, 0.4)
    p.update(D=D, a=fa * L, c=fc * L, b=(1 - fa - fc) * L, fin_span=rng.uniform(0.25, 0.45) * D,
             fin_chord=rng.uniform(0.3, 0.5) * D, fin_cfg="cruciform",
             actuation=str(rng.choice(["stern", "hover"], p=[0.6, 0.4])),
             wings=dict(span=rng.uniform(0.25, 0.45) * L, chord=rng.uniform(0.6, 1.2) * D, x=rng.uniform(-0.1, 0.05)))
    return p


def sample_workclass(rng):
    p = sample_rov(rng)
    Lx = _lu(rng, 1.5, 3.0)
    p.update(Lx=Lx, Ly=Lx * rng.uniform(0.6, 0.9), Lz=Lx * rng.uniform(0.5, 0.8), frame="tubes",
             rail_r=rng.uniform(0.03, 0.06), tube_D=rng.uniform(0.25, 0.45), manipulator=True, asym=True, skid=True,
             layout=str(rng.choice(["vectored6", "heavy8"])), voltage=1.0, ballast_frac=rng.uniform(0.04, 0.1),
             thruster_model="hyd")
    return p


SAMPLERS = {"rov": sample_rov, "torpedo": sample_torpedo, "mono": sample_mono, "multi": sample_multi,
            "sphere": sample_sphere, "glider": sample_glider, "workclass": sample_workclass}


def sample_params(family, seed):
    return SAMPLERS[family](_rng(family, seed))


def build(family, p, seed=0, name=None):
    if family in ("rov", "workclass"):
        d = build_rov(p, seed, name)
    elif family in ("torpedo", "glider"):
        d = build_torpedo(p, seed, name)
    elif family == "sphere":
        d = build_sphere(p, seed, name)
    else:
        d = build_asv(family, p, seed, name)
    if family in ("workclass", "glider"):
        d.family = family
        d.name = name or f"{family}_{seed}"
    d.sensors = _sensors(_rng(family, seed, 1), family not in ("mono", "multi"))
    return d


def generate(family, seed):
    return build(family, sample_params(family, seed), seed)
