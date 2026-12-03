"""Named real vehicles encoded through the SAME grammar (sim_architecture §2), and their published coefficients.

Published sets (magnitudes; sign conventions converted to marine6 positive M_A / D and planar Theta force form):
  * BlueROV2 Heavy: von Benzon et al. (2022) JMSE 10:1898 Table A1 and Wu (2018) Flinders thesis Tables 5.1-5.3, as
    transcribed in platform-sub profiles/bluerov2_heavy_v3.json (sources + alternatePrior). Two sets = the published
    spread. Thrust: T200 page values at 14.8 V interpolated (12 V 36.4 N, 16 V 51.5 N forward).
  * REMUS 100: Prestero (2001) MIT MS thesis, coefficient tables (as also used in hydroid/planar.py torpedo();
    [verify exact values against the thesis PDF]). Prestero's combined terms include added-mass Coriolis and lift.
  * Otter USV: Fossen, PythonVehicleSimulator vehicles/otter.py (Fossen 2021 Handbook ch. 7 / 13 conventions):
    added mass rules, linear damping from time constants, quadratic yaw 10 x Nr, Hoerner cross-flow strip integral.
    Computed here from the published formulas (not imported).
Grammar parameters for each vehicle come from the same public geometry; values not published are marked ``assumed``.
"""
from __future__ import annotations

import numpy as np

from hydroid_research.gen import grammar

G = 9.81


def bluerov2_heavy_params():
    # tube/battery densities and ballast fraction set so the weighed mass is close to the published 13.5-13.7 kg
    # (mass is a measured input, not a hydrodynamic coefficient)
    return dict(Lx=0.457, Ly=0.575, Lz=0.254, frame="plates", plate_t=0.012, porosity=0.5,  # porosity: assumed
                rail_r=0.01, tube_D=0.114, tube_L=0.30 / 0.457, tube_rho=1100.0, batt_frac=0.78, batt_L=0.55,
                batt_rho=1800.0, second_tube=False, manipulator=False, skid=False, n_lights=2, layout="heavy8",
                vec_angle=42.0, asym=False, jitter_seed=0, ballast_frac=0.10, net_buoy=0.019, foam_rho=300.0,
                voltage=14.8, rho=1000.0, fault="none", health=1.0, fault_idx_u=0.0)


def remus100_params():
    # Prestero 2001: Myring a = 0.191, b = 0.654, c = 0.541, n = 2, theta = 0.436, d = 0.191 with nose/tail offsets
    # (0.0165, 0.0368) -> effective a, c below; fin area 0.00665 m^2 (span/chord split assumed), x_fin = -0.638 m
    # from the CB; W = 299 N, B = 306 N; z_G = 0.0196 m; rho = 1030.
    return dict(D=0.191, a=0.1745, b=0.654, c=0.5042, n=2.0, theta=0.436, fin_cfg="cruciform", fin_span=0.0654,
                fin_chord=0.1017, fin_tc=0.12, fin_x=0.0436, actuation="stern", prop_scale=1.0, mass_jitter=7,
                keel_frac=0.08, bg_frac=0.0196 / 0.191, net_buoy=306.0 / 299.0 - 1, voltage=30.0, rho=1030.0,
                appendages=0, fault="none", health=1.0, fault_idx_u=0.0)


def otter_params():
    # Fossen otter.py: L = 2.0, pontoon B = 0.25, y_pont = 0.395, Cb_pont = 0.4, m = 55 + 25 payload, rho = 1025.
    # Hull exponents chosen so the grammar's CB = 0.4 (p = 2, q = 1.5); draft follows: T = V / (2 Cb B L).
    V = 80.0 / 1025.0
    T = V / (2 * 0.4 * 0.25 * 2.0)
    hulls = [dict(L=2.0, B=0.25, T=T, p=2.0, q=1.5, y=s * 0.395) for s in (1, -1)]
    return dict(hulls=hulls, kind="catamaran", freeboard_k=1.2, super_h=0.15, struct_frac=0.4, batt_frac=0.25,
                inhull_frac=0.3, payload_y=0.0, actuation="twin", voltage=24.0, tw=2 * 119.7 / (80 * G), rho=1025.0,
                fault="none", health=1.0, fault_idx_u=0.0)


def cybership2_params():
    # Skjetne, Smogeli & Fossen (2004): 1:70 supply-ship model, L = 1.255 m, B = 0.29 m, m = 23.8 kg; two main
    # propellers + rudders and a bow tunnel thruster (rudders not modelled: diff_bow layout). Draft and hull
    # exponents assumed (CB = 0.65 -> T from displacement).
    V = 23.8 / 1000.0
    p_, q_ = 3.0, 6.5
    CB = p_ / (p_ + 1) * q_ / (q_ + 1)
    T = V / (CB * 1.255 * 0.29)
    return dict(hulls=[dict(L=1.255, B=0.29, T=T, p=p_, q=q_, y=0.0)], freeboard_k=0.8, super_h=0.1,
                struct_frac=0.4, inhull_frac=0.7, batt_frac=0.25, payload_y=0.0, actuation="diff_bow", voltage=12.0,
                tw=0.1, rho=1000.0, fault="none", health=1.0, fault_idx_u=0.0)


def roboboat_cat_params():
    # Owner's RoboBoat catamaran ("blastoise"): demihull STL extents 1.287 x 0.234 m (waterline length assumed 1.1 m),
    # hull centrelines y = +-0.3302 (URDF), draft 0.13 m and mass 30.7 kg (platform-boat DATA.md), water 997.8 kg/m^3;
    # hull exponents set so CB = 0.46 matches the displacement. X layout T200 at (+-0.266, +-0.343) m, 45 deg mounts
    # (DATA.md order (x, y) assumed; planar.py assumed the transpose). 16 V.
    hulls = [dict(L=1.1, B=0.234, T=0.13, p=2.2, q=2.0, y=s * 0.3302) for s in (1, -1)]
    return dict(hulls=hulls, kind="catamaran", freeboard_k=1.2, super_h=0.15, struct_frac=0.4, batt_frac=0.25,
                inhull_frac=0.3, payload_y=0.0, actuation="x4", voltage=16.0, tw=0.6, rho=997.8, model="T200",
                volt=16.0, thr_xy=(0.266, 0.343), fault="none", health=1.0, fault_idx_u=0.0)


NAMED = {"bluerov2_heavy": ("rov", bluerov2_heavy_params), "remus100": ("torpedo", remus100_params),
         "otter": ("multi", otter_params), "cybership2": ("mono", cybership2_params),
         "roboboat_cat": ("multi", roboboat_cat_params)}


def design(name):
    fam, fn = NAMED[name]
    return grammar.build(fam, fn(), seed=0, name=name)


# --------------------------------------------------------------------------------------------------------------- #
# Published coefficient sets. Keys: m, Izz, A_u, A_v, A_w, A_p, A_q, A_r, A_vr (=M_A[1,5]), Dl_*, Dq_*, planar
# Prestero-form terms (Yuv, Nuv, Yur_noRB, Nur, Xvr_noRB, Xrr, Yrr, Nvv), Yuudr, Nuudr, Tf (bollard fwd, per thruster),
# Tr (reverse magnitude).
# --------------------------------------------------------------------------------------------------------------- #
def _t200(v):
    return float(np.interp(v, [12.0, 16.0, 20.0], [36.4, 51.5, 65.7])), float(np.interp(v, [12.0, 16.0, 20.0],
                                                                                        [28.6, 40.2, 49.5]))


def published():
    tf, trv = _t200(14.8)
    vb = dict(m=13.665, Izz=0.3753, A_u=6.36, A_v=7.12, A_w=18.68, A_p=0.189, A_q=0.135, A_r=0.222,
              Dl_u=13.7, Dl_w=33.0, Dl_q=0.8, Dq_u=141.0, Dq_v=217.0, Dq_w=190.0, Dq_p=1.19, Dq_q=0.47, Dq_r=1.5,
              Tf=tf, Tr=trv)
    wu = dict(m=11.5, Izz=0.16, A_u=5.5, A_v=12.7, A_w=14.57, A_p=0.12, A_q=0.12, A_r=0.12, Dl_u=4.03, Dl_v=6.22,
              Dl_w=5.18, Dl_p=0.07, Dl_q=0.07, Dl_r=0.07, Dq_u=18.18, Dq_v=21.66, Dq_w=36.99, Dq_p=1.55, Dq_q=1.55,
              Dq_r=1.55, Tf=tf, Tr=trv)
    remus = dict(m=30.51, Izz=3.45, A_u=0.93, A_v=35.5, A_w=35.5, A_p=0.0141, A_q=4.88, A_r=4.88, A_vr=-1.93,
                 Dq_u=1.62, Dq_v=131.0, Dq_w=131.0, Dq_q=94.0, Dq_r=94.0, Yuv=-28.6, Nuv=-24.0, Yur_noRB=5.22,
                 Nur=-2.0, Xvr_noRB=35.5, Xrr=-1.93, Yrr=0.632, Nvv=-3.18, Yuudr=9.64, Nuudr=-6.15)
    # Otter (otter.py formulas)
    m, mp = 55.0, 25.0
    rho = 1025.0
    L, B, Bp, ypont = 2.0, 1.08, 0.25, 0.395
    rg_h, rp = np.array([0.2, 0, -0.2]), np.array([0.05, 0, -0.35])
    rg = (m * rg_h + mp * rp) / (m + mp)
    S = lambda r: np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
    Ig = m * np.diag([(0.4 * B) ** 2, (0.25 * L) ** 2, (0.25 * L) ** 2]) - m * S(rg_h) @ S(rg_h) - mp * S(rp) @ S(rp)
    MRB_CG = np.zeros((6, 6))
    MRB_CG[:3, :3] = (m + mp) * np.eye(3)
    MRB_CG[3:, 3:] = Ig
    H = np.eye(6)
    H[:3, 3:] = S(rg).T
    MRB = H.T @ MRB_CG @ H
    MA = np.diag([0.1 * m, 1.5 * m, 1.0 * m, 0.2 * Ig[0, 0], 0.8 * Ig[1, 1], 1.7 * Ig[2, 2]])
    M = MRB + MA
    T = (m + mp) / rho / (2 * 0.4 * Bp * L)
    B2T = Bp / (2 * T)
    d1 = np.array([0.0109, 0.1766, 0.3530, 0.4519, 0.4728, 0.4929, 0.4933, 0.5585, 0.6464, 0.8336, 0.9880, 1.3081,
                   1.6392, 1.8600, 2.3129, 2.6000, 3.0088, 3.4508, 3.7379, 4.0031])
    d2 = np.array([1.9661, 1.9657, 1.8976, 1.7872, 1.5837, 1.2786, 1.2108, 1.0836, 0.9986, 0.8796, 0.8284, 0.7599,
                   0.6914, 0.6571, 0.6307, 0.5962, 0.5868, 0.5859, 0.5599, 0.5593])
    cd = float(np.interp(B2T, d1, d2))
    Nr = M[5, 5]
    otter = dict(m=m + mp, Izz=float(MRB[5, 5]), A_u=MA[0, 0], A_v=MA[1, 1], A_w=MA[2, 2], A_p=MA[3, 3],
                 A_q=MA[4, 4], A_r=MA[5, 5], Dl_u=24.4 * G / (6 * 0.5144), Dl_v=M[1, 1] / 1.0, Dl_r=Nr / 1.0,
                 Dq_v=0.5 * rho * T * cd * L, Dq_r=10 * Nr + 0.5 * rho * T * cd * L ** 4 / 32,
                 Tf=0.5 * 24.4 * G, Tr=0.5 * 13.6 * G)
    # CyberShip II, PRIMARY: Skjetne, Smogeli & Fossen (2004), Modeling, Identification and Control 25(1):3-27,
    # Table 1 (mass-related, "found from main particulars": estimates), Table 2 (towing-tank identified damping),
    # Table 4 (adaptively estimated yaw-related terms). Force-form Theta keys keep the published signs.
    cs2 = dict(m=23.8, Izz=1.76, A_u=2.0, A_v=10.0, A_r=1.0, A_vr=0.0, Dl_u=0.72253, Dq_u=1.32742, Dc_u=5.86643,
               Dl_v=0.88965, Dq_v=36.47287, Dl_r=1.900, Dq_r=0.750, Th_Y_r=-7.250, Th_N_v=0.03130, Nvv=3.95645,
               Th_Y_rr=-3.450, Th_Y_vr=-0.845, Th_Y_rv=-0.805, Th_N_vr=0.080, Th_N_rv=0.130)
    # Owner catamaran: identified on the real boat (fit_cal.json; 4 sessions, cluster-robust sd 1-2 %).
    cat = dict(m=30.68, Izz=5.7037 - 1.2067, A_v=15.087, A_r=1.2067, Dl_v=15.050, Dq_v=42.498, Dl_r=9.980,
               Dq_r=19.534, Tf=51.754, Tr=40.419)
    return {"bluerov2_heavy": {"vonbenzon2022": vb, "wu2018": wu}, "remus100": {"prestero2001": remus},
            "otter": {"fossen_pvs": otter}, "cybership2": {"skjetne2004": cs2}, "roboboat_cat": {"fit_cal": cat}}


DOF = ["u", "v", "w", "p", "q", "r"]
REF_SPEED = {"bluerov2_heavy": (0.5, 0.3, 0.5), "remus100": (1.5, 0.3, 0.3), "otter": (2.0, 0.3, 0.3),
             "cybership2": (0.5, 0.2, 0.3), "roboboat_cat": (1.0, 0.3, 0.5)}


def add_ref_forces(vals, refs):
    """Structure-free comparison: damping force/moment at reference speeds (u, v, r) from Dl, Dq (pure motion)."""
    u, v, r = refs
    out = dict(vals)
    for key, n, s in (("F_u_ref", "u", u), ("F_v_ref", "v", v), ("N_r_ref", "r", r)):
        if f"Dl_{n}" not in vals and f"Dq_{n}" not in vals:
            continue
        out[key] = vals.get(f"Dl_{n}", 0.0) * s + vals.get(f"Dq_{n}", 0.0) * s * s + vals.get(f"Dc_{n}", 0.0) * s ** 3
    return out


def chain_values(card, chain):
    """Same keys as ``published`` from an assembled card (marine6 + planar), CG origin."""
    m6 = card[chain]["marine6"]
    pl = card[chain]["planar"]
    raw = card[f"{chain}_raw"]
    from hydroid_research.gen.coeffs import IDX
    th = pl["Theta"]
    out = dict(m=float(raw["m"]), Izz=float(m6["Mrb"][5, 5]))
    for k, n in enumerate(DOF):
        out[f"A_{n}"] = float(m6["Ma"][k, k])
        out[f"Dl_{n}"] = float(m6["Dl"][k, k])
        out[f"Dq_{n}"] = float(m6["Dq"][k])
    out["A_vr"] = float(m6["Ma"][1, 5])
    m = out["m"]
    out.update(Yuv=th[1, IDX["uv"]], Nuv=th[2, IDX["uv"]], Yur_noRB=th[1, IDX["ur"]] + m, Nur=th[2, IDX["ur"]],
               Xvr_noRB=th[0, IDX["vr"]] - m, Xrr=th[0, IDX["rr"]], Yrr=th[1, IDX["r|r|"]], Nvv=th[2, IDX["v|v|"]],
               Th_Y_rr=th[1, IDX["r|r|"]], Th_Y_vr=th[1, IDX["|v|r"]], Th_Y_rv=th[1, IDX["|r|v"]],
               Th_N_vr=th[2, IDX["|v|r"]], Th_N_rv=th[2, IDX["|r|v"]], Th_Y_r=th[1, IDX["r"]], Th_N_v=th[2, IDX["v"]])
    if pl.get("Gd") is not None:
        out["Yuudr"], out["Nuudr"] = float(pl["Gd"][1]), float(pl["Gd"][2])
    hor = [i for i, t in enumerate(card["design"].thrusters) if abs(t.dir[2]) < 0.5]
    out["Tf"] = float(np.mean(raw["fmax"][hor]))
    out["Tr"] = float(np.mean(-raw["fmin"][hor]))
    return {k: float(v) for k, v in out.items()}
