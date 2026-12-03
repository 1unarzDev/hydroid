"""Physical filters for HydroGen cards (sim_architecture.md §2 step 7). Each returns pass/fail plus metrics.

  pd          M_RB + M_A (6x6) and planar M symmetric positive definite, both chains
  passive     Dl, Dq >= 0 and planar damping+lift power nu . Theta_damp phi(nu) <= 0 on samples, both chains
  stability   submerged: CB above CG by >= 2 mm; surface: GM_T >= 1 cm and GM_L > 0
  trim        ROV foam fits (<= 0.6 frame height); torpedo static pitch trim < 10 deg; ASV heel < 5 deg, mass closes
  speed       truth top surge speed in [0.15, 4] m/s; ASV >= 0.2 m/s (Fn above 0.7 mono / 1.0 multi is tagged
              semi_planing: coefficients outside the displacement-hull validity of the chains, kept)
  timeconst   truth surge and yaw time constants in [0.05, 120] s
  control     rank of the healthy allocation over the intended DOFs (azimuth: best of sampled steer angles;
              stern-fin torpedo: prop + rudder at 1 m/s)
"""
from __future__ import annotations

import numpy as np

from hydroid_research.gen import geom
from hydroid_research.gen.geom import gtype, G

ORDER = ("pd", "passive", "stability", "trim", "speed", "timeconst", "control")


def _pd(M):
    S = 0.5 * (M + M.T)
    return bool(np.allclose(M, M.T, atol=1e-8 * max(1.0, np.abs(M).max())) and np.linalg.eigvalsh(S).min() > 0)


def _passive(pl, raw, seed=0):
    if np.any(np.asarray(raw["Dl"]) < -1e-12) or np.any(np.asarray(raw["Dq"]) < -1e-12):
        return False, 1.0
    from hydroid_research.gen.coeffs import phi
    rng = np.random.default_rng(seed)
    nu = rng.uniform(-1, 1, (500, 3)) * pl["scales"]
    nu[:, 0] = np.abs(nu[:, 0])                # lift terms are derived for forward speed
    P = np.einsum("ni,ni->n", nu, phi(nu) @ pl["Theta_damp"].T)
    scale = np.abs(np.einsum("ni,ni->n", np.abs(nu), np.abs(phi(nu)) @ np.abs(pl["Theta_damp"]).T)).max() + 1e-12
    worst = float(P.max() / scale)
    return worst <= 1e-3, worst


def check(d, card):
    t, tr = card["truth"], card["truth_raw"]
    out, met = {}, {}
    ok = True
    for ch in ("truth", "prior"):
        ok &= _pd(card[ch]["marine6"]["Mrb"] + card[ch]["marine6"]["Ma"]) and _pd(card[ch]["planar"]["M"])
    out["pd"] = bool(ok)
    pt, wt = _passive(t["planar"], tr, d.seed)
    pp, wp = _passive(card["prior"]["planar"], card["prior_raw"], d.seed)
    out["passive"] = bool(pt and pp)
    met["passive_worst_truth"], met["passive_worst_prior"] = wt, wp
    # stability
    if gtype(d) in ("parts", "rev"):
        bg = -t["marine6"]["rb"][2]
        met["BG"] = float(bg)
        out["stability"] = bool(bg >= 0.002)
    else:
        met["GMT"], met["GML"] = float(tr["extra"]["GMT"]), float(tr["extra"]["GML"])
        out["stability"] = bool(met["GMT"] >= 0.01 and met["GML"] > 0)
    # trim
    if gtype(d) == "parts":
        out["trim"] = bool(d.tags["foam_h_over_Lz"] <= 0.6)
        met["foam_h_over_Lz"] = d.tags["foam_h_over_Lz"]
    elif gtype(d) == "rev":
        dx = tr["cg"][0] - tr["cb"][0]
        ang = np.degrees(np.arctan2(abs(dx), max(met["BG"], 1e-6)))
        met["pitch_trim_deg"] = float(ang)
        out["trim"] = bool(ang < 10)
    else:
        heel = np.degrees(np.arctan2(abs(tr["cg"][1]), max(met["GMT"], 1e-6)))
        met["heel_deg"] = float(heel)
        deck = [p for p in d.prims if p.name == "deck"][0].mass
        out["trim"] = bool(heel < 5 and deck > 0.021 * tr["m"])
    # speed: pure-surge capacity from the healthy truth allocation
    T6 = t["marine6"]["Tfull"]
    fx = float(np.sum(np.maximum(T6[0], 0) * tr["fmax"] + np.maximum(-T6[0], 0) * (-tr["fmin"])))
    if gtype(d) == "rev" and d.layout == "stern":
        fx = float(tr["fmax"][0])
    dl, dq = tr["Dl"][0], tr["Dq"][0]
    U = (-dl + np.sqrt(dl * dl + 4 * dq * fx)) / (2 * dq) if dq > 0 else fx / max(dl, 1e-9)
    if gtype(d) == "hull":
        # use the resistance curve itself (wave hump included)
        Us, R = tr["extra"]["U_fit"], tr["extra"]["Rx"]
        U = float(np.interp(fx, R, Us)) if fx < R[-1] else np.inf
        cap = tr["extra"]["Fn_cap"]
        # GEN-V0b: the Fn cap rejected two real vehicles (Otter, owner catamaran), so it is a regime TAG, not a filter
        met["semi_planing"] = bool(not U <= cap)
        out["speed"] = bool(U >= 0.2)
    else:
        out["speed"] = bool(0.15 <= U <= 4.0)
    met["U_max"], met["Fx_max"] = float(U), fx
    M6 = t["marine6"]["Mrb"] + t["marine6"]["Ma"]
    Uref = min(U, 4.0) if np.isfinite(U) else 1.0
    tau_u = M6[0, 0] / (dl + dq * Uref)
    rref = 0.3
    tau_r = M6[5, 5] / (tr["Dl"][5] + tr["Dq"][5] * rref)
    met["tau_u"], met["tau_r"] = float(tau_u), float(tau_r)
    out["timeconst"] = bool(0.05 <= tau_u <= 120 and 0.05 <= tau_r <= 120)
    # controllability
    dofs = list(d.intended_dofs)
    if gtype(d) == "rev" and d.layout == "stern":
        Gd = tr["Gd"]
        Bm = np.array([[tr["fmax"][0], 0.0], [0.0, Gd[2]]])
        rank, need = np.linalg.matrix_rank(Bm, tol=1e-9), 2
    else:
        health = np.array([th.health for th in d.thrusters])
        steer = [th for th in d.thrusters if th.steer != (0.0, 0.0)]
        rng = np.random.default_rng(d.seed)
        angs = [None] if not steer else [rng.uniform(-np.pi / 2, np.pi / 2, len(d.thrusters)) for _ in range(4)]
        rank = 0
        for a in angs:
            T = geom.allocation6(d.thrusters, tr["cg"], steer=a)[:, health > 0]
            if steer:     # a steerable thruster spans two force directions: add its 90-deg-rotated column
                rot = [th for th, h_ in zip(d.thrusters, health) if h_ > 0]
                extra = geom.allocation6(rot, tr["cg"], steer=np.where(
                    [th.steer != (0.0, 0.0) for th in rot], np.asarray(a)[health > 0] + np.pi / 2, 0.0))
                T = np.hstack([T, extra[:, [th.steer != (0.0, 0.0) for th in rot]]])
            T = T[dofs]
            rank = max(rank, np.linalg.matrix_rank(T, tol=1e-6) if T.size else 0)
        need = len(dofs)
    met["rank"], met["rank_needed"] = int(rank), int(need)
    out["control"] = bool(rank >= need)
    return out, met
