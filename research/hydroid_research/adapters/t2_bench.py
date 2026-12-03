"""T2-TIER sanity benchmark: Stonefish truth vs F1 (card) and F1b (HydroTruth) and the published coefficient sets.

  python -m hydroid_research.adapters.t2_bench OUTDIR

Per family (rov, torpedo) and Stonefish skin-friction variant (default = as shipped, ittc):
  * mass properties Stonefish derives from the geometry (augmented mass, added mass, yaw inertia);
  * structure-free damping at the published reference speeds (named.REF_SPEED): pure-motion force/moment from the
    acceleration probe, F = -M_aug * nudot (planar), vs the published Dl/Dq sets (named.add_ref_forces);
  * free decay (surge, sway, yaw) and step responses (surge thrust, yaw/rudder) against F1 and F1b (same commands);
  * rich-class relative residual of the oracle fit (how far outside the identifier class the tier is), on the default
    truth_samples box and on the pool envelope used by the P3 pilot.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

from hydroid_research import fit as F
from hydroid_research import planar as P
from hydroid_research import truth
from hydroid_research.gen import named
from hydroid_research.adapters import t2_stonefish as S

POOL_ENV = {"torpedo": {"u": (0.0, 1.6), "v": (-0.25, 0.25), "r": (-0.5, 0.5)},
            "rov": {"u": (-0.4, 0.6), "v": (-0.4, 0.4), "r": (-1.0, 1.0)}}
PUB = {"rov": "bluerov2_heavy", "torpedo": "remus100"}


def parse_info(s):
    t = s.split()
    d = {}
    i = 0
    while i < len(t):
        k = t[i]
        if k == "acts":
            d["acts"] = t[i + 1:]
            break
        n = {"mass": 1, "aug": 1, "I": 3, "addedM": 3, "addedI": 3, "vol": 1, "cg2o": 3}[k]
        d[k] = [float(x) for x in t[i + 1:i + 1 + n]] if n > 1 else float(t[i + 1])
        i += 1 + n
    return d


def probe_forces(T, info, refs):
    """Pure-motion damping (force/moment magnitudes) at reference speeds, from the acceleration probe with zero
    commands. Stonefish's planar inertia is isotropic augmented mass + (I_z + added I_z) (see REPORT)."""
    pr = T.proc_zo
    n = len(S._to_sf(T.v, np.zeros(T.v.n_act))[0])
    zero = " ".join(["0"] * n)
    m_aug = info["aug"]
    Iz = info["I"][2] + info["addedI"][2]
    u, v, r = refs
    out = {}
    for key, nu, idx, M in (("F_u_ref", (u, 0, 0), 0, m_aug), ("F_v_ref", (0, v, 0), 1, m_aug),
                            ("N_r_ref", (0, 0, r), 2, Iz)):
        nd = np.array(pr.cmd(f"P 0 0 0 {nu[0]} {nu[1]} {nu[2]} {n} {zero}")[0].split(), float)
        out[key] = float(-M * nd[idx])
    return out


def card_forces(v, refs):
    """Same quantity on a planar card (F1 truth): -Theta phi at pure motion, Coriolis terms vanish."""
    u, vv, r = refs
    out = {}
    for key, nu, idx in (("F_u_ref", (u, 0, 0), 0), ("F_v_ref", (0, vv, 0), 1), ("N_r_ref", (0, 0, r), 2)):
        out[key] = float(-(v.params["Theta"] @ P.phi_np(np.array(nu)))[idx])
    return out


def runs(fam):
    v = P.FAMILIES[fam]()
    n = v.n_act
    if fam == "torpedo":
        U = 1.0
        return {
            "decay_surge": (np.array([0, 0, 0, 1.5, 0, 0]), np.zeros((150, n))),
            "decay_sway": (np.array([0, 0, 0, 0, 0.3, 0]), np.zeros((150, n))),
            "decay_yaw": (np.array([0, 0, 0, 0, 0, 0.3]), np.zeros((150, n))),
            "step_prop": (np.zeros(6), np.tile([1.0, 0.0], (300, 1))),
            "step_rudder": (np.array([0, 0, 0, U, 0, 0]),
                            np.concatenate([np.tile([0.32, 0.0], (20, 1)), np.tile([0.32, 0.2], (180, 1))])),
        }
    surge = np.array([1, 1, -1, -1]) * 0.8
    yaw = np.array([1, -1, 1, -1]) * 0.5     # B[2] signs: +,-,+,- -> pure yaw moment (approx.)
    return {
        "decay_surge": (np.array([0, 0, 0, 0.6, 0, 0]), np.zeros((100, n))),
        "decay_sway": (np.array([0, 0, 0, 0, 0.4, 0]), np.zeros((100, n))),
        "decay_yaw": (np.array([0, 0, 0, 0, 0, 1.0]), np.zeros((100, n))),
        "step_surge": (np.zeros(6), np.tile(surge, (150, 1))),
        "step_yaw": (np.zeros(6), np.tile(yaw, (150, 1))),
    }


def summarise(name, x):
    """Scalar features of a rollout x (T+1, 6): half-decay time of the excited DOF, final velocities."""
    dt = 0.1
    if name.startswith("decay"):
        j = {"decay_surge": 3, "decay_sway": 4, "decay_yaw": 5}[name]
        y = np.abs(x[:, j])
        half = np.argmax(y <= 0.5 * y[0]) * dt if np.any(y <= 0.5 * y[0]) else float("nan")
        return dict(t_half=float(half), end=float(x[-1, j]))
    return dict(u_end=float(x[-1, 3]), v_end=float(x[-1, 4]), r_end=float(x[-1, 5]))


def rich_residual(T, v, env, n=6000):
    """Relative residual of the rich-class equation-error fit on this tier's noise-free samples."""
    nu, a, ph, nd = T.truth_samples(n, 11, env)
    p, _ = F.fit_ls(F.rich_view(v), nu, a, ph, nd)
    pred = np.linalg.solve(p["M"], (ph @ p["Theta"].T + _tau(v, p, nu, a)).T).T
    return float(np.linalg.norm(pred - nd) / np.linalg.norm(nd)), p


def _tau(v, p, nu, a):
    if v.kind == "thr":
        k = np.where(a >= 0, p["kf"], p["kr"])
        return (p["B"] @ (k * a * np.abs(a)).T).T
    k = np.where(a[:, 0] >= 0, p["kf"][0], p["kr"][0])
    prop = k * a[:, 0] * np.abs(a[:, 0])
    u = nu[:, 0]
    return np.stack([prop, 0 * prop, 0 * prop], 1) + (u * np.abs(u) * a[:, 1])[:, None] * p["Gd"][None, :]


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    res = {}
    t0 = time.time()
    for fam in ("rov", "torpedo"):
        v = P.FAMILIES[fam]()
        refs = named.REF_SPEED[PUB[fam]]
        pub = {k: named.add_ref_forces(val, refs) for k, val in named.published()[PUB[fam]].items()}
        r_f = dict(published={k: {q: d.get(q) for q in ("F_u_ref", "F_v_ref", "N_r_ref", "m", "Izz", "A_u", "A_v",
                                                        "A_r")} for k, d in pub.items()},
                   card_F1=card_forces(v, refs), refs=refs,
                   card_M=np.diag(v.params["M"]).tolist())
        T1 = truth.factory("F1", v)
        T1b = truth.factory("F1b", v)
        roll = {}
        for nm, (x0, cm) in runs(fam).items():
            roll[nm] = {"F1": summarise(nm, T1.rollout(x0, cm)["x"]), "F1b": summarise(nm, T1b.rollout(x0, cm)["x"])}
        for vis in ("default", "ittc"):
            T = S.factory(fam, vis)
            info = parse_info(T.info())
            pf = probe_forces(T, info, refs)
            for nm, (x0, cm) in runs(fam).items():
                roll[nm][f"T2_{vis}"] = summarise(nm, T.rollout(x0, cm)["x"])
            rr_box, _ = rich_residual(T, v, None)
            rr_pool, p_pool = rich_residual(T, v, POOL_ENV[fam])
            r_f[f"T2_{vis}"] = dict(info=info, ref_forces=pf, rich_resid_box=rr_box, rich_resid_pool=rr_pool,
                                    Mstar_pool_diag=np.diag(p_pool["M"]).tolist())
            T.close()
        for nm, tier in (("F1b", T1b),):
            rr_box = rich_residual(tier, v, None)[0]
            rr_pool = rich_residual(tier, v, POOL_ENV[fam])[0]
            r_f["F1b_rich_resid"] = dict(box=rr_box, pool=rr_pool)
        r_f["rollouts"] = roll
        res[fam] = r_f
        print(fam, json.dumps(r_f, indent=1, default=float)[:3000], flush=True)
    res["wall_s"] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(out, "sanity.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
