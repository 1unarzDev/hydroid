"""Independent prior and truth chains from the HydroGen generator (owner round 2, item 2; goal.md §6).

* Vehicles: the named real designs encoded through the generator grammar (hydroid_research.gen.named: BlueROV2 Heavy,
  REMUS 100, RoboBoat catamaran), exported to planar form by hydroid_research.gen.export (GEN-V1; used read-only).
* Truth of a seed = the TRUTH chain (L0/L1 + the generator's truth perturbation layer, full Theta over every basis)
  plus a per-seed log-normal unit-to-unit perturbation (TRUTH_SEED_SD) with the Coriolis/Munk entries shifted
  consistently with the perturbed mass matrix.
* Prior = the PRIOR chain restricted to the identifier class, with the weighed rigid-body mass of the truth (mass is
  measured, not a hydrodynamic coefficient) and its relative sd per parameter calibrated on the DEV300 corpus
  (prior-chain vs truth-chain disagreement over DEV vehicles of the same class; DEV is disjoint from the named
  vehicles and from TEST/UNSEEN seed ranges). So prior != truth by construction.
* Structure-ensemble scales: RMS magnitude (normalised by the row mass) over DEV truth chains of each Theta entry
  that is outside the identifier mask.
"""
from __future__ import annotations

import copy
import json
import os
from functools import lru_cache

import numpy as np

from .. import planar as P

NAMED = {"rov": "bluerov2_heavy", "cat": "roboboat_cat", "torpedo": "remus100"}
DEV_DIR = os.path.expanduser("~/.cache/marine-runs/2026-12/hydroid/dev300")
TRUTH_SEED_SD = dict(MA=0.10, TH=0.15, KF=0.05, KR=0.05, GD=0.10, LAG=0.20)
REL_CLIP = (0.15, 2.0)


@lru_cache(maxsize=None)
def _export(cls):
    from ..gen import coeffs, export, named
    d = named.design(NAMED[cls])
    card = coeffs.vehicle_card(d)
    ex = export.export_card(card)
    return ex


def truth_base(cls):
    return copy.deepcopy(_export(cls)["vehicle"])


def prior_vehicle(cls):
    """Prior-chain vehicle with the truth's weighed M_RB; added mass and coefficients from the prior chain."""
    return prior_from_export(_export(cls))


def prior_from_export(ex):
    """prior_vehicle for any export_card result (named vehicle or generator draw)."""
    tv, pv = ex["vehicle"], copy.deepcopy(ex["prior_vehicle"])
    p = pv.params
    M_old = np.asarray(p["M"], float)
    MA = M_old - np.asarray(pv.mrb, float)
    M_new = np.asarray(tv.mrb, float) + MA
    p["Theta"] = shift_coriolis(np.asarray(p["Theta"], float), M_old, M_new)
    p["M"] = M_new
    pv.mrb = np.asarray(tv.mrb, float).copy()
    return pv, float(ex["meta"]["length"]) / 2


def shift_coriolis(Theta, M_old, M_new):
    th = Theta.copy()
    for (d, b), val in P.coriolis_theta(M_new).items():
        th[d, P.IDX[b]] += val - P.coriolis_theta(M_old).get((d, b), 0.0)
    return th


def draw_truth(cls, rng):
    return perturb_truth(truth_base(cls), rng)


def perturb_truth(v, rng):
    """Per-seed unit-to-unit perturbation (TRUTH_SEED_SD) + dissipativity guard of a truth-chain vehicle, in place
    (draw_truth applies it to the named vehicle; hydroid_research.gen.genx to a generator draw)."""
    p = {k: np.array(x, float, copy=True) for k, x in v.params.items()}
    f = lambda s: float(np.exp(s * np.clip(rng.normal(), -2, 2)))
    M_old = p["M"].copy()
    MA = p["M"] - v.mrb
    for i in range(3):
        MA[i, i] *= f(TRUTH_SEED_SD["MA"])
    if v.kind == "fin":
        s = f(TRUTH_SEED_SD["MA"])
        MA[1, 2] *= s
        MA[2, 1] *= s
    M_new = v.mrb + MA
    cor = {(d, P.IDX[b]) for (d, b) in P.coriolis_theta(M_old)}
    th = p["Theta"].copy()
    for d in range(3):
        for k in range(P.K):
            if th[d, k] != 0 and (d, k) not in cor:
                th[d, k] *= f(TRUTH_SEED_SD["TH"])
    th = shift_coriolis(th, M_old, M_new)
    # dissipativity guard: the GEN-V1 truth chain gives the BlueROV2 a slightly POSITIVE N_r|r| (+0.07), which makes
    # full-torque spins run away (no equilibrium above ~26 Nm). Diagonal damping entries are clamped to <= 0.
    guard = []
    for d, b in ((0, "u"), (0, "u|u|"), (1, "v"), (1, "v|v|"), (2, "r"), (2, "r|r|")):
        k = P.IDX[b]
        if th[d, k] > 0:
            guard.append((d, b, float(th[d, k])))
            th[d, k] = 0.0
    p["Theta"] = th
    p["M"] = M_new
    p["kf"] = p["kf"] * np.array([f(TRUTH_SEED_SD["KF"]) for _ in p["kf"]])
    p["kr"] = p["kr"] * np.array([f(TRUTH_SEED_SD["KR"]) for _ in p["kr"]])
    if "Gd" in p:
        p["Gd"] = p["Gd"] * np.array([f(TRUTH_SEED_SD["GD"]) for _ in p["Gd"]])
    p["lag"] = p["lag"] * np.array([f(TRUTH_SEED_SD["LAG"]) for _ in p["lag"]])
    v.params = p
    v.notes = v.notes + (f" dissipativity_guard={guard}" if guard else "")
    v.guard = guard
    return v


def _key(nm):
    """Calibration key of a free name (thrusters pooled)."""
    return (nm[0], nm[1], nm[2]) if nm[0] in ("MA", "TH", "GD") else (nm[0],)


def _val(v, nm):
    from .model import value_of
    return float(value_of(v, v.params, nm))


def _scale(v, nm):
    if nm[0] in ("MA", "TH"):
        return float(abs(v.params["M"][nm[1], nm[1]]))
    if nm[0] == "GD":
        return float(abs(v.params["M"][nm[1], nm[1]]))
    return float(np.mean(np.abs(v.params["kf"])))


CAL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "q2r2_dev_calibration.json")


@lru_cache(maxsize=None)
def dev_calibration(cls):
    """Returns dict(rel={key: rel sd}, floor={key: median |truth|/scale}, extra={(d,k): rms |truth|/M_dd}, n=..).
    Loaded from CAL_PATH (shipped with the package, written by save_calibration from DEV300) when present."""
    if os.path.exists(CAL_PATH):
        d = json.load(open(CAL_PATH))[cls]
        tk = lambda s: tuple(int(x) if x.strip().lstrip("-").isdigit() else x.strip().strip("'")
                             for x in s.strip("()").split(",") if x.strip())
        return dict(rel={tk(k): v for k, v in d["rel"].items()}, floor={tk(k): v for k, v in d["floor"].items()},
                    extra={tk(k): v for k, v in d["extra"].items()}, n=d["n"])
    return _dev_calibration(cls)


def save_calibration(path=CAL_PATH):
    out = {}
    for cls in NAMED:
        d = _dev_calibration(cls)
        out[cls] = dict(rel={str(k): v for k, v in d["rel"].items()}, floor={str(k): v for k, v in d["floor"].items()},
                        extra={str(k): v for k, v in d["extra"].items()}, n=d["n"], source=DEV_DIR)
    json.dump(out, open(path, "w"), indent=1)
    return out


def _dev_calibration(cls):
    from ..gen.export import load_dev
    from .model import in_class, names_of
    items = [it for it in load_dev(DEV_DIR) if it["meta"]["cls"] == cls]
    lr, mag, ext = {}, {}, {}
    for it in items:
        tv, pv = it["vehicle"], it["prior_vehicle"]
        try:
            names, known, free = names_of(in_class(tv))
        except Exception:
            continue
        for j in free:
            nm = names[j]
            t, q = _val(tv, nm), _val(pv, nm)
            k = _key(nm)
            s = _scale(tv, nm)
            if s <= 0 or not np.isfinite(t):
                continue
            mag.setdefault(k, []).append(abs(t) / s)
            if abs(t) < 1e-9 and abs(q) < 1e-9:
                continue
            if nm[0] == "KR" and min(abs(t), abs(q)) < 1e-3 * _scale(tv, nm):
                continue                                              # failed / derated thruster in DEV
            if t * q <= 0:
                lr.setdefault(k, []).append(np.log(4.0))             # sign/zero disagreement: a 4x error
            else:
                lr.setdefault(k, []).append(np.log(abs(t) / abs(q)))
        th = np.asarray(tv.params["Theta"])
        for d in range(3):
            for kk in range(P.K):
                if not tv.mask[d, kk]:
                    ext.setdefault((d, kk), []).append(th[d, kk] / abs(tv.params["M"][d, d]))
    rel = {k: float(np.clip(np.sqrt(np.mean(np.square(v))), *REL_CLIP)) for k, v in lr.items()}
    floor = {k: float(np.median(v)) for k, v in mag.items()}
    extra = {k: float(np.sqrt(np.mean(np.square(v)))) for k, v in ext.items()}
    return dict(rel=rel, floor=floor, extra=extra, n=len(items))


def make_card(cls):
    """Card from the prior chain with DEV-calibrated sd."""
    pv, half = prior_vehicle(cls)
    return card_from_prior(pv, half, cls)


def card_from_prior(pv, half, cls):
    """make_card for a given prior-chain vehicle (sd calibration of controller class ``cls``: rov | cat | torpedo)."""
    from . import model as M
    v = M.in_class(pv)
    names, known, free = M.names_of(v)
    mu0 = M.phi_of(v, v.params, names, free)
    cal = dev_calibration(cls)
    sd0 = np.zeros(len(free))
    for i, j in enumerate(free):
        nm = names[j]
        k = _key(nm)
        rel = cal["rel"].get(k, 0.5)
        fl = cal["floor"].get(k, 0.05) * _scale(v, nm)
        sd0[i] = rel * max(abs(mu0[i]), fl, 1e-3)
    sig_eq = M.SIG_A * np.abs(np.diag(v.params["M"]))
    card = M.Card(v=v, names=names, free=free, known=known, mu0=mu0, sd0=sd0, sig_eq=sig_eq, half_len=half)
    card.source = "gen"
    card.fam = cls
    card.calibration = dict(n_dev=cal["n"], rel={str(k): r for k, r in cal["rel"].items()})
    return card


def extra_scale(cls, card, terms):
    """Prior sd of each extra (out-of-mask) Theta term for the structure ensemble: DEV RMS |truth| / M_dd x M_dd."""
    cal = dev_calibration(cls)
    M = np.abs(np.diag(card.v.params["M"]))
    return np.array([max(cal["extra"].get((d, k), 0.0), 1e-3) * M[d] for d, k in terms])


def summary_json(cls):
    cal = dev_calibration(cls)
    return json.loads(json.dumps(dict(n=cal["n"], rel={str(k): v for k, v in cal["rel"].items()}), default=float))
