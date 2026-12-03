"""EST-CORE item 2 cell runner (cluster: hydroid_research.cluster.submit --runner hydroid_research.est.core_runner).

Cells: {"part": "cov", "vehicle", "tier", "sd", "n_boot", "boot_maxit"} -> the EST-OE item-2 mask fit (same seed,
log, no-DVL derivation, qualification, EE initialisation on all usable samples, OE on the first 70 %) run through
est.core.estimate, with every covariance option (FIM, block sandwich variants at 5 / 10 / 20 s blocks, block-weighted
bootstrap at 10 s); {"part": "pt", "vehicle", "tier"} -> the long-log (2400 s) pseudo-true through est.core.
{"part": "multi", "cells": [...]} packs several cells. Writes <part>_<job>.json rows into --out.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from hydroid_research.est import core as EC
from hydroid_research.est import logsim as LS
from hydroid_research.est import mine as MN
from hydroid_research.est import oe as OE
from hydroid_research.est import oe_runner as RN


def f1b_logsim_truth(vn, tier, seed):
    """Truth factory (oe_runner convention) for the out-of-class F1b truth (D0034) in mission logs: logsim driver /
    sensors / disturbance with hydroid_research.truth.factory("F1b", v) dynamics (walls and tether off: open-water logs), no
    deadband / voltage law in the thrust (the structure is built with deadband = gamma = 0)."""
    import jax
    from hydroid_research import planar as P
    from hydroid_research.truth import factory
    v = P.FAMILIES[vn]()
    T = factory("F1b", v, wall=0.0, tether=0.0) if v.kind == "thr" else factory("F1b", v, wall=0.0)

    def sim(profile, richness, seed, T_, skill, defects, disturbance):
        with jax.enable_x64(True):
            return LS.simulate(v, profile, richness, seed=seed, T=T_, skill=skill, defects=defects,
                               disturbance=disturbance, truth=T)
    return dict(vehicle=v, simulate=sim, phi_true=None, label="F1b-logsim (wall/tether off)", deadband=0.0, gamma=0.0)


def _log_nd(vn, tier, seed, T):
    TF = f1b_logsim_truth(vn, tier, seed) if tier == "F1b" else RN.logsim_truth(vn, tier, seed)
    v = TF["vehicle"]
    spec = MN.make_spec(v, db=TF.get("deadband", LS.DEADBAND.get(vn, 0.07)), gamma=TF.get("gamma", LS.GAMMA_V))
    log, tr = TF["simulate"]("manual", "med", seed, T, "intermediate", False, 0.03)
    lnd = OE.derive_nodvl_log(log, win=25, seed=seed)          # == oe_runner.ee_pos_fit (pose noise, SG 25)
    return TF, v, spec, lnd


def cell_cov(vn, tier, sd, n_boot=50, boot_maxit=30, starts="auto"):
    seed = 20000 + 100 * RN.VEH.index(vn) + sd               # == oe_runner.cell_p23
    TF, v, spec, lnd = _log_nd(vn, tier, seed, 400.0)
    st = EC.CoreStructure.from_mine_spec(spec, v)
    t0 = time.time()
    res = EC.estimate(lnd, st, method="oe", weights="all", sg_win=11, mask_init=False,
                      mask=lambda tt: tt < tt[0] + 0.7 * (tt[-1] - tt[0]), n_boot=n_boot, boot_maxit=boot_maxit,
                      rng=np.random.default_rng([seed, 77]), block_s=10.0, starts=starts)
    wall = time.time() - t0
    covs = {k: c for k, c in res.covs.items()}
    for bs in (5.0, 20.0):
        _, _, info = EC.oe_sandwich(res.raw["res"], bs, variants=True)
        for k, c in info["variants"].items():
            covs[f"sandwich_{k}_b{int(bs)}"] = c
    phi_true = TF.get("phi_true")
    row = dict(vehicle=vn, tier=tier, sd=sd, seed=seed, names=res.names, phi=res.mean.tolist(),
               covs={k: np.asarray(c).tolist() for k, c in covs.items()},
               boot_draws=None if res.raw["draws"] is None else res.raw["draws"].tolist(),
               phi_true=None if phi_true is None else np.asarray(phi_true).tolist(),
               input=EC._jsonable(res.input), noise=res.disturbance, sandwich_info=EC._jsonable(res.raw["sandwich"]),
               boot_info=res.raw["bootstrap"], starts=res.starts, quality=res.quality, iters=int(res.raw["res"]["iters"]), n_seg=int(res.raw["res"]["prob"].S),
               wall_s=wall)
    return [row]


def cell_pt(vn, tier, T=2400.0, starts="auto"):
    seed = 29000 + 100 * RN.VEH.index(vn)                     # == oe_runner.cell_pseudo_true
    TF, v, spec, lnd = _log_nd(vn, tier, seed, T)
    st = EC.CoreStructure.from_mine_spec(spec, v)
    res = EC.estimate(lnd, st, method="oe", weights="all", sg_win=11, starts=starts)
    return [dict(vehicle=vn, tier=tier, seed=seed, kind="pseudo_true_core", starts_used=res.starts, quality=res.quality, T=T, names=res.names,
                 phi=res.mean.tolist(), sd_fim=res.sd("fim").tolist(), sd_sandwich=res.sd("sandwich").tolist(),
                 wall_s=res.raw["wall_s"])]


def cell_k9(fam, tier, traj, reps=None, block_n=20, n_boot=200):
    """K9 (iid) / K9b (one 40-s trajectory; torpedo 4 x 10 s) protocol of hydroid_research.truth.f1b_run (same rng seed 16,
    n = 400, 5 % force noise, GLS weights, M_A known, pseudo-true from 100k samples of the same design, bollard
    anchor), estimated with the est.core linear engine; coverage of the pseudo-true per covariance option:
    fim (s2-scaled, the K9 definition), sandwich_iid (HC0 per row, F1B's sandwich), sandwich_block (blocks of
    block_n consecutive samples, HC1), bootstrap_block (multinomial over the same blocks)."""
    from scipy.stats import norm
    from hydroid_research import planar as P
    from hydroid_research.truth import factory
    from hydroid_research.truth import f1b_run as FR
    v = P.FAMILIES[fam]()
    T = factory("F1", FR._in_class(v)) if tier == "T0" else factory(tier, v)
    reps = reps or (200 if fam == "rov" else 100)
    rng = np.random.default_rng(16)
    z = norm.ppf(0.975)
    sampler = FR.TrajSampler(T, seg_T=400 if T.kind == "thr" else 100) if traj else T.truth_samples
    sig_d = 0.05 * np.sqrt(np.mean(sampler(4000, 0)[3] ** 2, 0)) * np.abs(np.diag(T.v.params["M"]))
    A, _, yc = FR._design(T, 100000, rng, sig_d, seed=12345, sampler=sampler)
    keep = np.linalg.norm(A, axis=0) > 1e-9 * np.linalg.norm(A)
    A = A[:, keep]
    pseudo = np.linalg.lstsq(A, yc, rcond=None)[0]
    p = len(pseudo)
    hits = {k: [] for k in ("fim", "sandwich_iid", "sandwich_block", "bootstrap_block")}
    brng = np.random.default_rng(99)
    for _ in range(reps):
        Af, yf, _ = FR._design(T, 400, rng, sig_d, sampler=sampler)
        Af = Af[:, keep]
        eng = EC.GaussianLinear(EC.GaussianPrior([str(i) for i in range(p)], np.zeros(p), sd=np.ones(p),
                                                 informative=False, ridge=1e-12))
        for b in range(0, len(yf), 3 * block_n):
            eng.add_rows(Af[b:b + 3 * block_n], yf[b:b + 3 * block_n], np.ones(len(yf[b:b + 3 * block_n])), block=b)
        th = eng.mean()
        r = yf - Af @ th
        G = np.linalg.inv(Af.T @ Af)
        s2 = r @ r / (len(yf) - p)
        se = dict(fim=np.sqrt(np.diag(G) * s2),
                  sandwich_iid=np.sqrt(np.diag(G @ ((Af * r[:, None] ** 2).T @ Af) @ G)),
                  sandwich_block=np.sqrt(np.diag(eng.cov_sandwich())),
                  bootstrap_block=np.sqrt(np.diag(EC._bootstrap_linear(eng, n_boot, brng))))
        for k, sd in se.items():
            hits[k].append(np.abs(th - pseudo) <= z * sd)
    return [dict(part="k9b" if traj else "k9", tier=tier, family=fam, reps=reps, n=400, block_n=block_n,
                 misfit_over_noise=float(np.sqrt(np.mean((yc - A @ pseudo) ** 2))),
                 **{f"coverage_{k}": float(np.mean(h)) for k, h in hits.items()})]


def run_cell(cell):
    if cell["part"] == "multi":
        out = []
        for c in cell["cells"]:
            out += run_cell(c)
        return out
    if cell["part"] == "cov":
        return cell_cov(cell["vehicle"], cell.get("tier", "in"), int(cell["sd"]), int(cell.get("n_boot", 50)),
                        int(cell.get("boot_maxit", 30)), cell.get("starts", "ee"))
    if cell["part"] == "k9":
        return cell_k9(cell["family"], cell["tier"], bool(cell["traj"]), cell.get("reps"), int(cell.get("block_n", 20)))
    if cell["part"] == "pt":
        return cell_pt(cell["vehicle"], cell.get("tier", "in"), starts=cell.get("starts", "ee"))
    raise ValueError(cell["part"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int, required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    raw = json.load(open(a.cells))
    cells = raw.get("jobs") if isinstance(raw, dict) else raw
    cell = cells[a.job]
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    rows = run_cell(cell)
    part = cell["cells"][0]["part"] if cell["part"] == "multi" else cell["part"]
    json.dump(dict(cell=cell, rows=rows, seconds=time.time() - t0),
              open(os.path.join(a.out, f"{part}_{a.job:04d}.json"), "w"))
    json.dump({"seconds": time.time() - t0, "n_rows": float(len(rows))}, open(os.path.join(a.out, "metrics.json"), "w"))


if __name__ == "__main__":
    main()
