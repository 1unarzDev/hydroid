"""EST-CORE item 2 cell runner (cluster: hydroid.cluster.submit --runner hydroid.est.core_runner).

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

from hydroid.est import core as EC
from hydroid.est import logsim as LS
from hydroid.est import mine as MN
from hydroid.est import oe as OE
from hydroid.est import oe_runner as RN


def _log_nd(vn, tier, seed, T):
    TF = RN.logsim_truth(vn, tier, seed)
    v = TF["vehicle"]
    spec = MN.make_spec(v, db=LS.DEADBAND.get(vn, 0.07))
    log, tr = TF["simulate"]("manual", "med", seed, T, "intermediate", False, 0.03)
    lnd = OE.derive_nodvl_log(log, win=25, seed=seed)          # == oe_runner.ee_pos_fit (pose noise, SG 25)
    return TF, v, spec, lnd


def cell_cov(vn, tier, sd, n_boot=50, boot_maxit=30):
    seed = 20000 + 100 * RN.VEH.index(vn) + sd               # == oe_runner.cell_p23
    TF, v, spec, lnd = _log_nd(vn, tier, seed, 400.0)
    st = EC.CoreStructure.from_mine_spec(spec, v)
    t0 = time.time()
    res = EC.estimate(lnd, st, method="oe", weights="all", sg_win=11, mask_init=False,
                      mask=lambda tt: tt < tt[0] + 0.7 * (tt[-1] - tt[0]), n_boot=n_boot, boot_maxit=boot_maxit,
                      rng=np.random.default_rng([seed, 77]), block_s=10.0)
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
               boot_info=res.raw["bootstrap"], iters=int(res.raw["res"]["iters"]), n_seg=int(res.raw["res"]["prob"].S),
               wall_s=wall)
    return [row]


def cell_pt(vn, tier, T=2400.0):
    seed = 29000 + 100 * RN.VEH.index(vn)                     # == oe_runner.cell_pseudo_true
    TF, v, spec, lnd = _log_nd(vn, tier, seed, T)
    st = EC.CoreStructure.from_mine_spec(spec, v)
    res = EC.estimate(lnd, st, method="oe", weights="all", sg_win=11)
    return [dict(vehicle=vn, tier=tier, seed=seed, kind="pseudo_true_core", T=T, names=res.names,
                 phi=res.mean.tolist(), sd_fim=res.sd("fim").tolist(), sd_sandwich=res.sd("sandwich").tolist(),
                 wall_s=res.raw["wall_s"])]


def run_cell(cell):
    if cell["part"] == "multi":
        out = []
        for c in cell["cells"]:
            out += run_cell(c)
        return out
    if cell["part"] == "cov":
        return cell_cov(cell["vehicle"], cell.get("tier", "in"), int(cell["sd"]), int(cell.get("n_boot", 50)),
                        int(cell.get("boot_maxit", 30)))
    if cell["part"] == "pt":
        return cell_pt(cell["vehicle"], cell.get("tier", "in"))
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
