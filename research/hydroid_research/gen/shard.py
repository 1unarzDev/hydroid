"""Sharded HydroGen corpus (cfcap gen/shard.py pattern): columnar npz + JSON sidecar + manifest.

    python -m hydroid_research.gen.shard --out ~/.cache/marine-runs/2026-12/hydroid/gen_v0 --per-family 200 --shard 50

Layout: <out>/<family>/shard_<k:03d>.npz (+ .json sidecar, + .cards.jsonl.gz full cards); manifest.json rebuilt
from the sidecars. Shard k of a family scans seeds [k*SEED_STRIDE, (k+1)*SEED_STRIDE) in order and keeps the first
``n`` vehicles passing every filter, so the corpus is a deterministic function of (family, k, n, code). A shard
whose sidecar exists and whose npz checksum matches is skipped (resume). Cards are content-addressed by
Design.card_hash (grammar parameters + fidelity tag).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pathlib
import time
from collections import Counter

import numpy as np

from hydroid_research.gen import coeffs, filters, grammar, prior
from hydroid_research.gen.geom import design_to_json

SCHEMA = "hydroid_research.gen/v0b"
FIDELITY = "L0L1+P"
SEED_STRIDE = 100_000
NMAX = 10
LAYOUTS = sorted({*grammar.ROV_LAYOUTS, "stern", "hover", "twin", "azimuth", "diff_bow", "x4"})


def _rows(card):
    d = card["design"]
    r = dict(seed=d.seed, layout=LAYOUTS.index(d.layout), n_thr=len(d.thrusters),
             fault=["none", "derate", "fail"].index(d.tags.get("fault", "none")), mass=card["truth_raw"]["m"])
    lo, hi = np.min([np.asarray(p.pos) - p.extents() / 2 for p in d.prims], 0), \
        np.max([np.asarray(p.pos) + p.extents() / 2 for p in d.prims], 0)
    r["length"] = float(hi[0] - lo[0])
    met = card["metrics"]
    for k in ("U_max", "tau_u", "tau_r", "rank"):
        r[k] = float(met[k])
    r["stab"] = float(met.get("BG", met.get("GMT", np.nan)))
    r["semi_planing"] = bool(met.get("semi_planing", False))
    f = card["truth_raw"]["perturb"]
    r["perturb"] = np.r_[f["ma"], f["dl"], f["dq"], f["lift"], f["gd"], f["z_vehicle"]]
    r["truthbase_Ma6"] = card["truth_base_raw"]["Ma"]
    r["truthbase_Dq6"] = np.asarray(card["truth_base_raw"]["Dq"])
    r["truthbase_Dl6"] = np.asarray(card["truth_base_raw"]["Dl"])
    for ch in ("truth", "prior"):
        m6, pl = card[ch]["marine6"], card[ch]["planar"]
        r[f"{ch}_M3"] = pl["M"]
        r[f"{ch}_Theta"] = pl["Theta"]
        r[f"{ch}_Mrb6"] = m6["Mrb"]
        r[f"{ch}_Ma6"] = m6["Ma"]
        r[f"{ch}_Dl6"] = np.diag(m6["Dl"])
        r[f"{ch}_Dq6"] = m6["Dq"]
        pad = lambda a: np.r_[np.asarray(a, float), np.full(NMAX - len(a), np.nan)]
        r[f"{ch}_fmax"] = pad(m6["fmax_all"])
        r[f"{ch}_fmin"] = pad(m6["fmin_all"])
        r[f"{ch}_tc"] = pad(m6["tc_all"])
        T = np.full((6, NMAX), np.nan)
        T[:, :m6["Tfull"].shape[1]] = m6["Tfull"]
        r[f"{ch}_T6"] = T
        r[f"{ch}_Gd"] = np.asarray(pl["Gd"]) if pl.get("Gd") is not None else np.full(3, np.nan)
        r[f"{ch}_proj_r2"] = pl["proj_r2"]
        r[f"{ch}_m6pack"] = coeffs.pack_marine6(m6) if m6["packable"] else np.full(sum(n for _, n in coeffs.FIELDS), np.nan)
    return r


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


def generate(family, k, n, log=print):
    rows, cards, fails, attempts = [], [], Counter(), 0
    seed = k * SEED_STRIDE
    t0 = time.time()
    while len(rows) < n:
        d = grammar.generate(family, seed)
        attempts += 1
        try:
            card = coeffs.vehicle_card(d)
            f = card["filters"]
        except Exception as e:      # numerical failure counts as a rejection, reported
            f = {"exception": False}
            fails[f"exception:{type(e).__name__}"] += 1
            card = None
        for name, ok in f.items():
            if not ok:
                fails[name] += 1
        if card is not None and all(f.values()):
            rows.append(_rows(card))
            cards.append(dict(hash=d.card_hash(FIDELITY), design=design_to_json(d), filters=f,
                              metrics=_jsonable(card["metrics"]),
                              truth=_jsonable({k_: v for k_, v in card["truth"]["planar"].items()}),
                              prior=_jsonable({k_: v for k_, v in card["prior"]["planar"].items()})))
        seed += 1
    cols = {key: np.stack([np.asarray(r[key]) for r in rows]) for key in rows[0]}
    meta = dict(schema=SCHEMA, family=family, shard=k, n=n, attempts=attempts, fails=dict(fails),
                seed_lo=k * SEED_STRIDE, seed_hi=seed, secs=time.time() - t0, fidelity=FIDELITY, nmax=NMAX,
                layouts=LAYOUTS, basis=coeffs.BASIS, marine6_fields=[list(x) for x in coeffs.FIELDS],
                prior_sigma={**prior.SIGMA, **prior.SIGMA_FAMILY.get(family, {})}, filters=list(filters.ORDER),
                hashes=[c["hash"] for c in cards])
    log(f"{family} shard {k}: {n}/{attempts} accepted in {meta['secs']:.0f}s fails={dict(fails)}")
    return cols, cards, meta


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_shard(out, family, k, n, force=False, log=print):
    d = pathlib.Path(out) / family
    d.mkdir(parents=True, exist_ok=True)
    npz, side = d / f"shard_{k:03d}.npz", d / f"shard_{k:03d}.json"
    if side.exists() and npz.exists() and not force:
        meta = json.loads(side.read_text())
        if meta.get("sha256") == _sha(npz) and meta.get("n") == n:
            log(f"skip {npz}")
            return meta
    cols, cards, meta = generate(family, k, n, log)
    tmp = npz.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **cols)
    os.replace(tmp, npz)
    with gzip.open(d / f"shard_{k:03d}.cards.jsonl.gz", "wt") as f:
        for c in cards:
            f.write(json.dumps(c) + "\n")
    meta["sha256"] = _sha(npz)
    side.write_text(json.dumps(meta, indent=1))
    return meta


def descriptors(Z):
    """Standardised log-descriptors for near-duplicate thinning (geometry scale, normalised coefficients, actuation)."""
    m = Z["truth_Mrb6"][:, 0, 0]
    Izz = Z["truth_Mrb6"][:, 5, 5]
    L = Z["length"]
    cols = [np.log(m), np.log(L), np.log(Z["truth_Ma6"][:, 0, 0] / m), np.log(Z["truth_Ma6"][:, 1, 1] / m),
            np.log(Z["truth_Ma6"][:, 5, 5] / Izz), np.log(Z["truth_Dq6"][:, 0] * L / m + 1e-9),
            np.log(Z["truth_Dq6"][:, 1] * L / m + 1e-9), np.log(Z["truth_Dq6"][:, 5] / Izz + 1e-9),
            np.log(np.nanmax(Z["truth_fmax"], 1) / (m * 9.81) + 1e-9)]
    X = np.stack(cols, 1)
    med = np.median(X, 0)
    iqr = np.subtract(*np.percentile(X, [75, 25], 0)) + 1e-9
    X = (X - med) / iqr
    lay = np.eye(len(LAYOUTS))[Z["layout"]] * 3.0          # different layouts are never duplicates
    return np.hstack([X, lay, Z["n_thr"][:, None] * 3.0])


def thin(Z, frac=0.1):
    """Greedy near-duplicate thinning per family: drop a vehicle whose descriptor distance to an already kept one is
    below ``frac`` x the family's median nearest-neighbour distance. Returns a boolean keep mask."""
    keep = np.ones(len(Z["seed"]), bool)
    stats = {}
    for fam in np.unique(Z["family"]):
        idx = np.where(Z["family"] == fam)[0]
        X = descriptors({k: v[idx] for k, v in Z.items()})
        D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
        np.fill_diagonal(D, np.inf)
        tau = frac * np.median(D.min(1))
        kept = []
        for i in range(len(idx)):
            if kept and D[i, kept].min() < tau:
                keep[idx[i]] = False
            else:
                kept.append(i)
        stats[str(fam)] = dict(n=len(idx), kept=len(kept), tau=float(tau), median_nn=float(np.median(D.min(1))))
    return keep, stats


def write_manifest(out):
    out = pathlib.Path(out)
    shards = sorted(out.glob("*/shard_*.json"))
    metas = [json.loads(p.read_text()) for p in shards]
    man = dict(schema=SCHEMA, shards=[dict(path=str(p.relative_to(out)), family=m["family"], n=m["n"],
                                           attempts=m["attempts"], sha256=m["sha256"]) for p, m in zip(shards, metas)])
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    return man


def load(out, family=None):
    """Concatenate the npz shards of a family (or all) into one dict of arrays (+ 'family' column)."""
    out = pathlib.Path(out)
    fams = [family] if family else grammar.FAMILIES
    parts = []
    for fam in fams:
        for p in sorted((out / fam).glob("shard_*.npz")):
            z = dict(np.load(p))
            z["family"] = np.full(len(z["seed"]), fam)
            parts.append(z)
    return {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}


def _worker(args):
    out, fam, k, n = args
    return write_shard(out, fam, k, n)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/.cache/marine-runs/2026-12/hydroid/gen_v0b"))
    ap.add_argument("--per-family", type=int, default=100)
    ap.add_argument("--shard", type=int, default=50)
    ap.add_argument("--families", default=",".join(grammar.FAMILIES))
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args(argv)
    jobs = [(a.out, fam, k, a.shard) for fam in a.families.split(",") for k in range(a.per_family // a.shard)]
    if a.procs > 1:
        from multiprocessing import get_context
        with get_context("spawn").Pool(a.procs) as pool:
            metas = pool.map(_worker, jobs, chunksize=1)
    else:
        metas = [_worker(j) for j in jobs]
    man = write_manifest(a.out)
    Z = load(a.out)
    keep, stats = thin(Z)
    pathlib.Path(a.out, "thin.json").write_text(json.dumps(dict(
        keep=[[str(f), int(s_)] for f, s_, k in zip(Z["family"], Z["seed"], keep) if k], stats=stats), indent=1))
    print(json.dumps(dict(shards=len(man["shards"]), attempts=sum(m["attempts"] for m in metas)), indent=1))


if __name__ == "__main__":
    main()
