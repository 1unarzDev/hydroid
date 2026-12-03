"""Planar export: HydroGen card -> hydroid_research.planar.Vehicle (truth chain) + prior-chain planar params, and the
DEV planar corpus for MVE-2-PRIOR.

    ex = export_card(card)                    # dict(vehicle=planar.Vehicle (truth), prior=params, flags, meta)
    write_dev(out, n=300)                     # DEV300 jsonl.gz + manifest (TEST seed range reserved, not generated)
    items = load_dev(out)                     # list of dict(vehicle, prior_vehicle, meta)

Mirrors planar.py's named constructors: ``name`` is the controller class the harness keys its gains on
(control.omega_for: "rov" | "cat" | "torpedo"); the card id lives in ``notes`` and the manifest. Identifier mask =
the named vehicles' classes (diagonal damping + Coriolis for thr; Prestero-type terms for fin).
Unsupported in planar (flagged, excluded from DEV): mixed thruster + fin actuation (hover torpedo/glider: fins would
be dropped) and steerable thrusters (state-dependent B).
"""
from __future__ import annotations

import gzip
import json
import os
import pathlib
import time

import numpy as np

from hydroid_research.gen import coeffs, grammar
from hydroid_research.gen.geom import gtype

DEV_SEED0 = 2_000_000
TEST_SEED_RANGE = (5_000_000, 5_999_999)          # reserved: never generated or inspected during development
UNSEEN_SEED_RANGE = (7_000_000, 7_999_999)        # held-out families (UNSEEN-FAM)
LREF = {"rov": 0.46, "torpedo": 1.33, "cat": 1.1}
ARENA = {"rov": (18.0, 12.0), "torpedo": (25.0, 12.0), "cat": (40.0, 25.0)}


def _mask(names):
    from hydroid_research.planar import IDX, K
    mk = np.zeros((3, K), bool)
    for dof, b in names:
        mk[dof, IDX[b]] = True
    return mk


MASK_THR = [(0, "u"), (0, "u|u|"), (1, "v"), (1, "v|v|"), (2, "r"), (2, "r|r|"), (0, "vr"), (1, "ur"), (2, "uv")]
MASK_FIN = [(0, "u|u|"), (0, "vr"), (1, "v|v|"), (1, "uv"), (1, "ur"), (2, "r|r|"), (2, "uv"), (2, "ur")]


def flags_of(card):
    d = card["design"]
    pl = card["truth"]["planar"]
    f = dict(mixed_thr_fin=bool(gtype(d) == "rev" and d.layout != "stern" and len(d.fins) > 0),
             steerable=any(t.steer != (0.0, 0.0) for t in d.thrusters),
             failed_or_derated=any(t.health < 1 for t in d.thrusters),
             marine6_unpackable=not card["truth"]["marine6"]["packable"],
             semi_planing=bool(card["metrics"].get("semi_planing", False)),
             no_planar_actuator=bool(pl["kind"] == "thr" and pl["B"].shape[1] == 0))
    f["exportable"] = not (f["mixed_thr_fin"] or f["steerable"] or f["no_planar_actuator"])
    return f


def _vehicle(card, chain, cls, delay, arena, speeds, notes):
    from hydroid_research.planar import Vehicle
    pl = card[chain]["planar"]
    if pl["kind"] == "fin":
        p = dict(M=pl["M"], Theta=pl["Theta"], kf=np.asarray(pl["kf"], float), kr=np.asarray(pl["kr"], float),
                 Gd=np.asarray(pl["Gd"], float), lag=np.asarray(pl["lag"], float))
        lo, hi, mask = np.array([-1.0, -0.35]), np.array([1.0, 0.35]), _mask(MASK_FIN)
    else:
        n = pl["B"].shape[1]
        # failed thrusters: gain floored at 1e-6 N (control.allocate divides by k; 0/0 would be NaN)
        p = dict(M=pl["M"], Theta=pl["Theta"], B=np.asarray(pl["B"], float),
                 kf=np.maximum(np.asarray(pl["kf"], float), 1e-6), kr=np.maximum(np.asarray(pl["kr"], float), 1e-6),
                 lag=np.maximum(np.asarray(pl["lag"], float), 1e-3))
        lo, hi, mask = -np.ones(n), np.ones(n), _mask(MASK_THR)
    return Vehicle(cls, pl["kind"], p, delay_s=delay, cmd_lo=lo, cmd_hi=hi, mrb=np.asarray(pl["mrb"], float),
                   mask=mask, notes=notes, arena=arena, speeds=speeds)


def export_card(card):
    d = card["design"]
    pl = card["truth"]["planar"]
    cls = "torpedo" if pl["kind"] == "fin" else ("cat" if gtype(d) == "hull" else "rov")
    lo = np.min([np.asarray(p.pos) - p.extents() / 2 for p in d.prims], 0)
    hi = np.max([np.asarray(p.pos) + p.extents() / 2 for p in d.prims], 0)
    L = float(hi[0] - lo[0])
    s = float(np.clip(L / LREF[cls], 0.6, 3.0))
    arena = (ARENA[cls][0] * s, ARENA[cls][1] * s)
    U = float(card["metrics"]["U_max"])
    U = U if np.isfinite(U) else 0.7 * np.sqrt(9.81 * L)
    speeds = dict(pool=max(0.5 * U, 0.3), deploy=0.9 * U) if cls == "torpedo" else dict(pool=max(0.4 * U, 0.15),
                                                                                      deploy=0.9 * U)
    rng = np.random.default_rng([grammar.FAMILY_CODE[d.family], int(d.seed), 55])
    delay = float(rng.uniform(0.05, 0.25) if cls == "cat" else rng.uniform(0.02, 0.10))
    h = d.card_hash()
    notes = f"hydrogen card={h} family={d.family} seed={d.seed} layout={d.layout}"
    fl = flags_of(card)
    return dict(vehicle=_vehicle(card, "truth", cls, delay, arena, speeds, notes),
                prior_vehicle=_vehicle(card, "prior", cls, delay, arena, speeds, notes + " chain=prior"),
                flags=fl, meta=dict(card=h, family=d.family, seed=d.seed, layout=d.layout, cls=cls, length=L))


def _ser(v):
    return dict(name=v.name, kind=v.kind, params={k: np.asarray(x).tolist() for k, x in v.params.items()},
                delay_s=v.delay_s, cmd_lo=v.cmd_lo.tolist(), cmd_hi=v.cmd_hi.tolist(), mrb=v.mrb.tolist(),
                mask=v.mask.tolist(), notes=v.notes, arena=list(v.arena), speeds=v.speeds)


def _de(z):
    from hydroid_research.planar import Vehicle
    return Vehicle(z["name"], z["kind"], {k: np.asarray(x, float) for k, x in z["params"].items()},
                   delay_s=z["delay_s"], cmd_lo=np.asarray(z["cmd_lo"]), cmd_hi=np.asarray(z["cmd_hi"]),
                   mrb=np.asarray(z["mrb"]), mask=np.asarray(z["mask"], bool), notes=z["notes"],
                   arena=tuple(z["arena"]), speeds=z["speeds"])


def write_dev(out, n=300, families=grammar.FAMILIES, log=print):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    per = n // len(families)
    recs, man_fam, t0 = [], {}, time.time()
    for fi, fam in enumerate(families):
        seed, kept, att, rej = DEV_SEED0 + fi * 100_000, 0, 0, {}
        while kept < per:
            d = grammar.generate(fam, seed)
            att += 1
            card = coeffs.vehicle_card(d)          # L0/L1 + truth perturbation; prior untouched
            if not all(card["filters"].values()):
                rej["filters"] = rej.get("filters", 0) + 1
            else:
                ex = export_card(card)
                if not ex["flags"]["exportable"]:
                    for k in ("mixed_thr_fin", "steerable", "no_planar_actuator"):
                        if ex["flags"][k]:
                            rej[k] = rej.get(k, 0) + 1
                else:
                    recs.append(dict(meta=ex["meta"], flags=ex["flags"], truth=_ser(ex["vehicle"]),
                                     prior=_ser(ex["prior_vehicle"])))
                    kept += 1
            seed += 1
        man_fam[fam] = dict(seed_lo=DEV_SEED0 + fi * 100_000, seed_hi=seed - 1, kept=kept, attempts=att, rejected=rej)
        log(f"{fam}: {kept}/{att} {rej}")
    with gzip.open(out / "vehicles.jsonl.gz", "wt") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    man = dict(schema="hydroid_research.gen.dev/v1", split="DEV", n=len(recs), fidelity="L0L1+P (truth), L0 (prior)",
               families=man_fam, seed_rule="dev seed = DEV_SEED0 + family_index*100000 + k, first passing+exportable",
               reserved=dict(TEST=dict(seed_range=list(TEST_SEED_RANGE), note="ID-test/UNUSUAL draws; NEVER generated "
                                       "or inspected during development; generate only at confirmation (W7)"),
                             UNSEEN=dict(seed_range=list(UNSEEN_SEED_RANGE), families=list(grammar.UNSEEN))),
               excluded_flags=["mixed_thr_fin", "steerable", "no_planar_actuator"],
               controller_class_note="Vehicle.name is the control.omega_for class (rov|cat|torpedo); card id in notes",
               secs=time.time() - t0, hashes=[r["meta"]["card"] for r in recs])
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    return man


def load_dev(out):
    out = pathlib.Path(out)
    items = []
    with gzip.open(out / "vehicles.jsonl.gz", "rt") as f:
        for line in f:
            z = json.loads(line)
            items.append(dict(vehicle=_de(z["truth"]), prior_vehicle=_de(z["prior"]), meta=z["meta"], flags=z["flags"]))
    return items


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/.cache/marine-runs/2026-12/hydroid/dev300"))
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    print(json.dumps({k: v for k, v in write_dev(a.out, a.n).items() if k != "hashes"}, indent=1))
