"""Envelope verdicts (rule.envelope_verdict) for every task of each family in each arena, scored against the
reference written in advance: MVE-Q1 frozen_tasks.json (in_envelope + dropped_in_envelope -> reachable;
extrapolation + envelope_infeasible -> NOT reachable in a pool; tasks absent from both lists are reported unscored).

  python -m hydroid_research.stop.envelope --out docs/experiments/C4-STOP/envelope.json
"""
from __future__ import annotations

import argparse
import json

from . import rule as RU


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--fams", nargs="+", default=["cat", "torpedo", "rov"])
    ap.add_argument("--arenas", nargs="+", default=["pool18x12", "pool25x12", "basin40x25"])
    a = ap.parse_args(argv)
    from ..design import run as R, q1regret as Q
    from .. import tasks as T
    fr = Q.frozen()["families"]
    res = []
    for fam in a.fams:
        f = fr[fam]
        reach = set(f["in_envelope"]) | set(f.get("dropped_in_envelope", []))
        unreach = set(f.get("extrapolation", [])) | set(f.get("envelope_infeasible", []))
        for an in a.arenas:
            cell = R.Cell(fam, an, 0, source="gen")
            tasks = T.tasks_for(cell.card.v)
            v = RU.envelope_verdict(cell.card, cell.lib, tasks)
            for tn, d in v.items():
                ref = True if tn in reach else (False if tn in unreach else None)
                res.append(dict(fam=fam, arena=an, task=tn, verdict_envelope=not d["reachable"], reference_reachable=ref,
                                correct=None if ref is None else (d["reachable"] == ref), **d))
                print(fam, an, tn, "reachable" if d["reachable"] else "ENVELOPE", "ref", ref,
                      f'need {d["need_speed"]:.2f}/{d["need_yaw"]:.2f} have {d["have_speed"]:.2f}/{d["have_yaw"]:.2f}',
                      flush=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
