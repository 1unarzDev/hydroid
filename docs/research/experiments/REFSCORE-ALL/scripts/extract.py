"""REFSCORE-ALL: gather the stored per-checkpoint regrets of every set into raw/stored_runs.json
   {set: {arm: {seed: [[t, lqr_clipped, [r_task...] signed per task], ...]}}}
and the CORE-TTR stored phis into raw/coreeval_cells.json (cluster/local re-evaluation cells)."""
import csv
import glob
import json
import os
from collections import defaultdict

EXP = os.path.expanduser("~/hydroid/docs/experiments")
OUT = f"{EXP}/REFSCORE-ALL/raw"
CL = os.path.expanduser("~/.cache/marine-runs/2026-12/hydroid/cluster")


def from_csv(path, tasks):
    d = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(path)):
        if tasks == ("step",):
            rk = [float(r["lqr_signed"])]           # single task: signed regret of the task (exact)
        else:
            rk = [float(r[f"lqr@{k}"]) for k in tasks]
        d[r["arm"]][int(r["seed"])].append([float(r["t"]), float(r["lqr"]), rk])
    return d


def from_revwaves(rev, tasks):
    d = defaultdict(lambda: defaultdict(list))
    seen = set()
    for f in sorted(glob.glob(f"{CL}/hydroid-revwaves-a-1/results/*/artifacts/arm_*.json")):
        x = json.load(open(f))
        if x.get("card_sanitize", "prior") != "prior":
            continue
        seeds = range(500, 520) if rev == "R1a" else range(440, 460)
        if x["seed"] not in seeds:
            continue
        key = (x["arm"], x["seed"])
        assert key not in seen, key
        seen.add(key)
        for r in x["regret"]:
            rk = [float(r["lqr_signed"])] if tasks == ("step",) else [float(r[f"lqr@{k}"]) for k in tasks]
            d[x["arm"]][x["seed"]].append([float(r["t"]), float(r["lqr"]), rk])
    return d


def core_cells():
    """Merge chunked design_protocol_ls files per seed: per estimator {k: (t, phi, stored lqr)}."""
    per = defaultdict(lambda: defaultdict(dict))
    for f in sorted(glob.glob(f"{CL}/hydroid-corettr-4/results/*/artifacts/design_protocol_ls_s6*_c*.json")):
        x = json.load(open(f))
        s = x["seed"]
        for e, rows in x["regret"].items():
            for r in rows:
                k = int(r["k"])
                phi = x["phis"][e][k]
                per[s][e][k] = (float(r["t"]), phi, float(r["lqr"]), float(r["lqr_signed"]))
    cells, stored = [], {}
    for s in sorted(per):
        cells.append(dict(mode="coreeval", seed=s, phis={e: [[k, v[0], v[1]] for k, v in sorted(per[s][e].items())]
                                                        for e in sorted(per[s])}))
        stored[s] = {e: [[k, v[0], v[2], v[3]] for k, v in sorted(per[s][e].items())] for e in sorted(per[s])}
    return cells, stored


def main():
    os.makedirs(OUT, exist_ok=True)
    F = ("step", "eight")
    S = {"F1b_0-19": from_csv(f"{EXP}/Q2-F1B/results_regret.csv", F),
         "F1b_200-219": from_csv(f"{EXP}/Q2-F1B/c2b/results_regret.csv", F),
         "R1a_500-519": from_revwaves("R1a", F),
         "T3_400-419": from_csv(f"{EXP}/P3-T3/exploratory/results_regret.csv", ("step",)),
         "T3_440-459": from_revwaves("R1b", ("step",))}
    for s in S.values():
        for a in s:
            for sd in s[a]:
                s[a][sd].sort(key=lambda x: x[0])
    json.dump(S, open(f"{OUT}/stored_runs.json", "w"))
    cells, stored = core_cells()
    json.dump(cells, open(f"{OUT}/coreeval_cells.json", "w"))
    json.dump(stored, open(f"{OUT}/core_stored.json", "w"))
    for n, s in S.items():
        print(n, {a: (len(v), min(v), max(v), sum(len(x) for x in v.values())) for a, v in s.items()})
    print("core seeds", len(cells), {e: sum(len(c["phis"].get(e, [])) for c in cells) for e in ("ls", "ee", "oe")})


if __name__ == "__main__":
    main()
