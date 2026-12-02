"""Collect hydroid-refall-* cluster artifacts into raw/{refs,true,coreeval}_<campaign>.jsonl (one line per artifact)."""
import glob
import json
import os
import sys

CL = os.path.expanduser("~/.cache/marine-runs/2026-12/hydroid/cluster")
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(campaign="hydroid-refall-1"):
    out = {m: [] for m in ("refs", "true", "coreeval")}
    seen = set()
    for f in sorted(glob.glob(f"{CL}/{campaign}/results/*/artifacts/*.json")):
        b = os.path.basename(f)
        m = b.split("_")[0]
        if m not in out or b in seen:
            continue
        seen.add(b)
        out[m].append(json.load(open(f)))
    for m, rows in out.items():
        with open(f"{D}/raw/{m}_{campaign}.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        print(m, len(rows))


if __name__ == "__main__":
    main(*sys.argv[1:])
