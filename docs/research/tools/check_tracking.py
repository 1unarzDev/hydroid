#!/usr/bin/env python3
"""Consistency check for the hydroid tracking system (docs/README.md "Invariants").
Usage: python3 -I docs/tools/check_tracking.py [docs_dir]   (exit 1 on any failure)"""
import json, re, sys
from pathlib import Path
try:
    import yaml
except ImportError:
    yaml = None

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
REQUIRED = ["goal.md", "state.md", "plan.md", "theory.md", "hypotheses.md", "decisions.jsonl", "claims.yaml",
            "README.md", "design/experiment_design.md", "design/sim_architecture.md", "design/mve.md", "knowledge/literature.md",
            "knowledge/findings.md", "experiments/registry.yaml", "reviews/README.md"]
DEC_KEYS = {"id", "ts", "by", "type", "decision", "reason", "affects"}
PROV_KEYS = {"git_sha", "truth_tier", "vehicle_set_hash", "seeds", "cost_usd"}
errors = []
err = errors.append

for f in REQUIRED:
    if not (ROOT / f).exists():
        err(f"missing {f}")
if errors:
    print("\n".join("FAIL " + e for e in errors)); sys.exit(1)

if "GOAL ANCHOR" not in (ROOT / "goal.md").read_text():
    err("goal.md lacks the GOAL ANCHOR")

state = (ROOT / "state.md").read_text().splitlines()
if len(state) > 120:
    err(f"state.md has {len(state)} lines (> 120)")
if not any("Last updated" in s for s in state):
    err("state.md lacks 'Last updated'")

prev = 0
for n, ln in enumerate((ROOT / "decisions.jsonl").read_text().splitlines(), 1):
    if not ln.strip():
        continue
    try:
        d = json.loads(ln)
    except json.JSONDecodeError as e:
        err(f"decisions.jsonl:{n} invalid JSON ({e})"); continue
    if DEC_KEYS - d.keys():
        err(f"decisions.jsonl:{n} missing {sorted(DEC_KEYS - d.keys())}")
    m = re.fullmatch(r"D(\d{4})", str(d.get("id", "")))
    if not m or int(m.group(1)) <= prev:
        err(f"decisions.jsonl:{n} id {d.get('id')} malformed or not increasing")
    else:
        prev = int(m.group(1))

hyp = (ROOT / "hypotheses.md").read_text()
known = set(re.findall(r"^\| ([PHK]\d+[a-z]?) \|", hyp, re.M))

if yaml is None:
    print("WARN PyYAML missing; YAML checks skipped")
else:
    claims = (yaml.safe_load((ROOT / "claims.yaml").read_text()) or {}).get("claims", {})
    for cid, c in claims.items():
        for h in c.get("requires", []):
            if h not in known:
                err(f"claims.yaml {cid}: unknown hypothesis {h}")
        if c.get("status") == "supported":
            ok = False
            for ev in c.get("evidence", []):
                p = ROOT / str(ev.get("verdict", ""))
                if p.is_file() and json.loads(p.read_text()).get("valid") is True:
                    ok = True
            if not ok:
                err(f"claims.yaml {cid}: supported without a valid verdict")
    reg = (yaml.safe_load((ROOT / "experiments/registry.yaml").read_text()) or {}).get("experiments", [])
    for e in reg:
        for h in e.get("hypotheses", []):
            if h not in known:
                err(f"registry {e.get('id')}: unknown hypothesis {h}")

for v in list((ROOT / "experiments").glob("*/verdict.json")) + list((ROOT / "experiments").glob("*/*/verdict.json")):
    if not (v.parent / "diagnostics.json").is_file():
        err(f"{v.parent.name}: verdict without diagnostics.json")
    p = v.parent / "provenance.json"
    if not p.is_file():
        err(f"{v.parent.name}: verdict without provenance.json")
    elif PROV_KEYS - json.loads(p.read_text()).keys():
        err(f"{v.parent.name}: provenance missing {sorted(PROV_KEYS - json.loads(p.read_text()).keys())}")

if errors:
    print("\n".join("FAIL " + e for e in errors)); sys.exit(1)
print(f"OK tracking consistent ({len(known)} P/H/K ids, {prev} decisions)")
