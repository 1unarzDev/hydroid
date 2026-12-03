# hydroid: tracking system

Start every session and every loop iteration here: read `goal.md` (GOAL ANCHOR), then `state.md`.

| Path | Function | Update | Who |
|---|---|---|---|
| `goal.md` | Vision, RQs, contributions, utility, standards, success criteria | rarely; owner approval only | owner (agents propose in `reviews/` or state.md blockers) |
| `state.md` | Compact working state, **≤ 120 lines**, with a "Last updated" line | every iteration | orchestrator |
| `plan.md` | Gates, workstreams, current configuration, priorities | when priorities change, with a decisions.jsonl entry | orchestrator |
| `theory.md` | Framework and results with status labels; assumptions register | as theory develops | theory workstream |
| `hypotheses.md` | Premises P*, hypotheses H*, controls K* | edits logged until G4; superseded after | orchestrator |
| `design/` | `mve.md` (MVE + exploratory phase), `experiment_design.md` (units, splits, methods, ablations, MVEs, statistics, waves) and `sim_architecture.md` (interfaces, generator, truth tiers, fidelity ladder F0–F3, external benchmarks, diagnostics, Vast campaigns) | at gates | orchestrator / workstreams |
| `knowledge/` | `literature.md` (synthesis, gaps, do-not-claim, threats), `lit/` (cited reviews), `findings.md` (validated only) | as knowledge grows | any; findings only from verdicts |
| `experiments/` | `registry.yaml` (schedule) and `<ID>/` (config, provenance.json, results, verdict.json) | every experiment | runner |
| `decisions.jsonl` | Append-only decision log | every significant decision | anyone; never edit past lines |
| `claims.yaml` | Claim → evidence map | as evidence develops | orchestrator |
| `reviews/` | Independent criticism and written replies | at gates | fresh reviewers; replies by orchestrator |
| `tools/check_tracking.py` | Consistency checker | every iteration | — |

## Iteration protocol
1. Read the GOAL ANCHOR and state.md. Run `python3 -I docs/tools/check_tracking.py` and fix any failure first.
2. Check running work (`research eta -p hydroid`) and finished runs; read each run's diagnostics.json (any failure ⇒ verdict `invalid`).
3. For each finished experiment:
   - write `experiments/<id>/verdict.json`, which is `invalid` unless the invariants passed;
   - update its state line;
   - link it in claims.yaml;
   - promote it to findings.md if valid.
4. Re-rank `experiments/registry.yaml` by P(changes plan) × importance ÷ cost. Each batch names its hypothesis and the
   decision it changes. Run the canary first.
5. Log decisions in decisions.jsonl. Change plan.md only together with a decision entry.
6. Rewrite state.md: compact, keeping the last 3 iteration notes.

## Invariants (checked by the tool)
- Decisions have id, ts, by, type, decision, reason and affects, with increasing IDs.
- Every P/H/K ID referenced in claims.yaml or registry.yaml exists in hypotheses.md.
- Every experiment directory with a verdict has a provenance.json (git sha, truth tier, vehicle-set hash, seeds,
  cost).
- Supported claims cite at least one verdict with `valid: true`.
- state.md is ≤ 120 lines and has a "Last updated" line.
- goal.md contains the GOAL ANCHOR.

## Orchestration (loop phase, from 2026-12-01)
- One orchestrator (the /loop session) owns `state.md`, `plan.md`, `decisions.jsonl`, `claims.yaml`, `registry.yaml`,
  `findings.md` and git commits. Workers never commit and never edit those files; their report (≤ 60 lines: what was done, numbers,
  failures, proposed verdict, proposed decisions) comes in their final reply (subagents cannot write .md files here);
  the orchestrator saves it as `experiments/<ID>/REPORT.md` and writes verdict.json.
- Workers get: the GOAL ANCHOR (goal.md lines 19–48), a file-ownership list, a deliverable, and a stop condition.
  One owner per module; everything else read-only. Shared-interface changes go through the orchestrator.
- Local machine is shared with other studies: `nice -n 15`, `OMP_NUM_THREADS=4`, `JAX_PLATFORMS=cpu`,
  `XLA_PYTHON_CLIENT_PREALLOCATE=false`, ≤ 1.5 GB RAM per worker; run only if MemAvailable > 2 GB (other studies' jobs must not be disturbed).
- Agent log: `docs/agents.md` (who ran what, when, outcome).
- Never wait on `pgrep -f <pattern>`: the waiter's own command line matches (two incidents, D0058). Wait on a PID
  (`wait $PID` / `while kill -0 $PID`) or use `hydroid.cluster.collect --wait`.


## LOCAL COMPUTE RULE (cluster-ops, 2026-12-02 18:50 CST, hard)
Nothing over ~300 MB RSS or longer than a few minutes runs on the local machine (innovation), DEV pilots included. Use small cluster canary campaigns instead. Local study processes are moved into a memory-capped cgroup and get killed.
