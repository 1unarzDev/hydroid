# state.md: compact working state (≤ 120 lines; update every iteration)

**Last updated:** 2026-12-02 00:20 CST, loop iteration 26 (orchestrator).
**Phase:** G1/G2 exploratory phase; F1b is the gate truth (D0034). Paper centre shifting to C3 + C1 + C4 (D0041).
**Budget:** crane envelope $60 (owner D0042 +$20, D0043 +$10); $29.84 spent; wave plan + rules in plan.md §6.
**Cluster:** RECOVERED ~05:09Z (completions resumed). Running: hydroid-q1f1b-eval-1 (44 leased), hydroid-cfdveh-1 (51 queued).
Completed experiments: experiments/INDEX.md. Decisions: decisions.jsonl (D0043 latest). Claims: claims.yaml.

## Environment
- Repo `~/hydroid` (local git, never pushed). Venv `~/.cache/hydroid-venv` (py3.12); `PYTHONPATH=~/hydroid`,
  `JAX_PLATFORMS=cpu`, `nice -n 15`, ≤ 2 local procs, MemAvailable > 2 GB (machine shared; often ~1.7–2 GB free).
- Truth: `hydroid.truth.factory("F1b"|"F1", v, **knobs)`; T2 Stonefish adapter `hydroid/adapters/t2_stonefish.py`.
- Estimation core: `hydroid.est.core.estimate`; design adapter `hydroid.est.design_adapter.patched_design()`.
- Cluster launcher: `hydroid/cluster/RECIPE.txt` (project crane; declare needs.mem_gb in jobs.json; health canary
  first after stalls; orchestrator approves each wave's cost).
- Outputs `~/.cache/marine-runs/2026-12/hydroid/`. Reuse read-only: crane_ml marine6, plantcard, platform-sub profiles.

## Premises and hypotheses
| ID | Status |
|---|---|
| P4 | cat {station,step,eight}, torpedo {speed}; ROV none (MPC on prior ready) (D0033); re-evaluate on F1b |
| P1 | NOT met under regret ceiling (D0041; ceiling not TTR-optimal) → F1b re-run with ceiling_ttr staged |
| P2 | NOT met on independent measured vehicles (D0022) |
| P2b | FAILED (D0033): damping realism changes verdicts/rankings |
| P3 | FAILED on Stonefish pilot (D0038); CFD-anchored truth = pre-registered realism anchor |
| H1a | SUPPORTED 1-DOF: formally certified, lag-aware (D0040) |
| H1b | NOT supported: 3-DOF bound arena-insensitive at order 3 (D0040) |
| H3 | NOT met on F1 (D0041): fixed multisine beats C2 on ROV TTR |
| H4 | exploratory support: qualification helps; autopilot-only logs insufficient (D0026) |
| H5 | exploratory support (run-to-run spread ≫ CI; K9 on out-of-class tiers) |
| H6 | in progress (C4-STOP) |
| H7 | KILLED (D0031) |
| H8 | partial: downstream disagreement detector AUROC 0.86; fallback = Pcal (D0031) |
| H9 | partial: adequacy test meets bar on cat only (D0032) |
| H12 | not supported (D0041) |
| H15 | untested (wave 7, MVE-Q5) |
| others (H2, H10, H11, H13, H14, H16) | draft |

## Active work (workers: docs/agents.md)
- c4-stop → C4-STOP: stopping rule + verdicts; local calibration on F1b (FIM vs block sandwich vs + bias allowance).
- q1b → Q1-F1B: done under a NON-frozen floor definition (M* vs true-dynamics MPC) → no task qualifies for TTR in any
  family; recomputing with the frozen rule (identifier-class vs M*). Key finding either way: on F1b, cat/torpedo priors
  are nearly ready (prior regret < 3ε); ROV MPC with the best rich-class model is 80–140 % worse than true-dynamics MPC
  (model-form floor). ~16.6 core-h.
- cfd → CFD-LEAN: SUBOFF validation PASSES on medium mesh (drag −4.0 %; drift Y′ −1…−12 %, N′ +1…+10 %; mesh trend
  toward EFD); REMUS medium matrix running locally; vehicle wave (~50 jobs, cap $1.0) GO, gated on cluster health.
- paper-a DONE: papers/framework_v0 (7 pp, compiles; 69 claims traced; \todo: C4, Q2 F1b, CFD, P3-T3, Q5, core-TTR).
- cluster-infra: idle (launcher done; --mem-gb flag still missing).
- Staged for the cluster: Q2 F1b (tunef1b-2 ~$1.0 + 1-arena report incl. ceiling_ttr ~$0.9; design/HANDOFF.txt UPDATE
  2); EST-CORE multi-start coverage (cells_cov3_multistart.json, ~$0.7).

- On Q1-F1B suite_result.json: launch fresh worker for Q2 F1b (design/HANDOFF.txt UPDATE 2; waves tunef1b-2 + report, cap $1.9).

## Next (in order, when the cluster is healthy; plan.md §6)
1. Health canary → 2. Q1-F1B (wave 1) → 3. Q2 F1b (wave 2) → 4. CFD validation + vehicles (wave 3) →
5. CORE-TTR (wave 10, D0044: C3 objective-level test) → C4 calibration if needed → 6. multi-start coverage → 7. MVE-Q5 → 8. P3 on CFD truth → 9. MuJoCo T2b.
Locally meanwhile: C4-STOP; Q1-F1B fallback; CFD coarse/medium; then a paper-(a) outline from claims.yaml.

## Open issues
- Generator: BlueROV2 truth-chain quadratic yaw damping +0.07 (non-physical; clamped in design) → gen fix.
- Launcher lacks --mem-gb; lost_worker trips (#186/#188) likely from over-packing F1b jobs (~2.3 GB).
- rov OE single-start local optimum: EST-OE rov numbers to re-check with multi-start.
- C2 vehicles (GEN-V1 named) ≠ Q1 planar cards: aligned for F1b runs (D0041).

## Blockers / owner items
- Owner question (non-blocking): catamaran draft/sections; was identified a22 = 15.09 prior-dominated (prior 15.0)?
- Venues and authorship deferred to G4.

## Last 3 iterations
1. 2026-12-01 ~20:10–20:30 iter 15–18: spend spike → caps (D0035–36); stall → all jobs cancelled (D0039); EST-CORE
   (D0037), T2-TIER (D0038), C1-SPARSE (D0040), Q2-R2 C2 negative (D0041) recorded; C4-STOP launched.
2. 2026-12-01 20:30–20:45 iter 19: owner +$20 then +$10 (D0042–43); efficient wave plan plan.md §6; CFD-LEAN
   launched; health canary submitted.
3. 2026-12-01 21:05–21:40 iter 20–21: cluster down cluster-wide; health-1 cancelled; state.md compacted
   (completed experiments → experiments/INDEX.md).
