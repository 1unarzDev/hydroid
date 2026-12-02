# state.md: compact working state (≤ 120 lines; update every iteration)

**Last updated:** 2026-12-02 12:52 CST, loop iteration 32 (orchestrator).
**Phase:** MAJOR REVISION (D0063): R1/R2 done (D0065), R3 done (D0066), R4 done (D0064). Now: MECH-DRIFT
(cluster, cap $0.4) + paper v3 (papers/framework_v3), then independent re-review.
**Budget:** crane envelope $60 (owner D0042 +$20, D0043 +$10); $44.27 spent (after MECH-DRIFT); wave plan + rules in plan.md §6.
**Running:** MECH-DRIFT worker (campaign hydroid-mechdrift-1); paper-v3 worker (framework_v3, slot \pending{MECH-DRIFT}).
Completed experiments: experiments/INDEX.md. Decisions: decisions.jsonl (D0064 latest). Claims: claims.yaml.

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
| P4 | F1b (D0045): only ROV step/eight (LQR) qualify; cat/torpedo priors near-ready (no dynamic range) |
| P1 | QUALIFIED (D0065/66): 1.43× (fresh seeds 1.87×) vs raw-M* ref with prior clamps; 1.05× vs sanitized-M* ref; 1.10× without clamps |
| P2 | NOT met on independent measured vehicles (D0022) |
| P2b | FAILED (D0033): damping realism changes verdicts/rankings |
| P3 | formally NOT met (D0059); exploratory T3: final-regret ranking τ 0.80–1.00 vs F1b, drift + headroom (ε 0.2) reproduce (D0062) |
| H1a | SUPPORTED 1-DOF: formally certified, lag-aware (D0040) |
| H1b | NOT supported: 3-DOF bound arena-insensitive at order 3 (D0040) |
| H3 | KILLED (C2 D0047, C2b D0049 on fresh seeds); C2 reported as negative result with headroom finding |
| H4 | exploratory support: qualification helps; autopilot-only logs insufficient (D0026) |
| H5 | exploratory support (run-to-run spread ≫ CI; K9 on out-of-class tiers) |
| H6 | NOT supported: parameter-UQ (D0050) and validation-based (D0054; reference cost unobservable in pool) |
| H7 | KILLED (D0031) |
| H8 | partial: downstream disagreement detector AUROC 0.86; fallback = Pcal (D0031) |
| H9 | model-form limit SUPPORTED (D0065: 4× budget, protocol_ls flat; u·v excitation no readiness); prediction adequacy NOT met; control-validated selection beats prediction on regret (D0057); readiness data-limited |
| H12 | not supported (D0041) |
| H15 | untested (wave 7, MVE-Q5) |
| others (H2, H10, H11, H13, H14, H16) | draft |

## Active work (workers: docs/agents.md)
- MECH-DRIFT DONE (D0067): pre-reg INCONCLUSIVE; 'prediction keeps improving' wording dropped; drift = empirical
  finding at eps 0.1 with alternatives (clairvoyant selection, plateau fluctuation).
- G3 re-review DONE (docs/reviews/G3_review_v3.md): MAJOR, text-level; 25/27 spot-checks OK. D0068 accepted:
  thesis -> "which data, not how much" (phi* 0.013, ceiling 70% ready on F1b; richer class on T3); disclose Case P
  velocity+IMU sensing; OE claim unequal sensing -> OE-SS rerun or retract; AUDIT post hoc; REPRO scope v2 only.
- RUNNING: OE-SS worker (feasibility, then pre-registered same-sensor OE, campaign hydroid-oess-1, cap $1);
  paper-v4 worker (revising papers/framework_v3 in place per G3; slot \pending{OE-SS}).
- Next: fill OE-SS slot -> final independent check (fresh reviewer, focus on G3 must-items) -> done/qualified.
- API gateway 524 timeouts recur: workers die mid-turn; resume via SendMessage after a short backoff.
- Completed experiments: experiments/INDEX.md.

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
