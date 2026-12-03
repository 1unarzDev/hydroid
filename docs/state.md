# state.md: compact working state (≤ 120 lines; update every iteration)

**Last updated:** 2026-12-02 ~17:10 CST, loop iteration 36 (orchestrator).
**Phase:** OWNER PRIORITIES (D0075, reviews/OWNER_PRIORITIES_2026-12-02.md) items 1-6 running in parallel; then paper v7 +
independent review. Stopped: new adaptive designs, budget extensions. Deferred: cat/torpedo/GEN-X, validation-driven selection.
**Budget:** crane envelope $85 (owner D0081 +$25; set in research study + crane-vast until 12-06 23:00Z); ~$47 spent.
**Running:** OE-ABL, MPC-WAVE; GEN-X: GENX-G0 (rule v2, cap $2.5), GENX-CFD torpedo rerun ($0.5); SOL-VGR, SOL-CLID. Done today: GENX-TRUTH D0085, GENX-TASKS D0086, GENX-CFD D0087.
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

## Active work (owner priorities D0075)
- DONE: T3-LS D0073 (LS/EE on T3 not ready), REAL-LOG D0076 (partial transfer), F1B-ADMIT D0077 (K9b pass; eight
  admitted nominal only), R1C-FIN + T3-FLOOR-CONF D0078 (aug not ready; validation ~oracle but picks aug 7/20;
  identifier+P beats M* CONFIRMED step/LQR -0.262, NOT MPC +5.97), CTRL-EST D0079 (no control-oriented gain;
  letter-verdict = early-stop artefact; LS regret 0.135@620s -> 0.187@885s).
- RUNNING: #3 REFSCORE-ALL, #5 OE-ABL, #6 MPC-WAVE (timing pilot -> sized design, cap $3).
- paper-v7 worker started on papers/framework_v3 with \pending{REFSCORE-ALL|OE-ABL|MPC-WAVE}.
- D0082/D0083 RESOLVED: CFD double-body bug affects only cat anchors (2x); T3 ROV clean. Paper: cat lift 5.8-6.4x -> ~2.9-3.2x.
- Next: fill slots -> fresh independent review -> fix -> report to owner.
- GEN-X ACTIVE (D0081, heavy focus, wide boxes): groundwork workers genx-truth, genx-tasks, genx-cfd -> G0 gate -> G1-G3 -> G5 held-out.
- Deferred: drift follow-up D, validation-driven experiment selection.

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
