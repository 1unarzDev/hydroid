# state.md: compact working state (≤ 120 lines; update every iteration)

**Last updated:** 2026-12-02 15:20 CST, loop iteration 34 (orchestrator). LOOP RESTARTED by owner (D0072).
**Phase:** CONTINUATION per docs/plan_next.md (owner-approved, ~$11 in current envelope). v6 paper in
papers/framework_v3 (sole author Liam Bray, independent; D0072). Order: E,B,A parallel -> D -> C (after $1 Q1 gate) -> v7 + review.
**Budget:** crane envelope $60 (owner D0042 +$20, D0043 +$10); $45.04 spent (after OE-SS); wave plan + rules in plan.md §6.
**Running:** REAL-LOG (E, cap $0.3), CTRL-EST (A, cap $1.5), GENX-G0 (generalization gate, cap $2.5). T3-LS done (D0073).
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

## Active work
- RUNNING: REAL-LOG (E), T3-LS (B), CTRL-EST (A); next D (drift: independent-noise ceiling + MECH-DRIFT 200-219, cap $1.8),
  then GEN-X (D0074; replaces C; G0 running, G1-G5 need owner +$15-20), then paper v7 + independent review.
- v6 evidence: REV-WAVES D0065, REV-LOCAL D0066, MECH-DRIFT D0067, REPRO2 D0069, OE-SS D0070; reviews D0068/D0071.
- Verified, qualified thesis: under model-form error more of the same protocol data plateaus at a non-ready model
  (F1b, 4x budget); the class can be ready with the right data (phi* 0.013); readiness reached at eps 0.1 is usually
  lost (mechanism unresolved); prior-informed constraints necessary for non-clairvoyant arms; on T3 no tested
  estimator/design reached readiness; control-validated selection beats prediction; C2/C2b, stopping rules, OE negative.
- Remaining limitation after plan_next: control-oriented estimator baseline (H_R weighting / validated-cost fit);
  real-vehicle trial; second vehicle family; non-OE fits on T3 to separate model form from estimator.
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
