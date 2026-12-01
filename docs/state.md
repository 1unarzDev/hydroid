# state.md: compact working state (≤ 120 lines; update every iteration)

**Last updated:** 2026-12-01 16:05 CST, loop iteration 6 (orchestrator).
**Phase:** loop started (D0016). G0 passed with fixes; G1 foundations + MVE in progress. All tracks build in parallel (D0015); local runs: INFRA-F1-3DOF → DIAG-0 → Q0 → {Q1,Q3,Q5} → Q2.
**Budget:** $30 additional rented compute; free workers first. Compute never limits scope (D0002). Machine RAM is tight (other study's jobs): MemAvailable > 2 GB gate per run. Envelope not set
yet; set it with `research study set -p hydroid` at the first rented campaign (CFD pilot).

## Environment
- Repo: `~/hydroid` (local git, never pushed); harness under test by worker "harness".
- Env: `~/.cache/hydroid-venv` (py3.12, jax 0.12.1 CUDA, numba, scipy, cvxpy+clarabel). Run with `PYTHONPATH=~/hydroid`, `JAX_PLATFORMS=cpu` for small jobs, `nice -n 15`.
- Reuse (read-only):
  - `~/crane_ml/engine/kernels/marine6*.py` (batched 6-DOF Fossen, numba/JAX);
  - `~/crane_ml/plantcard/`;
  - `~/worktrees/platform-sub/Tools/Underwater/{epsilon_model,identifiability,sensor_models}.py`;
  - `~/crane_ml/Tools/Characterization/` (3-DOF gate/estimators/excitation/faults);
  - `~/cfcap/cfcap/gen/shard.py`.
- Named-vehicle profiles:
  - `platform-sub/Tools/Underwater/profiles/{epsilon_v1,bluerov2_heavy*}.json`;
  - boat fit at `~/.cache/boat-runs/2026-11/double_loop/fit/fit_cal.json`.
- Outputs go to `~/.cache/marine-runs/2026-12/hydroid/`.

## Premises and hypotheses (one line each)
| ID | Status |
|---|---|
| P4 | proposed: readiness dynamic range (MVE-Q1) |
| P1 | draft: design headroom ≥ 1.3× (MVE-Q2) |
| P0 | sanity only |
| P2 | NOT met ×3 (GEN-V0/V0b/L2); re-scoped to measured coefficients (D0022) |
| P2b | new: generator damping deficit must not change rankings/verdicts (stress layer) |
| P3 | draft: T1 ranks agree with Stonefish/CFD-field truth |
| H1 | split (D0023): 1-DOF predictive part FAILED → certificate only; Π rule predicts in 1-DOF |
| H1a | 1-DOF valid + tight (median gap 1.51), not rounding-certified; 3-DOF loose |
| H1b | untested: coupled multi-DOF prediction (C1-SPARSE) |
| H2 | draft: ≤ k groups explain multi-DOF precision |
| H3 | pilot NOT met (D0024): C2 ties cat, loses ROV (model-form bias), torpedo-basin ≈ prior; R2 running |
| H4 | draft: log mining + completion (MVE-Q5) |
| H5 | draft: parameter vs model-form attribution |
| H6 | draft: anytime-valid stopping on UNSEEN/T2/T4 |
| H7 | draft: learned-prior gain tracks C1 deficit (MVE-2-PRIOR) |
| H8 | draft: fallback on unseen families (two margins) |
| H9 | draft: structure-adequacy test |
| H10 | draft: targeted recharacterization |
| H11 | draft: CFD-informed design value per CPU-h |
| H12 | draft: control-architecture/allocation-aware design |
| H13 | draft: sensor-responsibility prediction |
| H14 | draft: symbolic discovery for control |
| H15 | draft: guided manual vs autonomous vs unguided (MVE-Q5) |
| H16 | draft: scalability |

## Active work
Workers (roster docs/agents.md; reports saved by orchestrator to experiments/<ID>/REPORT.md):
- harness → MVE-Q1 (P4): equal-budget recipe tuning (oracle-tuned hyperparameters frozen; nomodel equal budget), MPC
  convergence fix, regret table, proposes ε/tasks (orchestrator freezes frozen_tasks.json).
- theory-c1: C1-SPARSE (sparsity hierarchy → order ≥ 3 3-DOF, actuator lag, interval dual certificate, H1b
  underactuated test; may request high-RAM box with costed plan).
- hydrogen: GEN-V1 (truth-only damping-shift stress layer for P2b; ≥2 UNSEEN families; planar export + DEV300 corpus
  with reserved TEST seeds for MVE-2-PRIOR).
- EST-MINE (t4-data worker): mission-profile log simulator with T4-measured defects, Fisher-scored mining,
  closed-loop bias of missed detections, completion-target interface, D2 cross-bag prediction.
- design-c2: Q2-R2 (bias term ½bᵀH_Rb via structure ensemble, PRIOR-chain priors, equal logged tuning, regret ceiling).
Done: Q2-BUILD (D0024: infra ok; C2 not yet better; Q4 cost 0.07 s/decision); MVE-Q3 (D0023: valid; kill-branch in 1-DOF → certificate + Π predictor); GEN-L2 (D0022: BEM infra; P2 0/3 → re-scoped to measured coefficients + new P2b robustness test);
EST-QUAL (D0021: scale-free ratios default; qualification 2–4× lower error; installed thrust ≈ 0.5 bench);
GEN-V0b (D0020: perturbed truth = F1 default; P2 1/3 independent, NOT met); LIT-CLOSE (D0017); GEN-V0 (infra ok, P2 FAILED 1st pass); T4-DATA (D0018); INFRA-F1-3DOF, MVE-Q0 PASS,
DIAG-0 (K9 FAIL → gates UQ claims) (D0019).
Next: freeze Q1 → MVE-Q2 formal; K9-TRUTH (F2 HydroTruth: unmodelled effects so truth ≠ identifier class);
H4 log generator from T4 stats → MVE-Q5; MVE-3-LOGS on D2 once EST-QUAL lands.

## Blockers / owner decisions pending
- Owner question (non-blocking): catamaran draft/section shape, and was identified sway added mass a22 = 15.09
  prior-dominated (prior 15.0)? Until answered, the catamaran is not a T4 anchor.
- Decided (D0011–D0013): sim + published data only (no own corpus); no LLM component; proceed to MVEs.
- Venues and authorship: deferred to G4.
- Expect a costed budget raise (~$100–150 total) after the CFD pilot and MVE-1r measure costs.

## Last 3 iterations
1. 2026-12-01 15:32 iter 4: EST-QUAL (D0021) and GEN-L2 (D0022, P2 re-scope + P2b) recorded; EST-MINE, GEN-V1 launched.
2. 2026-12-01 15:50 iter 5: MVE-Q3 recorded (D0023, H1 split, kill branch in 1-DOF); C1-SPARSE launched.
3. 2026-12-01 16:05 iter 6: Q2-BUILD recorded (D0024, C2 pilot mixed/negative); Q2-R2 launched; Q1 M* → rich class.
- Note: decisions D0019–D0022 ts fields are estimated (~1 h late); true times 14:50–15:32 CST.
