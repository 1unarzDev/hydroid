# state.md: compact working state (≤ 120 lines; update every iteration)

**Last updated:** 2026-12-01 15:05 CST, loop iteration 2 (orchestrator).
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
| P2 | draft: generator realism (CFD-PILOT gate) |
| P3 | draft: T1 ranks agree with Stonefish/CFD-field truth |
| H1 | draft: certified bound beats the Π rule in 0.3–3 (MVE-Q3) |
| H2 | draft: ≤ k groups explain multi-DOF precision |
| H3 | draft: vehicle-informed adaptive characterization beats strongest baselines (MVE-Q2) |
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
- harness: INFRA-F1-3DOF → MVE-Q0 (benchmark gate) → DIAG-0; also verifying REMUS Nrr (-94 vs -9.40). Blocks Q1/Q2/Q5.
- theory-c1: MVE-Q3 (moment-SDP bound, dominance test, Π-rule comparison).
- hydrogen: GEN-V0b (truth-only perturbation layer, independent ASV lift, Nvv sign, named vehicles, P2 rerun).
- t4-data → EST-QUAL: hydroid/est/{qualify,reparam}.py on the VehicleLog schema, synthetic-defect validation, D1/D2.
Done: LIT-CLOSE (D0017); GEN-V0 (D0018: infra valid, P2 FAILED first pass); T4-DATA (D0018: D2 manual = primary
T4 log; 8 qualification requirements; thrust-scale ambiguity visible; run-to-run spread ≫ CI = H5 seed).
Next once harness reports: MVE-Q1 (fix tasks/ε → frozen_tasks.json), C2 prototype + baselines (MVE-Q2), log
pathway (H4 generator from T4 stats, MVE-Q5), MVE-3-LOGS on D2.

## Blockers / owner decisions pending
- Decided (D0011–D0013): sim + published data only (no own corpus); no LLM component; proceed to MVEs.
- Venues and authorship: deferred to G4.
- Expect a costed budget raise (~$100–150 total) after the CFD pilot and MVE-1r measure costs.

## Last 3 iterations
1. 2026-12-01: owner: sim + published data only, LLM work separate, plan MVE/exploration/formal design, reusable
   multi-fidelity backends (F0–F3) with benchmark gates, diagnostics and positive controls as sim checks,
   hypothesis-driven scheduling, Vast waves after pilots. design/mve.md written; sim_architecture §3b/3c/6/7 added.
2. 2026-12-01 13:45 loop iter 1: git init (baseline ab6fe68); orchestration protocol in README; 4 workers launched (D0016). 14:27: session restart killed workers before any output; all 4 resumed from transcripts.
3. 2026-12-01 15:05 loop iter 2: LIT-CLOSE, GEN-V0, T4-DATA done and recorded (D0017, D0018); GEN-V0b and EST-QUAL launched.
