# state.md: compact working state (≤ 120 lines; update every iteration)

**Last updated:** 2026-12-01, by the planning session ("characterization").
**Phase:** planning complete (G0 ready-with-fixes, D0008; MVE/fidelity/diagnostics design D0014). Waiting for the owner's loop prompt. All tracks build in parallel (D0015); local runs: INFRA-F1-3DOF → DIAG-0 → Q0 → {Q1,Q3,Q5} → Q2.
**Budget:** $30 additional rented compute; free workers first. Compute never limits scope (D0002). Envelope not set
yet; set it with `research study set -p hydroid` at the first rented campaign (CFD pilot).

## Environment
- Repo: `~/hydroid`; package `hydroid/` has a drafted, untested 3-DOF harness (planar, fit, tasks, control). Nothing committed.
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
- None running. Execution starts with the owner's loop prompt (BUILD-PARALLEL across all tracks; MVE gates only large campaigns).

## Blockers / owner decisions pending
- Decided (D0011–D0013): sim + published data only (no own corpus); no LLM component; proceed to MVEs.
- Venues and authorship: deferred to G4.
- Expect a costed budget raise (~$100–150 total) after the CFD pilot and MVE-1r measure costs.

## Last 3 iterations
1. 2026-12-01: planning. Four literature strands (lit/LIT_A–D) and an infrastructure survey were run. goal, theory,
   hypotheses, design, plan and the tracking files were written. Main threats: Panetsos 2026, Morgan 2026, FM-UKF
   2025, COPEx/IMBUE.
2. 2026-12-01: G0 red-team review (not-ready, 4 blockers: invalid bound, bias ignored, circular prior/truth, gameable
   readiness). Everything was fixed in the docs (reviews/G0_replies.md). Work reordered to kill tests first. First
   paper targets C1+C2+C4.
3. 2026-12-01: owner: sim + published data only, LLM work separate, plan MVE/exploration/formal design, reusable
   multi-fidelity backends (F0–F3) with benchmark gates, diagnostics and positive controls as sim checks,
   hypothesis-driven scheduling, Vast waves after pilots. design/mve.md written; sim_architecture §3b/3c/6/7 added.
