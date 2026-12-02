# state.md: compact working state (≤ 120 lines; update every iteration)

**Last updated:** 2026-12-01 18:05 CST, loop iteration 12 (orchestrator). Cluster: $2.88 spent, ~520 jobs running.
**Phase:** loop started (D0016). G0 passed with fixes; G1 foundations + MVE in progress. All tracks build in parallel (D0015); local runs: INFRA-F1-3DOF → DIAG-0 → Q0 → {Q1,Q3,Q5} → Q2.
**Budget:** $30 rented compute, owner D0027: burn within ~3 days on many parallel boxes (project **crane**, campaigns
hydroid-*, envelope set, until 2026-12-04T23Z; keep `research study set -p crane --by` IN THE PAST per wave or deadline_trim rents only ~1 box). Compute never limits scope (D0002). Local: ≤ 2–4 procs, MemAvailable > 2 GB.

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
| P4 | Q1: passes as written, fails CI-strict (rov, torpedo); suite by frozen rule on Q1b (D0028) |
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
| H4 | exploratory (EST-MINE): qualification helps; mining = efficiency only; autopilot logs insufficient |
| H5 | draft: parameter vs model-form attribution |
| H6 | draft: anytime-valid stopping on UNSEEN/T2/T4 |
| H7 | seed KILLED (D0031): gain anticorrelates with arena deficit |
| H8 | partial (D0031): downstream disagreement AUROC 0.86; fallback target = Pcal |
| H9 | draft: structure-adequacy test |
| H10 | draft: targeted recharacterization |
| H11 | draft: CFD-informed design value per CPU-h |
| H12 | draft: control-architecture/allocation-aware design |
| H13 | draft: sensor-responsibility prediction |
| H14 | draft: symbolic discovery for control |
| H15 | draft: guided manual vs autonomous vs unguided (MVE-Q5) |
| H16 | draft: scalability |

## GATE (D0029)
No F1 result is headline-eligible until F1b (out-of-class truth) passes K9; all current numbers are T0-like.
Review: reviews/G1_midstudy_review.md + replies (8 actions accepted).

## Active work
Workers (roster docs/agents.md; reports saved by orchestrator to experiments/<ID>/REPORT.md):
- MVE-Q1 DONE (D0028): ε = 0.10 frozen; primary recipes lqr+mpc; suite via CI rule on MVE-Q1b (cluster, ≥ 20 seeds).
- theory-c1 → C1-SPARSE (order ≥ 3 3-DOF via sparsity, lag, interval certificate, H1b underactuated test).
- design-c2b (fresh, from design/HANDOFF.txt) → Q2-R2: ceil-2 (361 jobs) + tune-2 (181) running; report wave next.
  Interim (do not quote): bias term flipped C2 worst→best on ROV pilot; ROV ready by 900 s; torpedo likely envelope verdict.
- MVE-2-PRIOR DONE (D0031): learned helps in-family, hurts out-of-family downstream; Pcal is strong baseline.
- Launcher thread-oversubscription fixed (D0030; affinity pinning, numba workqueue, preflight log); canary-3 9/9;
  tripped batches #176–#183 being resubmitted under new names. cluster launcher VERIFIED (hydroid/cluster/RECIPE.txt; canary-1 ran on a free worker). All workers told to move grids there.
- q1b → MVE-Q1b on cluster (MPC tuning wave, 20-seed eval wave, frozen suite rule, P2b stress on qualifying cells).
- CORE-CARD DONE: ModelCard (scale-free φ, anchors, envelope_check, uncertainty sets, JAX/ROS exports) + ROS 2 pkgs
  built in jazzy container; recommend node waits for a design planner API.
- est-oe → EST-OE. Checkpoint (exploratory, F1/T0-like): same sensors (pose+IMU) OE vs EE φ err rov 0.050 vs 0.26,
  cat 0.033 vs 0.22, torpedo 0.45 vs 0.53; 5-s ms NRMSE 0.07 vs 0.35–0.47. Heading-PID CL detector 0.87–0.95 detect,
  ≤ 0.01 FA; missed-segment bias 0.25 → 0.045. UQ wave uq-4 running (param-only band = definition artefact; model's own
  band 0.93–0.94 even mis/out on F1 → K9-like failure absent until F1b). D2 bands: A→B own 0.77 / ens+conformal 0.97
  (wide); B→A 0.46 / 0.57 = extrapolation beyond B's speed/voltage envelope → envelope_check, not UQ, must catch it.
Done (key results; details in experiments/<ID>/REPORT.md):
- MVE-Q0 PASS; DIAG-0 K9 FAIL (gates UQ claims) (D0019). MVE-Q3: bound valid, 1-DOF kill branch (D0023).
- Q2-BUILD: C2 pilot not better than baselines (ROV model-form bias) (D0024).
- GEN-V0/V0b/L2: P2 not met; re-scoped + P2b (D0022). GEN-V1: DEV300, 3 UNSEEN families, stress layer; TEST/UNSEEN
  seeds reserved (D0025).
- T4-DATA, EST-QUAL (scale-free target; installed thrust ≈ 0.5 bench), EST-MINE (qualification −30–40 % error;
  autopilot-only logs insufficient → completion always; Hausman gate shelved; D2 yaw transfers) (D0018, D0021, D0026).
- LIT-CLOSE (D0017).
Next: freeze Q1 → MVE-Q2 formal + P2b stress cells; MVE-Q5 (guided manual vs autonomous) once Q2-R2 + EST-OE land;
per-vehicle controller bandwidth (class-keyed gains confound); WS-ros skeleton; G1 review.

## Open issues
- One-core gap: hydroid/design uses its own estimator; est core assumes identical thrusters/bench deadband/no prior →
  port prior + EIV + lag profiling + per-thruster gains into hydroid/est (C3 owner) before Q2 formal.
- Generator: BlueROV2 truth chain quadratic yaw damping +0.07 (non-physical; clamped in design) → gen fix.
- Q1 recipe hyperparameter grid too narrow (edge optima ROV lqr R_scale, mpc dist_gain) → widen in Q1b.

## Blockers / owner decisions pending
- Owner question (non-blocking): catamaran draft/section shape, and was identified sway added mass a22 = 15.09
  prior-dominated (prior 15.0)? Until answered, the catamaran is not a T4 anchor.
- Decided (D0011–D0013): sim + published data only (no own corpus); no LLM component; proceed to MVEs.
- Venues and authorship: deferred to G4.
- Expect a costed budget raise (~$100–150 total) after the CFD pilot and MVE-1r measure costs.

## Last 3 iterations
1. 2026-12-01 16:20 iter 7: GEN-V1 (D0025), EST-MINE (D0026) recorded; MVE-2-PRIOR and EST-OE launched.
2. 2026-12-01 16:45 iter 8–9: owner D0027 (burn $30 in 3 days; project crane); MVE-Q1 partial freeze (D0028); cluster canary passed; Q1b + CORE-CARD launched.
3. 2026-12-01 17:25 iter 10–11: CORE-CARD done; independent G1 critique → D0029 (F1b gate, Q1b amended pre-results, H_R from lqr/mpc, C6→TTR); F1B launched.
- Note: decisions D0019–D0022 ts fields are estimated (~1 h late); true times 14:50–15:32 CST.
