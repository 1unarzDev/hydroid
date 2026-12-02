# state.md: compact working state (≤ 120 lines; update every iteration)

**Last updated:** 2026-12-01 20:25 CST, loop iteration 18 (orchestrator). Cluster stalled since 01:27Z; crane $28.00/30 (≈$2 left; Q2 F1b needs ~$1.9; Q1-F1B local fallback).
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
| P4 | Q1b (D0033): cat {station,step,eight}, torpedo {speed}; ROV none (MPC on prior already ready) |
| P1 | NOT met under regret ceiling (D0041; ceiling not TTR-optimal caveat) |
| P0 | sanity only |
| P2 | NOT met ×3 (GEN-V0/V0b/L2); re-scoped to measured coefficients (D0022) |
| P2b | FAILED (D0033): 75 % verdicts unchanged, τ 0.30 → damping realism matters (CFD/T2 priority) |
| P3 | FAILED on Stonefish pilot (D0038; Stonefish structurally crude → stress tier); CFD = realism anchor |
| H1 | split (D0023): 1-DOF predictive part FAILED → certificate only; Π rule predicts in 1-DOF |
| H1a | SUPPORTED 1-DOF (D0040): formally certified (exact SOS), order 4 tightness 0.76–0.88, lag-aware |
| H1b | NOT supported (D0040): 3-DOF bound arena-insensitive at order 3; Π regression wins |
| H2 | draft: ≤ k groups explain multi-DOF precision |
| H3 | NOT met (Q2-R2, D0041, exploratory): fixed multisine beats C2 on ROV TTR (ratio 0.20–0.39); torpedo 0.70 |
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

## GATE (D0029 → D0034)
F1b ACCEPTED as out-of-class default truth (rich-class residual 2.6–9.1 %; K9b trajectory control; iid K9 still
fails = protocol limit, flagged). F1 numbers stay exploratory. Oracle floor > ε/3 for torpedo (prob. ROV) on F1b.
Review: reviews/G1_midstudy_review.md + replies (8 actions accepted).

## Active work
Workers (roster docs/agents.md; reports saved by orchestrator to experiments/<ID>/REPORT.md):
- MVE-Q1/Q1b DONE (D0028, D0033): ε = 0.10; suite cat{station,step,eight}, torpedo{speed}; ROV removed; P2b FAIL.
- C1-SPARSE DONE (D0040): 1-DOF certified + lag-aware; 3-DOF arena-blind; H1b not supported.
- Q2-R2 DONE (D0041): C2 negative on F1 (multisine wins); paper centre → C3 + C1 + C4; C2 qualified/negative
  unless F1b re-run (TTR-optimal ceiling, aligned vehicles) reverses it. F1b staged (HANDOFF.txt UPDATE 2: ceiling_ttr arm, vehicles
  genprior.truth_base hash b8d2f124c9c31274, tunef1b-2 ~$1.0 + report ~$0.9); awaits healthy cluster + Q1-F1B suite.
- MVE-2-PRIOR DONE (D0031): learned helps in-family, hurts out-of-family downstream; Pcal is strong baseline.
- Launcher thread-oversubscription fixed (D0030; affinity pinning, numba workqueue, preflight log); canary-3 9/9;
  tripped batches #176–#183 being resubmitted under new names. cluster launcher VERIFIED (hydroid/cluster/RECIPE.txt; canary-1 ran on a free worker). All workers told to move grids there.
- CORE-CARD DONE: ModelCard (scale-free φ, anchors, envelope_check, uncertainty sets, JAX/ROS exports) + ROS 2 pkgs
  built in jazzy container; recommend node waits for a design planner API.
- EST-OE DONE (D0032): OE no-DVL default (4–7× better than same-sensor EE in sim; modest real); K9 behaves on logsim
  out-of-class tiers (0.58–0.65); OE covariance over-confident (~0.8); CL detector adopted.
- EST-CORE DONE (D0037): one core (est.core + design adapter, identical results); block-sandwich default; rov OE
  local-optimum → multi-start (checked on 1 case only); cov-3 CANCELLED (D0039) → resubmit cells_cov3_multistart.json
  under a new campaign when budget allows, then analyze.py (TAG=multistart) + write_meta.py.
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
- One-core gap CLOSED (D0037): design arms run on est.core via est/design_adapter.patched_design().
- Generator: BlueROV2 truth chain quadratic yaw damping +0.07 (non-physical; clamped in design) → gen fix.
- Q1 recipe hyperparameter grid too narrow (edge optima ROV lqr R_scale, mpc dist_gain) → widen in Q1b.

- Launcher lacks a --mem-gb flag; jobs must declare needs.mem_gb (coordinator admits by host RAM); lost_worker trips
  #186/#188 likely from over-packing (F1b jobs ~2.3 GB).

## Blockers / owner decisions pending
- BUDGET REQUEST (D0038) sent to owner: ~$40 more (CFD lean $10, F1b confirmatory Q2 on DEV300 $15, P3 pipelines +
  MuJoCo T2b $4, C1 high-order $3, Q1/Q5 $4, reserve $4). Crane envelope ~$6 left.
- Owner question (non-blocking): catamaran draft/section shape, and was identified sway added mass a22 = 15.09
  prior-dominated (prior 15.0)? Until answered, the catamaran is not a T4 anchor.
- Decided (D0011–D0013): sim + published data only (no own corpus); no LLM component; proceed to MVEs.
- Venues and authorship: deferred to G4.
- Expect a costed budget raise (~$100–150 total) after the CFD pilot and MVE-1r measure costs.

## Last 3 iterations
1. 2026-12-01 16:45 iter 8–9: owner D0027 (burn $30 in 3 days; project crane); MVE-Q1 partial freeze (D0028); cluster canary passed; Q1b + CORE-CARD launched.
2. 2026-12-01 17:25 iter 10–11: CORE-CARD done; independent G1 critique → D0029 (F1b gate, Q1b amended pre-results, H_R from lqr/mpc, C6→TTR); F1B launched.
3. 2026-12-01 ~19:45 iter 12–14: EST-OE (D0032), MVE-2 (D0031), Q1b (D0033: suite cat/torpedo, ROV out, P2b FAIL), F1B accepted as gate truth (D0034, K9b post hoc); Q1-F1B, EST-CORE, T2-TIER launched; spend paced.
- Note: decisions D0019–D0022 ts fields are estimated (~1 h late); true times 14:50–15:32 CST.
