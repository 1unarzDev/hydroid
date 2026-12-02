# plan.md: adaptive roadmap and current configuration

Every change to this file is paired with a decisions.jsonl entry. The goal is fixed in goal.md; everything here may
change.

## 1. Gates
| Gate | Passes when | Output |
|---|---|---|
| **G0** plan review | A fresh red-team reviewer has read goal/theory/hypotheses/design, and its blockers have written replies | `reviews/G0_*.md` |
| **G1** foundations | Core interfaces exist; marine6 is extended to HydroTruth T1 with invariants passing; HydroGen v0 covers 4 core families; the open literature searches are closed | code + tests; P2 first pass |
| **G2** premises | MVE-1 to MVE-4 report; P0, P1 and P3 (first pass) have verdicts; H-margins are set from ceilings | verdicts; plan re-ranked |
| **G3** methods | C1–C4 implemented; dev sweeps on DEV (T1); CFD pilot shows cost per anchor; T2 adapters pass reference checks | dev results (exploratory) |
| **G4** pre-confirmation | Learned components (C6) trained; all baselines tuned on DEV; targets and margins written into the analysis scripts; fresh test vehicles generated, never inspected | frozen analysis scripts |
| **G5** confirmation | Confirmatory waves on ID/UNUSUAL/UNSEEN/NAMED × T1–T4 | verdicts → claims.yaml |
| **G6** papers + tool | Fresh-reviewer loop on drafts; ROS 2 demo; release | PDFs, package |

## 2. Workstreams (each names its decision and objective effect)
| WS | Scope | Decision it changes | Contribution |
|---|---|---|---|
| WS-core | typed interfaces, ModelCard export, executors (BatchSim, LogReplay) | — | infrastructure (C8) |
| WS-truth | HydroTruth T1 (confined-water, interaction, voltage, tether, waves, sensor errors); T2 adapters (PythonVehicleSimulator, Stonefish) | what counts as truth | infrastructure; enables no-circularity |
| WS-gen | HydroGen: grammar, physics pipeline L0–L2, filters, perturbations, named vehicles; multi-fidelity correction with RANS anchors (L3) | which vehicles the claims cover | C5 |
| WS-theory | capacity bound (moment SDP), Π scaling, no-DVL identifiability (StructuralIdentifiability.jl / STRIKE-GOLDD), stopping theory | feasibility verdicts; stopping thresholds | C1, C4 |
| WS-design | vehicle-informed, control-aimed adaptive characterization (priors, allocation, actuators, controllability/observability, control architecture); bounded primitive library; human recommendations; baselines | which manoeuvres are run or recommended | C2 |
| WS-est | qualification, physically consistent estimation, reparameterisation, structure selection/discovery, UQ (parametric + conformal model-form) | which data are used, which model is returned | C3 |
| WS-learn | morphology encoding (graph over body/thrusters/sensors), learned prior, amortized design/estimator, fallback detector | the prior each vehicle starts from | C6 |
| WS-eval | control-suite recipes, scorers with unit tests, splits, statistics | — | infrastructure |
| WS-rechar | change detection + targeted re-identification | what to re-test after a change | C7 |
| WS-ros | ROS 2 node + log ingest (MCAP via plantcard `mcap_lite`) | — | C8 |

## 3. Current configuration
- **Repo:** `~/hydroid` (standalone, local only; never pushed).
  - Package `hydroid/` with modules `core`, `gen`, `truth`, `theory`, `design`, `est`, `learn`, `eval`, `adapters`.
  - Docs in `docs/`.
- **Imports, read-only:**
  - `~/crane_ml` `engine/kernels/marine6*`, `plantcard/`;
  - `~/worktrees/platform-sub/Tools/Underwater/{epsilon_model,identifiability,sensor_models}.py` patterns, plus the
    profiles (never edited);
  - `CM/Tools/Characterization/{gate,estimators,excitation,faults}.py` (3-DOF patterns);
  - the cfcap `gen/shard.py` pattern.
- **Environment:** `~/.cache/hydroid-venv`: jax (CUDA), numba, scipy, cvxpy + an SDP solver (Clarabel/SCS/MOSEK if
  licensed), capytaine, pysindy, acados or a JAX MPC. Julia is needed for StructuralIdentifiability.jl.
- **Data and caches:** `~/.cache/marine-runs/2026-12/hydroid/` (vehicle shards, BEM/CFD results, datasets, results
  CSVs).
- **Cluster:** project `hydroid`. The envelope is set (`research study set -p hydroid --budget 30 --by …`) only once
  the first rented campaign (the CFD pilot) has passed locally.
- **Arena classes, families, splits:** design/experiment_design.md §2.
- **Readiness level ε:** set per task suite from DEV ceilings in MVE-1 (a regret relative to the true-model
  controller, e.g. ≤ 10 % cost increase). It is written into the analysis script before G5.

## 4. Stage 1 (all contributions in parallel; owner, 2026-12-01)
Stage 1 is the brief's central question, run on both pathways at once: one framework, informed by the vehicle
description, produces control-ready models with calibrated uncertainty, from autonomous experiments or from manual
driving and logs, across vehicle families, and stops when done.
- Spatial limits are a robust constraint. No contribution is deferred.
- The MVE (design/mve.md) gates **large compute campaigns**, not development. Every workstream starts building
  immediately.

**Parallel tracks from day 1:**
| Track | Stage-1 deliverable | Gate before scaling |
|---|---|---|
| WS-core + WS-est (C3) | shared core: qualification, identifiable reparameterisation, physically consistent estimation, parameter + model-form UQ | DIAG-0 positive controls |
| WS-design (C2) | vehicle-informed adaptive design with primitive library; autonomous + recommendation modes | MVE-Q2 |
| Manual/log pathway (C3, H4, H15) | simulated driver; mission-profile log generator; Fisher-scored mining; completion recommendations; public BlueROV2 logs | MVE-Q5 |
| WS-theory (C1, C4) | capacity bound and nondimensional groups; anytime-valid stopping + bias allowance; no-DVL identifiability | MVE-Q3 |
| WS-gen (C5) | HydroGen v0 → v1 (4 core families + held-out families), independent prior chain, T4-coef set | P2 checks |
| WS-truth | F1 6-DOF on marine6, F2 HydroTruth, F3 Stonefish adapter, CFD validation gate | benchmark gates §3c |
| WS-learn (C6) | morphology encoding + learned prior/amortized design on generator corpus; fallback detector | MVE-2-PRIOR |
| WS-rechar (C7) | change detection + targeted re-identification on payload/failure variants | first pilot with WS-design |
| WS-ros (C8) | core API → ROS 2 node skeleton + MCAP ingest | — |

Order of local runs: INFRA-F1-3DOF → DIAG-0 → MVE Q0 → {Q1, Q3, Q5} → Q2 (+Q4). Then wide Vast waves per track as
each gate passes. A costed budget request follows Q4 and the CFD pilot.

## 5. Papers (owner to decide venues and authorship at G4)
All contributions are pursued concurrently; papers are written as their evidence matures, with none held back
behind another.

Candidate papers:
- **(a) Framework paper:** C2 + C3 + C4 (+ C1, C7): vehicle-informed characterization from autonomous, manual or log data to control-ready models. Targets: RA-L/IROS (Mar 1), IEEE JOE, or T-RO for the full version.
- **(b) Benchmark + learning paper:** C5 + C6. Target: a NeurIPS Datasets & Benchmarks–style venue (~May; date
  unverified).
- **(c) Tool paper:** C8, as a JOSS or workshop paper.

Venue dates must be verified live (COMMON.md §3).

## 6. Compute plan for the +$20 top-up (owner 2026-12-01 ~20:30 CST: "plan more efficiently"; D0042)
Envelope $50 total; $28.65 spent; ~$21 usable. Lessons from the first $30: ~40 % went to T0-like F1 waves, overlapping
campaigns, a stalled cluster billing idle boxes, and thread/memory trips. Rules from now:
1. **One wave at a time per worker; orchestrator approves a written cost estimate before each submit** (cap per wave).
2. **Health canary** before any wave after a stall; `needs.mem_gb` declared; affinity-pinned launcher.
3. **No F1 (T0-like) waves.** Only F1b / T3 / T4 evidence, or theory.
4. **Stall rule:** no completions for 30 min → cancel that campaign's leased jobs; resubmit after a canary.
5. **Burn check every iteration** (`crane-vast budget`); stop any wave exceeding its cap by > 20 %.
6. Local machine for pilots and anything < 10 CPU-min.
| # | Wave | Decision it changes | Cap |
|---|---|---|---|
| 0 | hydroid-health-1 canary | is the cluster usable | $0.05 |
| 1 | Q1-F1B membership on aligned vehicles (hash b8d2f124c9c31274) | which cells are confirmatory | $1.2 |
| 2 | Q2 F1b tune (tunef1b-2) + 1-arena report incl. ceiling_ttr | P1/H3 on gate truth (C2 alive or negative) | $1.9 |
| 3 | CFD lean: SUBOFF validation canary → REMUS, BlueROV2 frame, catamaran (cfd_plan.txt) | realism anchor for P2b/P3; unqualified claims | $9.7 |
| 4 | C4 calibration (if local insufficient) | stopping false-sufficient rate | $1.0 |
| 5 | EST-CORE multi-start coverage (cells_cov3_multistart.json) | covariance for C4/C3 | $0.7 |
| 6 | Conditional: Q2 F1b 2nd arena / DEV vehicles only if wave 2 shows C2 within 1.2× of best | C2 generality | $2.5 |
| — | Reserve (reruns, preemption) | — | $2.5 |
Total planned ≤ $19.5 of ~$21.
**Addendum (owner +$10, envelope $60; D0043).** Usable ≈ $31. Added waves (same rules):
| 7 | MVE-Q5 guided-manual vs autonomous vs unguided (H15) on F1b, est.core, simulated driver | manual pathway claim (C3) | $2.0 |
| 8 | P3 with full identification pipelines on CFD-anchored truth (T3) vs F1b (after wave 3) | whether claims lose the realism qualifier | $3.0 |
| 9 | MuJoCo ellipsoid-fluid T2b adapter + P3 pilot (local first) | second independent structure | $1.5 |
| — | Extra reserve | — | $2.0 |
Planned total ≤ $28 of ≈ $31.
**Addendum 2 (D0044, after paper-a skeleton).** The skeleton's top weakness: the centre contribution (C3) has no
time-to-control-ready result. Added wave 10 (cap $1.5, from reserve): **CORE-TTR** — same designs (multisine,
protocol_ls, C2) with estimators naive LS vs qualified EE vs OE (design segments simulated with pose/heading so OE
applies), true regret on the F1b suite, TTR at ε ∈ {0.05, 0.1, 0.2}; plus the log pathway (mined log + completion
manoeuvre) TTR. This is the direct objective-level test of C3.
