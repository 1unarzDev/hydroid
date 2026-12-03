# design/sim_architecture.md: core interfaces, generator, truth tiers, compute

## 1. Layers (simulator-agnostic core)
```
            ┌───────────── hydroid.core (pure Python + JAX; no ROS, no simulator imports) ─────────────┐
 VehicleSpec ─► identifiability / capacity (C1) ─► design (C2) ─► [executor] ─► Dataset ─► qualify (C3)
 ArenaSpec  ─┘                                    ▲   recommend ──► human                      │
                                                  └──────── stop / infeasible (C4) ◄── estimate + UQ (C3) ─► ModelCard
            └──────────────────────────────────────────────────────────────────────────────────────────┘
 executors (adapters):  BatchSim (marine6/HydroTruth, numba|JAX) · ExternalSim (PythonVehicleSimulator, Stonefish)
                        · LogReplay (MCAP/rosbag2, CSV) · ROS 2 node (live, later) · Unity T1/T2 (integration demo only)
```
The core sees only five typed objects. All five are versioned JSON-schema dataclasses, and every field carries
provenance `{value, source, fidelity}`, extending `crane.underwater.vehicle_profile/v1` and plantcard.

| Object | Contents |
|---|---|
| **VehicleSpec** | **Rigid body:** mass, CG, inertia, CB, displaced volume.<br>**Geometry:** primitive list and/or mesh reference, used by the hydrodynamic prior.<br>**Actuators:** each with pose, axis, steerable range and rate, thrust curve(V), lag, deadband, saturation, health.<br>**Control surfaces.**<br>**Tether** (optional).<br>**Sensors:** type, pose, rate, noise, bias/drift model, latency, dropout model, calibration prior.<br>**Hydrodynamic prior:** M_A, D₁, D₂ with covariance and fidelity tag.<br>**Family tags:** for evaluation only; the core never reads them. |
| **ArenaSpec** | Region polytope(s), depth and floor, free surface, obstacles, positioning system and coverage, disturbance-process spec (current field, wind, wave spectrum, turbulence), and safety parameters (δ_s, minimum standoff). |
| **Command** | Thruster-level (u_i, α_i) or wrench-level with a declared allocator, plus timestamps. |
| **Observation / Dataset** | Timestamped per-sensor streams, possibly missing. Each segment records its pathway {autonomous, manual, log}, the controller (known or unknown) and executed commands. |
| **ModelCard** | **Model:** structure s, identifiable parameterisation φ = Ψ(ϑ), posterior samples or Gaussian, validity envelope.<br>**Uncertainty and verdicts:** model-form bound (conformal, per horizon), the readiness verdict with ε and δ, the infeasibility report per mode.<br>**Exports:** YAML/JSON, linearisations at operating points, polytopic or tube uncertainty sets, a JAX/CasADi dynamics function, the allocation matrix, a ROS 2 parameter file. |

The ROS 2 adapter (Jazzy, reusing `platform-sub/ros/crane_sub_ros` frame code) wraps the core in a node. It is used
for the usability demo (S7), never inside batch experiments.

## 2. HydroGen: procedural vehicle generator (C5)
**Geometry first.** Coefficients are *derived* from geometry and parts, never sampled independently. This is the
lesson of MarineGym's ±20 % coefficient scaling and Ship-D's implausible hulls (LIT_D).

| Family | Geometry grammar | Actuation grammar |
|---|---|---|
| Torpedo AUV | Myring nose/tail profiles, L/D 4–12, fins (cruciform/X), optional mid-body payload sections | stern prop + fins; or hover-capable (tunnel thrusters) |
| Open-frame ROV | frame box + component primitives (hulls, foam, battery, camera, manipulator) from a parts catalog (`epsilon_model.py` primitives) | 4–10 thrusters: vectored-X, BlueROV-style 6/8, Epsilon-style 6 (pitch unactuated), asymmetric/redundant |
| Monohull ASV | parametric hull family (Wigley-like, Series-60-like, planing-ish boundary excluded); beam/draft/length | twin fixed, azimuth pair, differential + bow thruster |
| Multihull ASV | catamaran/trimaran: demi-hull spacing, hull shape | X layout (owner's boat), twin fixed, azimuth |
| Unusual / hybrid (evaluation only, held-out families) | e.g. spherical hover AUV, flat-fish/wing body, swath, glider-like body with thrusters, asymmetric work-class ROV with skid | any layout passing controllability filter |

**Physics pipeline, per vehicle:**
1. Mass properties come from components. Hydrostatics (B, CB, metacentre) and trim are solved with ballast.
2. Added mass by fidelity level:
   - L0: Lamb/strip theory;
   - L1: slender body or strip with 3-D corrections;
   - L2: Capytaine BEM, zero frequency or low frequency for submerged bodies.
3. Damping:
   - L0: Hoerner drag build-up with shielding;
   - L1: L0 plus cross-flow coupled terms;
   - L3: RANS anchors (OpenFOAM, steady PMM-like runs at angles of attack and yaw, plus rotating frame) for a
     stratified subset. A multi-fidelity correction model (co-kriging GP, or a residual net in geometry descriptors)
     maps L0/L1 to an L3 estimate with uncertainty.
4. Thrusters come from a catalog: T200-class curves with voltage dependence, bilge-pump class, small outboard. Each
   has a hull-interaction loss model and a ventilation model near the surface.
5. Sensors come from a catalog with a placement grammar: IMU grade, pressure, compass, GNSS (ASV), USBL or optical
   tracking (pool), optional DVL.
6. Perturbation layers:
   - manufacturing variance;
   - payload add/remove (mass, CG, drag);
   - thruster failure or derate;
   - fouling;
   - sensor degradation (bias steps, dropout bursts, latency jitter, misalignment).
7. Filters:
   - buildability and trimmability;
   - static stability (BG > 0, metacentric height);
   - controllability rank of B over the intended DOFs;
   - near-duplicate thinning;
   - realism envelope against named vehicles (P2).

Named real vehicles are encoded through the same grammar: BlueROV2 / Heavy, REMUS 100, Otter, CyberShip II, the
Epsilon AUV, and the owner's catamaran. This tests P2 and gives the "recognisable configurations" split.

**Implementation:** Python package `hydroid.gen` writes content-addressed vehicle cards (hash of grammar parameters
plus fidelity) into columnar shards, following the cfcap `gen/shard.py` pattern. A card is cached and never
regenerated, and fidelity upgrades write new fields beside the old ones.

## 3. Truth tiers (no circular validation; revised after G0 R10–R14)
| Tier | What generates the data | Role |
|---|---|---|
| T0 | identifier-class model (marine6 Fossen) | unit tests and sanity only |
| T0-ext | external Fossen-class code: PythonVehicleSimulator (REMUS100, Otter), DAVE/MarineGym | catches implementation bugs; **not** independent (same structure) |
| T1 | **HydroTruth**: coupled nonlinear damping (cross-flow, Munk), confined-water effects by a *different mechanism* from any identifier basis (method of images / Capytaine with wall for added mass; published empirical bank-force fits), thruster–hull and thruster–thruster interaction, advance-ratio thrust, ventilation, voltage sag, tether, current + turbulence, waves, full sensor errors | development; exploratory for learning/generalization claims |
| T2 | **Stonefish** (geometry-based hydrodynamics, different authors, different structure) | independent truth; adapter built early |
| T3 | **CFD force fields**: nonparametric force/moment fields from RANS (CORL-AUV-style) for held-out anchor vehicles never used to train the multi-fidelity correction | independent, non-Fossen structure |
| T4-coef | ≥ 20 published 6-DOF coefficient sets (REMUS, NPS AUV II, Infante, MAYA, Girona 500, SPARUS II, DOLPHIN, BlueROV2 variants, Otter, CyberShip II, KCS/KVLCC2 if available) driving T1/T2 structure as test-only truth | many recognisable vehicles |
| T4-data | published experimental trajectories (BlueROV2 oceansystemslab, Sci. Data 2025, CRB20 logs; SUBOFF captive; SIMMAN if available) | real physics; log pathway and prediction only |

**Chain separation.**
- The identifier's priors (L0/L1) are implemented independently of HydroGen's truth chain: different code and a
  different reference (e.g. DATCOM/Prestero-style for priors vs Hoerner build-up for truth).
- T3 anchors are split once into a correction set and a **test-only** set. The test-only set includes ≥ 30 % unusual
  or held-out-family geometries.
- Perturbation magnitudes are anchored to the published spread (about 2×) and swept as a curve.

**Invariants (unit tests that ship with the code):**
- batched = scalar;
- dissipation ≥ 0 and M positive definite;
- trim equilibrium;
- T0 noise-free recovery;
- T0-ext/T2 adapters reproduce their simulators' reference trajectories;
- the identifier never reads tier or family tags (leak test);
- the safety monitor and design read only the estimated pose;
- the capacity bound dominates ≥ 10⁴ random and optimised trajectories (theory §2).

**Executors also include:**
- a **simulated driver** (joystick primitives, reaction delay 0.2–0.5 s, execution noise, partial compliance with
  recommendations, three skill levels);
- **mission-profile log generators** whose input statistics are fitted to the public BlueROV2 logs (speed, thrust,
  turn-rate distributions, closed-loop fraction).

Sensor catalog addition: a wall-ranging sonar (ping-class), as pool teams use.

**CFD validation gate (before any anchor campaign, R21/R22):**
- SUBOFF bare hull (Roddy 1990), axial and angle-of-attack forces within published CFD scatter, with GCI on 3 meshes;
- one open-frame ROV (BlueROV2) against published CFD or experiment;
- laminar/turbulent sensitivity or a γ–Re_θ transition model at pool Reynolds numbers.

Automated QA covers watertight geometry, the y⁺ range, residual and force convergence, and mass balance. Runs use
on-demand boxes or checkpoint restarts, one case per NUMA domain, with cached meshes. Cost is measured per run and per
coefficient set, failures included, before the costed request. Generator damping is claimed only as a "plausible
joint distribution". Accuracy is claimed only for validated or anchored vehicles. C1–C4 do not depend on CFD.

## 3b. Fidelity ladder (reusable simulation backends) and progressive evaluation
Simulator fidelity levels F0–F3 are orthogonal to the truth-independence tiers (§3) and to the coefficient fidelity
levels L0–L3 (§2). Each level is a maintained, reusable backend behind the same executor interface (§1). Each has a
speed target, an external benchmark it must match (§3c), and invariants (§7).

| Level | Backend | Must capture | Speed target | Main use |
|---|---|---|---|---|
| F0 | analytic / reduced (1-DOF closed forms, linearised models, moment SDPs, exact Fisher by autodiff) | arena geometry, braking distance, actuator limits, Π groups | µs per evaluation | theory, the capacity bound, design screening |
| F1 | batched Fossen class (3-DOF `hydroid.planar` → 6-DOF on crane `marine6`), numba CPU + JAX float32 GPU, differentiable | rigid-body + added-mass Coriolis, linear/quadratic damping, allocation, lag/delay/deadband, constant current, sensor noise/bias/latency/dropout, arena walls as hard boundaries | ≥ 10⁴ episodes/s per box (3-DOF), ≥ 3×10³ (6-DOF) | development sweeps, design optimisation, training data |
| F2 | HydroTruth (F1 plus the effects in §3 T1), still batched | coupled nonlinear damping, confined-water effects (images/BEM), thruster interaction, advance ratio, ventilation, voltage sag, tether, turbulent current spectra, waves, sensor degradation | ≥ 10³ episodes/s per box | main development truth; confirmation for C1–C4 |
| F3 | independent: Stonefish (geometry-based) and CFD force fields; small batch | physics not authored by us | scalar or slow | confirmation; P3 rank agreement |

**What each level must capture is measured, not assumed.**
- An **effect-importance screen** runs once per family at F2 and again after major changes: toggle each effect and
  measure the change in TTR, regret and method ranking.
- An effect moves *down* to F1 when omitting it changes the TTR of any method by more than 10 % *prov.*, or flips a
  ranking.
- An effect moves *up* to F2 only when its effect is below that threshold everywhere.
- The screen's table is kept in `experiments/FID-SCREEN/`.

**Progressive fidelity evaluation (multi-fidelity successive halving):**
1. Candidate methods and hyperparameters are scored at F0/F1 on DEV vehicles.
2. The top fraction is promoted to F2, then the finalists to F3/T4.
3. The rank correlation between adjacent levels is monitored per method class. If Kendall τ(F1, F2) < 0.6 *prov.*,
   that class skips F1 screening.
4. Paired seeds across levels let F1 serve as a control variate that reduces the variance of F2 estimates.

**Optimisation discipline:**
- Profile before scaling (py-spy).
- Vectorise over vehicles, seeds and arenas.
- Content-addressed caching of vehicle cards, BEM/CFD results, Fisher and H_R matrices, and the logs of finished
  episodes. New estimators are re-scored on stored datasets without re-simulating.
- A batched-vs-scalar equivalence test ships with every backend.
- `crane bench`-style throughput numbers are recorded per release in `experiments/BENCH/`.
- A regression in speed beyond 20 % fails the release.

## 3c. External benchmarks the simulator must match (gate before any campaign at that level)
| Level | Benchmark | Tolerance (prov.) |
|---|---|---|
| F0 | analytic surge acceleration/braking distance; exact Fisher vs finite differences | ≤ 0.1 % |
| F1 | crane `marine6_ref` (planar slice and 6-DOF); Fossen PythonVehicleSimulator REMUS100/Otter trajectories with matched coefficients | trajectory RMS ≤ 1 % of excursion |
| F1 | Capytaine added mass vs analytic sphere/spheroid | ≤ 2 % |
| F2 | T200 thrust vs voltage curves (Blue Robotics data) | ≤ 5 % |
| F2 | published wall/bank and surface-proximity force curves (LIT_A §4) | within the published scatter |
| F2 | REMUS turning circle / zig-zag from published trials (Prestero 2001 [verify availability]) | turning diameter ≤ 10 % |
| F2 / T4 | BlueROV2 public trajectories predicted with published parameter sets | prediction error comparable to the published models |
| F3 | Stonefish reference scenarios through our adapter; CFD validation gate (SUBOFF GCI, BlueROV2) | each simulator's own references; published CFD scatter |

A failed benchmark blocks campaigns at that level and is logged as a blocker in state.md.

## 4. Backends and speed
| Backend | Use | Expected speed | Where |
|---|---|---|---|
| marine6 numba (crane `engine/kernels/marine6*`) | T0/T1 batched rollouts, design evaluation | ~10³–10⁴ episodes/s per box (boat T1 benchmark 3.4k/s) | local, free workers, rented CPU |
| JAX float32 (marine6_vec + our extensions) | differentiable rollouts for Fisher information, H_R, trajectory optimisation, training | GPU when batched ≥ 10⁴; float64 is slow (189 eps/s), so use float32 with float64 checks | local 4070 Ti, rented 3090 |
| PythonVehicleSimulator, Stonefish | T2 | scalar; Stonefish headless C++ | CPU pool |
| Capytaine BEM | L2 added mass | ~1–10 CPU-min per geometry (to measure) | local + free workers |
| OpenFOAM RANS | L3 anchors | ~50–500 core-hours per vehicle coefficient set (CORL-AUV ~2 CPU-days; to measure) | rented CPU boxes (`cpu` profile) |

## 5. Compute allocation (value per unit compute; scope never limited by it)
The two kinds of work are kept apart because their economics differ.
- **CPU-heavy, embarrassingly parallel: CFD (L3), BEM (L2), T2 simulators, big evaluation sweeps.**
  - Rented CPU costs about $2.4 per 1,000 core-hours (CLUSTER_GUIDE).
  - The $30 therefore buys about 10⁴ core-hours, enough for roughly 40–150 RANS anchor vehicles depending on the
    measured mesh cost.
  - Anchors are chosen by **active learning** over the generator's design space (maximum posterior variance of the
    multi-fidelity correction, stratified by family), not by grid. Expected value: one RANS case fixes a region of
    the L0→L3 map, so tens of cases calibrate thousands of vehicles.
- **AI compute: training learned priors, amortized design, in-context baselines.**
  - GPU boxes cost $0.13–0.20 per 3090-hour.
  - Training runs only after the MVEs show headroom (P1) and a learned-prior signal (MVE-2).
  - Hyperparameter optimisation is done on development vehicles only.
- **Fast simulation: numba CPU by default** (the GPU path is launch-bound). JAX on GPU is used only where gradients
  are needed (Fisher information, H_R, trajectory optimisation) or once a benchmark shows it wins.
- **Caching:** content-addressed vehicle cards, BEM/CFD results, and per-(vehicle, design) Fisher matrices. Repeated
  evaluation of new estimators on stored datasets costs no simulation.
- **Multi-fidelity evaluation:** screen methods on T0/T1 with few vehicles, promote survivors to many vehicles and
  T2/T3, and run confirmation on fresh vehicles. Successive halving across method variants is used in the same way.
- **Evaluating adaptive methods is the dominant cost (R25):** seconds per decision × ~100 decisions per episode ×
  10⁵ episodes ≈ 3×10⁴ core-h ≈ $70. Per-decision cost is benchmarked in MVE-1, and the wave budget is written from it.
- **First-pass estimate (to refine after pilots):**

| Item | Cost |
|---|---|
| L3 anchors, ~40 vehicles × ~150 core-h | ~$15 |
| GPU training and HPO, ~60 GPU-h | ~$10 |
| Large evaluation sweeps | mostly free workers; ≤ $5 rented |

Expect to request a raise (≈ $100–150 total) once the pilots measure CFD and evaluation cost. It will cover held-out
CFD vehicles and the evaluation waves, so that anchors and cells are not cut to fit $30. The budget is raised with a
costed plan when results justify more anchors or larger corpora (owner, 2026-12-01).

**Local rules:** `nice -n 15`, ≤ 4 threads, ≤ 2 heavy processes. Anything over ~10 CPU-min goes to the cluster. No
rented batch runs without a local canary.

## 6. Scaling to Vast campaigns (after pilots pass)
- **Order:** local pilot → canary on the cluster → a wide campaign with many boxes in parallel. Compute is never the
  scope limit.
  - `research study set -p hydroid --budget <envelope> --by <deadline> --why "<claim>"`. The envelope is the budget,
    with no box cap while it lasts. The deadline sets the fleet share.
- **Jobs:**
  - 5–30 min each: one (method × vehicle chunk × arena × seed block) per job;
  - `needs.tags` `["cloud-ok", "cpu"]` for sims, BEM and Stonefish;
  - `["cloud-ok", "jax"|"torch"]` for differentiable design or training at measured GPU utilisation ≥ 50 %;
  - CFD on `cpu` boxes, on-demand or checkpointed.
- **Inputs:** vehicle shards and frozen task specs via `spec.inputs_rsync`, packed once per wave.
- **Outputs:** columnar result files under `artifacts/` (≤ 95 MB each) plus `metrics.json`, and diagnostics.json per
  job.
- **Waves:** each wave is about 1–2 h of fleet time. It names its hypothesis and the decision it changes, and starts
  with a priority-0 canary in the same campaign. The next wave is queued before the current one drains, and results
  are analysed as they land.
- **Expected waves:**
  - F1/F2 development sweeps: about 2×10⁴ core-h;
  - confirmation across tiers: about 3×10⁴ core-h;
  - CFD anchors: about 10⁴ core-h, after the validation gate;
  - learned components: about 60–150 GPU-h.
  
  The initial $30 covers pilots and the first waves. A costed raise request follows the measurements from MVE Q4 and
  the CFD pilot.

## 7. Automated diagnostics and invariant checks (every run writes diagnostics.json; failure ⇒ verdict `invalid`)
- **Physics:**
  - M is positive definite;
  - νᵀC(ν)ν = 0;
  - the dissipation residual of the energy balance is within tolerance;
  - trim equilibrium;
  - no NaN or divergence (the fraction is reported).
- **Numerics:**
  - batched = scalar on canary seeds;
  - determinism (a seed gives the same result hash);
  - integrator step refinement at ≤ 0.5 % change;
  - MPC/solver residuals and convergence flags.
- **Leakage:**
  - the identifier API exposes no tier, family or truth fields (a test enumerates every accessible field);
  - the safety monitor reads only the estimated pose.
- **Method sanity:**
  - capacity-bound dominance (theory §2);
  - posterior coverage on T0 (well specified) within the nominal level;
  - saturation and boundary-violation accounting;
  - decision latency logged.
- **Positive controls (once per simulator release, small and automated; not studies):**
  - K1 closed-loop LS bias appears;
  - K2 EIV damping bias appears;
  - K3 zig-zag collinearity;
  - K4 one-step conformal under-covers;
  - K6 integration beats differentiation;
  - K8 scale ambiguity without an anchor;
  - K9 FIM under-coverage under misspecification.

  A control that fails means a pipeline bug, and the release is blocked.
- **Negative controls:**
  - shuffled morphology descriptors must erase the learned-prior gain;
  - a placebo arena (open water) must erase the arena-constraint advantage;
  - null-effect injection must keep the structure-adequacy test at nominal false-alarm.
- **Performance telemetry:** episodes/s, GPU %, peak memory against §3b targets.
- **Implementation:** `python -m hydroid.diag --level F1|F2|F3` runs the suite. The canary job of every campaign runs
  it first.
