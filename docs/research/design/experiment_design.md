# design/experiment_design.md: how claims are tested

## 1. Unit of evaluation
An **episode** = (vehicle v, arena A, truth tier, disturbance seed, sensor-degradation seed, data pathway, method,
budget T_max). Each method gets the same executor, water time, safety threshold δ_s and compute caps. A method's
compute time is reported separately: it must run in real time on a laptop, or its overhead is stated.

**Primary outcome:** time-to-readiness (TTR) at ε, with the full readiness-vs-time curve.

**Secondary outcomes:**
- control regret per task;
- multi-step NRMSE on held-out manoeuvres (in-arena and open-water);
- error in the *identifiable combinations* (never raw non-identifiable parameters);
- calibration: coverage of 50/90 % intervals over whole manoeuvres, NLL, CRPS;
- boundary violations and minimum standoff;
- energy;
- stopping error rates;
- correctness of the infeasibility verdict;
- compute seconds.

**Control suite 𝒯:**
- station keeping under current;
- heading and depth (or heading and speed) steps;
- a figure-eight in the arena;
- an open-water line follow at deployment speed.

Controllers are synthesised automatically by three fixed recipes: nonlinear MPC (acados or a JAX-based solver),
LQR at operating points, and PID with model feedforward. The recipes are fixed before any method comparison.

## 2. Splits (generalization at three distances plus named vehicles)
| Split | Contents | Used for |
|---|---|---|
| DEV | generated vehicles of the four core families, with standard perturbations | all development, tuning, HPO |
| ID-test | fresh draws from the same grammar | in-family interpolation |
| UNUSUAL | extreme parameters within families: L/D tails, heavy asymmetry, redundant/failed thrusters, steerable layouts, heavy payloads, degraded sensors | robustness inside the families |
| UNSEEN-FAM | the held-out families of sim_architecture §2 (spherical, wing, SWATH, work-class skid, …) and leave-one-family-out rotations | out-of-family |
| NAMED | BlueROV2/Heavy, REMUS-100, Otter, CyberShip II, Epsilon, owner catamaran (encoded via grammar; T2/T4 truth where available) | recognisable configurations, external validity |

- Test vehicles are generated with seeds disjoint from DEV and are not inspected during development.
- Each confirmation wave uses fresh vehicles (COMMON.md §5 guard 2).

**Arenas:** a grid over size classes:
- small pool 8×4×2 m;
- university pool 25×12×2–4 m;
- the Epsilon pool, 18×12×4 m;
- the boat basin, 40×25×1.8 m;
- an open-water reference.

Shapes are rectangular, L-shaped, or with obstacles. Disturbance levels are calm, moderate and adverse, with
confined-water effects always on in T1.

## 3. Methods compared
**Design (autonomous pathway).** Every arm is tuned on DEV at equal water time and safety.
- Expert hand protocol (Avila-2013-style pool tests, free decays, steps, zig-zags).
- Morelli orthogonal phase-optimised multisines (SIDPAC-style), with safety margins.
- Panetsos-style condition-number Bézier trajectories with tank bounds.
- Receding-horizon D-optimal / A-optimal with a worst-case safe set (MPC-X style).
- Ljungberg dictionary selection.
- Safe active GP exploration.
- DAD/iDAD and Step-DAD amortized policies.
- **Ours (C2):** vehicle-informed, control-aimed, adaptive; bounded primitive library with robust margins; with and without the learned prior (C6).

**Estimation (shared by all designs, so design effects are isolated).**
- Unconstrained LS / output error on Fossen.
- LMI-constrained LS (physically consistent), with and without geometric regularisation.
- Prediction-error with multiple shooting.
- Smoother-EM / Kalman-marginalised MCMC (no DVL).
- PySINDy variants (E-SINDy, SINDYc, weak SINDy).
- SUBNET / neural state-space.
- Structured nets (DeLaN / dissipative SymODEN / port-Hamiltonian).
- Physics + GP residual.
- In-context transformer identifier.
- **Ours (C3):** joint qualification + identifiable reparameterisation + calibrated parameter and model-form UQ.

**Log pathway.**
- LS on all log data.
- Bittencourt-style segment selection.
- **Ours:** Fisher-scored segment mining + closed-loop tests + completion recommendations.

**Added after G0 (R18):**
- Karras 2019 online RLS with collision avoidance.
- A written, cited, timed practitioner protocol (bollard pull + free decay + constant-speed runs + LS).
- A correctly specified myopic Bayesian EIG design (for H3).
- A "no model needed" arm: autotuned PID, L1/ADRC adaptive control.
- Sheltraw-style CAD→BEM→CMA-ES.

Every external method reproduces one published number before use (e.g. Panetsos condition numbers, Karras
convergence). Every design baseline is run in both a D-optimal and an H_R-weighted version.

**Fairness accounting (R19).**
- Decision latency is charged as water time: the vehicle holds station while planning, on the simulated clock.
- Resets, wake settling and repositioning are simulated.
- Each arm gets an equal, logged HPO budget on DEV.
- The hybrid manual pathway uses the simulated driver under the same accounting.

**Stopping.**
- Fixed budget (best on DEV).
- Cramér–Rao relative-SD threshold.
- Best fixed protocol length.
- **Ours (C4).**

**Priors.**
- Generic.
- Geometry L0–L2 only.
- CFD-anchored multi-fidelity (L3-corrected).
- Learned conditioned on morphology (C6).

## 4. Ablations (each with a hypothesis)
| Ablation | Tests |
|---|---|
| Remove safety coupling (fixed worst-case / nominal safe set) | H3 |
| D-optimal in place of the control-aimed criterion | K5 magnitude, H3 |
| No data qualification (closed-loop, latency, thrust EIV, bias) | H5, K1, K2 |
| No identifiable reparameterisation | H5 |
| No model-form term (parametric UQ only) | H5, H6 |
| One-step in place of multi-step conformal | K4 |
| No learned prior / physics-only prior / CFD-corrected prior | H7 |
| Learned prior without fallback detector | H8 |
| No confined-water terms in the identifier's candidate structures | H9 |
| Sensor-suite variants: position fixes vs none, DVL vs none, latency/bias levels | RQ3 responsibilities, theory §5 |
| Morphology encoding: graph vs descriptor vector vs allocation-matrix features | C6 |
| L0 prior vs CFD-informed prior covariance (design targets what CFD leaves uncertain); value per CPU-hour of CFD | H11 |
| H_R from the wrong controller architecture; wrench-level vs allocation-aware (null-space, steerable α) excitation | H12 |
| Ignore each nuisance in turn (latency, bias drift, lever arm, misalignment, dropouts) vs the Schur-complement prediction | H13 |
| Fossen + GP residual vs SINDy / symbolic structure on extrapolation tasks | H14 |
| Autonomous vs hybrid (recommendations to the simulated driver, 3 skill levels) vs unguided manual | H15 |
| Scaling: DOF 3→4→6, thrusters 4→10, parameter count, corpus size | H16 |

## 5. Minimum viable experiment and exploratory phase
See `design/mve.md`: Q0 benchmark gate, Q1 readiness dynamic range, Q2 design headroom + vehicle-informed prototype, Q3
bound validity, Q4 per-decision cost; then the exploratory phase up to G3. HydroTruth beyond 3-DOF, HydroGen beyond
v0, the CFD campaign, C6 training, DAD baselines, ROS 2 and C7 all wait until Q0–Q3 report.

**Positive and negative controls run on the simulator, not as studies.** Known principles (K1–K9) are not given
compute as hypotheses. They run as small automated checks (sim_architecture §7) that validate the backends and the
pipeline. Compute goes to the novel algorithms. All contributions are developed in parallel; the MVE gates only large
campaigns.

## 6. Statistics
- Cross-family claims with < 10 families use exact permutation tests over families and report per-family effects.
- T_max is set per arena class in advance, with a sensitivity analysis. Kaplan–Meier median TTR (vehicle as unit) is
  reported alongside the restricted mean.
- Learning and generalization claims are confirmatory only on T2, T3-holdout and T4-coef.
- Vehicle-clustered bootstrap: 95 % CIs on ratios of restricted-mean TTR. Family-clustered for cross-family claims.
- Pre-specified primary contrast per hypothesis. Holm correction across the H-family for confirmatory claims.
- **Power:** MVE variance sets the number of vehicles per cell. The target is a CI half-width of ≤ 15 % on Δ.
  Expected ~100–300 vehicles per split; ×arenas ×seeds yields 10⁴–10⁵ episodes per wave, which is cheap at
  10³ episodes/s.
- Each result is labelled exploratory or confirmatory.

## 7. Waves (queue with a purpose)
Each wave names its hypothesis, the decision it changes, and the cells and seeds needed.
- **W1:** MVE-1 to MVE-4 (local).
- **W2:** generator v1 + BEM on all DEV vehicles (free workers) + a CFD pilot (5 vehicles, measure cost).
- **W3:** CFD anchor campaign (active-learning batches of ~10).
- **W4:** method development sweeps on DEV (T1).
- **W5:** T2 adapters + P3 check.
- **W6:** learned components (GPU).
- **W7:** confirmatory on fresh ID/UNUSUAL/UNSEEN/NAMED (T1–T4).
- **W8:** ROS 2 demo.

## 8. Hypothesis-driven scheduling
- Every experiment in `experiments/registry.yaml` names:
  - its hypotheses;
  - the decision it changes;
  - the fidelity level;
  - its cells;
  - seeds or vehicles from a power estimate (target CI half-width);
  - estimated cost.
- Priority = P(changes plan) × importance ÷ cost, recomputed every iteration. The scheduler launches the top items
  whose dependencies are met.
- Promotion through F0 → F1 → F2 → F3 follows sim_architecture §3b. Nothing runs at a level whose external benchmark
  (§3c) has not passed.
- A wave that cannot name the decision it changes is not launched (goal anchor drift check).
