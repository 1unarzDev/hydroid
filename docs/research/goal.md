# goal.md: hydroid — characterize any marine robot, in the water you have

Written 2026-12-01 at the end of the planning phase (study 11, session "characterization"). This file is the study's
fixed point. It changes only when the owner changes the vision, by an explicit dated amendment at the bottom.
Everything that evolves (methods, architectures, simulators, hypothesis status, numbers, literature) lives in the
tracking files listed in `README.md`. If a methodological redirection conflicts with this file, the redirection is
wrong, or the owner amends this file first.

Origin: the owner's brief of 2026-12-01 (generalizable automated system identification and hydrodynamic
characterization for heterogeneous marine robots), plus the resource notes of the same day. It descends from the
owner's ideas ORIGINAL_IDEAS §9 / #37 ("a major problem that roboboat, modular, and the sub all have is that there is
constrained areas to tune parameters, so an improved characterization system fitting to potentially noisy data …"),
#3 (boat characterization and drift-correction agent verified in simulation across URDF variants) and #5
("keeping things sensor, domain, and robot architecture agnostic is the best design"; "be careful … about where the
source of error is when the data may be of poor quality or a procedure was poorly designed").

---

## GOAL ANCHOR (paste into every agent brief; the orchestrator re-reads it every iteration)
- **Objective:** minimise the water time (and space, energy and risk) a team needs to obtain a **control-ready**
  model of their vehicle, one whose predictions a controller can rely on, with uncertainty that is honest. Being
  "control-ready" is judged on the downstream control actually achieved on the true vehicle. Parameter error by
  itself does not count.
- **The decision variables are the whole characterization process:**
  - which manoeuvres to run, and in what order;
  - how to use the available space and actuator authority;
  - what to ask a human driver to do;
  - which log segments to trust;
  - which model structure to fit;
  - when to stop, or when to declare that this water cannot answer the question.

  No hand-designed protocol is fixed without a ceiling check against an optimised one.
- **Any vehicle, any data:**
  - the same core must handle AUVs, ROVs and ASVs;
  - it must handle fixed, steerable, redundant, asymmetric and failed actuation;
  - the data can come from autonomous experiments, manual driving or existing logs.

  A method that only works for one family or one data pathway is a component, not the result.
- **Every workstream must state:**
  1. which decision in the characterization process it changes;
  2. its effect on time-to-control-ready, calibration or the feasibility verdict, measured on a truth tier that is
     **not** the identifier's own model class, against the strongest tuned baseline;
  3. whether it is an algorithmic contribution, the benchmark/generator, or infrastructure.
- **Drift check:** stop or re-scope any workstream that cannot name its effect on the objective. Simulator realism
  is in scope where it changes what can be identified or what the controller does. Compute is never a reason to
  shrink scope or ambition (owner, 2026-12-01). The question is only value per unit compute.

---

## 1. Scientific vision
Every team that builds or modifies a marine robot has to characterize it: mass and added mass, damping, thrust maps,
actuator lag, sensor offsets. Today that means weeks of hand-designed tests (steps, zig-zags, free decays) in a pool
too small for the vehicle to reach steady state, followed by ad hoc least squares on whatever was logged.
- The standard manoeuvres are known to leave coefficients collinear and unidentifiable.
- Published parameter sets for the same commercial ROV differ by up to about 2×.
- Nobody can say which numbers to trust.
- The process restarts for every new vehicle, every new payload and every damaged thruster.

The study treats characterization as **one decision problem under physical limits**. A small test space bounds how
much can be learned about each dynamic mode. The constraints that keep the vehicle safe, such as stopping distance
before a wall, depend on the very drag and thrust being identified. Without velocity sensing (no DVL), states and
parameters must be estimated together. Operational logs are closed-loop and corrupted by latency, bias and estimated
rather than measured thrust.

The study develops:
1. the **theory** of what a given vehicle, sensor suite and test space can identify, and how fast. This gives
   feasibility bounds that let a tool say "this pool cannot identify heave damping to the precision your controller
   needs" before anyone gets wet;
2. **algorithms**:
   - experiment design that is information-optimal, aware of the safety constraints and aimed at control;
   - one estimation core for autonomous, manual and log data, with data qualification, identifiability analysis,
     model-structure selection and calibrated uncertainty;
   - a stopping rule tied to control readiness;
3. a **physically grounded procedural generator** of vehicles (geometry → hydrodynamics, actuation, sensors) and a
   multi-fidelity benchmark. This makes generalization testable and is what learned components train on;
4. an honest answer to whether **learning across vehicle morphologies** beats per-vehicle optimization, and where;
5. a **usable tool**: a simulator-agnostic core whose output is a model a controller can load, with a ROS 2 adapter.

**Plain-sentence application:** a team with a new or modified underwater or surface robot and a small pool gets, in
an afternoon instead of weeks, a model its controller can use, with honest error bars and a clear statement of what
that pool cannot tell them. If they only have old driving logs, the tool says what those logs already pin down and
which few manoeuvres would finish the job.

---

## 2. The problem, formally (fixed; parameter values in plan.md, derivations in theory.md)
**Vehicle.** v = (body geometry and mass properties, actuators, sensors) with true dynamics
ẋ = f_v(x, u, d; θ_v) + unmodelled effects.
- **Actuators:** the thruster allocation B(α) with possibly steerable angles α, thrust maps, lag, deadband and
  voltage dependence.
- **Sensors:** type, pose, rate, noise, bias, drift, latency, dropouts and calibration error.
- **Disturbance d:** current, wind, waves, turbulence, and confined-water effects near walls, floor and surface.

The truth is always richer than any model class the identifier uses.

**Arena.** A = (admissible region X_A ⊂ ℝ³ with walls, floor and free surface; positioning available in it;
disturbance process; operating limits). Safety requires that the vehicle stays in X_A with probability ≥ 1 − δ_s
under the true dynamics. Because the true dynamics are uncertain, the safe set itself is uncertain.

**Data pathways.**
- (a) Autonomous: the method chooses commands.
- (b) Manual: a human drives, and the method may recommend manoeuvres.
- (c) Logs: fixed data, possibly closed-loop.

Hybrids of (a), (b) and (c) are allowed. All share one estimation core.

**Output.** A model card M̂ containing:
- the model structure;
- a parameter posterior, restricted to the identifiable combinations;
- a model-form discrepancy bound;
- the validity envelope (states and inputs the data supports);
- exports a controller consumes: nominal model, linearizations, uncertainty sets for robust or tube MPC, and the
  allocation matrix.

**Control readiness.** The control tasks 𝒯 come in two kinds:
- **in-envelope tasks**: station keeping, heading/depth steps and trajectory tracking within operating regions the
  arena can reach;
- **extrapolation tasks**: for example, deployment speed in open water.

Controllers K(·) are synthesized automatically from a model by fixed recipes (MPC, LQR/PID + feedforward). Control
regret is R(M̂) = Σ_τ w_τ [J_τ(K(M̂); f_v) − J_τ(K(M*_v); f_v)]⁺. Here M*_v is the oracle-data model: the best
model in a rich class, fitted to unlimited noise-free data from the truth.
- A model is **control-ready at level ε** if its in-envelope regret is ≤ ε.
- Extrapolation readiness is reported separately. It requires either data covering the envelope or a prior with
  stated uncertainty.
- Calibration is a population-level property, reported per cell.
- 𝒯, the weights and ε are fixed after the readiness dynamic-range check (MVE-0) and before any method comparison.

**Objective.** Minimise E[cost to readiness] = E[water time (plus space and energy) until the card is control-ready],
subject to P(boundary violation) ≤ δ_s.
- Decision latency and repositioning count as water time.
- The full readiness-vs-time curve is always reported.

**Verdicts.** A method may also return a **verdict** saying the arena cannot deliver readiness for a stated
direction. There are two kinds:
- an **envelope** verdict: the arena cannot reach the operating region;
- an **information** verdict: the region is reachable, but no admissible experiment gathers enough information.

Verdicts are scored separately from time-to-readiness, against a reference written in advance. They never shorten a
method's time-to-readiness.

---

## 3. Central research questions
- **RQ1 (limits of a test space).** How much can a given arena, actuator set and sensor suite reveal about each
  dynamic mode? Is there a computable *information capacity* of an arena that predicts achievable uncertainty and
  flags infeasible identification in advance? How does it scale with arena size, actuator authority and vehicle
  family?
- **RQ2 (vehicle-informed adaptive characterization).** How should the characterization sequence be generated and
  adapted from what is known about the vehicle before and during testing, so that it reaches a control-ready model
  in the least water time? What is known includes:
  - geometry- and CFD-derived hydrodynamic priors with their uncertainty;
  - the thruster allocation matrix and its null space;
  - steerable actuators and actuator dynamics;
  - controllability and observability under the actual sensor suite;
  - the deployed control architecture.

  The sequence must work for autonomous execution and as recommendations to a human driver, and both must beat
  optimised fixed protocols and standard optimal-design baselines across vehicle families.
  - Space, actuator and disturbance limits are **constraints** the generated sequences respect robustly, using
    margins tolerant of unreliable positioning or fences.
  - Staying inside a region is **not** a research question of this study (owner, 2026-12-01).
- **RQ3 (one core for any data).** Can a single estimation core turn autonomous, manual and log data into physically
  consistent models with calibrated uncertainty, separating parameter uncertainty from model-form uncertainty? It
  must:
  - qualify data automatically (closed-loop feedback, latency, bias and drift, thrust estimated from command, missing
    sensors, no DVL);
  - report what is unidentifiable;
  - recommend the few manoeuvres that complete an existing log.

  Which data-quality responsibilities belong inside the framework and which belong outside it?
- **RQ4 (when to stop).** Can stopping, in both the "sufficient" and the "infeasible" direction, be calibrated to
  control readiness with stated error rates?
- **RQ5 (learning versus optimisation).** Does a component conditioned on morphology and trained on the procedural
  corpus reduce time-to-readiness on unseen vehicles and unseen families, relative to the strongest per-vehicle
  optimisation? The component may be a prior, a design policy or an amortized estimator. Where does it stop helping,
  and can the framework detect that and fall back?
- **RQ6 (model structure).** When does the Fossen-class structure fail (coupled damping, wall effects, thruster
  interaction, tether), can the framework detect the inadequacy from data, and does discovering structure improve
  control?
- **RQ7 (recharacterization).** After a payload change, damage or a thruster failure, can targeted re-identification
  restore readiness in a small fraction of the original effort?

---

## 4. Intended contributions (directions, not commitments; their final form follows the evidence)
| # | Contribution | Kind | Main RQ |
|---|---|---|---|
| C1 | Arena information capacity: a computable bound on what a test space can identify, plus a feasibility predictor | theory + algorithm | RQ1 |
| C2 | Vehicle-informed, control-aimed adaptive characterization: information-optimal sequences generated from the vehicle description (priors and their covariance, allocation, actuator dynamics, controllability/observability, control architecture), re-planned as data arrive; autonomous commands and human-executable recommendations; limits handled as robust constraints | algorithm | RQ2 |
| C3 | Unified estimation core: physically consistent estimation without DVL; data qualification including closed-loop and log-segment mining; identifiable reparameterisation; calibrated parameter and model-form uncertainty | algorithm | RQ3, RQ6 |
| C4 | Stopping and infeasibility rule calibrated to control readiness | algorithm + theory | RQ4 |
| C5 | HydroGen: a physically grounded procedural generator of geometry, hydrodynamics, actuation and sensors, plus a multi-fidelity benchmark with familiar, unusual and unseen-family splits and an independent truth | benchmark | RQ5, all |
| C6 | Learned components conditioned on morphology, and the controlled answer to learning versus optimisation | ML + evidence | RQ5 |
| C7 | Recharacterization after physical change | algorithm | RQ7 |
| C8 | Simulator-agnostic tool producing control-ready models, with a ROS 2 adapter | software | utility |

Novelty is claimed where the literature leaves the gap (knowledge/literature.md §3, "do-not-claim").
- **Not novel on its own:**
  - optimal excitation for underwater vehicles;
  - automated tank sysID with collision avoidance;
  - in-context or learned sysID across systems;
  - physically consistent added mass;
  - SINDy for ships;
  - GPU marine simulation.
- **Candidates for novelty:**
  - the arena-capacity theory;
  - vehicle-informed adaptive characterization that transfers across morphologies;
  - a control-calibrated stopping and infeasibility rule;
  - one core across autonomous, manual and log data with qualification;
  - the geometry-first generator spanning AUV, ROV and ASV;
  - the controlled cross-family learning answer.

The study must make **algorithmic contributions that address physical limits**; integrating existing pieces is not
enough.

---

## 5. Practical utility (what a roboticist gets)
1. A vehicle description (geometry or parts list, thruster poses and types, sensors) plus a description of the arena.
2. Before testing:
   - what is identifiable in that arena;
   - the expected time to readiness;
   - which directions this arena cannot resolve, so they need another arena or a prior.
3. During testing: either autonomous experiments or a live recommendation for the next manoeuvre for a human driver.
   The vehicle is stopped automatically when the model is ready or when continuing is futile.
4. From logs: a qualification report (which segments are usable, which are biased by feedback or latency), a model,
   and the shortest set of manoeuvres that would complete it.
5. Output: a model card any controller can load (YAML/JSON, linearizations, uncertainty sets, a JAX or CasADi
   dynamics function, a ROS 2 parameter file).
6. After a change (payload, damage): a short re-test plan that updates only what changed.

---

## 6. Standards (fixed principles; procedures evolve in design/)
- **No circular validation.** No headline number may come from a truth model in the identifier's own model class.
  Truth tiers, in increasing independence (sim_architecture.md):
  - **T1, HydroTruth:** richer than any identifier class. Exploratory for learning and generalization claims.
  - **T2, Stonefish:** geometry-based, different structure. External Fossen-class code such as
    PythonVehicleSimulator only catches implementation bugs; it counts as "T0-external".
  - **T3, CFD force fields:** held-out anchors that are never used for training or correction.
  - **T4, published data:** experimental data plus ≥ 20 published coefficient sets.

  Further rules:
  - The identifier's priors and the truth's coefficients come from independently implemented chains.
  - Confined-water effects in the truth use a different mechanism from any identifier basis.
  - The identifier never sees which tier or family generated its data.
- **Fair comparisons.** Every arm gets:
  - the same H_R information;
  - the same logged HPO budget;
  - the same accounting of water time, including decision latency and resets.

  External methods must reproduce one published figure before they are used.
- **Strong baselines at equal water time and equal safety.** These must include:
  - expert hand protocols;
  - Morelli multisines;
  - Panetsos-style condition-number trajectories in a tank;
  - receding-horizon D-optimal design;
  - Ljungberg dictionary design;
  - safe active GP exploration;
  - learned design policies (DAD-family);
  - in-context learned identifiers;
  - Karras-2019 online RLS with collision avoidance;
  - a written, cited practitioner protocol (bollard pull + free decay + constant-speed runs + LS);
  - a "no model needed" arm (autotuned PID or adaptive control);
  - prior-only models;
  - trivial references (fixed budget, best fixed protocol).
- **Generalization is tested at three distances:** in-family interpolation, unusual configurations, and entirely
  unseen families. Recognisable real vehicles are always included.
- **Uncertainty is grouped by vehicle** (clustered bootstrap over vehicles and families), never by trial.
- **Held-out data stays untouched during development.** Targets are written before test runs, and every result is
  labelled exploratory or confirmatory (COMMON.md §5).
- **Every scorer ships with unit tests.** Every number cites its result file.
- **Negative results are reported precisely.** For example, "learning does not beat per-vehicle optimisation beyond
  family X" is a valid finding. It is reported, not buried, and it is not allowed to shrink the vision.

---

## 7. Criteria for success (provisional margins; finalised before confirmatory runs, recorded in hypotheses.md)
Each criterion is evaluated on the confirmatory held-out vehicles, at truth tier ≥ T1 and with T2–T4 reported.
- **S1 (efficiency).** On held-out vehicles, the framework reaches control readiness in ≤ 0.5× (prov.) the water time
  of the strongest tuned baseline. It does this at equal or lower boundary-violation rate, and the gain is larger in
  smaller arenas.
- **S2 (calibration).** Nominal 90 % predictive intervals over whole held-out manoeuvres (multi-step, not one-step)
  cover 85–95 %. This holds for all three data pathways.
- **S3 (stopping and verdicts).** The "sufficient" verdict is false (the model is not actually ready) in ≤ 10 %
  (prov.) of cases on unseen, T2 and T4 vehicles. Verdicts are correct in ≥ 90 % (prov.) of cases, judged against the
  pre-specified reference: the bound at the true θ, or an oracle design with 10× the budget. The stopping rule must
  also save time relative to the best per-family fixed budget.
- **S4 (feasibility prediction).** Information predicted before testing is within 2× (prov.) of what is achieved,
  across arena sizes and families.
- **S5 (generalization answer).** RQ5 is answered at all three distances, with vehicle-clustered CIs and a
  correctly specified reference. The study succeeds on S5 whichever way the answer goes.
- **S6 (external validity).** On T2 simulators and T4 published data (prediction of real trajectories through the
  log pathway), the framework is at least as good as the published per-vehicle models, without per-vehicle tuning.
- **S7 (usability).** One command takes a vehicle description and an arena description to a plan, then to a run, then
  to a model card. A ROS 2 demo works on at least one simulated AUV and one ASV.
- **S8 (scalability).** Compute and water-time scaling are reported from 3-DOF to 6-DOF and for 4 to 10 thrusters,
  as are scaling curves for corpus size against the learned components' value.

The study is a success if S1–S4 and S7 hold for at least two vehicle classes (underwater and surface) and S5, S6 and S8
are answered rigorously. A partial success is any subset with honest scope. Margins marked (prov.) may change before
confirmation, with a decisions.jsonl entry.

---

## 8. Scope
- **In:**
  - AUVs (torpedo, hovering), open-frame ROVs (tethered), monohull and multihull ASVs;
  - fixed, steerable, redundant, asymmetric and degraded actuation; payload changes;
  - sensors without DVL as the default case (IMU, pressure, compass, GNSS on the surface, USBL or optical tracking in
    pools), with DVL as an optional sensor;
  - simulation-only validation plus published experimental data.
- **Out (unless the owner amends):**
  - the owner's own field corpus (owner, 2026-12-01: simulation plus published data only);
  - any LLM component (owner, 2026-12-01: kept completely separate, in program 02);
  - new CFD solver development;
  - field hardware campaigns;
  - claims of real-world validity from simulation alone;
  - fin- or rudder-only surface ships beyond what the generator naturally covers;
  - biological or soft-bodied swimmers.
- **Compute:** never a scope limit. The study can run weeks to months, and budgets can be raised with a costed plan
  (owner, 2026-12-01). The initial additional budget is $30 of rented compute on top of free workers. It is a
  resource, not a target.

---

## Amendments
- **2026-12-01, G0 revision (agent, before owner approval).** The G0 red-team review (reviews/G0_review.md,
  R2/R10/R11/R13) led to:
  - readiness split into in-envelope and extrapolation tasks;
  - regret measured against an oracle-data model;
  - verdicts scored separately;
  - truth tiers redefined;
  - fairness accounting;
  - S8 added.

  The vision, RQs and contributions are unchanged.
- **2026-12-01, owner direction.**
  - **RQ2/C2 re-centred** on vehicle-informed adaptive characterization, the brief's original question. Spatial
    limits are a robust constraint with margins tolerant of unreliable fences; staying inside a region is not a
    research question.
  - **All contributions proceed in parallel from the start:** no contribution is deferred to a later stage.
  - **Stage 1 covers both pathways** (autonomous and manual/log) through the shared core.
