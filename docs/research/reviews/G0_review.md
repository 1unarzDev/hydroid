# G0 red-team review: hydroid plan (goal, theory, hypotheses, design, plan, literature)

Reviewer stance: skeptical T-RO/RA-L + NeurIPS reviewer. Written 2026-12-01 before any experiment. Documents read:
goal.md, theory.md, hypotheses.md, design/experiment_design.md, design/sim_architecture.md, plan.md,
knowledge/literature.md, knowledge/lit/LIT_A–D (grepped for evidence). Numbers checked by hand are marked (checked).
Citations I add from memory and did not verify this session are marked [verify].

Severity: **BLOCKER** = would sink the paper or invalidate a headline claim; fix before G1/G2 work depends on it.
**MAJOR** = a reviewer would reject or demand major revision. **MINOR** = fix in passing.

---

## A. Physics and mathematics (theory.md)

### R1 — BLOCKER — The capacity "upper bound" (theory §2) is not an upper bound as written
**Problem.** Three steps each break the claimed inequality C_Ψ^{(d)} ≥ achievable information:
1. *Finite horizon.* For a trajectory on [0,T], the occupation measure satisfies
   ∫∇g·f dμ_T = (g(x_T) − g(x_0))/T, not 0. The plan imposes the stationary equality and mentions "a boundary term of
   order diam·‖∇g‖/T" without putting it in the program. Imposing `= 0` *shrinks* the feasible set relative to real
   finite-T trajectories, so the SDP value can sit *below* what a finite experiment achieves (transients, e.g. one long
   acceleration run, are exactly the informative manoeuvres in a pool). That is the wrong direction for a certificate.
2. *Braking / safe set.* The safe set depends on θ. Any constraint used in a relaxation that is meant to upper-bound
   must be an **outer** approximation of the true admissible set. A θ-dependent viability constraint evaluated at a
   nominal or posterior θ is an inner approximation for some θ ∈ Θ₀ and invalidates the bound. Likewise the chance
   constraint (violation probability δ_s > 0) allows excursions the deterministic support constraint forbids.
3. *Disturbances.* With current/turbulence the state is stochastic; the Liouville equation must use the generator
   (∇g·f + ½tr(Σ∇²g)), and disturbances can *add* excitation. The deterministic relaxation is not a bound for the
   disturbed system.
Also: the information density Φ is a function of (x,u) only for equation-error with fully measured state and
acceleration. For output-error or hidden-state (no-DVL Case I) estimators the Fisher information depends on the
filter/sensitivity history, which is not a function of the occupation measure; augmenting with sensitivities
(n·p ≈ 12·30 = 360 extra states in 6-DOF) makes the moment SDP intractable even at degree 2.
**Evidence.** theory §2 "stationary, long-horizon relaxation … A finite horizon adds a boundary term"; §4 safe set
depends on θ; A2 lists the issue only as an "assumption".
**Fix.**
- Use the finite-horizon formulation with explicit initial and terminal measures (Lasserre–Henrion–Prieur–Trélat
  2008 [verify] style): ∫g dμ_T − ∫g dμ_0 = T ∫∇g·f dμ, μ_0, μ_T supported on X_A × velocity box. That is exact as a
  relaxation for every T; no "boundary term" heuristic.
- Constrain support only by sets that contain every admissible state for every θ ∈ Θ₀ (e.g. X_A × {|ν| ≤ ν_max(Θ₀)};
  drop braking or use the loosest braking envelope over Θ₀). State in theory.md: "relaxing constraints only loosens
  the bound; tightening with θ-dependent sets voids it."
- Define the bound for the **full-state equation-error information with a stated noise floor**. Argue (and prove
  once) that any weaker sensor suite yields less Fisher information under the same noise model (data-processing /
  garbling argument), so the bound remains valid for Case I/P. Do not attempt sensitivity-augmented moment SDPs.
- Handle disturbances as either (i) a worst-case bounded input in the relaxation (adds variables, keeps the bound) or
  (ii) restrict the certificate claim to calm arenas.
- Add a unit test: on 1-DOF surge, the SDP value must exceed the information of ≥ 10⁴ random feasible finite-T
  trajectories and of the best trajectory found by direct optimisation. A single violation = bug or invalid bound.

### R2 — BLOCKER — Fisher information is the wrong object for the headline claims because the dominant error is bias, not variance
**Problem.** The truth (T1–T4) is by design outside the identifier's model class. Under misspecification the
estimator converges to the pseudo-true θ*(μ) — the KL projection **for the data distribution actually generated**,
i.e. it depends on the design (occupation measure). In a pool, a torpedo AUV is excited at 0.2–0.5 m/s; the fitted
quadratic drag is the best low-speed fit, and the open-water line-follow task in 𝒯 is at deployment speed. The
regret is then dominated by extrapolation bias that no amount of Fisher information removes, and that the CRB-based
capacity (C1), the −tr(H_R F⁻¹) design criterion (C2) and the ½tr(H_R Σ) stopping rule (C4) all ignore. Sandwich
covariance (A1) fixes the *variance* estimate, not the bias. Consequence: C1 can certify an arena "sufficient" for a
direction whose deployment-regime behaviour it cannot reveal; C4's "sufficient" verdict will be falsely confident
exactly in the cells the study cares most about (Π ≲ 1).
**Evidence.** goal §2 "truth always richer"; theory §2 Φ = SᵀR⁻¹S; §6 E[R] ≈ ½tr(H_R Σ_θ); experiment_design §1
includes "open-water line follow at deployment speed".
**Fix.**
- Make the validity envelope a first-class part of readiness: readiness on task τ requires that τ's operating region
  be inside the data's support (or be explicitly covered by a prior with stated uncertainty). Split 𝒯 into
  **in-envelope tasks** (data can certify) and **extrapolation tasks** (only prior + structure can certify) and report
  them separately everywhere.
- Add a bias term to the design/stopping criterion: E[R] ≈ ½tr(H_R Σ) + ½ b(μ)ᵀH_R b(μ), with b estimated from a
  model-set ensemble (structure candidates from C3/H9) or from the discrepancy GP. Cite bias-robust design (Box &
  Draper 1959 [verify]) and Pronzato & Pázman for local-vs-global design.
- In C1, the infeasibility verdict must also fire for "outside reachable envelope" (a kinematic/energetic statement:
  the arena cannot reach speed U_dep given braking), which is a separate, *trivially valid* certificate. Do not let
  Fisher bounds masquerade as extrapolation certificates.

### R3 — MAJOR — The no-DVL conjecture (theory §3, Case I) is mis-stated, and a global scale non-identifiability is missing
**Problem.**
1. Without any force reference, (m_e, d₁, d₂, k_thrust) → (c·m_e, c·d₁, c·d₂, c·k) gives identical outputs for *every*
   sensor suite, including position fixes and DVL. Only ratios to m_e (or to thrust gain) are identifiable unless the
   thrust map is bench-calibrated (bollard pull) or a known force exists (net buoyancy in heave, BG restoring in
   roll/pitch with known m and BG). The plan claims "(m_e, d₁, d₂) locally identifiable" while also saying the thrust
   map "is identified jointly" (§3 last bullet) — these are incompatible. Added mass recovery claims (P2, "parameter
   recovery" in the brief) are affected.
2. "≥ 3 distinct steady-thrust levels": at steady state u̇ = 0, so an accelerometer sees only bias; the information is
   in the *transients* between levels. The condition should be on the number of distinct transients/velocity range.
3. "d₁ and d₂ separate only if both thrust directions are used" is false: u and u|u| are linearly independent on any
   interval of positive speeds of non-zero width. Reversal helps for asymmetric drag and for bias, not for
   separability.
4. Practically, Case I relies on integrating accelerometer data; with a bias random walk q_b the velocity error grows
   ∝ t^{3/2}; practical identifiability collapses on time scales of tens of seconds for MEMS IMUs. This, not structural
   identifiability, is the real result to quantify.
5. Case I has no position, so the arena-safety constraint cannot be enforced at all without dead-reckoning
   uncertainty (see R14).
**Fix.** Restate as: identifiable combinations φ = (k/m_e, d₁/m_e, d₂/m_e, b, u₀) with a scale anchor required for
absolute values; list the anchors (bench thrust, heave buoyancy, weighed mass + known X_u̇ prior). Note that control
needs only the ratios (B·T/M), which is a *positive* point for the control-ready objective. Run
StructuralIdentifiability.jl on 1-DOF and 3-DOF before stating anything; then quantify practical identifiability vs
q_b and IMU grade. Rewrite the claim as a small identifiability lemma, not a "missing from the literature" headline
(it will be seen as an exercise unless the 6-DOF coupled case with lever-arm and bias is done).

### R4 — MINOR — Π derivation: factor-of-2 and missing groups; REMUS/ROV numbers check out
**Problem / evidence (checked).** v²(s) = (τ/d₂)(1 − e^{−2s/ℓ_D}) is correct (from v dv/ds). But the vehicle must
also brake inside L, so the acceleration run is ≲ L/2 and the peak drag/thrust ratio is ≈ L/ℓ_D, not 2L/ℓ_D. Orders
of magnitude check out: REMUS (Prestero: m ≈ 30.5 kg, X_u̇ ≈ −0.93 kg, X_u|u| ≈ −1.62 kg/m [verify exact values])
gives ℓ_D ≈ 19 m; Epsilon profile (m 7.49 + 6.41 kg, d₂ 62.3 kg/m) gives ℓ_D ≈ 0.22 m; BlueROV2 Heavy profile
(13.5 + 6.36 kg, 141 kg/m) gives ℓ_D ≈ 0.14 m. So "ROV ≫ 1, REMUS ≲ 1" is right.
Missing: (a) a noise group (τ_max/σ_force) and a time group (T·√(τ d₂)/m_e) — without them the "collapse" claim (H2)
is underspecified; (b) linear (skin-friction) drag dominates for streamlined bodies at pool speeds (Re ≈ 10⁵, possibly
transitional), so Π for d₂ is not the relevant number for torpedo AUVs at low speed; (c) for REMUS-class vehicles
without hover thrusters the binding constraint is minimum controllable speed and turning radius (~ several m), not Π.
**Fix.** Correct the factor; write the full nondimensional set; add d₁/d₂ crossover speed u_c = d₁/d₂ as a second
group (Π₂ = u_c / U_reachable).

### R5 — MAJOR — Optional stopping (theory §6) is not addressed by the proposed rule
**Problem.** "Stop when posterior P(R ≤ ε) ≥ 1 − δ first exceeds threshold" is valid under optional stopping only
in the Bayesian sense *averaged over the prior* and only if the model is well-specified and the prior equals the
vehicle-generating distribution. Both fail by design (R2; UNSEEN-FAM). "A calibrated threshold on held-out vehicles"
is in-distribution conformal tuning: it will look calibrated on ID-test by construction and has no guarantee on
UNSEEN/T2/T4. E-processes for a composite nonlinear null "R(θ) > ε" with dependent data are not off-the-shelf.
**Fix.** For the parameter part, use anytime-valid self-normalized confidence ellipsoids for models linear in
parameters with adaptively chosen regressors (Abbasi-Yadkori, Pál, Szepesvári 2011 [verify]); Fossen damping/added
mass *is* linear in parameters under equation error, so this applies directly in Case P. Map the ellipsoid through
H_R (worst-case regret over the ellipsoid = application-set stopping, Bombois/Annergren). Add the bias/model-form
term from R2 as a separate, explicitly non-anytime-valid allowance, and report false-sufficient rates stratified by
tier and split. State plainly which guarantee holds where.

### R6 — MAJOR — "Infeasible" verdict has no ground truth
**Problem.** "Infeasible verdicts are correct in ≥ 90 %" (S3) requires knowing that *no* admissible experiment
reaches readiness. In practice "correct" will mean "our best design also failed", which is circular and rewards weak
designs.
**Fix.** Define the reference operationally and pre-register it: infeasible-true iff an oracle-θ design with
T = 10×T_max (or the R1 upper bound evaluated at the true θ, which *is* a valid certificate) fails. Report the
verdict confusion matrix against that, and separately the fraction of verdicts that are "envelope" (R2) vs
"information" verdicts.

---

## B. Novelty

### R7 — MAJOR — C1's core mechanism has prior art the literature files do not cite
**Problem.** Designing over measures rather than trajectories is classical (Kiefer–Wolfowitz approximate design).
Moment-SDP optimal design over semialgebraic design spaces exists (de Castro, Gamboa, Henrion, Hess, Lasserre,
Ann. Stat. 2019 [verify]). For *nonlinear dynamic* systems, stationary-distribution input design over Markov chains
(Valenzuela, Rojas, Hjalmarsson, "graph theory approach", CDC 2013 / Automatica 2015 [verify]) and dispersion-based
D-optimal design for nonlinear FIR (De Cock, Gevers, Schoukens, Automatica 2016 [verify]) are the same idea with a
Liouville-like stationarity constraint. None is in LIT_B.
**Fix.** Close this search before G1. Position C1's novelty as: (i) state-constrained (arena) dynamic occupation
measures with a **certified upper bound** (R1), (ii) robust over Θ₀, (iii) used as an **infeasibility certificate**
for a physical test space, (iv) the Π scaling law. That is still novel; "occupation-measure capacity" by itself is not.

### R8 — MAJOR — C2 is close to standard safe learning-based MPC; C3 is mostly integration
**Problem.** "Safe set depends on the unknowns; feasible set grows as the posterior contracts" is the defining
structure of Koller et al. 2018 / Hewing et al. 2020 / dual adaptive MPC (Heirung, Ydstie, Foss 2017 [verify]) and of
COPEx's design-dependent feasibility. A T-RO reviewer will call C2 "safe active learning applied to a pool". C3 =
Morgan 2026 (convex consistent ID + UQ, ROS 2) + Forssell–Ljung tests + EIV + conformal: integration.
**Evidence.** LIT_B §1b, §2, R-SAFE entries; literature.md §1 Estimation.
**Fix.** For C2, the novel, defensible piece is narrow: braking-distance constraints whose *dynamics* are the
identified drag, and the "probe braking first" insight (braking is simultaneously the most informative and the
safety-relevant manoeuvre) — make that a theorem-ish result (when is braking-first optimal as a function of Π?) rather
than a system. For C3, stop calling it a contribution in the abstract; claim the **qualification + identifiable
reparameterisation under thrust-scale ambiguity (R3)** and the log-completion recommendation as the only new parts.

### R9 — MAJOR — The learned-vs-optimisation answer (C6) is time-sensitive and partly pre-answered
**Problem.** Literature already says: learned wins low-data/in-distribution, loses at convergence/OOD; hybrids win
(LIT_B §4). H8's "pure zero-shot falls behind per-vehicle optimisation" restates that. IMBUE + a morphology
descriptor is "a short step" (literature §4.4). The only new answer would be the *mechanistic* one: the value of a
learned prior is predicted by C1's unexcitable directions.
**Fix.** Make that link the C6 headline (one pre-registered prediction: gain_learned(mode) vs C1 deficit(mode),
rank correlation ≥ X), and demote the generic "learned vs per-vehicle" comparison to a control. Note R10: this
prediction is trivially true on generator truth and only meaningful on independent truth.

**Single strongest paper.** "What can your pool tell you?": the Π scaling law + a *valid* certified arena bound with
directional infeasibility verdicts (R1, R2, R4) + braking-aware adaptive design + anytime-valid application-set
stopping (R5), shown on 3-DOF/4-DOF across ROV/AUV/ASV with T2 (Stonefish) and T4 (BlueROV2 logs). It is physics-led,
algorithmic, and does not depend on the generator's credibility. The benchmark/learning paper is weaker and riskier
(R10–R12).

---

## C. Circularity and validity

### R10 — BLOCKER — Truth and priors share the same coefficient chain; H7 and the "physics-only prior" baseline are circular
**Problem.** T1 HydroTruth vehicles get their coefficients from HydroGen (L0 Hoerner/strip → L1 → L3-corrected). The
"physics-only prior (L0–L2 from geometry)" comparator *is* that chain, and the learned prior is trained on that
chain's output. On T1, the physics-only prior's error is exactly the manufacturing-variance/perturbation noise the
authors chose, and a learned prior can at best learn the deterministic map plus the L3 correction. So H7's outcome is
set by an author-chosen knob (perturbation magnitude, and whether the L3 correction is applied in truth but not in the
baseline). Same for the "CFD-anchored prior" arm if the same anchors build both the correction and T3 truth.
**Evidence.** sim_architecture §2 physics pipeline; §3 T1 "authored by us"; experiment_design §3 Priors; H7 kill
rule "no TTR gain over physics-only prior in-family" — evaluated where truth = the same physics.
**Fix.**
- Separate the chains: the identifier's priors may use only L0/L1 analytic formulas *implemented independently*
  (different code, different reference e.g. Prestero/DATCOM-style vs Hoerner); truth coefficients come from a
  different source per tier (L3 CFD, Stonefish's geometry-based hydrodynamics, published tables).
- Hold out CFD anchors: a fixed set of anchor vehicles is never used to train the multi-fidelity correction and is
  reserved as T3 *test truth*. Budget it explicitly (R12).
- Report H7 **only** on T3-holdout + T4-coefficient vehicles as confirmatory; T1 results are exploratory.
- Pre-register the perturbation magnitudes from published spread (e.g. BlueROV2 sets differ ≈ 2×) and run H7 as a
  curve over perturbation magnitude, so the reader sees where the knob decides the answer.

### R11 — MAJOR — T2 PythonVehicleSimulator is Fossen-class, not independent; P3 is then meaningless
**Problem.** Fossen's PVS REMUS100/Otter models are the same 6-DOF Fossen structure (rigid body + added-mass
Coriolis + linear/quadratic damping + cross-flow) that marine6 implements. It may be *inside* the identifier's model
class, i.e. closer to T0 than T1. Rank agreement T1↔T2 (P3) then measures nothing about independence. Stonefish is the
only genuinely different-structure simulator, and it covers few vehicles. DAVE/MarineGym are also Fossen-class
coefficient models.
**Fix.** Label PVS as "T0-external" (external code, same structure: good for implementation bugs, not for
circularity). Put Stonefish (geometry-based) as the real T2 and invest in its adapter early. Add a second structurally
different truth: a CFD-derived nonparametric force field (CORL-AUV-style spherical-harmonic force fields [LIT_D]) for
a few vehicles — this is a strong, cheap T3 with *non-Fossen* structure. Redefine P3 on Stonefish + CFD-field truth.

### R12 — MAJOR — Credible-truth sample size is too small for the claims (RQ5, S1–S6 "across families")
**Problem.** Independent truth = T2 Stonefish (handful), T3 (~40 anchors, also used for training), T4 (≈ 6 named
vehicles, most without full coefficient sets). Vehicle-clustered bootstrap on 6 vehicles, or family-clustered on 4–5
families, gives meaningless CIs. Headline numbers will therefore come from T1, which R10 shows is circular for
learning claims.
**Fix.** (a) Assemble a **T4-coefficients** set from published 6-DOF coefficient tables (REMUS, NPS AUV II, Infante,
MAYA, Girona 500, SPARUS II, DOLPHIN, BlueROV2 variants, Otter, CyberShip II, KCS/KVLCC2 if available — target ≥ 20)
and drive Stonefish/HydroTruth structure with them as *test-only* truth. (b) Reserve ≥ 30 held-out CFD vehicles across
families (≈ $15–40 more at the stated rate; request it with this costed plan). (c) For cross-family inference with
≤ 5 families use exact permutation tests over families and report per-family effects; do not quote a family-clustered
bootstrap CI with 4 clusters.

### R13 — BLOCKER — "Control-ready" is gameable and may be vacuous
**Problem.**
1. *Feedback robustness.* PID with integral action + model feedforward, and MPC with integral/disturbance estimation,
   are notoriously tolerant of 2× coefficient errors on station keeping and heading/depth steps. If prior-only models
   already give ≤ 10 % regret on most tasks, TTR ≈ 0 for every method and the study has no dynamic range. Nothing in the
   MVEs checks this.
2. *Task-suite choice decides the result.* Weights w_τ and the inclusion of the deployment-speed open-water task
   determine which parameters matter (via H_R) — and the control-aimed design is optimised against exactly that
   H_R. The comparison is biased toward C2 by construction unless baselines get the same H_R information (K5 already
   says this criterion wins).
3. *Verdict gaming.* An infeasibility verdict "counts as success when true". With an open-water deployment task,
   torpedo AUVs in small pools are almost always infeasible; a method that declares infeasibility at t = 0 gets
   TTR ≈ 0 and a "success", inflating S1 against baselines without a verdict mechanism.
4. *Regret sign.* R ≥ 0 is asserted, but K(f_v^best) is a fixed recipe, not the optimal controller; a misspecified
   model can produce a better-performing controller by accident (e.g. more conservative MPC weights). Also "K from the
   true f_v" is undefined when f_v is outside the recipe's model class (T1–T4).
5. *Per-vehicle calibration* is part of readiness, but calibration is a population property; on one vehicle with a
   few manoeuvres it is noise.
**Fix.**
- **MVE-0 (run first, ~1 CPU-h):** for each family × task × recipe, compute regret of (a) prior-only L0 model,
  (b) ±25/50/100 % coefficient perturbations, (c) the true-structure model. Keep only tasks where prior-only regret
  ≫ ε and good-model regret ≪ ε. If no such tasks exist for a family, report that ("feedback makes characterization
  unnecessary for family X") — that is a finding, but it kills the TTR objective there.
- Fix 𝒯 and w_τ from MVE-0 *before* any method comparison; give every design baseline the same H_R (run
  "D-optimal" and "H_R-weighted" versions of each baseline) so control-aiming is not the only difference.
- Score infeasibility verdicts in a separate table; compute TTR comparisons only on cells the reference (R6) calls
  feasible; give baselines the trivial Π/envelope verdict rule too.
- Define J_ref as min over {recipe from true structure, recipe from M̂} or clip R at 0 and report the clipped mass.
  For T1–T4 define K(f_v^best) as the recipe applied to the best model in a rich class fitted to unlimited noise-free
  data from the truth ("oracle-data model").
- Define readiness as R ≤ ε only; report calibration as a population-level property per cell.

### R14 — MAJOR — Leaks through shared confined-water formulas, controller recipes and DEV tuning
**Problem.**
- T1 wall/floor/surface terms are taken from "published bank/shallow-water/surface-proximity results"; H9's candidate
  library and the identifier's optional "confined-water terms" will be written by the same people from the same
  papers → discovery is circular.
- Controller recipes (MPC weights, PID gains) are "fixed before comparison" but tuned on DEV with true models; the
  readiness threshold is "set from DEV ceilings". OK for fairness, but the same DEV vehicles also tune our method's
  hyperparameters, so ID-test is in-distribution twice over.
- Safety under Case I sensing (no position) is unenforceable without a localisation-uncertainty model; if T1 hands
  the safety monitor true position, violation rates are fictional.
**Fix.** Implement T1 wall effects with a *different mechanism* from any identifier library (e.g. potential-flow
method of images / Capytaine with a wall for added-mass changes, plus a published empirical bank-force fit), and give
the identifier only generic bases (polynomials in 1/d, d = wall distance). The safety monitor and design must use the
*estimated* position with its uncertainty; add a cheap range sensor (ping sonar to walls) as a sensor option — this is
what pool teams actually use.

### R15 — MAJOR — Logs and manual data are author-generated: H4 is decided by the log generator
**Problem.** Log "richness" is a free knob. Rich manual driving logs ⇒ H4 confirms; station-keeping logs ⇒ H4 fails.
There is no human-driver model at all in sim_architecture (no compliance model, reaction latency, PWM-stick
quantisation, operator fatigue/inconsistency), yet the brief demands a manual pathway and hybrid manual–autonomous
recommendation.
**Fix.** (a) Generate logs from **pre-registered mission profiles** whose input statistics are fitted to real logs
(CRB20 / oceansystemslab BlueROV2 data: speed, thrust and turn-rate distributions, closed-loop fraction), and report
H4 as a curve over log richness. (b) Add a **simulated driver model** (joystick primitives, reaction delay
0.2–0.5 s, execution noise, partial compliance with recommendations, 2–3 skill levels) to the executor layer, and a
hypothesis on the hybrid pathway (R19). (c) H4's comparator "from scratch" is a strawman — any information beats none;
compare against "all logs used as a prior via naive LS, then our design" so the contrast isolates qualification and
mining.

---

## D. Hypotheses

### R16 — MAJOR — Several hypotheses are controls, or their margins are set by construction
- **P0** (pool binds for streamlined AUVs): trivially true — a REMUS-class vehicle cannot turn in an 8×4 m pool. Keep as
  a sanity premise; the real question is *where the transition is in Π* (fold into H2).
- **H2** collapse in Π: for 1-DOF surge with quadratic drag it is *exact* by nondimensionalisation (u' = u/√(τ/d₂),
  x' = x/ℓ_D, t' = t√(τd₂)/m_e make the ODE parameter-free). Non-trivial only with coupling, linear+quadratic drag,
  disturbances and multi-DOF. Restate as "≤ k nondimensional groups explain ≥ 90 % of variance of log relative-SD
  across families in 3-DOF/6-DOF coupled truth", and report which groups.
- **H1**: −log 2 per dimension median is a 2^p total gap (1024× in 10-D). AUC ≥ 0.9 will be inflated by easy cases
  (ROV Π ≫ 1 vs REMUS in a tiny pool). Fix: report AUC within the band 0.3 ≤ Π ≤ 3 only; add the one-line Π rule (H2)
  as a comparator — if the SDP does not beat Π-rule, the SDP is not needed in practice (fine, but say so).
- **H5**: "baselines without sandwich / with one-step conformal are not calibrated" is K4/A1 — known. The novel part
  is the parameter-vs-model-form separation; test *that* (e.g. coverage of extrapolation vs in-envelope manoeuvres;
  correct attribution of error to discrepancy when truth adds a known unmodelled term).
- **H6**: the threshold is tuned on DEV and tested on ID-test ⇒ near-guaranteed. The "best fixed budget" comparator is
  one global budget, so adaptive stopping wins trivially from TTR heterogeneity across families. Use a per-family /
  per-Π-class fixed budget (the strongest realistic fixed rule) as comparator; make the kill rule apply on UNSEEN and
  T2/T4 tiers.
- **H8**: "fallback within 5 % of per-vehicle" is satisfied by a detector that always falls back. Add a second margin:
  fallback must retain ≥ 50 % *prov.* of the in-family gain on in-family vehicles (false-fallback rate ≤ 0.2).
  "Zero-shot falls behind" is a control (literature).
- **H9**: power/false-alarm depend entirely on injected effect sizes. Pre-register effect magnitudes from literature
  (e.g. wall-proximity force vs distance curves) and test at those, not at convenient magnitudes.
- **H10**: "≤ 30 % of original TTR" with the old card as prior is near-obvious for payload changes (mass is weighed).
  Comparator should be "old card as prior + generic (non-targeted) design"; the claim is about *targeting*.
- **H3** and **H4** are the genuinely uncertain ones; keep them.

### R17 — MAJOR — Missing hypotheses the brief explicitly asks for
- **CFD-informed design value:** does an L3-corrected prior (or CFD-predicted coefficient covariance) shorten TTR vs
  L0, and what is the value per CPU-hour of CFD? Currently only an arm, no hypothesis.
- **Controllability/control-architecture-informed design:** does conditioning the design on the deployed controller
  (PID vs MPC; underactuated torpedo vs fully actuated ROV; which DOFs are actuated/redundant) change the optimal
  sequence and reduce regret? H_R implicitly does this; make it an explicit, falsifiable hypothesis with an ablation
  (design with H_R from the wrong controller architecture).
- **Sensor-responsibility prediction:** theory §5's Schur complement should *predict* the regret penalty of ignoring
  each sensor error (bias, latency, lever arm, misalignment). Hypothesis: rank correlation between predicted
  information loss and measured regret penalty ≥ X. This answers "which responsibilities belong in the framework".
- **Scalability:** compute and water-time scaling with DOF (3 → 6), number of thrusters (4 → 10), number of parameters,
  and corpus size for learned parts. Absent from hypotheses and design (brief requires it).
- **Symbolic structure discovery for control:** compare SINDy/symbolic regression vs Fossen + GP residual on control
  regret and extrapolation, not only H9's detection.
- **Steerable/azimuth thrusters:** time-varying B(α) with slew limits is in scope but never tested; add an UNUSUAL cell
  and one design result (does steering-angle excitation matter?).

---

## E. Baselines and fairness

### R18 — MAJOR — Missing or under-specified baselines
- **Karras 2019** (online RLS with tank collision avoidance) is the original automated-tank method and listed as a
  threat but not as a baseline. Add.
- **Practitioner baseline:** bench thrust calibration (bollard pull) + free-decay + constant-speed runs + LS, the way
  competent teams actually do it. "Expert hand protocol" must be pinned to a written, cited protocol and timed.
- **Correctly specified Bayesian EIG design** (myopic, with the true prior) as an H3 comparator, not only in H7/H8
  (Nyaupane lesson applies to H3 too).
- **"No model needed" control:** well-tuned/autotuned PID or adaptive control (L1/ADRC) without identification. If it
  matches readiness, the objective needs re-justification (ties to R13.1).
- **Sheltraw-style CAD→BEM→CMA-ES** on short trajectories (listed in H7 comparators; extend to H3/H4).
**Fix.** Add these to experiment_design §3; for each external method, reproduce one published figure/number
(Panetsos condition numbers, Karras convergence) as an implementation-fidelity check before using it.

### R19 — MAJOR — Equal-water-time fairness has holes
**Problem.**
- Adaptive methods (C2, DAD, safe GP) consume online compute; "real time on a laptop or overhead stated" lets a method
  use minutes of solve time per manoeuvre while the vehicle "waits for free". In a real pool that wait is water time.
- Repositioning/reset time (driving back to a start pose, waiting for wake decay, surfacing) must be counted; designs
  that require many resets are otherwise favoured.
- HPO effort: our method will receive far more development than re-implemented baselines.
**Fix.** Charge decision latency as water time (vehicle holds station while planning, at the simulated clock).
Simulate reset/settling time explicitly. Give every arm a logged, equal HPO budget (number of DEV trials) and publish
it. Include the hybrid manual–autonomous pathway with the driver model (R15) under the same accounting.

### R20 — MAJOR — Learned-vs-optimisation comparison is not decisive as designed
**Problem.** (1) Truth circularity (R10). (2) The learned prior is trained on the generator distribution and tested on
generator draws; "unseen family" vehicles still come from the same physics pipeline (Hoerner build-up + extrapolated
L3 correction with *no anchors in held-out families*), so the generator's family-agnostic biases are shared by train
and test. (3) The per-vehicle arm's prior (L0–L2) is the generator's own formula. (4) DAD-family policies need
training budgets comparable to ours; Nyaupane-style collapse checks must be run for *our* learned components too.
**Fix.** Decide RQ5 on: T3-holdout CFD vehicles in held-out families (anchor a few unusual geometries — the brief's
"unusual and unseen families" demand it), T4-coefficient vehicles (R12), and Stonefish truth. Equalise training
compute across learned arms. Run masking/fixed-protocol audits on all learned design policies, including ours.

---

## F. Generator and CFD

### R21 — MAJOR — "Geometry-first" damping will not be credible to hydrodynamicists without validation numbers
**Problem.** Hoerner build-up with shielding is ±50–100 % for open-frame ROVs (component interference dominates; the
published BlueROV2 sets already differ ≈ 2×). Cross-flow and rotary derivatives from build-up are worse. A
multi-fidelity correction with ~40 anchors over 4 families × many geometric DOFs (~10 per family) is thin for
co-kriging, and held-out families have **zero** anchors, so their "truth" damping is the crudest tier extrapolated.
Pool-speed Reynolds numbers (~10⁵ for 0.5 m bodies at 0.3 m/s) are transitional; fully turbulent k-ω SST
mispredicts streamlined-body drag there. Rotary derivatives need rotating-frame or PMM URANS (far more than steady
cost). Marine reviewers will ask for grid-convergence (GCI) and validation against SUBOFF captive data.
**Fix.**
- Validation gate before any campaign: SUBOFF bare hull (Roddy 1990) axial + angle-of-attack forces within published
  CFD scatter, with GCI on 3 meshes; one open-frame ROV (BlueROV2) vs published CFD/experiment.
- Use a transition model (γ–Re_θ) or report the laminar/turbulent sensitivity for streamlined bodies at pool speeds.
- Restrict claims: generator damping is "plausible joint distribution", not "accurate per vehicle"; accuracy claims
  only on anchored/validated vehicles.
- Allocate anchors: ≥ 30 % to unusual/held-out-family geometries, and a disjoint test-only set (R10, R12).
- Do not make C1–C4 depend on CFD at all; CFD is needed only for C5/C6 credibility and T3.

### R22 — MAJOR — OpenFOAM on rented boxes: cost and failure-rate risks are under-planned
**Problem.** The 50–500 core-h/vehicle range spans 10×; the $15 line assumes the low end. A coefficient set needs
sweeps (≥ 3 speeds × 5–7 incidence angles × 2 planes + rotating-frame cases ≈ 30–50 runs). Procedurally generated
geometry from unioned primitives is often non-watertight → snappyHexMesh failures; failures cost core-hours
silently. Vast-class hosts vary in CPU performance, interruptible instances lose runs, MPI in containers needs care.
**Fix.** Pilot (already planned) must measure *per-run* and *per-coefficient-set* cost including failures, with
automated QA gates (watertightness via a manifold boolean library, y⁺ range, residual and force-coefficient
convergence, mass-flow balance). Use on-demand (not interruptible) instances or checkpoint with `foamListTimes`
restart; 1 case per box per NUMA domain; cache meshes. Write the costed request (anchors × runs × measured
core-h) before the first campaign; raising the budget is allowed, so do not cut anchors to fit $30.

### R23 — MINOR — Thruster models
T200 voltage dependence and hull interaction are in; missing: forward-speed dependence of thrust (advance ratio — big
for torpedo props and ASV outboards), thruster–thruster wake interaction for vectored ROVs (in T1 but not in the
identifier's candidate structures), and reverse-thrust asymmetry. Add advance-ratio thrust to both T1 and the
candidate library (via a different functional form, per R14).

---

## G. Scope, ordering, feasibility

### R24 — MAJOR — Scope is ~3 studies; ordering puts infrastructure before kill tests
**Problem.** 8 contributions, 10 hypotheses + 4 premises, 5 truth tiers, a 5-family generator with BEM + RANS, learned
priors + amortized design, three data pathways, ROS 2. G1 requires HydroTruth T1 with full invariants *and* HydroGen v0
for 4 families before G2's MVEs report. The fastest killers (R13 MVE-0, P1 headroom) need neither.
In 4–8 weeks of agent work, a strong paper is realistic only for the C1/C2/C4 line (3-DOF + heave, T1 + Stonefish +
BlueROV2 logs). The full plan is not.
**Fix — reorder:**
1. **MVE-0** (R13): does readiness have dynamic range? (≤ 1 CPU-h, existing marine6.)
2. **MVE-1 reduced**: P1 headroom (expert vs oracle-θ design vs D-opt) on 1-DOF and 3-DOF with existing marine6 +
   one wall term, three Π values. Kill C2 if headroom < 1.3× everywhere.
3. **MVE-4 with the R1 corrections** + the random-trajectory dominance test.
4. Literature closure for R7 (occupation-measure/moment OED prior art).
5. Only then build HydroTruth/HydroGen beyond 3-DOF.
- **Defer:** C6 training, DAD baselines, ROS 2 (S7), C7, CFD campaign (until the validation gate in R21 passes), 6-DOF
  ASV wave forcing.
- **Cut from the first paper:** C3 as a standalone claim, H9 discovery, H10.

### R25 — MAJOR — Evaluation compute is underestimated for adaptive methods
**Problem.** "10³ episodes/s" is raw rollout speed. C2 (receding-horizon chance-constrained optimisation with
differentiable rollouts), safe GP, and DAD with online updates take seconds per decision × ~100 decisions per episode.
10⁵ episodes × ~10³ s ≈ 3 × 10⁴ core-h ≈ $70, plus MPC-based regret evaluation for every stopped model.
**Fix.** Benchmark per-decision cost in MVE-1 and write the evaluation-wave budget from it; use successive halving
(already planned) and cache Fisher/H_R per (vehicle, design). Request budget with that costed plan rather than
shrinking cells.

### R26 — MINOR — Statistics details
Holm across hypotheses is fine. Restricted-mean TTR with censoring at T_max: T_max choice changes Δ; pre-register
T_max per arena class and report sensitivity. Ratios of restricted means with heavy censoring can be unstable —
also report median TTR with Kaplan–Meier CIs (vehicle as unit).

---

## H. Faithfulness to the brief

### R27 — MAJOR — Brief items dropped or diluted
| Brief item | Plan status | Fix |
|---|---|---|
| CFD-derived information informs the characterization sequence | CFD only feeds generator truth / priors | Use CFD-predicted coefficient covariance (and which coefficients CFD pins down) as design input; hypothesis per R17 |
| Controllability / observability / control architecture inform design | Implicit via H_R; controllability only as a generator filter | Explicit hypothesis + ablation (R17); observability analysis per sensor suite output in the pre-test report |
| Thruster allocation & actuator dynamics inform design | In VehicleSpec, no design effect tested | Design must excite actuator lag/deadband; test that allocation-aware design (null-space excitation for redundant thrusters) beats wrench-level design |
| Symbolic discovery | Baselines + vague H9 | R17 hypothesis on control/extrapolation value |
| Scalability evaluation | Absent | R17 |
| Steerable thrusters | Grammar only | UNUSUAL cell + result (R17) |
| Manual pathway specifics, hybrid manual–autonomous | No driver model | R15 |
| Sensor errors: placement, latency, calibration, missing data | Ablation list + Schur complement | R17 prediction; include lever-arm/IMU-to-CG estimation explicitly |
| Small pools: stopping distance, drift, confined effects | Covered, but safety assumes position (R14) | R14 |
| Independent higher-fidelity models | PVS is not higher fidelity (R11) | R11 |
| Published data | T4 is thin (R12) | R12 |
| Avoid circular validation | Prior/truth chains shared (R10) | R10 |

---

## Verdict: **not-ready** (becomes ready-with-fixes once the four BLOCKERs have written fixes in theory/design/hypotheses)

The vision and the Π/arena-capacity angle are strong and genuinely novel in this domain. But as written, the C1
"upper bound" is not a bound (R1), every certificate and stopping rule ignores the bias that dominates pool→deployment
extrapolation (R2), the learned-prior headline is circular against its own generator (R10), and the readiness metric
may have no dynamic range and is gameable through verdicts and task choice (R13). None needs new compute to fix; all
need fixes before G1 infrastructure is committed.

**Top 5 fixes, in priority order**
1. **R13 / MVE-0:** prove readiness has dynamic range (prior-only and ±50 % models fail, good models pass) per family ×
   task × recipe; freeze 𝒯, w_τ, ε; separate in-envelope from extrapolation tasks; score verdicts separately.
2. **R1:** rewrite C1 as a valid relaxation (initial/terminal measures, outer-approximated constraints, full-state
   equation-error info with stated noise floor) and add the random-trajectory dominance unit test.
3. **R2 (+R5):** add the bias/validity-envelope term to capacity, design and stopping; use anytime-valid
   self-normalized ellipsoids for the parameter part; state which guarantee holds where.
4. **R10 (+R11, R12):** decouple prior and truth chains; hold out CFD anchors as test-only truth; build a ≥ 20-vehicle
   published-coefficient T4 set; make Stonefish + CFD force fields the real independent tiers; decide RQ5 only there.
5. **R24:** reorder — MVE-0, reduced MVE-1 (P1 headroom), corrected MVE-4 and the R7 prior-art search before building
   HydroTruth/HydroGen; target the first paper at C1 + C2 (braking-aware) + C4 on 3-DOF/4-DOF.
