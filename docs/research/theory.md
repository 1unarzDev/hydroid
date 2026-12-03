# theory.md: mathematical framework (status-labelled)

Status labels:
- **[def]** definition;
- **[known]** a cited known result;
- **[sketch]** our derivation, not yet checked;
- **[conj]** conjecture;
- **[checked]** independently re-derived and numerically verified.

Every [sketch] or [conj] a claim relies on must reach [checked] before the claim is made. Revised after the G0
review (reviews/G0_review.md R1–R8; replies in reviews/G0_replies.md).

## 1. Setting [def]
- State x = (η, ν), with pose η and body velocity ν ∈ ℝ⁶ (reduced DOF for ASVs and for 3/4-DOF studies).
- Model class 𝓜_s:
  M(θ) ν̇ + C(ν; θ) ν + D(ν; θ) ν + g(η; θ) = B(α) T(u, V, ν; θ_T) + τ_d.
  - M = M_RB + M_A, with M_A positive semi-definite.
  - D is dissipative: νᵀ D(ν) ν ≥ 0.
  - B(α) is the allocation, with α steerable and slew-limited.
  - T is the thrust map: command u, bus voltage V, and advance ratio through ν (R23); with lag and deadband.
- Sensors: y_k = h_j(x(t_k − ℓ_j); ξ_j) + b_j(t) + ε_k.
- Unknowns: ϑ = (θ, θ_T, ξ, ℓ, b). Only identifiable combinations φ = Ψ(ϑ) are estimated (§3).

**Arena.** The region X_A (walls, floor, free surface), input limits U, and a disturbance process 𝒟_A.

**Tasks and regret.**
- The control suite 𝒯 is split into **in-envelope tasks** 𝒯_in, whose operating region lies inside what the arena
  can reach, and **extrapolation tasks** 𝒯_ex, such as deployment speed in open water (R2).
- Regret: R(M̂) = Σ_τ w_τ [J_τ(K(M̂); f_v) − J_τ(K(M*_v); f_v)]⁺, where:
  - M*_v is the **oracle-data model**, the best model in a rich class fitted to unlimited noise-free data from the
    truth (R13.4);
  - K is a fixed controller recipe.
- The clipped mass is reported.
- Readiness at level ε: R_in ≤ ε. Extrapolation readiness is reported separately and needs envelope coverage or a
  stated prior.

**Control relevance.** R ≈ ½ (φ̂ − φ*)ᵀ H_R (φ̂ − φ*), with H_R obtained by differentiating the closed loop
(application-oriented design, Hjalmarsson; Annergren 2017 [known]).

## 2. Arena information capacity (C1, RQ1)
**Prior art [known; verify all, R7]:**
- approximate design over measures: Kiefer–Wolfowitz;
- moment-SDP optimal design on semialgebraic sets: de Castro, Gamboa, Henrion, Hess, Lasserre, Ann. Stat. 2019;
- stationary-measure input design for nonlinear dynamics: Valenzuela, Rojas, Hjalmarsson, CDC 2013 / Automatica
  2015; robust (over a parameter set) version: Valenzuela, Dahlin, Rojas, Schön, Automatica 77, 2017 (LIT_E);
- SDP upper bounds on achievable information for linear systems: Manchester 2010; Maidens & Arcak 2016 (LIT_E);
- dispersion-based design: De Cock, Gevers, Schoukens 2016;
- occupation-measure relaxations of optimal control: Lasserre, Henrion, Prieur, Trélat 2008.

**What we add:**
1. arena-constrained dynamic occupation measures with an upper bound that is valid at finite T, **certified** in
   exact arithmetic where so labelled (see "Certification status");
2. robustness over the prior set Θ₀;
3. its use as a **directional infeasibility certificate** for a physical test space;
4. the nondimensional scaling law.

**Information object [def].** The bound is stated for **full-state equation-error information** with a stated noise
floor Σ_ε on measured (ν, ν̇):
F_T(θ) = ∫₀ᵀ φ(x, u)ᵀ Σ_ε⁻¹ φ(x, u) dt = T ∫ Φ dμ_T,
where φ is the regressor (the dynamics are linear in θ for the Fossen class) and μ_T is the normalised occupation
measure.
- **Parameterisation (MVE-Q3, D0023).** The bound is stated in the identifiable ratio form of §3:
  ν̇ = Θ_r φ(ν) + G_r τ + w, with w white of intensity Σ_a (acceleration equation error), and
  F_T = ∫₀ᵀ ψᵀ Σ_a⁻¹ ψ dt with ψ = (τ, φ(ν)) the regressor of (G_r, Θ_r). Then Φ = ψᵀ Σ_a⁻¹ ψ is a fixed polynomial
  in (ν, |ν|, τ) that does **not** depend on θ; θ enters only through the dynamics in the Liouville equation. (In
  force-error form with m as a parameter, Φ contains ν̇ and depends on θ; still valid at fixed θ, but less clean.)
- **[sketch → prove] Garbling lemma.** Any sensor suite whose observations are a (noisy) function of the full state
  at no better than the stated noise floor yields Fisher information ≤ F_T in the Loewner order. So the bound holds
  for Case P and Case I sensing (§3).
- Sensitivity-augmented SDPs for output-error are not attempted (R1).

**Valid finite-horizon relaxation [sketch].** Introduce an initial measure μ₀, a terminal measure μ_T and the
occupation measure μ. Require, for all polynomial g up to degree 2d:
∫ g dμ_T − ∫ g dμ₀ = T ∫ ∇g · f(x, u; θ) dμ.
- **Supports use outer sets only:** X_A × {|ν| ≤ ν_max(Θ₀)} × U, with ν_max taken as the loosest value over Θ₀.
  Stopping-distance constraints are either dropped or replaced by their loosest envelope over Θ₀.
- **Rule written into the code (reworded, MVE-Q3, D0023):** at a fixed θ the bound is valid if every support
  constraint is implied by the dynamics at that θ for every admissible trajectory (an invariant outer set), e.g.
  |u| ≤ u_term(θ) from u(0) = 0, or an energy level set E ≤ E*(θ) (Coriolis does no work, so dE/dt < 0 outside it).
  Constraints that hold only for a nominal θ different from the evaluation θ, braking-feasibility sets and chance
  constraints void the bound. Relaxing a constraint only loosens the bound.
- **Robust over Θ₀:** C̄ = max over θ ∈ Θ₀ of the relaxation. For an infeasibility certificate the bound must exceed
  every achievable value, so the maximum over Θ₀ is the conservative choice. **(MVE-Q3, D0023):** gridding θ is
  **not** a bound unless a proven Lipschitz or monotonicity argument covers the gaps, so a gridded C̄ is [approx].
  The valid route is θ as a static state in the measure support (θ̇ = 0, μ₀ supported on Θ₀), which is an outer
  relaxation.
- **Disturbances:**
  - (i) bounded disturbance inputs as extra decision variables (keeps the bound); or
  - (ii) certificates claimed only for calm arenas, with the disturbed case reported empirically.
- **Non-polynomial terms:** |ν|ν is handled by lifting s = |ν| (s² = ν², s ≥ 0). Attitude is lifted to (c, s) with
  c² + s² = 1. **(MVE-Q3, D0023):** impose these by quotient reduction (s² → ν², c² → 1 − s²), not by equality
  localizers. Equality localizers put a kernel into every moment matrix, so there is no strict interior and the
  solvers return inaccurate solutions; the reduction is exact on the variety.
- **Relaxed controls and actuator bandwidth (MVE-Q3, D0023).** The relaxation contains chattering (relaxed) controls.
  With an ideal thrust input they are also physically admissible, so the gain information is trivially
  F_bb = ∫τ² ≤ T τ_max² (relSD_b ≥ 1/√T at unit noise, attained by bang-bang chattering and reproduced by the SDP to
  4·10⁻⁸). This is a modelling artefact. Actuator lag (τ as a state, τ̇ = (c − τ)/t_a, c ∈ U) is added to both the
  admissible set and the relaxation before any gain-direction capacity is quoted; it costs one moment variable.
  **(C1-SPARSE):** implemented for 1-DOF (`surge1d.build_exact(lag=t_a)`, |τ| ≤ 1 invariant, τ(0) = 0). The
  certified gain floor rises from 1/√T = 0.200 to 0.224 (t_a = 0.1 t₀) and 0.261–0.264 (t_a = 0.3 t₀) at
  Π₄ = 25. The achieved values are 0.227–0.231 and 0.270–0.301, so the gain-direction tightness is 0.97. There were
  0 violations against 3.5·10⁴ random and 96 optimised lag trajectories. The 3-DOF builder has a lag option, but
  no lag solve has been run.
- **Certification status (MVE-Q3, D0023).** A floating-point SDP optimum is a *numerical* outer bound, not a
  certified one (MVE-Q3: 1-DOF order 3 was mostly "optimal_inaccurate", gap ~3·10⁻⁵). "Certified" is used only for
  values verified in exact arithmetic: rational dual multipliers Z_k = Q_k Q_kᵀ (PSD by construction), an exact
  residual r, and the bound bᵀλ + Σ_α |r_α| B_α, with B_α a bound on the moments over the compact support. Until such
  a certificate is attached, values carry an explicit relative margin and are labelled numerical.
  **(C1-SPARSE):** implemented in `hydroid/theory/certify.py`. λ is re-optimised for the fixed rounded Z by an LP
  (min bᵀλ + Σ B_α|r_α|). Moment boxes |y_α| ≤ B_α are imposed in the float problem and accounted for in the
  certificate. The 1-DOF order-3 bound is **[checked, certified]** on all 99 MVE-Q3 cells. Certified/numeric
  ratios are 0.99986–1.00000, the residual slack is ≤ 4·10⁻⁴, and 0 of 1784 stored trajectories exceed the
  certified value. Order 4 (cluster) is certified at 3 cells.
  **Validity lesson (C1-SPARSE):** a too-small variable bound B_α (|τ| ≤ 1, where the allocation allows 2.83)
  silently produced an *invalid* 3-DOF bound, 1.23 against 1.14 achieved. Every relaxation therefore ships with an
  empirical-moment unit test: the moment vector of a simulated admissible trajectory must satisfy every equality
  (up to quadrature), every PSD block and every box (`experiments/C1-SPARSE/scripts/moment_check.py`).
- **Hierarchy order (MVE-Q3, D0023).** Order d ≥ 2 is needed to represent the information moments (degree 4), but
  order 2 is **arena-blind**: the 1-DOF relSD_γ bound is 0.85 / 0.81 / 0.81 at Π₁ = 0.45 / 1 / 2.2, compared with
  2.14 / 1.54 / 1.45 at order 3 and 4.24 / 2.45 / 1.80 achieved. In 3-DOF (15 moment variables) only dense order 2
  fits in memory, and it is loose (tightness 0.07–0.51 in SD) and nearly arena-independent. Multi-DOF capacity
  therefore needs a sparse hierarchy at order ≥ 3 (C1-SPARSE) and is [approx, loose] until then.
  **(C1-SPARSE) result:**
  - The 1-DOF hierarchy converges with order. The certified γ bound is 3.24 / 1.97 / 1.59 at order 4 versus
    2.33 / 1.54 / 1.45 at order 3, against 4.24 / 2.45 / 1.80 achieved; tightness rises from ~0.6 to 0.76–0.88.
  - In 3-DOF, neither a correlative/term-sparse order-3 hierarchy (per-DOF velocity cliques, pose clique, pose ×
    velocity cross blocks; local) nor the dense order-3 relaxation (620×620 moment matrix; cluster, SCS) is
    arena-informative for the fully actuated catamaran. The certified Xuu bound is 0.40–0.44 at both 1 m and
    6 m, while 3.1 and 1.1 are achieved. A physical reason is that a holonomic vehicle can circle or translate
    in a small box, so the binding speed limit comes from centripetal and yaw authority, not from track length.
    Encoding that needs higher-degree position × heading × velocity moments.
  - For the underactuated (no-sway) catamaran the bound varies with arena and vehicle but stays loose
    (tightness ~0.2). The 3-DOF capacity remains [approx, loose]; only its validity is certified.
- **Unit test (ships with the code):** on 1-DOF and 3-DOF, the SDP value ≥ the information of ≥ 10⁴ random feasible
  finite-T trajectories and of the best directly optimised trajectory. A single violation is a bug. **MVE-Q3
  (D0023):** passed. 2.5·10⁵ random and 730 optimised 1-DOF trajectories, and 2.6·10⁴ random and 12 optimised 3-DOF
  trajectories, gave 0 violations beyond solver tolerance; three hits at 4·10⁻⁸ fell on the exactly tight
  F_bb ≤ T bound.

**Two kinds of certificate (R2):**
- **Envelope certificate [def, trivially valid].** If the arena cannot reach a task's operating region (speed,
  turning radius, depth) for any θ ∈ Θ₀ given the braking needed, that task is outside the envelope. Only a prior can
  certify it.
- **Information certificate [sketch].** For in-envelope directions, if ½ tr(H_R (F₀ + T_rem · C̄)⁻¹) > ε for every
  remaining budget, readiness is unreachable from data in this arena.
- **Role (MVE-Q3, D0023).** In 1-DOF the bound is a certificate, not a predictor. It made zero false-infeasible
  verdicts in 0.3 ≤ Π₁ ≤ 3, but a fitted Π regression ranked feasibility as well or better (geometry AUC 0.977
  vs 0.963 for γ). This is expected, because the 1-DOF label is a smooth function of the groups. The predictive
  question is H1b (coupled multi-DOF).

**Nondimensional groups [sketch, corrected per R4].** For surge, m_e u̇ = τ − d₁u − d₂u|u|, with travel L that must
include braking:
| Group | Definition | Role |
|---|---|---|
| Π₁ | L / ℓ_D, with drag length ℓ_D = m_e / d₂ | the peak drag-to-thrust ratio is ≈ Π₁ when Π₁ ≪ 1 (the acceleration run is about L/2) |
| Π₂ | u_c / U_reach, with crossover speed u_c = d₁ / d₂ | which drag term the arena can resolve; linear skin friction dominates streamlined bodies at pool Re ~ 10⁵ |
| Π₃ | τ_max / σ_force; continuous-time form Π₃,eff = Π₃ √(t₀/Δt) (MVE-Q3, D0023) | noise level |
| Π₄ | T √(τ_max d₂) / m_e | time budget in natural time units |
| Π₅ | R_min / W_A, with minimum turning radius R_min (or minimum controllable speed) over arena width W_A | binding for torpedo AUVs without hover thrusters |

- **Noise and target scaling (MVE-Q3, D0023).** With force-noise std σ_f at sample interval Δt and time unit
  t₀ = m_e/√(τ_max d₂), the nondimensional acceleration-noise intensity is q = (Δt/t₀)/Π₃², and every relSD scales
  exactly as √q. So in 1-DOF relSD = g(Π₁, κ, Π₄)/Π₃,eff exactly, and the readiness target r* is absorbed: the
  feasibility boundary is the level set g = r* Π₃,eff. The group that enters the dynamics is κ = u_c/U_term with
  U_term = √(τ_max/d₂); Π₂ = u_c/U_reach is derived from it, because U_reach depends on Π₁.
- Checked orders of magnitude (G0 R4): ℓ_D ≈ 19 m for REMUS, 0.22 m for Epsilon, 0.14 m for BlueROV2 Heavy.
- For 1-DOF quadratic drag, the nondimensionalised ODE is parameter-free, so 1-DOF collapse is exact and is **not** a
  finding (R16).
- **[conj] (H2).** In coupled 3/6-DOF truth with linear and quadratic drag, disturbances and allocation, a small set of
  groups (≤ k) explains ≥ 90 % of the variance of log relative-SD across families.
- **[conj] (H7 link).** The value of a learned or CFD prior per mode is predicted by that mode's C1 deficit (the
  directions the arena cannot excite), and is concentrated there.

## 3. Identifiability (rewritten per R3)
**Scale ambiguity [sketch, easy].** Without a force reference, (m_e, d₁, d₂, k_T) → c·(m_e, d₁, d₂, k_T) leaves every
output unchanged for every sensor suite, including DVL. The identifiable combinations are ratios to m_e (or to the
thrust gain): k_T/m_e, d₁/m_e, d₂/m_e.

Absolute values need a **scale anchor**:
- a bench or bollard thrust calibration;
- known net buoyancy in heave;
- BG restoring in roll/pitch with weighed mass;
- a weighed mass plus an added-mass prior.

The C1 information object (§2) is written in these ratios (MVE-Q3, D0023).

Controllers need B·T/M and M⁻¹D, i.e. the ratios. This favours the control-ready objective, and the model card
reports anchors explicitly.

**Case P (position fixes + IMU).** Velocity is observable. Structural identifiability of the ratio set follows from
regressor rank. Practical identifiability depends on the fix rate, latency and lever arm.

**Case I (IMU + pressure + compass; no position) [conj, to check with StructuralIdentifiability.jl / STRIKE-GOLDD
before any statement].**
- The information lies in **transients**: at steady state the accelerometer sees only bias. Identifiability
  conditions are stated on the number of distinct transients and the velocity range covered.
- u and u|u| are independent on any positive-speed interval, so separating d₁ from d₂ does not need reversal.
  Reversal helps for asymmetric drag and for bias.
- The practical result to quantify is the time over which bias random walk q_b leaves the velocity error tolerable
  (∝ t^{3/2}). It depends on IMU grade.
- Safety cannot be enforced in Case I without a localisation model. The arena safety monitor uses estimated position
  with its uncertainty, and a wall-ranging sonar is a sensor option (R14).

**Closed loop [known; Forssell & Ljung 1999].**
- Direct LS is biased under feedback without external excitation.
- Per-segment tests check: external excitation, i.e. whether the setpoint or reference varies independently of the
  noise (instrument available); a known controller; controller switching.

**Thrust from command [known; Söderström 2007].** An errors-in-variables problem. Voltage is an input where logged
and a latent drift otherwise. Advance-ratio dependence is included.

## 4. Vehicle-informed adaptive characterization (C2, RQ2; re-centred per owner, 2026-12-01)
**Question.** Generate and adapt the characterization sequence from the vehicle description and the data so far, to
minimise water time to readiness.

**Design objective [def].** The expected reduction in E[R] ≈ ½ tr(H_R Σ) + ½ bᵀ H_R b. The terms come from:
- Σ: the posterior over the identifiable combinations φ;
- b: the bias term, from a structure ensemble or a discrepancy GP (Box & Draper 1959 [verify]; Pronzato & Pázman);
- H_R: from the deployed control architecture, obtained by differentiating the closed loop.

**What the vehicle description contributes, and each part is a design input that is tested (H3, H11, H12):**
1. **Priors with covariance.** Geometry, L0–L2 and CFD supply priors. Directions the prior already pins down get
   little excitation; the design spends water time on what the prior leaves uncertain (H11).
2. **Allocation and actuators.**
   - B(α) and its null space: redundant layouts can excite parameters without net motion, using internal force
     patterns that are informative about per-thruster gains and the interaction with little displacement.
   - Steerable α: angle excitation.
   - Lag, deadband and voltage: excitation spectra placed to separate actuator dynamics from hydrodynamics.
3. **Controllability and observability.**
   - Underactuated directions are excited through coupling, e.g. torpedo sway through yaw.
   - Directions the sensor suite cannot observe (Case I, scale) are routed to anchors or priors, not to manoeuvres.
4. **Control architecture.** H_R differs for PID+FF, LQR and MPC. The design aims at what the user's controller
   needs (H12).

**Executable manoeuvre library [def].** Sequences are composed from parameterised primitives that are inherently
spatially bounded:
- spins and yaw sweeps;
- oscillatory multisines centred on a hold point;
- out-and-back runs;
- null-space thruster patterns;
- free decays from small perturbations;
- figure-eights sized to the arena.

The optimiser chooses the primitives, their amplitudes, frequencies and order. The same library is used for
human-executable recommendations ("spin left at 50 % for 20 s").

**Constraints are handled robustly, not as a research topic.**
- Primitive amplitudes are bounded so that, under the prior's worst case over Θ₀, the excursion plus braking stays
  inside the arena shrunk by a margin m.
- m covers positioning and fence error, i.e. fences may be unreliable.
- A return-to-centre primitive runs between segments.
- Boundary incidents are logged as a guardrail metric. No claim depends on precise boundary enforcement.
- What a bounded arena can reveal is answered by C1 as an information question, not by fence-keeping.

**Prior art the design must beat [known].**
- Morelli multisines.
- Receding-horizon D/A-optimal and MPC-X.
- Ljungberg dictionary design. Our primitive library is a dictionary too; the difference to be tested is
  vehicle-informed and control-aimed selection plus adaptation.
- Panetsos-style condition-number trajectories.
- Safe active GP.
- DAD-family amortized policies.

**Novelty targeted:**
- design inputs derived automatically from a vehicle description, and transferring across morphologies;
- allocation null-space excitation;
- prior-covariance targeting;
- control-architecture targeting;
- the same objective serving autonomous and human execution.

**Human variant.**
- Recommendations are primitives from the library.
- A simulated driver model executes them, with reaction delay, execution noise, partial compliance and skill levels.
- The estimator credits what was actually executed.
- The next recommendation is re-optimised from what was executed (H15).

## 5. Sensing realities and responsibilities (RQ3)
Nuisance parameters (latency, bias drift, lever arm and misalignment, dropout masks) reduce the information
available for φ through the Schur complement F_φφ − F_φξ F_ξξ⁻¹ F_ξφ.
- **[conj] (H13).** The predicted information loss from ignoring each nuisance ranks the measured regret penalty of
  ignoring it (rank correlation ≥ 0.7 *prov.*).
- **Allocation rule:** a responsibility belongs in the framework if ignoring it costs more than a stated fraction of
  ε. Otherwise it is documented as the user's pre-calibration.

## 6. Stopping and verdicts (C4, RQ4; rewritten per R5, R6)
**Parameter part (anytime-valid).**
- For equation-error with regressors chosen adaptively, self-normalised confidence ellipsoids (Abbasi-Yadkori, Pál,
  Szepesvári 2011 [verify]) hold uniformly over time, so optional stopping is safe.
- Map the ellipsoid through H_R: the worst-case regret over the ellipsoid is application-set stopping (Bombois;
  Annergren [known]).
- This applies directly in Case P. In Case I it holds only approximately, and is labelled so.

**Bias and model-form part.** An explicit allowance from structure-ensemble disagreement and conformal residuals on
held-out in-envelope manoeuvres. It is **not** anytime-valid, and is labelled so. False-sufficient rates are reported
stratified by tier, split and Π band.

**Stop "sufficient"** when the worst-case in-envelope regret over the ellipsoid plus the bias allowance ≤ ε.

**Verdicts (scored separately from TTR, R13.3):**
- **envelope**: §2, trivially valid;
- **information**: the §2 certificate;
- **futility**: the empirical slope of the stopping statistic.

**Ground truth for "infeasible" (R6).** Infeasible-true holds iff (i) the C1 bound at the true θ fails, or (ii) an
oracle-θ design with 10 × T_max fails. This reference is written into the analysis script before use. Every reported
verdict states whether it is an envelope or an information verdict.

## 7. Recharacterization (C7) [def]
- The old card is the prior.
- The change subspace comes from the change type: a payload changes mass, CG, inertia, added mass and drag; a
  failure scales or removes a column of B.
- The design targets that subspace.
- The comparator is the old card as prior with untargeted design (R16).

## 8. Assumptions register
| ID | Assumption | Where used | Check |
|---|---|---|---|
| A1 | Equation-error noise is approximately Gaussian at the stated floor | §2 bound, §6 ellipsoids | residual diagnostics; sub-Gaussian constant estimated |
| A2 | Garbling lemma conditions hold for the sensor suites used | §2 | proof + numerical check |
| A3 | The quadratic regret approximation holds near readiness | §4, §6 | compare with simulated regret |
| A4 | The disturbance process is stationary within a session | §2(ii), §4 | vary over a session in truth sims |
| A5 | Confined-water truth effects come from a mechanism different from the identifier's basis | T1, H9 | code review: separate implementations (R14) |
