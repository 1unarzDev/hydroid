# BRIEF: hydroid paper (paper-loop, started 2026-12-02 10:55 CST)

Shared context for every writing, figure and review agent. Read this first. The coordinator maintains it.
Process: `~/PAPER_LOOP_HANDOFF.md` (the general paper loop). Paper dir: `~/hydroid/papers/paperloop/`.
The study is still running in another session (revision R1–R4, decision D0063). **Never edit anything outside
`~/hydroid/papers/paperloop/`** (no docs/, hydroid/, experiments/ edits; read-only everywhere else). Heavy compute
must use `nice -n 15` and ≤ 4 threads (the machine is shared).

## 1. What the study is
Study 11 "hydroid": automated system identification / hydrodynamic characterization of heterogeneous marine robots
(ROV, ASV catamaran, torpedo AUV) in a small pool (18 × 12 m arena), without DVL, from autonomous, manual or log data.
Goal anchor (`docs/goal.md`): minimise the water time needed for a **control-ready** model, judged by the
closed-loop regret of a controller synthesized from the model on the TRUE vehicle (not parameter error), on truth
tiers outside the identifier's model class.

Regret: R(M̂) = Σ_τ w_τ [ (J_τ(K(M̂); f_v) − J_τ(K(M*_v); f_v)) / J_τ(K(M*_v); f_v) ]⁺, M* = oracle-data model
(best rich-class model fitted to unlimited noise-free truth data). Ready at ε if R ≤ ε (ε = 0.10, frozen).
TTR = time to readiness (water time incl. decision latency + resets), RMST censored at 900 s.

Truth tiers: F1 (in-class, dev only), **F1b** (gate truth: cross-flow strip drag, thruster inflow loss/thrust
deduction, jet/Coandă, rudder slipstream, wall images, fluid memory, tether; rich-class residual 7.7 % ROV),
**T3** (ROV hydrodynamics replaced by RANS-CFD anchors, OpenFOAM k-ω SST, validated on DARPA SUBOFF),
**T4** (real public BlueROV2 logs, D1 tank + D2 BlueROV2 Heavy, two labs), T2 Stonefish (rankings did not transfer).

## 2. Evidence base (source of truth, in priority order)
- `docs/experiments/<ID>/REPORT.md` + `verdict.json` + analysis json; `docs/decisions.jsonl` (D0001–D0063);
  `docs/reviews/G2_final_review_v2.md` (adversarial review of v2 — MUST be addressed in the text).
- Previous draft `papers/framework_v2/main.tex` (+ `claims_trace.csv`, 93 traced claims, `refs.bib` 51 entries).
  Its numbers are verified (REPRO D0060) but its framing over-reached (see review).
- NEW revision evidence (pre-registered plans; analysis done by worker, orchestrator has not yet written REPORT /
  decision): `docs/experiments/REV-WAVES/analysis_rev.json` (+ `analysis_plan_rev.json`),
  `docs/experiments/REV-LOCAL/stored_results.json`, `reconcile.json`, `refscore.json`. Cite as REV-WAVES / REV-LOCAL.
  R1c (STRUCT-SEL with u·v-exciting primitive) and R4 CORE-TTR are NOT yet done → leave \pending{} slots.

## 3. Findings as currently understood (coordinator summary; verify against sources before quoting)
Tools (C3, C1):
- One estimation core (scale-free identifiable reparameterisation φ = M⁻¹[Θ|gains]; qualification; multiple-shooting
  output error with delay+lag, no DVL; closed-loop detector; one code path for design and logs; ModelCard + ROS 2).
  OE 4–7× more accurate than same-sensor EE on ROV/catamaran (IN-CLASS simulated logs → must be labelled so;
  torpedo only 1.2–2.4×). Qualification cuts φ error 2–4×. Real BlueROV2 logs (D1, D2): naive masses 1.6–2.9×
  published, traced to installed thrust ≈ 0.5 bench T200 curve (k = 0.48 ± 0.08, 0.59 ± 0.10); OE gains on real
  cross-bag prediction are modest (9–13 %).
- Arena information certificate: occupation-measure moment-SOS upper bound on Fisher information over finite horizon
  in the arena; exact-arithmetic certified, lag-aware, 1-DOF; Π-group feasibility predictor AUC 0.977/0.998; 3-DOF
  bound valid but arena-insensitive at order 3 (H1b not supported).
Using the tools on out-of-class truth (ROV, step + figure-eight tasks, LQR):
- (A) **Physical plausibility decides controllability.** Unconstrained LS under model-form error yields parameters no
  vehicle has (negative reverse thrust gains; too-small sway inertia). On T3 (CFD) the base class diverges in closed
  loop on 10/20 seeds; adding the CFD-revealed u·v lift terms (Y_uv, N_ur) or projecting onto prior-informed
  physical bounds restores control, while held-out prediction changes by 0.6 %. NEW (R2, F1b seeds 0–19): reverse-gain
  clamp binds at ~83 % of protocol_ls checkpoints (kr negative ~80 %), 3.2 of 4 thrusters; without the prior clamps
  no practical arm becomes ready (raw final median regret ≈ 10³; minimal projection 238) → the prior-informed
  projection is load-bearing for EVERY F1b design result. Must say "prior-informed constraints", not "admissible
  physics" (minimal admissibility projection does NOT fix it: T3 floor 29.6).
- (B) **More water does not buy readiness (R1, pre-registered reading rule → "model_form_supported").** F1b fresh
  seeds 500–519: protocol_ls mean final regret 0.187 (900 s) → 0.185 (3600 s); paired 3600−1800 Δ −0.003
  [−0.010, +0.004]; final-state ready at ε 0.1 = 0/20 at every budget. T3 seeds 440–459: protocol_ls ~0.43 flat.
- (C) **Readiness, once reached, is fragile.** v2 said "every run that reached ε lost it" (true only on seeds
  200–219; seeds 0–19 ceiling 9/10). Robust version (REV-LOCAL hysteresis rule: >1.5ε for ≥2 consecutive
  checkpoints): ceiling pooled ε 0.1: 14/21 crossed runs lose it robustly; protocol_ls's ε 0.2 drift is mostly
  single-checkpoint excursions (0 hysteresis). R1a: ceiling hysteresis re-exceedance 0.92 (900 s) / 0.93 (1800 s);
  only 1/20 ceiling seeds ready at 900 s final state despite 13/20 crossing. R2: drift does NOT depend on clamps.
- (D) **Adaptive design: headroom exists but information-based designs miss it.** Clairvoyant TTR ceiling vs tuned
  protocol_ls RMST ratio at ε 0.1: 1.43 [1.19, 1.81] (seeds 0–19), 1.33 [1.10, 1.71] (200–219), 1.87 [1.45, 2.68]
  (R1a, 500–519). Headroom is ε-dependent (ε 0.2/0.3 on F1b: 1.09 [0.75, 1.77], none) and clamp-dependent (raw 1.10).
  C2 (H_R-weighted information greedy) 0.97×/0.93×, C2b (readiness-aimed, posterior rollouts) 0.94× — both killed by
  pre-registered rules. Tuned least-squares practitioner protocol is the strongest practical method.
- (E) **Stopping.** Parameter-uncertainty stopping (C4) stops falsely (FIM: ROV 3/3, cat 7/7) or never (sandwich).
  In-pool validation stopping (C4b) never stops: readiness is RELATIVE to J(K(M*)), which the pool cannot observe
  (frozen bound 0.84 vs M*'s own validated cost 1.7–4.2). Envelope verdicts right 4/4 cat, 3/4 ROV.
- (F) **Relative decisions work.** Control-validated structure selection (STRUCT-SEL, T3 seeds 420–439) lowers
  deployed regret by 0.157 [0.059, 0.279] vs prediction-based selection; oracle-best class 15/20 vs 10/20; 52 s of
  validation water. Keeping the best-validated card helps median on 15–16/20 seeds (mean criterion missed). Caveats:
  no class ready on any seed (0/20); exact within-seed ranking on 11/20 seeds; gain from 8/20 (12 ties).
Unifying insight: a criterion computed inside the identifier's model class (fit, parameter covariance, in-class
predicted regret) is asked a question about the true vehicle; under model-form error it answers wrongly. What works
is (i) physical prior constraints, (ii) control-relevant structure, (iii) closed-loop validation for RELATIVE choices.
Absolute readiness certification in a pool remains open (reference cost unobservable).

## 4. Integrity rules (binding)
- Every number must trace to a source file; the paper keeps `numbers.tex` macros generated from source json where
  practical, and `claims_trace.csv`.
- Confirmatory vs exploratory vs post-hoc must be labelled once, clearly. Disclose: C4 H_R rescale after torpedo look;
  20-s block length chosen post hoc; K9b post hoc; T3 design wave exploratory; P3 formally not met; clamp dependence.
- Single family (ROV) / one arena / LQR for design, drift and stopping results; F1b and T3 are our own constructions.
- No real pool trial; no claim of real-world validity from simulation.
- Do not claim novelty for: optimal excitation for UUVs, automated tank sysID w/ collision avoidance, physically
  consistent added mass, SINDy for ships, identification-for-control principle, decision-oriented stopping.
- Previous negative results (C2, C2b killed; P2, P2b, P3, H1b, H6, H7 not met) are findings, report them as such.

## 5. Venue / format / author (coordinator default; owner may override)
IEEE journal style (`IEEEtran`, journal mode, two-column), target T-RO / RA-L-length long paper (~12–14 pp + appendix).
Author block: placeholder until owner confirms ("Anonymous / Author TBD"). Build with `tectonic`.
Tools available locally: tectonic, blender (/usr/bin/blender), matplotlib in `~/.cache/hydroid-venv/bin/python`
(set PYTHONPATH=~/hydroid, JAX_PLATFORMS=cpu), pdftoppm, ImageMagick. Geometry sources: `hydroid/gen/geom.py`,
`hydroid/gen/named.py`, `hydroid/cfd/geometry.py` (CFD hull geometry for SUBOFF / REMUS / catamaran / BlueROV2 frame).
