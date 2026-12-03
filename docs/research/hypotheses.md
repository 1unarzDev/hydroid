# hypotheses.md: hypothesis register (revised after G0; see reviews/G0_replies.md)

state.md mirrors each entry's status in one line. Before G4 an entry may be edited, and each edit needs a
decisions.jsonl line. From G4 on, entries are superseded, never edited.

**Rules for every entry:**
- one falsifiable prediction with a direction and a margin;
- the strongest comparator;
- an objective-family metric;
- cells;
- kill rule;
- why it is not obvious.

Known principles are controls (§3).

**Notation:**
- **TTR**: water time to in-envelope readiness at ε, censored at T_max (per arena class, written in advance).
  Decision latency and resets count as water time.
- Report the restricted mean TTR, the Kaplan–Meier median and the readiness curve.
- **Δ** = TTR(comparator) / TTR(method).
- **Cross-vehicle CIs**: vehicle-clustered bootstrap. **Cross-family claims**: exact permutation tests over families,
  with per-family effects (no family-clustered bootstrap with fewer than 10 families).
- **Confirmatory tiers** for learning and generalization claims are T2 (Stonefish), T3-holdout (CFD force fields,
  anchors never used in training) and T4-coef (≥ 20 published coefficient sets). T1 is exploratory for those claims.

## 1. Premises (feasibility gates, not findings)
| ID | Measures | Go rule (prov.) | If it fails |
|---|---|---|---|
| P4 | **Readiness has dynamic range (MVE-0, run first).** Regret, per family × task × controller recipe, for the prior-only model, the ±25/50/100 % perturbed models, and the oracle-data model | in each kept family, ≥ 2 in-envelope tasks where prior-only regret ≥ 3ε and oracle-data regret ≤ ε/3 | tasks are dropped; if a family has none, report "feedback makes characterization unnecessary for X" and remove that family from the TTR claims |
| P1 | **Design headroom.** TTR(best fixed expert protocol) / TTR(oracle-θ design) for each of the three families, with bounded primitives | ≥ 1.3× in ≥ 1 Π band | C2 is killed; the contribution centre moves to C1/C4/estimation |
| P0 | **The arena binds** (sanity; trivially true for REMUS-class in small pools). The question it hands to H2 is *where in Π the transition happens* | — | — |
| P2 | **Generator realism.** Named vehicles fall inside the support. On CFD-validated vehicles, coefficient error is within the published spread. The generator's damping is claimed only as a plausible joint distribution | ≥ 5/6 inside the support, counting only vehicles with MEASURED coefficients not used to set any width (2026-12-01, D0022: published sets are mostly estimates; ambiguous references such as REMUS N_r|r| are scored per coefficient and excluded where unresolved) | fix the generator before C5/C6 claims |
| P2b | **Generator gaps do not change conclusions (added 2026-12-01, D0022).** The recurrent generator deficit (yaw/surge damping under-predicted vs measured sets; systematic per-family prior bias) does not change method rankings or verdicts: rerun Q1/Q2 key cells with a truth-only damping-shift stress layer (yaw ×3, surge ×3, prior unchanged) | method ranking Kendall τ ≥ 0.8 and readiness verdicts unchanged in ≥ 90 % of cells | the affected claims are restricted to the unstressed range, or the generator is fixed (L3) first |
| P3 | **T1 predicts independent tiers.** Method-ranking agreement between T1 and T2 (Stonefish) and T3 (CFD force fields) | Kendall τ ≥ 0.6 | headline numbers move to T2/T3 only |

## 2. Hypotheses
| ID | RQ | C | Claim (short) | Status |
|---|---|---|---|---|
| H1 | RQ1 | C1 | The certified bound predicts the achieved information, and its infeasibility verdicts beat the one-line Π rule within the hard band 0.3 ≤ Π₁ ≤ 3 | split 2026-12-01 (D0023) into H1a/H1b; 1-DOF predictive part failed (MVE-Q3) |
| H1a | RQ1 | C1 | The finite-horizon occupation-measure bound is valid (zero dominance violations vs random + optimised designs) and tight within log 2 per dimension; upgraded to a rounding-safe certificate | 1-DOF supported numerically (MVE-Q3), not yet certified; 3-DOF loose |
| H1b | RQ1 | C1 | In coupled multi-DOF cases (e.g. underactuated sway-through-yaw), the bound's infeasibility verdicts beat a fitted Π regression in 0.3 ≤ Π₁ ≤ 3 | untested (needs order ≥ 3 3-DOF via sparsity) |
| H2 | RQ1 | C1 | In coupled 3/6-DOF truth, ≤ k nondimensional groups explain ≥ 90 % of the variance of log relative-SD across families | draft |
| H3 | RQ2 | C2 | Vehicle-informed, control-aimed adaptive characterization reaches readiness in less water time than the strongest optimal-design and practitioner baselines (given the same H_R and primitive library), on unseen vehicles of every family | draft |
| H4 | RQ3 | C3 | Log qualification + Fisher-scored mining + completion beats naive-LS-on-logs-as-prior + our design, measured as a curve over log richness | draft |
| H5 | RQ3 | C3 | The core attributes error correctly to parameters vs model form: extrapolation manoeuvres are flagged and in-envelope coverage holds | draft |
| H6 | RQ4 | C4 | Anytime-valid application-set stopping keeps false-sufficient ≤ 0.12 on UNSEEN/T2/T4 and saves time over the best per-family/per-Π fixed budget | draft |
| H7 | RQ5 | C6 | The per-mode gain of a learned (and of a CFD) prior is predicted by the mode's C1 deficit | draft |
| H8 | RQ5 | C6 | On unseen families the fallback keeps the hybrid within 5 % of per-vehicle, **and** keeps ≥ 50 % of the in-family gain (false fallback ≤ 0.2) | draft |
| H9 | RQ6 | C3 | Structure-adequacy test: power ≥ 0.8 at false alarm ≤ 0.1, at effect sizes pre-registered from the literature | draft |
| H10 | RQ7 | C7 | Targeted re-design after a change beats old-card-as-prior + untargeted design in TTR | draft |
| H11 | RQ2/RQ5 | C2/C5 | CFD-informed design (prior covariance from CFD, so the design targets what CFD does not pin down) shortens TTR versus an L0 prior; value is reported per CPU-hour of CFD | draft |
| H12 | RQ2 | C2 | Design conditioned on the deployed control architecture and actuation (H_R from the right controller, allocation null space, steerable α) lowers regret versus design with H_R from the wrong architecture | draft |
| H13 | RQ3 | C3 | The Schur-complement prediction ranks the regret penalty of ignoring each sensor error (rank correlation ≥ 0.7 *prov.*) | draft |
| H14 | RQ6 | C3 | Symbolic or sparse structure discovery beats Fossen + GP residual on extrapolation-task regret when the truth has non-Fossen terms, and does not lose in-envelope | draft |
| H15 | RQ3 | C2/C3 | Hybrid manual–autonomous (recommendations to a simulated driver) reaches readiness in ≤ 1.3× *prov.* the autonomous TTR and far below unguided manual driving | draft |
| H16 | scale | C8 | Compute and water time to readiness scale sub-linearly in the number of thrusters and polynomially in parameter count, from 3-DOF to 6-DOF; the learned components' value grows with corpus size (scaling curve) | draft |

### Entry details (summary; margins prov. until G4)
- **H1**
  - **Prediction:** the median per-dimension gap log(bound / achieved)^(1/p) ≤ log 2, and AUC within 0.3 ≤ Π₁ ≤ 3 ≥ 0.85.
  - **Comparators:**
    - the Π-rule verdict;
    - the "k vehicle lengths" heuristic;
    - the CRB of the best expert protocol.
  - **Kill rule:** the SDP does not beat the Π rule. The SDP is then retained only as a certificate, and that is
    stated.
- **H3**
  - **Comparators** (all receiving the same H_R, at equal δ_s):
    - Panetsos-style condition-number trajectories;
    - Karras 2019 online RLS with collision avoidance;
    - receding-horizon D-opt/A-opt;
    - Morelli multisines;
    - safe active GP;
    - a correctly specified myopic Bayesian EIG design.
  - **Prediction:** Δ ≥ 1.3 *prov.* on ID-test and UNUSUAL, and ≥ 1.1 on UNSEEN-FAM.
  - **Ablations, each removing one vehicle-informed input:**
    - no prior covariance (H11);
    - no allocation null space / steering;
    - D-opt in place of H_R (H12);
    - no adaptation (best fixed sequence from the same library).
  - **Kill rule:** Δ < 1.1 against the best baseline on ID-test.
  - Boundary incidents are reported as a guardrail only.
- **H4**
  - **Logs:** generated from mission profiles whose input statistics are fitted to the public BlueROV2 logs. Reported
    as a curve over richness.
  - **Prediction:** at median richness, new water time ≤ 0.7× the comparator's.
  - **Kill rule:** ratio > 0.95 at all richness levels.
- **H5:** truth adds a known unmodelled term.
  - **Prediction:** the discrepancy share assigned to model form ≥ 0.7 of the true share; coverage in-envelope is
    85–95 %; extrapolation manoeuvres are flagged with AUC ≥ 0.8.
- **H6**
  - **Comparator:** the best per-family/per-Π fixed budget tuned on DEV.
  - **Kill rule:** false-sufficient > 0.2 in any of UNSEEN/T2/T4.
- **H7** (headline for C6)
  - **Prediction:** pre-registered rank correlation between per-mode learned-prior gain and the C1 deficit ≥ 0.5
    *prov.*, on T3-holdout + T4-coef + Stonefish.
  - **Robustness:** a curve over the generator's perturbation magnitude, anchored at the published spread (~2×).
  - **Kill rule:** correlation ≤ 0.2.
- **H9:** effect sizes come from the literature (bank force vs distance, surface proximity). The candidate basis is
  generic (polynomials in 1/d), while the truth uses a different mechanism (method of images / BEM with a wall).
- **H11, H12, H13, H14, H15, H16:** margins are set after MVE-0/1. Each has an ablation in
  experiment_design §4.

## 3. Controls (known principles; positive controls)
| ID | Known principle | Source |
|---|---|---|
| K1 | Closed-loop LS without external excitation is biased | Forssell & Ljung 1999 |
| K2 | Thrust estimated from command biases damping (EIV) | Söderström 2007 |
| K3 | Zig-zag/turning trials give collinear coefficients | Yoon & Rhee 2003 |
| K4 | One-step conformal under-covers multi-step rollouts | LIT_C §3 |
| K5 | An application-oriented criterion beats D-opt on control cost (magnitude reported) | Hjalmarsson; Annergren 2017 |
| K6 | Integrating the model beats differentiating noisy position | Ridao 2004 |
| K7 | Zero-shot learned identifiers fall behind per-vehicle optimisation at convergence and out of distribution | Won 2026; Busetto 2024; Piga 2024 |
| K8 | Without a force reference only ratios to m_e are identifiable | theory §3 |
| K9 | Sandwich-free FIM intervals under-cover under misspecification | Pronzato & Pázman; A1 |
| K9b | **Trajectory-protocol misspecification control (added post hoc 2026-12-02, D0034, flagged).** FIM 95 % coverage of identifier-mask parameters from consecutive 40-s trajectory samples: in-class control ≥ 0.90 AND out-of-class truth < 0.85 | in-class 0.936, F1 0.436, F1b 0.438 (F1B) | if the in-class control fails, the protocol is invalid |

A failed control points to a pipeline bug, not a finding.
