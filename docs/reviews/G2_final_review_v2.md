# Independent review of framework_v2 (adversarial, T-RO/RA-L level; 2026-12-02). Recommendation: MAJOR REVISION.
Checked 26 claims vs REPORTs (~12 vs raw data; drift recomputed). Most numbers match exactly; problems are selection,
dropped qualifiers, and a thesis partly contradicted by own evidence.
Key issues:
1. Title/thesis "not data quantity" over-reaches: STRUCT-SEL readiness data-limited (0/20 any selector); with 894 s of
   protocol data augmented class 1.292 ≈ base 1.287 (prior 1.49); protocol_ls regret 2.53 → 0.20 from 300 → 900 s;
   no budget-extension experiment.
2. Selective reporting: drift "every run lost it" true on seeds 200–219 only (seeds 0–19 ceiling 9/10; 21/22 overall);
   headroom at ε 0.2/0.3 on F1b is 1.09 [0.75, 1.77] (none) while T3 highlights ε 0.2 (1.41) because ε 0.1 is 1.14.
3. Abstract's OE 4–7× is in-class (T0-like) simulation, contradicting "no headline from in-class truth"; torpedo
   1.2–2.4×; real D2 gain 9–13 %; EST-OE rov single-start not re-checked with multi-start.
4. "Physical constraints restore control" relies on PRIOR-CARD clamps (kr ≥ 0.2 card, M_dd ≥ 0.5 M_RB); minimal
   admissibility gives 29.6; step-MPC stays 3.43. On F1b the clamp binds on 2–4/4 thrusters → every F1b design arm is
   LS + prior clamps (headroom/drift may interact with clamp) — needs ablation.
5. Regret reference inconsistent: arms sanitized, M* raw; constrained base beats M* on T3 (−0.225) → M* not a ceiling;
   Eq.(1) clipped but signed floors reported; clipped fraction protocol_ls 0.15 vs ≤ 0.05 others (favours winner).
6. Drift statistic: single checkpoint > ε, no hysteresis/noise floor; marginal excursions; mechanism stated as fact but
   untested (claims_trace marks interpretation).
7. Undisclosed post-hoc: C4 H_R rescale after torpedo look; 20-s block length (0.845 vs default 0.796); K9 sidestepped.
8. STRUCT-SEL ranking "exact" only on 11/20 seeds (eight 0.5, one −0.5); gain from 8/20 seeds (12 ties).
9. Unexplained discrepancies: base MPC floors 5.34/5.55, 7.02/4.23; F1B ROV MPC(M*) vs true +0.046 vs Q1-F1B 0.80.
10. Certificate: lost to Π rule, H1b failure omitted; labels from own optimiser (R6) unstated. CFD ROV Y_v = Y_uv = −32
   (check fit artefact; ROV lowest-confidence CFD).
11. Single family/arena/recipe; generalisations ("every failure has the same cause") overreach.
Missing (ranked): (1) budget extension 1800–3600 s (+u·v-exciting STRUCT-SEL) ~$0.5–1; (2) drift robustness + mechanism
(local); (3) F1b sanitization ablation ~$0.3; (4) regret-reference sensitivity (local–$0.2); (5) CORE-TTR (C3 effect on
TTR; required by goal) ~$1.5; (6) generality: second family, MPC, second arena, DEV vehicles ~$2–4; (7) baselines
Karras RLS, Panetsos, LMI physically consistent, DAD; (8) reconcile discrepancies (local); (9) one real pool trial.
Presentation: abstract too long (~25 numbers); wrong template; KM TTR figure missing; define signed regret; distinguish
"prior constraints" vs "admissible physics"; merge contributions; report OE wall-clock and space/energy/risk.
Honesty: mostly good (kills, negatives, corrections, REPRO reported); gaps listed in 2–5.
G1 items still open: vehicle-clustered bootstrap/DEV membership, Karras/safe-GP/DAD, MPC design waves, human-driver time,
space/energy/risk, clipped mass in paper, C3 effect on TTR, in-class estimation headlines.
