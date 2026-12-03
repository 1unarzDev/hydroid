# Review of "Model-Form Error, Not Data Quantity, Limits Control-Ready Characterization of a Marine ROV" (framework_v3)

**Recommendation: MAJOR REVISION.** Every change below can be made in the text, and no new experiment is strictly required. The numbers are in good shape: 25 of the 27 spot-checks match their sources exactly. The problems are with what the numbers are said to show:
- The readiness pipeline gets velocity measurements, and the paper does not say so.
- The OE "most faithful estimator" comparison does not support the "fidelity is misaligned" headline.
- The thesis wording does not fit the paper's own φ* result.
- Drift is pooled mostly from a clairvoyant arm whose objective selects lucky crossings.
- Two disclosure claims are false: "all headline numbers reproduce" and "every post-hoc choice is listed".

## 1. Summary
Simulation study of an ROV on two out-of-class truths: F1b, and the CFD-anchored T3. Models are judged by LQR regret relative to M*. Claims:
- more of the same protocol data does not reach ε = 0.1;
- readiness that is reached is lost again;
- OE, the in-class best, is never ready;
- a missing lift term makes least squares non-physical, and prior-informed clamps or the right terms repair it;
- control-validated structure selection beats selection by prediction;
- adaptive design and stopping rules fail.

The paper is honest about kills and negatives, and the claims trace is excellent.

## 2. Science

**(a) The thesis conflicts with the paper's own φ* result.** On F1b the best identifier-class parameters reach regret 0.013 (Q2-F1B diagnostics `phi_star_mask_lqr_regret_mean`). These are a least-squares fit, with the bollard anchor, to rich noise-free oracle data. The gate also requires a floor of at most ε/3.
- So on F1b the model class *can* be ready, and least squares *finds* that model given the right data.
- The plateau at 0.18–0.19 is therefore a property of the protocol's excitation distribution under misspecification (plus noise and clamps). It is not a limit of the class alone.
- The clairvoyant ceiling picks its data and reaches ε = 0.1 on 70% of seeds. That shows *which* data matters on F1b.
- "Better-targeted data do not help" was tested only on T3, with one u·v segment design.
- The defensible thesis is: "under model-form error, more of the same data converges to a pseudo-true model that is not ready; what is excited matters more than how much." The title and abstract currently read as "a richer class is needed", which is true on T3 but not on F1b.

**(b) The design pipeline uses velocity, and this is not disclosed.** `hydroid/design/sim.py` returns "Case P: velocity + IMU accelerations". The CORE-TTR plan confirms that LS and EE use "velocity + acceleration measurements (design Case P)".
- So every readiness, design and drift result assumes DVL-like velocity.
- The abstract and introduction frame the setting as "often without a Doppler velocity log", and the paper never says otherwise. This must be stated.

**(c) The CORE-TTR comparison is unfair and the "most faithful" label is wrong.**
- The paper says the three estimators were "fed the same protocol_ls data". They were not: OE got pose, heading and gyro only, while LS and EE got velocity plus acceleration.
- On F1b, OE's parameter error relative to φ* (`perr900_median`) is **2.28**, against 1.21 for LS and 1.07 for EE. OE is the *least* faithful to the best in-class fit there.
- The seed-601 diagnosis points the same way. OE leaves the surge gain at the prior (1.48), and the OE prior carries "2% relative class slack". That suggests a prior-dominated, under-identified fit, not "physical fidelity".
- So "fidelity is misaligned with control", as evidenced by OE, is not supported. The OE result shows an estimator that does not move off its prior without velocity sensing. Either rerun OE with the same sensors, or retract the "most faithful / physical fidelity hurts control" reading in the abstract, V-C, V-D and VI.

**(d) The drift evidence is confounded by the ceiling's objective.**
- 21 of the 29 crossing runs belong to the ceiling. It is clairvoyant on "the same noise stream the execution will use" (`baselines.RolloutCeiling`) and picks the primitive that minimises regret on that stream. Selecting noise-favourable crossings and then regressing to the mean is the obvious alternative explanation for its drift.
- protocol_ls plateaus at about 0.19. Its 5/8 hysteresis losses at ε = 0.1 (a 0.15 threshold) are consistent with fluctuation around that plateau. At ε = 0.2 it never loses readiness (0/37).
- σ = 0.023 measures variance across disturbance variants, not along-run estimation noise.
- The paper should name these alternatives next to the pending mechanism.

**(e) "Non-physical" is imprecise.**
- On the 10 base-class T3 seeds that are already admissible (positive gains, PD mass), the floor is still 7.5 (P3-T3 REOPEN). Non-physical gains explain the divergence, not the floor.
- The clamp M_dd ≥ 0.5 M_RB is itself weaker than physics (added mass ≥ 0 implies M ≥ M_RB).
- kr ≥ 0.2·prior is a prior bound, not physics.
- The clamps bind on M* on 40/40 F1b seeds. The reference model therefore lies *outside* the "physically plausible region" the Discussion says control needs.

**(f) Confirmatory versus exploratory.**
- The AUDIT report is headed "(D0057; ... not pre-registered)". It supplies the abstract's "prior-informed constraints ... restore control" on T3 and the constrained columns of Table II, yet it is absent from the post-hoc list.
- The REV-WAVES pre-registered reproduction check required a max abs diff below 1e-6. The paper reports "within 0.8%" without saying that criterion failed.

**(g) Baselines and generality.**
- No control-oriented estimator was tested, such as weighting the fit by control relevance (H_R or prefiltering) or fitting by in-pool validated cost. That is the obvious remedy the identification-for-control literature prescribes.
- One vehicle family, one arena, LQR only, and 20 seeds per set. This is scoped honestly in the Limitations.

**(h) Statistics.**
- The gate passes the eight task at a point estimate of 0.0329 with CI [−0.000, 0.066], whose upper end is twice ε/3. Report the CI.
- The headroom table covers 3 tiers × 4 ε values × several references without multiplicity correction. Acceptable now that P1 is demoted, but say so.

## 3. Clarity
- The abstract is much improved. Remaining issues:
  - "no run ready at the end" needs "at ε = 0.1"; at ε = 0.2, 65–75% are ready at the end.
  - "a CFD-anchored truth validated on SUBOFF": the *pipeline* was validated on SUBOFF, and the ROV CFD is the lowest-confidence case (about 30% model form).
  - "all headline numbers reproduce from raw data": REPRO predates v3, so none of the v3 headlines (REV-WAVES, REV-LOCAL, CORE-TTR) were independently reproduced.
- The contributions are clear. Contribution 1 cites drift as evidence for model form, although its mechanism is pending.
- Figures:
  - Fig. 1 (K–M) is good.
  - Fig. 2 is honestly captioned as the strongest seed set. Its bottom panel peaks at only 0.25 for protocol_ls, so its message is weaker than the text suggests.
  - Table II is dense but readable.
- The log shows TU/ptm font substitution under tectonic. Check that the IEEE Times font is actually used.

## 4. Required changes
1. **[must] Abstract, III, V-A, V-C.** State that the design and readiness pipeline uses simulated velocity plus IMU acceleration (Case P). Separate that from the DVL-free core claims.
2. **[must] V-C, Abstract, VI.** Correct "fed the same data": OE was given different sensors. Report the perr values (OE 2.28, LS 1.21, EE 1.07). Drop "most faithful" and "physical fidelity hurts control", or support them with a same-sensor rerun.
3. **[must] Title, Abstract, I, V-A, VII.** Reconcile the thesis with φ* = 0.013 on F1b and with the ceiling reaching readiness. Reword it as model form making the result depend on *which* data, not on quantity. Limit "targeted data does not help" to T3 and the one u·v design tested.
4. **[must] Abstract, I.** Restrict "all headline numbers reproduce from raw data" to the v2 numbers REPRO covered, or reproduce the v3 headlines.
5. **[must] V-K.** Add the AUDIT (D0057, not pre-registered) to the post-hoc list. Label Table II's constrained columns and the abstract's constraint claim as post hoc on T3; the F1b ablation is pre-registered.
6. **[must] V-B, Contribution 1, VII.** Give the alternative drift explanations (clairvoyant noise selection, fluctuation around the plateau). Stop using drift as evidence for the model-form thesis until MECH-DRIFT is in.
7. **[should] Abstract.** Add "at ε = 0.1" to the drift and budget claims, and say that at ε = 0.2 protocol_ls keeps readiness (0/37 losses; 65–75% ready at the end).
8. **[should] V-D, VI.** Define "non-physical". Note that admissible seeds still have a floor of 7.5, that the 0.5 M_RB bound is weaker than physics, and that the clamps exclude M* on 40/40 seeds.
9. **[should] V-K.** Disclose that the pre-registered reproduction tolerance (1e-6) failed: only 8/20 runs were bit-exact, and the rest differ by up to 0.8%.
10. **[should] V-A.** Report the eight-task gate CI [−0.000, 0.066].
11. **[should] Limitations.** Add the missing control-oriented-estimation baseline.
12. **[should] Abstract.** Say the CFD *pipeline* was validated on SUBOFF, and note the ROV truth's roughly 30% model-form uncertainty.
13. **[should] V-E.** Note n = 3 candidates for the within-seed Spearman, report the greedy search's 311 s of water per seed, and name the estimator used to fit the candidates (the REPORT mentions about 26 OE fits per seed).
14. **[should] V-J.** Say in Results, not only in the Limitations, that H1b (the multi-DOF certificate) was not supported.

## 5. Spot-checks

| # | Claim | Paper | Source | OK? |
|---|---|---|---|---|
| 1 | Budget plateau, protocol_ls (REV-WAVES) | 0.19 [0.17,0.20] / 0.19 / 0.18 [0.17,0.20]; paired −0.003 [−0.010,0.004] | same | OK |
| 2 | ε 0.2 still ready at end | 0.75 / 0.70 / 0.65 | same | OK (missing from the abstract) |
| 3 | Pooled drift at ε 0.1 (REV-LOCAL) | 14/21, 5/8; noise floor 17/21, 7/8; 5/29 still ready | 21/20/14/17/5; 8/8/5/7/0 | OK |
| 4 | Drift at ε 0.2 | ceiling 19/39, protocol_ls 0/37 | same | OK |
| 5 | Ceiling at 1800 s, seeds 500–519 | 0.70 [0.48,0.85]; 13/14 lost | same | OK |
| 6 | Drift vs clamps | 0.75 vs 0.50 | same | OK |
| 7 | CORE-TTR LS and EE | 750 [670,830], 0.45; 793 [703,866], 0.30; 0.95 [0.85,1.05] | same | OK |
| 8 | OE final regret | 1.97 [1.85,2.12], never ready | same | OK |
| 9 | "OE most faithful" | implied most faithful | perr900 median OE 2.28 vs LS 1.21, EE 1.07 | **Mismatch** |
| 10 | "Same protocol_ls data" | same data | OE: pose/heading/gyro; LS/EE: velocity + acceleration | **Mismatch** |
| 11 | T3 base floor | 7.50 [2.13,12.87], 10/20 diverge | same | OK |
| 12 | Constrained base floor | −0.225 [−0.32,−0.14] | AUDIT same; REOPEN −0.22 [−0.33,−0.11] | OK (two runs) |
| 13 | Minimal admissibility | 29.6 | 29.6 [13.2,45.9] | OK |
| 14 | Paired constrained base − aug | −0.092; 0.114; 3.09; 0.37 | same | OK |
| 15 | STRUCT-SEL | −0.157 [−0.279,−0.059]; 15/20; 52.2 s | same | OK |
| 16 | u·v waves | Y_uv −18/−25; 0/20, 0/19; −0.002 [−0.043,0.049] | same | OK |
| 17 | Headroom table (3 tiers × ε) | e.g. T3 1.41 [1.14,1.88] | same | OK |
| 18 | Sanitized M* | P1 1.05/1.05; C2 0.97; C2b 0.985 | same | OK |
| 19 | F1b clamp ablation | 83%, 59%; 238 / 1e3 cap; P1 1.10 [1.00,1.23] | same | OK |
| 20 | Prior-clamp reproduction | "within 0.8%" | pre-registered tolerance < 1e-6; 8/20 bit-exact | **Criterion failed, not disclosed** |
| 21 | Q1-F1B | 0.80 [0.66,0.94]; 1.42 [0.96,1.88]; floor 0.0329 | same; floor CI [−0.000,0.066] | OK (CI omitted) |
| 22 | Table I readiness | all cells | Q2-F1B REPORT | OK |
| 23 | K–M fractions | 0.50/0.20/0.05/0; 0.40/0.20 | fig_km_summary.json | OK |
| 24 | C4b | 0.84 vs 1.7–4.2; medians −0.016, −0.21 | same | OK |
| 25 | SUBOFF | −4.5%, −10.7%, +3.2% | same | OK |
| 26 | "All headline numbers reproduce" | all | REPRO covers v2 numbers only | **Overclaim** |
| 27 | "Every post-hoc choice listed" | listed | AUDIT is "not pre-registered" and not listed | **Mismatch** |

## 6. G2 items

| Item | Addressed? | Note |
|---|---|---|
| 1. "Not data quantity" over-reaches | Partly | The budget extension is a strong addition. The new framing still ignores φ* = 0.013 and the ceiling result (§2a). |
| 2. Selective reporting (drift, ε) | Mostly | Pooled hysteresis counts and the ε table were added. The abstract still omits the ε = 0.2 picture. |
| 3. In-class OE headline | Yes (new issue) | Removed from the abstract and labelled in-class. The new CORE-TTR OE claim brings in the sensor-mismatch problem (§2c). |
| 4. Prior-card clamps | Yes | Renamed and ablated. Remaining: AUDIT not flagged as post hoc; "non-physical" imprecise. |
| 5. Regret reference / clipping | Yes | Signed, clipped and sanitized analyses reported. |
| 6. Drift statistic / mechanism | Partly | Hysteresis and noise floor added, mechanism pending. Ceiling selection artefact not discussed; drift still used as thesis evidence. |
| 7. Undisclosed post-hoc choices | Partly | The listed items are disclosed; the AUDIT and the failed reproduction tolerance are not. |
| 8. STRUCT-SEL "exact" ranking | Yes | — |
| 9. Discrepancies | Yes | Cross-machine float32 MPC and the tuned/untuned denominators explained. |
| 10. Certificate / CFD Y_v = Y_uv | Partly | Certificate caveats are in the Limitations. The Y_v = Y_uv = −32 fit-artefact check is not addressed. |
| 11. Generalisation | Yes (scoped) | Single family, arena and recipe stated. |
| Missing analyses (1)–(5) | Yes | Mechanism pending. |
| Missing (6), (7), (9) | No (deferred) | Generality, baselines and a real trial are future work. Acceptable for a workshop. |
| Presentation (abstract, K–M, signed regret, OE wall-clock) | Yes | Space, energy and risk are noted as not reported. |
| G1 leftovers (human-driver time, manual pathway) | No | Stated in the Limitations only. |

## 7. The MECH-DRIFT slot
The hedging is adequate in V-B ("*Interpretation:* ... a direct test is pending") and in the Discussion ("its mechanism is still pending"). It is not adequate in three places, which use drift as support for the model-form thesis without that hedge:
- Contribution 1 lists drift under "Model form, not data, limits readiness".
- The abstract's "Readiness that is reached is temporary" sits inside the model-form argument.
- The Conclusion's "readiness once reached is usually lost again" does the same, and "usually" holds only at ε = 0.1.

Add the alternative explanations from §2d next to the slot, so that a null MECH-DRIFT result does not undercut the paper.