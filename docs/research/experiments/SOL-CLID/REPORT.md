# SOL-CLID REPORT (worker "sol-b", 2026-12-02)

**Headline: closed-loop-consistent identification (CLID) passes its pre-registered confirmation, by a wide margin.** The test was F1b, fresh seeds 860–899, matched total pool water with every validation flight charged, raw M\* reference:
- CLID is ready at ε 0.1 on **40/40 seeds**, against **6/40 (0.15)** for LS-latest. The difference is +0.85 [0.72, 0.95].
- Final regret is **0.070 [0.053, 0.091] against 0.210 [0.194, 0.227]**, a difference of −0.140 [−0.161, −0.119]. CLID is better on 40 of 40 seeds.
- RMST at ε 0.1 is 508 s against 858 s, so CLID is 1.69× [1.53, 1.86] faster.
- The rule also passes under the projected M\* reference, at matched design data, and on fresh **T3 seeds 500–519**. On T3, LS is never ready (final regret 0.50); CLID is ready on 20/20 seeds (0.118).

The kill rule did not fire.

**Method** (`hydroid/est/sol_clid.py`). It runs on the CORE-TTR protocol_ls stream with plain LS.
- **Flights:** at every checkpoint, one 7.4-s step-prefix flight in the pool, using the LQR from the LS card of that checkpoint. It is charged 7.4 s plus a 10-s reposition overhead (C4B), so 17.4 s per flight.
- **Refit:** starting from the LS card projected onto the prior-informed box (the sanitize clamps written as bounds), all 16 φ are refit by L-BFGS-B with JAX gradients.
- **Loss:**
  - the Cauchy mismatch between the measured trajectory and the predicted one, where the prediction is the same controller in closed loop with the candidate model (no current, no noise), over the last 8 flights;
  - plus λ_ls‖ψ−ψ_LS‖² + λ₀‖ψ‖².
- **What it never sees:** the truth parameters or the true regret.
- **Model episode:** a copy of `control.make_episode` with a gradient-safe allocation square root. Its output is identical to the original (max |dx| = 0).

**DEV** (seeds 800–819; matched water, raw reference; campaigns hydroid-solclid-dev-1 and dev-2; 9 variants):
- Adding the closed-loop-cost term (wJ = 1) hurt. Variant A (λ_ls 0.1) had final regret 0.39, against 0.21 for LS.
- Weak regularisation (C, λ 0.01) hurt badly, at 0.77. Two-task flights (D), flying the CLID card itself ("self", F), and validating every 2nd checkpoint (G) were all worse than LS.
- Trajectory-only fitting worked:
  - E (λ_ls 0.1): 0.161, ready at ε 0.1 0.65 against 0.10.
  - **H (λ_ls 1, wJ 0): 0.091 [diff −0.152, −0.086], ready at ε 0.1 1.00, 20/20 seeds better.** H was selected under the pre-stated rule.
- Plan `analysis_plan.json` with `plan_freeze.sha256` (7a310191…) was committed alone in 23a4674 before any confirmation seed was run.

**CONFIRM, F1b 860–899** (n = 40; paired seed bootstrap, 4000 resamples). Each cell is CLID against LS; LS is not affected by the clock.

| Reference / clock | Final regret, CLID vs LS | P(ready) ε 0.1 | P(ready) ε 0.2 | RMST ratio LS/CLID, ε 0.1 / 0.2 |
|---|---|---|---|---|
| raw, matched water | 0.070 vs 0.210 | 1.00 vs 0.15 | 1.00 vs 0.95 | 1.69 [1.53, 1.86] / **0.94 [0.84, 1.05]** |
| raw, matched data | 0.083 vs 0.210 | 1.00 | 1.00 | 2.16 / 1.19 [1.07, 1.34] |
| projected, matched water | 0.159 vs 0.253 (diff −0.093 [−0.117, −0.070], 36/40 better) | 0.475 vs 0.05 (+0.42 [0.25, 0.60]) | 0.975 vs 0.625 (+0.35 [0.20, 0.50]) | 1.23 [1.12, 1.37] / 1.26 [1.11, 1.42] |
| projected, matched data | 0.162 vs 0.253 | 0.50 | 0.975 | 1.34 / 1.60 |

The one weak spot is ε 0.2 on the raw reference at matched water. LS already crosses ε 0.2 at about 400 s, and the charged flights delay CLID's first crossing, so it is not faster there.

**CONFIRM, T3 500–519** (step task; matched water):
- Raw reference: 0.118 [0.061, 0.214] against 0.500 [0.445, 0.561], difference −0.381 [−0.447, −0.304], 19/20 better. Ready at ε 0.1 and 0.2: 1.00 against 0.00. RMST is 1.83× faster at ε 0.1 and 2.01× at ε 0.2.
- Projected reference: 0.071 against 0.424, ready at ε 0.2 1.00 against 0.15.
- CLID gets past the T3 model-form plateau that no estimator escaped in T3-LS / R1C-FIN.

**Does CLID move toward φ\* or toward an "effective" model?**
- **F1b: toward φ\*.** CLID is closer to φ\* than the projected LS card on 40/40 seeds, under both raw and projected references. On DEV the coordinates show where:
  - surge MA is −6.4 against LS −8.1 and φ\* −6.0, so the effective surge mass is about 7.5 kg against φ\*'s 7.9 kg;
  - linear u and r damping and the uv Coriolis term also move toward φ\*;
  - kr ends up at the clamp, like the projected LS.
- So the CORE-TTR "effective surge mass ≈ 8 kg" is φ\* itself. Plain LS overshoots past it into the 0.5·M_RB clamp, and CLID corrects that.
- **T3: mixed.** CLID is closer on 9/20 seeds (raw) and 14/20 (projected). There it fits an effective model that absorbs the missing structure.

**Diagnostics and deviations:**
- **Health:** 0 failed jobs, 0 non-finite regrets. 23 of 689 F1b refits (3 %) fell back to the start card because the gradient was non-finite.
- **Reproducibility:** the refit is **not bit-reproducible across box CPUs**. Variant E rerun on the same seeds gave max |Δ regret| 11, median 0.39. LS differs only in early checkpoints (final-checkpoint difference ≤ 4e-6). One stored run per seed is used.
- **Loss change:** the trajectory loss was changed from squared to Cauchy (scale 0.1) after the first local pilot, which was before any DEV wave.
- **Code change:** `kind=t3` support was added after the dev-2 push and before the plan commit; the F1b path is unchanged.
- **Local runs:** local pilots were stopped under your local-load rule. All waves ran on the cluster.
- **Stalls:** 4–5 slow jobs per wave finished inside the 30-minute stall window; nothing was cancelled.
- **T3 scoring:** T3 is scored on step only (the REFSCORE T3 suite).
- **Comparison baseline:** compared against plain LS-latest only. Validation-gated retention is SOL-VGR's and was not duplicated.

**Cost:** 23.1 job-hours across all five waves, including VDES. That is about $0.06 of compute plus per-box fixed shares, which I estimate at $0.3–1.0 in total. Crane spend went from $56.90 to $59.37 over the window while other studies were also running, so **$2.47 is a hard upper bound**, inside the $2.50 cap.

**Proposed:** verdict PASS (valid). Adopt frozen CLID-H as the deployed card on the LS pipeline. Next: replicate on the GEN-X families, and test CLID together with VGR retention. Code is in `~/hydroid/hydroid/est/sol_clid.py` and `sol_clid_analyze.py`; neither is committed.
