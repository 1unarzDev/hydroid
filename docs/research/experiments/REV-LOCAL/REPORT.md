# REV-LOCAL report (worker "rev-local", D0063 R3; local only, nice 15, one process, MemAvailable 4–14 GB)
Inputs: stored Q2-F1B (seeds 0–19), C2B (200–219) and P3-T3 exploratory (400–419) per-checkpoint regrets, plus the cluster eval CSVs. Local recomputation: M* reference costs on all 40 F1b seeds, and the EST-OE rov logs (5). Outputs: results.json, provenance.json, diagnostics.json, stored_results.json, refscore.json, reconcile.json, raw/, scripts/. Stored ratios reproduce exactly (P1 1.43 / 1.33 / 1.14, C2 0.97, C2b 0.94).

## 1. Drift robustness
**Noise floor.** Regret evaluation is deterministic: variants 0–2 are fixed, so scoring the same card twice gives identical values. The relevant noise is from which 3 variants were drawn: σ = SD of the 3-variant regret of the φ* card over 3-of-12 draws (7 seeds) = 0.014 median, 0.023 max. I used σ = 0.023.

Counts are crossed / original single-checkpoint / hysteresis (> 1.5ε on ≥ 2 consecutive checkpoints) / noise floor (> ε + 2σ) / final-ready among crossed.

| ε | Arm | Seeds 0–19 | Seeds 200–219 | T3 400–419 | Pooled (60 runs) |
|---|---|---|---|---|---|
| 0.1 | ceiling | 10/9/5/7/4 | 8/8/7/8/0 | 3/3/2/2/1 | 21/20/14/17/5 |
| 0.1 | protocol_ls | 4/4/2/3/0 | 4/4/3/4/0 | 0 crossed | 8/8/5/7/0 |
| 0.2 | ceiling | 16/8/8/8/10 | 16/14/8/11/7 | 7/5/3/4/6 | 39/27/19/23/23 |
| 0.2 | protocol_ls | 19/13/0/2/11 | 18/10/0/5/11 | 0 crossed | 37/23/0/7/22 |

c2, c2_bias and c2b never or rarely cross (pooled at ε 0.2: c2 9/9/7/8/0, c2b 3/2/2/2/1).
- **Reading:** the ceiling's loss of readiness survives hysteresis (14 of 21 at ε 0.1).
- protocol_ls at ε 0.1 holds up on hysteresis 5 of 8, and 0 of 8 runs end ready.
- protocol_ls at ε 0.2 is entirely marginal: 0 of 37 hysteresis exceedances, and 22 of 37 end ready.
- "Every run lost it" holds only for ε 0.1 on seeds 200–219. The robust statement is: 14 of 21 ceiling runs and 5 of 8 protocol_ls runs lose ε 0.1 under hysteresis, and only 5 of 29 runs that reached ε 0.1 are still ready at 900 s (5 of 21 ceiling, 0 of 8 protocol_ls).

## 2. Mechanism check — NOT RUN (incomplete)
- Held-out prediction loss is not stored. The stored `perr` is parameter error, not prediction loss.
- The rerun script (scripts/local.py rerun: per-checkpoint regret, one-step acceleration NRMSE and open-loop velocity NRMSE on a fixed held-out primitive set) is written but was not executed. The local box was heavily loaded (load average ~50).
- Nothing is shown about whether prediction keeps improving while regret worsens. The claim must stay labelled as an interpretation.

## 3. Regret-reference sensitivity
**(a) Signed versus clipped regret** changes little.

| Ratio | ε | Clipped | Signed |
|---|---|---|---|
| P1, seeds 0–19 | 0.1 | 1.43 [1.19, 1.81] | 1.45 [1.20, 1.88] |
| P1, seeds 200–219 | 0.1 | 1.33 [1.10, 1.71] | 1.24 [1.03, 1.59] |
| C2 | 0.1 | 0.97 | 0.97 |
| C2b | 0.1 | 0.94 [0.88, 0.98] | 0.88 [0.77, 0.97] |
| C2 | 0.2 | 0.59 | 0.61 |
| C2b | 0.2 | 0.56 | 0.52 |
| T3, all ratios | — | identical | identical |

**Clipped fraction.**

| Arm | Final checkpoint (0–19 / 200–219) | All checkpoints (0–19 / 200–219) |
|---|---|---|
| protocol_ls | 0.15 / 0.15 | 0.11 / 0.13 |
| ceiling | 0.05 / 0.00 | 0.07 / 0.07 |
| c2 / c2b / c2_bias | ≤ 0.10 | ≤ 0.05 |
| any arm, T3 | 0 | 0 |

**(b) Sanitized M\* reference** (the same `model.sanitize` every arm gets; all 40 seeds; post hoc, because the ceiling's own rollouts used raw M\*):
- The kr ≥ 0.2·card clamp binds on M\* on all 40 of 40 seeds (1–4 thrusters).
- The reference cost changes: step +10 % (median), eight −18 %.
- The headline ratios change:

| Ratio | ε | Raw M\* | Sanitized M\* |
|---|---|---|---|
| P1, seeds 0–19 | 0.1 | 1.43 | 1.05 [0.94, 1.18]; ready 0.05 vs 0.15 |
| P1, seeds 200–219 | 0.1 | 1.33 | 1.05 [1.00, 1.14] |
| P1, seeds 0–19 | 0.2 | 1.09 | 1.61 [1.29, 2.15] |
| P1, seeds 200–219 | 0.2 | 1.26 | 1.13 [0.89, 1.51] |
| C2 | 0.1 | 0.97 | 0.97 |
| C2 | 0.2 | 0.59 | 0.92 |
| C2b | 0.1 | 0.94 | 0.985 |
| C2b | 0.2 | 0.56 | 0.75 [0.63, 0.87] |

- protocol_ls clipped fraction drops to 0.01; ceiling rises to 0.12.
- No arm's final regret is ≤ 0.1 except 1 ceiling run.

**(c) True-dynamics controller reference — not computed.** The headline recipe is LQR, and only an MPC true-dynamics controller (`mpc_true`) exists. LQR(M\*) versus `mpc_true` is dominated by the recipe gap (F1B report).

## 4. Discrepancies reconciled
**T3 MPC floors.**
- I recomputed exactly from the per-seed CSVs (the `q1b_analyze.paired` definition, which divides by the mean oracle cost): step MPC 5.547 (STRUCT) vs 5.337 (audit); eight MPC 4.226 vs 7.018. The P3-T3 Q1 wave gives 5.42 / 3.92.
- Hyperparameters, models and seeds are identical. LQR costs agree on 39 of 40 seed-tasks (to 1e-3). Between the two commits the only code difference is the NaN fix in `q1b_analyze.py`.
- MPC costs differ on 6–7 of 20 seeds. Every mismatch lines up with the boxes that ran the seed:
  - seed pairs run on boxes 63680980 ↔ 63691116/7 (and two other pairs): 0 of 26 differ;
  - seeds run on any other box pairing: 13 of 14 differ.
- **Cause:** machine-dependent float32 numerics, amplified by the nonconvex nonlinear-shooting MPC in near-unstable closed loops.
- Seed 419 on eight explains +2.83 of the 2.79 gap (J 8.16 vs 29.5). On step, seeds 412 / 405 / 418 explain −0.15 / −0.07 / −0.03.
- Not caused by tuning, seeds, sanitization or code version.

**F1B ROV +0.046 vs Q1-F1B 0.80** — different experiments, not a contradiction:
- **Vehicles:** F1B used the planar cards (hash efb11b65); Q1-F1B used GEN-V1 per-seed draws (b8d2f124).
- **Seeds:** 0–4 versus 100–119.
- **Tuning:** F1B ran untuned MPC (1, 1) for both M\* and true. Q1-F1B tuned each separately: M\* step (278, 16.9), eight (6.0, 1.39); true step (35.9, 1.62), eight (7.74, 3.0).
- **Effect on the denominator:** the untuned controllers cost J ≈ 0.84–0.87, about 20× Q1-F1B's 0.040 / 0.071.
- **Absolute gaps are similar:** step 0.039 vs 0.032, eight 0.039 vs 0.101.
- **Conclusion:** the relative difference is mostly the denominator.

## 5. OE multi-start on EST-OE rov logs (5 logs nearest the median: 413, 510, 314, 514, 312)
- **Start sets:** EE windows w11 / w25 / w51, one jittered start, and a nominal start that is oracle-informed. The fit is selected by `oe_nll`.
- **Single start reproduces** EST-OE to ≤ 3e-5 on 4 logs. Seed 514 gives 0.078 vs 0.075 stored (same cross-machine numerics as in §4).
- **Multi-start picks a different start on 3 of 5 logs, but φ_med changes by ≤ 1e-4.**
- **Wrong basins exist but lose on likelihood.** On 413, the w51 start gives φ 0.33 with a much worse nll, so it is not selected.
- **rov OE φ median (20 logs, 5 replaced): 0.0639 → 0.0640 (blind starts), 0.0639 (est.core auto).** Unchanged.

## 6. Headroom P1 = protocol_ls / ceiling by ε (RMST at 900 s, 95 % CI; stored, raw M\*, clipped)

| Tier | ε 0.05 | ε 0.1 | ε 0.2 | ε 0.3 |
|---|---|---|---|---|
| F1b 0–19 | 1.17 [1.03, 1.36] | 1.43 [1.19, 1.81] | 1.09 [0.75, 1.77] | 1.09 [0.77, 1.76] |
| F1b 200–219 | 1.08 [1.00, 1.23] | 1.33 [1.10, 1.71] | 1.26 [0.94, 1.80] | 1.28 [0.85, 2.12] |
| T3 400–419 | 1.04 [1.00, 1.11] | 1.14 [1.00, 1.33] | 1.41 [1.14, 1.88] | 1.38 [1.05, 1.94] |

Only ε 0.1 on F1b and ε 0.2–0.3 on T3 have a CI lower bound above 1. Everything is censoring-dominated at ε 0.05.

## Verdict summary
1. **Drift.** Survives hysteresis and the noise floor for the ceiling (14 of 21 pooled at ε 0.1) and for protocol_ls at ε 0.1 (5 of 8). It is marginal for protocol_ls at ε 0.2 (0 of 37). Only 5 of 29 runs that reached ε 0.1 are still ready at 900 s. Replace "every run lost it" with the pooled counts.
2. **Mechanism.** Not tested. Keep it as an interpretation.
3. **Reference sensitivity is material.**
   - Signed versus clipped: minor.
   - Sanitized M\* (the clamp binds on M\* in 40 of 40 seeds): P1 at ε 0.1 falls to about 1.05 on both seed sets, the ε 0.2 headroom becomes seed-set dependent (1.61 vs 1.13), and the C2/C2b deficits shrink toward 1.
   - The headroom headline depends on the reference choice and must be reported with both references.
4. **Discrepancies explained.** The T3 MPC floors differ because of cross-machine float32 MPC non-reproducibility (dominated by seed 419); F1B vs Q1-F1B is untuned vs tuned MPC on different vehicles and seeds.
5. **OE.** The multi-start re-check leaves the rov OE φ median unchanged (0.064).
6. **Headroom vs ε.** Table complete for all three tiers.

Incomplete: task 2, and task 3(c) by design. Provenance: `git_sha` at HEAD; the only additions to hydroid are new scripts under `docs/experiments/REV-LOCAL/scripts`; no commits.