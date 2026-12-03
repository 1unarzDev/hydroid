# CLID-AUDIT report (SOL-CLID at a7142a6)

**Verdict: CONFIRMED-WITH-QUALIFICATIONS.** The headline numbers are real. I found no leak of φ\*, M\* or regret into the refit. The effect holds on step references the method never flew. But it does not carry over to the figure-eight task, so this is a step-task result, not a general LS replacement.

## 1. Leakage

| Item | Result | Evidence |
|---|---|---|
| Truth parameters reaching the refit | **CONCERN, no material effect** | `sol_clid.py:58-71` builds the predictor's fixed constants from `cell.truth` (via `fit.py:197-215`). Most of these (kf, M_RB, B, delay) follow the study-wide "known by calibration" convention, which LS also uses (`run.py:241`). The exception is actuator lag: a per-seed truth draw (20% spread) that nothing in the protocol measures, and only CLID uses it. I reran with the nominal lag (0.05 s) on seeds 860–869: final regret 0.058 vs 0.053 stored, 10/10 ready at ε 0.1, difference −0.166 [−0.202, −0.130]. φ\*, M\*, truth-only Θ and regret never reach the refit: `refs()` and `perr` are computed after the loop (`:426-440`). |
| Card selection | **PASS** | `:309-312` keeps the refit only if its own loss is no worse than the start. DEV picked variant H using true regret, but only on seeds 800–819, which are disjoint from the confirm seeds. The plan was frozen before any confirm seed ran. |
| Validation realisations disjoint from the regret evaluator's | **PASS** | Validation flights draw from `[920000, seed, k, task]` (`:44,211`); the evaluator uses seeds 0–2 (`q1regret.py:81`). Both start from the task's fixed x0, with no initial-state draw. |
| Validation task same as a scored task | **CONCERN** | The validation flight is the first 7.4 s of the exact scored step reference (`:180-184,213`): 74 of about 222 steps, roughly 63% of the move including peak acceleration and speed. It uses the same x0, the same step LQR settings and the same truth tier; only the current and noise draws differ. Step is half of the F1b suite and the whole T3 suite. |
| Measured trajectory from the truth sim, with sensor noise | **PASS (idealised)** | The flight runs on the F1b pool truth (`cell.T_exec`). The logged state is the true state plus the same white sensor noise the controller saw (`:214-218`). There is no bias, latency or dropout. |
| Matched water charges every flight | **PASS** | Every flight counts, including failed ones (`:400-413`), at 17.4 s each, charged at its own checkpoint (`sol_clid_analyze.py:52-66`). My independent recompute matches. |

## 2. Held-out tasks
I took the stored per-task regrets for the figure-eight, and rescored the stored cards for seeds 860–899 on two new step references on the cluster: step_b goes to (−0.2L, −0.15W, −90°) and step_c to (0.1L, 0.3W, 135°). As a check, rescoring the original step this way reproduced the stored regrets (max difference 0.003).

| Task (raw reference, matched water) | CLID vs LS final regret | Difference [95% CI] | Ready at ε 0.1 |
|---|---|---|---|
| step (the flown task) | 0.064 vs 0.350 | −0.285 [−0.318, −0.253] | 37 vs 4 |
| **eight (never flown)** | 0.076 vs 0.071 | **+0.005 [−0.021, 0.033]**, CLID better on 17/40 | 40 vs 40; time-to-ready ratio 0.75, so CLID is slower |
| eight, projected reference | 0.307 vs 0.284 | +0.023 [−0.015, 0.063] | 21 vs 24 |
| **step_b (never flown)** | 0.082 vs 0.395 | −0.312 [−0.349, −0.275] | 38 vs 6 |
| **step_c (never flown)** | 0.069 vs 0.403 | −0.334 [−0.372, −0.298] | 37 vs 3 |

The whole F1b suite gain comes from step. CLID generalises to new step references but not to the figure-eight. The station task was already dropped by the frozen task-selection rule (a controller with no model beats the oracle there), so it can't serve as a test.

## 3. Run-to-run variance (seeds 860–869)
All 10 reruns landed on different boxes from the stored runs.
- **CLID final regret:** 0.048 rerun vs 0.053 stored. The per-seed difference has median 0.006 and max 0.043.
- **LS:** the rerun matches the stored run to within 3e-6.
- **Readiness:** 10/10 ready at ε 0.1 in both. Final regret ≤ 0.1 on 10/10 seeds in the rerun vs 8/10 stored.
- **Verdict:** holds, with difference −0.176 [−0.216, −0.137] and CLID better on 10/10 seeds. First-crossing times moved on 3 of the 10 seeds (seed 864: 839 s → 512 s).

## 4. Independent recompute (my code, 10,000-resample bootstrap)

| Statistic | Claimed | Mine |
|---|---|---|
| F1b final regret, CLID vs LS | 0.070 vs 0.210 | 0.0703 vs 0.2103 |
| F1b difference [CI] | −0.140 [−0.161, −0.119] | −0.140 [−0.161, −0.119], 40/40 better |
| F1b ready at ε 0.1 | 40/40 vs 6/40 | 40 vs 6 |
| F1b ready at ε 0.2 | 1.00 vs 0.95 | 40 vs 38 |
| F1b time-to-ready ratio (RMST), ε 0.1 / 0.2 | 1.69 / 0.94 | 1.69 [1.54, 1.85] / 0.94 [0.85, 1.05] |
| F1b projected reference: final regret; ready at ε 0.1 | 0.159 vs 0.253; 0.475 vs 0.05 | same; 19 vs 2 |
| T3 final regret; difference | 0.118 vs 0.500; −0.381 | 0.118 vs 0.500; −0.381 [−0.449, −0.307] |
| T3 ready at ε 0.1; RMST ratios | 20/20 vs 0/20; 1.83 / 2.01 | 20 vs 0; 1.83 / 2.01 |

One more thing the report doesn't say: "ready" is the first time regret dips below ε, not where it ends up. CLID's final regret is ≤ 0.1 on only 72.5% of F1b seeds (LS: 0%) and 60% of T3 seeds.

## Verdict
**CONFIRMED-WITH-QUALIFICATIONS.**
- **Holds:** the numbers, the absence of leakage, the result under reruns on other boxes, and step references never flown.
- **Qualifications:**
  - The result is specific to step tasks. There is no gain on the held-out figure-eight, and CLID is slower to readiness there.
  - The T3 result is step-only.
  - The readiness counts are first-crossing.
  - The predictor uses the truth's lag, though the ablation shows it doesn't matter.
- **Proposed wording:** CLID beats LS on point-to-point (step) tasks, including new references, but not on the figure-eight. It should not be adopted as the general deployed card until a figure-eight validation flight or the GEN-X replication shows otherwise.

**Cost:** 2.6 single-core job-hours on shared rented boxes, about $0.03 estimated, $0.10 upper bound (cap $0.60). The first campaign, hydroid-clidaudit-1, tripped on a bug in my own held-out scoring code (KeyError 'sp', incident #235) after only canary plus three ~1-minute failed jobs; I fixed it, cancelled -1 and reran everything as **hydroid-clidaudit-2**, so the campaign name differs from the brief. All 61 jobs finished, none failed.

Files are in `/home/lunarz/hydroid/docs/experiments/CLID-AUDIT/`:
- results.json
- provenance.json
- diagnostics.json
- verdict_proposal.json
- scripts/
  - recompute.py
  - analyze_audit.py
  - clidaudit_runner.py
  - submit_audit.py