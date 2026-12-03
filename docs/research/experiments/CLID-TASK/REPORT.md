# CLID-TASK REPORT (worker "sol-b", 2026-12-02)

**Headline: negative. The DEV kill rule fired, so there was no confirmation run.** Validating on the eight task and fitting a task-matched model (per-task or joint) did not give a significant gain on the figure-eight at matched water. Two variants came close on DEV:

| Variant | Eight final-regret difference vs LS [95 % CI] | Seeds better |
|---|---|---|
| ja (joint model, alternating flights) | −0.038 [−0.080, **+0.001**] | 10/20 |
| pta (per-task model, alternating flights) | −0.027 [−0.061, **+0.004**] | 10/20 |

The kill rule needed a CI upper bound below 0, so neither qualifies. I wrote the rule to `dev_rule.json` after submitting DEV and before reading any result. It is borderline, but it is a miss.

The step and step_b gains do replicate with the nominal-lag predictor. So this re-confirms CLID-AUDIT's wording: CLID helps point-to-point step tasks, not the eight.

**Method** (`hydroid/est/clid_task.py`, analysis in `clid_task_analyze.py`):
- **Stream:** the same protocol_ls stream, plain LS, F1b truth and frozen Q1-F1B LQR regret as before.
- **Refit:** the frozen CLID refit (λ_ls 1, λ₀ 0.01, wJ 0), with the **nominal card actuator lag (0.05 s)** in the predictor; the truth lag is never used.
- **Flights:** each scored task flies its own prefix flight (FRAC 0.33) with that task's LQR, synthesised from the LS card of the checkpoint. Step costs 7.4 s + 10 s and eight costs 11.0 s + 10 s. All flight water is charged.
- **Variants:**

  | Variant | Model | Flights |
  |---|---|---|
  | pt1 | per-task (step card from step flights only, eight card from eight flights only) | both tasks every checkpoint |
  | pta | per-task | alternating step / eight |
  | j1 | one joint model on both tasks' flights | both tasks every checkpoint |
  | ja | joint | alternating |

- **Held-out check:** step_b uses the CLID-AUDIT target (−0.2 L, −0.15 W, −90°) and is scored with the card that controls step.
- **Readiness:** reported two ways, as first crossing ("first") and as final regret ≤ ε at 900 s ("final").

**DEV results** (F1b 800–819, n = 20, 41/41 jobs; matched total water; paired bootstrap, 4000 resamples). Readiness is shown as first / final, so "0.9/0.7" means 0.9 by first crossing and 0.7 by final regret ≤ ε.

| Reference \| task | LS final [CI]; ready ε 0.1 | pt1 | pta | j1 | ja |
|---|---|---|---|---|---|
| raw \| step | 0.320 [0.271, 0.367]; 0.3/0.0 | 0.082 (−0.238 [−0.290, −0.178]); 0.9/0.7 | 0.126 (−0.194); 0.9/0.55 | 0.171 (−0.149); 0.6/0.25 | 0.162 (−0.158 [−0.190, −0.128]); 0.7/0.25 |
| **raw \| eight** | 0.102 [0.062, 0.142]; 0.9/0.5 | 0.102 (+0.000 [−0.063, +0.076]); 1.0/0.65 | 0.074 (−0.027 [−0.061, +0.004]); 1.0/0.65 | 0.151 (+0.049 [−0.053, +0.189]); 0.9/0.6 | 0.064 (−0.038 [−0.080, +0.001]); 1.0/0.8 |
| raw \| suite mean | 0.211; 0.1/0.0 | 0.092 (−0.119 [−0.154, −0.078]); 0.85/0.65 | 0.100 (−0.111); 0.95/0.6 | 0.161 (−0.050 [−0.099, +0.011]) | 0.113 (−0.098 [−0.129, −0.069]); 0.75/0.45 |
| raw \| step_b (held out) | 0.361; 0.35/0.0 | 0.088 (−0.273 [−0.326, −0.211]); 0.95/0.75 | 0.115 (−0.246) | 0.180 (−0.181) | 0.150 (−0.211 [−0.247, −0.181]) |
| proj \| eight | 0.316; 0.5/0.0 | 0.262 (−0.054 [−0.141, +0.050]) | 0.263 (−0.052 [−0.119, +0.008]) | 0.312 (−0.004) | 0.259 (−0.057 [−0.123, +0.006]) |
| proj \| suite mean | 0.259; 0.0/0.0 | 0.145 (−0.113) | 0.157 (−0.101) | 0.198 (−0.060) | 0.164 (−0.095) |
| proj \| step_b | 0.248 | 0.038 (−0.210) | 0.058 (−0.189) | 0.099 (−0.149) | 0.067 (−0.181) |

**What else the DEV data show:**
- **RMST ratio LS/arm on the eight, ε 0.1** (above 1 means faster than LS): pt1 0.76, pta 0.99, j1 0.73, ja 0.95. CLID is never faster to readiness on the eight.
- **Why the eight doesn't move:** LS is already close to ready on the eight under the raw reference (final 0.10; first crossing 0.9). The flight water costs stream data:

  | Flight schedule | Median validation water by 900 s | Median stream reached |
  |---|---|---|
  | both tasks every checkpoint | 307 s | 422 s |
  | alternating | 192 s | 667 s |

  That is why the every-checkpoint variants lose on the eight. The joint model trained on both tasks (j1) is worst on the eight.
- **Step and step_b:** gains are large and significant for every variant, under both references. With the nominal lag, the step result from SOL-CLID / CLID-AUDIT holds and now also passes the final-regret-≤-ε measure: pt1 ready at ε 0.1 on 0.7 of seeds against 0.0 for LS, and on step_b 0.75 against 0.0.
- **Selection:** no variant qualified on the eight, so none was selected and no confirmation plan was committed. Fresh seeds 980–1019 were not run.

**Diagnostics and deviations:**
- **Health:** 0 failed jobs, 0 non-finite regrets. 75 of 2064 refits (3.6 %) fell back to the start card.
- **Lag:** the predictor lag was nominal [0.05 × 4] on every seed.
- **No local runs:** under your local-load rule I ran nothing locally. A 3-primitive cluster pilot (hydroid-clidtask-pilot-1, seeds 800–801) checked the code before DEV.
- **Rule file:** `dev_rule.json` is written but not committed, because no confirmatory plan was needed. DEV-only also means there is no plan_freeze.sha256.
- **Stalls:** one straggler (seed 812, pt1/j1) took about 35 minutes. It finished inside the stall window; nothing was cancelled.

**Cost:** 7.3 job-hours across 41 DEV jobs plus the pilot. That is about $0.02 of compute plus per-box fixed shares; I estimate under $0.25 in total, against the $1.00 cap. Crane spend went from $59.37 to $60.89 in the window, but other studies were running too.

**Proposed:** verdict NEGATIVE (valid), under the DEV kill rule. Keep the CLID claim step-only. Task-matched validation does not give a significant eight gain. The near-misses (ja and pta, eight −0.03 to −0.04 with CIs just touching 0) are the only lead if you want to revisit.

Files are in `~/hydroid/docs/experiments/CLID-TASK/`:
- dev_rule.json
- results.json
- provenance.json
- diagnostics.json
- verdict_proposal.json

Code is in `~/hydroid/hydroid/est/clid_task.py` and `clid_task_analyze.py`; neither is committed.