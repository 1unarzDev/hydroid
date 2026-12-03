# SOL-VGR2 report (worker "sol-a", 2026-12-02)

**Headline: with a sparse validation schedule, keeping the best-validating card beats LS-latest at matched water against the raw M\*.** The pre-registered rule says **SUPPORTED**. On CONFIRM (n = 40) the final deployed regret is:
- VGR 0.163 [0.149, 0.178];
- (i) LS-latest with all 900 s as design data: 0.200, so VGR − (i) = −0.037 [−0.053, −0.022];
- (ii) LS-latest on the same clock: 0.179, so VGR − (ii) = −0.016 [−0.028, −0.005].

**P(ready):**
- At ε 0.2 (raw), P(ready) is 0.80 against 0.55 for (i): +0.25 [0.10, 0.40].
- VGR is the first arm in this study with any ε 0.1 readiness at the end of the budget: 0.10 [0.025, 0.20], against 0 for both baselines.

**Three limits to state with the result:**
- **Projected M\*:** the effect over (ii) is not significant: −0.003 [−0.017, 0.010]. The effect over (i) still holds: −0.021 [−0.040, −0.004].
- **It only picks well at the end of the budget.** From about 280 s to 690 s the only validated card is the one at checkpoint 2, whose regret is about 40, and that card is deployed. As a result RMST at ε 0.2 (raw) is worse: 771 s against 425 s for (i).
- **(post hoc) The pick is the same card almost every time.** On 36 of 40 seeds VGR ends on the checkpoint-10 card (after the second bollard pull and the next primitive). VGR minus "always deploy checkpoint 10" is −0.001 [−0.005, 0.002]. Validation finds that card without using the truth, but on this stream a fixed rule would do the same. Part of the gain over (i) is also just stopping design data earlier: (ii) − (i) = −0.021 [−0.027, −0.016].

**Proposed verdict:** valid. S1b is supported as an end-of-budget selector under the raw M\*, with the three limits above.

**Setup.**
- **Pre-registration:** the plan and its sha were committed alone in df834e4, before any sparse-schedule analysis. The DEV-selected schedule was filled in and committed alone in 0bc47c2; `sha256sum -c` passes.
- **The plan was written after the SOL-VGR results were known**, as it says itself.
- **Same everything else as SOL-VGR:** the runner, the L1 validation set (step prefix 0.33, 2 realisations, 34.8 s per round) and fresh realisations.
- **Schedule rule:** validate at the scheduled checkpoints, plus one forced validation at the last checkpoint that can still be validated in budget. This uses a one-checkpoint lookahead into the fixed protocol_ls sequence, which is declared.
- **Code:** `hydroid/est/sol_vgr2.py`.

## DEV (seeds 800–819; SOL-VGR DEV artifacts reused, no new compute)
- **Schedule mean final raw regret:** post_bp 0.147 (3 validations), every3 0.149, every2 0.152, every4 0.166, pre_bp 0.178. post_bp was selected.
- **Kill rule passed:** VGR − (ii) was −0.025 [−0.042, −0.007].

## CONFIRM (seeds 940–979, 40 seeds, campaign hydroid-solvgr2-1)
Validations ran at checkpoints 2, 10 and 14 (one seed: 15). Design data reaches about 780 s, and total water used is about 884 s.

| Arm | Raw final regret | P(ready) ε 0.1 / 0.2, raw | RMST ε 0.2 raw | Projected final regret | P(ready) ε 0.1 / 0.2, proj |
|---|---|---|---|---|---|
| (i) LS-latest, 900 s design | 0.200 [0.185, 0.216] | 0.00 / 0.55 | 425 s | 0.255 | 0.00 / 0.15 |
| (ii) LS-latest, same clock | 0.179 [0.167, 0.192] | 0.00 / 0.70 | 458 s | 0.237 | 0.00 / 0.20 |
| VGR (post_bp) | 0.163 [0.149, 0.178] | 0.10 / 0.80 | 771 s | 0.234 | 0.025 / 0.40 |
| (iii) oracle | 0.145 [0.134, 0.158] | 0.125 / 0.90 | 458 s | 0.208 | 0.025 / 0.45 |

- **P(ready) at ε 0.2, VGR minus (ii):** raw +0.10 [−0.025, 0.225]; projected +0.20 [0.05, 0.35].
- **Drift (hysteresis):** at ε 0.2, 0 drifts in every arm under both references. At ε 0.1 (raw): (i) 2 of 5 crossers, (ii) 1 of 5, VGR 0 of 4.
- **Fixed realisations (secondary):** VGR − (ii) raw −0.015 [−0.027, −0.003]; projected −0.000.
- **Oracle gap:** oracle − VGR is −0.017 [−0.023, −0.013].
- **Diagnostics:** 40 of 40 seeds present, 0 non-finite regrets, 0 failed validation flights.

## Deviations
None against the plan. DEV reused the SOL-VGR DEV artifacts, as the plan states. The checkpoint-2 validation, of a card known to be poor, is part of the pre-registered post_bp schedule; it is what causes the bad mid-run deployment.

## Cost
About $0.06. The CONFIRM wave was 40 jobs plus the canary, 0 failed, 3.8 job-hours, needs.mem_gb 3. Crane spend went from $57.29 to $57.61 while other campaigns were also running, so $0.32 is a hard upper bound. The $0.50 cap was not reached. Locally, only the offline analysis ran (under 110 MB, under 3 minutes).

## Proposed decisions
1. Claim for the raw M\*: sparse validation-gated retention beats LS-latest at matched water. Final regret is −0.037 vs (i) and −0.016 vs (ii); P(ready at ε 0.2) is 0.80 vs 0.55; and it is the first arm ready at ε 0.1 at the end of the budget (0.10).
2. State the limits with that claim:
   - the effect over (ii) is not significant under the projected M\*;
   - it picks well only at the end of the budget;
   - on this stream it matches a fixed "deploy the post-bollard card" rule.
3. If S1b is pursued:
   - drop the checkpoint-2 validation to fix the mid-run deployment;
   - test on a second design stream where the stream's structure does not fix which checkpoint is best.

Files are in `/home/lunarz/hydroid/docs/experiments/SOL-VGR2/`: `results.json`, `provenance.json` (vehicle_set_hash ad3ff5fcccf06c95), `diagnostics.json`, `verdict_proposal.json` and `dev_results.json`. The plan files (`analysis_plan.json`, `plan_freeze.sha256`, `plan_frozen_confirm.sha256`) are committed. The code, `/home/lunarz/hydroid/hydroid/est/sol_vgr2.py` and `sol_vgr.py`, is uncommitted. The SOL-VGR files from the first task are unchanged in `docs/experiments/SOL-VGR/`.