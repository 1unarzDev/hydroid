# CTRL-EST report (worker "a-ctrlest", 2026-12-02)

**Headline: fitting for control does not get past the LS plateau on F1b.** The pre-registered rule says **BEATS_PLATEAU**, but that result is an artefact of how the rule charges time. H_R-weighted LS and band-pass prefiltered LS change nothing: final regret 0.189 and 0.187 against 0.187 for LS. Validated-cost selection passes the rule only on the water-charged clock. That clock ends its 900-s budget at checkpoint 9 (about 620 s of stream data), while LS is scored at 885 s. Compared with LS at that same checkpoint, the gain is −0.007 [−0.028, 0.012], which is nothing. On the free clock, selection picks EE at 900 s on 20 of 20 seeds, and EE is not a control-oriented estimator. My recommended reading is **no control-oriented gain**. The orchestrator should rule on whether the letter-of-rule verdict stands.

**Setup.** The plan is `analysis_plan.json`, committed alone as 483cf47 before any report-seed run.
- **Data:** F1b, seeds 600–619, protocol_ls stream, 900 s, Case P sensing, the same prior-informed constraints (`SANITIZE="prior"`). Runs are paired with the stored CORE-TTR LS/EE runs from hydroid-corettr-4.
- **(a) hr:** plain LS with row weights multiplied by (q/mean q)^γ, where q is the Rayleigh quotient of each row under the suite H_R for {step, eight} with LQR. H_R comes from C4-STOP `hr_suite.json` "rov" and was fixed in advance.
- **(b) pf:** plain LS on rows band-pass filtered with zero phase, per segment and per equation. The passband is [ω_lo/κ, κ·ω_hi], from the closed-loop eigenvalues of the prior LQR, which gives 0.18–41.8 rad/s. The upper edge is above Nyquist, so it is capped at 25.1 rad/s.
- **(c) val:** at each checkpoint, one 7.4-s in-pool LQR validation flight per card (step task, first 33%), with the same realisation for all four cards. The card with the lowest measured cost is picked; the truth is never used.
  - On the charged clock, each round costs 29.6 s of water. This is the primary for (c).
  - The free clock is a secondary.
- **Tuning:** on DEV seed 1000 only, γ=1 and κ=1 were chosen from {0.5, 1, 2} and {1, 2, 4}. On DEV, no arm beat LS (LS 0.238, hr 0.255, pf 0.234).

## Primary results
Paired seed bootstrap, 4000 resamples, rng 7, n = 20; ε = 0.1 unless stated.

| Arm | P(ready by 900 s) | RMST (s) | Final regret mean [CI] | perr900 median |
|---|---|---|---|---|
| LS | 0.45 [0.25, 0.65] | 750 [670, 830] | 0.187 [0.167, 0.208] | 1.21 |
| EE | 0.30 [0.10, 0.50] | 793 | 0.147 [0.127, 0.168] | 1.08 |
| hr (a) | 0.50 [0.30, 0.70] | 695 [596, 790] | 0.189 [0.165, 0.214] | 1.11 |
| pf (b) | 0.45 [0.25, 0.65] | 732 [638, 816] | 0.187 [0.165, 0.212] | 1.18 |
| val, charged (c) | 0.50 [0.30, 0.70] | 815 [746, 874] | 0.128 [0.108, 0.148] | 0.94 |
| val, free clock | 0.60 [0.40, 0.80] | 677 [585, 767] | 0.147 (= EE) | 1.08 |

**Paired comparisons against LS:**

| Arm − LS | Final regret diff [CI] | P(ready) diff [CI] | RMST ratio LS/arm [CI] |
|---|---|---|---|
| hr | +0.002 [−0.014, 0.014] | +0.05 [−0.20, 0.30] | 1.08 [0.95, 1.25] |
| pf | −0.000 [−0.008, 0.009] | 0.00 | 1.02 [0.95, 1.12] |
| val, charged | −0.060 [−0.085, −0.035] (better on 17, worse on 3) | +0.05 [−0.15, 0.25] | 0.92 [0.84, 1.01] |
| val, free clock | −0.040 [−0.055, −0.024] | +0.15 [−0.05, 0.35] | 1.11 [1.00, 1.25] |

hr and pf are both worse than EE: +0.042 [0.015, 0.065] and +0.040 [0.020, 0.057].

**Decision rule.** val_charged meets both BEATS conditions: its CI is below 0 and its P(ready) point estimate is higher. hr and pf are NO_GAIN. By the letter of the rule the verdict is **BEATS_PLATEAU**.

## Why the rule result is an artefact (post hoc, not pre-registered)
- **Unequal data.** On every seed, val_charged's last checkpoint within 900 s is k = 9, at about 620 s of stream time, right after the second bollard pull. LS regret at that checkpoint is 0.135, and it rises to 0.187 by 885 s.
- **Matched-checkpoint comparison at k = 9.** Means are LS 0.135, EE 0.276, hr 0.119, pf 0.128, val 0.128, and the best of the four 0.107. val − LS is −0.007 [−0.028, 0.012].
- **The rule has a flaw.** Charging validation water shortens the data stream, so the comparison is made at unequal amounts of data.

## Exploratory findings
- **Validated selection helps readiness, if validation water is free.** The free-clock selection is ready more often: 0.60, against 0.30 for EE (+0.30 [0.10, 0.50]). It picks whichever card dips below ε first.
- **Selection ranks the cards fairly well.** Spearman correlation between validation cost and true regret has a median of 0.80 (n = 348). The pick is the true best card 59% of the time.
- **The "plateau" is not flat.** Mean LS regret by checkpoint is 0.17 at about 420 s, 0.135 at 620 s, then climbs back to 0.19 by 885 s. More of the same data makes LS worse late in the run, which is consistent with the drift result.

## Diagnostics and deviations
- 20 of 20 seeds complete, with the same primitive stream as CORE-TTR on all 20. There were 0 non-finite and 0 failed validation flights.
- **The reproduction invariant missed.** The maximum absolute difference was 0.1035 (0.27% relative, seed 612, LS), above the 0.05 tolerance.
  - 15 of 20 seeds are bit-exact; the others differ by at most 0.008 apart from that one value.
  - This looks like float32/JAX differences across box CPUs, as in OE-SS. The stored values are used, as pre-registered.
  - My proposed status is valid with deviations; the README's "any failure ⇒ invalid" rule leaves this to the orchestrator.
- **hydroid-ctrlest-1 tripped.** Three jobs failed with FileNotFoundError because the H_R file was read from `docs/`, which is not shipped. I shipped a byte-identical copy, `hydroid/est/ctrl_est_hr_rov.json`, and reran as hydroid-ctrlest-2. No ctrlest-1 results are used.
- Exploratory analysis code (comparisons against EE, rank agreement, the matched checkpoint) was added to `analyze` after the results came in. The pre-registered statistics are unchanged.
- The 30-minute stall rule never came into play: the last job finished about 23 minutes after submission.
- Your orchestrator commit 7d49699 swept in an early 14-seed `results.json`. The working-tree file is now the final 20-seed version.

## Cost
About $0.05: 1.16 job-hours of measured work plus each box's fixed share. Crane spend went from $45.15 to $45.48 while other campaigns were also running, so $0.33 is a hard upper bound. The $1.50 cap was not reached.

## Proposed decisions
- **Paper:** add CTRL-EST as the identification-for-control baseline. H_R-weighting and prefiltering LS leave the F1b plateau unchanged. Validated selection mostly picks EE.
- **Paper:** do not claim that control-oriented fitting beats the plateau. Record the charged-clock flaw in the rule.

Files are in /home/lunarz/hydroid/docs/experiments/CTRL-EST/: analysis_plan.json (committed), results.json, provenance.json, diagnostics.json, verdict_proposal.json. Code is in /home/lunarz/hydroid/hydroid/est/ctrl_est.py and ctrl_est_hr_rov.json, both uncommitted.