# MECH-DRIFT report (worker "mech-drift", D0066, H9)

**Headline: the pre-registered rule gives INCONCLUSIVE at both ε. The proposed mechanism, that held-out prediction keeps improving while control regret worsens after readiness, is not supported.** In most drift runs, prediction loss got *worse* at the regret peak. Regret and prediction loss are weakly positively correlated within runs (0.28). The two arms behave in opposite ways. The mechanism is not formally contradicted either: ρ < 0.5 and the CIs are wide, with only 7–8 drift events per ε.

## What was done
- **Pre-registration.** `docs/experiments/MECH-DRIFT/analysis_plan.json`, committed alone as a6322d8 before any non-DEV run. It defines the decision label per ε and overall, and treats any ε with fewer than 5 drift events as inconclusive.
- **DEV check.** Seed 1000, protocol_ls, run locally (nice 15, 1 process, MemAvailable ~15 GB): 18 checkpoints, 116 s, finite losses.
- **Cluster runs.** Campaign `hydroid-mechdrift-1` on project crane: 40 reruns plus the canary, `needs.mem_gb` = 3, 41 of 41 done, 0 failed, submitted 18:57Z and finished 19:31Z.
- **Runner.** `hydroid/design/mechdrift.py`, uncommitted; a copy is in `MECH-DRIFT/scripts/`. It is the `rerun` logic from REV-LOCAL `local.py`, with the stored regrets and tuned h passed in `cells.json`.
- **Analysis.** `scripts/analyze.py`. Outputs are `results.json`, `diagnostics.json`, `provenance.json`, `verdict_proposal.json` and `raw/`, all in `docs/experiments/MECH-DRIFT/`.

## Reproduction
- Across all 40 runs: max |regret − stored| = 0.27 absolute and 0.82 % relative, so every run is within the 1 % tolerance.
- Checkpoint counts match on every run.
- Classifying drift on the stored regrets gives the same drift events and statistics as the rerun regrets.

## Primary: fraction of drift runs where open-loop NRMSE did not get worse (Δ ≤ 0 from first crossing to peak re-exceedance), Wilson 95 % CI

| ε | Crossed | Drift runs | Fraction not worse (open-loop) | One-step | Median Δ (open-loop) |
|---|---|---|---|---|---|
| 0.1 | 14 of 40 | 7 (5 ceiling, 2 protocol_ls) | 0.43 [0.16, 0.75] | 0.29 [0.08, 0.64] | +0.26 |
| 0.2 | 35 of 40 | 8 (all ceiling) | 0.25 [0.07, 0.59] | 0.25 [0.07, 0.59] | +0.55 |

By arm at ε 0.1: ceiling 3 of 5 not worse (0.60 [0.23, 0.88]); protocol_ls 0 of 2 (both got worse).

## Secondary: within-run Spearman ρ(regret, prediction loss) over all checkpoints, 40 of 40 runs used

| Prediction loss | Pooled median ρ [seed-bootstrap 95 % CI] | ceiling_ttr median | protocol_ls median |
|---|---|---|---|
| Open-loop velocity NRMSE | 0.28 [0.13, 0.52] | −0.25 | +0.69 |
| One-step acceleration NRMSE | 0.27 [0.10, 0.49] | +0.17 | +0.41 |

## Decision (as pre-registered)
- **ε 0.1:** inconclusive. Fraction 0.43 is below 0.6, and ρ 0.28 is not above 0.5.
- **ε 0.2:** inconclusive. The fraction of 0.25 is at most 0.3, but ρ 0.28 is not above 0.5, so the "contradicted" rule does not fire.
- **Overall:** inconclusive.

## Exploratory (not pre-registered as decisive)
- **protocol_ls.** Prediction loss and regret move together (ρ +0.69). When it drifts, its held-out prediction gets worse too. For this arm, drift is not a prediction-versus-control misalignment.
- **ceiling_ttr.** ρ is −0.25.
  - Its cards are open-loop divergent (open-loop NRMSE > 10, up to ~1e33) on 454 of 630 checkpoints, in 19 of 20 runs, often while regret is ≤ ε.
  - Open-loop held-out loss therefore does not rank control-ready cards. This supports "prediction fidelity is misaligned with control" (H9), but not the "keeps improving" wording.
  - For comparison, protocol_ls cards are divergent on 14 of 362 checkpoints (isolated spikes).
- **ρ after the first crossing, in drift runs only:** median −0.25 at ε 0.1 (n=7) and −0.12 at ε 0.2 (n=8).
- **Reference floors (median one-step / open-loop NRMSE):**
  - M\*_rich: 1.94 / 0.62.
  - φ\* mask: 1.30 / 0.50.
  - Arms: median open-loop NRMSE is 1.19 at t=0 and 0.92 at the end.
  - One-step NRMSE is above 1 even for M\*. The model class predicts truth accelerations worse than their SD (the F1b form error), so one-step NRMSE is a weak discriminator here.

## Deviations
1. **Runner change.** It sets non-finite one-step predictions to 1e3, the same treatment the open-loop predictions already got. No run actually needed it, as far as I know.
2. **Divergence not capped.** Finite open-loop blow-ups (~1e30) were not capped. The plan did not cap them, and rank statistics and the sign of Δ are unaffected by the magnitude.
3. **Study deadline.** The deadline was already in the past (02:34Z), so I did not run `research study set` again.
4. **Memory flag.** `needs.mem_gb` was added by patching `jobs.json` after the `submit --dry-run`, because `submit.py` has no `--mem-gb` flag. The bundle push and submit were then run by hand.
5. **Commit.** I committed the analysis plan as the brief asked, which overrides the README rule that workers never commit. No other commits.

## Proposed decisions (for the orchestrator)
- Remove "prediction keeps improving while regret worsens" as the mechanism of temporary readiness. Readiness loss is not explained by held-out prediction loss: it moves with it for protocol_ls and is undiagnosed for the ceiling.
- Keep H9's misalignment claim on STRUCT-SEL (D0057). Add the ceiling open-loop divergence as exploratory support.
- Spend no more on this unless a tighter CI is wanted. Rerunning the C2B seeds 200–219 (~$0.3) would roughly double the drift events.

## Cost
At most $0.31. That is the crane envelope change ($43.96 → $44.27) over the campaign window, which other crane work may share. Compute was 33,700 job-seconds (9.4 core-h, about $0.02 core time plus fixed per-box cost). The cap was $0.40, and there was no stall: completions started within 5 minutes.