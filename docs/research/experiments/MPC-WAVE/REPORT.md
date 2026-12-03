# MPC-WAVE report (worker "mpc-wave", 2026-12-02)

**Headline: not run. The clairvoyant ceiling (ceiling_ttr) with an MPC selection objective does not fit the 240-min per-job limit at 900 s, so the question is unanswered.** No report seeds (640–659) were run. analysis_plan.json is a draft only: never frozen, hashed or committed. No CIs are possible: there are no report-seed data, so there is no P1, readiness, RMST or drift result.

## Measured timings (cluster, DEV seed 1000, F1b ROV, Case P, prior clamps, Q1-F1B frozen MPC hyperparameters)
| Job | Wall time |
|---|---|
| protocol_ls, 900 s | **16.4 min**, finished, 17 primitives (the LQR job averaged 2.6 min in Q2-F1B) |
| ceiling_ttr, 5 candidates, 300 s, chunk 8 (stock code) | **> 175 min**, unfinished, cancelled |
| ceiling_ttr, 5 candidates, 300 s, chunk 1 | **> 80 min**, unfinished, cancelled |
| 900-s ceiling probes (5 and 3 candidates, chunk 1 and chunk 8) | cancelled at 80–90 min, well short of the projected run times |
| LQR ceiling, 900 s, for reference (Q2-F1B) | mean 9.0 min, max 14.4 min |

"Chunk" is the batch size of the regret evaluation. The stock code pads each single-variant call of the ceiling's objective to a batch of 8, which is about 8× wasted compute. I added an opt-in setting so the ceiling can use a batch of 1.

## Projection (ceiling cost grows with budget², so 900 s ≈ 9× the 300-s job)
- 900-s ceiling: more than 26 h at chunk 8, more than 12 h at chunk 1, and more than 7 h with 3 candidates at chunk 1. Every case is over the 240-min limit, and the ceiling cannot checkpoint mid-run.
- Minimum design (10 seeds): more than 75 job-h, about $0.2 at the core-hour rate or about $1.9 at the past hydroid rate. **Cost is not the binding constraint; the per-job time limit is.**

## LQR vs MPC: what the DEV data show (one seed, not analysed, not evidence)
On seed 1000, protocol_ls's LQR regret column reproduces the LQR plateau: 0.24 at 900 s, against about 0.19 before. Its MPC regret on the same estimated models is 4–12 at most checkpoints (6.24 at the end, prior 1.75, one transient hit of the 1e3 cap at 244 s). That suggests the MPC readiness picture could differ a lot from the LQR one, but n = 1.

## Deviations and process
- Local timing was abandoned because the shared machine was at load 95 on 20 cores.
- hydroid-mpcwave-dev-1 was refused at submit: a job of 2 h or more needs an expected-output declaration. Nothing ran.
- The shipped working tree also carried another worker's uncommitted GEN-X refactors (genprior.py, truth/f1b.py, truth/core.py). They should not change behaviour for the named vehicles, and the protocol_ls LQR column agrees.
- Code changes are opt-in switches; with defaults the code behaves as before. I did not rerun tests/test_design.py.
  - run.regret_q1 takes a recipe-hyperparameter override and an optional chunk.
  - cluster_runner.run_report takes a recipe_hyper cell key.
  - RolloutCeilingTTR takes an optional chunk.
  - New files: hydroid/design/mpcwave.py (cells, collect, analysis following the plan's rules) and hydroid/design/mpcwave_recipe_hyper_F1b.json.

## Options for the orchestrator (detail in verdict_proposal.json)
1. Add per-decision checkpoint/resume to the ceiling so one run can span several 240-min jobs. That costs about 75–120 job-h for 10 seeds.
2. A truncated-lookahead MPC ceiling. This is a weaker ceiling and would need its own DEV timing.
3. A hybrid: the ceiling selects on LQR (the existing 9-min job) and is scored on MPC regret. It is cheap but answers a different question.
4. A 300-s MPC ceiling. Each job fits the limit, but the result is not comparable with the 900-s LQR picture.

## Cost
About 11 job-h over campaigns hydroid-mpcwave-dev-2 and dev-3, roughly $0.03–0.3. The cluster has no per-campaign cost; crane stood at $57.59 of $85 when I stopped.

Files are in /home/lunarz/hydroid/docs/experiments/MPC-WAVE/:
- results.json (timings, projection and DEV values)
- provenance.json
- diagnostics.json
- verdict_proposal.json (proposed verdict: infeasible, valid false)
- analysis_plan.json (draft, not frozen)