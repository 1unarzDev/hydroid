# F1B-ADMIT report (worker "f1b-admit", 2026-12-02). Campaign hydroid-f1badmit-1. Cost about $0.05 at most (cap $0.80).

**Headline:** K9b passes on 20 fresh F1b ROV draws. The ROV eight task is admitted at the first look (20 fresh vehicles). Its identifier-class floor is 0.0021, 95 % CI [−0.0275, 0.0318], which is below ε/3 = 0.0333. The admission holds only at the nominal level: it does not survive the Bonferroni sensitivity check for the three planned looks, which I had pre-registered.

## Pre-registration
- The plan is `docs/experiments/F1B-ADMIT/analysis_plan.json`, sha256 4b46e087…2c6eda, stored in `plan_freeze.sha256`.
- I committed those two files alone as 535abb2, before any non-DEV run. The sha check passes and the plan has not changed since.
- DEV runs, none of them reported as results:
  - Seeds 9001 and 9002 for timing and memory: about 1 min per job, peak RSS 0.97 GB, so `needs.mem_gb` = 2.
  - A replication of Q1-F1B seed 100 (eight, LQR). It reproduced the frozen episode costs: oracle 5.991922 (identical) and oracle_mask 6.126078 against 6.126079.

## K9b (frozen thresholds: in-class ≥ 0.90 AND out-of-class < 0.85)
- **Setup:** ROV vehicles from `genprior.draw_truth("rov", rng([s,1,13]))`, seeds 700–719. The protocol is the exact F1B one: 40-s trajectories, n = 400, 5 % noise, mask class, 100k-sample pseudo-true. Each vehicle and arm got 50 reps, 1000 per arm in total.
- **In-class** (F1 restricted to the mask): FIM coverage 0.949. Across vehicles the range is 0.929–0.963, vehicle t95 [0.945, 0.953]. Sandwich coverage 0.948.
- **Out-of-class** (F1b defaults): 0.421, range 0.372–0.463, vehicle t95 [0.409, 0.433]. Sandwich 0.422, median misfit/noise 6.4.
- **Verdict: PASS.** It reproduces F1B (0.936 / 0.438) on fresh draws of the GEN-V1 vehicle.

## Eight-task floor (frozen Q1 rule, LQR at the Q1-F1B hyperparameters)
- **Setup:** fresh vehicles 720–739. Per seed, M* and oracle_mask are fitted from 20k F1b samples. d_s = (J(mask) − J(M*)) / mean J(M*), with a two-sided t95 interval.
- **Sequential rule:** blocks of 20 up to 60 vehicles. Admit if UB95 < ε/3. Stop for futility if the mean is ≥ ε/3. Drop eight if 60 vehicles do not admit it.
- **Look 1 (n = 20), eight:** mean 0.0021, CI [−0.0275, 0.0318]. UB 0.0318 < 0.0333, so **ADMITTED** and the rule stopped. Blocks 740–759 and 760–779 were not run.
- **Final CI as reported:** 0.0021 [−0.0275, 0.0318] on n = 20, from one look.
- **Optional stopping:** the decision used the nominal 95 % CI at a look that was one of up to three. The pre-registered Bonferroni interval (98.33 %) is [−0.0351, 0.0393]. Its UB of 0.0393 is ≥ ε/3, so the plan's flag applies: "admitted at the nominal level; not robust to the optional-stopping correction".
- **Still marginal:** the UB clears ε/3 by only 0.0015, much as in Q1-F1B (0.0329 [−0.000, 0.066] on seeds 100–119). The point estimate is lower on the fresh vehicles (0.002 against 0.033).
- **Other eight numbers (informational):** 60 % of seeds have d_s < 0. LQR prior regret is 1.48 [1.28, 1.67], above 3ε. Mean J(M*) is 4.32 and mean J(mask) is 4.33.

## Step floor (reported only; it does not drive the rule)
- Mean −0.082, CI [−0.172, 0.007]. The UB is below ε/3, so step stays admitted, and no flag applies.
- LQR prior regret 9.59 [8.63, 10.55]. No episodes were non-finite in either task.

## Diagnostics
- All 20 + 20 vehicles are present. 21 of 21 jobs done (canary first), none failed, none cancelled. No stall.
- 0.56 job core-hours on one rented Vast CPU box. The invariants pass.

## Deviations
1. The runner is a new, uncommitted module, `hydroid/bench/f1badmit.py`. It reuses the frozen functions `f1b_run.fim_coverage`, `TrajSampler`, `_in_class` and `q1_cell.eval_seedtruth`, `seed_models` without changing them. The shipped dirty hash is recorded in `provenance.json`.
2. `needs.mem_gb` was set by editing `jobs.json` after the dry run (the `stop/validate.py` pattern). `submit.py` is unchanged.
3. K9b was run on the ROV only. Cat and torpedo were informational in F1B and were not run.
4. Only the LQR floor was computed, because only LQR qualifies for ROV step and eight in Q1-F1B. This is stated in the plan.

## Proposed verdict
`valid: true`.
- **K9b:** passes on fresh draws, as a pre-registered replication of the post-hoc protocol.
- **ROV eight:** stays in the confirmatory claims at the nominal level, with the optional-stopping caveat attached.

## Files (`~/hydroid/docs/experiments/F1B-ADMIT/`)
- `analysis_plan.json`
- `plan_freeze.sha256`
- `results.json`
- `provenance.json`
- `diagnostics.json`
- `verdict_proposal.json`
- `k9b_raw.csv`
- `floor_raw.csv`
- `cells/wave1.json`

Runner: `~/hydroid/hydroid/bench/f1badmit.py` (uncommitted).