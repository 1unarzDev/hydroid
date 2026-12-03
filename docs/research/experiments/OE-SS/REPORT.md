# OE-SS report (worker "oe-ss", 2026-12-02)

**Headline: RETRACTED.** I gave OE the same Case P velocity sensors as LS/EE. It is still never control-ready on F1b, and it is now the *least* faithful of the three estimators: median perr900 is 2.67, against 1.21 for LS and 1.07 for EE. The claim "the most physically faithful estimator is never control-ready" / "fidelity is misaligned with control" has no support. OE is worse on both fidelity and control.

**Feasibility: yes, with a small contained change.** No new numerics were needed.
- **New file `hydroid/est/oe_ss.py`.** It builds a log of the Case P velocity draws `ex["nu"]`: the exact noisy samples LS/EE were credited with, with sig_v = (0.01, 0.01, 0.005). OE outputs are u, v and r.
- **One pin row per unobservable state.** x, y and psi of each first-in-chain segment, and the gyro bias, are unobservable from velocity, so a unit row pins each at 0. These rows have no effect on phi.
- **`est/oe.py`:** `Problem.ST` is now a class attribute (4 lines changed).
- **`est/core_ttr.py`:** each segment also carries `nu` (1 line).
- **Not used:** the IMU acceleration channel is not an OE output, so OE gets a subset of LS/EE's data.

**Pre-registration.** `docs/experiments/OE-SS/analysis_plan.json` was committed alone as 0281cbc before any run on seeds 600–619. The DEV run was on Q2 seed 0, first 4 primitives, and LS reproduced the Q2-F1B regrets 2.33 / 4.93 / 1.144. The plan uses the same cells, seeds 600–619, protocol_ls stream, 900 s budget, checkpoints and chunks as CORE-TTR.

**Cluster run.** Campaign hydroid-oess-1: 40 jobs plus a canary, 0 failed, about 69 minutes wall time on rented boxes.

## Primary results
Paired seed bootstrap, 4000 resamples, rng 7, n = 20. LS/EE values are the stored CORE-TTR runs.

| Estimator | P(ready, ε = 0.1, by 900 s) | RMST ε = 0.1 (s) | Final regret, mean [CI] | perr900 median [CI] |
|---|---|---|---|---|
| LS | 0.45 [0.25, 0.65] | 750 [670, 830] | 0.187 [0.167, 0.208] | 1.21 [1.16, 1.37] |
| EE | 0.30 [0.10, 0.50] | 793 [703, 866] | 0.147 [0.127, 0.168] | 1.07 [1.04, 1.17] |
| OE-SS (velocity) | 0 [0, 0] (also 0 at ε = 0.2) | 900 (all censored) | 1.82 [1.72, 1.94] | 2.67 [2.59, 2.76] |
| OE, pose (CORE-TTR) | 0 | 900 | 1.97 [1.85, 2.12] | 2.28 [2.24, 2.34] |

**Paired comparisons:**
- **OE-SS − LS:**
  - final regret: +1.63 [1.53, 1.75]; LS/OE-SS ratio 0.103 [0.092, 0.115]
  - RMST ratio LS/OE-SS at ε = 0.1: 0.83 [0.74, 0.92]
  - perr median difference: +1.45 [1.31, 1.56]; OE-SS has the lower perr on 0 of 20 seeds
- **OE-SS − EE:** perr median difference +1.59 [1.50, 1.66]
- **OE-SS − pose-OE:**
  - final regret: −0.15 [−0.20, −0.11], slightly better
  - perr: +0.39 [0.32, 0.45], worse

**Decision rule.** OE-SS perr is not the lowest (2.67 > min(1.21, 1.07)), so the pre-registered rule gives **RETRACTED**. The regret part alone (+1.63 with the CI above 0) would also have met the other half of the SUPPORTED condition.

## Diagnostics
- 20 of 20 seeds complete; 0 OE failures across 308 refits.
- Chosen multi-start: nominal 140, prior 120, EE 48.
- Re-estimated measurement noise is 0.0084 / 0.0081 / 0.0045, close to sig_v. OE fits the velocity at the noise level, yet its parameters end up far from φ*.
- About 30% of fits end with a quadratic damping term at its sign boundary (u:u 73, v:v 17, both 2).
- `fit_quality` flags 100% of fits. These flags are spurious: they compare against the pose noise defaults.
- Wall time per refit: median 266 s, p90 621 s.

## Deviation
- **The reproduction invariant missed its 1e-6 tolerance.** LS/EE regrets recomputed on the boxes differ from the stored CORE-TTR values in 22 of 40 (seed, estimator) pairs. The largest gap is 0.039 absolute, at most 0.09% relative (median 7e-6). The primitive sequence and completion times are identical, perr differs by at most 9e-6, and phi by at most 2.7e-4. This looks like float32/JAX differences across box CPUs; the 1e-6 tolerance was too tight.
- **The verdict does not depend on it.** The analysis uses the stored values, as pre-registered, and recomputing with the box values gives the same verdict: perr medians 1.214 / 1.075 / 2.668, regret difference 1.633, RETRACTED.
- **Proposed status: valid with this deviation, for the orchestrator to rule.** By the letter of README ("any failure ⇒ invalid") it would be marked invalid.
- **Stall rule:** the plan's "cancel after 30 min without completions" was not tested, since the first job finished about 25 minutes after submission and none stalled.

## Cost
About $0.76: crane spend went from $44.28 to $45.04 while only this campaign was running. The $1.00 cap was not reached.

## Proposed decision
Retract "most physically faithful" and "fidelity misaligned with control / physical fidelity hurts control" from the abstract, V-C, V-D and VI. Keep: "OE, with pose or with velocity outputs, is never control-ready on F1b and has higher parameter error than LS/EE."

## Files
Under `/home/lunarz/hydroid/docs/experiments/OE-SS/`: `analysis_plan.json` (committed), plus uncommitted `results.json`, `provenance.json`, `diagnostics.json` and `verdict_proposal.json`. Provenance records git 0281cbc + dirty d24e1710, the F1b truth tier, vehicle-set hash b8d2f124c9c31274 and seeds 600–619.

The code changes are uncommitted: `/home/lunarz/hydroid/hydroid/est/oe_ss.py` (new; runner, cells and analysis), `est/oe.py` and `est/core_ttr.py`. Raw results are in `~/.cache/marine-runs/2026-12/hydroid/cluster/hydroid-oess-1/results`.