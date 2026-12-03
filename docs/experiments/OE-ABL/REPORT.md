# OE-ABL report (worker "oe-ablate", 2026-12-02)

**Headline: no factor rescues OE.** I toggled each factor alone from the OE-SS configuration on 12 fresh F1b ROVs (seeds 620–631). No arm brings OE's final regret within the LS 95 % CI, and no arm brings perr900 below LS.
- **Regret:** every OE arm ends at 1.91–2.22, against LS 0.198 [0.17, 0.23].
- **Readiness:** OE is never ready at ε 0.1 or 0.2 in any arm.
- **Trade-off:** short horizon and strong prior lower parameter error, but both make control worse.
- **Small effects:** long horizon, weak or no prior, and fixing delay/lag at the true values move regret by 0.02 or less.
- **Pre-registered answer: "none".**

On T3 (seeds 440–459), OE's final regret is 1.23 [1.14, 1.33] against stored T3-LS LS at 0.50 [0.40, 0.60]. OE is worse on all 20 seeds.

## Setup
- **Plan:** `analysis_plan.json` with its sha256 in `plan_freeze.sha256`, committed alone as a5480da before any non-DEV run.
- **DEV only:** F1b seed 0, where LS reproduced the Q2-F1B DEV regrets 2.33 / 4.93 / 1.144, and T3 seed 1000.
- **Runner:** `hydroid/est/oe_abl.py` (new, uncommitted). It uses the CORE-TTR protocol_ls stream, Case P velocity OE (OE-SS problem), 900 s.
- **OE checkpoints:** OE is refitted at the last completion before each of 300, 450, 600, 750 and 900 s. LS is evaluated at every completion.
- **Statistics:** paired seed bootstrap, 4000 resamples, rng 7.

## Per-factor results (F1b, n = 12 unless stated)
| Arm | Final regret, mean [CI] | Δ vs base [CI] | perr900 median [CI] | Δ perr vs base [CI] | P(ready) ε 0.1 / 0.2 |
|---|---|---|---|---|---|
| LS (grid) | 0.198 [0.17, 0.23] | — | 1.27 [1.19, 1.51] | — | 0 / 0.67 (every completion: 0.25 / 0.83) |
| base (OE-SS config) | 1.934 [1.75, 2.11] | — | 2.68 [2.58, 2.76] | — | 0 / 0 |
| h_short (seg 0.1 s, one-step) | 2.222 [2.02, 2.42] | +0.288 [0.25, 0.33] | 2.04 [1.99, 2.21] | −0.63 [−0.71, −0.52] | 0 / 0 |
| h_long (seg 3 s) | 1.917 [1.74, 2.09] | −0.017 [−0.03, −0.01] | 2.70 [2.62, 2.81] | +0.02 [0.01, 0.06] | 0 / 0 |
| prior ×0.1 (n = 11) | 1.957 [1.78, 2.13] | −0.016 [−0.02, −0.01] | 2.65 [2.58, 2.76] | +0.00 [−0.05, 0.06] | 0 / 0 |
| prior ×10 | 2.089 [1.90, 2.27] | +0.155 [0.13, 0.18] | 2.48 [2.45, 2.50] | −0.19 [−0.28, −0.09] | 0 / 0 |
| prior off | 1.912 [1.73, 2.09] | −0.021 [−0.03, −0.01] | 2.67 [2.58, 2.82] | −0.01 [−0.05, 0.07] | 0 / 0 |
| delay/lag fixed at truth | 1.933 [1.76, 2.11] | −0.000 [−0.01, 0.01] | 2.68 [2.57, 2.76] | −0.00 [−0.01, 0.01] | 0 / 0 |

- **Gap to LS:** base OE − LS is +1.74 [1.55, 1.91] in regret and +1.41 [1.12, 1.54] in perr. Every arm minus LS has a CI well above 0 for both.
- **Material effect:** five arms have a paired CI that excludes 0 (h_short, h_long, prior ×0.1, prior ×10, prior off). Only h_short and prior ×10 are sizeable, and both make regret worse.

**Diagnostics:**
- 0 OE failures in any arm.
- Estimated delay is 0.113 s against a true 0.096 s, and estimated τ is 0.029 s against a true 0.056 s. Fixing both at the true values changes nothing.
- h_short fits the velocity noise far below sig_v (0.0033 against 0.01), which points to overfitting through the disturbance knots.
- Median wall time per refit: base 276 s, h_long 379 s.

## T3 OE block (seeds 440–459, protocol_ls, 900 s, OE-SS config, n = 20)
- **OE:** 1.235 [1.14, 1.33], median 1.25, ready 0/20 at both ε. perr median 2.96, against 0.97 for LS.
- **Stored T3-LS LS:** 0.497 [0.40, 0.60], also 0/20 ready at ε 0.2.
- **OE − LS:** +0.74 [0.61, 0.86]; OE is better on 0 of 20 seeds.
- **Checks:** recomputed LS matches the stored T3-LS values to within 1.7e-5. 0 OE failures; median wall time per fit 638 s.

## Deviations
1. **OE checkpoint grid.** OE is refitted on a 150-s grid rather than at every completion. This was pre-registered, to fit all arms under the cap. Final regret and perr900 are unaffected; P(ready) for every arm, LS included, is computed on the grid.
2. **Prior ×0.1 has n = 11.** Seed 630 landed on the same slow box three times and was cancelled after 55 min without progress. The plan's cut order names this arm first, and its missing-seed rule drops the seed only from statistics involving it.
3. **LS invariant missed its 1e-6 tolerance.** LS differs across arms at k = 0 and k = 2, where regret is 3–88, from float differences across box CPUs (same pattern as OE-SS). On the grid checkpoints the gap is at most 2.8e-5, and grid_k is identical across arms.
4. **Two cells ran locally.** Base s624 and prior ×10 s620 were finished locally with the same code before the orchestrator's no-local rule. The local prior ×0.1 runs were killed by the orchestrator and resubmitted as hydroid-oeabl-3.
5. **Newer tree in hydroid-oeabl-3.** It shipped other workers' additive changes. For seed 628 I verified the stream, LS regret and perr are bit-identical to oeabl-1.
6. **Slow box.** vast-cpu-63761851 ran jobs 3–7× slower than other boxes in every campaign. 27 jobs were cancelled and rerun (hydroid-oeabl-2); none failed.
7. **Vehicle-set hash.** It is b9ebe3bf0f507bff, but computed with a different method from CORE-TTR's recorded hash; the method is noted in provenance.
8. **Plan in two commits.** The orchestrator's commit 38b861d swept in an earlier draft of the plan. Both commits came before any run.

**Proposed status:** valid with deviations; the orchestrator should rule, since README's "any failure ⇒ invalid" would otherwise apply because of deviation 3.

## Cost
About $1.0, with a range of $0.7–1.4, so the $1.80 cap was not reached at the median or mean estimate. The crane spend counter cannot isolate this study's cost because other studies ran throughout. The estimate is about 69 job-hours times the per-job share of box price from `compute/usage/usage.jsonl` (median $0.0134 per job-hour). About 28 of those job-hours were held by jobs stuck on the slow box.

## Proposed decisions
- **F1b wording:** state that OE's failure on F1b is not explained by loss horizon, prior weight or delay/lag estimation, each toggled alone on 12 fresh vehicles. Keep "OE is never control-ready, with higher perr than LS".
- **T3 wording:** report OE 1.23 against LS 0.50 (paired, OE worse on 20/20), and note that LS is not ready on T3 either.

## Files
All under `/home/lunarz/hydroid/`:
- Committed: `docs/experiments/OE-ABL/analysis_plan.json` and `plan_freeze.sha256`.
- Uncommitted: `results.json`, `provenance.json`, `diagnostics.json` and `verdict_proposal.json` in the same folder, plus the runner `hydroid/est/oe_abl.py`.
- Raw results: `~/.cache/marine-runs/2026-12/hydroid/cluster/hydroid-oeabl-{1,2,3}/results`; the two local cells are in `/tmp/oeabl/local/j0` and `j1`.