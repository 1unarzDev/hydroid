# REV-WAVES report (worker "rev-waves", 2026-12-02)

The revision waves support "model form, not data quantity". Running 4× longer (900 → 3600 s) does not make protocol_ls control-ready, and readiness that is reached does not last. One caveat changes the paper: on F1b, the protocol_ls-vs-ceiling headroom exists only because of the prior clamps.

Pre-registered plan: `analysis_plan_rev.json` (sha a5685cf5, committed 6aaa848 before any run). Pilots used DEV seed 1000 only. Code changes are runner-level switches; with defaults the code behaves as before (`tests/test_design.py` 23 pass). Waves: hydroid-revwaves-a-1 (220 jobs + canary, 0 failed, 40.0 job-h) and hydroid-revwaves-c-1 (40 jobs + canary, 0 failed, 31.2 job-h, 39/40 results in; one 1800-s job was still running at analysis). The ceiling_ttr runs used an 1800-s budget, not 3600 s, as the plan's rule allowed. Its rollout cost grows roughly with budget², so 3600 s was projected at 2–5 h per job, over the 240-min job limit and with no mid-run checkpoint. Observed 1800-s ceiling jobs on F1b: mean 37 min, max 53 min.

## R1a: F1b, seeds 500–519 (paired seed bootstrap, Wilson CIs)
- **protocol_ls plateaus.** Mean final regret is 0.19 [0.17, 0.20] at 900 s, 0.19 at 1800 s and 0.18 [0.17, 0.20] at 3600 s. The paired change 3600 − 1800 is −0.003 [−0.010, 0.004].
  - Ready at ε 0.1 at any time: 2/20 (0.10 [0.03, 0.30]) at every budget. Still ready at the end of the budget: 0/20.
  - ε 0.2: 0.95 [0.76, 0.99] reach it; still ready at the end 0.75 / 0.70 / 0.65 [0.43, 0.82] at 900 / 1800 / 3600 s.
  - ε 0.05: never reached.
- **ceiling_ttr reaches readiness but loses it.** Ready at ε 0.1 at any time: 0.65 [0.43, 0.82] by 900 s and 0.70 [0.48, 0.85] by 1800 s. Still ready at 1800 s: 0/20.
  - Drift with hysteresis (> 1.5ε for ≥ 2 checkpoints) after first readiness: 13 of the 14 seeds that crossed ε 0.1, and 14/18 at ε 0.2.
  - Final regret 0.34 at 900 s and 0.35 at 1800 s.
- **c2b stays poor:** final regret about 1.2 at every budget; ready at ε 0.1 on 1/20.
- **Headroom** (RMST, protocol_ls / ceiling, ε 0.1): 1.87 [1.45, 2.68] at 900 s and 2.28 [1.62, 3.93] at 1800 s, with protocol_ls 90 % censored. At ε 0.2: 1.71 [1.09, 2.74] and 1.38 [0.71, 3.12].

## R1b: T3 step, seeds 440–459
- protocol_ls is never ready at ε ≤ 0.2 at any budget. Its final regret stays at 0.46 at all three budgets.
- ceiling_ttr: final regret 0.47 → 0.39 (paired −0.08 [−0.12, −0.04]). Ready at ε 0.2 by 1800 s: 0.20 [0.08, 0.42].
- c2b: final regret 0.98.
- Headroom at ε 0.1: 1.05 [1.00, 1.16], entirely censoring-dominated.

## R1c: STRUCT-SEL with u·v-exciting segments, T3 seeds 440–459
- The added steps are X+Y and X−Y at 35 %, 3 s. Two of them run in each ~480-s protocol cycle (roughly 3–4 in a 900-s run).
- **The augmented class is not ready:** 0/20 [0, 0.16] at 900 s and 0/19 at 1800 s.
- At 900 s, aug − base regret is −0.002 [−0.043, 0.049], with aug better on 12/20. Mean regret is aug 1.38 vs base 1.38, against a prior mean of 1.56.
- Fitted Y_uv: median −18 (range −77…0) at 900 s and −25 (range −66…−2) at 1800 s, against CFD −32 ± 11. The richer excitation moves the coefficient toward the CFD value but does not change control readiness.
- Doubling the data does not help: aug at 1800 − 900 s is +0.01 [−0.13, 0.10].
- Selectors: (b) control-validated never picks a ready class. Paired (b) − (a) is −0.02 [−0.055, 0.000] at 1800 s. At 900 s the paired mean (−50) is dominated by one base_linquad blow-up.
- Verdict: not supported. Readiness is limited by model form, not excitation or quantity.

## R2: F1b sanitization ablation, seeds 0–19, 900 s
- **The clamps bind on most estimated cards.** The prior kr clamp is active at 83 % of protocol_ls checkpoints (kr < 0 at 80 %, about 3.2 of 4 thrusters clamped) and 76 % of c2 checkpoints. The M_dd clamp is active at 59 % / 68 %.
- **Without the clamps nothing is ready.** Under raw cards or the minimal projection (kr ≥ 1e-3 × card kr):
  - protocol_ls and c2 are ready at ε 0.1 on 0/20 seeds;
  - protocol_ls median final regret is the 1e3 cap (raw) or 238 (minimal);
  - ceiling_ttr is ready on 0.20, with median final regret 0.32 (raw) and 0.44 (minimal).
- **The headroom depends on the clamps** (pre-registered rule met). The P1 ratio at ε 0.1 is 1.10 [1.00, 1.23] under both raw and minimal (protocol_ls 100 % censored), against 1.43 [1.19, 1.81] with the prior clamps.
- **Drift does not depend on the clamps** by the rule: ceiling hysteresis re-exceedance is 0.75 (raw and minimal) vs 0.50 (prior); the difference of 0.25 is under the 0.3 threshold.
- **The prior-clamp variant reproduces Q2-F1B:** identical primitive schedules on 20/20 seeds for all three arms, and regret values within 0.8 % (float32 on different box CPUs; 8/20 bit-exact).
- Guardrails: 0 boundary incidents and no non-finite regrets in any run. c2b's p99 decision time is ≤ 3.9 s.

## Verdicts proposed (verdict_proposal.json)
- R1: "model_form_supported" under the pre-registered rule. More data does not make protocol_ls ready on F1b or T3. The oracle-sequenced ceiling becomes ready but drifts out of readiness on 13/14 crossed seeds.
- R1c: richer u·v excitation does not make the augmented class ready.
- R2: on F1b the headroom (P1) and any control readiness of the estimated arms exist only with the prior-informed clamps. The paper should present these as "prior-informed constraints" and qualify P1 accordingly. Drift is robust to the clamps.

## Cost
- Crane spend went from $38.59 to $43.93 ($5.34) while these waves ran, but CORE-TTR waves ran at the same time and the cluster has no per-campaign cost.
- REV-WAVES used about 71 job-h. At the past hydroid rate of $0.01–0.025 per job-h that is roughly $0.7–1.8, within the $2.0 cap.

Files are in `~/hydroid/docs/experiments/REV-WAVES/`:
- analysis_plan_rev.json
- plan_freeze.sha256
- runs_a.json
- analysis_rev.json
- structsel_runs/
- provenance.json
- diagnostics.json
- verdict_proposal.json

Code changed in `~/hydroid/hydroid/design/`: new `revwaves.py`; switches in `cluster_runner.py`, `run.py`, `primitives.py`, `baselines.py`, `p3t3.py` and `structsel.py`. No docs/ tracking edits and no commits.