# SOL-VGR report (worker "sol-a", 2026-12-02)

**Headline: validation-gated retention (S1) does not beat deploying the latest LS card when total water is matched, and the plateau stop (S5) never fired.** On CONFIRM (n = 40), VGR's final regret against the raw M\* is 0.207 [0.193, 0.221], the same as LS-latest at 900 s (0.207). Against the projected M\* it is worse: +0.022 [+0.002, +0.043]. Retention is also worse than the latest card on the same data: +0.015 [+0.002, +0.029] raw, +0.035 projected.
- **The cause is the water spent on validation.** 8 rounds × 34.8 s = 278 s, so VGR's design data stops at about 421 s, before the second bollard pull. LS is at its best right after that pull (mean regret 0.165 at checkpoints 9–10), and VGR never gets there.
- **The selector itself works when validation is free (post hoc).** Picking the best-validating card over the full 900-s stream without charging validation gives 0.169 vs LS 0.207: −0.039 [−0.058, −0.019], better on 31 of 40 seeds.
- **Proposed verdict: valid.** S1 not supported at matched water; S5 not exercised.

**Setup.** The analysis plan and its freeze sha (`49a8163e…`) were committed alone in ec52c50. The DEV-tuned settings were committed alone in 276a450, and `sha256sum -c` passes.
- **Data:** F1b, protocol_ls stream, plain LS, Case P, prior-informed constraints, 900 s. Regret is the frozen LQR regret on step and eight.
- **Validation:** `stop.validate.Validator` flights of the current LS card at every checkpoint. Each flight is charged its prefix time plus the 10-s C4B overhead. Primary scheme: fresh disturbance and noise per checkpoint. Secondary: the same realisations every checkpoint.
- **S5 rule:** the plateau counter resets only if the bootstrap 20th percentile of the relative improvement is above δ. Stop when the counter reaches k.
- **Arms:**
  - (i) LS-latest with all 900 s as design data;
  - (ii) LS-latest on VGR's clock, with the same design data and validation water;
  - (iii) oracle retention by true regret, a ceiling only.
- **Code:** `hydroid/est/sol_vgr.py`.

## DEV (seeds 800–819)
- **Validation-set length:** L1 chosen (step prefix 0.33, 2 realisations, 34.8 s per round). L1 and L2 tied on regret (0.183); L3 and L4 scored 0.199 and 0.200.
- **S5 settings:** δ 0, k 4. k = 3 and 4 never stop before the water runs out; k ≤ 2 stops early and loses regret (k = 1: +2.1).
- **Kill rule:** passed, so CONFIRM ran. VGR − (i) was −0.027 [−0.046, −0.009] and P(ready at ε 0.2) 0.55 vs 0.40. But (ii) on the same data was 0.178 against VGR's 0.183, so the DEV gain already came from the shorter stream, not from retention.

## CONFIRM (seeds 820–859, 40 seeds)
Paired seed bootstrap, 10,000 draws; P(ready) is at the end of the budget.

| Arm | Raw final regret | P(ready) ε 0.2 raw | RMST ε 0.2 raw | Projected final regret | P(ready) ε 0.2 proj |
|---|---|---|---|---|---|
| (i) LS-latest, 900 s design | 0.207 [0.194, 0.222] | 0.475 [0.33, 0.63] | 439 s | 0.257 | 0.10 |
| (ii) LS-latest, same design time | 0.192 [0.180, 0.205] | 0.625 | 631 s | 0.244 | 0.175 |
| VGR | 0.207 [0.193, 0.221] | 0.45 [0.30, 0.60] | 675 s | 0.279 | 0.15 |
| VGR + S5 | identical to VGR (0 of 40 stopped) | | | | |
| (iii) oracle | 0.178 [0.168, 0.188] | 0.775 | 631 s | 0.233 | 0.275 |

- **ε 0.1:** P(ready) is 0.00 for every arm under both references. Headroom at ε 0.1 cannot be measured.
- **Differences in P(ready) at ε 0.2, raw:** VGR − (i) −0.025 [−0.25, 0.20]; VGR − (ii) −0.175 [−0.35, 0.00].
- **RMST:** VGR is slower. The ratio (i)/VGR is 0.65 [0.60, 0.71], because the prior stays deployed until the first validation at about 235 s.
- **Drift (hysteresis):** at ε 0.2, 0 drifts in every arm (VGR 0 of 23 crossers, (i) 0 of 37). At ε 0.1, (i) drifted on 2 of 3 crossers; no other arm crossed.
- **S5:** 0 of 40 stops. The "stop time" of 699 s is just the water running out, and regret at stop equals the full-budget regret.
- **Oracle gap:** oracle − VGR is −0.029 [−0.040, −0.019], so a better card was available. The selector misses it: the retained card differs from the latest on 37 of 40 seeds, and it is worse on average. Spearman between validation cost and true regret is 0.83.
- **Fixed realisations (secondary):** VGR − (i) −0.007 [−0.023, 0.010]; VGR − (ii) +0.009 [−0.005, 0.023]. Still no gain.

## Deviations
- **Plan draft swept into a commit.** Your commit ac4b3c3 picked up my pre-freeze draft of `analysis_plan.json` (same content, invalid JSON). Commit ec52c50 is the freeze; no DEV run existed before it.
- **The S5 rule reports "useful" wrongly.** `decide()` marks S5 useful because mean stop water (699 s) is under 720 s, but there were no stops. This is a flaw in the rule, not a result.
- **Design stream not re-planned.** VGR uses the prefix of the 900-s stream; 200 s of water goes unused because the next bollard pull does not fit. Validation at every checkpoint was fixed by the brief, so validating less often was not tunable.
- **Your new local-compute rule:** after your message, only the offline analysis ran locally (peak RSS about 104 MB, under 3 minutes). Before it, I ran one 3-primitive smoke pilot locally (seed 1001, about 6.5 minutes, on a heavily loaded machine).
- Diagnostics: 60 of 60 seeds present, 0 non-finite regrets, 0 failed validation flights, 0 capped entries. The 30-minute stall rule never triggered.

## Cost
About $0.10. Both waves together were 5.4 job-hours (hydroid-solvgr-dev-1: 20 jobs + canary; hydroid-solvgr-1: 40 jobs + canary; 0 failed; needs.mem_gb 3). Crane spend went from $56.79 to $57.29 while other campaigns were also running, so $0.50 is a hard upper bound. The $2.00 cap was not reached.

## Proposed decisions
1. Do not claim S1 at matched water: the validation water costs more design data than retention recovers.
2. If S1 is pursued, pre-register a cheaper validation schedule (every m checkpoints, or reusing design segments) so VGR reaches the post-bollard checkpoints. The free-clock −0.039 is the upper bound to chase.
3. Shelve S5 at this checkpoint count; 8 checkpoints is too few for a plateau rule.

Files are in `/home/lunarz/hydroid/docs/experiments/SOL-VGR/`: `results.json`, `provenance.json` (vehicle_set_hash ac82eacfdbce6312), `diagnostics.json`, `verdict_proposal.json`, and `dev_results.json`. The plan files (`analysis_plan.json`, `plan_freeze.sha256`, `plan_frozen_confirm.sha256`) are committed. The code, `/home/lunarz/hydroid/hydroid/est/sol_vgr.py`, is uncommitted.