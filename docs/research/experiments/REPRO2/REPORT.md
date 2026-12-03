# REPRO2 report (worker "repro2", 2026-12-02)

**Inputs.**
- **REV-WAVES:** the raw cluster files from wave hydroid-revwaves-a-1, 220 run files with no duplicates.
- **REV-LOCAL:** the stored per-checkpoint regret CSVs for Q2-F1B (seeds 0–19), C2B (200–219) and P3-T3 exploratory (400–419), plus `REV-LOCAL/raw/refs.jsonl`.
- **MECH-DRIFT:** `raw/rerun_*.json`, 40 runs.
- **CORE-TTR:** the raw cluster files from wave hydroid-corettr-4, 138 chunk files reassembled by checkpoint index.

**Definitions** come from each experiment's `analysis_plan*.json`. REV-LOCAL has no plan file, so its REPORT/results definitions were used.
- **Final regret:** regret at the last checkpoint at or before the budget B.
- **Time to ready:** the first checkpoint (including t = 0) with regret ≤ ε, floored at 1 s and censored at B. P1 is the ratio of the mean censored times (RMST).
- **Drift (hysteresis):** after the first crossing, regret above 1.5ε on at least 2 consecutive checkpoints.
- **Bootstrap:** paired seed resampling, 10,000 draws, percentile CIs.

**Consistency checks.**
- Recomputing regret from the stored per-task values against the raw M\* reference reproduces the stored regret to within 3e-6.
- The reassembled CORE-TTR chunks match `regret_runs.csv` exactly (2,643 of 2,643 checkpoints).
- The prior-clamp R2 run reproduces Q2-F1B's P1 of 1.427.

| # | Target | Claimed | Reproduced | Match? |
|---|---|---|---|---|
| 1 | R1a protocol_ls mean final regret at 900 / 1800 / 3600 s | 0.19 / 0.19 / 0.18 | 0.187 [0.170, 0.205] / 0.188 / 0.185 [0.166, 0.204] | yes |
| 1 | R1a paired 3600 − 1800 | −0.003 [−0.010, 0.004] | −0.0031 [−0.010, 0.004] (12 better, 8 worse) | yes |
| 1 | R1a ceiling ready at ε 0.1 by 1800 s | 0.70 | 0.70 (14/20) [0.48, 0.85] | yes |
| 1 | R1a ceiling hysteresis drift | 13/14 | 13/14 (ε 0.2: 14/18) | yes |
| 2 | R2 P1 at ε 0.1, raw clamps | 1.10 [1.00, 1.23] | 1.095 [1.00, 1.23] | yes |
| 2 | R2 P1 at ε 0.1, minimal clamps | 1.10 | 1.095 (protocol_ls 20/20 censored) | yes |
| 2 | R2 kr-clamp active fraction, protocol_ls | 83 % | 83.4 % (362 checkpoints) | yes |
| 3 | REV-LOCAL §1 ceiling, ε 0.1, pooled (crossed / single / hyst / noise floor / final-ready) | 21/20/14/17/5 | 21/20/14/17/5 | yes |
| 3 | REV-LOCAL §1 protocol_ls, ε 0.1, pooled | 8/8/5/7/0 | 8/8/5/7/0 | yes |
| 3 | σ (noise floor) | 0.023 | 0.0233 (median 0.0141) | yes |
| 4 | §3b P1 at ε 0.1, sanitized M\*, seeds 0–19 | 1.05 [0.94, 1.18] | 1.045 [0.94, 1.19]; ready 0.05 vs 0.15 | yes (0.5 %) |
| 4 | §3b P1 at ε 0.1, sanitized M\*, seeds 200–219 | 1.05 [1.00, 1.14] | 1.051 [1.00, 1.16] | yes |
| 5 | MECH-DRIFT not-worse fraction, ε 0.1 | 0.43 | 0.43 (3/7) [0.16, 0.75] | yes |
| 5 | MECH-DRIFT not-worse fraction, ε 0.2 | 0.25 | 0.25 (2/8) [0.07, 0.59] | yes |
| 5 | MECH-DRIFT pooled median ρ | 0.28 [0.13, 0.52] | 0.283 [0.13, 0.52]; ceiling −0.25, protocol_ls +0.69 | yes |
| 6 | CORE-TTR perr900 median OE / LS / EE | 2.28 / 1.21 / 1.07 | 2.277 / 1.214 / 1.075 | yes |
| 6 | CORE-TTR final regret LS / EE / OE (protocol_ls) | 0.19 / 0.15 / 1.97 | 0.187 / 0.147 / 1.974 | yes |

**Notes and diagnoses.** None of these change a headline.
1. **σ uses the signed regret, not the clipped one.** It is the largest per-seed spread of the 3-variant regret of the true-parameter card, over 3-of-12 variant draws. The clipped version would give 0.0071. `refs.jsonl` holds noise costs for 6 seeds (0–3, 200, 201), not the 7 the REV-LOCAL report states. That is a count error in the prose; the value is unaffected. I confirmed this from `refscore.py` after getting my own number.
2. **The §3b seeds 0–19 point prints as 1.04, not 1.05.** It is 1.0446, a 0.5 % difference, so it is inside the 1 % rule. A second-decimal headline would read 1.04, not 1.05.
3. **The c2 clamp fractions differ only by weighting.** REV-WAVES reports 76 % (kr) and 68 % (M_dd). Pooling all checkpoints gives 81 % and 75 %. Averaging per seed, as the report does, gives exactly 0.762 and 0.680. The protocol_ls figure (0.834) is the same either way. This is not a target item.
4. **The time cut-off does not matter.** Drift counts are identical whether checkpoints are cut at t ≤ 900 s or not, in both REV-LOCAL and MECH-DRIFT.
5. **CORE-TTR multisine (exploratory) needs the 19-seed set.** Seed 606 is dropped because its OE chunks were cancelled. With 19 seeds the stored perr values (1.267 / 1.430) and final regrets (2.07 / 1.94 / 1.94) reproduce. With 20 seeds for LS and EE the perr values would be 1.265 / 1.416.

**Proposed verdict:** valid. All 23 items match, and the two non-target differences (notes 1 and 3) are explained.

Besides the five files you asked for, `docs/experiments/REPRO2/` also holds four intermediate files (`t1_revwaves.json`, `t3_revlocal.json`, `t5_mechdrift.json`, `t6_corettr.json`) that `assemble.py` reads. Provenance records hydroid HEAD 0281cbc with the package dirty, and vehicle set hash b8d2f124c9c31274. Rerun with `cd docs/experiments/REPRO2/scripts && python3 t1_revwaves.py && python3 t3_revlocal.py && python3 t5_mechdrift.py && python3 t6_corettr.py && python3 assemble.py`. No `.md` files were written and no other experiment's files were touched.

Files are in `/home/lunarz/hydroid/docs/experiments/REPRO2/`:
- `results.json`
- `provenance.json`
- `diagnostics.json`
- `verdict_proposal.json`
- `scripts/` (`common.py`, `t1_revwaves.py`, `t3_revlocal.py`, `t5_mechdrift.py`, `t6_corettr.py`, `assemble.py`)