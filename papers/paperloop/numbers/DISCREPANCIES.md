# DISCREPANCIES — framework_v2 / BRIEF §3 vs. source (numbers engineer, 2026-12-02)

**How to read this file**
- Paths are relative to `~/hydroid/docs/experiments/` unless they start with `papers/`.
- "v2" means `papers/framework_v2/main.tex` (line numbers given). "BRIEF" means `papers/paperloop/BRIEF.md` §3.
- Every value quoted here is a macro in `numbers.tex`, named in brackets.
- The automated check log is `build_log.txt`: 151 OK, 7 MISMATCH. Sections A and B below include all 7.
- Severity: **A** = the claim is wrong or its qualifier is contradicted by the source. **B** = the number is right but missing context changes what it means. **C** = a rounding or labelling problem.

## A. Claims the source contradicts

1. **"Every run that reached ε lost it again, median 71–77 s"**: v2 l.36–37 (abstract) and l.82–83 (contribution 3), cited to C2B.
   - The claim holds only for seeds 200–219, and only under the single-checkpoint definition: ceiling 8/8 and protocol_ls 4/4 (`Q2-F1B/c2b/analysis_c2b.json` drift/*/0.1).
   - On seeds 0–19 (`REV-LOCAL/stored_results.json` drift/F1b_0-19/ceiling_ttr/0.1):
     - ceiling single 9/10, hysteresis 5/10 [`\nDriftSetACeilEpsTenSingleFrac`, `…HystFrac`];
     - protocol_ls hysteresis 2/4;
     - median time to re-exceed 116 s, not 71 s.
   - On seeds 200–219 under the robust hysteresis rule: ceiling 7/8, protocol_ls 3/4.
   - "Every" is false under any definition once seeds 0–19 are included. The pooled robust figure is ceiling 14/21 [`\nDriftPooledCeilEpsTenHystFrac`].
   - Further caveat: the pool covers both F1b blocks and T3, i.e. two different truths.
2. **T3: "all 3 ceiling runs that reached ε 0.1 lost it again … as did 5/7 at ε 0.2"**: v2 l.545–546.
   - These counts hold under the single definition.
   - Under hysteresis they are 2/3 and 3/7 (`REV-LOCAL/stored_results.json` drift/T3_400-419/ceiling_ttr/{0.1,0.2}/n_hyst).
   - One of the 3 crossers is final-state ready [`\nDriftSetTCeilEpsTenFinalReady` = 1].
3. **"Readiness is reachable … the ceiling makes the ROV ready on 50 % of seeds"**: v2 l.332–333.
   - 50 % is "ready at any checkpoint".
   - Final-state ready on seeds 0–19 is 4/20 [`\nDriftSetACeilEpsTenFinalReady`].
   - R1a, seeds 500–519: 13/20 cross but only 1/20 are final-ready at 900 s and 0/20 at 1800 s (`REV-WAVES/analysis_rev.json` R1a/per_budget/{900,1800}/ceiling_ttr/eps0.1/final_ready).
   - The 50 % figure needs the "any-checkpoint" qualifier.
4. **Table real, "Mined EE" column 0.72 / 2.08**: v2 l.281–286.
   - These values are EST-MINE `qualified_all`: qualified segments with every segment kept, no mining. The same numbers are `ee_gtvel_oracle_ref` in `EST-OE/d2_crossbag_oe.csv`.
   - The actual mined result (`EST-MINE/d2_crossbag.csv`, method=qualified_mined) is **0.80 / 1.80** [`\nEstMineDtwoAtoBMinedMsSurge`, `\nEstMineDtwoBtoAMinedMsSurge`].
   - Either relabel the column (e.g. "EE, all qualified segments") or use 0.80 / 1.80. OE remains best either way.
5. **Clamp description**: v2 l.150 reads "added mass ≥ 0.5 rigid-body mass, dissipative diagonal damping, reverse gain ≥ 0.2".
   - The code (`hydroid/design/model.py` 210–229) clamps M_dd ≥ 0.5 M_RB, kr ≥ 0.2 kr_card, and damping to at least 10 % of the nominal prior card. The damping clamp is prior-informed, not merely "dissipative".
   - BRIEF (A) requires the wording "prior-informed constraints". The l.150 wording "physically admissible values" is exactly the wording BRIEF forbids.
6. **STRUCT-SEL ranking**:
   - v2 l.528 says "within each seed validated cost ranked the candidates exactly as true regret did". l.581 says "within-seed ranking exact".
   - Source (`STRUCT-SEL/analysis_structsel.json` spearman_val_regret_within_seed/values): exact (ρ = 1) on **12/20** seeds, 0.5 on 7, and **−0.5 on 1** (median 1.0).
   - BRIEF (F) says 11/20. That is **also wrong: it is 12/20** [`\nStructselSpearmanExactCount`].
7. **"About 894 s of protocol data"**: v2 l.529.
   - 893.6 s is the mean of `water/protocol_water_s`, i.e. water time.
   - Protocol *data* time (`water/protocol_data_s`) averages **268 s** [`\nStructselProtocolData`].
   - Say "894 s of protocol water time".
8. **Cat/torpedo "LQR prior regret 0.08–0.34"**: v2 l.327.
   - Cat station is 0.00 (`Q1-F1B/suite_result.json` suite/cat/detail/station/recipes/lqr/prior_regret).
   - The range is 0–0.34; 0.08 is the smallest *non-zero* value.

## B. Right number, missing or misleading context

9. **MPC model-form floor 80 % / 142 %**: v2 l.329; `Q1-F1B/suite_result.json` oracle_floor/rov/*.
   - These use MPC hyperparameters tuned *separately* for M* ([278, 16.9]) and for the true dynamics ([35.9, 1.62]).
   - With the same untuned MPC (hyper [1, 1]) on F1b seeds 0–4, the gap is only **4.5 % / 4.8 %** (`REV-LOCAL/reconcile.json` f1b_vs_q1f1b/F1B/per_task) [`\nReconcileFoneBMpcGapStep`].
   - "No amount of data removes" is true, but much of the 80–142 % is tuning asymmetry. The paper must state the dependence on tuning.
10. **Headroom 1.33 [1.10, 1.71] on seeds 200–219** (v2 l.375, l.400) is flagged `censoring_dominated: true`.
    - Source: `REV-LOCAL/stored_results.json` headroom/F1b_200-219/0.1 and `Q2-F1B/c2b/analysis_c2b.json` comparisons/0.1/P1_replication.
    - protocol_ls is ready on 20 % of seeds and the ceiling on 40 %.
    - Headroom on T3 at ε 0.1, 1.14 [1.00, 1.33], has protocol_ls ready on **0 %**. It is pure censoring.
11. **R1a headroom 1.87 [1.45, 2.68]** (BRIEF D):
    - It is the 900-s anytime state of 1800-s ceiling runs and 3600-s protocol_ls runs, not a separate 900-s run.
    - Censoring fractions are 0.90 (protocol_ls) vs 0.35 (ceiling).
    - At 1800 s it is 2.28 [1.62, 3.93].
    - At ε 0.2, R1a headroom is **1.71 [1.09, 2.74]**. The CI excludes 1, contradicting BRIEF's "ε 0.2/0.3: none" as a general statement. "None" holds only for seeds 0–19 (1.09 [0.75, 1.77]) and seeds 200–219 (1.26 [0.94, 1.80]).
12. **R2 "raw headroom 1.10"** (BRIEF D) is 1.10 [1.00, 1.23].
    - Raw protocol_ls is never ready, so its RMST is 900 for every seed. The ratio is ceiling RMST (822) vs the censoring cap.
    - Present it as "practical arms are never ready without clamps", not as a headroom estimate.
13. **R2 "raw final median ≈ 10³"** (BRIEF A):
    - 1000 is the divergence sentinel. protocol_ls raw mean = median = 1000 exactly, i.e. every seed diverged.
    - The mean ± CI must not be plotted: c2 raw is 700 [500, 900] and ceiling raw is 350.
    - 1054 R2 tidy rows are sentinels.
    - The ceiling raw median is 0.32, so the ceiling *can* be ready unclamped on some seeds (4/20).
14. **R2 drift rule "drift does NOT depend on clamps"** (BRIEF C) does match the pre-registered rule output (`R2/rule/drift_depends_on_clamps = false`).
    - However: ceiling hysteresis is 0.75 raw/min vs 0.50 prior, Δ 0.25 below the 0.3 threshold.
    - Raw and min have only **4 crossers each**, so the rule has almost no power. Say "no evidence of dependence (4 crossers)".
15. **R2 reproduction check fails its own pre-registered tolerance.**
    - The plan requires a reproduction difference < 1e-6. Observed: max |Δ| 0.269 (rel 0.8 %); bit-exact on 8/20 protocol_ls seeds; same schedule 20/20 [`\nRtwoReproPlsMaxAbsDiff`].
    - The cause is cross-box float differences; reconcile.json shows the same pattern for T3 worker pairs.
    - This must be disclosed as a deviation.
16. **Table struct, Eight/MPC raw 7.02**: v2 l.511; `P3-T3/audit_sanitize.json` floors/eight/mpc/oracle_mask.
    - CI is [−0.84, 14.87], median 1.79.
    - One seed (419) contributes +2.83 of the +2.79 AUDIT−STRUCT difference (`REV-LOCAL/reconcile.json` t3/eight/mpc).
    - The caption's STRUCT-T3 value (4.23) and the table's value (7.02) differ only through that cross-box mismatch.
    - Eight/LQR raw 4.14 is, like step, a finite-seeds-only mean (10/20 non-finite). The caption says this only for step.
17. **Kendall τ on T3** (v2 l.547) reports only the final-regret τ, 0.80 [0.60, 0.80].
    - The RMST τ is 0.76 [0.00, 0.76] against step+eight and 0.67 [0.00, 0.67] against step only. Both CIs reach 0. Source: `P3-T3/exploratory/p3_tau_vs_c2b.json`, `p3_tau_vs_f1b_step_ref.json`.
    - `p3_tau.json` is byte-identical to the step-only file, but its `reference` string names the C2B reference, which is mislabelled.
18. **OE "4–7×"** (v2 l.31, l.232):
    - Source label: "exploratory (F1/logsim; in-class)". The abstract omits the in-class / simulated-log qualifier.
    - Torpedo gain is only 1.2–2.4× [`\nEstOeTorpedoRatioPhi`, `…Ms`].
    - ROV one-step error gain is 3.3× [`\nEstOeRovRatioOs`].
    - Real-data D2 gains are 13 % and 8.5 % [`\nEstOeDtwoAtoBGainPct`, `…BtoA…`]. BRIEF's "9–13 %" rounds 8.5 % up.
19. **T4 masses "1.6–2.9×"**: v2 l.33 and l.269.
    - 1.6–2.9 covers m_u and I_r vs VB only. I_r vs WU reaches **6.06** (D2; `T4-DATA/REPORT.md` line 26).
20. **"205 F1/F1b oracle cards"** (v2 l.559): the audit text says "0/205 truths" (`AUDIT-CARDS/audit.json` findings[0]). There are 205 truths, each with M*-rich and oracle_mask cards; the card count is higher.
21. **ROV eight floor "0.0329 against ε/3 = 0.033"** (v2 l.326): the point estimate passes, but the CI upper bound is 0.066 (`Q1-F1B/suite_result.json`).

## C. Rounding and labels

22. **C2 (unbiased) 0.93 [0.84, 0.99]** (v2 l.382, l.402; also Q2-F1B REPORT l.16 and BRIEF D): the source is **0.9248** (`Q2-F1B/analysis.json` ratios/0.1/C2_other_variant/ratio), which rounds to **0.92**. The CI is correct.
23. **BRIEF B "T3 protocol_ls ~0.43 flat"** (R1b, T3 seeds 440–459):
    - Mean is **0.462 / 0.462 / 0.465** at 900/1800/3600 s.
    - Median is 0.426 / 0.421 / 0.436.
    - Flat is correct. ~0.43 is the median; with "mean" it should read 0.46.
24. **BRIEF B 900→3600 "0.187 → 0.185"**: verified.
    - The 3600−1800 paired Δ is −0.003 [−0.010, +0.004]; the median is −0.008 [−0.014, +0.004], with 12 seeds better and 8 worse.
    - The 1800−900 Δ is +0.001 [−0.002, +0.004], with 7 better and 13 worse.
25. **STRUCT-SEL sign convention**: BRIEF F gives "0.157 [0.059, 0.279]" as a reduction. The source is b−a = −0.157 [−0.279, −0.059]. Either is fine if stated.

## D. Could not verify / not yet available

26. **R1c and R4**: no outputs under `REV-WAVES/` (only `runs_a.json`, `analysis_rev.json`, plan, sha).
27. **Regret-reference sensitivity**: `REV-LOCAL/refscore.json` has `n_seeds_with_refs = 1` (written 09:10). `raw/refs.log` shows seeds s1–s3 completed afterwards. Reference shift (+0.26 step / −0.29 eight) and σ_φ* 0.013 rest on 1 seed, so do not cite them.
28. **Noise-floor drift definition**:
    - `stored_results.json` has `sigma_noise_floor = 0`, so "noise-floor" counts equal "single" and "noise-floor+hyst" equals "hyst" everywhere.
    - That is not an independent definition. It needs the σ from refscore (incomplete; see item 27).
29. **ROV OE multi-start re-check**: EST-CORE asks for it; no REV-LOCAL output was found. The ROV OE single-start numbers stay unconfirmed.
30. **C4-STOP**:
    - Incomplete: 58/60 cells (REPORT line 1); the cat C2 arm has 8 runs.
    - BRIEF "FIM ROV 3/3, cat 7/7" is verified as false stops among stops; there are only 3 and 7 stops.
    - Envelope 4/4 cat and 3/4 ROV are verified (ROV miss: line_fast). Torpedo is 1/4 and BRIEF does not mention it.
31. **REV-WAVES / REV-LOCAL** have no REPORT.md. Labels in `sources.csv` come from `analysis_plan_rev.json`: R1/R2 are pre-registered; the REV-LOCAL re-analysis is post hoc.
