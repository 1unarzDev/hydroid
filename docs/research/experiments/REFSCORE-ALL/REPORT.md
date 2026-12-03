# REFSCORE-ALL report (worker "refscore-all", 2026-12-02)

The plateau is the only conclusion that holds under both new references. Scored against the projected M\* (the same `sanitize` projection the arms get), the ε 0.1 headroom on the two Q2 sets disappears and the ε 0.1 drift count gets too small to read. At ε 0.2 the headroom and the drift finding both survive, and the headroom gets larger. The true-dynamics MPC reference cannot be used with LQR arms: every LQR arm is 45–105× its cost, so no arm ever reaches readiness and no readiness-based conclusion can be identified under it.

**Pre-registration.** `analysis_plan.json` (sha 3c74e262…) was committed alone in a6c4ce1 before any new computation. The only earlier runs were timing pilots on DEV seed 1000. `sha256sum -c` passes.

**Sets.** All stored with 20 seeds each:
- F1b Q2 seeds 0–19 and C2B seeds 200–219;
- REV-WAVES R1a seeds 500–519, scored at 900, 1800 and 3600 s (ceiling_ttr only up to 1800 s, which is all it ran);
- CORE-TTR seeds 600–619, design protocol_ls with the ls, ee and oe estimators;
- T3 seeds 400–419 and 440–459, as secondary sets.

CORE-TTR stored only the task-mean regret, so its 1,104 stored phis were re-evaluated per task.

**Invariants: all pass.**
- Rescoring from the per-task values reproduces the stored regret to ≤ 3e-6.
- Recomputed J\* matches RegretEval to ≤ 1.1e-7 relative.
- t = 0 prior regret matches on 260 of 260 runs.
- CORE-TTR re-evaluation matches 1,104 of 1,104 checkpoints within 1 %.
- mpc_true gave 0 non-finite episodes.

## How the references move
- **(a) Projected M\*:**
  - The kr clamp binds on all 120 of 120 seeds.
  - The reference cost is +10 % on step (median; +13 % on R1a) and −17 to −22 % on eight. T3 step is +4 %.
  - Every arm's regret goes up. protocol_ls final regret rises from 0.20 to 0.25 and ceiling_ttr from 0.24 to 0.34 (seeds 0–19).
- **(b) mpc_true, with the frozen Q1-F1B hyperparameters:**
  - LQR(M\*) regret against it has a median of 92–103 on step and 48–52 on eight for the F1b sets, and 76–78 on T3 step.
  - Most of that is the recipe gap: LQR(M\*) costs 24–44× MPC(M\*).
  - The recipe-matched model-form floor, MPC(M\*) against mpc_true, is only 0.9–1.5. This is the same as Q1-F1B (0.80 / 1.42).
  - So reference (b) mostly measures the recipe, not the model. LQR arms should not be scored against an MPC reference.
- **LQR on the true model's linearization:** not built; I decided this in the plan. `lqr_thr` is a fixed 9-state in-class structure (feedforward M·ν̇ − Θφ, allocation through B and kr). The F1b truth adds memory states, actuator lag and thruster losses, which have no place in that structure. A true-linearization LQR would therefore be a new recipe that needs its own tuning, and it would bring its own recipe gap. It is feasible in principle, since `truth.step` is JAX-differentiable.

## Conclusions × reference
"Not identifiable" means both arms are at least 90 % censored, or there are fewer than 5 crossers. CIs are 95 % from a paired seed bootstrap (10,000 draws); counts use Wilson intervals.

| Conclusion (cell) | Raw M\* (as published) | (a) Projected M\* | Changes? | (b) mpc_true | Changes? |
|---|---|---|---|---|---|
| P1 headroom, ε 0.1, seeds 0–19 | 1.43 [1.18, 1.83] | 1.05 [0.94, 1.18] | **yes**: gone | 1.00, everything censored | **yes**: not identifiable |
| P1, ε 0.1, seeds 200–219 | 1.33 [1.10, 1.70] | 1.05 [1.00, 1.16], 95 %/90 % censored | **yes**: not identifiable | 1.00 | **yes**: not identifiable |
| P1, ε 0.1, R1a 900 / 1800 s | 1.87 / 2.28 | 1.11 [1.02, 1.27] / 1.18 [1.03, 1.42] | no; size −41 % / −48 % | 1.00 | **yes**: not identifiable |
| P1, ε 0.2, 0–19 / 200–219 / R1a 900 / R1a 1800 | 1.09 / 1.26 / 1.71 / 1.38 | 1.61 [1.29, 2.15] / 1.13 / 2.09 [1.47, 3.05] / 2.37 [1.43, 4.58] | **yes** on 2 of 4 cells: headroom appears | 1.00 | **yes**: not identifiable |
| P1, ε 0.05 (0–19; R1a 1800) | 1.17 [1.03, 1.36]; 1.15 [1.02, 1.35] | not identifiable | **yes** | not identifiable | **yes** |
| Plateau: protocol_ls final regret 900→1800→3600 s, R1a | 0.187→0.188→0.185; Δ −1.1 % [−5.5, +3.7] | 0.234→0.235→0.234; Δ +0.1 % [−3.2, +3.6] | **no** | 95.2→95.3→95.0; Δ −0.2 % [−1.1, +0.7] | **no** (holds trivially) |
| Plateau, T3 440–459 | Δ +0.5 % | Δ +0.5 % | no | Δ +0.2 % | no |
| Drift, R1a ceiling_ttr, ε 0.1 | 13/14 lost | 4/5, mixed | **yes**: too few crossers | 0/0 | **yes** |
| Drift, R1a ceiling_ttr, ε 0.2 | 14/18 lost | 13/17 lost | **no** | 0/0 | **yes** |
| Drift, F1b 0–19 + 200–219 ceiling_ttr, ε 0.1 | 12/18, mixed | 4/5, mixed | no | 0/0 | **yes** |
| Drift, CORE-TTR ls / ee, ε 0.1 | 6/9 / 1/6 | 0/0 / 0/0 | **yes** | 0/0 | **yes** |
| C2, protocol_ls / c2_bias, seeds 0–19, ε 0.1 / 0.2 | 0.97 (no difference) / 0.59 [0.46, 0.80] | not identifiable / 0.92 [0.79, 1.08] | **yes** at ε 0.2 | not identifiable | **yes** |
| C2b, seeds 200–219, ε 0.1 / 0.2 | 0.94 [0.88, 0.98] / 0.56 [0.46, 0.67] | 0.985, not identifiable / 0.75 [0.63, 0.87] | ε 0.1 **yes**; ε 0.2 no | not identifiable | **yes** |
| protocol_ls / c2b, R1a, ε 0.2, 900 / 1800 / 3600 s | 0.50 / 0.29 / 0.18 | 0.79 / 0.66 / 0.58 (all < 1) | no; the gap shrinks | not identifiable | **yes** |
| CORE-TTR ls/oe, ε 0.2; final regret ls/ee | 0.45; 1.27 [1.15, 1.40] | 0.71 [0.59, 0.83]; 1.07 [0.99, 1.16] | ls/oe no; **ls/ee yes**: EE gain is no longer significant | not identifiable; 1.05 [1.03, 1.06] | ls/oe **yes**; ls/ee no |

Other readiness numbers under (a):
- Under the projected M\*, ε 0.1 is almost never reached by any arm: protocol_ls 0–1 crossers per set. So ε 0.2 is the cell that tells arms apart.
- R1a protocol_ls still ready at the end at ε 0.2 falls from 15 / 14 / 13 to 4 / 3 / 3 (at 900 / 1800 / 3600 s).
- On T3, (a) makes the headroom significant (ε 0.1: 1.14 → 1.25 [1.08, 1.57]). T3 is secondary.

## Proposed verdict and decisions
**Proposed verdict: valid** (`verdict_proposal.json`).
1. State the reference with P1. Present ε 0.2 as the headroom result that holds under both references: 1.6–2.4 under the projected M\*. The ε 0.1 headroom of 1.33–1.43 depends on the raw M\* reference.
2. Keep the plateau, and protocol_ls never being control-ready at the end of the budget, as headlines. Both hold under every reference.
3. Cite ε 0.2 for lost readiness (R1a ceiling 14/18 raw, 13/17 projected). The 13/14 at ε 0.1 depends on the raw reference.
4. Don't use mpc_true as a regret reference for LQR arms. Report it once as the absolute floor: a 24–44× recipe gap, and a recipe-matched model-form floor of about 1.

## Deviations
1. **Reference (a) rollouts ran on the cluster, not locally.** The local pilot took 473 s per seed, over the plan's 2-minute threshold, so the plan's own rule sent them to the cluster.
2. **T3 mpc_true uses the F1b step hyperparameters,** as declared in the plan. The Q1-F1B mpc_true tuning was incomplete (it hit the grid edge on eight), so J_true is an upper bound and the regret against it a lower bound.
3. **REV-LOCAL's "pooled" drift count (14/21) also included T3 400–419.** I pooled only the F1b sets, as the plan says (12/18 + T3 2/3 = 14/21), so the totals agree.
4. **Orchestrator commits picked up my intermediate files.** Commits 38b861d and 7d49699 committed preliminary `results.json`, `diagnostics.json`, scripts and `raw/` files mid-run. The plan was committed alone first and is unchanged. The current `results.json` and `diagnostics.json` replace the committed versions.
5. **Some raw cells are already "not identifiable"** (for example all ε 0.05 C2 cells), because the rule applies to every reference, including raw.

## Cost
- Campaign hydroid-refall-1: 141 jobs (140 plus the canary), 0 failed, no stall, 54.3 job-h.
- At about $2.4 per 1,000 core-h plus fixed box fees, that is roughly $0.13–0.30, under the $0.60 cap.
- The crane ledger went from $46.42 to $47.79 during the wave, but five other hydroid campaigns ran at the same time, so that $1.37 can't be attributed to this wave.
- Local: two DEV-seed pilots, about 18 minutes.

## Files
Everything is in `/home/lunarz/hydroid/docs/experiments/REFSCORE-ALL/`:
- `analysis_plan.json`, `plan_freeze.sha256`
- `results.json`, `diagnostics.json`, `provenance.json`, `verdict_proposal.json`
- `scripts/`: `extract.py`, `gather.py`, `analyze.py`, `provenance.py`
- `raw/`: stored runs, cells, and the refs / true / coreeval `.jsonl` files

New code, not committed:
- `/home/lunarz/hydroid/hydroid/design/refall_runner.py`
- `/home/lunarz/hydroid/hydroid/design/refall_q1f1b_hyper.json` (a copy of the Q1-F1B `recipe_hyper.json`)

I did not edit `state.md`, the registry, decisions, claims or papers.