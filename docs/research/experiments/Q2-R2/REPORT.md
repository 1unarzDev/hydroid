# Q2-R2 report (workers design-c2 → design-c2b; saved by orchestrator, 2026-12-02). EXPLORATORY, F1 truth (T0-like,
D0029); NOT headline-eligible. Truth here = GEN-V1 truth chain for named vehicles + per-seed perturbation (NOT the
planar cards Q1/Q1b selected the suite on — see D0041). ~$6 (±50 %).
Landed: ROV pool18x12 + pool25x12 all 12 arms (7–19 seeds after cancellations); ROV basin40x25 + torpedo 3 arenas
minimal arms (c2, c2_bias, DEV-best D-opt (ROV rhD_HR, torpedo ljung_HR), protocol_ls, multisine) seeds 0–9; cat only
ceiling/oracle/prior (ceil-2 343/361).
## Oracle floor (D0029: floor-limited if best identifier-class regret > ε/3 = 0.033)
ROV 0.011 (prior 2.14) → eligible. Cat 0.68–0.73 (prior 0.10) → floor-limited. Torpedo 0.096–0.104 (≈ ε) →
floor-limited (36 % of regret rows > 1).
## P1 headroom = TTR(best fixed) / TTR(regret ceiling), ε = 0.10 (95 % seed bootstrap)
ROV pooled 0.37 [0.26, 0.55] (5 seeds all arenas); pool18x12 0.45 [0.33, 0.61]; pool25x12 0.40 [0.32, 0.52]; basin
0.44 [0.30, 0.61]; ε sweep 0.37–0.47. Torpedo pooled 0.94 [0.79, 1.18]; basin 1.36 [0.89, 2.47]. NOT MET. Fixed
multisine readies ROV in median 32 s; ceiling/oracle/C2 ~100 s. Caveat: ceiling optimises LQR regret at 300/600/900 s,
not TTR → not an upper bound on TTR; failed seed under this ceiling, not proof of no headroom.
## C2 vs best non-oracle baseline (TTR ratio; <1 = C2 slower): ROV pool18x12 0.28 [0.18, 0.48], pool25x12 0.20
[0.16, 0.25], basin 0.39 [0.25, 0.68] (best = multisine); torpedo pooled 0.70 [0.55, 0.90] (vs ljung_HR). NOT MET.
## Bias-term ablation (c2 without / with ½bᵀH_Rb): ROV pool18x12 TTR ratio 0.49 [0.26, 1.06]; final regret 900 s 0.026
without vs 0.75 with → term HURTS ROV; torpedo 1.20 / 1.37 / 0.99 (CIs touch/straddle 1). Pilot result does not
replicate.
## H12 (ROV pool18x12): H_mpc design vs averaged H_R 3.16 [1.32, 5.73] faster; H_mpc vs H_lqr 0.37 [0.18, 1.22]
inconclusive; H_lqr design not better on LQR regret → no evidence that matching H_R to architecture helps.
## Proposed: torpedo envelope/floor verdict (readiness at ε = 0.10 not certifiable with this identifier class in any
arena; limit = model class, not water); cat floor-limited verdict.
## Fairness: equal tuning 6 cfg × 6 DEV runs (cat incomplete, unused); best baseline picked on point estimates then
paired on common seeds; only 3 baselines outside ROV pools; boundary incidents ljung_D 30, ljung_HR 10, rhD 2; ceiling
compute not charged (p99 159 s); Karras RLS not implemented; est-core merge not applied to F1 runs.
## F1b readiness: truth key, tasks:"all", suite, estimator:"core"; F1b recipe hyper re-tuned; tunef1b-2 (72 cells,
mem_gb=3) built not submitted; 1-arena F1b report wave ~$0.9 waits for healthy cluster + Q1-F1B suite (HANDOFF.txt).
