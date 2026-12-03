# C2B report (worker "q2-f1b"; saved by orchestrator, 2026-12-02). Fresh seeds 200–219, ROV pool18x12, F1b, step+eight,
LQR, est.core; tune-1 7/7, report-1 81/81, 0 failures; scored per analysis_plan_c2b.json (committed 5a964a9 before
results). ~11.9 job-h (~$0.3).
C2b: top-4 A_HR candidates + greedy completion to horizon; 4 posterior samples (cov × kappa); closed-form estimate
propagation; exact frozen LQR regret per sample; picks lowest predicted TTR; no truth access; measured decision time
charged (median 2.0 s, p99 6.7 s). Frozen DEV config h8 / eps_plan 0.10 / kappa 4 (DEV 0.454; c2 0.407; protocol_ls 0.189).
## Pre-registered (ε = 0.10, RMST at 900 s, seed bootstrap)
C2b vs protocol_ls 0.94 [0.88, 0.99] → FAIL, H3 kill rule met (C2b never ready on 20/20 seeds; censoring-dominated).
P1 replication protocol_ls vs ceiling_ttr 1.33 [1.10, 1.71] → replicates at point, not confirmed (Q2-F1B 1.43).
Headroom share captured by C2b −0.26 [−0.84, −0.05]; C2b vs ceiling 1.42 [1.16, 1.85].
ε 0.2: C2b vs protocol_ls 0.56 [0.47, 0.68]; ε 0.3: 0.50. Mean regret 300 s C2b 0.97 vs protocol_ls 2.39; 900 s 0.92 vs 0.21.
## Drift after readiness (C4 evidence): every arm reaching ε = 0.10 lost it before 900 s (ceiling 8/8, median 71 s
after crossing; protocol_ls 4/4, median 77 s); ε = 0.2 re-exceed ceiling 14/16, protocol_ls 10/18, c2 5/5. Final mean
regret: protocol_ls 0.21, ceiling 0.38, C2b 0.92, c2 1.18, prior 3.13 → under out-of-class dynamics readiness is
temporary; stopping at first certified-ready point matters.
## Fairness: C2b pays ~2 s/decision (+30–60 s/run; doesn't change verdict at 0/20 ready); posterior samples carry no
model-form uncertainty; 3 DEV vehicles, 1 arena, 1 family; MPC not evaluated. tests/test_design.py re-run by orchestrator.
