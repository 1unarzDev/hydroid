# Q2-F1B report (worker "q2-f1b"; saved by orchestrator, 2026-12-02). CONFIRMATORY cells on gate truth F1b:
ROV step + eight, LQR, pool18x12, seeds 0–19, est.core; vehicles genprior.truth_base("rov") + per-seed draw_truth
(hash b8d2f124c9c31274). tune-1 (48 + canary) + report-1 (120 + canary), 0 failures. ~19.7 job-h (~$0.5).
Equal tuning (6 cfg × DEV seeds 1000–1002). DEV picks fixed in analysis_plan.json before report: D-opt rhD_HR (0.442),
C2 variant c2_bias (0.389 vs c2 0.407), best baseline + best fixed protocol protocol_ls (0.189). Verdict statistic:
RMST of TTR censored at 900 s, paired seed bootstrap (D0046).
## Pre-registered seeds (ε = 0.10)
P1 headroom TTR(protocol_ls)/TTR(ceiling_ttr) = 1.43 [1.19, 1.81] → PASS at point (≥ 1.3), NOT confirmed (LB 1.19).
Ready by 900 s: ceiling 50 %, protocol_ls 20 %. Prior-only vs ceiling 1.54 [1.25, 2.03]. Headroom is in time: regret
at 300 s 0.33 (ceiling) vs 2.53 (protocol_ls); at 900 s 0.24 vs 0.20.
C2 vs best baseline TTR(protocol_ls)/TTR(c2_bias) = 0.97 [0.87, 1.07] → FAIL; H3 kill rule (Δ < 1.1) MET.
Censoring-dominated (80 % / 95 % censored). Fixed-budget mean-regret ratio protocol_ls/c2_bias 1.02 (300 s), 0.07
(600 s), 0.08 (900 s); c2_bias regret > 1 on 7/20 seeds (max 14.8) vs protocol_ls 0/20 (max 0.35). C2 vs rhD_HR 1.05
[1.00, 1.15]; vs multisine 1.05 [1.00, 1.15].
c2 vs c2_bias: 1.05 [1.00, 1.15] (ε 0.1), 1.23 [1.02, 1.59] (ε 0.2); 900-s regret 0.80 vs 2.47 → bias term causes
heavy-tailed blow-ups; unbiased c2 also loses to protocol_ls 0.93 [0.84, 0.99].
## Readiness by 900 s (ε 0.05 / 0.1 / 0.2 / 0.3): ceiling_ttr 0.25/0.50/0.80/0.90; protocol_ls 0/0.20/0.95/1.0;
c2_bias 0/0.05/0.30/0.65; c2 0/0/0.15/0.70; rhD_HR 0/0/0.35/0.60; multisine 0/0/0/0; prior 0/0/0/0.
P1 by ε: 1.17 (0.05, censored), 1.09 [0.75, 1.77] (0.2), 1.09 (0.3). C2 by ε: 0.59 [0.46, 0.81] (0.2), 0.95 (0.3).
phi_star mean regret 0.013 (readiness reachable).
## Guardrails: 0 boundary incidents; clipped fraction protocol_ls 0.15, others ≤ 0.05; no non-finite; decision latency
within 1-s charge (ceiling p99 178 s = oracle compute, uncharged).
## Fairness: D-opt grids degenerate (2 distinct DEV results / 6 configs); 3 DEV vehicles, 1 arena, 1 family;
ceiling_ttr clairvoyant rollout with cheaper LQR regret proxy (not a global optimum); MPC not run; Karras RLS, safe GP,
DAD absent; pool25x12 skipped.
