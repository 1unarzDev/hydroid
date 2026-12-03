# Q2-BUILD report (worker "design-c2"; saved by orchestrator, 2026-12-01). EXPLORATORY; no pass/fail.
## Built (hydroid/design/; tests/test_design.py 12 pass)
model.py (card, prior over identifiable φ = free columns of fit.regressor with bollard anchor, truth draws,
Gaussian posterior, H_R = Gauss-Newton Hessian of ctpid closed-loop cost over in-envelope tasks at prior mean, same
for all arms); sim.py (open-loop on planar.rk4_lag; start-offset noise, 0.02 m/s current, noisy v/a sensing;
estimator uses card lag; Söderström bias correction for errors-in-variables); primitives.py (steps, doublets,
zig-zags, spins, Morelli multisines, free decays, null-space, bollard, torpedo set; footprints checked vs 40 prior
samples + corners, 7 disturbances, 10 % model-form inflation, braking, margin fence + 3 sd + half-length; setup,
reset, decision latency charged; instruction() human text); info.py (vmapped predicted information; D and H_R-A
greedy per water time); c2.py (prior cov, B/null-space, lag-aware, H_R, re-plan each primitive; c2_la lookahead;
recommend(); credit()); baselines.py (protocol, multisine, rhD, rhD_HR, ljung_D, ljung_HR, oracle-θ, random;
citations [verify]).
## Pilot: 900 s budget, 3 vehicles × 2 arenas × 5 seeds × 12 arms = 360 runs, 189 s wall, $0
Invariants: 0 boundary incidents (also 8 seeds × every primitive stress); identical time grid; deterministic.
H_R error ½δᵀH_Rδ (geo-mean [95 % boot CI]); regret arithmetic mean:
| Cell | C2 | Best baseline | Notes |
|---|---|---|---|
| ROV 18×12 | 5.7 [2.0, 24], regret 184 [0.03, 551] (one bad seed) | rhD_HR 2.2 [0.9, 4.4]; ljung_D 2.3, regret 0.17 | oracle 2.7; c2_noHR 2.65 |
| ROV 40×25 | 6.6 | rhD 2.7; ljung_D regret 0.30 | c2_noHR 2.5; oracle 2.5 |
| Cat 18×12 | 1.63 [1.26, 2.08] tie | ljung_HR 1.65 [1.23, 2.23] | regret C2 1.23, ljung_D 0.63 |
| Cat 40×25 | 2.60 | rhD_HR 2.59 | oracle 2.31 |
| Torpedo 40×25 | 0.27 [0.09, 0.84] (~4×) | ljung_D 1.07 [0.09, 7.0] | prior alone 0.31 |
| Torpedo 18×12 | all data arms worse than prior | — | only straight runs fit → envelope verdict |
Headroom: oracle-θ (greedy, θ-aware; not a regret oracle) 0.9–1.17× best baseline → no ceiling; P1 unreadable.
Q4: per-decision median 0.067 s, p95 0.085, p99 0.099 (~110 candidates); 1.0 s charged as water time.
## Why C2 loses on ROV
Low expected error (0.010) but high realised error: H_R targeting concentrates data, truth-only coupling terms →
model-form bias dominates. theory §4 ½bᵀH_Rb bias term not yet implemented.
## Fairness concerns (worker-reported)
(1) prior and truth from same nominal card (violates §6 independence; F1-planar not T1); (2) φ* oracle fit under
misspecification is not best-for-control: dJ < 0 for most arms → clipped regret 0; (3) quadratic H_R poor for torpedo
(prior H_R error 0.31 vs regret 34); (4) baselines hand-tuned, no logged budget, no published-figure reproduction;
(5) protocol uses shared bias-corrected MAP, not plain LS; (6) D-opt data-only vs C2 with prior (c2_noHR isolates);
(7) equal task weights until Q1 freeze; (8) provenance cpu_s_parent misleading (wall 189 s).
## Interface requests (forwarded to harness): residual form of _stage_cost; planar rollout with x0/current
overrides returning body_accel; fit_oracle over supplied envelope / regret-defined M*; DEFAULT_RECIPE.
