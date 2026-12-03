# MVE-Q1 report (worker "harness"; saved by orchestrator, 2026-12-01). 47 min wall, 61 CPU-min, $0.
P4 pass rule as written (ε = 0.10): PASSES all 3 families. Caveats: MPC only on torpedo; CI-strict reading → rov and
torpedo FAIL (5 seeds).
## Setup
M* = rich-class fit (all basis free, full M_A, unlimited noise-free) → reproduces truth card to 1e-12 (torpedo
sway-yaw added mass anchored at oracle; unidentifiable with one rudder). dJ < 0 share: 17.4 % rich vs 15.8 % mask
(806 pairs) — due to ctpid (imperfect models can beat true-model ctpid, e.g. cat eight oracle 0.433 vs prior 0.416).
Fairness: 2 hyperparameters per recipe tuned once per vehicle×task with M* on truth (tune seeds 1000/1001 ≠ eval 0–4),
frozen; budgets ctpid/lqr/nomodel 200 truth evals each, torpedo MPC 50; 6 grid-edge optima (warnings). 5 paired eval
seeds (current ×U(0.7,1.3), direction, gust phase, sensor noise). Models: oracle, oracle_mask, truth, PRIOR-chain proxy,
±25/50/100 % (10 Rademacher directions, scale projected out), nomodel.
## Regret (prior / ±25 / ±50 / ±100 %)
rov station ctpid 0.11/0.14/0.85/29, lqr 0.03/0.05/0.15/1.1; rov step ctpid 2.4/0.37/2.8/152, lqr 2.5/0.29/1.2/4.4;
rov eight ctpid 0.61/0.32/4.9/382, lqr 1.2/0.18/0.80/2.7; cat station ctpid 8.2, lqr 0.37/1.9/7.0/18; cat step ctpid
10.8, lqr 3.8/1.1/8.7/26; cat eight ctpid 0 (prior better), lqr 0.32/0.35/5.9/50; torpedo heading ctpid 0.035, lqr
0.044, mpc 0.32 [0.24, 0.41]; speed 0.90/4.0/0.51; line 0/0.055/0.43. oracle_mask vs M* ≤ 0.005 (except noise cell).
## No-model vs oracle: within ε on rov station (−20 %, CI [−0.28, −0.12]), torpedo line (−2.4 %), line_fast (−0.4 %);
worse elsewhere (torpedo heading 3.5×, speed 3.4×, cat station 2.7×, cat step 0.50, rov step 0.30; vs ctpid/lqr only).
## MPC: Adam 30-iter worst 4.7× → LM on stage residuals, IT_LM = 40: worst 1.2 %, median 0.04 %, 19–26 ms/decision.
rov/cat MPC ~3.5 CPU-h (not run).
## Proposal: ε = 0.10 (committed before results), w_τ = 1/(|T_in| J_τ(K_r(M*))); suite rov step+eight, cat
station+step+eight, torpedo heading+speed; extrapolation cat/torpedo line_fast. Step move sized to pool speed; eight =
0.6 lap.
## Risks: frozen ctpid gains fragile (inflate range); torpedo heading passes at 0.323 vs 0.30; leakage fixed (lqr_gain
used truth thrust gains; MPC dmax still from card).
## Interfaces added: control.stage_residual, planar.rollout, fit.fit_oracle(cls, envelope), truth_samples(envelope),
fit.rich_view, control.DEFAULT_RECIPE = "lqr", make_episode(noisy), tasks.variant, control.HYPER, hyper_grid,
recipe_setup, fit.perturb_direction, mpc_make(solver="lm", iters, block), IT_LM = 40. 41 harness tests pass.
