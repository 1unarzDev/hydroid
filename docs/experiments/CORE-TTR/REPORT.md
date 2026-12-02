# CORE-TTR report (worker "core-ttr"; saved by orchestrator, 2026-12-02). Plan pre-registered (71b6415). F1b ROV
step+eight LQR, pool18x12, seeds 600–619, protocol_ls design (primary), multisine (exploratory, 19 seeds), log pathway
(exploratory). hydroid-corettr-4 159/161 done (2 multisine OE chunks cancelled under stall rule); corettr-1..3 infra trips.
~$0.75 incl. aborted attempts.
## Primary (protocol_ls; RMST 900 s; 4000 seed bootstrap)
ls: RMST ε0.1 750 [670, 830], ε0.2 400 [347, 471]; ready 0/0.45/0.95 (ε 0.05/0.1/0.2); final regret 0.19 [0.17, 0.21].
ee: 793 [703, 866], 395 [337, 480]; 0/0.30/0.90; 0.15 [0.13, 0.17].
oe: never ready (900/900); 0/0/0; final regret 1.97 [1.85, 2.12].
ls/oe RMST ε0.1 0.83 [0.74, 0.92] → OE SLOWER (kill line 1.1); ε0.2 0.44 [0.39, 0.52]; final-regret ls/oe 0.095.
ls/ee 0.95 [0.85, 1.05] (ε0.1), 1.01 (ε0.2) → no TTR difference; ee final regret 21 % lower (ls/ee 1.27 [1.15, 1.40]).
Drift (> 1.5ε ≥ 2 checkpoints): ε0.1 ls 6/9, ee 1/6; ε0.2 ls 0/19, ee 4/18.
Multisine: no estimator ever ready; final regret 2.07/1.94/1.94. Compute per update ls 0.001 s, ee 0.01 s, oe 114 s
(p90 243 s; ~34 min/run; multisine 260 s, ~2 h/run).
Log pathway (600-s lawnmower log + OE mining + 120-s completion + OE): 0/20 ready; median regret 2.56 → 16.1 after
completion; 10/20 blow up > 10; protocol+ls from scratch better (ratio 0.83 [0.74, 0.92]).
Why OE fails (seed 601 only): OE thrust gains stay at prior (surge 1.48 = prior) while in-class best fit wants 4.25 (ee
3.68) — implying effective surge mass ~8 kg < 13.9 kg rigid body; F1b thruster losses / frequency-dependent added mass
make LQR want an EFFECTIVE model; OE stays near physical mass. Mapping to controller coords checked (|z| ≤ 1.3); OE
position residuals ~4× assumed noise (model-form error).
Verdict: C3 NOT a time-to-control-ready gain on F1b; EE lower final regret only; OE + log pathway negative.
