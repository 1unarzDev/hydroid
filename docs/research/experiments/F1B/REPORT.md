# F1B report (worker "truth-f1b"; saved by orchestrator, 2026-12-02). tests/test_truth.py 26 pass. ~$0.49 (upper bound).
F1b truth (hydroid/truth/): same conventions as planar + 3 fluid-memory states. Out-of-class effects with knobs:
cross-flow strip drag (calibrated to card in pure sway/yaw; replaces card quadratic cross-flow), thruster inflow loss
(advance/wake), cross-flow thrust deduction, jet interaction, Coandă hull loss, prop-slipstream on torpedo rudder,
wall effect by method of images (sphere bank suction < 1e-3), first-order passive fluid memory, ROV tether drag.
Knobs 0 → identical to F1 (max diff 0.0); passive at defaults and range tops. Jet ~1e-7 (no jet hits another
thruster on vectored ROV / X-cat); wall ~3e-4 away from walls. Rich-class relative residual on F1b: ROV 7.7 %,
cat 9.1 %, torpedo 2.6 % (F1 ~1e-15) → F1b is outside the rich identifier class.
## K9 (exact protocol, 200 reps; replication on F1 0.922 = DIAG-0)
iid samples: T0 0.953 / sandwich 0.946; F1 0.922 / 0.943 (misfit/noise 1.1); F1b defaults 0.881 / 0.947 (4.1);
F1b top-of-range 0.886 / 0.947 (5.1) → pre-set K9 still FAILS (< 0.85 not reached). 40-s trajectories: T0 0.936 /
0.933; F1 0.436 / 0.423 (2.8); F1b 0.438 / 0.406 (8.2). Cat/torpedo exact: 0.935 / 0.888; torpedo trajectories F1
0.950 vs F1b 0.773. Worker reading: with iid samples misspecification acts as heteroscedastic noise (FIM plateaus
0.88–0.89, sandwich repairs); on consecutive trajectory samples coverage collapses even on F1 while in-class control
covers → the pre-set K9 protocol cannot see misspecification; F1 was not too weakly misspecified for the identifier
mask. Rule not changed by worker.
## Oracle floor of rich-class M* on F1b (NRMSE: 1-step / 2 s / 10 s): ROV 0.077/0.185/0.189; cat 0.031/0.107/
0.108; torpedo 0.037/0.262/0.625. Regret MPC(M*) vs MPC(true F1b) (5 seeds, frozen suite): ROV +0.046, cat +0.009
(clipped 0.031, noise level), torpedo +0.097 (clipped 0.120; speed +0.24) → torpedo (and probably ROV) exceed ε/3.
LQR(M*) vs true MPC dominated by recipe gap. Caveat: ROV/cat MPC untuned (1,1) → not a ceiling.
Hook: `truth.factory("F1b"|"F1", v, pool=None, overrides=None, **knobs)`; T.params(task); T.make_episode(recipe,
traj, noisy) incl. "mpc_true"; T.rollout; T.simulator / T.execute (design.sim); T.truth_samples / T.fit_oracle;
T.step_np. Assumed values to check: torpedo prop diameter and V0 = 3 m/s, catamaran length 1.0 m, tether 7.6 mm.
Local OOM kills (4.3–4.7 GB; sampler leak fixed). Cluster hydroid-f1b-regret-3 (11 jobs); -2 tripped (docs/ not shipped).
