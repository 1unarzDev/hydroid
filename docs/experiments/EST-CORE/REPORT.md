# EST-CORE report (worker "est-core"; saved by orchestrator, 2026-12-02). 30 tests pass. Interim: cov-3 (multi-start) queued.
API hydroid/est/core.py: estimate(data, structure, prior=None, method="oe"|"ee", anchors=None, qualify=True) →
EstimateResult (scale-free mean; FIM, sandwich, block-bootstrap cov; disturbance model; qualification; identifiability;
ModelCard). Structure: shared/per-thruster gains, fin/wrench input, optional deadband/voltage, lag/delay free/fixed/
profiled, scale-free or anchored. Logs: qualify → EE start → OE (default, optional Gaussian prior MAP) — reproduces
EST-OE within ~0.15 sd. Design segments: EE port of design prior + Söderström/EIV + weights + lag profiling + structure
ensemble. Multi-start OE (EE fit, prior mean, nominal card; best by noise-aware NLL) + fit_quality flags.
Design adapter (est/design_adapter.py): CorePosterior / credit match design signatures; patched_design() runs every arm
on est.core; c2, protocol_ls, random arms identical (diff 0.0, tested < 1e-8) → ONE CORE for design + log pathways.
## Coverage of φ_pseudo-true (nominal 0.95): FIM / sandwich / bootstrap
OE in-class 36 runs: 0.848 / 0.918 / 0.815 (rov/cat/torpedo FIM 0.73/0.87/0.98). OE F1b 31 runs: 0.743 / 0.796
(0.845 with 20-s blocks) / 0.632. K9 iid EE T0: 0.95 / 0.93–0.94 / 0.93; F1b: 0.88/0.93/0.89 FIM, sandwich 0.94.
K9b trajectory EE T0: 0.94–0.96 / 0.90–0.91 / 0.93–0.95; F1b (rov/cat/torpedo): FIM 0.44/0.45/0.77, sandwich
0.83/0.83/0.90, block bootstrap 0.88/0.88/0.92. Default covariance → block sandwich (OE bootstrap freezes noise model →
too narrow). Finding: rov OE has a wrong local optimum (u|u| → 0, linear surge damping ≈ −10, noise ×6): hit by the
in-class rov reference rerun and F1b rov seeds 17/18 → low rov F1b coverage is optimiser failure; multi-start fixes
seed 17 (noise 0.0104 → 0.0019). EST-OE rov single-start numbers should be re-checked with multi-start.
Gaps: no OE for design segments (no pose/heading); wrench path untested; OE sandwich still under-covers on F1b cat
(0.80). Spend ≤ ~$1.6 upper bound (cancelled 125 jobs); cov-3 55 jobs queued (~$0.5–0.9).
