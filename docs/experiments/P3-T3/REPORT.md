# P3-T3 report (worker "p3-t3"; saved by orchestrator, 2026-12-02). Plan committed 9b78263 before results.
Wave hydroid-p3t3q1-1 (10 + canary, 0 failed, 4.0 job-h, ≤ $0.10). Design wave NOT run (pre-registered stop).
## T3 ROV truth (hydroid/truth/t3_rov.py + t3_rov_anchors.json): non-hydrodynamic draws as F1b (stream [seed,1,13]);
CFD-anchored hydrodynamic terms = rigid-body + (μ + σ·z)(1 + 0.30·w), z ~ U(−1,1) per coefficient, w ~ U(−1,1) per
row; diagonal damping clamped ≤ 0 (17/20 seeds clamped ≥ 1 term; X_u, Y_v|v|, N_r anchors straddle 0); F1b with
crossflow = 0 (strip never active on F1b ROV, 0/60 seeds, because GEN N_r|r| = +0.07 is clamped to 0). Identifier
side (prior, library, frozen hyperparameters) unchanged.
## Frozen Q1 rule on T3 (seeds 400–419, Holm)
step: LQR prior regret 3.00 [2.40, 3.60] ≥ 0.3 ✓; no-model gap 1.89 [1.51, 2.27] ✓; identifier-class vs M* floor FAILS
(LQR: 10/20 seeds diverge closed-loop; finite seeds 7.5 [2.1, 12.9]; MPC 5.4 [2.2, 8.7]).
eight: LQR prior regret −0.20 [−0.54, 0.14] ✗; MPC qualifies on prior but floor 3.9 [1.2, 6.6].
→ ROV has NO TTR task on T3. P3 τ not computable → not met; "sensitive to simulator structure" qualifier stays.
Bug found: q1b_analyze.evaluate silently passes the floor when NaN (NaN > ε/3 is False); p3t3 q1_rule treats NaN
as failed controller (Q1-F1B had 0 non-finite episodes → unaffected).
Sensitivity (1 seed, outside frozen rule): with design-wave regret settings (gentler LQR), in-class regret 0.127
(step 0.046, eight 0.209) → floor near ε.
## What survives realism: characterization matters on T3 (prior regret 3.0, no-model gap 1.9); model-form floor finding
strengthens: identifier class lacks the u·v sway lift term (CFD Y_uv = −32), absorbed into Y_ur / Y_v → best in-class
model not control-ready under LQR or MPC.
