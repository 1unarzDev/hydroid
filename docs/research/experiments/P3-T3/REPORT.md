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

# STRUCT-T3 (same worker; plan committed d0da5bc before runs). 20 seeds 400–419; augmentation = Y_uv + N_ur
(N_uv already free). ~4.9 job-h (~$0.13).
Floor (identifier class vs M*, NaN-aware): step LQR base 7.50 [2.13, 12.87] (10/20 diverge) → augmented −0.11
[−0.14, −0.08] (0/20 diverge) → PASSES pre-registered ≤ ε/3 → structure is the binding constraint on T3.
eight LQR 4.14 → 0.066 [0.025, 0.106] (median 0.029); step MPC 5.55 → 0.114 [−0.01, 0.24]; eight MPC 4.23 → −0.086.
Base floors reproduce P3-T3 exactly. Fitted Y_uv −10.5…−29.5 (CFD −32 ± 11); N_ur −0.8…−2.5.
Adequacy test (held-out predictive, protocol_ls T3 data ~263 s/seed, fit 70 % / test 30 %): base vs augmented flag
8/20 = 0.40 [0.22, 0.61], median held-out gain 0.6 % → H9 NOT met (needs power ≥ 0.8). Augmented vs +linquad 13/20
(flag rate, T3 has other out-of-class effects); base vs base+linquad 14/20.
KEY: two terms that remove a ~7.5× control floor improve held-out prediction by only 0.6 % → prediction-error
adequacy tests cannot see control-relevant structure; adequacy must be judged by control performance (cf. D0049).
q1b_analyze.evaluate NaN fix: non-finite → regret +inf, n_nonfinite reported; finite cases unchanged; Q1-F1B / MVE-Q1b
unaffected; re-applied to P3-T3 gives same verdict. Stall rule applied to seeds 402, 413 (rerun as struct-2).

# AUDIT (D0057; in hydroid-structsel-2; not pre-registered; audit_sanitize.json)
Raw base oracle card (fit_ls, bollard) has negative per-thruster kr (seed 400: 0.12, −1.75, −0.45, 0.18) and low M_vv;
augmented card has neither. Shared-gain conversion alone doesn't fix it (mean kr < 0; step LQR 26.0, 5/20 diverge).
Floors vs M* raw → converted + sanitized (kr floored at 0.2 × card kr — imposes prior physics):
base: step LQR 7.50 (10 div) → −0.225 [−0.32, −0.14] (0 div); eight LQR 4.14 → 0.165 [0.11, 0.22]; step MPC 5.34
(reported 5.55; unexplained) → 3.43 [1.77, 5.09]; eight MPC 7.02 → 0.293 [0.13, 0.45].
aug: step LQR −0.112 → −0.133; eight LQR 0.066 → 0.051; step MPC 0.116 → 0.332 [0.14, 0.52]; eight MPC −0.076 → −0.078.
Paired base_san − aug_san: eight LQR +0.114 [0.087, 0.143] (20/20 aug better); step MPC +3.09 [1.82, 4.69] (20/20);
eight MPC +0.37 [0.20, 0.58] (18/20); step LQR −0.092 [−0.18, −0.004] (base better).
READING: the step-LQR "7.5 floor" headline was an unsanitized-card artefact; a real structure deficit remains on eight
LQR and both MPC tasks.

# EXPLORATORY T3 design wave (D0059; step only; cannot change P3). hydroid-p3t3rep-1 81/81, 7.8 job-h (~$0.07).
RMST ε0.1 (s) / ready 0.1 / ready 0.2 / regret 300 s / 900 s: ceiling 789 [675, 900] / 3/20 / 7/20 / 0.52 / 0.30;
protocol_ls 900 / 0 / 0 / 1.70 / 0.46; c2b 900 / 0 / 1 / 0.99 / 0.78; c2 900 / 0 / 1 / 0.90 / 0.85; prior 2.91.
P1 headroom 1.14 [1.00, 1.33] at ε 0.1 (censoring-dominated); 1.41 [1.14, 1.88] at ε 0.2. C2/C2b capture none.
Drift reproduces for the ceiling (3/3 lost ε 0.1, median 28 s; 5/7 lost ε 0.2). Kendall τ vs F1b (5 arms, tau-b):
final regret 0.80 [0.60, 0.80] (step+eight ref), 1.00 [0.80, 1.00] (step-only ref); RMST 0.76/0.67 (fragile, ties).
0 boundary incidents. Qualitative picture (ceiling fastest; protocol_ls best non-oracle; C2/C2b no headroom captured;
readiness temporary) carries to CFD-anchored truth; P3 still formally not met.

# REOPEN (D0058 → D0059; q1_t3_proj.json; hydroid-p3t3proj-2, 21/21). Minimal admissibility projection (per-thruster
kr ≥ 1e-3 × card kr; M PD; no prior floors, no gain merging): M* unchanged (kr ≥ 0, λmin(M) 0.41); identifier-class card
negative kr on 10/20 seeds. step-LQR identifier vs M*: minimal projection 29.6 [13.2, 45.9] (0 diverge) → floor-limited;
design sanitize −0.22 [−0.33, −0.11] → passes. On the 10 already-admissible seeds the floor is 7.5 (median 6.4); on the
10 negative-kr seeds clipping removes divergence but floor median 50.5. eight-LQR: prior regret −0.20 → fails; floor 43.6
(minimal) / 0.063 (sanitize). MPC step/eight 4.2/3.8 (minimal) / 2.55/0.20 (sanitize). Verdict (D0059): frozen "no TTR
task on T3" STANDS; design sanitize passes only via prior-informed clamps (kr ≥ 0.2 card, damping ≥ 10 % nominal,
M_dd ≥ 0.5 M_RB) — 'low damping' here refers to these clamps; the audit itself reported low M_vv.
KNOWN DISCREPANCIES (unexplained, flagged): base MPC floors differ between STRUCT-T3 and the audit/reopen runs
(step MPC 5.55 vs 5.34; eight MPC 4.23 vs 7.02); same seeds, recomputed in separate waves; no verdict depends on them.
