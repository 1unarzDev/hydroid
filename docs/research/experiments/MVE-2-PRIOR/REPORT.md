# MVE-2-PRIOR report (worker "learn-c6"; saved by orchestrator, 2026-12-01). DEV300 only; exploratory; generator-circular.
Verdict: in-family a morphology-conditioned learned prior clearly beats physics and recalibrated priors; LOFO only the
hybrid GP is ≈ Pcal and every learned prior worsens downstream estimates. H7 seed NOT supported (wrong sign). H8: OOD
flags held-out family trivially; for "learned worse than physics" only downstream disagreement is useful.
## Prior quality (out-of-fold, 300 vehicles, 3298 scale-free log targets; vehicle-bootstrap 95 % CI)
P (physics): NLL 3.03 [2.77, 3.29], 90 % cov 0.59, MAE 0.68 (overconfident). Pcal (P + per-target bias/sd): cv5 NLL
0.74, cov 0.91, MAE 0.51; LOFO 1.56, 0.76, 0.64. H_gp_cal (residual GP on P, inner-CV variance): cv5 NLL 0.20
[0.15, 0.26], cov 0.93, MAE 0.30, ΔNLL vs Pcal −0.53 [−0.57, −0.50] (all families); LOFO 1.44 [1.31, 1.58], cov 0.84,
ΔNLL −0.12 [−0.17, −0.07] (ROV −0.01 [−0.15, 0.14], torpedo −0.41, mono 0.00, multi −0.13). L_gp_cal LOFO +1.78
[1.33, 2.25] (ROV +6.0); H_ens_cal LOFO +0.58 [0.24, 1.00]. Raw ensembles cover 66 % (recalibration required).
Gains in-family: dl_u 1.05→0.37, dl_r 2.31→0.57, dq_u 0.78→0.31, k_v 0.50→0.22; added mass ~unchanged. LOFO gains
vanish except actuator gains (k_u NLL 0.90→0.32).
## H7 (gain vs arena deficit; 1-DOF Fisher proxy, 60 s, 18×12)
Prior-level gain vs deficit: Spearman −0.20 [−0.24, −0.16] (per vehicle×target), −0.35 [−0.44, −0.21] across modes →
kill zone with wrong sign, robust to ε ∈ {0, 0.1, 0.3}. Post-budget gain +0.28 in-family (mechanical), −0.16 LOFO
(wrong learned prior persists where pool can't correct).
## H8 (fallback; scored on "learned worse than physics", D0029)
Family flag AUROC 1.00 (trivial). Prior-level LOFO (12 % worse): NN AUROC 0.55 [0.47, 0.61], disagreement 0.20.
Downstream LOFO (75 % worse): disagreement 0.86 [0.80, 0.91] (protocol), 0.64 [0.57, 0.72] (C2); NN ~0.5. Downstream
in-family: NN 0.68 [0.61, 0.74] (protocol). Fallback target should be Pcal (parity), not raw P.
## Downstream (hydroid.design, 360 s, 18×12, shared H_R, 285 vehicles, cluster)
perrP log(learned/physics) at 360 s: in-family protocol −0.10 [−0.18, −0.03], C2 +0.02 [−0.05, 0.09]; LOFO protocol
+0.56 [0.46, 0.67], C2 +0.41 [0.33, 0.50]. vs Pcal in-family −0.31 / −0.24. TTR (half physics-prior error, censored
360 s): in-family protocol −49 s [−64, −36], C2 −43 s [−56, −31] (ROV-driven: −194 s, 76 % vs 18 % reach); LOFO −10 s
(ROV only), C2 −6 s [−16, 4]. H_R error log ratio: in-family protocol +0.26 [−0.01, 0.54], C2 +0.44 [0.19, 0.68];
LOFO +1.28 / +1.03; by family ROV −1.03 (better), torpedo +1.92 (worse; Pcal also +1.95 → target/φ* mismatch).
## Risks: generator-circular (learned prior corrects systematic truth-vs-prior chain gap, e.g. ROV yaw linear damping
~80× low in P); targets ≠ identifier pseudo-truth φ*; deficit proxy 1-DOF; design H_R non-finite for sway-underactuated
monohulls, 15 ROV eigh failures; class-keyed gains; LOFO over 4 distinct families is coarse (needs UNUSUAL split).
Invariants: no TEST/UNSEEN seeds (2,000,000–2,300,107), no truth/health/family features, LOFO disjoint; 9 tests pass.
Cost ~8.3 core-h cluster (<$0.05).
