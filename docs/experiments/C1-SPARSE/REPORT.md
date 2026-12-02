# C1-SPARSE report (worker "theory-c1"; saved by orchestrator, 2026-12-02). ~$0.8–1.5 cluster + 6 CPU-h local.
Bottom line: 1-DOF bound now FORMALLY CERTIFIED at order 3 (all 99 cells) and tighter at order 4; 3-DOF bound valid
but loose and arena-insensitive at order 3 (sparse and dense) → H1b NOT supported (fitted Π regression predicts
better). theory.md §2–3 updated (P1–P8 "(MVE-Q3, D0023)" + "(C1-SPARSE)").
## Orders: 1-DOF order 3 all 99 cells; order 4 on 3 cells + 1 lag cell: certified relSD_γ 3.24/1.97/1.59 (Π1 0.45/1/2.2)
vs order 3 2.33/1.54/1.45 vs achieved 4.24/2.45/1.80 → tightness ~0.6 → 0.76–0.88. 3-DOF order 3 sparse (per-DOF
velocity, pose, pose×velocity blocks; ~400 MB, ~8 min/param) and dense (620×620, SCS 20k it, ~1.3 GB): catamaran Xuu
certified 0.40–0.44 at both 1 m and 6 m vs achieved 3.1 / 1.1 → arena-blind (holonomic vehicle circles/translates in a
small box; needs higher-degree position × heading × velocity moments).
## Actuator lag (1-DOF model, relaxation, simulator, optimiser): chattering artefact gone; Π4 = 25 certified thrust-gain
floor 0.200 → 0.224 (lag 0.1 t0) / ~0.26 (0.3 t0) vs achieved 0.227–0.231 / 0.270–0.301 (tightness 0.97); 0
violations vs 34,545 random + 96 optimised lag trajectories.
## Certificate (hydroid/theory/certify.py): duals rounded to exact rationals, PSD multipliers as Q·Qᵀ, LP re-optimises
equality multipliers, bound evaluated exactly. 1-DOF order 3 certified on all 99 cells (certified/numeric 0.99986–1,
slack ≤ 4e-4, 0/1,784 stored trajectories exceed); lag and order-4 cells certified. 3-DOF certified valid but SCS
under-converged (one dense cell 0.86 vs sparse 1.19, wrong way).
## Validity incident (caught, fixed): wrong scaled-force bound (|τ| ≤ 1 vs allocation 2.83) gave an INVALID 3-DOF bound
1.23 vs achieved 1.14; fixed + every relaxation now unit-tested against simulated admissible trajectories (12 pass);
pre-fix logs in raw/invalid_before_fix/.
## H1b (underactuated catamaran, no sway force; 12 cells: yaw lever {0.15, 0.45} × m22 {45.8, 80} × L {1.5, 3, 6} m,
30 s; target Yvv/m22): fitted Π regression (LOO) Spearman 0.85, AUC 0.89; certified dense order-3 bound 0.67; sparse
0.60, AUC 0.83. 0 false-infeasible, 0 violations, tightness ~0.2–0.28; tracks yaw lever and m22, weak arena dependence.
## Labels from own SLSQP + 1e4 random per cell (R6 circularity remains; optimiser weak in H1b, 3 admissible designs/cell).
Missing: dense order-3 cat 1 m (cancelled), sparse 1 m Xu probe, Yv/m22 in H1b, 3-DOF lag solves.
Next for informative 3-DOF: higher-degree pose × heading × velocity blocks or order 4 (more RAM, better solver
accuracy); design-c2 labels to remove circularity.
