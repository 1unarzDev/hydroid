# MVE-Q1b report (worker "q1b"; saved by orchestrator, 2026-12-02). F1 (T0-like per D0029). ~44 core-h.
Frozen rule + D0029 amendment (eval seeds 100–119, Holm over task × primary recipe per family, oracle-floor rule).
## Suite per family (no-model gap / LQR prior regret / MPC prior regret, 95 % CI)
cat station 6.59 [3.38, 9.80] / 0.38 [0.32, 0.44] / 7.53 [6.25, 8.81] → qualifies
cat step 3.06 [2.63, 3.50] / 3.84 [3.62, 4.07] / 10.5 [9.1, 11.8] → qualifies
cat eight 3.61 [2.67, 4.55] / 0.44 [0.29, 0.60] / 14.8 [14.4, 15.1] → qualifies
cat line_fast (extrap.) 3298 [922, 5675] / 1147 [595, 1699] / 12.5 [11.6, 13.3] → qualifies
rov step 0.246 [0.130, 0.361] / 2.68 [2.09, 3.27] / 0.035 [−0.05, 0.12] → fails (Holm p = 0.064 on no-model)
rov eight 0.242 [0.046, 0.438] / 1.58 [1.06, 2.10] / 0.069 [−0.01, 0.15] → fails
torpedo speed 3.73 [2.98, 4.48] / 3.59 [3.26, 3.93] / 0.55 [0.45, 0.65] → qualifies
torpedo heading 3.00 [2.83, 3.18] / 0.04 / 0.32 [0.295, 0.345] → fails (0.295 < 0.30)
torpedo line_fast (extrap.) 0.073 [−0.02, 0.17] / 0.03 / 0.05 → fails
Oracle floor: identifier-class regret ≤ 0.014 everywhere (no floor-limited task).
FINAL SUITE: cat {station, step, eight} + extrap line_fast; torpedo {speed}; rov NONE → removed from TTR claims.
## Findings
MPC on the PRIOR is already control-ready for the ROV (regret 0.035 / 0.069) → characterization matters for ROV only
under LQR. Cat MPC breaks on the prior (7–15×). No-model arm never within ε of oracle on candidate tasks (ROV gap
~0.24; cat/torpedo 3–7×; cat line_fast catastrophic, 334 vs 0.10); vs LQR alone it ties/beats oracle on rov/cat eight.
Readiness at ε = 0.1: most ±25 % models not ready on cat/rov (0–60 % of directions), almost no ±50/100 %; torpedo
heading 70–100 % ready at all levels. Clipping: 12 % of model arms, 14 % of paired seed differences. Per-model retune
(secondary) barely changes LQR prior regret but cuts cat line_fast LQR 1147 → 5.3.
## P2b stress (truth yaw/surge damping ×3; prior unchanged; M* refit; recipes retuned; 320 verdict cells)
Verdicts unchanged 75.3 % (85.9 % excl. cat line_fast) vs bar 90 % → FAIL. Recipe-ranking τ min −0.67, mean 0.30
(bar 0.8) → FAIL. Model-ranking τ 0.06 (torpedo speed) – 0.81 (cat step). Suite under stress: cat station/step/eight
unchanged, cat line_fast drops, torpedo heading joins, rov empty.
## Caveats: stressed rov eight MPC noise-dominated (truth vs M* 26 % cost gap); torpedo base MPC tuned on 50 truth
runs (others 200); remaining edge hits on torpedo heading frozen ctpid/no-model (wide-grid no-model interior, gap ~3).
Failures: q1b-tune-1 tripped (thread pools + ~6 GB/job at MPC batch 25) → q1_cell.py thread limits, affinity, batch
10 (~0.8 GB); tune-2/-3, eval-1/-2 zero failures. One freeze cell from identical local run (provenance). Not run: MPC
per-model retune; DEV300 membership wave.
