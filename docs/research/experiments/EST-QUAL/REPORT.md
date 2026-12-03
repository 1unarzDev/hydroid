# EST-QUAL report (worker "t4-data"; saved by orchestrator from final reply, 2026-12-01)
Changes: which log segments are trusted and which parameter combinations are fitted (C3; algorithm + infra).
Re-run: `cd ~/hydroid && OMP_NUM_THREADS=4 nice -n 15 python3 -I docs/experiments/EST-QUAL/run.py 80` (72 s, 70 MB).
## Code
- hydroid/est/qualify.py: qualify(log, thrust_map) → 10 s segments usable/weight/reasons + log summary;
  corrected_log(). Log-level: model-free sensor↔GT offset (gyro vs GT yaw rate, negative allowed), residual cmd lag,
  gyro bias/drift, voltage sag (thrust at logged V), NaN=stop, command-only thrust → scale-free fit. Segment: GT
  coverage, closed-loop (mode flags, else command not a static pilot mix and residual explained by state; slowly
  varying reference allowed), untestable, deadband/idle, NaN, tether > 10 N, inconsistent (surge gain ≤ 0 or < 0.4×
  log median).
- hydroid/est/reparam.py (theory §3): k·f = Φθ + Ξξ; without anchor only φ = θ/k (+ k/M, D/M) with serial-correlation
  covariance; sensitivity Jacobian has exact scale null direction; identifiability() SVD; apply_anchor (bollard/bench
  gain or weighed mass + added-mass prior, MC propagation); schur_info_loss (theory §5); blocks_from_log.
- tests/test_est.py 10 pass (synthetic surge+yaw, installed k = 0.6 × bench, yaw disturbance, mocap dropouts).
## Synthetic validation (80 logs: 20 clean, 60 with defects at p = 0.5)
offset ±0.15–0.6 s 28/28, FP 0/52, err 0.008/0.017 s; gyro bias 28/28, FP 0; sag 31/31, FP 0; deadband 100 %
(FP 0 of 1842); NaN 100 %; unmeasured tether 79 % (FP 0.1 %); closed-loop 65 % when feedback ≥ 5 % of cmd variance,
19 % below (converged heading hold, small action; bias impact not yet quantified). Clean usable 99.9 %.
Qualified vs naive median rel. error of θ/k: M_u 3.7 vs 14.7 %; D_u 6.0 vs 19.6; D_uu 1.9 vs 6.9; M_r 13 vs 29;
D_rr 7.5 vs 10; D_r 42 vs 51 (D_r practically unidentifiable). Naive p90 72–115 %. Mass anchor (5 % sd) → k within
3.6 % median, 6.5 % p90.
## D1/D2
Offsets match T4 per run; residual negative lag on D1 random/8 m/10–14 m (extra timestamp offset). Gyro bias D1
0.060–0.069 (limited), 0.014–0.017 (unlimited); D2 ≤ 0.0024. Closed-loop: D2 stabilized 100 % (0 usable), D2 manual
0 %, D1 unlimited circle 0.78 / random 0.45 / serpentine 0.55. Tether: D1 limited 44–100 % flagged → 0–44 % usable.
Usable: D2 manual 0.89–0.99; D1 unlimited 0.22–0.50. D1 limited after qualification M_u/k = 31.6 ± 1.3 vs unlimited
29.5 ± 1.7 (T4 raw: negative) → qualification removes contamination.
Identifiability: shared k → rank 8/9 (null: k with M_r, D_r); separate gains rank 8/10; anchoring M_u → full rank,
cond 12–25. Bias nuisance inflates D_u variance 1.5× (D2), 2.0× (D1).
Ratios: D2 k/M_u 0.0243 ± 0.0006, D_u/M_u 1.44 ± 0.11, D_uu/M_u 1.93 ± 0.17, k/M_r 0.587 ± 0.005; D1 k/M_u
0.0339 ± 0.0019, D_u/M_u 0.78 ± 0.16, D_uu/M_u 1.94 ± 0.26. Anchor M_u 19.9 ± 3.3 (D2), 17.5 ± 2.9 (D1, assumed) →
k = 0.48 ± 0.08 / 0.59 ± 0.10: installed thrust ≈ half bench T200 → T4's inflated masses are a scale effect.
D1 yaw D_rr/k = −0.44 ± 0.06 (non-physical; D_r/D_rr trade-off; H5/H9 signal).
## Limits
Closed-loop test needs pilot/reference stream; small-action feedback missed; inconsistency check relative to log
median; closed-loop bias in φ unquantified. One 10-s pytest at 1.87 GB MemAvailable before gating.
