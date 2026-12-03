# EST-OE report (worker "est-oe"; saved by orchestrator, 2026-12-02). Exploratory (F1/logsim; T0-like except "out" tier).
Built: hydroid/est/oe.py (multiple shooting on scale-free coords; latent velocity; AR(1) disturbance knots 0.25 s,
1-s segments; estimates delay (err ~6 ms) + actuator lag; M ≻ 0 and passive damping via parameterisation; no-DVL log
helper; real-log builder; frozen-parameter smoother), est/uq.py, est/adequacy.py, est/cldetect.py, est/oe_runner.py
(cluster runner; "truth_factory": "module:function"), tests/test_est_oe.py (6 pass).
## 1. OE vs EE, same sensors (pose + heading + gyro; 3 veh × 4 profiles × 5 seeds; medians φ / os / 5-s ms)
rov EE-pos 0.35/0.41/0.54 vs OE 0.064/0.13/0.11; cat 0.22/0.25/0.35 vs 0.033/0.050/0.068; torpedo 0.53/0.29/0.11 vs
0.45/0.20/0.046. OE wins φ in 80–90 % of logs, ms in 85–100 %. EE with GT velocity (DVL-like ref) no better
(rov 0.33/0.46). Estimating delay/lag ≈ half the gain. Cost 20–50 s/log vs ~1 s. Autopilot transit: φ ~0.7 all
methods; OE ms 0.8–1.1 where EE blows up.
## 2. UQ (3 tiers in/mis/out × 3 veh × 10 seeds; train 70 % of 400 s, calibrate rest, test independent 300 s)
K9 (FIM 95 % CI coverage of long-log 2400-s pseudo-true φ): in 0.83, mis 0.58, out 0.65 → K9 behaves as expected
when misspecification is real (rov out 0.43, cat mis 0.75, cat out 0.58; rov in-class already 0.69 (OE covariance
over-confident); rov-mis 0.07 suspect (reference ~55 SE away, different optimum); torpedo ~0.91 all tiers (weak
misspecification)). Bands (velocity at 1/2.5/5 s): own (params + disturbance) 0.93/0.94/0.93; ensemble + conformal
0.98/0.98/0.98 (wider 1.3–1.8 vs 0.9–1.3). Param-only band 0.15 = definition artefact (no disturbance/noise).
## 3. Adequacy (H9 seed): held-out predictive test power rov 1.0 (mis) / 0.8 (out), FA 0.2; cat 1.0, FA 0; torpedo
0–0.1; pooled power 0.67 at FA 0.07 → only cat meets H9 bar. Disturbance-score test fails (FA 0.5–1.0): negative.
## 4. CL detector (known PID structure): detect rov 0.88, cat 0.95, torpedo 0.87; FA 0/0/0.01 (old test 0 % on
rov/cat); missed-segment bias rov 0.25→0.045, cat 0.13→0.029. Real D2: manual 5 %, stabilized 96 % flagged.
## 5. Real data: D2 cross-bag 5-s surge OE 0.61 vs EE-pos 0.70 vs EST-MINE 0.72 (10_30→11_06); 1.56 vs 1.70 vs
2.08 (11_06→10_30); OE slightly worse yaw one-step. D2 bands: own 0.77 / ens+conf 0.97 (cheap: very wide); reverse
0.46 / 0.57 (extrapolation beyond speed/voltage envelope). D1: OE improves 5-s surge in 3/4 pairs, yaw mixed; own
band 0.73–0.91, ens+conf 0.89–0.99 (26–40 test windows).
Cost ~13.8 core-h (~$0.5 incl. box overhead). Campaigns estoe-grid-1, estoe-uq-4 (uq-2/-3 superseded).
Limits: bands scored vs simulated true velocities from true initial state; OE covariance over-confident in-class (~0.8).
