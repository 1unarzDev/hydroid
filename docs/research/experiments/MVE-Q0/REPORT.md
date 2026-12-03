# INFRA-F1-3DOF / MVE-Q0 / DIAG-0 report (worker "harness"; saved by orchestrator, supersedes INFRA-F1-3DOF/REPORT.md)
## INFRA-F1-3DOF: done. tests/test_harness.py 41 pass (all tests/ 71 pass, 172 s).
Bugs fixed: (1) fit.py scale unanchored (weighed M_RB does not fix scale with free M_A + gains) → anchor="bollard"
default (thr: forward gains fixed; torpedo: prop gain + sway added-mass prior); (2) float32 regressors → planar.phi_np;
(3) thruster LQR sign (positive feedback); (4) MPC zero gradient at zero command on quadratic thrust + tanh
saturation → smooth signed sqrt, W_MAX=±3; (5) truth delay rounded to control periods → substep resolution;
(6) lag integration first order → planar.rk4_lag exact at RK4 stages; (7) nomodel recipe missing → nomodel_model,
nomodel_gains, tune_nomodel (8×8 grid on truth).
Interfaces: fit_oracle(..., anchor="bollard", return_info); fit_ls; regressor; make_episode(v, recipe, traj=False);
planar.{phi_np, rk4_lag, coriolis_theta, fossen_vehicle}; control.{delay_substeps, nomodel_*, W_MAX}.
## MVE-Q0: PASS. float32, 3 seeds, 60 s, 114 CPU-s.
marine6_ref planar slice worst 9.0e-7; PythonVehicleSimulator (a93d193) REMUS100 9.4e-7, Otter 4.9e-6; analytic
surge accel/braking worst 3.8e-6 (rule 1e-3). Unmappable terms neutralised in references (PVS dynamics code
unchanged; forces via gvect): REMUS cross-flow strip drag (U², v² in surge), exp(−3U) linear damping, advance-ratio
thrust, rudder lift ∝U², rudder drag ∝δ², prop roll torque, CG offset; Otter cross-flow, CG/payload offsets, payload
restoring; marine6 lacks |v|r, |r|v and Prestero lift/rudder.
## DIAG-0: hydroid/diagnostics.py (python -m hydroid.diagnostics --level F1 --out DIR [--quick] [--only ...]).
32 pass, 1 fail, 3 warn, 6 n/a. K1 closed-loop gain bias 53 % vs 0.08 % open loop; K3 cond 1.1e4 vs 667; K4 1-step
coverage 0.89, 20-step 0.38; K6 integrating 0.7 % vs differentiating 163 %; K2, K8 pass.
K9 FAIL: misspecified FIM coverage ROV 0.92 (sandwich 0.94), cat/torpedo ~0.94 vs pre-set < 0.85; saturates ~0.88
even at 0.5 % noise; T0 coverage 0.953 (not a pipeline bug). Threshold not moved.
Warn: MPC warm-started 30-iter cost 10.6× (ROV), 2.2× (cat), 1.3× (torpedo) the 400-iter reference.
## Prestero check (primary PDF 403; Coef_Remus.h + DTIC ADA554483 agree)
Nr|r| = −94.0 (planar.py correct); Nv|v| = −3.18 kg matches; Xu|u|, Yuv, Yur, Nuv, Nur, Yr|r|, Yuudr, Nuudr,
added mass match. Printed Yv|v| = −1310 kg/m vs planar.py −131 (Zww = −131 by symmetry → likely typo); mass 30.48
vs 30.51.
## Risks
ROV line_fast infeasible (~77 N thrust vs ~155 N drag at 1 m/s). Tuned no-model PID beats oracle LQR/MPC on ROV
station (0.0024 vs 1.4/1.6) → model recipes need equal tuning budget before Q1; grid optima on grid edge. Thruster
LQR saturates 80–93 % of steps. RHS kinks at zero velocity (model property).
