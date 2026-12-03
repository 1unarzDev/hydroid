# CORE-CARD report (worker "core-card"; saved by orchestrator, 2026-12-01). tests/test_card.py 23 pass (~6 s).
ModelCard (hydroid/core/card.py, schema hydroid.modelcard/1): nu_dot = C(phi)·psi(nu, a, V), phi = identifiable
scale-free C = M⁻¹[Θ | gains]; input forms thr_shared / thr_per / fin / wrench; deadband + voltage exponent; absolute
values only via explicit Anchor records with provenance. Exports: JSON/YAML round-trip with content hash + schema
check; JAX + numpy dynamics (optional lag); predict() with per-step envelope flags; linearize (JAX f64), trim,
linearize_at_trims, discretisation; uncertainty_set (parameter ellipsoid → per-DOF disturbance bound over envelope,
"interval" rigorous on box or "sampled", + model-form bound); allocation(); to_ros_params_yaml().
envelope_check(x, u, volt): box, convex hull, voltage, unconstrained variables, unidentified DOFs (D0026).
Adapters (hydroid/core/adapters.py): from_vehicle, from_fit_ls (row-wise Fisher cov), from_reparam, from_mine.
Tested: round-trips; dynamics = planar.body_accel to 1e-9; JAX = numpy; anchors recover M; Jacobians vs FD;
envelope cases; ~95 % posterior samples in 95 % ellipsoid and bounds hold; adapters recover truths/ratios; allocation
incl. 50 % failed thruster; ROS param YAML types; MCAP ingest on synthetic + a real boat bag (odom, IMU, battery, PWM).
ROS (crane-bridge:jazzy container, sandboxed): colcon build OK; card_node 53 params + /hydroid/predict; recommend_node
publishes /hydroid/next_manoeuvre; fixed YAML bool-coercion bug (quoted strings).
Gaps: recommend node stub (needs design-c2 planner API); ingest = whole uncompressed .mcap only, no live/sqlite3,
REP-103 assumed; uncertainty set Gaussian at mean, unexcited inputs held at 0 (under-bound, noted), omitted without
scipy; no current, delay not in dynamics, planar 3-DOF only, torpedo absolute needs sway/yaw mass anchors; no CasADi,
no polytopes; readiness verdicts + model-form bound empty until C4/conformal layers fill them.
