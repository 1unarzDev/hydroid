# GEN-V1 report (worker "hydrogen"; saved by orchestrator, 2026-12-01). tests/test_gen.py 33 pass; $0.
1. P2b stress layer (truth only): coeffs.vehicle_card(d, damping_shift={'yaw':3,'surge':3} | ranges | "sample"
   (surge 1–5×, yaw 1–10×)); scales linear+quadratic damping and planar Θ rows; lift/Coriolis untouched; prior
   unchanged (tested). perturb.shift_vehicle(v, spec, seed) for existing planar vehicles.
2. UNSEEN families (generated + filtered only; seeds 7,000,000+; ~/.cache/marine-runs/2026-12/hydroid/unseen_v1/):
   sphere (40/40), glider (36/40; 4 controllability), workclass (40/40 after derating hydraulic thruster to ~1.8 kN,
   based on top speed alone). SWATH, flat-fish not implemented. Physics dispatched by geometry type, not family name.
   Bugs fixed: torpedo yaw-lift lever/aspect from last fin (now vertical fins only); per-fin roll damping (torpedo
   truth changes slightly vs GEN-V0b).
3. Planar export: export.export_card(card) → truth + prior planar.Vehicle. Vehicle.name must be rov/cat/torpedo
   (control.omega_for keys gains by name → class-shared gains). Failed thrusters gain floor 1e-6. Excluded: 32 hover
   torpedoes, 69 steerable ASVs. DEV300 at ~/.cache/marine-runs/2026-12/hydroid/dev300/ (export.load_dev): 75 each
   rov / torpedo (rudder) / mono / multi, both chains; 51 failed/derated, 6 not marine6-packable, 6 semi-planing
   (flagged, kept); dev seeds 2,000,000+, bit-identical regeneration. Reserved, never generated: TEST
   [5,000,000–5,999,999], UNSEEN [7,000,000–7,999,999].
4. Smoke: 10 exported vehicles × (true model, prior-chain model) ctpid → 20 episodes, 0 non-finite, 0 blow-ups; one
   weak-bow monohull ends 8.8 m off step target (slow).
Notes: class-keyed gains ignore vehicle size/speed; weak-sway ASVs make the step task measure actuator authority.
