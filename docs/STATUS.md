# hydroid: status (newest first)

## Validation
- confirm-1 (seeds 2000-2029, code before the never-worse work) was scored once and **fails** G1, G2, G4, G5 and G6
  (`docs/validation_results.md`). Those failures drove the fixes below.
- dev-4 (dev seeds) is running on free workers. dev-5 = dev-4 + the G11 sign-check cells; then confirm-2 (seeds
  3000+, never used) is scored once against G1-G11. 1.0.0 is tagged only if every gate passes.

## Done
- Clean core `hydroid/`, study under `research/` (never imported by the core; `test/test_layering.py`).
- Two-topic contract, sinks (twist, thrusters, tether, mavros_rc), sources, bag ingest, ROS package and launch.
- Model: planar + vertical, actuator kinds (thrusters with tables, azimuth, control surfaces, m26), command-free
  fit, scale-free Bayesian fit with intervals.
- Plans: quick, standard, optimized (adaptive excitation + held-out validation flights), spin (sign check), verify.
- Never worse: structural mixer fit, export gate, `hydroid verify`.
- One mixer law, one leakage metric, one PWM map, one thrust law (shared with crane's vehicle card).
- Sign check before every fit; `hydroid check --spin`.
- Library API (`hydroid.characterize`, `predict`, `compare`) used by the CLI and by crane's twin check.
- Exporters: astro, ros, crane. Glossary and ADRs in `docs/`.

## Next
- crane exporter writes crane's one vehicle card (`crane.vehicle/1`).
- dev-4 results -> fixes -> dev-5 -> confirm-2; merge to `main` when the study loop is idle.
