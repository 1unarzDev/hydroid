# hydroid: status (newest first)

## Validation
- confirm-1 (seeds 2000-2029, code before the never-worse work) was scored once and **fails** G1, G2, G4, G5 and G6
  (`docs/validation_results.md`). Those failures drove the fixes below.
- dev-4 (partial) and dev-5 (dev seeds) found the failures fixed since (docs/validation_results.md,
  docs/validation_dev5.md). dev-7 (dev seeds, current code) is running on free workers; then confirm-2 (seeds
  3000+, never used) is scored once against G1-G11. 1.0.0 is tagged only if every gate passes.
- Open for the owner: G1 for rudder_boat / torpedo_fins (no correction can halve the max-over-axes metric), G10(b)
  on vehicles whose mixer cannot carry the wrong decoupling. Known limits: the body path's yaw-bias intervals are
  2-5x too narrow on some vehicles (model misspecification, not rescaled); G6 under noise.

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
- dev-7 -> confirm-2; merge to `main` when the study loop is idle.
- One open-loop replay: evaluate.predict, optimized._predict and the matrix's G3 code still each integrate the model
  (the first lacks surfaces and the vertical channel); merge after confirm-2 so G3 is not changed mid-validation.
