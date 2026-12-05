# hydroid: status (newest first)

## Validation
- confirm-1 (seeds 2000-2029, old code) was scored once and **fails** G1, G2, G4, G5 and G6.
- Gates were amended 2026-12-05 before confirm-2 (validation.md Amendment: G1 re-anchored for rudder_boat and
  torpedo_fins under the per-axis never-worse constraint; G10(b) on harmful cells), reviewed twice.
- dev-8 (dev seeds, current code) scored: G3, G6, G7, G9, G11 pass; G1 (some groups), G4 (body) and G10(b)
  (surface/torpedo vehicles) fail. The G1 anchor is frozen from dev-8 (matrix/g1_anchor.json).
- Next: fix the dev-8 failures on dev seeds, dev-9, then confirm-2 (seeds 3000+), scored once. 1.0.0 only if every
  gate passes.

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
- dev-8 fixes -> dev-9 -> confirm-2; merge to `main` when the study loop is idle.
- One open-loop replay: evaluate.predict, optimized._predict and the matrix's G3 code still each integrate the model
  (the first lacks surfaces and the vertical channel); merge after confirm-2 so G3 is not changed mid-validation.
