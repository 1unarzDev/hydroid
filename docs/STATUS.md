# hydroid tool: status (keep short; newest first)

Branch `tool` in the worktree ~/worktrees/hydroid-tool (the study checkout ~/hydroid stays on main, untouched).
Plan: ~/.claude/plans/lucky-snacking-penguin.md. Gates: docs/validation.md.

## Done
- Repo split: study in research/hydroid_research + docs/research (its tests pass), clean core package hydroid/.
- Core: URDF + hydroid.yaml, planar + vertical model, scale-free Bayesian fit (thrusters or body), loopback plant.
- Plans quick/standard with footprints and returns; coupled-only thrusters get their own ladders.
- Drive screen (pure state machine + curses), watch (observe-only), coverage prompts; manual-drive tests.
- Corrections: mixer identified from the readback (effort vs thrust space) and decoupling solved through it; trim,
  bias velocity, speed curves, limits, vertical; card; astro result (verified through astro apply + mhseals
  config_check + mhseals velocity controller); CLI from one registry; help.yaml generated + checked; bag ingest.
- Integration: research/hydroid_research/integration/mhseals_stack.sh runs hydroid against the real mhseals driver
  and mux (tether virtual board) in the astro_dev container with a test plant.

## Maturity plan (2026-12-04, owner-approved): ~/.claude/plans/proud-giggling-anchor.md
Done on `tool`:
- Layering test + golden fit test (order/values of parameters, guards the seam refactors).
- W1 never-worse: structural mixer fit (crosstalk no longer invents couplings: dev seed omni manual 0.078 -> 0.010);
  export gate (export/gate.py: >= 95 % of joint posterior x mixer-bootstrap draws must improve, else withheld with a
  note); masses bounded positive (pvc_sub quick had flipped to negative masses/gains); `hydroid verify` (before/after
  on the water, keep/revert/inconclusive); G9/G10 pre-registered in validation.md.
- W6: drive stops on SIGHUP/SIGTERM and on a hung-up tty (it used to keep driving); tmux harness; manual_checks.md.
- W9: BlueROV2 signs match ArduSub VECTORED_6DOF (test_rov_signs.py).
Merged into `tool` 12-04: actuator kinds (table, azimuth, surfaces, m26, command-free, roll doublets), sinks
(tether, mavros_rc), launch + colcon (built in astro_dev), exporters (ros, crane), `run optimized`, astro export
--auto-trim + live params from the vehicle file, crane boat run (research/.../integration/crane_boat.sh).
Other repos, local branches for owner review: crane_ml hydroid-sub-bridge (sub T1 ROS bridge), astro_dock /
mhseals_hardware hydroid-supersede (ladder, keyboard and com_trim removed; command_mux auto_trim), profiles hydroid.
Public repo: github.com/1unarzDev/hydroid (main + tool).
Waves: confirm-1 (old code, scored once as-is) finishing; hydroid-matrix-dev-4 (2810 cells, free workers) running.
Next: score confirm-1 (W0); dev-4 -> fixes -> confirm-2 (seeds 3000+, G1-G10); merge tool -> main when the study
loop is idle; tag 1.0.0 when confirm-2 passes.

## Running / next
- Matrix dev-2 (hydroid-matrix-dev-2) -> calibrate body-path interval inflation on dev -> confirm wave (seeds 2000+).
- Re-run mhseals_stack.sh after the mixer fix (first run: correction made leakage worse, cause: effort-space mixer).
- Then: supersede branches in mhseals_hardware / astro_dock (owner review), crane sub bridge (crane task),
  control surfaces / steerable thrusters / M23, optimized plan (CLID), command-free fit.
