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
In progress (branches, merged into `tool` when done): s1-kinds (actuator kinds + new vehicles, W3), s2-io (sinks
tether/mavros_rc, launch, colcon, W5), s3-export (export ros/crane, W7); crane_ml branch hydroid-sub-bridge (W8 subs).
Confirm wave hydroid-matrix-confirm-1 (old code, scored once as-is: W0) running on free workers.
Next: W0 score; W2 limits; W4 optimized; W8 crane boat run; W12 dev-4 -> confirm-2; W10 supersede; W11 audit+merge.

## Running / next
- Matrix dev-2 (hydroid-matrix-dev-2) -> calibrate body-path interval inflation on dev -> confirm wave (seeds 2000+).
- Re-run mhseals_stack.sh after the mixer fix (first run: correction made leakage worse, cause: effort-space mixer).
- Then: supersede branches in mhseals_hardware / astro_dock (owner review), crane sub bridge (crane task),
  control surfaces / steerable thrusters / M23, optimized plan (CLID), command-free fit.
