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

## Running / next
- Matrix dev-2 (hydroid-matrix-dev-2) -> calibrate body-path interval inflation on dev -> confirm wave (seeds 2000+).
- Re-run mhseals_stack.sh after the mixer fix (first run: correction made leakage worse, cause: effort-space mixer).
- Then: supersede branches in mhseals_hardware / astro_dock (owner review), crane sub bridge (crane task),
  control surfaces / steerable thrusters / M23, optimized plan (CLID), command-free fit.
