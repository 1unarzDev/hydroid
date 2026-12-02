# state.md: compact working state (≤ 120 lines; update every iteration)

**Last updated:** 2026-12-02 11:35 CST, loop iteration 31 (orchestrator).
**Phase:** MAJOR REVISION after final independent review (D0063): R1 budget-ext, R2 sanitization ablation, R3 local
analyses, R4 CORE-TTR, then paper v3 + re-review.
**Budget:** crane envelope $60 (owner D0042 +$20, D0043 +$10); ≈$43.3 spent (CORE-TTR $0.75 incl.); wave plan + rules in plan.md §6.
**Running:** REV-WAVES (R1 budget-ext wave A done, R1c/STRUCT-SEL wave B hydroid-revwaves-c-1 cap $0.4; agent adbc445); REV-LOCAL R3 (agent a2ca36d resumed 11:35 — refs 4/20 seeds).
Completed experiments: experiments/INDEX.md. Decisions: decisions.jsonl (D0064 latest). Claims: claims.yaml.

## Environment
- Repo `~/hydroid` (local git, never pushed). Venv `~/.cache/hydroid-venv` (py3.12); `PYTHONPATH=~/hydroid`,
  `JAX_PLATFORMS=cpu`, `nice -n 15`, ≤ 2 local procs, MemAvailable > 2 GB (machine shared; often ~1.7–2 GB free).
- Truth: `hydroid.truth.factory("F1b"|"F1", v, **knobs)`; T2 Stonefish adapter `hydroid/adapters/t2_stonefish.py`.
- Estimation core: `hydroid.est.core.estimate`; design adapter `hydroid.est.design_adapter.patched_design()`.
- Cluster launcher: `hydroid/cluster/RECIPE.txt` (project crane; declare needs.mem_gb in jobs.json; health canary
  first after stalls; orchestrator approves each wave's cost).
- Outputs `~/.cache/marine-runs/2026-12/hydroid/`. Reuse read-only: crane_ml marine6, plantcard, platform-sub profiles.

## Premises and hypotheses
| ID | Status |
|---|---|
| P4 | F1b (D0045): only ROV step/eight (LQR) qualify; cat/torpedo priors near-ready (no dynamic range) |
| P1 | F1b ROV (D0047): headroom 1.43× [1.19, 1.81] vs best fixed protocol — pass at point, not CI-confirmed |
| P2 | NOT met on independent measured vehicles (D0022) |
| P2b | FAILED (D0033): damping realism changes verdicts/rankings |
| P3 | formally NOT met (D0059); exploratory T3: final-regret ranking τ 0.80–1.00 vs F1b, drift + headroom (ε 0.2) reproduce (D0062) |
| H1a | SUPPORTED 1-DOF: formally certified, lag-aware (D0040) |
| H1b | NOT supported: 3-DOF bound arena-insensitive at order 3 (D0040) |
| H3 | KILLED (C2 D0047, C2b D0049 on fresh seeds); C2 reported as negative result with headroom finding |
| H4 | exploratory support: qualification helps; autopilot-only logs insufficient (D0026) |
| H5 | exploratory support (run-to-run spread ≫ CI; K9 on out-of-class tiers) |
| H6 | NOT supported: parameter-UQ (D0050) and validation-based (D0054; reference cost unobservable in pool) |
| H7 | KILLED (D0031) |
| H8 | partial: downstream disagreement detector AUROC 0.86; fallback = Pcal (D0031) |
| H9 | prediction adequacy NOT met; control-validated selection beats prediction on regret (D0057); readiness data-limited |
| H12 | not supported (D0041) |
| H15 | untested (wave 7, MVE-Q5) |
| others (H2, H10, H11, H13, H14, H16) | draft |

## Active work (workers: docs/agents.md)
- C4-STOP DONE (D0050): parameter-UQ stopping fails on F1b (FIM false stops; sandwich never stops); envelope verdict OK.
- C4B DONE (D0054): validation stopping never stops (absolute bound can't certify relative regret); best-card
  median better 15–16/20 but mean criterion missed.
- P3-T3 DONE (D0052): ROV no TTR task on CFD truth (identifier floor fails; missing u·v lift). P3 not met.
- STRUCT-T3 CORRECTED (D0057): step-LQR 7.5 floor was unsanitized-card artefact; real smaller deficit on eight-LQR
  and MPC. STRUCT-SEL (D0057): control-validated selection beats prediction (−0.157 regret; 15/20 oracle agreement);
  readiness data-limited (0/20). AUDIT-CARDS DONE (D0058): earlier F1/F1b results unaffected;
  re-check (D0059): minimal projection → floor 29.6, verdict stands; prior-informed sanitize → passes.
  Synthesis: missing structure → non-physical LS parameters → control failure; fixed by right terms OR physical priors.
- Q1-F1B DONE (D0045): frozen rule → TTR cells on F1b = ROV step + eight (LQR; eight marginal); cat/torpedo priors
  near-ready (no dynamic range); ROV model-form floor 80–140 % (H9/C9). Q2 F1b wave retargeted to ROV.
- CFD-LEAN DONE (D0048): SUBOFF validated; T3 anchors REMUS/cat/ROV (anchors.json); REMUS card N_r|r| ≈ 12× CFD;
  cat card lacks lift; GEN/PRIOR chains closer. Next: P3-T3 (wave 8, cap $3) after C2B lands.
- paper-v2 DONE: papers/framework_v2 (9 pp, 93 traced claims). Final independent review running.
  Quantity, Limits Control-Ready Characterization of Marine Robots".
- cluster-infra: idle (launcher done; --mem-gb flag still missing).
- Staged for the cluster: Q2 F1b (tunef1b-2 ~$1.0 + 1-arena report incl. ceiling_ttr ~$0.9; design/HANDOFF.txt UPDATE
  2); EST-CORE multi-start coverage (cells_cov3_multistart.json, ~$0.7).

- Q2-F1B DONE (D0047): headroom 1.43× exists; C2 fails (0.97×), kill rule met; c2 bias term causes blow-ups.
- C2B DONE (D0049): fails (0.94×); P1 replicates at point (1.33×). NEW: readiness is temporary under model-form
  error (all arms lose ε within ~75 s) → C4 + control-aware estimation central. No more C2 variants.
- Local machine at memory limit (cluster-ops): heavy runs go to the cluster only; no pgrep -f waiters.
- Q1-F1B never-run local cells: audited, NO impact (cluster covered all points); secondary mpc_true floor used
  pre-refreeze settings (≤1.5 % understated) — noted in diagnostics.json.
- Generator: BlueROV2 truth-chain quadratic yaw damping +0.07 (non-physical; clamped in design) → gen fix.
- Launcher lacks --mem-gb; lost_worker trips (#186/#188) likely from over-packing F1b jobs (~2.3 GB).
- rov OE single-start local optimum: EST-OE rov numbers to re-check with multi-start.
- C2 vehicles (GEN-V1 named) ≠ Q1 planar cards: aligned for F1b runs (D0041).

## Blockers / owner items
- Owner question (non-blocking): catamaran draft/sections; was identified a22 = 15.09 prior-dominated (prior 15.0)?
- Venues and authorship deferred to G4.

## Last 3 iterations
1. 2026-12-01 ~20:10–20:30 iter 15–18: spend spike → caps (D0035–36); stall → all jobs cancelled (D0039); EST-CORE
   (D0037), T2-TIER (D0038), C1-SPARSE (D0040), Q2-R2 C2 negative (D0041) recorded; C4-STOP launched.
2. 2026-12-01 20:30–20:45 iter 19: owner +$20 then +$10 (D0042–43); efficient wave plan plan.md §6; CFD-LEAN
   launched; health canary submitted.
3. 2026-12-01 21:05–21:40 iter 20–21: cluster down cluster-wide; health-1 cancelled; state.md compacted
   (completed experiments → experiments/INDEX.md).
