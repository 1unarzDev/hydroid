# GENX-G0 report (worker genx-g0, 2026-12-03)

**Headline: no cell or task qualifies under the frozen Q1 rule, with either LQR (primary) or MPC (secondary). The proposed G1 cell list is empty.** I ran 10 core cells × 8 draws (seeds 10,000+) with task rule v2. Rule v2 does give the prior real dynamic range on ROV and torpedo: the prior-regret lower bound is ≥ 0.3 in 19 of 29 ROV/torpedo task cells uncorrected, and in 5 after Holm.

Three things stop qualification:
- **No-model gap:** with 8 different vehicles per cell the confidence intervals are wide. The gap passes Holm only on torpedo turn, eight and coupled.
- **Floor above ε/3:** this happens in 16 of 25 ROV task cells (mostly speed and eight, eps6 everywhere except station, and red10 everywhere because of non-finite identifier-class episodes) and in 3 of 4 torpedo tasks.
- **Every monohull (mono) and multihull (multi) cell is floor-limited:** the M* and identifier-class fits collapse on these vehicles under F1b (oracle_mask regret ≥ 22 on every task).

Two task cells pass every condition uncorrected but fail Holm:
- rov/simple4 gx_speed: floor 0.00, prior lower bound 2.05, gap lower bound 0.31.
- torpedo/stern gx_coupled: floor 0.029, prior lower bound 0.61, gap lower bound 2.16.

Neither is near a threshold by the 10 % marginal rule.

**Matrix (LQR).** Each entry is floor / prior-regret lower bound / no-model-gap lower bound, followed by the conditions it fails (P = prior with Holm, G = gap with Holm, F = floor ≤ 0.033). n = valid draws.

| cell | n | speed | turn | eight | coupled | station |
|---|---|---|---|---|---|---|
| rov/vectored6 | 8 | .08/4.94/-1.08 ✗GF | .01/.82/-19 ✗PG | .07/.74/.64 ✗PGF | .00/1.11/-.29 ✗PG | .00/-.02/-.94 ✗PG |
| rov/heavy8 | 8 | .07/3.15/-.86 ✗PGF | .00/.75/-.33 ✗PG | .06/.47/-.11 ✗PGF | .01/1.15/-.54 ✗PG | .02/-.01/-.93 ✗PG |
| rov/eps6 | 8 | .25/4.12/-.66 ✗GF | .38/.31/-.21 ✗PGF | .22/.96/.25 ✗GF | .46/1.28/-.43 ✗PGF | .00/-.36/-.95 ✗PG |
| rov/simple4 | 8 | .00/2.05/.31 ✗PG | .77/.58/.04 ✗PGF | .20/.43/-1.84 ✗PGF | .06/.30/-1.34 ✗PGF | .00/-.50/-.86 ✗PG |
| rov/red10 | 7 | >100 in every task, ✗PGF | | | | |
| torpedo/stern | 8 | .19/5.51/-.20 ✗GF | .13/1.36/2.92 ✗PF | .11/2.11/5.35 ✗F | .03/.61/2.16 ✗P | n/a |
| mono/twin | 8 | floor >100, ✗PGF in all tasks | | | | n/a |
| mono/diff_bow | 8 | floor 22–>100, ✗PGF (speed ✗GF) | | | | |
| multi/x4 | 6 | floor >100, ✗PGF in all tasks | | | | |
| multi/twin | 7 | floor >100, ✗PGF in all tasks | | | | n/a |

- Station: the no-model controller beats M* on every ROV layout (gap about −0.7).
- φ\* regret tracks the floor on ROV, but is above 1000 on every torpedo task (the φ\* controller blows up; I suspect the sanitize step on fin vehicles).
- MPC qualifies nowhere.
- Full per-draw values, CIs and Holm p-values are in results.json.

**Which families and layouts qualify:** none. ROV (all five layouts) and torpedo get closest. Mono and multi are blocked by the fit collapse, not by the task rule.

**G1 proposal:** empty under the frozen rule. For reference, if a cell were admitted (20 draws × budgets 900/1800/3600 × LS/EE), it would cost about 14–16 core-h, roughly $0.13 per cell; all 10 cells would be about $1.30. This uses G0-measured setup and eval times plus the REV-WAVES arm time. Any re-test, for example more draws for the gap CI on rov/simple4 speed and torpedo coupled, needs a new pre-registered decision.

**What was built (not committed):**
- **Rule v2 in `hydroid/tasks_generic.py`** (`capability_trials`, `TRIAL`, `rule_hash_v2` = 59ec8cec49899240; the v1 hash is unchanged). The trials are fixed 40-s open-loop runs on the truth, commanded through the prior card's actuator map. They measure bollard a_max, straight-line V_max (trim grid with 4 refinement stages), r_max(u), alpha(u) and V_omni. The selected runs use 86–340 m of water per vehicle (median 162 m). Compared with the card values, the measured V_max is about 0.7× and alpha 0.15–0.35×.
- **Task length guard:** tasks over 900 s are infeasible for that draw. This hit multi/twin 10005 (3 tasks) and 10007 (turn).
- **New no-model baseline** for the underactuated classes in `control.py`: `_nomodel_thr_sh`, a speed + heading PID.
- **New modules:** `hydroid/bench/genx_g0.py` (runner) and `genx_g0_analyze.py` (analysis).

**Deviations:**
1. **hydroid-genx-g0-1 tripped** (incident 223). The frozen top-speed check crashed in its root finder on multi/x4 draws 10000 and 10006, which have no forward thrust surplus. I made it return U = 0, so those draws are excluded, as the rule intends. Rerun as hydroid-genx-g0-2.
2. **mono/twin 10006 rerun.** Its identifier-class mass matrix was singular, which crashed the LQR gain. I now record failed controller synthesis as non-finite episodes, and reran that draw as hydroid-genx-g0-4. hydroid-genx-g0-3 tripped only because the canary runner has no 'mono' family (incident 232). The -2 canary died for the same reason with 'multi'.
3. **Generator nondeterminism.** 12 of 73 valid draws (mono and torpedo only) built a different F1b truth in different jobs: bollard force up to 11 % apart, top speed up to 9 %. There is no link to the host, and a local process reproduces the minority value. I dropped the MPC rows of the 28 jobs whose draw differed from that draw's LQR job. The primary LQR analysis is consistent within each draw.
4. **Last secondary job cancelled.** MPC rov/red10/10002 was cancelled under the 30-minute stall rule.
5. **Excluded draws** (top-speed check): multi/x4 10000 and 10006, multi/twin 10001, rov/red10 10007.
6. **Tuning edges:** 40 LQR units are still on a grid edge after widening. The 165 MPC edge hits are by design (3×3 grid).

**For the orchestrator:**
- Investigate the generator nondeterminism and the mono/multi fit collapse before any further GEN-X wave. In a DEV check, the F1b rich fit gave yaw inertia 1.9 against a truth of 13.5, and turning the cross-flow strip off restored 12.0.
- Close incidents 223 and 232.

**Cost:** about $0.7, an estimate because per-campaign billing isn't available. That is about 112 core-h, including the tripped and cancelled jobs, against the $2.50 cap. Crane spend went from $57.29 to $60.97 during the run, but other studies were running at the same time.

**Commit:** only `analysis_plan.json` and `plan_freeze.sha256`, together (28ba0ed, sha c8842691).

Files are in `/home/lunarz/hydroid/docs/experiments/GENX-G0/`:
- analysis_plan.json
- plan_freeze.sha256
- results.json
- provenance.json
- diagnostics.json
- verdict_proposal.json