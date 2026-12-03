# REAL-LOG report (worker e-reallog, 2026-12-02)

**HEADLINE: partial transfer.** On the real BlueROV2 logs:
- **(i) Plateau.** Prediction error stops improving with more training data on both D2 bags. The control proxy shows no improvement either, but under the pre-registered rule it is INCONCLUSIVE: its intervals are too wide.
- **(ii) Choosing by prediction vs by control.** The two selectors disagree on all 3 units. Prediction picks a richer class (aug, base_linquad, aug); control picks base every time. The disagreement is statistically resolved only on D1, plus base_linquad on D2_A.
- **Cannot be checked:** readiness, true regret, and whether the control-selected class is actually better (STRUCT-SEL's PASS criterion). There is no truth model.

## Setup (pre-registered in analysis_plan.json, committed alone as 6a7003f before any held-out evaluation)
- **Units.**
  - D2_A1030 and D2_B1106m: the two KTH manual bags.
  - D1_unlimited: the circle, serpentine and random runs pooled. This is the secondary unit: only 183 s of usable training data and 122 s held out.
  - Each log is split by time: first 70 % for training, last 30 % held out.
  - Usable training data: D2_A 826 s, D2_B 562 s. Held-out 5-s windows: 100, 71 and 27.
- **Fit.** Plain weighted LS in scale-free acceleration form, per row. Velocities come from mocap with SG smoothing. The wrench comes from command through the T200 bench map at the logged voltage, with the qualify lags. Afterwards `design.model.sanitize` applies the sim's prior clamps (M ≥ 0.5 M_RB; damping ≤ 0.1 × prior). Actuators and lag come from the GEN rov card.
- **Classes.**
  - base = sim rov mask (own-axis linear + quadratic damping, plus vr/ur/uv)
  - aug = base + Y_uv + N_ur
  - base_linquad = base + `est.oe` linquad
- **Prediction metric.** Open-loop velocity error over 5-s held-out windows (NRMSE), mean of u, v, r. Secondary: one-step equation-error residual.
- **Control proxy (primary).** "Pseudo-regret": the frozen MVE-Q1 LQR relative regret (step + eight, 3 variants, F1b hyperparameters), with the truth replaced by plants fitted on the held-out portion only. One reference plant per class; the score is the mean over the three.
  - Why: these plants share no data with any training prefix, and the score treats all classes alike.
  - Secondaries: a base_linquad plant fitted on ALL data (the brief's example), and a version that leaves out the candidate's own class.
  - Limitation: the proxy cannot see model-form error that all fitted classes share.
- **CIs:** moving-block bootstrap (5-s blocks, B = 50) refitting each prefix; references fixed.

## (i) Plateau, base class (gain G = (m50 − m100)/m50, with 95 % CI)

| Unit | 5-s NRMSE at 25/50/75/100 % | G 50→100 | Call | Pseudo-regret at 25/50/75/100 % | Call |
|---|---|---|---|---|---|
| D2_A | 0.433 / 0.440 / 0.441 / 0.437 | 0.008 [−0.027, 0.042] | PLATEAU | 0.108 / 0.076 / 0.096 / 0.106 (100 %: [0.063, 0.167]) | INCONCLUSIVE |
| D2_B | 0.334 / 0.328 / 0.323 / 0.319 | 0.027 [−0.015, 0.057] | PLATEAU | 0.032 / 0.025 / 0.033 / 0.035 (100 %: [0.018, 0.080]) | INCONCLUSIVE |
| D1 | 0.359 / 0.368 / 0.408 / 0.435 | −0.18 [−0.33, 0.31] | INCONCLUSIVE | 0.021 / 0.000 / 0.008 / 0.023 | INCONCLUSIVE |

- **Control gain from 25 % to 100 %:** D2_A 0.02 [−2.3, 0.53], D2_B −0.10 [−2.9, 0.61]. There is no sign of improvement, but the CIs are too wide to call it a plateau.
- **One-step residual:** PLATEAU on all 3 units, with G between −0.006 and 0.04.
- **aug and base_linquad:** prediction plateaus on D2 for both; control is inconclusive everywhere.
- **Proxy level:** pseudo-regret at 100 % is 0.106 on D2_A and 0.035 on D2_B. This is not readiness; pseudo-regret is not regret.

## (ii) Selection (fits on 100 % of training data)

| Unit | Prediction pick (bootstrap share) | Control pick (bootstrap share) | Bootstrap disagreement |
|---|---|---|---|
| D2_A | aug (0.50) | base (0.98) | 0.68 |
| D2_B | base_linquad (0.78) | base (0.76) | 0.86 |
| D1 | aug (1.00) | base (1.00) | 1.00 |

- **Secondary control selectors:**
  - The leave-own-class-out version picks base on all 3 units.
  - The ALL-data base_linquad reference picks base on D2_B and D1, and base_linquad on D2_A (its own class).
- **Resolved differences:**
  - D1: aug − base is −0.094 [−0.135, −0.044] by prediction but +0.106 [0.072, 0.139] by control, so the two selectors rank these classes in opposite directions.
  - D2_A: base_linquad − base is +0.045 [0.008, 0.103] by control.
- **Near-ties:** on D2_B all class differences have CIs spanning 0 (for example base_linquad − base: prediction −0.007 [−0.014, 0.012], control 0.003 [−0.014, 0.019]). D2_A aug vs base is about 0 on both metrics.
- **Sim comparison:** this matches the direction in STRUCT-SEL, where prediction picked base_linquad 19/20 and control spread its picks.

## What the paper can honestly state
- **Transfers:** the identifier-class prediction error stops improving with more data of the same kind on real BlueROV2 data. Prediction-based and control-relevant selectors can pick different structures on real logs, with prediction preferring richer classes.
- **Not shown:** that a control metric plateaus (the proxy is too insensitive and noisy), or that control-based selection helps.
- **Untestable on logs:** readiness, true regret, model-form error shared by all fitted classes, and flying the candidates.

## Limitations
- There are only 3 units. D1 is thin, with 27 held-out windows, and D1's run-level bootstrap spread is large.
- Bag D2_A has no sway command. Its sway row is therefore the prior row scaled by the fitted/prior surge mass ratio, the same for every model and reference, so D2_A tests surge and yaw only.
- The bench thrust map puts the force scale into M (fitted M_u is about 60 vs the prior's 20). Plant and controller share the template actuator model.
- Reference plants are fixed in the bootstrap, so their own uncertainty is not propagated.
- The fits are LS on mocap-derived velocity, which is closer to having a DVL than the sim's sensor set, and not OE.
- The LQR pseudo-regret is small (0.00–0.15) on these plants, so the control proxy has low power.

## Deviations
- **One fix found during the dev run** (training data only): a row with no input excitation now falls back to the prior row. This is recorded in the plan before freeze.
- **Python environment:** the plan names `~/.cache/hydroid-venv`, since jax is missing from system python3.
- **Bootstrap edge case:** where the base for a G ratio is zero (D1's ALL-data proxy), those replicates are dropped. That cell is called by the floor rule instead.
- **Commit:** per the brief I committed `analysis_plan.json` alone (6a7003f). This departs from the README rule that workers never commit. No other commits were made, and state.md, the registry, decisions, claims and papers were not edited.

## Cost
- $0.00. Local only, one process at `nice -n 15`, 800 s wall. MemAvailable stayed above 9 GB. The cluster was not used.
- `run.py` sha256 matches the frozen plan (ceb28d36…).

## Files (in `/home/lunarz/hydroid/docs/experiments/REAL-LOG/`)
- `analysis_plan.json`, `run.py`, `analyze.py`
- `raw_main.json`, `raw_dev.json`, `run_main.log`, `run_dev.log`
- `results.json`, `diagnostics.json` (ok: true; 0 invalid fits; all 4 references present per unit)
- `provenance.json`, `verdict_proposal.json`

**Proposed verdict:** valid, PARTIAL (details in `verdict_proposal.json`).