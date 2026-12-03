# GENX-TASKS report (worker genx-tasks, 2026-12-02)

The new task suite and the LQR/MPC wrappers are in place and change nothing on the four existing task names. The feasibility check is mixed: 3 of 14 vehicle × task cells clear the prior-regret ≥ 0.3 bar (cat `gx_speed`, ROV `gx_turn`, ROV `gx_eight`). The torpedo has none, though `gx_speed` and `gx_coupled` come close. The main reason is that the capability numbers come from the vehicle card, and the current F1b truth is weaker than the card. Run locally, $0, nothing committed.

## 1. Tasks and scaling rule (`hydroid/tasks_generic.py`, frozen before any evaluation, `rule_hash` 3afec2f99d1864cc)

**Capabilities**, computed from the vehicle card by steady-state trials, no identification:
- V_max: the lower of the card's straight-line top speed and the generator's own top-speed figure. The card alone over-predicts hull speed: 5.1 vs 2.3 m/s on the cat.
- a_max: bollard surge thrust divided by the weighed mass.
- r_max(u): steady turn rate at speed u with no sway force.
- alpha(u): yaw acceleration available at speed u.
- V_omni: the weakest-direction hold speed, used for station-keeping.

**Fixed fractions** (the same for every vehicle): cruise speed u_c = 0.8 V_max, low speed u_lo = 0.3 V_max, peak acceleration 0.5 a_max, peak yaw rate 0.6 r_max, station current 0.5 V_omni, background current 0.05 V_max, heading change 90°. Holds are max(5 s, 2 × manoeuvre time).

| Task | What it does |
|---|---|
| `gx_speed` | u_lo → u_c → u_lo, smooth (min-jerk) speed steps at the acceleration cap |
| `gx_turn` | +90° then −90° at u_c, at the yaw-rate cap |
| `gx_eight` | constant-speed figure eight of two tangent circles, radius u_c/(0.6 r_max); rate reversals at the yaw-acceleration cap |
| `gx_station` | hold pose; the current steps on at t = 3 s, direction drawn per seed |
| `gx_coupled` | speed step and 90° turn together, turn rate capped at r_max(u_mid), then back |

**Which tasks apply to which actuation class** (class is decided by rank(B)):

| Class | Examples | Tasks | How it is tracked |
|---|---|---|---|
| thr_full | ROV layouts, multi x4, mono diff_bow, named cat | all 5 | pose tracking |
| thr_under | mono/multi twin (differential thrust) | all except station | speed + heading ("sh" mode) |
| fin | torpedo stern | all except station | speed + heading |

## 2. Files and functions changed (none in `hydroid/truth` or `hydroid/gen`)
- **New:** `hydroid/tasks_generic.py` (`capabilities`, `generic_tasks`, `actuation_class`, `CAPS`, `APPLIES`, `rule_hash`).
- **`hydroid/control.py`:**
  - `lqr_gain` takes `task["lqr_u0"]` when present, otherwise uses the old fixed table.
  - New `_lqr_thr_sh` and `_lqr_gain_thr_sh`: a speed+heading LQR acting on thruster forces, for underactuated thruster vehicles.
  - `lqr_thr`, `_stage_cost` and `_stage_res` switch to that mode only when the `"sh"` key is present.
  - `base_gains` sets the `"sh"` key.
  - `ctpid_thr` (and so `nomodel`) raises in sh mode.
- **`hydroid/tasks.py`:** `variant` honours `cur_shape` (the current step); new `get_task(v, name)` falls back to the `gx_*` tasks.
- **`hydroid/bench/q1_cell.py`, `hydroid/design/cluster_runner.py`:** task lookup goes through `get_task`.
- **`hydroid/design/q1regret.py`:** `RegretEval` accepts `gx_*` names when they are listed explicitly.

## 3. Reproduction proof
- **Tests:** 210 passed before the change, 215 passed after, 0 failures. The count went up because tests were added in parallel, not by me.
- **Old paths unchanged:** Q1-F1B LQR cells for cat step, ROV step and torpedo heading (seeds 100–101, all 18 models, 108 rows) give bit-identical results before and after the change.
- **Against stored cluster costs:**
  - cat step prior, seed 100: 0.09186689555644989, exact.
  - ROV step prior, seeds 100 and 101: exact.
  - Remaining cat/ROV rows differ by at most 2e-6, which is rounding between my machine and the cluster box.
- **Torpedo heading LQR does not reproduce the stored costs on this machine, with or without my change** (max difference 1.44, also with fresh fits). Q1-F1B's own local run already disagreed with the cluster the same way. This episode amplifies float32 rounding, which calls the reliability of the Q1-F1B torpedo numbers into question.

## 4. Prior-regret feasibility (LQR, current F1b truth, Q1-F1B protocol, seeds 100–119; mean [95% CI])

| Task | cat | torpedo | ROV |
|---|---|---|---|
| `gx_speed` | **2.24 [1.89, 2.59]** ✓ | 0.21 [0.12, 0.29] | 0.20 [0.05, 0.35] |
| `gx_turn` | −0.11 [−0.26, 0.04] (sat 87%) | 0.10 [−0.04, 0.23] | **3.26 [2.98, 3.53]** ✓ |
| `gx_eight` | −0.64 [−1.74, 0.45] (sat 93%) | 0.00 (sat 99%) | **1.19 [1.00, 1.39]** ✓ |
| `gx_station` | 0.03 [0.00, 0.06] | n/a | −0.32 [−0.87, 0.22] |
| `gx_coupled` | 0.11 [−0.01, 0.24] | 0.23 [0.16, 0.30] | 0.08 [0.04, 0.12] |

"sat" is the share of saturated commands for the best-fit (M*) controller. For comparison, Q1-F1B's best cat cell was 0.18 and its best torpedo cell 0.34, both with lower bounds under 0.3. So cat now has a qualifying task; the torpedo still does not.

**Why most cells fall short:**
- **Speed:** the F1b truth is slower than the card. The best-fit controller reaches only 2.0 of the torpedo's 2.49 m/s cruise target and 1.39 of the ROV's 1.51 m/s.
- **Saturation:** the cat turn and eight are not achievable as pose tracking on F1b, and the torpedo eight saturates the rudder 99% of the time. Saturated cells give near-zero or negative regret, because bang-bang control does not depend on the model.
- **Proposed fix, not applied because the rule was frozen first:** measure V_max, r_max and a_max by trials on the truth itself, or derate the card values by one fixed factor. That needs your decision before GEN-X G0.

**Not covered:**
- MPC regret was not computed. MPC does accept the new tasks: a smoke test ran it on `gx_turn` for every class.
- The no-model gap, the second Q1 condition, was not computed, and `nomodel` has no underactuated mode.
- Several LQR tunes still sit on a grid edge after widening: torpedo turn and eight, ROV speed.
- The underactuated mode was smoke-tested only, on DEV generator draws with untuned settings; it has not been evaluated for regret.

**Files** in `/home/lunarz/hydroid/docs/experiments/GENX-TASKS/`:
- `results.json`: rule, capabilities, the table above, per-seed regrets.
- `diagnostics.json`: test counts, reproduction detail, saturation and truth-vs-card findings, the underactuated smoke test.