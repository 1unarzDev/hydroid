# Validation results

## Real mhseals stack (2026-12-04, research/hydroid_research/integration/mhseals_stack.sh)

hydroid against mhseals_hardware's real `thruster_pwm_node` and `command_mux` (tether virtual board; astro_dev
container, ROS Jazzy), with a test plant for the boat: omni_boat, faults from `loopback.faulty(spec, 3)`.
hydroid used only `/cmd_vel_effort` + `/odom/local`, plus the `/thrusters/pwm` and `/cmd_vel/applied` taps.

| Step | Result |
|---|---|
| `hydroid run quick` | fitted on the per-thruster readback; mixer identified as effort-space (mhseals mixes efforts) |
| Thruster gains (true / found) | front_left +11 % / +8 %; front_right -21 % / -23 % (relative to the median) |
| Push line off the CG (true / found) | 0.65 cm to port / 0.5 cm to port (90 %: 0.3-0.8) |
| `astro apply` (astro's own apply, mhseals `config_check` as the gate) | decoupling + decoupling_negative + speed curves + limits + mechanical_bias written; `config_check`: ok |
| Cross-axis leakage through the real mixer, before / after | **4.6 % / 1.6 %** |
| Zero-command leakage, before / after | 1.3 % / 1.3 % (expected: mhseals applies `mechanical_bias` only in its velocity controller, not on the effort lane) |

An earlier run, before mixer identification, made the leakage worse (4.6 % -> 5.6 %): a linear decoupling rule
derived for a thrust-space mixer overshoots on an effort-space one. That is why hydroid now measures the mixer.

## crane T1 through the real mhseals stack (2026-12-04, research/hydroid_research/integration/crane_boat.sh)

hydroid against crane's T1 world (the Python `ProfilePlant`, no Unity; crane instance 7, ROS domain 94, `--odom
truth --current 0`) with mhseals_hardware's real `command_mux` + `thruster_pwm_node` from the `hydroid-supersede`
branch in between. hydroid used only `/cmd_vel_effort` + `/odom/local`, plus the `/thrusters/pwm` and
`/cmd_vel/applied` taps. The vehicle file is crane's own `blastoise.urdf` (30 kg from its links) with
`integration/crane_blastoise.hydroid.yaml`. Truth: crane's `blastoise-twin` profile with front_right
kForward/kReverse -15 %, rear_left +10 % and the CG 2 cm to port (`comPort 0.02`).

crane T1's `ProfilePlant` ignores `comBow`/`comPort` (only the Unity plant moves its CG). So the T1 copy of every
profile (truth and identified) has its CG offset moved into the thruster lever arms (`crane_boat.py fold`:
thruster y - 0.02 m), which is the same physics in the plane.

| Step | Result |
|---|---|
| `hydroid run quick` (20 manoeuvres, ~4 min) | fitted on the per-thruster readback |
| front_left gain fwd / rev (/ median), true / found | 1.016 / 1.016 vs **1.020 / 1.000** |
| front_right (the -15 % thruster) | 0.836 / 0.836 vs **0.826 / 0.875** ("17 % weaker than the median") |
| rear_right | 0.984 / 0.984 vs **0.980 / 1.000** |
| rear_left (the +10 % thruster) | 1.118 / 1.118 vs **1.148 / 1.082** ("15 % stronger") |
| CG to port of the thrust line, true / found | 2.0 cm vs **0.9 cm (90 %: -1.4 to +3.6)**: inside the interval, not resolved from zero |
| Export gate | decoupling **withheld** (better in 86 % of draws, needs 95 %; median change -2.2 %, q95 +0.8 %); trim **withheld** (76 %) |
| `export astro --auto-trim` + `astro apply` (branch `config_check` as the gate) | speed curves, motion limits, t95, mechanical_bias written; no decoupling, `command_mux.auto_trim` unchanged; `config_check`: ok |
| `hydroid verify`, cross leakage before / after | 5.3 % / 5.3 % (8 holds each; change 0.0 %, 90 %: -3.4 to +3.4) |
| still yaw drift before / after | +0.91 / +0.86 deg/s |
| Verdict | **inconclusive**, as it should be: nothing on the effort lane changed |
| Round trip (`export crane`, same 60 s multi-axis open-loop sequence through the stack) NRMSE u / v / r | **0.045 / 0.022 / 0.010** |
| Final position error, identified vs truth profile | 3.2 m after a 21.6 m path (heading error integrated over 60 s open loop) |

The exported profile's absolute numbers are about half the truth's (thrust 26 vs 52 N, added mass a11 18 vs 69 kg,
damping about half). That is the fit's flat force-scale direction (no bollard pull given), and the trajectories
still agree because thrust, damping and effective mass scale together.

Findings:
- The gains are found within 3 % of the truth on the forward side. The CG offset is inside its interval but
  not resolved: `quick` has no excitation that separates it.
- The gate withheld decoupling and trim, so this run cannot show a correction that helps. The verify verdict
  (inconclusive, 0.0 % change) is right for an unchanged effort lane.
- `export astro` still wrote `characterization.mechanical_bias = {surge 0.059, sway -0.010, yaw 0.002}`, but the
  truth has no bias and no current. The trim gate withholds the trim effort but not the bias velocity it comes
  from. The velocity controller would then cancel a bias that does not exist (a follow-up to the never-worse work).
- The still segments show +0.9 deg/s of yaw with no command, while the truth holds still at rest. This is most
  likely residual motion from the return before the still. The verify still should wait for rest.
- The old astro ladder on the same truth (crane's `crane run --astro-test`, in-process `ProfileVessel` with a
  linear mixer, no ROS stack; astro_dock's current `tests.yaml` minus its `watch` test, which crane's copy refuses):
  couple-surge cross [sway, yaw] = [0.24, -0.30] (+) / [0.30, 0.36] (-), couple-sway [-0.30, -0.98] /
  [-0.25, 1.07], couple-yaw ~0.01. crane's ladder copy measures the first hold only and writes no decoupling,
  so the two corrections cannot be compared. It cannot name a thruster or the CG either.

Commands (host; everything ROS runs in the capped container `hydroid-w8-7`, 1 GB, and crane's `crane_sim_ros_7`,
capped at 512 MB):
```
research/hydroid_research/integration/crane_boat.sh          # R=... INST=7 PLAN=quick
#  = crane sim up --tier T1 --stack bridge --instance 7 --card R/truth.t1.json --odom truth --current 0
#    hydroid run quick --vehicle R/veh ; hydroid verify CARD --before
#    hydroid export astro CARD --auto-trim --current R/hardware.yaml ; astro.engine.apply.apply(... check=config_check)
#    (restart driver + mux) ; hydroid verify CARD ; hydroid export crane CARD --out R
#    crane_boat seq on R/truth.t1.json and on R/ident.t1.json (crane sim down/up between) ; crane_boat compare
crane run --domain boat --tier T1 --astro-test ladder --tests tests.noWatch.yaml --card R/truth.t1.json --out OUT
```

## Simulation matrix

### confirm-1 (`hydroid-matrix-confirm-1`, seeds 2000-2029, push 74257ee; scored once, 2026-12-04)

Code before the never-worse work (structural mixer fit, export gate, verify), interval scale 2.1/3.2 as frozen.
4725 cells, 0 failed. Full tables: `docs/validation_confirm.md`. Scored against G1-G8 as they stood when the wave was
submitted (G9/G10 were added later; the G9 table there is for information only). **confirm-1 fails; 1.0.0 is not
tagged on it.**

| Gate | Result | Where it fails (median over 30 seeds) |
|---|---|---|
| G1 correction | **FAIL** | pvc_sub thrusters/thrust 0.60 (quick) and 0.58 (standard), thrusters/effort 0.96 and 0.62, body/thrust 0.70 and 0.67; bluerov2_heavy body/thrust 0.64 and 0.58. All other vehicle x path cells < 0.5 and <= the ladder |
| G2 bias | **FAIL** | bluerov2_heavy body/thrust 0.87, thrusters/effort standard 0.34; pvc_sub body/thrust 0.67, thrusters/effort quick 0.33; twin_bow_boat thrusters/thrust 0.46 and 0.53 |
| G3 prediction | pass | thrusters path max 0.23 (diff_boat v) |
| G4 coverage | **FAIL** | fnet on the body path 1.00 (over-covered; band 0.80-0.97). bias_yaw 0.89/0.91, cgy 0.89, fnet thrusters 0.92 pass |
| G5 manual | **FAIL** | thrusters/effort on every vehicle gets worse (ratios 1.0-3.0, e.g. omni_boat manual_hh 2.70): the crosstalk bug fixed after this wave (structural mixer fit) |
| G6 robustness | **FAIL** | quick, per vehicle: pvc_sub thrusters 0.74-0.78 under latency, no_current, no_volt, sag (and none 0.74); bluerov2_heavy body latency 0.73 |
| G7 no crash | pass | 0 of 4725 |
| G8 never worse (body/effort) | pass | ratio 1.00 everywhere (nothing exported, by design) |

What this changes: the G5 failure is the bug already fixed on `tool`; pvc_sub and the bluerov2 body path are the open
limits dev-4 measures; G4 body fnet over-coverage means the body interval scale (3.2) is too wide for net buoyancy and
is recalibrated on dev seeds only. Worst single-cell rises (G9 table): torpedo_bow manual_hh +0.84 and twin_bow_boat
dead_thruster +0.72 -- both are checked in dev-4 under the export gate.

### dev-4 (`hydroid-matrix-dev-4`, dev seeds; code from before the next wave; partial: 1970 cells, 133 of 189 jobs)

Used to find failures (dev seeds only). What it showed and what changed before dev-5:
- G10: the wrong decoupling was reverted in 0.49 of cells. verify only measured yaw holds (the arena cut surge and
  sway holds below its 3 s minimum). Now verify uses doublets sized to the arena, an inverse-dynamics force per hold,
  and the worst axis and sign as in the matrix. On a 74-cell dev sample, reverts where the wrong decoupling truly
  raises leakage went from 0.61 to 0.96.
- G6 noisy thrusters 1.00 (everything withheld): the gate's mixer bootstrap resampled fragments of return
  manoeuvres as holds, and "steady" only compared two samples. Fixed (holds >= 1 s, steady over the whole window);
  dev sample 1.00 -> 0.75. Still above 0.7: the 2.1x interval scale also inflates gains, which no coverage data
  calibrates yet.
- azimuth_boat thrusters path exported nothing (steered thrusters were skipped by derive): the mixer is now
  measured through the recorded angles. Dev sample 1.00 -> 0.13-0.28.
- pvc_sub G1 0.5-0.9: hull coupled damping was read as a CG-x offset. Per-thruster fits now include coupled
  damping. Dev sample 0.61-0.93 -> 0.14-0.31.
- G9 twin_bow_boat manual_hh +0.38: a trim through a mixer sign the operator never drove. No correction may use an
  unmeasured sign now (that cell: -0.075).
- Open for the owner (gate definitions, not relaxed): rudder_boat and torpedo_fins cannot halve G1's max-over-axes
  metric with any correction (a stern surface that cancels yaw leaks as much sway); G10(b) includes vehicles whose
  mixer cannot carry the wrong decoupling at all (rudder, torpedoes) or where it lowers the true leakage (azimuth).
- Body path (bluerov2_heavy, pvc_sub) is still limited by identification: yaw effort's push into sway and surge is
  fitted 2-4x too large.

### dev-8 (`hydroid-matrix-dev-8`, dev seeds 1000-1009, code 254121f; 2920 cells, 0 failed; 2026-12-05)

Scored against the 2026-12-05 amendment. Full tables: `docs/validation_dev8.md`. The G1 anchor is frozen from these
cells (`research/hydroid_research/matrix/g1_anchor.json`). Both rudder_boat (best/raw 0.95) and torpedo_fins (0.99)
are limited under the per-axis never-worse constraint, so both are re-anchored (OP-185) and no failure analysis is
required.

| Gate | dev-8 | Note |
|---|---|---|
| G1 | FAIL in some groups | thrusters path passes on the main vehicles. Fails: rudder_boat and torpedo_fins re-anchored (hydroid exports nothing, so it captures 0 % of a 2-5 % achievable reduction); twin_bow_boat (per-axis share 0.10 > 1/30, worst +0.021-0.027); the body path on azimuth_boat (never-worse broken, worst +0.12), pvc_sub and table_boat (identification) |
| G3 | pass | thrusters path at most 0.08 |
| G4 | FAIL | body yaw bias 0.78 (thrusters 0.90-0.93 pass) |
| G6 | pass | noisy thrusters 0.68 (was 0.85 at dev-5) |
| G7 | pass | 0 crashes |
| G9 | pass | worst rise +0.045 |
| G10 | (a) pass; (b) FAIL | revert on harmful cells 0.71 pooled. Fails: rudder_boat 0.03, torpedo_fins 0.00, torpedo_bow 0.00, azimuth_boat 0.85. verify judges cross leakage and still yaw only; harm on these vehicles likely shows as translation drift |
| G11 | pass | both reversal kinds 1.00 caught, 0 judged ok, 0 / 380 false alarms |
