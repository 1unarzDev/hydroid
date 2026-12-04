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

## Simulation matrix

See the dev and confirm sections (added when the waves finish).
