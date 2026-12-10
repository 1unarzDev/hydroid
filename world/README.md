# world/ — the simulated real world hydroid is tested against

Two halves. The **plant** (this README's main subject; `plant.py`, `thrusters.py`, `battery.py`, `pool.py`,
`faults.py`, `vehicles.py`, `vehicles/*.json`) produces the hidden truth. The **sensors** (`sensors.py`,
`clock.py`, `odometry.py`, `logs.py`) turn that truth into the logs a team would actually record. The tool never
sees the truth record, the fault draw, the pool's hidden parameters or the plant's coefficients.

## Truth record

Written by `world.plant.Plant` at **every internal integration step** (default `dt_internal = 1/400 s`, i.e. 8
steps per 50 Hz command period). `Plant.step(pwm, dt)` returns the chunk produced during that call as a dict of
numpy float64 arrays (first axis = sample); `Plant.truth()` returns the whole session concatenated. The first
sample of a session is the initial state at `t = 0` (written by the constructor).

Frames and units: world **NED** (x north, y east, z down; the pool frame, origin at a pool corner on the free
surface at rest), body **FRD** (x forward, y starboard, z down) with origin at the vehicle's reference point
(`body origin` = the profile's CO; for the owner-boat-like ASV it is base_link, for the ROVs the profile CO).
Quaternion `(w, x, y, z)`, rotating body -> world (Fossen 2011 eq. 2.69, same as `marine6`). SI throughout.

| field | shape | unit | meaning |
|---|---|---|---|
| `t` | (N,) | s | true plant time |
| `pos` | (N,3) | m | body-origin position, NED |
| `q` | (N,4) | – | attitude quaternion w,x,y,z (body FRD -> NED), w >= 0 |
| `rpy` | (N,3) | rad | ZYX roll, pitch, yaw of `q` (convenience) |
| `nu` | (N,6) | m/s, rad/s | body velocity [u v w p q r] of the body origin w.r.t. the **earth** (not the water), in body axes |
| `nu_dot` | (N,6) | m/s², rad/s² | time derivative of `nu` (body-frame components, d/dt of the 6 numbers) |
| `vel_n` | (N,3) | m/s | earth-relative velocity of the body origin, NED (= R nu[:3]) |
| `f` | (N,3) | m/s² | specific force at the body origin in body axes: `nu_dot[:3] + w x v - R^T [0,0,g]` (an ideal accelerometer at the origin; at rest level it reads [0,0,-g]). An IMU at lever arm r reads `f + wdot x r + w x (w x r)` |
| `g` | scalar in `Plant.gravity` | m/s² | gravity used for `f` |
| `water_n` | (N,3) | m/s | water velocity at the body origin, NED (uniform current + local jet) |
| `thrust` | (N,n_thr) | N | actual force of each thruster along its **true** axis (after all losses and faults) |
| `rotor` | (N,n_thr) | rad/s | rotor speed (signed) |
| `duty` | (N,n_thr) | – | ESC output duty in [-1, 1] after deadband, ramp and faults |
| `pwm_esc` | (N,n_thr) | µs | pulse width each ESC/servo is acting on (after channel mapping, dropouts and dead time; 1500 when no pulse) |
| `servo` | (N,n_srv) | rad | fin/servo angles (torpedo; empty otherwise) |
| `tau_thr` | (N,6) | N, N m | total actuator wrench in body axes about the body origin (thrusters + fins) |
| `tau_env` | (N,6) | N, N m | all other non-kernel external wrench (hydrostatics, contact, walls, tether, wind, jet, extra hydrodynamics) |
| `volt` | (N,) | V | battery terminal voltage |
| `current` | (N,) | A | battery current |
| `soc` | (N,) | – | battery state of charge [0, 1] |
| `contact` | (N,) | 0/1 | any contact point touching a wall or the floor |
| `contact_force` | (N,) | N | magnitude of the total contact force |
| `wall_dist` | (N,) | m | horizontal distance from the body origin to the nearest wall |
| `altitude` | (N,) | m | floor depth minus body-origin depth |
| `depth` | (N,) | m | body-origin depth below the **local** free surface (positive down; = pos z - surface z) |
| `surface_z` | (N,) | m | NED z of the free surface above the body origin (0 at rest, waves move it) |
| `submerged` | (N,) | – | displaced volume / fully submerged volume (1 = fully submerged; ASV ≈ draft fraction) |

Notes for consumers: `nu` is earth-relative, so a DVL or GNSS velocity model uses it directly; a pressure sensor at
lever arm r reads `rho g (pos_z + (R r)_z - surface_z) + p_atm`; a compass needs `q`. Nothing in the record is
noise-free in the sense the tool would see it: it is the truth.

## Plant API (sketch)

```python
from world import vehicles, pool, faults, plant
veh = vehicles.load('bluerov2_heavy')
P = plant.Plant(veh, pool.preset('small'), faults=faults.Faults(), env=pool.Env(), seed=3,
                pos=(1.5, 1.0, 0.8), rpy=(0, 0, 0.3))
chunk = P.step(pwm_us_int_array, 0.02)     # 50 Hz control; integer µs per channel
rec = P.truth()
```

## Physics summary (details and sources in the module docstrings; each constant has a source string or ASSUMED)

- Rigid body, added mass (full 6×6), Coriolis, linear (full 6×6) + quadratic damping, gravity: CRANE `marine6`
  (`nb_deriv`, Fossen 2011 eq. 10.1) called from a numba RK4 that adds an external wrench at every stage.
- Buoyancy and the free surface: volume elements (columns) with a submerged fraction, so heave/roll/pitch springs of
  an ASV come from its waterplane, broaching works, and waves act through Froude–Krylov pressure on the columns.
- Thrusters: integer PWM → channel map → dropouts → dead time → quantization → asymmetric ESC deadband → ramp →
  motor model fitted to the Blue Robotics T200 10–20 V data (rpm, current, thrust) → rotor lag → advance-ratio and
  cross-flow losses → ventilation near the surface → installed and unit factors → faults.
- Battery: 4S OCV(SoC) + R0 + one RC branch; current from the motor model, so voltage sags under load.
- Pool: convex polygon walls + floor with spring-damper contact and friction; near-wall/floor/surface added mass and
  drag increase (image method); uniform current + a waterfall jet; tether drag; wind and short waves (ASV).
- Faults (hidden): sign, misorientation, channel permutation, dead, derate, dropout windows, CG offset, payload,
  buoyancy error, estimator heading fault (`logs.HeadingFault`: odometry yaw and body twist rotated by a drifting
  offset, matched to the owner boat's November bags; applied live in online sessions).
- Independent-truth tier (`indep.py`; `Vehicle.indep`, `generate.profile(truth='indep')`): truth physics the card
  cannot represent: geometry-weighted strip cross-flow drag on every vehicle, Re-dependent alternative damping on
  the resultant velocity, Cummins fluid memory, Coanda and thruster–thruster jet losses, multi-segment wall images
  with a 6×6 added-mass correction. Knobs 'none' is bit-identical to the Fossen tier; sources in docs/SOURCES.md §10.
- owner_boat suite (paper-world-v1): team odometry matched to the bags (constant body-velocity EKF, velocity ~0.2 s
  late and ~0.3 s smoothed; `odom_matched=False` for the earlier IMU-driven EKF), sensor noise matched at rest,
  and the IMU mount tilted roll −6.4° / pitch −6.1° as the bags' rest gravity shows (`imu_tilt=False` to drop it;
  generic: `_Sensor.mount_off`, a fixed true-mount offset unknown to the stack). Odometry published as
  robot_localization two_d_mode (`EKFConfig.two_d_mode`: roll = pitch = 0, planar twist; `two_d_mode=False` to drop).

## Plant options and helpers

- `Plant(..., restrained=True)`: bollard fixture (body held at its initial pose; thrusters, ESCs, battery run;
  `tau_thr` is the load). `installed=` overrides every thruster's installed-vs-bench factor (scenario sweep).
  `unit_spread=False` removes the hidden unit-to-unit spread. `nu=` initial body velocity. `soc0=` initial SoC.
- Channels: `step(pwm)` takes one integer µs per channel, thrusters in profile order then servos (torpedo:
  `[prop, rudder, elevator]`). Commands take effect after each thruster's dead time; before the first command
  the ESCs see neutral.
- `world.faults.draw(n_thr, seed)` draws a random fault set; `Faults` compose with `+`.
- `world.thrusters.pwm_for_thrust`, `allocation`: nominal scripting helpers (they do not know the truth).
- `world.vehicles.generate()` rewrites `world/vehicles/*.json` from the builders (the JSONs are generated, with
  every value's source and location).

## Measured speed (one core, numba, 400 Hz internal, 50 Hz commands, truth recorded every internal step)

60 s scripted runs in a small pool, plant only (CPU time, machine load ~45 on 20 cores): BlueROV2 Heavy 130x,
owner-like catamaran (with waterfall jet) 121x, Epsilon-like AUV 156x, REMUS-like torpedo 141x real time
(~150-160x on an idle machine). First call compiles (~10 s, cached afterwards).

## Known limits (honest list)

- T200 surrogate fitted on 10–16.5 V (4S); above that it over-predicts part-throttle thrust by up to ~25 %.
- Thruster–thruster jet interaction and Coanda losses exist only in the independent tier (inert on owner_cat's
  omni-X layout).
- owner_cat vs the November bags (results/boat_sim2real.md): yaw rate 0.70–0.74 of real with ~1.35× slower yaw
  dynamics, sway 0.7–0.8 at high effort, slower first-second surge response; not changed (no source).
- Buoyancy columns give Froude–Krylov wave forcing only (no diffraction/radiation memory, no orbital velocity in
  the drag); radiation damping of the ASV is a linear ASSUMED fraction of critical.
- Proximity effects use a sphere-equivalent image model on translational added mass only.
- The waterfall jet has no return flow; the tether is a straight cross-flow drag line plus a taut spring.
- REMUS coefficients are Prestero 2001 via a secondary source ([UNVERIFIED]); in fresh pool water the vehicle is
  ~0.5 % heavier than buoyant (Prestero's B is for seawater).
