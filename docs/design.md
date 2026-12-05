# hydroid design

## What it is for

A vehicle drifts when a "pure" command is not pure: surge also yaws (a CG off the thrust line, a weak thruster),
the hull creeps with no command (a mis-trimmed ESC, a bent mount), a sub sinks or hangs nose-down. hydroid measures
this on any marine vehicle, with uncertainty, and writes corrections the vehicle's own stack applies. It replaces
the astro ladder (`still`, `couple-*`, `speed-*`, `watch`) and the keyboard trim with one tool. That tooling was
fixed to 4-thruster X boats, fitted per axis without uncertainty, trimmed by eye and never corrected bias.

## Integration contract: two topics

| Topic | Type | Needed |
|---|---|---|
| `io.command` | `geometry_msgs/Twist`, body effort in [-1, 1] (FLU; linear xyz, angular xyz) | to drive |
| `io.odom` | `nav_msgs/Odometry` | always |
| `io.thrusters` | per-thruster readback after the mixer: `UInt16MultiArray` PWM or `Float64MultiArray` | optional: exact commands, per-thruster gains, CG offset |
| `io.observed` | the stack's applied/teleop `Twist` | optional: watch; preferred body command while driving |
| `io.thrusters_out` | `Float64MultiArray` per-thruster commands | optional: per-thruster pulses |
| `io.steer` | `Float64MultiArray`, measured azimuth angles (rad), per steered thruster | with steered thrusters (log stream `steer`, field `a`) |
| `io.surfaces` | `Float64MultiArray`, measured surface deflections (rad), per surface | with control surfaces (log stream `surfaces`, field `a`) |
| `io.depth`, `io.imu`, `io.battery` | `Float64`/`FluidPressure`, `Imu`, `BatteryState` | optional |

hydroid assumes nothing about the vehicle's mux, modes, e-stop or controllers: arbitration, RC authority and
emergency stops stay inside the vehicle. A missing optional topic only removes the quantities that need it.

## Sinks: where commands go

`io.sink` picks one (default `twist`, the contract above). The odometry source never changes.

| Sink | Writes | Mixer | Notes |
|---|---|---|---|
| `twist` | `io.command` Twist (+ `io.thrusters_out` when set) | the vehicle's | identified by the fit |
| `thrusters` | `io.thrusters_out` Float64MultiArray | hydroid's | |
| `tether` | a tether pin group (`io.tether: {group: thrusters}`, one pin per thruster in sidecar order) | hydroid's | for a bare vehicle with no driver; 0.5 s deadman thread, `close()` always runs (atexit, SIGTERM/SIGHUP) |
| `mavros_rc` | `mavros_msgs/OverrideRCIn` (`io.rc`) | the autopilot's | ArduSub RCMAP defaults (1 pitch, 2 roll, 3 throttle, 4 yaw, 5 forward, 6 lateral; 1500 +- 400 us); 20 Hz refresh, neutral after 0.5 s silence, release (0) on close; refuses to start without odometry |

A per-thruster sink mixes body effort with hydroid's own `Mixer` (thrust space, the nominal geometry) and records
it in the log meta (`mixer: {owner: hydroid, space, axes, A, k}`) along with the commands it wrote (the `thrusters`
stream), so a fit sees the exact per-thruster commands instead of identifying an unknown mixer.

RC sign convention (ArduPilot's, body FRD except throttle): above neutral is forward, right, up, roll right, nose
up, yaw right. hydroid's FRD heave (+Z down) is therefore the one axis that flips. `io.rc.reversed: [axis]` flips
others for an autopilot that differs; check each axis with a small effort before a run.

### Adding a sink

1. A class with `send_body(e6)`, `send_thrusters(a)`, `stop()`, `close()`, `caps` and `meta` (subclass
   `hydroid.io.sinks.Sink`; subclass `MixingSink` and write `_write(a)` when the outputs are per thruster).
   Commands are FRD effort in [-1, 1]; convert at the edge.
2. Import its package inside `__init__`, never at module level (`test/test_layering.py` checks), and turn a missing
   package or busy device into a `ValueError` with the fix in it (the CLI prints it).
3. If it owns hardware with no deadman of its own, keep one (`Ticker`) and make `close()` idempotent and safe.
4. Add its name to `SINKS`, its sidecar keys and checks to `check_io` (file:line errors), and a branch in
   `hydroid.ros.sinks.make`.
5. Tests: the pure mapping without ROS; the ROS side with `pytest.importorskip('rclpy')`.

## Pieces

| Module | Role |
|---|---|
| `describe/` | URDF (stdlib XML, joint-tree poses, composite rigid body) + strict `hydroid.yaml` -> `VehicleSpec` (FRD about the CG) |
| `actuate/` | actuator kinds (one module each): sidecar parsing, the fit's regressors (wrench per unit gain), the plans' extra primitives; the fit, plant and plans loop over kinds |
| `model/` | planar 3-DOF (Fossen form, linear in parameters), decoupled vertical channel, thruster and body-gain actuator models |
| `est/` | dataset (Savitzky-Golay, regressors filtered like the acceleration), Bayesian fit (below) |
| `plans/` | bounded primitives with pessimistic footprints; quick / standard plans; runner with gentle returns |
| `drive/` | the drive screen: pure state machine, coverage and prompts, a curses view |
| `export/` | derive corrections with posterior intervals; the export gate; card; exporters (`registry.py`: astro result, ROS 2 params, crane sim profile), each `write(card, spec, out_dir, **opts)` and one `hydroid export NAME` command |
| `io/` | the Vehicle interface, the loopback vehicle, and the sinks (validation, RC map, hydroid-mixed outputs) |
| `ros/` | the Vehicle interface over ROS 2: one source (odometry, taps) and one sink |
| `frames.py` | every FRD <-> FLU conversion, in one file (ROS, astro and crane exports) |
| `loopback.py` | an in-process test plant behind the same interface (tests and the validation matrix; not a simulator) |

## The fit

Each equation predicts an acceleration, a = (Coriolis(M) + Theta phi(nu_r) + tau + b) / M. Noise is then only in
the measured acceleration, and the force scale (all of M, Theta, gains and b times one factor) is a flat direction
of the likelihood. Priors set it: the datasheet thrust (15 %), a bollard pull when given (5 %), and added-mass rules
of thumb. Its uncertainty flows into every absolute number; ratios (decoupling, trim, speed curves) do not depend on
it. Command delay, actuator lag and the water current are profiled; the masses and coefficients are a joint MAP
(scipy least_squares, analytic Jacobian), and their covariance is the Gauss-Newton one.

- **Per-thruster readback available:** per-thruster forward/reverse gains plus a CG offset term (a lever-arm
  error), with the hull's coupled damping (N_v, Y_r: without it a sway hold's N_v v reads as a CG offset). The
  effort-to-wrench map through the vehicle's own mixer is then measured from steady single-axis samples, per axis
  and sign (a sign never driven gets no column, and no correction uses it); an azimuth thruster's measured angle
  is part of it (virtual thrusts along the zero-angle and +90 deg directions, `mixing.turn`). A single-axis step
  whose readback saturated is repeated at 60 % of its level (`runner.unsaturated_step`), since a saturated hold
  shows only the direction of the mixer's column.
- **Slender hulls** (`hull: {type: ..., slender: true}`, or automatically when the URDF collision shapes are more
  than 4 times longer than wide): sway and yaw share the added mass m26 and are solved together through the 2x2 block
  (accelerations stay on the left); m26 is fitted in the joint MAP only, with a strip-rule prior; Coriolis and the
  speed curves use the full block. Off otherwise, and diagonal vehicles are unchanged.
- **No command at all** (`--actuator none`): only coasts (every recorded command quiet for the delay plus three
  lags; with no command recorded, decelerating or drifting slowly), so only ratios are identified: damping per mass,
  coast t95, bias velocity, current, static roll/pitch trim and restoring periods, sinking acceleration. Every
  command-dependent number (gains, decoupling, trim effort, speed curves, limits, CG offset, ballast in grams) is
  withheld and the card says so; no astro result is written.
- **Body effort only:** a sign-split body gain matrix. Multi-axis samples are left out when there is enough
  single-axis data, because a mixer's forward/reverse split depends on the command combination.

## Safety

- Every manoeuvre is bounded: its footprint under pessimistic variants of the prior must fit the arena with a
  margin. Holds shrink until they fit; a manoeuvre that still cannot fit is dropped.
- A return to the start runs between manoeuvres.
- Any exception, Ctrl-C or key stops the vehicle with neutral commands, sent several times.
- hydroid never publishes in watch.

## The optimized plan

`hydroid run optimized` (`plans/optimized.py`): standard, then an adaptive step, then validation flights.

- **Adaptive step.** Candidates are every axis's and actuator kind's primitives at several levels and holds that fit
  the arena. Each is simulated once on the standard fit's MAP model and turned into regressor rows by the fit's own
  assembly (`est.fit.information`: J^T J at the MAP, with the fit's noise levels and correlation times). Its score
  is the drop in the log-determinant of the posterior covariance of the correction quantities per second of water
  (return included). Those are scale-free: gains, bias, CG offset and net buoyancy divided by the mean gain, static
  roll/pitch moments by their restoring coefficient, because the force scale is set by the priors alone and the
  corrections follow ratios. A greedy batch of four runs, everything is refitted, and the loop stops when the
  correction width shrinks by under 10 % over two rounds (the study's plateau rule) or `--minutes` of water ends.
- **Validation flights**, never fitted: a still and +-60 % holds per planar axis. The off-axis drift of each (mean
  body velocities over the second half of the hold) is predicted by 40 posterior draws driven by the recorded
  commands from the measured start state. Ready when the measured drift is inside the predicted 90 % interval (plus
  a sensor floor of 0.01 m/s, 0.005 rad/s) on all but one in ten checks.
- **`--refit clid`** (`est/clid.py`, jax, off by default): the study's validation-flight refit of the planar masses,
  damping and bias (and body-path row gains) on a first set of flights, judged on a second fresh set. The intervals
  stay the least-squares ones.

## Adding a vehicle

1. A URDF (or xacro) with inertials, and `hydroid.yaml` beside it (`hydroid/describe/spec.py` documents every key).
2. **Thrust direction.** For each thruster, `axis` (in the thruster link's frame) is the direction of thrust for a
   **positive** command: positive meaning +1 in thrust-intent space, after the stack has undone its own wiring
   flips. Propeller handedness is not modelled beyond this sign: forward/reverse asymmetry is fitted (kf, kr). A
   pusher mounted backwards, or a reversed-pitch propeller, gets `per: {LINK: {axis: [-1, 0, 0]}}`.
3. **Readback sign.** If `io.thrusters` reads pulses that still carry a wiring flip (e.g. pins with `invert`), list
   those thrusters in `io.thrusters.reversed` so the readback lands in thrust-intent space.
4. Run `hydroid check` (nothing moves), then `hydroid check --spin` in clear water. Each thruster runs alone and the
   check says whether it pushes and reads back as described, printing the exact line to change if not. `run` and
   `fit` run the same check and stop on a reversed thruster.

## Using hydroid as a library

```python
import hydroid
spec = hydroid.load('descriptions/omni_boat')          # or hydroid.describe_vehicle(...) without a URDF
res = hydroid.characterize(vehicle, spec, plan='standard')
res.card                                               # the card dict; hydroid.export.card.write(res.card, path)
hydroid.compare(card_a, card_b).table()                # per quantity, 90 % intervals, overlap
hydroid.predict(card, log, spec).nrmse                 # open-loop replay of a log through a card
```

`vehicle` is anything with the Vehicle interface (`hydroid/io/__init__.py`). crane's twin check passes its
in-process plant. The import pulls no ROS. `pip install "hydroid @ git+https://github.com/1unarzDev/hydroid@<ref>"`
installs the core (numpy, scipy, pyyaml). Decisions behind these choices: `docs/adr/`; terms: `docs/GLOSSARY.md`.
