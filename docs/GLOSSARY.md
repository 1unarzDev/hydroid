# Glossary

The words hydroid's code, cards and docs use, each with one meaning.

| Term | Meaning |
|---|---|
| **actuator kind** | A family of actuators described in the vehicle file and handled by one module under `hydroid/actuate/` (fixed thruster, azimuth thruster, control surface, the body-gain stand-in). A new kind needs no vehicle code (ADR 0005). |
| **arena** | The clear water around the start (`arena: {x, y, depth}`). Every manoeuvre's pessimistic footprint must fit inside it. |
| **body effort** | The six-axis command X Y Z K M N in [-1, 1], FRD, that the vehicle's own mixer turns into thruster commands. It is the `io.command` topic. |
| **body path** | A fit on body effort only, used when no per-thruster readback exists. It identifies body gains Gp and Gn instead of thruster gains. |
| **card** | `hydroid.card/1`: one YAML file per characterization holding the model, the corrections, the 90 % intervals, the gate verdicts and the posterior. Every exporter reads only the card and the vehicle file. |
| **contract** | The two topics hydroid needs, `io.command` and `io.odom`. Everything else is optional (ADR 0001). |
| **correction** | What a vehicle's stack applies to fix drift. The kinds are: decoupling C and C- (a pre-matrix on body effort, per sign); trim effort (a constant effort); bias velocity (a velocity controller's feed-forward); CG offset; speed curves; vertical trim. |
| **crane** | The only simulator. hydroid has an in-process loopback plant for its own tests, never a simulator of its own (ADR 0002). |
| **frames** | The core works in FRD body / NED-like world. Conversion to FLU and ENU happens only at the ROS edge (`hydroid/frames.py`, `hydroid/ros/convert.py`). |
| **gate** | The check before export (`hydroid/export/gate.py`): a correction is exported only if it lowers the predicted leakage in at least 95 % of the joint draws (fit posterior × mixer bootstrap). Otherwise it is withheld, and the card says why (ADR 0004). |
| **leakage** | Cross-axis effort-equivalent push. When the vehicle drives one axis, it is the largest other-axis wrench divided by that axis's full-effort scale (cross), plus the drift at zero command (still). The gate and the matrix predict it through a model (`hydroid/model/leakage.py`); `hydroid verify` measures it on the water. |
| **loopback** | hydroid's in-process test plant (`hydroid/loopback.py`), stepped by `sleep()`. It has no wall clock, so it runs faster than real time. |
| **maxStep** | The largest stable integration step of an identified model, written into the crane card. crane's plant substeps by it, so `/clock` and topic rates stay standard for every vehicle. |
| **mixer** | What turns body effort into per-thruster commands. There is the vehicle's own (identified from the readback), hydroid's stand-in (`VehicleSpec.mixer()`: loopback and hydroid-owned sinks) and a measured one (`mixing.measured(mm)`). One law covers all of them: `hydroid/model/mixing.py`. |
| **mixer family** | *Thrust space*: the whole corrected effort is turned into thrust and allocated. *Effort space*: each axis is mixed alone in effort, and the parts add in thrust (mhseals mixes this way). Both are identified from the readback; the smaller residual wins (ADR 0003). |
| **plant** | What a simulator steps: hydroid's loopback plant in its own tests, crane's `Plant` (planar or marine6 kernel built from a crane vehicle card) behind the same Vehicle interface for the twin check. |
| **plan** | A list of bounded manoeuvres (primitives): quick, standard, optimized (standard plus adaptive manoeuvres chosen by expected information), spin (the sign check) and verify. |
| **primitive** | One manoeuvre: phases of constant command followed by a coast, with a footprint (`hydroid/plans/primitives.py`). |
| **PWM map** | The one PWM ↔ effort conversion, `effort = ±(pwm − neutral) / span` (`hydroid/io/pwm.py`). A deadband belongs to the thrust curve, not to this map. |
| **sign check** | Whether each thruster pushes, and reads back, the way the vehicle file says. It is judged from single-thruster pulses (`hydroid/est/signs.py`). A reversed thruster stops the fit, and the message gives the line to change. |
| **sink / source** | Where commands go (twist, thrusters, tether, mavros_rc) and where odometry and taps come from. These are the two halves of a Vehicle. |
| **tap** | An optional measured stream: per-thruster readback, observed command, depth, battery, steer angles, surface deflections. |
| **thrust law** | `T = kf·a²` ahead and `−kr·a²` astern outside a hard dead zone (no thrust for \|a\| ≤ deadband); otherwise a measured table. crane uses the same law. |
| **thrust-intent space** | Per-thruster command where +1 means full thrust along the thruster's described forward axis. The stack undoes its own wiring flips once. The per-thruster lane `/thrusters/effort` and hydroid's readback both use it (ADR 0007). |
| **verdict** | The card's readiness (ready / not ready, from the optimized plan's held-out validation flights), or `hydroid verify`'s keep / revert / inconclusive on the water. |
| **Vehicle** | The one interface plans drive: `now() sleep(dt) sample() send_body(e) send_thrusters(a) stop()`. It is implemented by loopback, ROS and crane's in-process twin. |
