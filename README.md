# hydroid

Characterize a boat or sub and fix its drift. Point hydroid at a vehicle description (a URDF plus a short
`hydroid.yaml`) and two topics, a body-effort command and odometry. It drives bounded manoeuvres by itself, or lets
you drive, or watches your team drive with their own controller. Then it fits a model with uncertainty and exports
the corrections: decoupling, a trim that cancels the bias, speed curves and limits, and for subs, buoyancy and trim.

```
  vehicle (URDF + hydroid.yaml) ─┐
  /cmd_vel_effort  ◄── hydroid ──┤  drive · run · watch  ──►  log ──► fit ──► card.yaml ──► astro result
  /odom/local      ──►           │  (optional taps: per-thruster readback, applied command, depth, battery)
```

It sits beside astro (the workspace), crane (the simulator) and tether (the pins), and needs none of them. astro
lists its commands from `help.yaml` (`astro hydroid run quick`), crane is where it is tried in simulation, and an
exported result goes into a vehicle's config with `astro apply`.

## The vehicle

```yaml
# hydroid.yaml, next to the URDF
urdf: blastoise.urdf
hull: surface                         # surface | submerged (adds heave, roll, pitch)
thrusters: {links: [FL_thruster_link, FR_thruster_link, RR_thruster_link, RL_thruster_link], curve: t200}
io: {command: /cmd_vel_effort, odom: /odom/local}
arena: {x: 30, y: 15}                 # m of clear water: every manoeuvre's footprint fits inside it
```

By default hydroid publishes body effort on `io.command` and the vehicle mixes it. `io.sink` sends commands elsewhere:
`thrusters` (per-thruster topic), `tether` (a bare vehicle's pins, `io.tether: {group: thrusters}`; needs the tether
package) or `mavros_rc` (RC overrides for ArduSub through mavros, `io.rc`; needs `mavros_msgs`). With a
per-thruster sink hydroid mixes with the description's geometry and says so in the log. See
[docs/design.md](docs/design.md#sinks-where-commands-go).

Thrusters are URDF links: any number, any pose and direction. A thruster that can only push coupled axes (a
torpedo's bow tunnel thruster) gets its own manoeuvres. Reference descriptions are in `descriptions/`: a
diff-thrust boat, an omni (X) boat, a PVC sub and a BlueROV2 Heavy.

## Using it

```
hydroid check                         # what it found: thrusters, the axes it can push, the topics it needs
hydroid drive                         # drive by hand: live speed, coverage, "do next"; quit to fit
hydroid run quick                     # automatic: still, then steps at three levels per axis (~10 min)
hydroid run standard --thrusters      # thorough: full effort, fast doublets, each thruster alone
hydroid watch                         # your team drives with their own controller; hydroid only listens
hydroid fit LOG                       # refit a recorded log
hydroid card show CARD                # the corrections in plain words, with 90 % intervals
hydroid export astro CARD             # a result for astro apply (decoupling, speed curves, bias, limits)
```

`--loopback` on drive and run tries any of it on a simulated copy of the vehicle with random faults, no robot needed.
In drive, keys step levels (w/s surge, a/d sway, q/e yaw, r/f heave; space stops), so it behaves the same in any
terminal; in kitty, keys drive while held.

From a launch file: `ros2 launch hydroid hydroid.launch.py vehicle:=~/boats/my_boat plan:=quick` (plan: quick,
standard, optimized, watch, verify with `card:=`); it runs the same CLI as one process.

Design and safety: [docs/design.md](docs/design.md).

## Research

The paper, *hydroid: Fault-Aware Closed-Loop Identification of Marine Robots with Conformal Error Bands*, is in
[`paper/`](paper/main.pdf). The study code sits beside the tool and the tool never imports it:

| | |
|---|---|
| `world/` | simulated pool, plant, faults and sensors the tool is tested against (hidden truth) |
| `lab/` | estimators and data loaders used in the study |
| `bench/` | experiment runners, baselines and scoring |
| `results/final/` | held-out results behind the paper's tables and figures |

Tests: `python3 -m pytest test` (tool), `make test` (tool and study).
