# Reference vehicle descriptions

Each directory holds a plain URDF and a `hydroid.yaml` sidecar (format: `hydroid/describe/spec.py`). Load with
`spec.load('descriptions/<name>')`.

| name | hull | thrusters | actuated axes | source |
|---|---|---|---|---|
| `diff_boat` | surface | 2 fixed stern (T200 assumed) | surge, yaw | crane_ml `minimal_boat.urdf` |
| `omni_boat` | surface | 4 x T200, X at 45 deg | surge, sway, yaw | mhseals `blastoise.xacro` via crane_ml `blastoise.urdf` |
| `pvc_sub` | submerged | 6 bilge-pump (4 vectored, 2 vertical) | surge, sway, heave, roll, yaw | platform-sub `epsilon.urdf` + `epsilon_v1.json` |
| `table_boat` | surface | omni_boat hull, thrust from a T200 16 V table (`curve: table`, csv) | surge, sway, yaw | `omni_boat` URDF, approximate T200 curve |
| `azimuth_boat` | surface | 2 stern azimuth (steer joints in the URDF, measured angles) | surge, sway, yaw | hand-authored |
| `rudder_boat` | surface | 1 stern thruster + rudder (`surfaces:`) | surge (yaw at speed) | hand-authored |
| `torpedo_fins` | submerged | 1 stern thruster + 4 cruciform fins | surge (yaw, pitch at speed) | hand-authored |
| `bluerov2_heavy` | submerged | 8 x T200 (4 vectored, 4 vertical) | all six | hand-authored: `bluerov2_heavy_v3.json` + ArduSub VECTORED_6DOF |

All values are estimates unless a sidecar's `notes` says measured.
