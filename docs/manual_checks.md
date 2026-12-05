# Manual checks (about five minutes, on the loopback, no vehicle)

The tmux path is tested automatically (`test/test_drive_tmux.py`: level keys, space, Esc, a closed terminal stops the
vehicle). These need a person, because they depend on a real terminal emulator or a real network link.

Start each with `hydroid drive --loopback --vehicle descriptions/omni_boat`.

| # | Where | Do | Expect |
|---|---|---|---|
| 1 | kitty | hold `w` for 2 s, release | the header says "hold keys"; surge rises while held and returns to 0 on release |
| 2 | kitty | hold `w`, click another window (focus loss) | surge returns to 0 |
| 3 | kitty | resize the window while driving | the screen redraws; no crash |
| 4 | ssh into the machine, then drive | press `w` twice, then kill the ssh client (close its window) | on the machine, `pgrep -af "hydroid drive"` is empty within 2 s |
| 5 | plain terminal (not kitty) | press `w` three times | level keys: surge 30 %, stays there; space stops |

Record the date and anything odd in docs/STATUS.md.

## On the vehicles (the owner; each tightens what hydroid can claim)

| # | Vehicle | Do | Why |
|---|---|---|---|
| 6 | every vehicle | `hydroid check --spin` in clear water (each thruster alone, +-40 % for 2 s) | the sign check: every thruster pushes and reads back as the vehicle file says, or the line to change is printed |
| 7 | BlueROV2 Heavy | ArduSub motor test, then `MOT_n_DIRECTION` per motor | the description's directions are checked against ArduSub's frame factors (test_rov_signs.py), not against the props fitted |
| 8 | BlueROV2 Heavy | small RC override per axis through the `mavros_rc` sink, watch the motion | the RC channel signs are ArduSub defaults (documented, not measured on this vehicle) |
| 9 | Blastoise | weigh it | the description's 31.0 kg is a corpus/URDF figure; hydroid identifies effective masses relative to it |
| 10 | every vehicle | one bollard pull (`hydroid run ... --bollard N`) | without it every absolute force is scaled by the thrust prior (the crane run exported a twin at about half the true scale) |
