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
