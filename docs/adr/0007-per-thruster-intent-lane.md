# 0007 The per-thruster lane is in thrust-intent space

**Decision.** The per-thruster command (`io.thrusters_out`; on mhseals the mux's `thrusters` lane on
`/thrusters/effort`; on crane's T1 bridge the same topic) is a `Float64MultiArray` with one value per thruster in the
vehicle file's order. +1 means full thrust along that thruster's described forward axis. The stack undoes its own
wiring flips in one place. The value is neutral after a short silence. hydroid converts the readback to the same
space with `io.thrusters.reversed`, and the sign check (`hydroid check --spin`, and before every fit) verifies both
the readback and the thrust direction.

**Why.** A full vector is the most general lane: one or many thrusters, any count, any stack, crane included. Three
independent reversal flags (driver, pin, hydroid) used to have to agree with nothing checking them.
