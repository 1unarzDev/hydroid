# 0006 FRD in the core, FLU at the edges

**Decision.** Everything inside hydroid is FRD body about the CG, with a NED-like world. ROS messages (FLU/ENU) are
converted in exactly one place (`hydroid/frames.py`, `hydroid/ros/convert.py`). Exports convert to the target's
frame (crane cards are FRD/NED too).

**Why.** One frame in the maths removes a whole class of sign bugs. The marine convention is FRD.
