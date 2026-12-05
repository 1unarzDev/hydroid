# 0001 Two topics are the whole contract

**Decision.** hydroid needs one body-effort command topic and one odometry topic. Every other stream is an optional
tap: per-thruster readback, observed command, depth, battery, steer and surface angles. A missing tap only removes
the quantities that need it.

**Why.** Teams' stacks differ in mux, modes, e-stop and controllers. hydroid has to drop into any of them without
vehicle-specific modes. Arbitration, RC authority and emergency stops stay inside the vehicle.
