# 0005 Actuator kinds are description-driven

**Decision.** Each actuator kind (fixed thruster, azimuth, control surface, body-gain stand-in) is one module under
`hydroid/actuate/` with `parse`, `wrench`, `features`, `prior` and `excite`. The fit, the loopback plant, the plans
and derive loop over the vehicle's kinds. A new vehicle needs only its vehicle file.

**Why.** Vehicle code does not scale. With kinds, a new vehicle costs about 20 sidecar lines.
