# 0003 The vehicle's mixer is identified, never assumed

**Decision.** When per-thruster readback is available, the vehicle's own mixer is fitted from steady single-axis
holds in both families (thrust space and effort space), and the one with the smaller residual is kept. The fit uses
the structural form, so a person's stick crosstalk does not invent couplings. Decoupling and trim are solved
through that measured mixer.

**Why.** Real mixers differ (mhseals mixes in effort space). A correction derived through the wrong mixer made
leakage worse in dev-3.
