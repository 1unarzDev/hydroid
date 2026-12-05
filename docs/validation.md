# Validation (sim only): what "works" means, fixed before the confirmation wave

hydroid counts as validated when every gate below passes on the **confirm** wave (seeds 2000-2029, never used to
tune anything). The **dev** wave (seeds 1000-1009) is for finding failures and calibrating the posterior; anything
changed after it is re-run on dev, then confirm runs once. Runner: `research/hydroid_research/matrix`.

Each cell: a vehicle with random faults (per-thruster gain spread ~8 %, CG offset ~2-3 cm, body bias, a current,
for subs net buoyancy and trim), one plan, one estimator path (`thrusters` = per-thruster readback available,
`body` = only the two-topic contract), one ablation. The truth is the loopback plant, which the estimator never sees.

| Gate | Metric | Pass |
|---|---|---|
| G1 correction | leakage after hydroid's exported correction (effort-equivalent, max over axes and signs, each axis pushed at 0.6 or, where the corrected command saturates the thrusters, halved until it does not), median over cells, per vehicle x path, with no ablation | < 0.5 x the uncorrected leakage, and <= the astro ladder (its own code) on the vehicles the ladder can run; torpedo_bow excluded (its mixer can only command surge: no body-level correction exists) |
| G2 bias | leakage at zero command after correction, median | < 0.3 x uncorrected (the ladder cannot fix this at all) |
| G3 prediction | open-loop NRMSE of a fresh multi-axis sequence (6 s windows), thrusters path, median per axis | < 0.25 |
| G4 coverage | share of cells with \|estimate - truth\| / sd < 1.645 (yaw bias, CG offset, net buoyancy) | 0.80-0.97 (90 % nominal) |
| G5 manual | G1 and G2 on the manual and manual_hh plans | same thresholds as G1/G2 |
| G6 robustness | G1 per ablation | < 0.7 x uncorrected for every ablation (dead_thruster: no gate, reported) |
| G7 no crash | cells that raise | 0 |
| G8 never worse | body path on effort-space mixers (no readback: hydroid exports no decoupling or trim there, by design) | median leakage ratio <= 1.02 |
| G9 never worse after the gate (added 2026-12-04, before dev-4) | per vehicle x plan x path x mixer x ablation group: share of cells whose exported (gated) correction raises leakage (cross or still) by more than 0.02 of full effort over the uncorrected vehicle; and the largest such rise in any cell | share <= 1/30 and no cell above 0.05 |
| G10 verify decides (added 2026-12-04, before dev-4) | `hydroid verify` on the loopback truth, before = uncorrected, after = (a) the exported correction, (b) a wrong decoupling (off-diagonals +0.3 on yaw<-surge, yaw<-sway, sway<-yaw) | (b) says revert in >= 95 % of cells; (a) never says revert, and says keep in >= 90 % of the cells whose true leakage the correction lowers by >= 0.02 |
| G11 sign check (added 2026-12-04, before dev-5 and confirm-2) | `hydroid.est.signs` on the standard plan's single-thruster pulses (thrusters path): (a) one thruster's propeller reversed in the truth, (b) one thruster's readback reversed; and every no-ablation cell whose log has single-thruster pulses | per kind: caught in >= 95 % of cells; a reversed thruster or readback judged ok in 0 cells; false alarms (any thruster flagged with nothing reversed) in <= 1 % of clean cells |

Mixer families: every no-ablation cell runs with the vehicle's stack mixing in thrust space and in effort space
(mhseals_hardware mixes efforts). G1/G2 apply to the thrusters path on both families and to the body path on
thrust-space mixers; G8 covers the body path on effort-space mixers.

G9 band rationale: 0.02 of full effort is just above the astro ladder's own couple tolerance for cross terms
(0.015, `research/hydroid_research/matrix/baseline.py` TESTS), i.e. a change the existing tooling could not resolve;
the 1/30 allowance is one cell in a confirm group of 30 seeds. G9 and G10 were written after the dev-3 results and the
fixes they prompted (structural mixer fit, export gate, positive masses, verify), and before any dev-4 or confirm-2
cell ran. G11 was written with the sign check (z threshold 3, fixed in code), before any dev-5 or confirm-2 cell ran;
dev-5 (dev4 + the G11 cells) is where any G11 tuning happens.

Results go to `docs/validation_results.md` with the commit, the campaign names and per-gate tables.

## Amendment 2026-12-05 (owner proxy ruling OP-164; written before any confirm-2 cell ran)

**G1, re-anchored for vehicles limited under the per-axis never-worse constraint.** Scope: rudder_boat and torpedo_fins (the vehicles OP-164 names; a
wider scope needs its own ruling); torpedo_bow stays excluded as in the table above. For each vehicle x plan x path
x mixer group, the study computes on the loopback truth the oracle-best correction over the space the vehicle's own
stack can express: decoupling C and C- off-diagonals among the axes the mixer pushes (diagonals fixed at 1, entries
within +-1) and a trim effort on those axes (within +-1), minimising the same max-over-axes-and-signs cross leakage
G1 scores (`research/hydroid_research/matrix/oracle.py`). Its median over the group is L_best; the identity is always
in the space.
- L_best is the minimum over a multi-start search seeded with every known correction (owner proxy OP-180): a seeded
  differential evolution over the whole bounded space, then bounded Powell from it, from the identity, from two
  seeded random starts, from the correction hydroid's solvers derive on the true model with an exactly measured
  mixer, and from hydroid's own correction (also scored as given). The answer must satisfy the per-axis
  never-worse rule exactly (no planar row, cross or still, more than 0.02 above uncorrected; the same rows, baseline,
  metric function and constant as hydroid's rule below): a penalty steers the search, and every candidate is then
  checked and dropped if it breaks the rule (the identity always passes). So the oracle cannot reach a low cross
  leakage by moving the leak into another axis. The oracle holds each candidate to the rule while hydroid is allowed
  1 cell in 30 above 0.02 per group; that asymmetry makes the oracle stricter (L_best higher, the bound looser) by at
  most a cell or two of a group median, and is accepted.
- Which vehicles are re-anchored is decided once, on the dev-8 cells, and frozen (decision rule below,
  `research/hydroid_research/matrix/g1_anchor.json`, written by `analyze RESULTS --freeze-g1` and committed before
  any confirm-2 cell runs); scoring confirm-2 reads that file and never re-decides it. Without the file every vehicle
  is on the original G1.
- A vehicle not re-anchored, or outside the scope: the original G1 holds unchanged (< 0.5 x uncorrected, <= the
  ladder).
- A re-anchored vehicle: each of its groups passes if
  L_hydroid <= L_best + 0.5 x (L_uncorrected - L_best), i.e. hydroid captures >= 50 % of the achievable reduction,
  and L_hydroid <= the ladder where it runs. What the search reached without hydroid's correction is reported beside
  it (information only).
- In both cases never-worse holds per axis, per group: the share of the group's cells where hydroid's correction
  raises any planar row's leakage (X, Y or N; cross or still) by > 0.02 is <= 1/30, and no cell raises any row by > 0.05 (the G9 band
  applied to each axis; "any row" is the stricter reading).
- Decision rule, frozen before dev-8 is read (owner proxy OP-185): per vehicle, the medians of L_best and
  L_uncorrected over all its G1 cells in dev-8 (no ablation, driven plans, not the body path on effort-space mixers).
  Both vehicles are re-anchored only if BOTH have L_best > 0.5 x L_uncorrected; otherwise NEITHER is (both stay on
  the original G1). For every vehicle with L_best <= 0.5 x L_uncorrected (an achievable reduction exists) a failure
  analysis
  (docs/FAILURE_G1_FINS.md: measured root cause, 2-3 method-level fixes, a $0 dev-seed diagnostic that tells them
  apart, a kill rule; written by a fresh agent plus a red-team) is required before confirm-2 runs on it.
- Wording for any claim: these vehicles are "limited under the per-axis never-worse constraint (best achievable
  reduction <number from dev-8>)", not limited by physics alone: the constraint is part of the gate's design.
- Physics note: the metric takes the worst axis and sign. A vehicle whose only sway/yaw actuator is a stern surface
  or a single bow tunnel cannot cancel a yaw moment without a sway push in a fixed ratio set by the lever arm, so no
  pre-matrix or trim can halve the maximum without raising another axis by more than the never-worse band. Measured on dev seed 1000 with the per-axis
  rule enforced, the oracle reaches 0.99 of the uncorrected leakage on rudder_boat and torpedo_fins (without that rule
  it reached 0.42-0.43 by moving the leak into the surge still term, which hydroid would not be allowed to do). The
  original-metric ratio is still reported for every group.

**G10(b), harmful cells only.** verify must catch a correction that truly harms. Per verify cell:
- the fixed +0.3 off-diagonals (yaw<-surge, yaw<-sway, sway<-yaw) are applied when they raise the true leakage
  (cross or still) by >= 0.02;
- otherwise (the mixer cannot express them, e.g. rudder and torpedo vehicles, or they lower the leakage, e.g.
  azimuth_boat) the vehicle's own expressible correction is used with its sign flipped: the oracle's (C, C-, trim)
  becomes I - k (C - I), I - k (C- - I), -k trim, with k the smallest in (0, 8] that raises the true leakage (cross
  or still) by >= 0.05 (a grid, then bisection);
- if that cannot reach 0.05 (the vehicle's correction is close to the identity), the most harmful direction the same
  space expresses (a bounded search maximising the rise), scaled down to the smallest size that raises the leakage
  by >= 0.05. Both fallbacks sit at the 0.05 margin, so a revert says verify sees a harm of that size, not only a
  gross one; the rise of every perturbation is recorded;
- if nothing expressible harms, the cell is not a G10(b) cell. Every vehicle's harmful share is reported; a vehicle
  with fewer than 90 % harmful verify cells is escalated to the owner rather than silently unscored.
- Gate: verify says revert in >= 95 % of the harmful cells, pooled and for every vehicle with harmful cells. G10(a)
  is unchanged. The analysis reports, per vehicle, which perturbations were used and how many cells each covers.
  Rows from earlier waves (no recorded perturbation kind) are not counted.

These replace the G1 and G10(b) rows above for dev-8 and confirm-2; G2-G9 and G11 are unchanged.

## Amendment 2026-12-05 (2): the G1 anchor's admissible corrections (owner proxy OP-422, OP-444, OP-450)

**Disclosure.** Written after dev-8 was read (dev seeds 1000-1009 only); no confirm-2 cell has run. Scope stays
rudder_boat and torpedo_fins. g1_anchor.json is not re-frozen: which vehicles are re-anchored was decided on dev-8 and
still holds. A 2 % own-push rule (OP-424/425) was tried and withdrawn before any wave (OP-444): it forbade genuine bias
trims on 7 vehicles (any trim t shifts a push by about t/level). Shrinking the oracle's admissible set raises its best
and so LOOSENS the bound hydroid must meet, and this was decided after dev-8 was read: on the dev-8 matrix rows the
bound was rudder_boat effort 0.0455 (best 0.0442) and torpedo_fins effort 0.2525 (best 0.2474); under this rule a local
probe on the same truths gives 0.0459 (0.0450) and 0.2535 (0.2493). The numbers below come from that probe
(the oracle on the truth, which is plan-independent), not from matrix rows; dev-9 recomputes them in every cell.

**Rule of record (OP-422 + (i), OP-450).** For the two re-anchored vehicles an oracle candidate is admissible only if
- it raises no still row (X, Y, N at zero command) above uncorrected (band 0; the cross rows keep the 0.02 band), and
- (i) when it has a trim, that trim applied alone (identity decoupling) lowers the still maximum below uncorrected:
  what a trim is for, and the test hydroid's export gate already makes on its own trims (in 95 % of draws).

The G1 verdict for those vehicles uses this anchor (`leak_best`, recorded with `oracle_rule`); OP-422 alone is
computed beside it for information (`leak_best_422`). On dev seeds both give the same medians (raw / best / bound):
rudder_boat effort 0.0467 / 0.0450 / 0.0459, thrust 0.0519 / 0.0518 / 0.0518; torpedo_fins effort 0.2577 / 0.2493 /
0.2535, thrust 0.2915 / 0.2843 / 0.2879. A reduction of up to 3.6 % of raw under the G1 metric exists that hydroid's
identity does not capture, so G1 FAILS for those groups (OP-450: recorded with the numbers; whether it is material is
the owner's question, default FAIL). Part of that reduction comes from a smaller forward push (below), since G1
divides by full-effort reach, not by the delivered push; it is reported as "a reduction under the G1 metric", not as
a genuine decoupling.

**Asymmetry, disclosed.** hydroid may raise a still row by up to 0.02 (G9, and its export gate's ROW_MARGIN), the
oracle not at all. This makes the oracle stricter (its best higher, the bound looser for hydroid) by at most what
still-raising trims buy: on dev seeds 0.0008 (rudder effort, 0.0442 -> 0.0450) and 0.0019 (fins effort). hydroid
exports no correction on these vehicles in dev-8, so its own still rise there is 0. The G10(b) harmful perturbation is
unchanged: it is still built from the dev-8 oracle (0.02 on every row) for every vehicle.

**Physics note.** Both vehicles' correction space is a surge trim alone (the mixer pushes only surge; the stern surface
turns the vehicle only with flow). G1 takes the worst axis and sign, normalised by full-effort reach. With the 0.02 band
on every row the dev-8 oracle reached its best by trimming surge until the still surge row rose by exactly 0.02 (the
boat creeps at rest), balancing the forward and astern yaw leaks; that contradicts G2 (still < 0.3 x uncorrected), so
band 0 on the still rows excludes it. Rule (i) further excludes trims that leave drift at rest unchanged (found on
seed 1001: a trim inside the thruster deadband). It does NOT exclude a trim that lowers the still maximum slightly
(through the propeller's lever arm against the yaw bias) while also shrinking the forward push (rudder_boat seed 1008:
20.6 -> 16.9 N); such trims set the remaining reduction above.

**Claim wording.** "On rudder_boat and torpedo_fins hydroid exports no correction; the best correction the stack can
express that adds no drift at rest lowers the G1 metric by up to 3.6 % (partly by weakening the forward push), which
hydroid's gate cannot show in 95 % of plausible vehicles: G1 FAIL by that margin."

**Export gate (tool change, not a gate definition).** hydroid's gate now judges the correction as applied (decoupling
and trim together) on every planar row, cross and still: a part is kept only if in >= 95 % of draws it lowers its target
and no row rises by more than 0.02 (the G9 band); a half-size correction is tried before withholding.
