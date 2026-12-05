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

**G1, re-anchored for physics-limited vehicles.** For each vehicle x plan x path x mixer group, the study computes on
the loopback truth the oracle-best correction: a search over the whole space the vehicle's own stack can express
(decoupling C and C- off-diagonals among the axes the mixer pushes, and a trim effort on them), minimising the same
max-over-axes-and-signs cross leakage G1 scores (`research/hydroid_research/matrix/oracle.py`: a seeded differential
evolution over the whole bounded space, then bounded Powell from it, the identity, two seeded random starts, the
correction hydroid's solvers derive on the true model with an exactly measured mixer, and hydroid's own correction, so L_best <= L_hydroid by construction and a weak search cannot make the re-anchor vacuous;
the identity is always in the space). Its median over the group is L_best.
- The limit must be proven by the oracle's own search (L_search: the global search plus the true-model start, never
  hydroid's correction); the bound uses the best known correction (L_best = min of the search and hydroid's own, so a
  correction hydroid found and the search did not still counts as achievable).
- Where L_search <= 0.5 x L_uncorrected the original G1 holds unchanged (< 0.5 x uncorrected, <= the ladder).
- Where L_search > 0.5 x L_uncorrected (no correction the search can find halves the leakage), the group passes if L_hydroid <= L_best + 0.5 x (L_uncorrected - L_best), i.e. hydroid captures >= 50 % of the achievable
  reduction, and L_hydroid <= the ladder where it runs.
- In both cases never-worse holds per axis: per planar row (X, Y, N), cross or still, the share of cells where
  hydroid's correction raises that row's leakage by > 0.02 is <= 1/30, and no cell raises any row by > 0.05 (the G9
  band applied to each axis).
- Physics note: the metric takes the worst axis and sign. A vehicle whose only sway/yaw actuator is a stern surface
  or a single bow tunnel cannot cancel a yaw moment without an equal sway push, so halving the maximum may be
  impossible for any correction; the oracle measures how much is possible instead of assuming it. The original-metric
  ratio is still reported for every group. On dev seed 1000 the oracle search reaches 0.42 (rudder_boat) and 0.43
  (torpedo_fins) of the uncorrected leakage, so those two keep the original G1 unless the dev/confirm medians say
  otherwise. Residual risk, stated: a search can miss a better correction (on azimuth_boat seed 1001 it reached 0.13
  where hydroid's own correction reached 0.005), so a group could fall under the re-anchor without being truly
  limited; both values are reported per group so a reader can see when that happens.

**G10(b), harmful cells only.** verify must catch a correction that truly harms. Per verify cell:
- the fixed +0.3 off-diagonals (yaw<-surge, yaw<-sway, sway<-yaw) are applied when they raise the true leakage
  (cross or still) by >= 0.02;
- otherwise (the mixer cannot express them, e.g. rudder and torpedo vehicles, or they lower the leakage, e.g.
  azimuth_boat) the vehicle's own expressible correction is used with its sign flipped: the oracle's (C, C-, trim)
  becomes I - k (C - I), I - k (C- - I), -k trim, with k the first of 1, 2, 4, 8 that raises the true leakage by >= 0.05;
- if neither harms, the cell is not a G10(b) cell (counted and reported, not scored).
- Gate: verify says revert in >= 95 % of the harmful cells. G10(a) is unchanged. The analysis reports, per vehicle,
  which perturbation was used and how many cells it covers.

These replace the G1 and G10(b) rows above for dev-8 and confirm-2; G2-G9 and G11 are unchanged.
