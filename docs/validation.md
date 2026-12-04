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

Mixer families: every no-ablation cell runs with the vehicle's stack mixing in thrust space and in effort space
(mhseals_hardware mixes efforts). G1/G2 apply to the thrusters path on both families and to the body path on
thrust-space mixers; G8 covers the body path on effort-space mixers.

Results go to `docs/validation_results.md` with the commit, the campaign names and per-gate tables.
