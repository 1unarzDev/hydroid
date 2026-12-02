# Suggested captions for the RESULTS figures (figs/data)

Every number below traces to the `<fig>_provenance.txt` file next to each PDF. Wording follows the settled framing:
"vehicles", "prior-informed constraints" (𝒫), and "controller fails (non-finite cost)".

## Fig. (signature) fig_bestfit: Best fit, wrong vehicle (figure*)
**Prediction cannot see what breaks the controller (T3 CFD-anchored ROV, vehicles 400–419).**
(a) Reverse-to-forward thrust-gain ratio k_r/k_f for each thruster, as implied by each card. The base-class
least-squares fit to unlimited noise-free truth data is the best predictor in its class. It sets 25 of 80 reverse gains
negative, on 10 of 20 vehicles, which describes a vehicle whose reverse thrust pushes forward. The true vehicle has
k_r/k_f ≈ 0.68. The prior-informed constraints 𝒫 (k_r ≥ 0.2 k_r,card, total inertia M_ii ≥ 0.5 M_RB,ii, damping
≥ 10 % of nominal) and the CFD-revealed lift terms (+Y_uv, N_ur, still raw LS) both give positive gains.
(b) Closed-loop step-LQR regret of the same cards on the true vehicle, relative to M* (signed; negative = better than
M*'s controller). With the raw fit the controller fails (non-finite cost) on 10/20 vehicles, and the remaining vehicles
have median regret 6.4. A minimal admissibility projection (k_r just above 0, M made positive definite) does not help:
median 11.1, mean 29.6. Under 𝒫, 17/20 vehicles are within ε = 0.1 (median −0.25). With +Y_uv, N_ur, 20/20 are within ε
(median −0.11).
(c) Held-out prediction cost of the base and augmented classes, fitted on 70 % of protocol data. Adding Y_uv, N_ur
changes held-out prediction by a median of 0.6 % (significant on 8/20 vehicles), while closed-loop control changes from
failing to ready.
Note: (a)–(b) use oracle-data cards and (c) uses finite protocol-data fits. The cards in (a) were recomputed with the
repository's P3-T3 code; per-vehicle min k_r and the number of negative k_r are asserted equal to the stored cards.

## Fig. fig_clamp: The prior-informed constraints are load-bearing (single column)
**Without 𝒫 no practical arm becomes control-ready on F1b (vehicles 0–19, 900 s; REV-WAVES R2).**
(a) Final regret of the card each arm ends with, synthesised into LQR as raw LS, with a minimal admissibility
projection, or with the prior-informed constraints 𝒫. The top band counts vehicles whose controller fails (non-finite
cost from a negative reverse gain; scored at the evaluator cap, never averaged). For the tuned protocol, the raw card
fails on 20/20 vehicles. The minimal projection gives median regret 238, and 𝒫 gives median 0.19. For C2, raw fails on
14/20 and 𝒫 gives median 0.69. Only the clairvoyant ceiling reaches ε = 0.1 at all: 1, 1 and 4 vehicles under raw /
minimal / 𝒫.
(b) Share of identification checkpoints at which a constraint binds, mean over vehicles with 95 % CI. The k_r floor
binds at 83 % of protocol checkpoints and 76 % of C2 checkpoints. A fitted k_r is negative at 80 % (protocol) and 71 %
(C2). The total-inertia floor binds at 59 % and 68 %. Every F1b design result therefore depends on 𝒫.

## Fig. fig_plateau: More water does not buy readiness (figure*)
**Regret plateaus above ε (REV-WAVES R1; pre-registered reading "model-form supported").**
Closed-loop regret of the current card against water time: median (line) and IQR (band) over 20 fresh vehicles per
truth; faint lines are individual protocol vehicles.
(a) F1b gate truth, vehicles 500–519. Tuned-protocol mean final regret is 0.187 at 900 s and 0.185 at 3600 s. The paired
change from 1800 to 3600 s is ΔR = −0.003 [−0.010, +0.004]. No vehicle is ready at ε = 0.1 at the end of any budget
(0/20 at 900, 1800 and 3600 s). C2b plateaus near 0.7 (median). The clairvoyant ceiling dips below ε early, then drifts
up: 1/20 ready at 900 s and 0/20 at 1800 s. Its runs end at 1800 s (dot), per the pre-registered cost rule.
(b) T3 CFD-anchored truth, vehicles 440–459. The protocol is flat at about 0.43 (median) and 0.46 (mean), and 0/20 are
ready at any budget.
Quadrupling the water time leaves the regret floor in place, so the limit is the model form, not the amount of data.

## Fig. fig_fragile: Readiness, once reached, is fragile (figure*)
(a) Pooled F1b vehicles 0–19 and 200–219 (n = 40), ε = 0.1. The dotted line is the fraction that has ever reached ε by
t and the solid line the fraction ready at t; the gap between them is drift. For the ceiling, 45 % have ever been ready
by 900 s, but only 10 % are ready at 900 s (at most 33 % at any time). For the tuned protocol, 20 % have ever been ready
and 0 % are ready at 900 s.
(b) Ceiling runs that reached ε = 0.1, aligned at the first crossing; regret/ε on a log axis, shaded band ε–1.5ε. Dark
traces lose readiness under the hysteresis rule (> 1.5ε on ≥ 2 consecutive checkpoints). Pooled over F1b 0–19, F1b
200–219 and T3 400–419, that is 14 of 21 crossed runs (5/10 on vehicles 0–19). By the single-checkpoint statistic it is
20/21, and only 5/21 are ready at 900 s.
(c) Protocol runs that reached ε = 0.2. None lose readiness under the hysteresis rule (0/37). The single-checkpoint
statistic flags 23/37, but these are excursions inside the 1.5ε band; 22/37 are ready at 900 s.
The REV-WAVES R1a ceiling re-exceedance rates (0.92 at 900 s, 0.93 at 1800 s) belong in the text. Drift does not depend
on the constraints (R2).

## Fig. fig_headroom: Headroom exists, but information-based design misses it (figure*, forest)
RMST of time-to-readiness (censored at 900 s), tuned protocol ÷ arm, with paired-bootstrap 95 % CI. A value > 1 means
the arm reaches ε sooner than the protocol. Hollow markers are censoring-dominated cells (both arms > 50 % censored, as
stored). The dashed line is the pre-registered 1.3 bar.
(a) Ceiling headroom at ε = 0.1 is 1.43 [1.19, 1.81] on vehicles 0–19 and 1.33 [1.10, 1.71] on 200–219 (hollow:
censoring-dominated). On fresh vehicles 500–519 it is 1.87 [1.45, 2.68]. It shrinks at ε 0.2/0.3 on F1b (1.09
[0.75, 1.77] on 0–19). The exception is R1a at ε 0.2, which is 1.71 [1.09, 2.74]. On T3 (exploratory) it is
1.04–1.41, censoring-dominated at ε ≤ 0.2. With raw or minimally projected cards the protocol is never ready, so the ratio
cannot be estimated. The stored 1.10 is a censoring artefact and is not plotted.
(b, c) Neither information-based design beats the protocol. C2 (pre-registered variant) is 0.97 [0.87, 1.07] at ε 0.1
and 0.59 [0.46, 0.81] at ε 0.2. C2b is 0.94 [0.88, 0.99] (200–219) and 0.97 [0.93, 1.00] (500–519) at ε 0.1, and about
0.5 at ε 0.2. Both were killed by their pre-registered rules.
Note for the coordinator: the hollow/filled rule is the stored one (both arms > 50 % censored). Under it, T3 at ε 0.3
(1.38) is filled. If "censoring-dominated" should mean *either* arm > 50 % censored, the headline cells (e.g. F1b 0–19
at ε 0.1, where the protocol is 80 % censored) would also turn hollow.

## Fig. fig_rank: Rank, don't certify (figure*)
(a) T3 CFD-anchored ROV, STRUCT-SEL vehicles 420–439. Each vehicle's three candidate classes (base; +Y_uv, N_ur;
+linear-quadratic damping) are plotted by closed-loop validated cost against true deployed regret, both relative to
that vehicle's best. Validation ranks the classes exactly on 12/20 vehicles (Spearman 1). Spearman is 0.5 on 7 and −0.5
on 1 (dashed).
(b) Class chosen by held-out prediction error (open) against the class chosen by a closed-loop validation flight
(filled), per vehicle. Validation never picks a worse class (8 better, 12 ties, 0 worse; ΔR = −0.157 [−0.279, −0.059])
and picks the truly best class on 15/20 vehicles against 10/20. The flight costs 52.2 s, compared with 894 s of protocol
water time (268 s of excitation data). No class is control-ready on any vehicle.
(c) Why the same validation cannot certify readiness (C4B, F1b vehicles 300–319, best-validated card of each run). The
frozen absolute stop bound (0.84) is below the validated cost of every card, including the only ready one (R = 0.083,
cost 2.60). The reason is that each vehicle's own reference model M* scores 1.7–4.2 (band; C4B stores only the range).
Readiness is relative to J(K(M*)), which the pool cannot observe. Validated cost works for relative choices, not as an
absolute certificate.

## Fig. fig_reallogs: Real BlueROV2 logs (single column)
Real public logs from two labs. D1 is a standard BlueROV2 in a tank (unlimited-cable runs); D2 is a BlueROV2 Heavy
(two manual bags).
(a) A naive open-loop fit that takes thrust from the bench T200 curve returns surge mass m_u (●) and yaw inertia I_r (△)
1.6–2.9× the published values of one reference set (von Benzon 2022). The pooled values are D1 1.65 / 1.92 and D2
2.42 / 2.87. Individual runs and bags are in grey.
(b) The scale-free fit, anchored with a weighed mass, attributes this to the installed thrust: k = 0.59 ± 0.10 (D1;
anchor mass assumed) and 0.48 ± 0.08 (D2) of the bench curve, i.e. 1/k ≈ 1.7 and 2.1. The inflated inertias are a
thrust-scale effect, not evidence that the published coefficients are wrong.
(c) On D2 cross-bag prediction, output-error fitting lowers the 5-s surge multi-step error by 13 % and 8.5 % (the two
train/test directions) compared with equation error on differentiated pose. The gains are modest, and OE yaw one-step
prediction is slightly worse. No closed-loop control was flown on these vehicles.

## Supplementary: fig_ttr (superseded by fig_headroom)
Fraction of vehicles that have reached R ≤ 0.1 by water time t, per arm. Panels: F1b 0–19 (pre-registered), 200–219
(replication), 500–519 (R1a). The shaded gap is the ceiling's headroom over the tuned protocol (RMST ratios 1.43, 1.33,
1.87). C2, C2b, D-optimal and multisine are ready on at most 1/20 vehicles by 900 s.
