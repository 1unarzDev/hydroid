# Owner priorities, 2026-12-02 ~15:50 (verbatim; supersedes plan_next order and GEN-X timing)

Priority order. Pre-register each item (hash the plan) before running it.

1. Finish R1c. Run uv-exciting maneuvers at the tuned protocol's pool time, then select the structure (prediction vs. validation flight) on fresh T3 vehicles. This is the open question the paper rests on. Decision rule: does the augmented class become ready, and does validation pick it?
2. Make the post hoc headline confirmatory. On 20 fresh T3 vehicles, recompute identifier+P vs. M* floors for step/LQR (and step/MPC). Claim: the bounded fit beats M* (floor < 0).
3. Finish refscore on all vehicles, not one. Score regret against a projected M* and against a true-dynamics controller reference. Report whether the headroom, plateau and lost-readiness conclusions change.
4. Re-establish F1b admission. Run the K9b diagnostic, pre-registered, on fresh F1b draws. Either drop the figure-eight task from confirmatory claims or add vehicles until its floor's upper bound is below ε/3.
5. Ablate output error's failure across 10+ vehicles: multi-step loss, prior weight, and delay/lag estimation, each toggled separately. Also run OE once on T3.
6. Scope test: run one MPC design wave on the ROV, comparing the tuned protocol against the clairvoyant planner.

Stop (answered):
- New in-class adaptive designs (information or self-predicted regret). Both failed their own kill rules, and Eq. (6) explains why.
- Further budget extensions on the tuned protocol. The plateau is confirmed from 900 to 3600 s.

Defer:
- Catamaran and torpedo studies. The current tasks leave data nothing to do. Revisit with harder tasks (aggressive speed, MPC) once the ROV results are confirmed.
- Validation-driven experiment selection (bias shaping). This is the natural next method, likely its own paper. Exploratory only for now.
