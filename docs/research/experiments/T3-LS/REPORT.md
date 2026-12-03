# T3-LS REPORT (worker "b-t3ls", 2026-12-02)

**Headline: switching from OE to LS/EE does not make T3 ready. Verdict: "model-form/data-limited even with LS", and the rule is met narrowly.** None of the 16 LS/EE arms is ready at ε 0.2 at the end of the budget on 25 % or more of seeds. The best is 3/20 = 0.15 [0.05, 0.36] (LS, augmented class, protocol_ls, 900 s and 1800 s). The lowest per-arm mean final regret is 0.44 [0.36, 0.53] (EE, base, protocol_ls, 1800 s). That clears the 0.40 bar as a point estimate, but its CI includes 0.40. LS beats OE on the same data on every seed, so OE was hurting, but removing it does not bring readiness.

**Method.** The plan was committed alone (689efff, sha256 b26cc0ce…) before any non-DEV run; only DEV seed 1000 was used, for the code check and timing.
- **Data:** T3 seeds 440–459. The frozen protocol_ls arm runs through `run.run_arm` unchanged, giving the same executed data as R1b/R1c.
- **Designs:** protocol_ls and uv (R1c switches `UV_DIRS` and `uv=True`), each at 900 s and 1800 s as separate runs.
- **Estimators:** every primitive is also credited to LS (the PlainLS arithmetic, which is the arm's own estimator) and to EE (`LagProfilePosterior`: prior MAP, EIV, weights, lag profile). Sensing is Case P.
- **Classes:** base, and aug = base + Y_uv + N_ur, fitted jointly from the same normal equations.
- **Controller card:** `assemble` + `sanitize`, the F1b prior clamps.
- **Regret:** the STRUCT-SEL/R1c recipe (LQR, step + eight, 3 variants, vs M*_rich), at the end of the budget and at every 60-s checkpoint.

**Ready counts at end of budget (any 60-s checkpoint in brackets), n = 20 per arm**

| Arm | Design | ε 0.1 | ε 0.2 | Mean final regret |
|---|---|---|---|---|
| LS base | protocol_ls | 0 | 0 [any: 1] | 0.50 [0.40, 0.60] at 900 s, 0.49 at 1800 s |
| LS aug | protocol_ls | 1/20 at 900 s, 0 at 1800 s | 3/20 [any: 5/20] | 0.45 [0.34, 0.57] at 900 s, 0.46 at 1800 s |
| EE base | protocol_ls | 0 | 1/20 | 0.46 at 900 s, 0.44 [0.36, 0.53] at 1800 s |
| EE aug | protocol_ls | 0 | 0 | 0.47 at 900 s, 0.46 at 1800 s |
| LS base / aug | uv | 0 | 0 | 1.03 / 0.99 |
| EE base / aug | uv | 0 | 0 | 1.16 / 1.18 |

The rule does not use the any-checkpoint numbers. The highest is 5/20 = 0.25 [0.11, 0.47] (LS aug, protocol_ls), which reaches 25 % only at some checkpoint, not at the end.

**Paired aug − base, end of budget:**
- LS, protocol_ls: −0.05 [−0.11, 0.02] at 900 s and −0.03 [−0.10, 0.04] at 1800 s; aug better on 12/20.
- LS, uv: −0.04 [−0.06, −0.01], aug better on 16/20 (900 s) and 17/20 (1800 s).
- EE: +0.01 to +0.03, aug worse on 15–18/20.

**LS/EE vs OE (stored R1c, uv design only, paired, same data)**

| Comparison | Mean difference | Per-seed |
|---|---|---|
| LS − OE, base, 900 s | −0.35 [−0.58, −0.17] | LS better 20/20 |
| LS − OE, aug, 900 s | −0.39 [−0.64, −0.19] | 20/20 |
| LS − OE, aug, 1800 s | −0.41 [−0.63, −0.25] | 19/19 |
| EE − OE, base, 900 s | −0.23 [−0.47, −0.05] | 14/20 |
| EE − OE, aug, 900 s | −0.20 | 10/20 |

- At 1800 s, base, the mean difference is about −26.6 because of one OE blow-up; the median is −0.25 for LS and −0.16 for EE.
- OE itself is 0/20 at ε 0.2 in every cell, with mean about 1.38.
- No stored OE fit exists for protocol_ls on these seeds (STRUCT-SEL used 420–439), so that design has no OE comparison.

**Secondary results:**
- **Doubling the budget does nothing:** 1800 − 900 s is between −0.01 and +0.01 in every arm.
- **The uv design is much worse than protocol_ls:** paired uv − protocol_ls is +0.54 [0.43, 0.65] for LS base and +0.70 [0.59, 0.82] for EE base. Adding the u·v segments degrades the identifier-class fit.
- **LS − EE** is +0.04 to +0.05 for base on protocol_ls, and −0.12 to −0.19 on uv.
- **LS fitted Y_uv:** median −48 at 900 s and −55 at 1800 s on uv (CFD −32 ± 11), and −7 / −5 on protocol_ls, where u·v is barely excited.

**Diagnostics (all pass):**
- 80/80 cells, 0 failed, all regrets finite.
- The LS base estimate equals the arm's own PlainLS mean exactly (max difference 0.0).
- uv data are identical to R1c on all 39 stored runs (water time within 4.7e-7 s, primitive counts equal).
- The regret hyperparameters are `q2r2_recipe_hyper_F1b.json`, the same as STRUCT-SEL.

**Deviations and limitations:**
1. **EE-aug is not a real augmented-class test.** The card's extra-term prior sd for Y_uv is 0.0198, against a CFD value of −32. EE therefore pins Y_uv near 0 (|Y_uv| ≤ 0.024), so EE-aug is effectively EE-base. This follows the plan as written, but only the LS-aug rows test the augmented class.
2. **The verdict is fragile.** It rests on a 0.04 margin over the 0.40 bar, and the best arm's any-checkpoint ε 0.2 rate hits 0.25. For the paper, "not the estimator; model form or data" is safer than "model form" alone.
3. **I made a git commit.** It contains only the plan file (689efff), because the task said "committed alone"; this departs from the README rule that workers never commit. Nothing else was committed, and the orchestrator's later HEAD 483cf47 was left untouched.
4. **Code:** two new modules, no existing module edited. `hydroid/design/t3ls.py` reuses `run_arm` through a temporary PlainLSPosterior subclass and arm_credit hook that are restored after the run.

**Cost:** crane spend went from $45.04 to $45.15, so about $0.11 against the $1.50 cap. That is 3.36 job-h (81 jobs including the canary, campaign hydroid-t3ls-1, `needs.mem_gb` 2). The whole wave finished in about 7 min, so the 30-min stall rule never applied.

Files are in `/home/lunarz/hydroid/docs/experiments/T3-LS/`:
- analysis_plan.json
- results.json
- diagnostics.json
- provenance.json (vehicle_set_hash 8138cfb37ee04854)
- verdict_proposal.json
- runs/ (80 cell JSONs)

Code: `/home/lunarz/hydroid/hydroid/design/t3ls.py` and `/home/lunarz/hydroid/hydroid/design/t3ls_analyze.py`.