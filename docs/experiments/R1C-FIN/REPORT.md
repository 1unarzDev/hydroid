# R1C-FIN report (worker "t3conf", 2026-12-02)

**Headline: Q1 is NOT READY and Q2 is INCONCLUSIVE (the primary cell is the uv design with LS, selected by validation flight).**
- At the tuned protocol's pool time (900 s of water, the same as protocol_ls), the u·v-exciting design does not make the augmented class ready on fresh T3 vehicles.
- LS-aug is ready on 0/20 at both ε 0.1 and ε 0.2 at the end of the budget (Wilson [0, 0.16]). Mean final regret is 0.99 [0.89, 1.09].
- The validation flight picks aug on 7/20 = 0.35 [0.18, 0.57]. The oracle picks aug on 14/20.
- Validation still costs little regret: the selected card's regret minus the oracle's is +0.012 [0.005, 0.021].

**Method.** The plan was committed alone (0fc61de, sha256 e436209a…) before any non-DEV run. DEV seed 1000 was used only for the code check and timing.
- **Data.** Seeds 460–479 on the T3 ROV. The frozen protocol_ls arm with the R1c uv steps ran for a 900-s budget.
  - Water time was 878–907 s, the same range as protocol_ls (878–908 s).
  - Each run executed about 3.1 u·v steps.
  - protocol_ls at 900 s ran on the same seeds as a secondary reference.
- **Fits.**
  - LS (primary) and EE with a widened extra-term prior (secondary, declared in the plan: Y_uv ~ N(0, 100²), N_ur ~ N(0, 10²)).
  - Classes base and aug, the aug terms fitted jointly.
  - Prior-informed constraints: assemble + sanitize. OE was not used.
- **Selectors.**
  - (a) Held-out prediction loss on the primitives after 70 % of the water time.
  - (b) Validation flight: closed-loop LQR in the pool on a fixed set (step + eight × 3 realisations, full length). The score is the mean over tasks of the log of the measured cost.
  - (b2) The STRUCT-SEL primary validation (step only, first 33 %, one realisation).
  - The oracle (lowest true regret) is a reference only. No selector reads the truth.

**Q1, uv design, end of 900 s (n = 20)**

| Arm | Ready at ε 0.1 | Ready at ε 0.2 | Ready at ε 0.2, any 60-s checkpoint | Mean final regret |
|---|---|---|---|---|
| LS base | 0 | 0 | 2/20 | 1.01 [0.92, 1.10] |
| LS aug | 0 | 0 | 4/20 | 0.99 [0.89, 1.09] |
| EE-wide base / aug | 0 | 0 | 2/20 / 0 | 1.13 / 1.13 |

- Paired aug − base: LS −0.019 [−0.044, 0.006], aug better on 14/20; EE-wide −0.001.
- Fitted Y_uv: LS median −44 (range −108…−24), EE-wide median −45 (−100…−25), against CFD −32 ± 11. The coefficient is identified and the widened prior does not pin it, but the class is still not ready.
- The uv design is worse than protocol_ls for every estimator × class. The paired uv − protocol_ls difference is +0.55 to +0.77, all CIs > 0.
- On protocol_ls data (reference), LS-aug is 0.39 [0.32, 0.47] and ready at ε 0.2 on 2/20. This replicates T3-LS on fresh seeds.

**Q2, selection (LS, uv)**

| Selector | Aug picked | Agreement with oracle | Mean regret | Selected − oracle |
|---|---|---|---|---|
| (b) validation flight | 0.35 [0.18, 0.57] | 0.65 | 0.993 | +0.012 [0.005, 0.021] |
| (a) held-out prediction | 0.55 [0.34, 0.74] | 0.35 | 1.012 | +0.032 [0.016, 0.050] |
| (b2) step prefix | 0.65 | 0.75 | 0.990 | +0.010 |
| oracle | 0.70 | — | 0.980 | — |

- Paired (b) − (a): −0.019 [−0.041, −0.0004]; (b) better on 10 seeds, worse on 4.
- (b) beats (a) in all four design × estimator cells.
- On protocol_ls data, (b) agrees with the oracle on 19/20 (LS) and 17/20 (EE-wide), within +0.001 to +0.003 of the oracle's regret.
- Reading: validation flight is the better selector and is close to the oracle, but on uv data it does not reliably pick the augmented class. Either way the choice moves regret by at most about 0.03, because neither class is near ε.

**Diagnostics (all pass):**
- 40/40 cells done, 0 failed (2 jobs were requeued once by the scheduler, then completed).
- All regrets are finite.
- The LS rebuilt from the per-step increments equals the arm's own LS exactly (difference 0.0).
- 0 bad validation episodes.
- Validation water per seed: (b) 226.5 s (3 × (22.3 + 10 + 33.2 + 10)); (b2) 17.4 s. This is on top of the 900-s design budget.

**Deviations:**
1. Both items' plans went into one plan-only commit (0fc61de). That commit is a worker commit, which departs from the README rule; the task asked for it.
2. One local wait loop used `pgrep -f`, against the README rule. It matched its own command line and I stopped it; no runs were affected.
3. The last primitive can finish up to 7 s past the 900-s budget, as in T3-LS.

**Cost:** about $0.10 of the $1.0 cap: 1.09 job-h on hydroid-r1cfin-1 (41 jobs including the canary, `needs.mem_gb` 2). Crane spend went from $45.22 to $45.48 for both waves together, split by job-hours. The waves finished in about 25 min, so the 30-min stall rule never applied.

**Proposed verdict:** valid. R1c is closed as "not ready at matched pool time; validation does not reliably pick aug."

Files are in `/home/lunarz/hydroid/docs/experiments/R1C-FIN/`: analysis_plan.json, plan_freeze.sha256, results.json, provenance.json (vehicle_set_hash aeec925ae41487e4), diagnostics.json, verdict_proposal.json. Code: `/home/lunarz/hydroid/hydroid/design/r1cfin.py` (new).
