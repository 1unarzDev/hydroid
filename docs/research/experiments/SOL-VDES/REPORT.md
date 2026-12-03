# SOL-VDES REPORT (worker "sol-b", 2026-12-02)

**Headline: negative on DEV, so there was no confirmation run.** Choosing primitives by expected reduction of disagreement in predicted closed-loop cost makes LS worse than protocol_ls.

**Method** (`hydroid/est/sol_vdes.py`):
- **Ensemble:** 12 segment-bootstrap LS refits plus 3 structure variants (Coriolis tied to MA; quadratic damping fixed at the prior; unit prior ridge), all box-projected.
- **Disagreement:** Σ_tasks Var log J_m, where J_m is the cost of the current LS controller flown on member m.
- **Score:** the expected variance reduction from a linear-Gaussian ensemble update, using predicted primitive velocity traces (or kr for a bollard pull), divided by the primitive's water time plus the 1-s decision latency.
- It uses neither parameter information nor self-predicted regret.
- **Warm start:** the first 4 protocol_ls primitives. Without them the ensemble has zero disagreement before any motion data.

**DEV** (F1b 800–819, campaign hydroid-solclid-vdesdev-1, 21/21 jobs done). LS on the VDES stream against LS on protocol_ls, at matched water:

| Reference | Final regret, VDES vs protocol_ls | Difference [CI] | P(ready) ε 0.2 | RMST ε 0.2 |
|---|---|---|---|---|
| raw | 0.380 vs 0.211 | +0.170 [+0.087, +0.275] | 0.30 vs 1.00 (−0.70 [−0.90, −0.50]) | 776 s vs 397 s |
| projected | 0.428 vs 0.259 | +0.169 [+0.090, +0.266] | — | — |

At ε 0.1, P(ready) is 0.00 against 0.10.

**Why it fails:**
- The selection locks onto short sway and yaw doublets and combined Y+N / X+N steps. It never runs further surge primitives or bollard pulls.
- The ensemble disagreement *grows* with data: the median goes from 6.5 to 22.7 over a run. The disagreement comes from structure misspecification that more data cannot resolve, and the criterion keeps chasing it.

**Deviations:**
- The warm start was added after the pilot.
- You stopped the local pilot; DEV went straight to the cluster.
- No SOL-VDES plan was pre-registered, because there was no DEV gain.

**Cost:** 1.44 job-hours, included in the SOL-CLID total above.

**Proposed:** verdict negative (valid). Close S2 in its current form.

Files are in `~/hydroid/docs/experiments/SOL-CLID/` and `~/hydroid/docs/experiments/SOL-VDES/` (results.json, provenance.json, diagnostics.json, verdict_proposal.json; SOL-CLID also has the committed analysis_plan.json and plan_freeze.sha256).