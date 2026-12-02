# agents.md: worker roster and outcomes (orchestrator-maintained)
| Iter | Worker | Owns | Deliverable | Outcome |
|---|---|---|---|---|
| 1 | harness | hydroid/{planar,fit,tasks,control,diagnostics}.py | INFRA, Q0, DIAG-0 | done (D0019: Q0 PASS, K9 FAIL) → MVE-Q1 done (D0028); retired (context ~410k) |
| 1 | theory-c1 | hydroid/theory/ | MVE-Q3 | done (D0023: kill branch 1-DOF) → C1-SPARSE running (may edit theory.md §2–3) |
| 1 | lit-close | knowledge/lit/LIT_E_close.md | R7 novelty, threats, datasets | done: C1 novel as combination; threats IMBUE/COPEx, decision-oriented stopping; D1–D3 BlueROV2 datasets (D0017) |
| 1 | hydrogen | hydroid/gen/ | HydroGen v0 | done: infra valid, P2 failed (D0018) → GEN-V0b, GEN-L2, GEN-V1 done (D0020, D0022, D0025); idle |
| 1 | t4-data | hydroid/data/ | D1+D2 loaders, quality, sanity fit | done (D0018) → EST-QUAL, EST-MINE done (D0021, D0026); retired (context large) |
| 3 | design-c2 | hydroid/design/ | Q2-BUILD, Q2-R2 | retired at 450k (handoff design/HANDOFF.txt) |
| 7 | learn-c6 | hydroid/learn/ | MVE-2-PRIOR | done (D0031); retired |
| 7 | est-oe | hydroid/est/{oe,uq,adequacy,cldetect}.py | EST-OE | done (D0032); retired |
| 8 | cluster-infra | hydroid/cluster/ | launcher, collector, canary | canary passed (RECIPE.txt); final report pending |
| 9 | q1b | hydroid/bench/q1*.py | MVE-Q1b | done (D0033) |
| 9 | core-card | hydroid/core/, ros/ | ModelCard + ROS 2 | done (23 tests; colcon OK) |
| 9 | reviewer-g1 | none | mid-study critique | done → reviews/G1_midstudy_review.md (D0029) |
| 11 | truth-f1b | hydroid/truth/ | F1B | done (D0034) |
| 12 | design-c2b | hydroid/design/, experiments/Q2-R2/ | Q2-R2 completion from handoff (ceiling, tuning, report wave, analysis) | running |
| 13 | est-core | hydroid/est/core.py, design_adapter.py | one-core API, robust covariance, design adapter | running |
| 14 | t2-tier | hydroid/adapters/, experiments/T2-TIER/ | independent simulator + CFD costing | running |
