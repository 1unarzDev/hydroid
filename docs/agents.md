# agents.md: worker roster and outcomes (orchestrator-maintained)
| Iter | Worker | Owns | Deliverable | Outcome |
|---|---|---|---|---|
| 1 | harness | hydroid/{planar,fit,tasks,control,diagnostics}.py | INFRA, Q0, DIAG-0 | done (D0019: Q0 PASS, K9 FAIL) → MVE-Q1 done (D0028); retired (context ~410k) |
| 1 | theory-c1 | hydroid/theory/ | MVE-Q3, C1-SPARSE | done (D0023, D0040); retired |
| 1 | lit-close | knowledge/lit/LIT_E_close.md | R7 novelty, threats, datasets | done: C1 novel as combination; threats IMBUE/COPEx, decision-oriented stopping; D1–D3 BlueROV2 datasets (D0017) |
| 1 | hydrogen | hydroid/gen/ | HydroGen v0 | done: infra valid, P2 failed (D0018) → GEN-V0b, GEN-L2, GEN-V1 done (D0020, D0022, D0025); idle |
| 1 | t4-data | hydroid/data/ | D1+D2 loaders, quality, sanity fit | done (D0018) → EST-QUAL, EST-MINE done (D0021, D0026); retired (context large) |
| 3 | design-c2 | hydroid/design/ | Q2-BUILD, Q2-R2 | retired at 450k (handoff design/HANDOFF.txt) |
| 7 | learn-c6 | hydroid/learn/ | MVE-2-PRIOR | done (D0031); retired |
| 7 | est-oe | hydroid/est/{oe,uq,adequacy,cldetect}.py | EST-OE | done (D0032); retired |
| 8 | cluster-infra | hydroid/cluster/ | launcher, collector, canary | canary passed (RECIPE.txt); final report pending |
| 9 | q1b | hydroid/bench/q1*.py | MVE-Q1b, Q1-F1B | done (D0033, D0045); retired |
| 9 | core-card | hydroid/core/, ros/ | ModelCard + ROS 2 | done (23 tests; colcon OK) |
| 9 | reviewer-g1 | none | mid-study critique | done → reviews/G1_midstudy_review.md (D0029) |
| 11 | truth-f1b | hydroid/truth/ | F1B | done (D0034) |
| 12 | design-c2b | hydroid/design/ | Q2-R2 | done (D0041); F1b wave staged |
| 13 | est-core | hydroid/est/core.py | EST-CORE | done (D0037); cov-3 cancelled; retired |
| 14 | t2-tier | hydroid/adapters/ | T2-TIER | done (D0038) |
| 17 | c4-stop | hydroid/stop/ | C4-STOP | done (D0050); retired |
| 19 | cfd | hydroid/cfd/ | CFD-LEAN | done (D0048) |
| 21 | paper-a | papers/framework_v0/ | paper skeleton | done (D0044) |
| 26 | q2-f1b | design runners | Q2-F1B, C2B | done (D0047, D0049); retired |
| 27 | q1f1b-audit | — | audit never-run cells | done: no impact, $0 |
| 30 | c4b | hydroid/stop/validate.py | C4B | done (D0054) |
| 30 | p3-t3 | t3_rov, p3t3.py | P3-T3, STRUCT-T3, reopen, exploratory | done (D0052–D0062); retired |
| 32 | paper-v1 | papers/framework_v1/ | reframe draft | done (D0055) |
| 33 | struct-sel | structsel.py | STRUCT-SEL + audit | done (D0057) |
| 35 | audit-cards | — | integrity audit | done (D0058) |
| 36 | repro | — | independent reproduction | done (D0060) |
| 37 | paper-v2 | papers/framework_v2/ | consolidated draft | done (9 pp, 93 traced claims) |
| 38 | reviewer-final | none | final review | done → reviews/G2_final_review_v2.md (D0063) |
| 39 | rev-waves | experiments/REV-WAVES/ | R1 budget extension + R2 sanitization ablation (cap $2) | running |
| 39 | rev-local | experiments/REV-LOCAL/ | R3 drift robustness, mechanism, reference sensitivity, discrepancies (local) | running |
| 39 | core-ttr | experiments/CORE-TTR/ | R4 C3 effect on TTR (cap $1.5) | running |
