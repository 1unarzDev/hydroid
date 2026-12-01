# agents.md: worker roster and outcomes (orchestrator-maintained)
| Iter | Worker | Owns | Deliverable | Outcome |
|---|---|---|---|---|
| 1 | harness | hydroid/{planar,fit,tasks,control}.py, tests/, experiments/{INFRA-F1-3DOF,MVE-Q0,DIAG-0}/ | tested F1-3DOF; Q0 benchmark gate; DIAG-0 controls | running |
| 1 | theory-c1 | hydroid/theory/, experiments/MVE-Q3/ | moment-SDP capacity bound, dominance test, Π-rule comparison | running |
| 1 | lit-close | knowledge/lit/LIT_E_close.md | R7 novelty, threats, datasets | done: C1 novel as combination; threats IMBUE/COPEx, decision-oriented stopping; D1–D3 BlueROV2 datasets (D0017) |
| 1 | hydrogen | hydroid/gen/ | HydroGen v0 | done: infra valid, P2 failed (D0018) → iter 2 GEN-V0b running |
| 1 | t4-data | hydroid/data/ | D1+D2 loaders, quality, sanity fit | done (D0018) → iter 2 EST-QUAL (hydroid/est/) running |
