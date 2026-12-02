# experiments/INDEX.md: completed experiments (one line each; details in <ID>/REPORT.md + verdict.json)
| ID | Decision | One-line result |
|---|---|---|
| LIT-CLOSE | D0017 | C1 novel as certificate combination; C4 narrowed; threats IMBUE/COPEx, Palanques-Tost 2026; T4 datasets D1/D2 |
| T4-DATA | D0018 | D1+D2 BlueROV2 loaded; 8 qualification requirements measured |
| GEN-V0/V0b/L2/V1 | D0018/20/22/25 | generator infra valid; P2 not met on independent measured vehicles; DEV300; UNSEEN families; TEST/UNSEEN seeds reserved |
| INFRA-F1-3DOF, MVE-Q0, DIAG-0 | D0019 | harness fixed (7 bugs); Q0 benchmark PASS; iid K9 fails |
| EST-QUAL | D0021 | qualification 2–4× lower error; scale-free target; installed thrust ≈ 0.5 bench |
| MVE-Q3 | D0023 | bound valid; 1-DOF predictive kill branch → certificate + Π predictor |
| Q2-BUILD | D0024 | design infra; C2 pilot not better |
| EST-MINE | D0026 | qualification −30–40 %; mining = efficiency; autopilot logs insufficient; Hausman gate shelved |
| MVE-Q1 / MVE-Q1b | D0028 / D0033 | ε 0.10; suite cat{station,step,eight}, torpedo{speed}; ROV out (MPC on prior ready); P2b FAIL |
| MVE-2-PRIOR | D0031 | learned prior helps in-family, hurts out-of-family; H7 killed; Pcal strong baseline |
| EST-OE | D0032 | OE no-DVL 4–7× better than same-sensor EE (sim); modest on real; CL detector 0.87–0.95 |
| F1B | D0034 | out-of-class truth accepted; iid K9 protocol-limited; K9b post hoc |
| CORE-CARD | — | ModelCard + exports + ROS 2 (jazzy container build) |
| EST-CORE | D0037 | one core (design adapter exact); block-sandwich; rov OE local optimum → multi-start |
| T2-TIER | D0038 | Stonefish adapter; P3 FAIL (reported); CFD lean plan $9.7 |
| C1-SPARSE | D0040 | 1-DOF certified (exact SOS) + lag-aware; 3-DOF arena-blind; H1b not supported |
| Q2-R2 | D0041 | C2 negative on F1 (multisine wins ROV TTR); P1 not met (ceiling caveat); cat/torpedo floor-limited on GEN truth |
