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
| REV-WAVES | D0065 | budget 900→3600 s: protocol_ls plateaus (F1b 0.19→0.18, T3 0.46); ceiling ready then drifts 13/14; u·v excitation no readiness; P1 headroom exists only with prior clamps (raw/minimal 1.10) |
| REV-LOCAL | D0066 | drift robust (hysteresis+noise floor); sanitized-M* reference → P1 ε0.1 ≈1.05; MPC-floor gaps = cross-machine float32; OE multi-start unchanged; headroom-vs-ε table; mechanism not run |
| MECH-DRIFT | D0067 | pre-reg INCONCLUSIVE: prediction loss usually got worse at regret peak (not-worse frac 0.43/0.25); protocol_ls drift co-moves with prediction (ρ+0.69); ceiling cards open-loop divergent while control-ready (exploratory misalignment) |
| REPRO2 | D0069 | independent recompute of revision headlines: 23/23 reproduce; sanitized-ref P1 (seeds 0–19) prints 1.04 not 1.05; σ from 6 seeds |
| OE-SS | D0070 | same-sensor OE (Case P velocity): never ready, final regret 1.82 vs LS 0.19, perr 2.67 (worst) → "most faithful / fidelity misaligned" claim RETRACTED |
| T3-LS | D0073 | LS/EE on T3 (no OE): still not ready (best ε0.2 3/20; regret ≥0.44); LS beats OE 20/20 seeds; 2× budget no change; u·v design worse → "not the estimator; model form or data" |
| REAL-LOG | D0076 | real BlueROV2 logs: prediction plateaus with more data (D2 bags); control proxy inconclusive; prediction vs control selectors disagree 3/3 units (opposite on D1); readiness untestable |
| F1B-ADMIT | D0077 | K9b PASSES on fresh F1b (0.949 / 0.421); eight admitted at nominal level (0.0021 [−0.028, 0.032] < ε/3) but not under Bonferroni optional-stopping correction; step admitted |
| R1C-FIN | D0078 | fresh T3, u·v design at matched pool time: aug class 0/20 ready; validation flight picks aug 7/20 (oracle 14/20), beats prediction selector, within +0.012 of oracle |
| T3-FLOOR-CONF | D0078 | fresh T3: identifier+P beats M* on step/LQR −0.262 [−0.370, −0.162] CONFIRMED; step/MPC +5.97 NOT confirmed |
| CTRL-EST | D0079 | control-oriented LS (H_R weighting, prefilter) no gain vs LS plateau; validated selection passes rule by letter but = early-stop effect (matched-checkpoint −0.007 [−0.028, 0.012]); LS regret 0.135 at 620 s → 0.187 at 885 s |
| REFSCORE-ALL | D0080 | all headline sets vs projected M* + mpc_true: plateau robust; ε0.1 headroom/drift reference-dependent; ε0.2 headroom (1.6–2.4) and drift (13/17) robust; mpc_true = recipe gap, unusable for LQR |
| GENX-TRUTH | D0085 | F1b truth from generator geometry for 10 planar cells; 48/50 DEV draws pass physics checks; bit-identical for old callers; F1b cuts top speed 15–28 % (model-form error in every family); 3D-tier gap listed |
| GENX-TASKS | D0086 | capability-scaled generic tasks (speed/turn/eight/station/coupled) + underactuated LQR mode; rule v1 (card capabilities) qualifies cat speed + ROV turn/eight, torpedo none (card > truth → saturation) → rule v2: capabilities from short pool trials |
| GENX-CFD | D0087 | new-shape CFD: none fully pass frozen rule; generator torpedo anchored only post hoc (rerun approved); monohull Y-sign failure (force table only); held-out sphere not anchored; double-body force bug found+fixed |
| SOL-VGR | D0089 | validation-gated retention: no gain at matched water (0.207 vs 0.207; validation water cuts data before 2nd bollard); free-validation selector −0.039 (post hoc); plateau stop never fired |
| MPC-WAVE | D0090 | MPC-objective clairvoyant ceiling infeasible (>7 h/job vs 240-min limit); DEV hint: estimated models far from MPC-ready (regret 4–12, n=1) → MPC-PLATEAU |
| SOL-VGR2 | D0091 | sparse validation-gated retention: SUPPORTED (raw) −0.037 vs LS-latest, P(ready ε0.2) 0.80 vs 0.55, first ε0.1 readiness (0.10); but ≈ fixed post-bollard-card rule on this stream; not sig. vs same-clock under projected M* |
| OE-ABL | D0093 | OE failure not explained by loss horizon, prior weight or delay/lag (each toggled, 12 F1b vehicles): OE 1.91–2.22 vs LS 0.20, never ready; T3 OE 1.23 vs LS 0.50 (20/20 worse) |
| SOL-CLID | D0094 | PROVISIONAL: closed-loop-consistent ID ready ε0.1 40/40 vs 6/40 (F1b), 20/20 vs 0/20 (T3); audit pending |
| SOL-VDES | D0094 | closed-loop-disagreement experiment selection: negative on DEV (+0.17), S2 closed |
| CLID-AUDIT | D0095 | CLID confirmed w/ qualifications: no leakage, reproduces, holds on unflown step references (−0.31/−0.33) but NO gain on eight (+0.005); step-specific |
| CLID-TASK | D0096 | task-matched CLID: no significant eight gain (dev kill); step/step_b gains replicate with nominal lag → CLID claim stays step-only |
| GENX-G0 | D0097 | no family×layout cell qualifies; ROV/torpedo get dynamic range (rule v2) but floor/gap-power fail; mono/multi blocked by M* fit collapse; generator nondeterminism found |
