# G0 replies (orchestrator, 2026-12-01)

Every review item gets one of: **fixed** (where), **deferred** (to which gate) or **rebutted** (why). Items marked
[verify] in the review are cited only after the LIT-CLOSE check.

| R | Sev | Reply |
|---|---|---|
| R1 | BLOCKER | **Fixed** (theory §2): finite-horizon relaxation with initial and terminal measures; outer supports only (the rule is written into the code); robust maximum over Θ₀; disturbance options (i) and (ii); full-state equation-error information with a noise floor, plus a garbling lemma to prove; no sensitivity SDPs; dominance unit test (sim_architecture §3 invariants). |
| R2 | BLOCKER | **Fixed** (goal §2, theory §1, §2, §4, §6): in-envelope vs extrapolation tasks; envelope certificate separate from information certificate; bias term ½bᵀH_R b in design and stopping; bias allowance labelled not anytime-valid. |
| R3 | MAJOR | **Fixed** (theory §3): scale ambiguity and ratio parameterisation with scale anchors; transients condition; false separability claim removed; Case I recast as a practical q_b result; safety uses estimated pose. Symbolic check before any statement. |
| R4 | MINOR | **Fixed** (theory §2): Π₁ = L/ℓ_D, groups Π₂–Π₅ added; 1-DOF collapse marked as not a finding. |
| R5 | MAJOR | **Fixed** (theory §6): anytime-valid self-normalised ellipsoids mapped through H_R; bias allowance labelled; stratified false-sufficient rates. |
| R6 | MAJOR | **Fixed** (theory §6, goal S3): reference = bound at the true θ, or an oracle design with 10× T_max, written in advance; verdict type always reported. |
| R7 | MAJOR | **Fixed in framing** (theory §2 prior art; novelty restated as finite-T certified bound + robust + infeasibility certificate + scaling law). The citations are checked in LIT-CLOSE before G1. |
| R8 | MAJOR | **Fixed** (theory §4): safe-MPC prior art acknowledged; C2 narrowed to braking whose dynamics are the unknowns plus a probe-braking-first structural result. C3 is claimed only for qualification, identifiable reparameterisation under scale ambiguity, and log completion. |
| R9 | MAJOR | **Fixed** (H7 is now the mechanistic C1-deficit link; generic learned-vs-per-vehicle demoted to control K7). |
| R10 | BLOCKER | **Fixed** (goal §6, sim_architecture §3): independent prior and truth chains; T3 test-only anchors (≥ 30 % unusual/held-out families); perturbation magnitude anchored to the published spread and swept; RQ5 decided only on T2/T3-holdout/T4-coef. |
| R11 | MAJOR | **Fixed**: PythonVehicleSimulator relabelled T0-ext; Stonefish is T2 (adapter early); CFD force fields are T3; P3 redefined. |
| R12 | MAJOR | **Fixed**: T4-coef set of ≥ 20 published coefficient sets; ≥ 30 held-out CFD vehicles (costed raise to request after the pilot); permutation tests over families. |
| R13 | BLOCKER | **Fixed** (goal §2, P4/MVE-0 first): dynamic-range check before freezing 𝒯, weights and ε; same H_R for all baselines (D-opt and H_R versions); verdicts scored separately and never shorten TTR; regret against the oracle-data model, clipped, clipped mass reported; calibration population-level. |
| R14 | MAJOR | **Fixed** (sim_architecture §3): different mechanism for wall effects; generic identifier basis; safety reads the estimated pose; wall sonar option. DEV double use: HPO budget logged, and confirmation on fresh vehicles and independent tiers. |
| R15 | MAJOR | **Fixed**: simulated driver model; mission-profile logs fitted to public BlueROV2 logs; H4 as a richness curve against a non-strawman comparator; H15 added. |
| R16 | MAJOR | **Fixed** (hypotheses): P0 is sanity; H2 restated (multi-DOF, k groups); H1 band and Π-rule comparator; H5 tests attribution; H6 per-family budget comparator, killed on UNSEEN/T2/T4; H8 second margin; H9 literature effect sizes; H10 targeting comparator. |
| R17 | MAJOR | **Fixed**: H11 (CFD value), H12 (control-architecture/allocation/steerable), H13 (sensor responsibilities), H14 (symbolic for control), H16 (scalability). Steerable cell in UNUSUAL. |
| R18 | MAJOR | **Fixed** (experiment_design §3): Karras, practitioner protocol, correctly specified EIG, no-model arm, Sheltraw-style; reproduction check before use. |
| R19 | MAJOR | **Fixed**: decision latency and resets charged as water time; equal, logged HPO budgets. |
| R20 | MAJOR | **Fixed**: RQ5 decided on independent tiers with anchored unusual geometries; equal training compute; audits applied to our learned parts too. |
| R21 | MAJOR | **Fixed** (sim_architecture §3 CFD gate): SUBOFF GCI, BlueROV2 check, transition sensitivity; damping claimed as a plausible distribution; C1–C4 independent of CFD. |
| R22 | MAJOR | **Fixed**: QA gates, on-demand or checkpointed runs, cost measured per run and per set including failures, costed request before the campaign. |
| R23 | MINOR | **Fixed**: advance ratio, reverse asymmetry, thruster–thruster wake added to T1, with different functional forms in the candidate library. |
| R24 | MAJOR | **Fixed as sequencing** (plan §4, §5): MVE-0 → MVE-1r → MVE-4c → LIT-CLOSE before infrastructure. The first paper is C1 + C2 + C4 in 3/4-DOF. **Rebutted in part:** nothing is cut from the study's goal. The owner rules that scope is never shrunk for time or compute, so C3/C5/C6/C7/C8 are sequenced into later papers, not dropped. |
| R25 | MAJOR | **Fixed**: per-decision cost measured in MVE-1r; evaluation ≈ 3×10⁴ core-h acknowledged; costed raise (~$100–150 total) to be requested after pilots. |
| R26 | MINOR | **Fixed**: T_max per arena class plus sensitivity; KM medians. |
| R27 | MAJOR | **Fixed**: each dropped brief item now maps to H11–H16, the driver model or the tier changes. |

**Status:** all four BLOCKERs have written fixes → G0 is **ready-with-fixes**. Before G1, LIT-CLOSE must verify the
[verify] citations and the garbling lemma.

**Owner override (2026-12-01, D0015):** the R24 sequencing is reversed. All contributions proceed in parallel, and the MVE gates only large campaigns. R8's narrowing of C2 to braking safety is replaced by vehicle-informed adaptive characterization (theory §4). Spatial limits are a robust constraint, not a research question.
