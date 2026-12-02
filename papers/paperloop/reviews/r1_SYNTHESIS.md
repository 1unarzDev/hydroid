# Round-1 synthesis (v1 → v2), 2026-12-02

Inputs: r1_scientific_writer, r1_technical_editor, r1_domain_researcher, r1_adjacent_reader, numbers/DISCREPANCIES.md.
Old version saved as main_v1.tex. v2: 13 pp (IEEEtran journal), compiles clean except the hero placeholder box.

## Accuracy fixes (all applied)
- Projection P (Eq. proj) now matches `design/model.py::sanitize`: k_r ≥ 0.2 k̄_r; TOTAL diagonal inertia M_ll ≥ 0.5 M_RB
  (added mass ≥ −0.5 M_RB); |damping| ≥ 10 % of prior, prior's sign. Minimal admissibility written explicitly.
  "Fixed before the F1b design runs" (sanitize kr clamp introduced in 87b1fff, 2026-12-01 15:32).
- "Diverges" → "controller cannot use the card: allocation sqrt(|f|/k_r) non-invertible for negative k_r, cost undefined";
  the 10 failing T3 vehicles = the 10 negative-k_r vehicles; R2 raw "regret scored at the cap of 10^3".
- "Controllability" removed everywhere ("whether a controller built from it works").
- Drift: hysteresis rule primary; set-wise counts (0–19 5/10, 200–219 7/8, T3 2/3, pooled 14/21, single 20/21, protocol 5/8);
  R1a 12/13, 1/20 final; "every run lost it" removed; drift-vs-bounds = no evidence, low power (4 crossers).
- STRUCT-SEL ranking exact 12/20 (7 at 0.5, 1 reversed); 894 s = pool (water) time; validation 6 % of it.
- Cat/torpedo prior regret 0–0.34; eight floor margin with upper CI 0.066; C2 0.92; T3 protocol mean 0.46.
- Headroom: censoring-dominated flags (200–219, 500–519); ε 0.2 by vehicle set incl. R1a 1.71 [1.09, 2.74];
  raw-card "headroom" no longer presented as a ratio (practical arms never ready).
- MPC 80/142 % model-form floor dropped (depends on separate MPC tuning); reference choice argued instead.
- R2 reproduction tolerance miss disclosed in App. A and Limitations.
- T3 Kendall: final-regret ranking 0.80–1.00, RMST ranking too censored (CIs reach 0).
- Real logs: masses = surge mass and yaw inertia; D1 anchor assumed (17.5 ± 2.9 kg), D2 published; one OE direction NRMSE > 1;
  unsupported "explains published spread" sentence removed.
- Signed vs clipped (1.43 → 1.45) and clipped fraction (0.15 vs ≤ 0.05) stated in App. B; refscore kept pending (1 seed).

## Structure / prose adopted
- Thesis ("in-class criteria answer about the model; the controller flies the vehicle") at end of intro ¶2; section
  openings echo it; contributions reordered (mechanism, pool boundary, evaluation, instruments).
- "Even with unlimited noise-free data", 0.013 contrast, minimal-admissibility-vs-prior contrast, constrained card beats
  M* (~22 %) in abstract/intro/§VI-A.
- Pseudo-true parameter + omitted-variable equation (Eq. ovb) with intuition; used to explain prediction blindness,
  plateau, drift (stated as untested), and why C2/C2b cannot see the bias.
- CFD/SUBOFF validation moved to the T3 definition (§III-D), with validated-vs-unvalidated case types and "structural gap
  in every hand-built card".
- Instrument validation folded into §IV (core validation, real logs, certificate) — findings start ~1 page earlier.
- Model classes defined side by side (identifier/base, augmented, rich); floor, checkpoint, prior card, vehicle vs
  vehicle type, TTR as first passage, RMST equation and rationale, hysteresis rule named.
- "Clairvoyant ceiling" → "clairvoyant planner" (reference, not optimum); "first passage ⇒ design and stopping are one problem".
- Arms table (Table II); internal experiment IDs removed from prose (kept in % ev comments); C2/C2b/C4/C4b only as tags
  of descriptive names.
- Proposition 1 sharpened: sound vs reachable; both only if J*max/J*min ≤ 1+ε; observed 2.5 vs 1.1; multi-task caveat.
- Scale symmetry written as an equation with the "double mass, damping and thrust" intuition and the bathroom-scale
  analogy for the real logs.
- Discussion: overreaches fixed ("each in-class criterion we tested", "under LQR on the step task ... on both truths";
  "more of the same data does not move it"); new paragraph on evaluation practice. Limitations split (scope/method/evidence).
- Related work sharpened (bias shaping vs variance-only design, objective mismatch as black-box vs physical absorption,
  minimal admissibility as analogue of Wensing). New refs: schrama1992, zang1995, white1982, ljung1999, royston2013rmst,
  peyrl2008 (all standard, verified from memory of the published records).
- US spelling for new text; "pool time" replaces "water".

## Rejected / deferred (with reasons)
- Moving Related Work after results (scientific writer): kept as §II, IEEE/T-RO convention; shortened instead.
- 1-D toy figure (adjacent reader W-1): would be an invented illustration needing new computation; Eq. ovb + prose
  intuition used instead. Candidate for a later figure round if computed from real code.
- Nested-classes diagram (W-2): good idea; deferred to the figure round (could be a panel of Fig. 2).
- Domain researcher's Y_uv ≈ Y_v linearization argument and "1+u0 Y_uv/Y_v" factor: not verified (G2 review flags
  Y_v = Y_uv = −32 as a possible fit artefact) → omitted.
- "Bounds never exclude a true parameter value": unverified → omitted.
- FIM coverage 0.44 of pseudo-true (domain researcher E1): not traced to a source → omitted.
- Full certificate SDP (D8) and OE objective (D2): would add length without changing the argument; prose description
  made precise instead (one-sided, exact via rational SOS).
- Explicit task weights w_j = 1/|T|: unverified → "fixed weights".
- Future experiments (domain researcher G1–G7) not added to the paper; G1 (drift mechanism test) and G2 (constrained
  refit) are worth passing to the study orchestrator.

## Notation decisions figures must follow
- Projection: 𝒫 ("prior-informed projection" / "prior-informed bounds"); Π_i reserved for dimensionless groups (Π_2
  replaces κ). Fig. 2 label "Π: prior bounds" → "𝒫: prior-informed bounds".
- Card ℳ̂ (\hat{\mathcal M}), oracle-data model ℳ* (\mathcal M^\star); M = inertia matrix only.
- "Clairvoyant planner" (not "ceiling"), "tuned protocol" (not protocol_ls), "information-greedy (C2)",
  "readiness-rollout (C2b)", "validation stopping (C4b)"; "vehicles" not "seeds" in labels; "pool time" not "water".
- Tasks indexed j (τ_u is thrust); no Kendall τ symbol in text.
- Controllers that cannot be executed: "failed", not plotted at the 10^3 cap.
