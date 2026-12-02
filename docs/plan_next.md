# plan_next.md: costed continuation plan (written 2026-12-02 after D0071)

Cost basis is measured hydroid cluster rates on crane:
- CORE-TTR: $0.75.
- OE-SS: $0.76 for 40 OE-heavy jobs.
- MECH-DRIFT: $0.31 for 40 reruns.
- REV-WAVES: about 71 job-h, $0.7–1.8, including 1800-s ceiling jobs at about 37 min each.

Every wave follows plan.md §6: pre-registered plan committed first, DEV pilot, canary, hard cap, cancel after 30 min with no completions.

| # | Work package | Question it answers | Gap it closes | Cost cap | Wall time |
|---|---|---|---|---|---|
| E | Real-log check on the published BlueROV2 logs D1/D2 (offline) | Do the plateau and control-validated selection results show up on real data? | Sim-only evidence | $0.3 (mostly local) | ~3 h |
| B | Non-OE fits on T3 (LS/EE + prior constraints; base, augmented and u·v designs; 1800 s) | Is "no tested design reached readiness on T3" model form or estimator? | G4 #2 confound | $1.5 | ~4 h |
| A | Control-oriented estimator baseline (H_R-weighted LS, prefiltered LS, fit by in-pool validated cost) on F1b seeds 600–619 + T3 | Does fitting for control beat more data, and close the plateau? | Missing baseline (G3 #11) | $1.5 | ~5 h |
| D | Drift follow-up: ceiling that selects on an independent noise stream, + MECH-DRIFT on seeds 200–219 | Is the drift the clairvoyant-selection artefact? Tighter mechanism CI | Alternative (i), inconclusive mechanism | $1.8 | ~4 h |
| C | Second vehicle family (torpedo AUV depth/heading on F1b + REMUS T3 anchor): Q1 qualification, then a Q2-style wave | Does "which data, not how much" generalise beyond one ROV? | Single-family limitation | $4.0 (Q1 $1.0 gate, then Q2 $3.0) | ~1 day |
| — | Paper v7 + independent review round | Fold in A–E | — | $0 compute | ~3 h |
| — | Contingency (~20 %) | reruns, stalls | — | $1.9 | — |

**Total: about $11, which fits the remaining ~$15 of the current $60 envelope.** No extra budget is needed unless C's qualification gate passes and a larger generality campaign is wanted. That larger campaign (3 families × 2 tiers) would be about $8–10 more.

**Order** (value per dollar, and dependencies):
1. **E, B and A in parallel.** They are cheap and answer reviewer-flagged gaps.
2. **D.**
3. **C:** go/no-go after its $1.0 Q1 gate. If no qualifying task exists, it ends there and becomes a reported limitation.

**Owner decisions (not compute):**
- **Real-vehicle trial.** The study is sim + published data only, by owner rule. A pool trial would need hardware, pool time and a rule change.
- **Venue and authorship (G4).**
