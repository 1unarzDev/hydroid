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

## Addendum 2026-12-02 15:40: generalization expansion (owner: "goal of the system was generalizability")
Package C (one extra family, $4) is replaced by **GEN-X**, a population study over the procedural generator's families,
hull shapes and thrust layouts (`hydroid/gen/grammar.py`):
- Core families: rov (5 layouts), torpedo (incl. hover actuation), mono (boat/ASV), multi (catamaran, eqN/vM layouts).
- Held-out families, used only for confirmation: sphere, glider, workclass.

The earlier blocker: on F1b the cat and torpedo had no qualifying task (prior near-ready, no dynamic range). G0 must
first find tasks with dynamic range for each family. Its rules are frozen on the core families and then applied unchanged
to the held-out families.

| Stage | Work | Cap |
|---|---|---|
| G0 | Task/qualification gate per family × layout (≈ 7 fam × 3–5 layouts × 5 draws): floor, φ*, no-model gap | $2.5 |
| G1 | Core replication on qualified cells, 20 draws each: protocol_ls LS/EE plateau 900/1800/3600 s, φ* rich-data, clamp ablation | $4.0 |
| G2 | Control-validated vs prediction structure selection per family (LS fits) | $2.0 |
| G3 | Drift per family: ceiling + independent-noise ceiling, subset of cells (supersedes D for non-ROV) | $2.0 |
| G4 | CFD anchors for 2 new shapes (monohull double-body, workclass/sphere) on the SUBOFF-validated pipeline | $6.0 |
| G5 | Held-out-family confirmation (pre-registered predictions from G1–G3) | $1.5 |
| — | Contingency ~20 % | $3.5 |
| | **Total GEN-X** | **≈ $21.5** |

**Funding:**
- The remaining envelope after A, E, D and T3-LS is about $11; C's $4 is already counted in that figure.
- GEN-X needs about **+$15–20**, which would make the envelope $75–80.
- Wall time is about 2–3 days with parallel waves.
- G0 starts now inside C's approved $4, because it is useful whatever the funding decision.
