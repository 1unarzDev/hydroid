# Response to G2 review (paper v3, worker paper-v3)

I've built `papers/framework_v3`: 10 pages in IEEEtran, no errors and no overfull boxes. I compiled with tectonic because latexmk and pdflatex are not installed on this machine; the fonts are the same as in v2. The only things left over are a few underfull warnings, one in the related-work text and the rest in the bibliography.

**Thesis in v3.** The title is now "…Limits Control-Ready Characterization of a Marine ROV: an Out-of-Class Simulation Study". Results now lead with the positive findings, in this order: more data do not help, readiness is temporary, the most faithful estimator is never ready, missing structure, structure selection, T3. Headroom, stopping, the estimation core, the certificate and the audits follow.

## Response to review

| Review item | Change | Section |
|---|---|---|
| 1. "Not data quantity" over-reaches | Thesis scoped to the ROV on simulated F1b/T3 truth. New section with the pre-registered budget extension: protocol_ls regret 0.19 → 0.19 → 0.18 from 900 to 3600 s, 0/20 ready at the end, T3 flat at 0.46. Early data gain (2.53 → 0.20) stated openly. u·v-exciting data move Y_uv toward CFD (−18/−25 vs −32) with 0 ready. The STRUCT-SEL "data-limited" wording is replaced by "model form". | Title, Abstract, Intro, V-A, V-E |
| 2. Selective reporting (drift; ε choice) | "Every run lost it" removed. Pooled hysteresis counts: ceiling 14/21, protocol_ls 5/8; only 5 of 29 still ready at 900 s; 13/14 at 1800 s. The drift figure caption says seeds 200–219 are the strongest set. New headroom-vs-ε table covers all tiers. | V-B, Fig. 2, Table (headroom) |
| 3. OE headline is in-class | Removed from the abstract. Section and table labelled "in-class". Torpedo gain 1.2–2.4× given. Multi-start re-check unchanged (0.0639 → 0.0640). OE never control-ready (CORE-TTR). | III, V-C, V-I |
| 4. Constraints rely on prior clamps | Renamed "prior-informed constraints" and set against minimal admissibility (T3 floor 29.6). F1b ablation: clamps bind on 83% of checkpoints; without them 0/20 ready and P1 = 1.10. Drift does not depend on the clamps. | III, V-D, V-F, Limitations |
| 5. Inconsistent regret reference; clipped vs signed | Signed vs clipped regret defined, with ratios. Clipped fractions given (0.15 vs ≤ 0.10). Sanitized-M* column added (P1 1.05). The old "offset leaves comparisons unchanged" sentence is retired. | III, V-G, Tables (design, headroom) |
| 6. Drift statistic and untested mechanism | Hysteresis and noise-floor (σ = 0.023) definitions added. Mechanism stated as an interpretation with `\pending{MECH-DRIFT}`. | III, V-B, VI |
| 7. Undisclosed post-hoc choices | Disclosure list: H_R rescale, 20-s block length (0.845 vs 0.796), K9b with K9 reported as failing, analyses added in revision, ceiling budget 1800 s. Also stated inline. | IV-C, V-I, V-K |
| 8. STRUCT-SEL "exact" ranking | Now "exact on 11/20, 0.5 on eight, −0.5 on one". Gain comes from the 8 disagreeing seeds. | V-E |
| 9. Unexplained discrepancies | One sentence each: cross-machine float32 MPC (seed 419 explains +2.83 of the eight-task gap); untuned vs tuned denominators (about 20×). | V-A, Table (structure) caption |
| 10. Certificate omissions | H1b not supported, Π rule predicts better, labels come from our own optimiser, ROV CFD is the lowest-confidence case. | Limitations |
| 11. Generalisation overreach | "Every failure has the same cause" removed. Single family, arena and controller stated. | VI, Limitations |
| Missing analyses (1)–(5) | Done: budget extension, drift robustness, sanitization ablation, reference sensitivity, CORE-TTR. Mechanism is pending. | V-A–V-D, V-G |
| Missing (6), (7), (9): generality, baselines, real trial | Listed as future work, with citations for Karras, Panetsos, LMI-consistent and DAD. | Limitations |
| Presentation | Abstract shortened to about 10 numbers; four merged contributions; KM figure added; signed regret defined; OE wall-clock given (114 s per update). Space, energy and risk are noted as not reported. Template unchanged (IEEEtran). | Abstract, Intro, Fig. 1, VI |
| P1 headroom | Demoted to a qualified result: 1.43 / 1.33 / 1.87 against raw M*, 1.05 against sanitized M*, 1.10 without clamps, plus the ε table. | V-G |
| C3 re-scope | The core does not shorten time to readiness; its value is calibration, qualification and multi-source handling. | V-C |

## Files and checks

- **KM figure:** `figs/make_fig_km.py` plots from the Q2-F1B and c2b `results_regret.csv` files. It writes `fig_km.pdf` and `fig_km_summary.json`. The fractions ready by 900 s match the stored values (0.50 / 0.20 / 0.05 / 0, and 8/20 and 4/20 on the fresh seeds).
- **Trace:** `claims_trace.csv` now has 129 rows: 36 new, 14 updated, 4 retired. New columns are `key` (JSON path or report location) and `v3` (status).
- **Checker:** I added `check_trace.py`, because none existed. It confirms every source file exists and every cited evidence ID has a trace row; it passes.

**Page count:** 10. The references end partway down page 10.

**`\pending` slots:** `MECH-DRIFT`, twice (V-B and Discussion).

**Untraced claims:** none. Five rows point to a REPORT line rather than a JSON key, because the value is not in the JSON:
- the OE multi-start result;
- the CORE-TTR seed-601 diagnosis;
- C2b's final regret of about 1.2;
- the K9/K9b coverage values;
- the 1800-s ceiling budget.

The torpedo 1.2–2.4× figure is derived from the OE table.

All files are in `/home/lunarz/hydroid/papers/framework_v3/`: `main.tex`, `main.pdf`, `claims_trace.csv`, `check_trace.py`, `fig_km.pdf`, `figs/make_fig_km.py`. Nothing outside that directory was edited.