# G4 final independent check of v5

**Recommendation: minor revision.** All six G3 [must] items are addressed, four of them fully. The text-level checks are clean: no "most faithful", no "pending", no unqualified "data quantity", and "every run" survives only in a harmless method sentence (V-I). Three new must-fix problems remain, all in reasoning rather than data. Each can be fixed in the text without new runs.

### Remaining issues

1. **[must] III (l.146) and VI "What helped" (l.701–702).** The paper says that without the prior-informed constraints no estimated ROV card is ever ready on F1b. The REV-WAVES R2 ablation contradicts this: the ceiling is still ready on 0.20 of seeds with raw or minimal cards. Only protocol_ls and C2 are 0/20.
   - l.146: change "without them no estimated ROV card is ever ready on F1b" to "without them protocol\_ls and C2 are never ready on F1b, and the clairvoyant ceiling only on 0.20 of seeds".
   - l.701: change "are necessary for any estimated ROV card to be ready on F1b" to "are necessary for every non-clairvoyant arm to be ready on F1b".

2. **[must] V-E (l.436–437), V-A (l.259–264), Contribution 1.** STRUCT-SEL and the T3 u·v wave (REV-WAVES R1c, which reuses the STRUCT-SEL runner) fit every class with OE (`est.oe.fit_oe`, per the STRUCT-SEL provenance and plan). V-C shows OE is never ready even on F1b, at regret about 1.8–2.0 against 0.19 for LS. The augmented class's noise-free floor is −0.11 (Table II), and the STRUCT-SEL REPORT itself calls readiness "DATA-limited". So the 0/20 results cannot be attributed to model form.
   - Delete ", so the limit is again model form rather than data" at l.437. Replace it with "; these fits use OE, which is never ready even on F1b (Sec. V-C), so this does not separate model form from estimator or data."
   - At l.259, add "(classes fitted by OE, as in Sec. V-E)".

3. **[must] V-A (l.255–257) and Abstract (l.35–36).** The ceiling's "70% ready within 1800 s" carries the "different data can reach a ready one" claim. But 13 of those 14 runs lose readiness, 0/20 are ready at 1800 s, and the ceiling's final regret (0.35) is worse than protocol_ls's (0.19). The paper's own alternative (i) in V-B, selection on the executed noise stream, undercuts it further.
   - Abstract: change "makes 70\% of runs ready within 1800~s" to "reaches readiness at some point on 70\% of runs within 1800~s (none still ready at the end)". Change "from rich data" to "from rich noise-free data".
   - V-A, after l.256, add: "although 13 of these 14 lose it again and its final regret (0.35) exceeds protocol\_ls's (0.19); because the ceiling selects on the noise it will execute (Sec. V-B), the firmer evidence that the class can be ready is the 0.013."

4. **[should] Abstract (l.42–43).** "headline numbers reproduce with independent code" is too broad. REPRO and REPRO2 do not cover 0.013, 0.6%, the AUDIT −0.225, or the 65–75% at ε=0.2. Change to "the design, drift, budget and estimator headline numbers reproduce with independent code". Apply the same restriction to Intro l.88.

5. **[should] V-D (l.345, l.367–368, l.383–385).** "Inadmissible" is the wrong cause for the floor:
   - The 10 finite seeds that set the 7.50 floor are the same 10 already-admissible seeds, so "also have a floor of 7.5" is misleading.
   - Minimal admissibility makes the floor worse (29.6).
   - The fix is the prior bounds, not admissibility.

   Changes:
   - l.368: change "also have a floor of 7.5" to "are exactly the finite seeds behind that 7.5 floor".
   - l.384: change "drives least squares to inadmissible parameters that decide" to "drives least squares to implausible parameters (inadmissible on half the seeds) that decide".
   - Section title: change "Missing structure makes least squares inadmissible" to "Missing structure makes least-squares parameters implausible".

6. **[should] V-B (l.281–288).** Report the arm split from MECH-DRIFT: on the ceiling, 3 of 5 drift runs were not worse, and its ρ is −0.25. That is the arm closest to the original mechanism. Also change "Two alternatives fit the data" to "Two untested alternatives are consistent with the data".

7. **[nit] V-G (l.458).** "a CI above 1 appears only at ε=0.1 on F1b and at ε=0.2–0.3 on T3" is not accurate. F1b 0–19 at ε=0.05 has [1.03, 1.36], and F1b 500–519 at ε=0.2 has [1.09, 2.74]. Either drop "only" or list these two cells.

8. **[nit] Abstract (l.40–41).** "both uncertainty- and validation-based stopping fail, because readiness is relative…" gives the wrong reason for C4. Its failure comes from FIM undercoverage and sandwich blow-up. Change to "…fail; validation-based stopping because readiness is relative to…".

9. **[nit] VI (l.697).** "did not rank the ceiling's ready cards" relies on the exploratory MECH-DRIFT result. Add "(exploratory)".

10. **[nit] V-C (l.336).** OE-SS fits velocity without the IMU acceleration channel. Change "the same Case P velocities" to "the same Case P velocities (without the IMU channel)".

11. **[nit] claims_trace.csv row 3.** The OE 4–7× claim is still tagged "Abstract", but it is no longer in the abstract. Re-tag it as SecV-I.

12. **[nit] V-F l.442 (−0.22) vs V-D l.372 (−0.225).** These are two different runs (REOPEN and AUDIT). Add "(REOPEN run)" after −0.22.

### Spot-check table

| # | Claim | Paper | Source | OK? |
|---|---|---|---|---|
| 1 | Budget plateau | 0.19 [.17,.20] / 0.19 / 0.18 [.17,.20]; −0.003 [−.010,.004] | REV-WAVES R1a; REPRO2 #1 | OK |
| 2 | ε=0.2 still ready at end | 65–75% (0.75/0.70/0.65) | REV-WAVES | OK |
| 3 | φ* rich-data regret | 0.013 | Q2-F1B l.20 | OK (it is noise-free, unlimited data; see issue 3) |
| 4 | Ceiling ready by 1800 s | 0.70 [0.48, 0.85]; 13/14 lost | REV-WAVES; REPRO2 | OK, but the context is omitted (issue 3) |
| 5 | Pooled drift | 14/21, 5/8; 17/21, 7/8; 5/29 | REV-LOCAL table | OK |
| 6 | ε=0.2 drift | 19/39; 0/37 | REV-LOCAL | OK |
| 7 | MECH-DRIFT | 0.43 [.16,.75] n=7; 0.25 [.07,.59] n=8; ρ 0.28 [.13,.52]; +0.69; 454/630 | MECH-DRIFT; REPRO2 #5 | OK (ceiling ρ −0.25 omitted) |
| 8 | MECH-DRIFT rerun | within 1% on 40 runs | max 0.82% relative | OK |
| 9 | OE-SS | 1.82 [1.72,1.94]; perr 2.67 [2.59,2.76]; 0/20 lowest; 0.09% deviation | OE-SS REPORT | OK |
| 10 | CORE-TTR | 750 [670,830], 0.45; 793 [703,866], 0.30; 0.95 [.85,1.05]; 21%; OE 1.97, perr 2.28/1.21/1.07 | CORE-TTR; OE-SS | OK |
| 11 | REPRO2 | 23 items | n_items 23, n_match 23 | OK |
| 12 | Noise floor σ | 0.023, 6 seeds | REPRO2 (6 seeds; REV-LOCAL says 7) | OK (corrected) |
| 13 | Clamp ablation | 83%, 59%; 238 / 10³; 0/20 | REV-WAVES R2 | OK, but the "no estimated card" claim is **wrong** (ceiling 0.20; issue 1) |
| 14 | Drift vs clamps | 0.75 vs 0.50, 0.3 threshold | REV-WAVES R2 | OK |
| 15 | Prior-clamp reproduction | 8/20 bit-exact, within 0.8% | REV-WAVES | OK |
| 16 | T3 u·v | Y_uv −18/−25; 0/20, 0/19; −0.002 [−.043,.049]; +0.01 | REV-WAVES R1c | OK (numbers); interpretation confounded by OE (issue 2) |
| 17 | T3 protocol_ls budget | 0.46 at all budgets | REV-WAVES R1b | OK |
| 18 | Headroom 500–519 | 1.87 [1.45,2.68]; 1.71 [1.09,2.74] | REV-WAVES | OK |
| 19 | Signed vs clipped | 1.43/1.45; 0.94/0.88; 0.15 vs ≤0.10 | REV-LOCAL | OK |
| 20 | T3 floors | 7.50 [2.13,12.87]; −0.225 [−.32,−.14]; 26.0; 29.6 | P3-T3 AUDIT/REOPEN | OK |
| 21 | STRUCT-SEL | 1.297→1.140; −0.157 [−.279,−.059]; 15/20; 52.2 s; 345.6 s; −0.036, 18/20; 311 s; 26 fits | STRUCT-SEL | OK |
| 22 | P3-T3 exploratory | τ_b 0.80 / 1.00; 789 [675,900]; 3/20, 7/20; 1.70/0.46; 0.85/0.78; 2.91 | P3-T3 | OK |
| 23 | C4b | 0.84 vs 1.7–4.2; −0.016 / −0.21; 15/20, 16/20; means | C4B | OK |
| 24 | Q1-F1B | 0.0329 [−0.000, 0.066]; 80% [66,94]; 142% [96,188] | Q1-F1B | OK |
| 25 | SUBOFF / CFD | −4.5%, −10.7%, +3.2%; 12×; 5.8–6.4×; 30% | CFD-LEAN | OK |
| 26 | OE vs EE table | 0.35/0.41/0.54 vs 0.064/0.13/0.11, etc. | EST-OE | OK |

### G3 [must] items

| Item | Resolved? | Note |
|---|---|---|
| 1. Case P sensing | Yes | Stated in the abstract (l.32), III "Sensing", V-C and the Limitations; the DVL-free scope is limited to the core. |
| 2. "Fed the same data" / OE fidelity | Yes | perr values reported, the OE-SS same-sensor rerun added, "most faithful" removed, and "worse on both fidelity and control" stated. Small nit: OE-SS used no IMU channel (issue 10). |
| 3. Thesis vs φ*=0.013 and ceiling; scope of the u·v null | Mostly | Reframed to "which data"; 0.013 and the ceiling are cited; the u·v null is limited to T3 and one design. New problems: the ceiling evidence is overstated (issue 3) and the T3 null is confounded by OE (issue 2). |
| 4. Reproduction claim | Partly | REPRO2 now covers the revision headlines and V-K scopes it correctly (OE-SS excluded). The abstract and Intro still overreach (issue 4). |
| 5. AUDIT post hoc | Yes | Post-hoc item (iv), Table II caption, "(post hoc on this truth)" in the abstract; the F1b ablation is marked pre-registered. |
| 6. Drift alternatives; not thesis evidence | Yes | V-B opens with "not evidence for the thesis"; MECH-DRIFT inconclusive; the two alternatives given; Contribution 3, abstract and conclusion are separated and say ε=0.1. The arm split is still missing (issue 6). |

The manuscript is `~/hydroid/papers/framework_v3/main.tex`. The most important sources behind the new issues are in `~/hydroid/docs/experiments/`: the REV-WAVES REPORT (R2: ceiling 0.20 ready without clamps), `STRUCT-SEL/analysis_plan_structsel.json` (OE fitting), and the STRUCT-SEL REPORT (line 6, "DATA-limited").