# GENX-CFD report (worker genx-cfd, 2026-12-02)

**Headline.** No shape passed the pre-registered acceptance criteria in full. All three meshed cleanly and ran (`checkMesh` OK on every mesh). The generator torpedo qualifies with "lower" confidence, but only under deviation D4, a rule change made after the runs. The monohull fails the sign check in every variant. The held-out sphere fails the convergence and fit criteria. The plan was frozen and committed alone before the runs (`92e2bc8`, sha256 `e5067635…`). Cost was about $3.9 against the $6.00 cap.

**Critical side finding (detail in `bugscope.json`).** `hydroid/cfd/post.forces` doubled the forces for every half-domain case. That is correct for SUBOFF and REMUS, which are symmetric about z=0. It is wrong for a double-body hull: there the domain z≥0 is the wetted hull itself.
- **Only the CFD-LEAN catamaran is affected,** and its forces and anchors are exactly 2x too large. Corrected = stored × 0.5:

  | Row | Term | Stored | Corrected |
  |---|---|---|---|
  | X | u | −0.33 | −0.16 |
  | X | u\|u\| | −3.26 | −1.63 |
  | Y | v\|v\| | −139 | −69.6 |
  | Y | uv | −180 | −89.8 |
  | Y | ur | 40.6 | 20.3 |
  | N | r\|r\| | −30.9 | −15.4 |
  | N | ur | −29.2 | −14.6 |
  | N | uv | −40.0 | −20.0 |

- **Evidence:** the stored cat surge force is 2.0–2.2x ITTC-57 friction; corrected it is 1.0–1.1x, a plausible form factor.
- **Not affected:** the SUBOFF validation numbers (−4.5 %, −10.7 %, +3.2 %), REMUS, BlueROV2, and therefore `hydroid/truth/t3_rov_anchors.json` and every T3-ROV result.
- **Fix:** applied in the working tree (`case.py` writes a `double_body` flag; `post.py` then uses a factor of 1). The monohull runs here used the fixed code. I did not edit any stored anchors or anything under `hydroid/truth`.

**Shapes.** Each is the first eligible seed under the pre-registered rule.
- **Monohull `mono_11002`:** L 0.928 m, double-body. Medium mesh 130k cells, fine 322k.
- **Torpedo `torpedo_11001`:** L 4.75 m, L/D 11.2, cruciform fins. Medium mesh 596k cells.
- **Sphere `sphere_20000`:** held-out family, first G5 seed. D 0.51 m plus 8 thruster pods, full domain, medium mesh 1.18M cells.
- **Why sphere over work-class:** the sphere is one smooth hull plus 9 wet parts; the work-class frame has 30–34 parts, and the similar BlueROV2 frame had failures in CFD-LEAN.
- **Case matrices:** the same as CFD-LEAN (REMUS matrix for the torpedo, cat for the mono, ROV for the sphere), 56 medium cases in total. Mesh study on coarse/medium/fine at two conditions per body.

**Froude numbers (Fn = U/√(gL)).**
- **Mono:** surge cases at Fn 0.05 / 0.10 / 0.15 / 0.20 / 0.30. Manoeuvring cases at Fn 0.15 (U 0.453 m/s); sway at Fn 0.037–0.075.
- **Mono limitation:** the double-body approximation has no wave-making resistance and no sinkage or trim. It is valid only at low Fn: X anchors use Fn ≤ 0.20, and the Fn 0.30 case is reported as outside validity.
- **Torpedo:** Fn 0.07–0.29. **Sphere:** Fn 0.10–0.38.

**Torpedo, deviation D4** (17/18 cases, confidence "lower"; hydrodynamic coefficients ±1σ)

| Term | CFD | GEN truth | PRIOR |
|---|---|---|---|
| X u\|u\| | −14.1 ± 0.5 | −9.2 | −8.7 |
| Y uv | −115 ± 29 | −238 | −167 |
| Y v\|v\| | −674 ± 211 | −571 | −963 |
| Y ur | 294 ± 64 | 317 | 188 |
| N uv | −258 ± 27 | −272 | −346 |
| N v\|v\| | 348 ± 116 | 33 | 0 |
| N ur | −425 ± 81 | −514 | −293 |
| N r\|r\| | −2407 ± 1293 | −794 | −3442 |

- Y r|r| (−770 ± 908) is poorly determined.
- Fit error 6 % (X), 10 % (Y), 11 % (N). Implied form factor 1.26–1.44, which is plausible.
- **Mesh check is 2-grid only** (fine meshes cancelled): GCI 12 % for X, 49 % for Y, 40 % for N.
- **Why the frozen rule fails it:** the frozen convergence rule is per body, and one arm case (r′ 0.2) never converged (3000 iterations, N oscillating ±21 %). D4 drops that case.

**Monohull** (frozen-plan values; not anchored)
- **Fitted values:** X u|u| −0.59, u −0.07; Y v|v| −53, uv +7.5; N uv −10.6, r|r| −1.78.
- **Sign failure:** Y has the wrong sign at drift 4° and 8° (Y > 0 when v > 0). It holds between medium and fine meshes (+0.05 and +0.09 N at 8°), and the mirrored-case antisymmetrisation (D1, D3) does not remove it. So it is a real feature of this blunt-ended (p = 4.9), low-aspect hull under this model, not a symmetry-breaking artefact.
- **Drag:** the frozen setup gives 0.83–0.88x ITTC friction, because y+ (mean 14–55) falls in the buffer layer where the frozen wall function under-predicts shear. The Spalding wall function (D2) fixes this (1.11–1.12x).
- **Mesh:** the 3-grid GCI is oscillatory because the 48k-cell coarse mesh is too coarse; medium and fine agree to 2–8 %.
- **Fit error:** 30 % (Y), 20 % (N).
- **Usable output:** the force tables (D2 or D3) can serve as a T3 force field with the low-Fn caveat.

**Sphere** (held-out; anchors only, nothing compared or evaluated)
- **Completed:** 15/17 cases; two late cases (surge_rev 0.25, sway 0.25) were cancelled.
- **Surge:** X −58.9 N at 1 m/s, a drag coefficient of about 0.57 on the sphere frontal area, which is plausible.
- **Asymmetric wake:** straight surge gives Y −18.6 N.
- **Failures:** N oscillates ±56 % in the tail, and the ROV-basis fit misses by 76 % (Y) and 66 % (N). So it is not anchored; the force table sits in `results.json` for G5.

**Deviations.**
- Torpedo fine x2 and sphere fine x2 cancelled when you raised the burn rate, and the two sphere stragglers cancelled after 15/17 had finished.
- Post-hoc wave `hydroid-genxcfd-2` (`deviation_plan.json`; 57 monohull cases: mirrored cases plus the Spalding wall-function variant) ran after the plan was frozen. Its variants D1–D5 are listed only under `deviation_candidates` in `anchors_genx.json`; the main `vehicles` block there is empty under the frozen rules.
- Ran on cpu_x boxes (one job per whole box), because the sphere fine mesh does not fit the 240-minute limit on one core.

**Cost.** About $3.9 (range $3.5–4.5), estimated from crane box $/h for the genxcfd campaigns. 283 box core-hours in wave 1, 89 in wave 2. The cap held.

**Proposed decisions** (in `verdict_proposal.json`):
- Adopt the D4 torpedo anchors with "lower" confidence. Alternatively, rerun the r′ 0.2 arm case plus its fine mesh (about $0.3) so the torpedo qualifies under the frozen rule.
- Correct the CFD-LEAN cat anchors and cat ratios by ×0.5.
- Monohull: use the force table only, or re-plan with a shape rule that excludes blunt hulls (p > 4).
- Make convergence acceptance per case, not per body, in future CFD plans.

**Files.** In `/home/lunarz/hydroid/docs/experiments/GENX-CFD/`: `analysis_plan.json`, `plan_freeze.sha256`, `deviation_plan.json`, `bugscope.json`, `results.json`, `anchors_genx.json`, `provenance.json`, `diagnostics.json`, `verdict_proposal.json`.
- New code: `hydroid/cfd/genx.py`, `hydroid/cfd/genx_report.py`.
- Edited: `geometry.py` (`from_design`), `cases.py`, `case.py` (`nut_wf`, `double_body`), `post.py` (the fix), `submit_cfd.py` (`--threads`).