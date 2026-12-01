# GEN-V0b report (worker "hydrogen"; saved by orchestrator from final reply, 2026-12-01)
400 vehicles at ~/.cache/marine-runs/2026-12/hydroid/gen_v0b; 213 CPU-s; $0; tests/test_gen.py 25 pass; diagnostics ok.
## 1. Truth-only perturbation layer (hydroid/gen/perturb.py)
Multiplicative factors, half vehicle-shared, half per coefficient; ±2σ spans cited disagreement. Open-frame: added
mass σ 0.35 transl / 0.45 rot; quadratic damping σ 0.52; rotational damping ×2 shift σ 0.6. ASV yaw quadratic damping
×1.5 σ 0.7. Linear damping ×3 shift σ 0.6–0.8. Hull bodies: added mass σ 0.15–0.25, Dq σ 0.3–0.35, lift σ 0.25–0.3.
Prior untouched (tested). sd log(prior/truth): ROV Dq_u 0.17→0.56; torpedo Dq_v 0.06→0.33; ASV N_r|r| 0.09→0.64.
Caveat: BlueROV2 and Otter calibrate the widths → no longer independent P2 tests.
## 2. Independent mechanisms
ASV hull lift: slender-body (Newman 1977), shedding at aft station with half-breadth ≥ 60 % max (assumption).
prior/truth Yuv 0.96±0.01 → 1.72±0.15 (mono), 1.34±0.09 (multi); Nur 1.5–1.7 ± 0.22–0.34.
Torpedo axial added mass: ring-source panel on true profile (spheroid check 1–2 %); prior-error sd only 0.05→0.07
(median 0.60) — still mostly constant bias; needs BEM/CFD.
## 3. Nvv sign, catamaran resistance
Worker argues body-axis N_v|v| > 0 for REMUS (planform centroid 1.2 cm aft of CG, fins 0.65 m aft); Prestero −3.18
same magnitude opposite sign. Otter: Holtrop high-speed branch → 74 N at 3.09 m/s (0.095 W) vs Fossen's 240 N
(tuned to top speed, not measured). Fn cap → `semi_planing` tag (6 % of monohulls).
## 4. Thinning: greedy, 10 % of median NN distance; 0/400 dropped.
## 5. P2 (support = in corpus range every feature; 90 % band = 5–95 % of 40 truth draws for that geometry)
| Vehicle | Support | Truth factor (≤2×) | Prior factor (≤2×) | In 90 % band |
|---|---|---|---|---|
| REMUS 100 | 6/6 | 1.45× (14/16) | 1.20× (15/16) | 10/16 |
| BlueROV2 Heavy (calibrates widths) | yes | 2.6× (7/22) | 1.5× (12/22) | 9/22 |
| Otter (calibrates widths) | 5/5 | 2.4× (3/10) | 1.9× (6/10) | 1/10 |
| CyberShip II [values verify] | 4/6 | 2.2× (4/9) | 1.8× (5/9) | 5/9 |
| Owner catamaran | 1/4 | 3.5× (2/7) | 3.3× (1/7) | 2/7 |
Filters: rov 98 %, torpedo 98 %, mono 65 %, multi 92 %. Epsilon skipped (component estimate like our chains).
## Risks
Owner catamaran: both chains sway added mass 52 kg vs identified 15.1 (prior 15.0 → identification prior-dominated?);
geometry assumptions (V-sections, waterline, DATA.md x/y order). CyberShip II unverified. ROV yaw projection R² 0.87.
Widths from two vehicles.
## Orchestrator notes
REMUS N_r|r|: harness verified −94.0 from two independent transcriptions of Prestero (D0019); chains giving 6–10
indicates the chains under-predict REMUS yaw damping ~10×, NOT support for −9.40. P2 REMUS row must use −94.
Nvv: tiny term; planar truth keeps the published −3.18 for the named REMUS (a "published model" truth), noted.
