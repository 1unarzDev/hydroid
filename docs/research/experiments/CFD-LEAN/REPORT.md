# CFD-LEAN report (worker "cfd"; saved by orchestrator, 2026-12-02). T3 anchors (held out; never used for training).
OpenFOAM v2412 (OpenCFD apt; ~35 s install), snappyHexMesh, k-ω SST, wall functions y+ ≈ 50; rotating arm = whole-domain
MRF (SRFSimpleFoam diverged).
## SUBOFF validation PASS (0.24/0.59/1.62 M cells, ratio √2): drag −2.1/−4.0/−4.5 % (Liu & Huang 87.4 N); β4° Y′
−11/−1.3 %, N′ +1/−0.9 %; β6° Y′ −22/−12.4/−10.7 %, N′ +7/+4.1/+3.2 %; β18° Y′ −11 %, N′ +10 %; slopes Y′v −11 %,
N′v +3 %; 3-mesh GCI drag 3 %, Y 11–12 %, N 5–7 % (Zheku 2023 OpenFOAM SST: Y −5/−18/−35 %). Rotating arm not
validated on SUBOFF.
## Anchors (anchors.json; hydroid.cfd.anchors.t3_vehicle(family) → truth.factory("F1b", ·))
REMUS (18 cases; GCI 5–6 %; model-form 10–15 %): X u|u| −1.68; Y uv −11.4, v|v| −97, ur 7.1, r|r| 3.4; N uv −17.8,
v|v| +23, ur −4.9, r|r| −8.1 (±1σ in file). Catamaran (19; GCI 13–18 %; model-form 15–20 %): X u −0.33, u|u| −3.26;
Y v|v| −139, uv −180, ur 40.6; N r|r| −30.9, ur −29.2, uv −40. BlueROV2 (15/17; model-form 30 %, lower confidence;
tail-mean last 20 % of 1200 it + half peak-to-peak): X u|u| −42.1, uu 1.6; Y v −32, uv −32, ur −4.7; N r|r| −1.44,
uv −4.5, ur −1.9. Raw force_table kept as T3 force field.
## Force ratios CFD ÷ (F1b planar card / GEN truth / PRIOR)
REMUS: surge 1.05/1.50/0.95; drift 8° Y 0.47/0.50/0.38, N 0.68/0.87/0.82; arm r′0.3 N 0.27/0.82/0.97; r′0.5 N
0.18/0.85/0.84. Cat: surge 0.14/0.48/1.72; pure sway 1.44/0.99/0.70; spin 0.78/4.85/4.28; drift 8°/20° Y 5.8/6.4 vs
card, 2.5/2.7 GEN, 1.6/1.8 PRIOR. ROV: surge 0.24–0.26/0.74–0.80/1.12–1.21; sway 0.23/0.90/1.72; spin 0.70/0.69/4.7.
Key: REMUS card N_r|r| −94 ≈ 12× CFD (F1b yaw moment 4–6× too strong; PRIOR within 3–16 %); cat card lacks lift
(sway force 5.8–6.4× under at speed; card surge ~7× too high). Card RMS misfit vs CFD: REMUS N 2.1×, cat X 6.3×;
anchored card fits CFD 8–12 % (REMUS), 26–37 % (cat), 14–39 % (ROV).
## Gaps: ROV sway 0.25 m/s, spin 1.0 rad/s never finished; ROV fine surge failed ×3; cat fine arm cancelled → 2-mesh
estimates (p = 2, Fs = 3). Cost ~225 core-h completed + ~200 failed/cancelled ≈ $1.0–1.8 (cap $9.7).

## ERRATUM (2026-12-02, D0083)
`post.forces` doubled the forces of double-body cases. Only the roboboat_cat anchors are affected, and they are exactly 2× too large; the corrected values are 0.5 × the stored ones (docs/experiments/GENX-CFD/bugscope.json). All cat CFD/card ratios halve: "card lacks lift 5.8–6.4×" becomes ≈ 2.9–3.2×.

SUBOFF validation, REMUS, BlueROV2 and `hydroid/truth/t3_rov_anchors.json` are unaffected (half-domain symmetric bodies, or full domain), so no T3 result changes. The cat anchors did not feed any experiment's truth.
