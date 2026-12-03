# GEN-L2 report (worker "hydrogen"; saved by orchestrator, 2026-12-01)
capytaine 3.1.0 in venv (uv pip). tests/test_gen.py 27 pass; diagnostics ok; $0. hydroid/gen/{bem,l2study}.py new.
## BEM
Meshes from grammar: torpedo revolution + thin fins; ROV every wet part, porous plates tiled solid; ASV immersed hull,
ω = 0 with free surface. Validation: spheroid 1–5 %, floating hemisphere 3.5 %. 125 vehicles, median 980 panels (max
3624), 61 s, peak RSS 895 MB (cap ~2500 panels).
ROV truth/BEM 0.60–0.90 (sd 0.14–0.36), prior/BEM 0.36–1.08. BlueROV2 Heavy BEM (u,v,w) 8.7/25.3/45.6 vs von Benzon
6.4/7.1/18.7, Wu 5.5/12.7/14.6 (both estimates). Potential flow treats 50 %-open plates as solid.
Catamaran sway 41.7 kg (draft 0.13 m) vs identified 15.1; would need draft ~0.08 m, or id is prior-dominated (15.0).
Torpedo truth/BEM 0.95 axial, 1.06 sway, 1.39 yaw (strip lacks end effects); prior/BEM 0.56/0.91/0.76, sd ≤ 0.06,
rank corr ≈ 1 → systematic per-family prior bias.
ASV horizontal truth/BEM 0.89–0.91 surge, 1.17–1.19 sway, 1.35–1.71 yaw; heave/roll up to 3.7× (ω mismatch).
Truth option coeffs.vehicle_card(d, l2=True): BEM added mass, halved added-mass perturbation widths; prior unchanged.
## REMUS N_r|r|
Cross-flow about CB on Prestero geometry: body 7.7 + fins 1–2 ≈ 9–10 (chains 6.3 truth, 9.8 prior). Lever from tail:
89 + 2 ≈ 91–94; from nose 66 → ~10× gap consistent with an origin offset in the printed coefficient. Not retuned.
Nvv sign: CyberShip II measured N_|v|v = +3.96 supports positive sign.
## Named vehicles
CyberShip II verified (MIC 25(1):3–27, 2004): towing-tank Table 2 / adaptive Table 4; corrections Y_v −0.890,
Y_|v|v −36.47, N_v 0.0313, N_|v|v +3.956, Y_r −7.25. Added mass (Table 1) is estimated from particulars.
NPS AUV II: table reachable but symbols lost; non-axisymmetric with bow planes → outside grammar. CyberShip III:
only particulars public. Epsilon excluded (not independent).
## P2 (support = GEN-V0b corpus)
| Vehicle | Truth L0/L1 (≤2×) | Truth L2 (≤2×) | Prior (≤2×) | Support |
|---|---|---|---|---|
| REMUS 100 | 1.49× (12/16) | 1.50× (12/16) | 1.21× (13/16) | no (yaw damping 27 vs corpus max 5.3) |
| CyberShip II | 2.31× (4/10) | 1.78× (6/10) | 1.77× (5/10) | no (surge, yaw damping below) |
| Owner catamaran | 3.46× (2/7) | 2.89× (2/7) | 3.25× (1/7) | no (sway/yaw added mass, sway damping) |
L2 improves CyberShip II sway added mass 22.1→18.5 (pub 10), yaw 2.77→1.72 (pub 1.0); catamaran yaw 5.46→3.49 (id
1.21). Damping errors remain (catamaran yaw 0.28×, CyberShip II surge ×6).
## Next
Decide REMUS reference; measured catamaran geometry or re-identification without legacy prior; more measured sets;
L3/RANS for yaw/surge damping and perforated frames.
