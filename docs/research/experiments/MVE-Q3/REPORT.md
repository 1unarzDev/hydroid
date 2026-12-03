# MVE-Q3 report (worker "theory-c1"; saved by orchestrator from final reply, 2026-12-01)
Bottom line: 1-DOF bound passes dominance but does NOT beat the Π rule → pre-registered kill branch: SDP = certificate
only, Π rule = predictor (1-DOF). 3-DOF order-2 bound valid but arena-blind.
## Formulation
Finite-horizon Liouville relaxation (theory §2): Lasserre moment SDPs over occupation + initial/terminal measures,
scaled time as state. Equation-error ratio form; 1-DOF ψ = (a, −u, −u|u|) (θ only in dynamics). 1-DOF exact in
(Π1, κ = u_c/U_term, Π4); supports p∈[0,1], |u| ≤ U_term, s = |u| via s²→u², |a| ≤ 1; order 3, Clarabel. 3-DOF:
diagonal M/damping + Coriolis from planar.py; arena box, heading (c,s), energy level set (10 % margin, numeric not
interval-certified); order 2, SCS (Clarabel exceeded RAM). Most solves "optimal_inaccurate" (gap ~3e-5) → NOT
rounding-certified.
## Dominance: no violation beyond tolerance
1-DOF 254,778 random (no clipping) + 730 optimised (SLSQP D/κ/γ, 4× finer check grid); 3-DOF 25,552 random + 12
optimised. 3 hits at 4e-8 rel, all on exact analytic F_ββ ≤ T (chattering reaches T) → declared 1e-6 rel margin.
## Tightness
1-DOF 53/54 band cells: median per-dim det gap 1.51, 89 % ≤ 2×; SD ratios γ 0.63, κ 0.78, β 1.00. Gap is the
relaxation (intensive optimiser +2 % max). Order 2 arena-blind (γ 0.85/0.81/0.81 at Π1 0.45/1/2.2); order 3 sees it
(2.14/1.54/1.45); order 4 OOM. 3-DOF order 2: catamaran 1 m (Π1≈0.53) gap 6.1, SD 0.07–0.30; 6 m gap 3.1, SD
0.07–0.51; ROV 18×12 gap 2.3 (D only). Xuu/m11 bound 0.414 vs 0.401 for 1 m vs 6 m.
## Π-rule comparison (1-DOF, 0.3 ≤ Π1 ≤ 3; label best achieved relSD ≤ r*; relSD ∝ 1/Π3_eff so r* drops out)
SDP raw AUC 0.963 γ / 0.996 κ, bal. acc 0.82, false-infeasible 0 %, false-feasible 35 % (γ); SDP calibrated LOO
bal. acc 0.92; fitted log-linear Π rule AUC 0.977/0.998, bal. acc 0.93; parameter-free Π rule 0.961/0.998; Π1
alone 0.85/0.61. Spearman vs achieved γ relSD: SDP 0.86, Π rule 0.91. No headroom in 1-DOF (label smooth in groups).
## Next for novelty
Rounding-safe SOS dual certificate; sparse/term-sparsity hierarchy to reach order ≥ 3 in 3-DOF; actuator lag
(chattering makes thrust-gain info trivial); θ-robust with θ in support; coupled multi-DOF (underactuated) test vs
fitted Π regression (H1b). Theory edits P1–P8 in theory_patch.txt.
## Risks
Labels from own optimised designs (R6); no interval certificate; 3-DOF thin; out-of-band cells not run; RAM caps
order. ~5 CPU-h local, $0.
