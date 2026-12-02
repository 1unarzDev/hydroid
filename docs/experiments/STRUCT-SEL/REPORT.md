# STRUCT-SEL report (worker "struct-sel"; saved by orchestrator, 2026-12-02). Plans frozen before runs (sha in
plan_freeze.sha256). Wave hydroid-structsel-2 (41 jobs, ~7 job-h, ≤ $0.15); structsel-1 refused at submit, never ran.
T3 seeds 420–439, ROV pool18x12, frozen protocol_ls data; candidates base / base+Y_uv+N_ur / base+linquad;
(a) prediction-based selection, (b) control-validated (paired in-pool validation flights).
VERDICT: PARTIAL. Readiness: (b) picks a control-ready class on 0/20 [0, 0.16] — so do (a) and the oracle (best class
per seed regret 0.65–2.47 vs prior mean 1.49) → readiness is DATA-limited with protocol_ls data; ≥ 70 % bar unreachable.
Regret: (b) 1.140 [0.98, 1.34] vs (a) 1.297 [1.07, 1.57]; paired (b) − (a) −0.157 [−0.279, −0.059] (better 8, worse 0,
tied 12); log1p −0.059 [−0.099, −0.025] → PASS. Oracle-class agreement (b) 15/20 [0.53, 0.89] vs (a) 10/20; adequacy-
test rule (a′) 7/20, regret 1.287. Picks: (a) base+linquad 19/20; (b) base 3, aug 4, base+linquad 13. Validation water
52.2 s/seed (3 × 17.4 s) vs ~894 s protocol water; (b2) both tasks × 3 realisations 345.6 s, same result (1.144).
Within-seed Spearman(validated cost, true regret) median 1.0 → validated cost RANKS candidates correctly although no
absolute threshold certifies readiness (consistent with D0054).
Greedy (pre-declared 2nd analysis, 8-term Y/N cross-coupling library, ≤ 3 terms): (b) − (a) −0.036 [−0.060, −0.008],
(b) better on 18/20; ready 0/20 both; (b) picks Y_uv on 9/20, (a) N_ur on 12/20 → neither reliably rediscovers CFD terms.
~26 OE fits and 311 s water per seed for (b).
Limitations: fitted Y_uv erratic (−4…+41 vs CFD −32; protocol_ls data barely excite u·v); lag/delay from prior; one
validation realisation reused across greedy candidates; one family/pool; readiness improvement untested (none ready).
