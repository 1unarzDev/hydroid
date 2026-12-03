# C4-STOP report (worker "c4-stop"; saved by orchestrator, 2026-12-02). 58/60 cells (cat C2 seeds 2, 4 pending).
~15 local CPU-h + hydroid-c4stop-1 (59 jobs, ~$0.3–0.6). tests/test_stop.py 8 pass.
Rule (hydroid/stop/): S_t = W_t + B_t after each primitive from est.core posterior. W_t = worst-case regret over a
confidence ellipsoid mapped through H_R (shape FIM or block sandwich; anytime-valid radius Ville/Abbasi-Yadkori mixture
in prior-whitened coords + prior-radius term, δ = 0.025 each; ablations fixed χ², posterior regret quantile, plug-in
½tr(HΣ); LQR extreme-point variant). B_t = max H_R-weighted shift across est.core structure ensemble. Sufficient if
S ≤ ε = 0.10. Information verdict: parameter part > ε at capacity bound over 10·T_max. Futility: log-linear trend over
last 5 primitives > ε at T_max. H_R recomputed on the frozen suite and rescaled to frozen regret (rescale decided after a
first torpedo look — post hoc).
## ROV step/eight LQR (confirmatory, 10 seeds/arm; false-sufficient / sufficient stops, Wilson 95 %)
(a) FIM anytime: C2 3/3 false (1.0 [0.44, 1]; 0.30/run [0.11, 0.60]); protocol data never stopped (missed 4/4 ready).
FIM expected/quantile: C2 10/10 false; protocol 9–10/10. (b) block sandwich: 0 stops (C2 0/run [0, 0.28]); protocol
missed 4/4 ready. (c) sandwich + bias: 0 stops. FIM + bias: 0 stops. LQR extreme points FIM 6/6 false; sandwich 0 stops.
Cat: FIM 7/7 false; FIM quantile 7/7 and 6/6; sandwich (± bias) 0 stops, protocol missed 3/3 ready. Torpedo: prior
already ready on every seed, every anytime variant stays above ε → nothing stops.
## Value of stopping under model-form error (regret at stop vs at 900 s): ROV FIM anytime better in 1/3 (median
+0.02); FIM expected better in 7/10 (median −0.33). t_stop / t_ready median 0.8–1.7 where measurable.
## Verdicts: pre-registered reference (oracle-θ with 10·T_max never reaches ε) labels all ROV and cat seeds infeasible
although cat prior is ready on 9/10 → reference mislabels on F1b (more data worsens model). Post hoc reference: ROV
information verdict fired 4/10 (2 wrong); torpedo 10/10 (10 wrong); ROV futility 10/10 (4 wrong; fired on every
never-ready C2 run). Envelope verdict (pool18x12 vs frozen task labels): cat 4/4, ROV 3/4 (line_fast judged reachable),
torpedo 1/4 (primitives reach 0.24 m/s vs 1.6–2.2 required; verdict may be right for this pool).
## Limitations: anytime guarantee fails under F1b (FIM ellipsoid never covers identifier pseudo-true over a whole run;
sandwich ≤ 30 % of runs); H_R quadratic map ranks regret only moderately (Spearman 0.5 ROV, 0.2 torpedo, < 0.25 cat) and
overstates 20–150×; sandwich explodes where EIV estimate moves ~24 prior sd in unexcited directions; efficiency
untestable (few ready runs); post-hoc LOSO H_R calibration stops everywhere (C2 false-sufficient 0.86 [0.69, 0.94]);
arm hyperparameters F1-tuned (Q2-R2); H6 fixed-budget comparator not run.
