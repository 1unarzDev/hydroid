# REPRO report (independent reproducer; own code in /tmp/hydroid_repro, no study analysis scripts; 10,000 seed-paired
percentile bootstrap; regret recomputed from per-task fields, matches stored aggregates to 3e-6). All headlines reproduce:
Q2-F1B P1 1.427 [1.185, 1.817] (rep. 1.43 [1.19, 1.81]); protocol_ls/c2_bias 0.968 [0.878, 1.068] (0.97);
C2B protocol_ls/c2b 0.939 [0.877, 0.985] (0.94); C2B P1 1.329 [1.101, 1.697] (1.33); drift 8/8, 4/4 (c2, c2b 0/0);
headroom share −0.264; EST-OE median φ rov 0.0639 vs 0.3459, cat 0.0333 vs 0.2244; STRUCT-SEL −0.157 [−0.284, −0.060].
No duplicate/missing runs (Q2-F1B 120 arm files; C2B 80; STRUCT-SEL 20).
Notes: (1) C2B 0.94 is RMST(protocol_ls)/900 — c2b never ready (censoring-dominated, as labelled). (2) EST-OE same-sensor
EE window was 11 = grid EDGE of {11, 25, 51}, picked on a subset of the same logs → OE advantage may shrink with smaller
windows (caveat). (3) STRUCT-SEL ≥ 70 % ready unreachable (0/20 for any criterion) → best possible verdict partial.
(4) Q2-F1B drift: ceiling re-exceeds ε on 9/10 seeds that reach it; protocol_ls 4/4.
