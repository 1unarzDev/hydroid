# fig_rank iterations (fork, 2026-12-02)

Design: figure* (7.16 × 2.45 in), three panels: (a) within-seed ranking (STRUCT-SEL), (b) paired class choice
(old fig_selection folded in), (c) C4B absolute bound vs reference cost.

- R1 (r100): message readable, but (a) legend over seed lines; (b) stats box on top of the largest-gain points;
  (c) M* label on top of points, "ready (ε 0.1)" label collided with stop-bound line, legend on points.
- R2 (r300): shortened class labels; (b) stats moved; (c) legend upper-centre 2 columns, ylim to 30; M* label moved
  below band. Still: (b) stats collided with high-regret pair; (c) ε label overlapped line; band label overlapped bound.
- R3 (r300): (b) stats to lower-left (ylim lowered to 0.22), legend upper-left; (c) annotated the only ready card
  (validated cost 2.60 vs bound 0.84) — strongest single fact; ε label horizontal. New collision: ready-card note vs
  band label vs y-label.
- R4 (r300): band label inside band (right, empty region); bound label above line; ready-card note between band and
  bound; reversed seed in (a) switched from vermillion (C2b arm colour — palette rule) to dashed grey; wspace 0.5.
- R5/R6: shortened texts that ran into neighbouring y-labels; final check at r100 (print size) and r300: no overlaps,
  all text ≥ 7 pt, grayscale-safe (selectors by fill, classes by marker shape, arms in (c) also by legend).
Finding while checking: within-seed Spearman = 1 on 12/20 seeds per source values (BRIEF says 11/20 — the BRIEF is
off by one; median 1.0 matches).
