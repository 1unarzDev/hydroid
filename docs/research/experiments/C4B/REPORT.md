# C4B report (worker "c4b"; saved by orchestrator, 2026-12-02). Plan frozen 313efa5 (sha re-verified). ~11 job-h (~$0.2).
Rule (hydroid/stop/validate.py): every k primitives synthesize LQR from current card, fly a validation segment on the
true F1b vehicle in the pool (fresh current + noise; frozen stage cost on logged state; water time = segment + 10 s);
stop "sufficient" when running-best validated cost improved ≤ δ over last m checkpoints AND best ≤ bound × (1 − margin);
always deploy best-validated card (validation data not fed to estimator; applied offline per trajectory).
Frozen DEV settings: every 3 primitives, m 3, δ 0.05, validation = first third of step (~7.4 s + 10 s); bound 1.68
(lowest validated cost of any not-ready DEV card), margin 0.5 (LOO-DEV). DEV objective changed once before freeze (added
log(1+regret)). On DEV the bound blocked every stop (m, δ from pre-declared tie-break).
## Confirmation (seeds 300–319, ROV step/eight LQR, F1b, pool18x12; 20 runs/arm)
protocol_ls: validation+best card 0 stops, ready 0.05 [0.01, 0.24], median regret 0.18, water 890 s; fixed-900 latest
ready 0.00, 0.21; FIM-expected 15 stops all false (1.0 [0.80, 1]), 0.78, 295 s.
c2: validation 0 stops, ready 0, 0.42; fixed-900 0.69; FIM-expected 20/20 false (1.0 [0.84, 1]), 0.42, 75 s.
Model-free trend alone: 3/3 (protocol_ls) and 20/20 (c2) false stops. Validation rule false-sufficient 0/20 only
because it never stops → STOPPING RULE NOT SUPPORTED.
Best-validated card vs fixed-900 latest (paired; negative = better): protocol_ls mean −0.023 [−0.047, +0.0005],
median −0.016 [−0.056, −0.002], 15/20 better; c2 mean −0.15 [−0.47, +0.25], median −0.21 [−0.36, −0.056], 16/20 better.
Pre-registered criterion (mean CI < 0 both arms) NOT met; medians favour best-validated in both. c2 mean driven by seeds
307/309 (step-only validation picked cards bad on eight).
## Why it never stops: frozen threshold 0.84 but M* validated cost on fresh vehicles 1.7–4.2 → an absolute cost bound
cannot certify 10 % RELATIVE regret without the vehicle-specific reference J(K(M*)) (unobservable in the pool).
Spearman validated cost vs true regret 0.61 (protocol_ls), 0.41 (c2). Readiness nearly unreachable (3/20 protocol_ls,
0/20 c2 runs had any card ≤ 0.10).
Limitations: 3 DEV vehicles; 1 family/arena; step-only validation; design not re-planned for validation water;
validation data not reused. Incidents: c4b-dev-1 (#195, own bug, fixed → dev-2); conf-1 stalls → conf-2.
