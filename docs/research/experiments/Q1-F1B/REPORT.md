# Q1-F1B report (worker "q1b"; saved by orchestrator, 2026-12-02). F1b truth on aligned GEN-V1 vehicles (hash
b8d2f124c9c31274; per-seed genprior.draw_truth). Frozen rule + D0029 (seeds 100–119, Holm, ε = 0.1). ~16.6 core-h.
## Primary (frozen floor = identifier-class vs M*, ε/3 = 0.033)
SURVIVING TTR TASKS: rov step, rov eight (both via LQR). rov eight marginal (LQR mask-vs-M* 0.0329 [−0.000, 0.066]).
cat: no qualifying task (prior regret lower bound < 0.3; floor 0.38–2.44 anyway). torpedo: no qualifying task.
Prior regret (LQR / MPC): rov step 9.9 / 10.9; rov eight 0.93 / 2.6; cat station ≈0 / 0.22; cat step 0.18 / 0.36;
cat eight 0.08 / 0.16; torpedo heading 0.34 / 0.38; torpedo speed 0.30 / 0.00 (no-model gap −0.11, matches LQR).
No-model gaps 4–12 except torpedo speed. Clipped 11.8 % of arms, 15.1 % of seed pairs. Readiness at ε = 0.1 for
±50 % models: rov/cat 0–20 %, torpedo 20–100 %.
## Secondary: model-form floor (MPC(M*) vs true-dynamics MPC): ROV step +0.80 [0.66, 0.94], eight +1.42 [0.96, 1.88]
→ best Fossen-class (rich) model far from true-dynamics control on ROV (H9/C9 evidence); cat station/step ~0; torpedo
heading +0.11, speed +0.12; cat eight unreliable (true-dynamics MPC unstable on some seeds).
## Membership vs MVE-Q1b (planar cards, F1): cat loses station/step/eight, torpedo loses speed, rov gains step/eight
(confounds truth tier and vehicle definition).
## Process: tune-1 tripped (#186) during coordinator stall (disk full, HTTP 507); true-dynamics MPC batch 7 → 4.5 GB →
batch 1 (1.5 GB); oracle fit chunked (0.8 GB). Process gaps: no pre-submit estimate (eval-1/2/3: 63/35/8 jobs);
eval-2 overlapped eval-1. line_fast not evaluated; 5 perturbation directions.
