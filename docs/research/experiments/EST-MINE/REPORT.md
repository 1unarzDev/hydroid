# EST-MINE report (worker "t4-data"; saved by orchestrator, 2026-12-01). 23 tests pass; 708 s; $0.
Code: hydroid/est/logsim.py (mission logs on planar truth with extra physics: deadband, voltage-dependent thrust,
coloured disturbance 3 % thrust, off-mask coupling; profiles transit/station/lawnmower (autopilot), manual with
driver at 3 skills + 20 s assisted heading-hold blocks, scripted; richness low/med/high; defects at T4 rates);
hydroid/est/mine.py (row-wise scale-free C = M⁻¹[Θ, B·kf, B·kr] in mask; lag scan; greedy tr(WΣ) mining + residual
screen; hold-out os/ms prediction; hausman_iv prototype; completion hook: completion_target(spec, fit, W, m) →
CompletionTarget (W_target PSD, top-m directions), candidate_information(spec, ν, a, V), completion_gain(target, F)
= tr(WΣ) − tr(W(Σ⁻¹+SFS)⁻¹), to_json; examples completion_{rov,cat,torpedo}.json).
## A. H4 grid (3 veh × 6 profile/skill × 3 richness × 2 seeds, 400 s; medians φ rel err / os / ms NRMSE)
rov naive 0.82/0.84/1.20 → qualified-open 0.56/0.64/0.90 → mined 0.56/0.63/0.88 (60 % data); oracle 0.03/0.05.
cat 0.79/0.80/1.33 → 0.47/0.47/0.76 → 0.46/0.46/0.76 (60 %); oracle 0.05/0.05.
torpedo 0.41/0.28/0.12 → 0.41/0.23/0.09 → 0.41/0.27/0.09 (22 %); oracle 0.01/0.01.
Richness φ: low 0.70→0.50→0.46; med 0.65→0.45→0.42; high 0.58→0.38→0.33. Manual ms ~0.30 (naive 0.46–0.82);
autopilot logs ms 0.97–1.43 under every method. Gap to oracle (φ 0.4–0.6 vs 0.12–0.29 clean) from coloured
disturbance bias + defects.
## B. Closed-loop bias (manual, 60 % assisted, 5 seeds)
Detector misses 110/110 assisted segments on rov/cat (small heading moment); torpedo detects 100/105. Missed-segment
bias (normalised RMS φ shift vs open-only): rov 0.25 (r:uv), cat 0.13 (v:v), torpedo 0.05; oracle error unchanged
(bias along already-wrong directions). Hausman/IV test rejects 100 % on open-loop rov/cat (even noise-free scripted)
→ detects model-form error, not feedback; do not use as gate.
## C. Completion: top uncertain weighted directions = linear/quadratic damping trade-offs; spin manoeuvre ranked
highest of three 60 s candidates for all vehicles.
## D. Real D2 cross-bag (scale-free surge/yaw; force NRMSE os, 5 s ms)
10_30→11_06: naive 1.00/1.00, ms 6.9/–; qualified 1.48/0.58, ms 0.72/0.32; mined (80/120) 1.59/0.60, ms 0.80/0.34.
11_06→10_30: naive blows up; qualified 0.81/0.47, ms 2.08/0.61; mined (54/81) 0.80/0.47, ms 1.80/0.65.
Yaw transfers both ways; surge one way (11_06 short/low-speed; 10_30 wider speed range + 16.3→13.3 V drain).
## Proposals: report qualified-open as main, mining as efficiency variant; autopilot-only logs → always recommend
completion; shelve Hausman; closed-loop test using known controller structure or disturbance variation; output-error
/ disturbance model for the bias floor.
