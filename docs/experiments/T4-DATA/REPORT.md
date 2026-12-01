# T4-DATA report (worker "t4-data", saved by orchestrator from the worker's final reply, 2026-12-01)
Re-run: `cd ~/hydroid && OMP_NUM_THREADS=4 nice -n 15 python3 -I docs/experiments/T4-DATA/run.py`. tests/test_data.py 10 pass.
$0, peak 0.6 GB. Code numpy-only: hydroid/data/{schema, loaders, T200 voltage map, quality.py, sanity_fit.py}.

## Downloaded (~/.cache/marine-runs/2026-12/hydroid/t4/<ds>/raw; checksums in provenance.json; nothing executed)
- D1 rov_tether_dataset_v3.zip: 14 runs, STANDARD 6-thruster BlueROV2 (not Heavy) + gripper.
- D2 bluerov2_dynamics @5843178 + 3 LFS rosbags (BlueROV2 Heavy, PX4): 2 manual, 1 stabilized. Bags read directly
  (repo CSVs resample and zero-fill missing cmds). T200 bench curve xlsx from D2.
- Schema: VehicleLog with native-rate streams (cmd, pilot, mode, battery, imu, attitude, depth, gt_pose, gt_vel,
  tether); FRD body frame; meta (vehicle, frames, units, thruster geometry, licence).

## Qualification requirements found (evidence for C3 / H4 log generator)
1. Per-log time offset, possibly negative: D1 sync −0.32…+0.58 s; thrust→accel lag −0.14…−0.44 s. D2 ±0.06 s.
2. Closed-loop detection: D1 has no mode log → residual-vs-state test flags 20–63 % windows in 6 runs; D2 stabilized
   bag 100 % closed-loop (yaw fit R² 0.09 vs 0.81 manual).
3. Thrust only from command (no RPM/current); 35–43 % samples in T200 deadband in some D1 runs.
4. Voltage sag: D2 16.3→13.3 V (max thrust 0.86×); 0.6–1.1 V per 100 N load.
5. D2 NaN commands (5–28 %) = motor stopped; never interpolate.
6. Tether: D1 limited-cable runs 52–82 N → unfittable without tether term.
7. Bias/drift: D1 gyro bias 0.01–0.08 rad/s; D2 onboard yaw 1.2–1.8 rad error vs mocap in manual bags.
8. No DVL; velocity only from mocap (gaps ≤ 6.5 s, 59–97 % coverage); D1 mocap angular velocity is noise.

## Sanity fit (estimate/published; VB = von Benzon 2022, WU = Wu 2018; open-loop only; hold-out R² 0.74–0.92)
| Group | m_u | I_r | X_u | X_u|u| | N_r|r| |
|---|---|---|---|---|---|
| D2 manual | 2.42/2.83 | 2.87/6.06 | 1.40/4.77 | 0.84/6.5 | 0.44/0.42 |
| D1 unlimited | 1.65/1.92 | 1.92/4.06 | 1.65/5.6 | 0.41/3.1 | 0.97/0.94 |
- Mass 1.6–2.9× high in both labs: consistent with bench T200 curve overestimating installed thrust (thrust-scale
  ambiguity, cf. fit.py) — not evidence that published sets are wrong.
- Run-to-run spread ≫ bootstrap CIs (D2 X_u|u| 77 vs 22 between bags) → direct evidence for H5 (model-form).
- Surge turn-coupling term −20…−92 vs ~−21 expected → decoupled surge inadequate in turns.
## Citations
von Benzon 2022 Table A1 verified. Wu 2018 is an M.Eng. thesis with values estimated (not identified) from older
BlueROV data. D2's physics model reuses von Benzon → LIT_E §4b row 3 is NOT an independent coefficient set.
## Unverified assumptions
D2 command→PWM mapping (linear 1100–1900 µs); PX4 mode-flag order.
## Proposals
D2 manual bags = primary T4 log for MVE-3-LOGS, D1 unlimited = second lab; exclude D1 limited-cable unless tether
term; feed offset/closed-loop/deadband/sag/gap stats into the H4 log generator. Verdict: pass (infrastructure).
