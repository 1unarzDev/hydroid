# T2-TIER report (worker "t2-tier"; saved by orchestrator, 2026-12-02). $0 (local). Exploratory.
Stonefish 1.6.0 (e296941d) builds headless in Docker (~8 min, 2 cores, no GPU); driver = C++ behind a text pipe (GPL
behind process boundary). Speed: torpedo 7 ms per 0.1-s step; ROV 16 ms at 250 Hz. Alternatives: HoloOcean (Unreal,
EULA, GPU, Fossen → same structure), DAVE/UUV/MarineGym (Fossen → T0-ext), MuJoCo ellipsoid fluid model (pip 4.1.0,
~1 µs/step, Apache; direction-dependent added mass + Kutta lift; default REMUS drag ~16× Prestero → needs geometry
coefficients; candidate T2b, adapter not built). Adapter hydroid/adapters/t2_stonefish.py (+ t2_vehicles.py from public
geometry + weighed mass only, never our cards); BlueROV2 Heavy and REMUS 100 locked to horizontal plane; 4 tests pass.
Stonefish structure (from source): per-part added mass made ISOTROPIC (mean of 3 axes); no Munk moment, no body lift;
per-face drag along relative flow; default skin friction ρ·Cf·S·v with Cf = 0.1·Cd (dimensionally odd, too large);
sphere added-mass bug (0.3-m sphere 1.55 kg vs 56.5); hydro forces at 50 Hz by default (set to every step); fin drag ∝
angle² → spurious yaw in pure sway. Variants: "default" and "ittc" skin friction.
## Sanity: inertia ROV m+A 69.8 kg both axes, Izz 2.32 (cards/published ~20, ~0.6 → 3.5–4× heavy); REMUS 54.6 both
axes (Prestero 31.4 surge / 66 sway). Damping (surge/sway/yaw) ROV published vB 42.1/19.5/0.38, Wu 6.6/3.8/0.42;
T2 default 28.7/15.6/1.14, ittc 6.7/3.7/0.04. REMUS Prestero 3.65/11.8/8.46; T2 default 20.3/17.0/2.34, ittc
8.8/6.1/0.84. T2-default REMUS tops at 0.92 m/s (pool tasks infeasible → ittc used). Rudder step turn rate 15–20×
below F1/F1b (no body lift). Rich-class residual (default box / pool envelope): torpedo T2 1144 % / 37 %, F1b 3.6 /
4.5 %; ROV T2 32 / 7 %, F1b 15 / 7.5 %.
## P3 pilot (ctpid, LQR, nomodel; own-oracle tuning 5×5; 10 shared models; 5 paired seeds)
torpedo speed: model τ 0.07/0.33, recipe τ +0.33, verdict agreement 0.55; torpedo heading 0.42/0.56, −1.0, 0.85;
rov step ittc −0.42/−0.47, −0.33, 0.70; rov step default −0.20/+0.38, +0.33, 0.70 → P3 (τ ≥ 0.6) FAILS on all
piloted cells. τ between the two Stonefish variants 0.60 (ctpid) / 0.02 (LQR). No-model wins on T2 torpedo speed
(2.37 vs 3.17) → suite qualification is tier-dependent. EE oracle not best controller on T2. F1b-fitted models blow up
on T2 ROV (3.5× inertia mismatch). Pilot ranks fixed models/recipes, not identification pipelines; MPC not run.
Worker reading: disagreement dominated by Stonefish isotropic added mass + missing body lift; recommends Stonefish as a
structural stress tier only, realism via T3 (RANS) + T4, optional MuJoCo T2b.
## CFD plan (cfd_plan.txt): SUBOFF validation (Roddy 1990) + REMUS-like (21 cases) + BlueROV2 frame (17 + 3) + owner
catamaran (15 + 2); lean ~1,920 core-h ≈ $4.6 compute ≈ $9.7 with box overhead; full ~3,660 core-h ≈ $18.5; expected
error 5–20 % hulls, 15–30 % open frame; straight runs → surge damping, drift sweeps → sway damping + Munk/lift,
rotating-arm → yaw damping (the P2b-sensitive term), combined → cross-coupling.
