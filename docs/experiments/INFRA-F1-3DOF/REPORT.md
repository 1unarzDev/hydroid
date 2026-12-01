# INFRA-F1-3DOF: 3-DOF planar harness runs end to end

**Status:** done. `tests/test_harness.py`: 41 tests pass (~100 s CPU, nice 15).
Run: `PYTHONPATH=~/hydroid JAX_PLATFORMS=cpu ~/.cache/hydroid-venv/bin/python -m pytest -q tests/`.
Type: infrastructure. Decision changed: none directly; unblocks MVE-Q0 -> Q1/Q2.

## Tests (all pass)
M SPD; Coriolis entries = skew form of M, zero work; unforced passivity (rov, cat; torpedo excluded: Prestero
maneuvering form with Munk/lift is not passive by design); free-decay energy monotone; RK4 order > 3.5 on a kink-free
segment; allocation + propeller round trip; exact lag update; current is Galilean (world traj in current = still-water
traj + v_c t, 1e-9); rotation kinematics; wrap; fit_oracle recovers M, Theta, gains to 1e-8 on in-class truth
(bollard anchor); K8 null space without anchor (rov 1, cat 1, torpedo 2); perturb keeps Coriolis consistent; every
recipe (ctpid, lqr, mpc, nomodel) x family x task closes the loop on the truth; substep truth delay; determinism.

## Bugs fixed
1. fit.py scale not anchored: weighed M_RB is no anchor while M_A and gains are free ((M_A+cM,(1+c)Theta,(1+c)k)
   solves the same equations; theory section 3 agrees). lstsq returned the min-norm null-space member (M off by
   20-60 on noise-free in-class data). Now `anchor="bollard"` (thr: kf known; fin: prop kf + sway added-mass prior
   M_A[1,1], the fin sway/yaw rows have their own scale direction); `anchor="none"` exposes the null space.
2. fit.py float32 regressors (jax phi) -> new float64 `planar.phi_np`.
3. control.lqr_thr sign: tau_fb = +Kz with K from CARE on input -M^-1 = positive feedback (all thr LQR cost ~9000).
   Now -Kz (rov station 9323 -> 1.3).
4. MPC zero gradient: d(a|a|)/da = 0 at a=0 and warm start w=0 -> MPC never commanded anything (thr). Quadratic
   channels use a smooth signed sqrt of tanh(w) and are nudged off 0.
5. MPC stuck in tanh saturation after warm start -> run-away at full thrust. w clipped to +-3 (max cmd 0.9975).
6. Truth delay rounded to control periods dropped the 0.04 s delays (ROV, torpedo). Truth now delays at substep
   resolution (`delay_substeps`); MPC model keeps the period-rounded delay.
7. nomodel recipe missing: thr used the true model (= ctpid); fin crashed (KeyError 's'). Added `nomodel_model`
   (M = s*M_RB, Theta = 0, card actuator gains), `nomodel_gains`, `tune_nomodel` (8x8 grid on the truth).

## Interface changes
- `fit_oracle(v, n, seed, anchor="bollard", return_info=False)`; new `fit_ls`, `known_names`.
- `make_episode(v, recipe, traj=False)`; traj=True also returns states (T,6) and commands (T,n).
- planar: `phi_np`, `coriolis_theta(M)`, `fossen_vehicle(...)`. control: `delay_substeps`, `nomodel_model`,
  `nomodel_gains`, `tune_nomodel`, `NOMODEL_GRID`, `W_MAX`.

## Closed-loop sanity table (`closed_loop_truth.csv`; truth model, base gains). No non-finite episode.
- ROV `line_fast` is infeasible: max surge thrust ~77 N vs drag ~155 N at the 1.0 m/s deploy speed (top speed
  ~0.66 m/s). Every recipe saturates (cost 7400-7900). Task or card needs re-scoping.
- Model-based recipes run fixed untuned bandwidth (omega_for) while `nomodel` is grid-tuned on the truth: tuned
  no-model PID beats oracle-model LQR/MPC on ROV station (0.0016 vs 1.3/4.2), and its optimum often sits on the grid
  edge (6, 8). Q1's "no-model arm not within eps of oracle" check is meaningless until model-based recipes get the
  same tuning budget (e.g. bandwidth tuned on the oracle model).
- thr LQR saturates 70-96 % of steps (R scaled to 30 % of max thrust is loose).

## Proposed verdict / decisions
INFRA-F1-3DOF: valid (infrastructure, no claim). Proposed: equalise tuning budgets across recipes before Q1;
re-scope ROV line_fast.
