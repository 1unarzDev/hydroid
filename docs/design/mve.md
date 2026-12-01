# design/mve.md: minimum viable experiment, then exploratory research

Purpose: establish feasibility **cheaply** (local, $0, about one agent-day) before any infrastructure investment. Then
run a fast exploratory phase that feeds the formal design (experiment_design.md).
- Obvious principles are not tested as findings. They run only as automated positive controls on the simulator
  (sim_architecture §7).
- Compute goes to the **novel algorithms** built on those principles:
  - vehicle-informed adaptive characterization (autonomous and recommended);
  - the shared estimation/UQ core;
  - the arena-capacity bound;
  - control-calibrated stopping;
  - the learned prior.
- The MVE gates large compute campaigns only. Every workstream builds in parallel from day 1 (plan.md §4).

## 1. The MVE (one harness, five questions)
- **Harness:** `~/hydroid/hydroid/{planar,fit,tasks,control}.py`. It is the 3-DOF F1 backend: linear in parameters;
  the truth is a superset of the identifier class; three controller recipes plus a no-model arm. The draft exists
  and is untested.
- **Vehicles:**
  - BlueROV2 Heavy (ROV);
  - REMUS-like torpedo (Prestero);
  - the owner's catamaran (from the corpus fit's published parameters only, no telemetry).
- **Arenas:** the Epsilon pool (18×12 m), a 25×12 m pool, the 40×25 m basin, plus an open-water reference.

| Q | Question (premise) | Experiment | Pass rule (prov.) | If it fails |
|---|---|---|---|---|
| Q0 | Does the F1 backend reproduce external references? (benchmark gate) | Planar slice of crane `marine6_ref`; PythonVehicleSimulator REMUS100/Otter trajectories for matched coefficients; analytic surge accel/braking distances | trajectory RMS error ≤ 1 % of excursion; analytic ≤ 0.1 % | fix the backend; nothing else runs |
| Q1 | Does readiness have dynamic range (P4)? | Per family × task × recipe: regret of oracle-data, ±25/50/100 % perturbed and prior-proxy models; no-model PID grid-tuned on the truth | ≥ 2 in-envelope tasks per family with prior regret ≥ 3ε and oracle ≤ ε/3; no-model arm not within ε of oracle on those tasks | drop the tasks; if a family has none, report it and remove the family from TTR claims; re-justify the objective (goal anchor) |
| Q2 | Is there design headroom (P1), and does vehicle-informed adaptive design use it (H3 seed)? | 3 families × 2 arenas; bounded primitive library with robust margins (unreliable-fence tolerant). Designs: practitioner protocol, multisine, receding-horizon D-opt, Ljungberg-style dictionary, oracle-θ, **vehicle-informed adaptive (C2 prototype: prior covariance + allocation + H_R)**. Same H_R and library for all | headroom ≥ 1.3× in ≥ 1 family; C2 prototype ≥ 1.2× over the best non-oracle design there | rethink C2 inputs; the centre shifts to C3/C4 |
| Q3 | Is the corrected capacity bound valid and informative (H1 seed)? | Finite-horizon moment SDP, outer supports, 1-DOF and 3-DOF; dominance test against 10⁴ random and optimised trajectories; compared with the Π rule | zero dominance violations; the bound separates feasible from infeasible better than the Π rule in 0.3 ≤ Π₁ ≤ 3 | violation: fix or drop the bound; no gain over the Π rule: the bound becomes a certificate only and the Π rule is the predictor |
| Q4 | Per-decision compute cost for adaptive methods (R25) | timing inside Q2 | — | sets the wave budget and the size of the costed request |
| Q5 | Does the manual/log pathway work through the same core (H4/H15 seeds)? | simulated driver (3 skill levels) unguided vs guided by recommendations; mission-profile logs (richness levels) + Fisher-scored mining + completion; public BlueROV2 logs (T4-data) | guided manual ≤ 1.5× autonomous TTR and < 0.7× unguided; mining + completion < naive-LS-prior + design | fix qualification/recommendation; pathway claims wait |

- **Outputs:**
  - `experiments/MVE/<Q>/` with provenance.json, results CSVs, diagnostics.json and verdict.json;
  - one-line status per Q in state.md.
- **Cost:** about 2–4 local CPU-hours plus about 1 local GPU-hour. No rented compute.
- **Guard:** ε, the task suite and the weights fixed after Q1 are written to `experiments/MVE/Q1/frozen_tasks.json`
  before Q2 runs.

## 2. Exploratory research phase (after the MVE passes; all results labelled exploratory)
Fast iteration on the novel algorithms at F1 → F2, using DEV vehicles only. The aim is to find what works and where,
not to confirm anything.
1. **C1:** tighten the bound (degree, lifting choices, robust Θ₀). Map the Π-group structure in coupled 3-DOF (H2
   seed). Add the envelope certificate.
2. **C2:** variants of vehicle-informed design:
   - prior-covariance targeting;
   - allocation null-space and steering excitation;
   - H_R per controller architecture;
   - bias term from a structure ensemble vs a discrepancy GP;
   - greedy vs lookahead primitive selection;
   - recommendation mode with the driver model.
3. **C4:** anytime-valid ellipsoid stopping mapped through H_R, plus the bias allowance. Check false-sufficient rates
   on DEV, stratified by Π.
4. **C3 pieces needed by C2/C4:**
   - identifiable reparameterisation under scale ambiguity;
   - closed-loop segment tests;
   - Fisher-scored segment mining on mission-profile logs.
5. **Learned-prior signal (MVE-2):** 300 L0 vehicles; check whether the per-mode gain tracks the C1 deficit (H7
   seed).

**Exit criteria (gate G3):** each surviving algorithm has a best variant, a failure map (where it loses), a measured
cost per decision, and a written candidate margin for its hypothesis. Ideas that fail are logged in decisions.jsonl
with the reason, then dropped.

## 3. Then the formal design
experiment_design.md defines units, splits, metrics, baselines, ablations and statistics. Margins, ε, T_max and
analysis scripts are written before the confirmatory waves (G4). Confirmation runs on fresh vehicles and independent
truth tiers.
