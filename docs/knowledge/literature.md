# knowledge/literature.md: state of the literature (synthesis of lit/LIT_A–D, 2026-12-01)

The detailed, cited reviews are in `lit/`:
- `LIT_A_marine_dynamics_sysid.md`: marine dynamics, CFD priors, pool sysID, datasets, simulators.
- `LIT_B_oed_identifiability_learning.md`: optimal experiment design, identifiability, amortized/learned design and
  in-context sysID.
- `LIT_C_estimation_discovery_uq_quality.md`: physically consistent estimation, SINDy/structure, UQ/conformal,
  data quality, closed loop, control-ready outputs.
- `LIT_D_generators_benchmarks_threats.md`: procedural generation, CFD datasets, benchmarks, novelty threats.

Items tagged [UNVERIFIED] there must be checked before they are cited. The shared web-search budget ran out
mid-review; open searches are in §5.

## 1. What is established (build on it, don't claim it)
- **Model class and priors.** Fossen 6-DOF with positive-definite added mass and dissipative damping is standard.
  Several prior sources exist:
  - semi-empirical: Prestero REMUS, Hoerner build-up, strip/slender body;
  - BEM: Capytaine/WAMIT, for added mass only;
  - RANS: PMM/rotating-arm analogues, at about 2 CPU-days per vehicle (CORL-AUV).
  
  Published BlueROV2 parameter sets disagree by up to about 2×, and the usual source (Wu 2018) never ran its
  identification experiments.
- **Pool and tank identification.**
  - Hand protocols: Caccia 2000, Avila 2012/2013.
  - Integral LS: Ridao 2004.
  - Coupled 6-DOF for open frames: Martin & Whitcomb 2014.
  - Automated tank identification with collision avoidance: Karras 2019, IEEE JOE.
  - **Optimal excitation in a tank**: Panetsos & Kyriakopoulos, ICRA 2026, arXiv 2609.16786. Condition-number
    criterion, Bézier trajectories, 4-DOF, one VideoRay, no UQ, no stopping, no braking model.
  - **Fisher-optimal dictionary design for ships**: Ljungberg 2022, arXiv 2210.05496.
  - Nouri 2017/18.
- **Standard manoeuvres are uninformative.** Yoon & Rhee 2003: zig-zag and turning tests give collinear
  coefficients.
- **Actuators.** T200 thrust varies about 1.8× with bus voltage. Hull interaction costs up to about 25 % and
  ventilation up to about 90 %. Thrust inferred from PWM is an errors-in-variables problem.
- **Experiment design.**
  - Classical FIM criteria (Mehra, Goodwin & Payne, Pronzato & Pázman, Morelli multisines).
  - Application-oriented design and MPC-X (Hjalmarsson, Annergren 2017).
  - Safe active learning (Koller 2018, Buisson-Fenet 2020).
  - Amortized BOED: DAD, iDAD, Step-DAD; COPEx (ICML 2026) for constrained amortized design; IMBUE (2611.11512)
    conditions on deployment information; Li et al. (AISTATS 2026) for amortized safe active learning.
- **Identifiability tools.** StructuralIdentifiability.jl, STRIKE-GOLDD, profile likelihood (Raue 2009), sloppiness
  (Gutenkunst/Transtrum), collinearity index (Brun 2001), Wensing 2024 (unobservable inertial combinations).
- **Estimation.**
  - Physically consistent LMIs: Wensing 2018. Geometric regularisation: Lee/Wensing/Park 2020.
  - Multiple shooting: Ribeiro 2020. Smoother-EM: Schön 2011.
  - SINDy family, already applied to ships and USVs (Hasan 2025).
  - Structured nets (DeLaN, SymODEN, PH-NN; PINNs for AUVs exist).
  - Convex physically consistent online ID with UQ on a BlueROV2 Heavy in ROS 2: **Morgan et al., arXiv 2603.06548**.
- **UQ.** Model discrepancy (Kennedy–O'Hagan; Brynjarsdóttir & O'Hagan 2014). Conformal for multi-step dynamics
  (Cleaveland 2024; Cherenson & Panagou 2026 → tube MPC). Tube/cautious MPC consumers (Mayne 2005, Lorenzen 2019,
  Hewing 2020).
- **Logs and closed loop.** Forssell & Ljung 1999, Gevers 2009. Segment mining in process control (Peretzki 2011,
  Bittencourt 2015, Shardt & Huang 2013, Arengas & Kroll): linear, few inputs.
- **Learned generalization.**
  - In-context sysID (Forgione/Piga 2023 to 2026, Automatica 2026).
  - FM-UKF (CDC 2025, arXiv 2509.04213): 1,000 synthetic container ships, transformer, zero-shot on 100 unseen. It
    perturbs coefficients around one ship rather than generating geometry, covers one type, and has no actuation or
    failures.
  - Kanazawa 2023/2026: ship-to-ship transfer.
  - Morphology-conditioned models outside marine: QWM 2604.08780, GraphOp-WM 2608.20936, and a multirotor policy
    2606.10857 that uses the allocation matrix as descriptor (generalist 80 % vs specialist 97 %).
  - **Mostly negative at convergence and out of distribution:** Won 2026 (classical beats TS foundation models),
    Busetto 2024, RoboMorph 2024, Piga 2024. Hybrids (learned prior + per-instance adaptation) do best (ALPaCA,
    Neural-Fly, Step-DAD).
- **Simulators.**
  - Fossen PythonVehicleSimulator (MIT).
  - Stonefish (geometry-based).
  - MarineGym: GPU, more than 8k envs, 5 vehicles, ±20 % coefficient jitter.
  - HoloOcean; DAVE/Gazebo (added-mass Coriolis sign bug before PR #4209).
- **Datasets.** BlueROV2 trajectories (oceansystemslab, Sci. Data 2025, CRB20 logs), REMUS (Prestero), SUBOFF
  (Roddy 1990), CyberShip II (Skjetne 2004), SIMMAN KCS/KVLCC2 (availability unconfirmed), T200 curves. **No open
  multi-vehicle marine dataset with known models.**

## 2. Gaps the study targets (each maps to a contribution)
| Gap (evidence) | Contribution |
|---|---|
| No bound on what a *given arena* can identify; no a-priori infeasibility verdict (LIT_A §4, LIT_B §2) | C1 |
| Braking distance depends on the drag being identified, so tank designs use fixed bounds (Panetsos, Karras) | C2 |
| No pipeline that unifies autonomous, manual and log data for marine vehicles; segment mining is linear/process-only; closed-loop and EIV not handled in marine logs | C3 |
| No calibrated stopping rule for nonlinear, constrained, sequential sysID (LIT_B §2b) | C4 |
| No geometry-first generator spanning AUV/ROV/ASV; no dataset pairing geometry with 6-DOF coefficients including added mass (LIT_D) | C5 |
| No controlled learned-vs-per-vehicle comparison across marine families with three generalization distances | C6 |
| No formal identifiability analysis of hydrodynamic coefficients without DVL (LIT_B §3) | theory §3 |
| No sysID framework modelling wall/floor/surface proximity or designing around it (LIT_A §4) | C2, H9 |
| ArduSub documents only manual tuning (to re-check) | C8 utility |

## 3. Do-not-claim (consolidated; full lists in each LIT file)
- First optimal excitation for underwater vehicles; first FIM design for marine vessels.
- First automated or tank-constrained underwater sysID; first to keep the vehicle inside the tank.
- First learned / in-context / zero-shot sysID across systems or across marine vessels; first marine dynamics
  foundation model.
- First morphology-conditioned dynamics model (only "across marine vehicle classes", after a final search).
- First amortized, constrained-amortized or safe active design.
- First PD added mass, SINDy on marine vehicles, PINN/PH-NN for AUVs, ROS 2 BlueROV2 sysID, historical segment
  selection.
- First GPU marine simulator, multi-vehicle marine simulator, LLM SysID agent, ship geometry→hydro dataset, CFD
  surrogate for AUVs.
- Thruster-fault identification as new.
- "Learned generalization beats per-vehicle optimisation" in general.
- Calibrated UQ without empirical multi-step coverage; "identified" for unidentifiable combinations; "true
  hydrodynamic derivatives" without a structural adequacy check.
- Real-world validity from simulation; generality beyond the classes actually tested.

## 4. Closest threats (watch list; re-search before each paper)
1. Panetsos & Kyriakopoulos 2026: tank-constrained optimal excitation. Our per-vehicle baseline.
2. Morgan et al. 2026: physically consistent online ID with UQ, BlueROV2.
3. FM-UKF 2025: cross-ship learned dynamics.
4. COPEx / IMBUE / Li et al. 2026: one step from morphology-conditioned amortized design. **This is the
   time-sensitive point.**
5. Ljungberg 2022, Karras 2019, Kanazawa 2023/2026, Sheltraw 2026 (CAD→BEM→CMA-ES on a BlueBoat), ASPIRE
   (2611.13114, LLM sysID agent).

## 5. Open searches (budget ran out; must be done before G1)
- SIMMAN data availability.
- Robot-dynamics-learning benchmarks.
- Pool-constrained identification papers beyond Karras and Panetsos.
- Active-GP AUV identification.
- Cross-vessel transfer beyond Kanazawa.
- CFD-vs-tow-tank error figures.
- Licenses of datasets and simulators.
- Stopping-rule sources (LIT_B §2b, [UNVERIFIED]).
- Multi-fidelity sources (LIT_B §5).
- ArduSub/PX4 autotune status.
- A final "morphology-conditioned marine" search.
