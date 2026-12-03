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

## 5. Open searches (CLOSED 2026-12-01 by LIT-CLOSE except items listed in §6)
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

## 6. LIT-CLOSE update (2026-12-01; full evidence in lit/LIT_E_close.md, which supersedes conflicting lines above)
- **Novelty verdicts:** C1 novel as a combination (certified finite-horizon arena-constrained bound used as an
  information-infeasibility certificate + Π scaling); C2 partly novel (generic constrained adaptive design crowded;
  defensible: generation from a vehicle description transferring across AUV/ROV/ASV, recommendation mode); C3
  integration (qualification + reparameterisation under thrust-scale ambiguity + log completion); C4 novel only
  narrowed (anytime-valid, regret-calibrated on independent truth, bias allowance, infeasibility verdict); C5 novel;
  C6 novel for marine cross-family, time-sensitive (IMBUE); C7 weak; C8 utility (ArduSub has no autotune).
- **Added prior art:** measure/moment lineage (Kiefer–Wolfowitz 1960; De Castro et al. 2019; Lasserre et al. 2008;
  Valenzuela, Rojas, Hjalmarsson 2015; Valenzuela, Dahlin, Rojas, Schön, Automatica 77, 2017 (robust design; the
  G0 R7 author list was wrong); De Cock, Gevers, Schoukens 2016; Manchester 2010; Maidens & Arcak 2016; Streif et al.
  2013). Constrained adaptive design: Hu et al. 2025 (2502.20941); Arbelaiz et al. 2026 (2609.36712); IDTD 2026
  (2610.10905); Mania et al. 2022; Chatzikiriakos et al. 2026. Decision-oriented stopping: Bombois 2006; Annergren
  2017; Cheng & Huan 2025 (2509.21734); Palanques-Tost et al. CDC 2026 (2609.22773). Learned marine priors:
  Guzelbulut 2025; Wang et al. 2023; Kanazawa 2023; arXiv:2607.05665.
- **Correction:** Morgan et al. 2026 abstract does not support "in ROS 2"; treat as unverified.
- **Datasets (T4-data):** D1 DFKI/Genoa Sci. Data 2026 (CC BY 4.0, zenodo 17360027: PWM, IMU, voltage, mocap,
  tether); D2 Marinarium BlueROV2 Heavy (MIT, github ViktorNfa/bluerov2_dynamics, 50 Hz, 8 thruster cmds); D3
  oceansystemslab (no licence; ask before use); T200 thruster data; SIMMAN needs registration. No public torpedo-AUV
  or small-ASV log with commands + ground truth. Coefficient sets: ~22 vehicles (~40 with Yoshimura–Masumoto ships)
  but only ~7 ROV / ~7 AUV → report T4-coef per family. CFD-vs-captive error 5–20 % (Zheku et al. 2023) → T3 bands.
- **Top threats:** IMBUE (NeurIPS 2026, 2611.11512) + COPEx (ICML 2026) for C2/C6; Palanques-Tost 2026 and Cheng &
  Huan 2025 for C4; Hu 2025 / Arbelaiz 2026 / IDTD 2026 for C2.
- **Still open:** SIMMAN file access; venue checks for Kennedy & O'Hagan 2001, Kandasamy 2016, Healey & Lienard
  1993; re-run morphology-conditioned-marine and IMBUE/COPEx searches before each submission.

### 6b. New do-not-claim entries
- first design over (occupation) measures; first moment-SOS/SDP optimal design; first SDP upper bound on achievable
  information; robust-over-parameter-set nonlinear input design;
- first receding-horizon/constrained/information-theoretic adaptive design for nonlinear sysID; first
  identifiability-aware trajectory design across robot platforms;
- first control/decision-oriented stopping; first joint design-and-stopping policy;
- first learned prior over a ship population; first cross-vessel transfer;
- first onboard-sysID autotune (claim only underwater/surface in a confined arena);
- first open BlueROV2 sysID dataset; CFD truth as error-free.
- T4-DATA correction (D0018): D2's physics model reuses von Benzon 2022 → not an independent coefficient set; Wu 2018
  (M.Eng. thesis) values were estimated, not identified. D1 is a standard 6-thruster BlueROV2 (not Heavy).
