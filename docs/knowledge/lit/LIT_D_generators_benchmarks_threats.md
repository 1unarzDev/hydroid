# LIT D: Generators, benchmarks, novelty threats

Strand D of the hydroid literature review (compiled 2026-12-01).
Scope: (1) procedural morphology generation and geometry-to-hydrodynamics datasets, (2) system-ID
benchmarks and how they avoid circular validation, (3) the closest 2023-2026 prior work and novelty threats,
(4) marine simulators and multi-vehicle benchmarks.

How to read the tags:
- **[V]**: verified this session against a primary source page (arXiv abstract or HTML, publisher page, proceedings, or official docs).
- **[V-snip]**: existence and venue confirmed through search-result snippets only. Details beyond the title and venue may be incomplete.
- **[UNVERIFIED]**: written from background knowledge and not re-checked this session. Check these before citing.
- arXiv IDs 26xx.xxxxx are 2026 preprints. Today is 2026-12-01.

Coverage caveat: the session's web-search budget ran out partway through the strand. These searches were planned but never run:
SIMMAN/KVLCC2 benchmark details, robot-dynamics-learning benchmarks, cross-vessel transfer learning
(beyond the Kanazawa work), active-learning GP identification for AUVs, and pool-constrained identification. The sections
below mark where these gaps fall. A follow-up pass should close them before the paper's related-work section is frozen.

---

## 1. Procedural / morphology generation

### 1a. Robot morphology generators (evolution and co-design)

- **Sims, K. (1994). Evolving virtual creatures. SIGGRAPH '94.** [UNVERIFIED]
  This paper introduced graph-encoded, physically simulated, evolved body plans. It is the ancestor of every morphology generator below.
  Relevance: it shows the original pattern of a genotype graph mapped to a rigid-body phenotype, with physics computed from the geometry rather than sampled.

- **Auerbach, J.E., Aydin, D., Maesani, A., Kornatowski, P.M., Cieslewski, T., Heitz, G., Fernando, P.R., Loshchilov, I., Daler, L., Floreano, D. (2014). RoboGen: Robot Generation through Artificial Evolution. ALIFE 14, MIT Press, pp. 136-137. DOI 10.1162/978-0-262-32621-6-ch022.** [V]
  RoboGen is an open-source system that evolves bodies and brains from a library of 3D-printable parts, with a physics simulator in the loop.
  Relevance: its parts library guarantees that every generated robot can be built. The hydroid analogue is a library of COTS components (T200-class thrusters, hull tubes, frames, sensors) whose geometry, mass and inertia are known in advance.

- **Bhatia, J., Jackson, H., Tian, Y., Xu, J., Matusik, W. (2021). Evolution Gym: A Large-Scale Benchmark for Evolving Soft Robots. NeurIPS 34, pp. 2201-2214. arXiv 2201.09863.** [V]
  The benchmark covers voxel soft robots (soft, rigid and actuator voxels) across 32 co-design tasks, with baseline co-evolution and RL methods.
  Relevance: it is the template for a morphology benchmark paper, with a fixed design space, a task suite and baselines. Its physics is a simplified mass-spring model, so it is a benchmark of design search and not of physical fidelity.

- **Wang, T.-H. et al. (2023). SoftZoo: A Soft Robot Co-design Benchmark for Locomotion in Diverse Environments. ICLR 2023. arXiv 2303.09555.** [V-snip]
  SoftZoo covers soft-robot co-design across several environments, including aquatic ones.
  Relevance: it is a rare co-design benchmark with a water environment, but it uses simplified fluid physics and soft bodies, not hydrodynamic coefficients.

- **Gupta, A., Savarese, S., Ganguli, S., Fei-Fei, L. (2021). Embodied intelligence via learning and evolution. Nature Communications 12, 5721.** [UNVERIFIED]
  This paper introduced the UNIMAL design space of modular agents built from limbs, used with Deep Evolutionary RL.
- **Gupta, A., Fan, L., Ganguli, S., Fei-Fei, L. (2022). MetaMorph: Learning Universal Controllers with Transformers. ICLR 2022. arXiv 2203.11931.** [V]
  MetaMorph uses morphology as a token modality. Each limb token combines proprioception with a morphology context vector, and the model is a transformer over limbs. The standard split is 100 training robots and 100 test robots from UNIMAL.
  Relevance: it is the main precedent for morphology-conditioned learning across a generated design space, but it learns control and not dynamics. Xiong et al. (ICML 2023, "Universal Morphology Control via Contextual Modulation", arXiv 2302.11070) [V-snip] argue that conditioning by concatenation is weak (it amounts to a context-dependent bias) and propose hypernetwork-style modulation. This is a design lesson for our morphology encoder.

- **Konstantaropoulos, O., Rehberg, W., Kulkarni, M., Alexis, K. (2026). Embodiment-conditioned Generalist Control for Multirotor Aerial Robots. arXiv 2606.10857.** [V]
  One PPO policy is trained over randomly sampled quad- and hexarotor configurations (planar, non-planar and asymmetric). It is conditioned on a physics-grounded descriptor: a mass- and inertia-normalised control-allocation matrix. Success rises from 58% to 80% over an uninformed generalist, against 97% for policies trained per drone.
  Relevance: it is the closest aerial analogue to our actuation generator. Its descriptor (the normalised allocation matrix B) is directly reusable for thruster layouts. It is a control policy and not identification, and the gap to per-vehicle policies (80% vs 97%) is a quantified "generalist versus specialist" cost that we should expect to see as well.

- **QWM: Morphology-Conditioned World Model for Cross-Embodiment Quadrupedal Locomotion. arXiv 2604.08780 (2026).** [V-snip]
  This is a morphology-conditioned dynamics model for a family of quadrupeds that uses scale-invariant physical features, with zero-shot sim-to-real. It generalises better than model-free baselines on unseen morphologies.
  Relevance: it is a direct methodological precedent, a morphology-conditioned learned dynamics model, in legged robots. Our marine version must cite it and differ in its physics: added mass, hydrodynamic damping, buoyancy and thruster allocation.

- **Yang, X., Yang, Y., Zhao, Q. (2026). Graph-Operator World Models for Morphology-Parameter Generalization in Continuous Control. arXiv 2608.20936.** [V]
  The model separates a morphology-independent local dynamics basis from an operator conditioned on morphology. It uses controlled MuJoCo splits (interpolation, extrapolation and held-out combinations) on Hopper, Walker2d and HalfCheetah.
  Relevance: its split design is the test protocol to copy (interpolation, extrapolation, held-out parameter combinations). It also shows that "morphology-conditioned dynamics" is an active 2026 topic in general RL.

- **Sariman et al. (2025). Concurrent shape and controller optimization of AUVs for path following using evolutionary-algorithm-driven RL (UR-EARL). Ocean Engineering 336, 121841.** [V-snip]
  This is AUV hull-plus-controller co-design.
  Relevance: it is marine morphology search, but the goal is design optimisation and not characterisation.

### 1b. Parametric hull families and ship/vehicle geometry generators

- **Myring, D.F. (1976). A theoretical study of body drag in subcritical axisymmetric flow. Aeronautical Quarterly 27(3).** [UNVERIFIED citation details]
  The Myring nose and tail equations are confirmed through arXiv 2304.12420 [V]. The nose is r1(x) = D/2 [1 - ((x-a)/a)^2]^(1/n). The tail is cubic in (x-a-b), with tail angle theta. The parameters are D, a, b, c, n and theta.
  Relevance: this is the standard low-dimensional generator for torpedo AUV hulls. A 2026 JMSE review (JMSE 14(20):1883) [V-snip] calls Myring plus RANS plus DREA/SUBOFF validation the most mature workflow.
- **Wigley hull and Series 60.** These are classic analytic and systematic surface-ship families: Wigley is a parabolic analytic hull, and Series 60 is Todd's systematic series of single-screw merchant hulls. [UNVERIFIED citation details]
  Relevance: they are the canonical analytic hulls for checking panel and thin-ship solvers. Use them as sanity anchors for an ASV hull generator.

- **Bagazinski, N.J., Ahmed, F. (2023). Ship-D: Ship Hull Dataset for Design Optimization using Machine Learning. ASME IDETC/CIE 2023, V03AT03A028. arXiv 2305.08279. Data: Harvard Dataverse doi:10.7910/DVN/MMGAUS.** [V]
  The dataset has 30,000 hulls from a 45-parameter generator. Each hull comes with a mesh, point cloud and images, plus 32 wave-drag values (4 drafts x 8 Froude numbers, 0.15-0.45) from the Michell thin-ship integral. A ResNet surrogate is trained on it.
  Relevance: it is the closest "geometry to hydrodynamic quantity" dataset in marine design. Its limits matter to us: the hydrodynamics are low fidelity (Michell), it covers calm-water resistance only (no added mass, manoeuvring derivatives or 6-DOF), and the MIT lab itself notes that most hulls perform poorly. In other words, the sampler covers implausible designs, which is a realism pitfall to avoid.
- **Bagazinski & Ahmed. ShipGen (arXiv 2311.06315, 2023) and C-ShipGen (arXiv 2407.03333, 2024).** [V-snip]
  These are diffusion models over Ship-D parameter vectors. C-ShipGen is trained on 82,168 hulls and generates hulls with far lower drag and larger volume than the Ship-D average.
  Relevance: generative models can push a sampled design space toward realistic designs. This is one way to fix "implausible random designs".

- **Khan, S., Goucher-Lambert, K., Kostas, K., Kaklis, P. (2023). ShipHullGAN: a generic parametric modeller for ship hull design using deep convolutional generative model. Computer Methods in Applied Mechanics and Engineering 411, 116051. arXiv 2305.00210.** [V]
  A GAN is trained on 52,591 "physically validated" designs spanning container ships, tankers, bulkers, tugs and crew-supply vessels. It produces a 20-dimensional generative design space, and the authors call it the first generic, cross-type parametric modeller.
  Relevance: it is a cross-type ship geometry generator, but it is geometry only, aimed at resistance optimisation, with no dynamics or actuation.

- **Elrefaie, M., Morar, F., Dai, A., Ahmed, F. (2024). DrivAerNet++: A Large-Scale Multimodal Car Dataset with CFD Simulations and Deep Learning Benchmarks. NeurIPS 2024 Datasets and Benchmarks, DOI 10.52202/079017-0016. arXiv 2406.09624.** [V]
  The dataset has about 8,150 parametric car variants with high-fidelity RANS fields and coefficients (39 TB) and a leaderboard.
  Relevance: it is the gold-standard template for a "geometry plus CFD coefficients plus leaderboard" dataset paper. It is single-domain (external aero at one speed) and has no dynamics.
- **Bonnet, F., Mazari, J.A., Cinnella, P., Gallinari, P. (2022). AirfRANS. NeurIPS 2022 Datasets and Benchmarks, DOI 10.52202/068431-1705.** [V]
  It contains 1,000 2D RANS airfoil cases (NACA 4/5-digit) with CL/CD and field outputs. Its OOD splits hold out extreme angle of attack and Reynolds number.
  Relevance: its idea of building OOD splits by holding out extreme parameters should be copied for vehicle size, speed and aspect ratio.

### 1c. Geometry-to-hydrodynamics surrogates and multi-fidelity hydrodynamics

- **Sample-Efficient and Surrogate-Based Design Optimization of Underwater Vehicle Hulls. arXiv 2304.12420 (2023).** [V-snip; authors not captured]
  A DNN surrogate of RANS drag over Myring hulls, used inside an optimiser, runs about 10^4 times faster than RANS.
  Relevance: it covers drag only. No added mass or derivatives.
- **Feature-selection plus RL framework for hydrodynamic system identification of variable-structure underwater vehicles. Ocean Engineering (2025), article S0029801825032810.** [V-snip; authors and DOI not captured]
  It builds a large CFD dataset over several morphing configurations and maps geometric parameters to hydrodynamic responses.
  Relevance: **this is a moderate novelty threat for the geometry-to-coefficient sub-claim.** It covers one morphing vehicle family, not heterogeneous AUV/ROV/ASV classes, and it does not cover actuation or sensors.
- **Roche, S., Van Mooy, M., McGuire, N., Cai, L., How, J.P., Girdhar, Y. (2026). CORL-AUV: CFD Oriented Reinforcement Learning for AUVs. arXiv 2607.09557.** [V]
  OpenFOAM steady-state wrench samples (about 10^4 per dataset, about 2 days on 48 CPUs) for one AUV are fitted to surrogate drag models, which are used to train PPO and transfer zero-shot. The CFD-surrogate policy beats an inertia-box model (19% lower tracking error, 31% lower effort).
  Relevance: this is evidence that drag-model fidelity matters downstream. It also gives a cost anchor: CFD at 6-DOF scales badly (about 2 CPU-days per vehicle for steady states), which is why a multi-fidelity generator is needed.
- **Wang, H., Petillot, Y., Mastalli, C. (2026). Differentiable Hydrodynamics for Whole-Body MPC of Underwater Robots. arXiv 2611.25373.** [V]
  Smooth spherical-harmonic force and moment fields plus a coupled added-inertia matrix are identified from CFD, with closed-form derivatives. It is validated on held-out CFD and in Stonefish.
  Relevance: it is a compact, differentiable representation of CFD-derived hydrodynamics that could serve as our "high-fidelity tier" parameterisation. It is still one vehicle.
- **Ancellin, M., Dias, F. (2019). Capytaine: a Python-based linear potential flow solver. JOSS 4(36), 1341. DOI 10.21105/joss.01341.** [V]
  This is an open BEM solver (a Nemoh rewrite) for added mass, radiation damping and hydrostatics. It agrees with WAMIT and HAMS in Sandia comparisons.
  Relevance: **it is the natural cheap tier for added mass of arbitrary closed meshes.** The pitfall is that potential flow gives no viscous damping, so open-frame ROV damping needs RANS, an empirical drag build-up, or published data.
- **Open-frame ROV CFD coefficient studies.** Examples are a near-wall ROV in Ocean Engineering 2025 (S0029801825000733) with its companion JMSE 13(6):1183, and STAR-CCM+ studies in the Chinese Journal of Ship Research (10.19693/j.issn.1673-3185.04037). [V-snip]
  Each derives coefficients for a single ROV through virtual PMM and least squares. Port-starboard asymmetry matters for the inertial terms. The 2017 J. Mar. Sci. Tech. open-frame ROV paper (10.1007/s00773-017-0469-3) combined STAR-CCM+ and WAMIT with pool validation [V-snip].
  Relevance: no parametric multi-configuration ROV-frame dataset was found. That makes it a gap and also a risk, because ROV damping cannot be validated cheaply.
- **Geometry-Aware Surrogate for Real-Time Hydrodynamics of Amphibious Ground Vehicles. arXiv 2605.18543 (2026).** [V-snip]
  A per-surface force network is trained on two vehicle geometries. The authors note that it cannot represent added-mass transients.
  Relevance: it is evidence that state-to-force surrogates miss added mass. Our generator must carry added mass explicitly.

### 1d. Domain randomization practice and realism pitfalls

- **Peng, X.B., Andrychowicz, M., Zaremba, W., Abbeel, P. (2018). Sim-to-real transfer of robotic control with dynamics randomization. ICRA 2018, DOI 10.1109/ICRA.2018.8460528.** [V]
- **Chen, X., Hu, J., Jin, C., Li, L., Wang, L. (2022). Understanding Domain Randomization for Sim-to-real Transfer. ICLR 2022 (spotlight). arXiv 2110.03239.** [V]
  This paper gives a latent-MDP theory of domain randomization in which memory and history are needed to infer the latent parameters. It underpins in-context identification as "implicit system ID".
- **Tobin, J. et al. (2017). Domain randomization for transferring deep neural networks from simulation to the real world. IROS 2017.** [UNVERIFIED]
- **MarineGym (see section 4)** randomizes mass, volume, inertia, added mass and damping independently by a factor of 0.8-1.2, plus centre of buoyancy/mass offset, current and payload [V].
  Pitfall: when coefficients are scaled independently, the result can be a physically inconsistent vehicle. For example, added mass changes while displaced volume does not, damping does not follow geometry, and B and M can lose consistency. **This is precisely the gap a physically grounded generator fills.**
- **AquaOrbit (arXiv 2609.24054)** and "RL for AUVs via data-informed domain randomization" (ResearchGate 367536302) [V-snip] randomize poorly identified hydrodynamics around a single nominal vehicle.

---

## 2. System-identification benchmarks and circularity

- **Schoukens, M. et al. Benchmarking for nonlinear system identification: submission platform and baseline results. Data-Centric Engineering (Cambridge), 2026, doi:10.1017/dce.2026.10067; nonlinearbenchmark.org.** [V]
  The site hosts 15 datasets, including Silverbox, Wiener-Hammerstein (and its parallel and process-noise variants), Cascaded Tanks (with overflow), Coupled Electric Drives, EMPS, F-16 GVT, Bouc-Wen, Industrial Robot, Nano-Drone and Fine Steering Mirror. It provides leaderboards and Python dataloaders. Its external list includes a *simulated* 4-DOF ship dataset (Bayer et al., 2022).
  - Original sources: Wiener-Hammerstein (Schoukens & Ljung, SYSID 2009), Silverbox, Cascaded Tanks and CED (Wigren & Schoukens, 2013), Bouc-Wen and WH process noise (Schoukens & Noel, 2017), F-16 GVT (Noel & Schoukens, 2017/2020). [V-snip]
  - **How these benchmarks avoid circularity:** (i) the data are *measured on physical systems*, so the truth is not produced by a model from the candidate class (Silverbox is an electronic Duffing circuit, Cascaded Tanks are real tanks, and F-16 is a real airframe on a shaker). (ii) Fixed train/test splits with a *distribution shift built in* (Silverbox's test arrow extrapolates in amplitude). (iii) Each dataset targets a named difficulty, such as hysteresis (Bouc-Wen), process noise (WH-PN), short records and hard saturation (tanks) or high dimension (F-16) [V-snip, ERNSI 2015 slides]. (iv) Fixed scoring with RMS simulation error on held-out data.
  Lesson for us: where we use simulation-only validation, we must *break the generator/identifier symmetry*. Generate truth with a richer model (higher fidelity, extra unmodelled terms, CFD-derived fields) than the model class used for identification, and include published measured data as a real-data anchor.
- **Forgione, M., Pura, F., Piga, D. (2023). From System Models to Class Models: An In-Context Learning Paradigm. IEEE Control Systems Letters 7, 3513-3518, DOI 10.1109/LCSYS.2023.3335036. arXiv 2308.13380.** [V]
  A transformer meta-model is trained on synthetic random systems of a class (random LTI and Wiener-Hammerstein) and identifies new systems from context. Follow-ups: Piga et al., "On the adaptation of in-context learners for system identification" (arXiv 2312.04083, IFAC-PapersOnLine) [V-snip]; Busetto et al., in-context state estimators (arXiv 2312.04509) [V-snip]; **Rufolo, Piga, Pura, Forgione (2026), ICL for SysID: probabilistic formulation, long sequences and benchmark validation, arXiv 2610.13411** [V], which validates on "standard nonlinear benchmarks" plus an OOD case.
  Relevance: **in-context SysID is established methodology, so we cannot claim it as new.** What is new is a *physically grounded marine class* in place of random WH/LTI systems.
- **Jian, T., Dai, T., Yu, T. (2026). Learning Nonlinear Systems In-Context: From Synthetic Data to Real-World Motor Control. ICASSP 2026. arXiv 2602.07173.** [V-snip]
  The model is pretrained on synthetic linear and nonlinear systems and transfers to real motors from a few examples.
  Relevance: it is a precedent for pretraining on synthetic data and testing on real data. Our version replaces generic random systems with a physical generator.
- **On Foundation Models for Dynamical Systems from Purely Synthetic Data. arXiv 2412.00395 (L4DC 2025).** [V-snip]
  A 3.4M-parameter transformer pretrained on RKHS-sampled dynamics works zero-shot in simulation but *is not competitive zero-shot on real hardware* because pretraining used no actuation (u = 0). Fine-tuning helps.
  Relevance: **this is a cautionary result. Generic synthetic priors fail on real hardware, which motivates physically grounded generators.**
- **DynaMix (NeurIPS 2025, arXiv 2505.13192)** and **FIM (ICLR 2025, arXiv 2402.07594)** [V-snip] are zero-shot dynamical-system foundation models. They target autonomous systems (no control inputs) and long-term statistics.
- **Robot dynamics-learning benchmarks:** not searched (the search budget ran out). Candidates to check: DeLaN (Lutter et al., ICLR 2019) and the KUKA/Barrett inverse-dynamics datasets. [UNVERIFIED]
- **Ship manoeuvring benchmarks (SIMMAN workshops; KVLCC2, KCS and DTMB 5415 with free-running and captive data):** not verified this session. [UNVERIFIED] These are the natural published-data anchor for the ASV/ship branch.

---

## 3. Closest prior work in marine identification (novelty threats)

### 3a. Excitation / experiment design for UV identification
- **Panetsos, F., Kyriakopoulos, K.J. (2026). Optimal Excitation Trajectories for System Identification of Underwater Vehicles. arXiv 2609.16786, accepted to ICRA 2026.** [V, full text read]
  Bezier-parameterised excitation trajectories minimise the condition number of the LS regressor under tank, safety and feasibility constraints. It identifies coupled 4-DOF (surge, sway, heave, yaw) parameters of a VideoRay Defender (7 thrusters) in a lab tank, using ArUco and camera localisation, and validates by forward-simulating velocity on unseen trajectories. Future work: 6-DOF, open sea, UVMS, tether effects, and thruster fault detection. The authors claim the method suits "modular UVs whose payload configurations may frequently change".
  **Threat level: high for "tank-constrained optimal excitation for UVs".** What it does not do: one vehicle, no cross-vehicle learning, no generator, no ASVs, no morphology conditioning, a fixed grey-box model class, and no comparison against learned or amortised identification.
- **RL-based excitation:** RL space-filling input design (arXiv 2611.18229) [V-snip]; RL optimal experiment design for mechatronic parameter ID on a Quanser Aero 2 (arXiv 2606.00059) [V-snip]; Reinforcement Twinning (arXiv 2611.03540) [V-snip]; ASID and active exploration for legged sim-to-real (arXiv 2505.14266) [V-snip].
  Relevance: RL excitation exists in general and in 2026 is spreading to mechatronics. No marine instance was found.
- **PINN-based identification of ship manoeuvring with optimal excitation design.** Engineering Applications of Computational Fluid Mechanics (2025), DOI 10.1080/19942060.2025.2566860. [V-snip]
  This is optimal excitation for ship manoeuvring ID, but for a single ship.

### 3b. Cross-vehicle / learned / amortised identification in marine
- **Holtmann, T., Stenger, D., Posada-Moreno, A., Solowjow, F., Trimpe, S. (2025). Sailing Towards Zero-Shot State Estimation using Foundation Models Combined with a UKF (FM-UKF). CDC 2025. arXiv 2509.04213.** [V, HTML read]
  **This is the closest threat for "learned in-context dynamics across a generated vessel family".** The benchmark samples 11 of 70 Son-Nomoto container-ship parameters at ±30%, rejects capsizing designs, and filters for diversity. It has 1,000 parametrizations and 400k trajectories with pink-noise inputs, split 900 train / 100 unseen test ships. A TimesFM-style transformer is pretrained on it and combined with analytic sensor models in a UKF. The dataset is open.
  What it does not do: it covers one ship type (container ship, rudder plus single propeller) and perturbs *coefficients* (randomization around one nominal), not geometry. It has no physically consistent geometry-to-coefficient mapping, no AUV/ROV, no thruster allocation or failures, no real data, and no explicit parameter identification (it predicts states). Its sensor-model decoupling is something we should reuse.
- **Kanazawa, M., Wang, T., Ichinose, Y., Skulstad, R., Li, G., Zhang, H. (2023). Bridging similar ships' dynamics for safeguarding the system identification of maneuvering models. Ocean Engineering 280, 114874, DOI 10.1016/j.oceaneng.2023.114874.** [V-snip]
  This work transfers manoeuvring knowledge from a similar source ship to a target ship using an Abkowitz model. Follow-ups: Wang et al., "Knowledge transfer strategy for enhancement of ship maneuvering model", Ocean Engineering 283 (2023), 10.1016/j.oceaneng.2023.115122 [V-snip]; Kanazawa et al. (2026), "Efficient Representation of New Ship Dynamics Through Reuse of Existing Maneuvering Models", IEEE T-ASE [V-snip, details not read].
  **Threat level: medium-high for "transfer across vessels"**, limited to surface ships and similar hulls. It does not use a generator, morphology conditioning, or underwater vehicles.
- **Wang et al. (2024). AUV hydrodynamic coefficient offline identification based on deep reinforcement learning. Ocean Engineering, DOI 10.1016/j.oceaneng.2024.117809.** [V-snip]
  DRL estimates AUV coefficients from position and attitude only, on a single vehicle.
- **HLAR: Physics-informed identification of marine vehicle dynamics using hydrodynamic-dictionary-library-inspired adaptive regression. Ocean Engineering 2024 (S0029801824003500).** [V-snip; authors not captured]
  This is an open-source SINDy-style method that uses a hydrodynamic term dictionary with Bayesian optimisation to auto-tune hyperparameters, described as "automatic UMV identification".
  **Threat level: medium for "automated identification of marine vehicles".** It is per-vehicle, uses no experiment design and does not learn across vehicles.
- **Single-vehicle learned/hybrid models, all per-vehicle.** None of these amortises across morphologies.
  - Multi-output GP (arXiv 2006.02194) [V-snip]
  - Domain-aware NODE for AUVs (arXiv 2208.07333) [V-snip]
  - PINC on BlueROV2 (Amer et al., arXiv 2504.20019, IJCNN 2025) [V-snip]
  - Stochastic PINN on Lie groups, BlueROV2 Heavy in a harbour (Palmer, Hatton, Hollinger, arXiv 2608.08356) [V]
  - LSTM USV/UV models (JMSE 12(9):1661; JMSE 13(2):276) [V-snip]
  - Jaiabot micro-AUV surge/yaw identification (arXiv 2504.02005) [V-snip]
- **Multi-context and online AUV models.** "Learning of Multi-Context Models for AUVs" (arXiv 1809.06179) and "A Framework for On-line Learning of Underwater Vehicles Dynamic Models" (arXiv 1903.05355) [V-snip] use the Dagon AUV in default, sonar-payload and damaged-hull configurations with incremental SVR.
  **This is the earliest precedent for re-characterisation after payload or damage changes.** It is per-vehicle and adaptive, not cross-morphology.
- **AquaWAM (Zhu et al., arXiv 2609.33299, 2026).** [V-snip]
  This is a "dynamics-aware world action model" over navigation states (DVL, IMU, depth), covering thruster dead band, glide and currents. It reaches 72.6% success on 20 USIM tasks.
  Relevance: it is the "foundation-model-flavoured marine dynamics" entry. It is task- and policy-oriented and is not an identification benchmark across vehicle families.

### 3c. Automation / agents / tooling
- **Derner, E., Kubalik, J., Babuska, R. (2026). ASPIRE: An Agentic System-Identification Platform for Iterative Reasoning and Exploration. arXiv 2611.13114.** [V]
  An LLM agent chooses and runs nonlinear SysID methods (including PySR) and reports the parameters, a provenance record and held-out error. It was tested on a mobile robot, a dry-friction rotational system and a fermenter, at $0.96-3.38 per run. Its most common flaw was unsupported claims about model-structure choice.
  **Threat level: medium for "LLM agent runs SysID".** It has no marine systems, does no experiment design on the robot (it uses offline data only), and has no generator.
- **A-SID: Agent-Based System Identification via LLMs and Tool Orchestration (IFAC World Congress 2026 preprint).** [V-snip] An LLM orchestrates ARX identification.
- **LLM-ACES (arXiv 2606.25039)** and **LLM-IDEA (arXiv 2610.11253, "Identifiability-Driven Experimental Agent")** [V-snip] are LLM agents for closed-loop discovery and experiment selection on ODE benchmarks. They are not robots.
- **Marine LLM agents:** LASSA fault-tolerant UUV control (arXiv 2605.09494) and AURA ROV anomaly diagnostics against a digital twin (arXiv 2511.03075) [V-snip]. Neither identifies parameters.
- **ArduSub:** the official docs describe *manual* PID tuning only (ardupilot.org/sub/docs/manual-tuning.html) [V-snip]. Copter and Plane have AUTOTUNE. No ArduSub autotune and no PX4 marine autotune was found. [Absence not fully verified]
  Relevance: an automated characterisation tool for ArduSub-class vehicles is a practical gap. AUTOTUNE tunes PID gains, though, and does not identify hydrodynamics.

### 3d. Fault-tolerant / re-identification after damage or payload change
- **Adaptive Lyapunov-constrained MPC for fault-tolerant AUV trajectory tracking (arXiv 2509.17237)** [V-snip]: Bayesian online identification of the thruster-failure mode and reconfiguration of thrust effectiveness.
- **Adaptive fault-tolerant control of UVs with thruster failures (arXiv 2504.16037)** [V-snip]: Bayesian-weighted LQT over a *finite set of predefined fault models*.
- **MCE-based direct FTC for dynamic positioning of UVs (arXiv 2503.18348)** [V-snip]: thrust losses are estimated directly by identification, with simultaneous multi-thruster faults allowed.
- Relevance: thruster-effectiveness identification is mature *for a known vehicle*. Our generator's failure injection (loss of effectiveness, stuck or misaligned thrusters) should be benchmarked against this class. "Failure-aware identification" alone is not novel.

---

## 4. Marine simulators and multi-vehicle benchmarks

| System | Year / source | Vehicles / morphologies | Hydro model | Generator? |
|---|---|---|---|---|
| MarineGym (Chu et al., IROS 2025, DOI 10.1109/iros60139.2025.11246146, arXiv 2503.09203) [V] | Isaac Sim, GPU, 250k FPS | 5 UUVs: BlueROV, BlueROV Heavy, LAUV, iAUV, HAUV (tilt-rotor); T200/2820 thruster curves measured on a rig | Fossen, per-link; coefficient source not stated | No. DR scales coefficients by 0.8-1.2 |
| HoloOcean (Potokar et al., ICRA 2022; 2.0 preview arXiv 2510.06160) [V-snip/docs] | Unreal Engine | HoveringAUV (BlueROV-like, 8 thrusters), TorpedoAUV (IVER3-like, fins), SurfaceVessel (WAM-V-like, 2 thrusters); 2.0 adds BlueROV2 Heavy and CoUG-UV | 2.0.1 adds Fossen dynamics | No |
| Stonefish (Cieslak, OCEANS 2019) [UNVERIFIED citation] | Bullet/OpenGL | Arbitrary user-built vehicles and UVMS; geometry-based buoyancy and drag | Geometry-derived | Partially: physics from geometry, but no sampler |
| DAVE (Gazebo/ROS1, 2022) [V-snip] / UUV Simulator (Manhaes et al., OCEANS 2016) [UNVERIFIED] | Gazebo | Several UUV models plus sensors | Fossen plugin | No |
| FinsSim (Zhang et al., arXiv 2609.23943, 2026) [V-snip] | Unity/Isaac Lab | Multiple, with swappable hydro backends, "reality-aligned" | Several | No |
| LOTUSim (Buche, Grosset, Lechene et al., IROS 2026, arXiv 2607.03072) [V-snip] | ROS2/Gazebo/Unity | Aerial, surface and underwater; BlueROV2 Heavy sim-to-real in a pool | Not read | No |
| OceanGym (arXiv 2509.26536), WasserMan (arXiv 2610.04536), USIM [V-snip] | | Embodied-agent and manipulation benchmarks | | No |
| FM-UKF container-ship benchmark (arXiv 2509.04213) [V] | Fossen MSS, Son-Nomoto | 1,000 coefficient-perturbed container ships | Single ship type | Coefficient sampler only |
| Simulated 4-DOF ship dataset (Bayer et al., 2022), listed on nonlinearbenchmark.org [V] | | One ship type | | No |
| URoBench (comparison of HoloOcean, DAVE and Stonefish for RL) [V-snip]; simulator review (Aldhaheri et al., arXiv 2504.06245) [V-snip] | | Surveys | | |

**Finding:** no simulator or benchmark found procedurally generates heterogeneous AUV, ROV and ASV morphologies with geometry-consistent hydrodynamics, actuation layouts and sensor suites. Existing "multi-vehicle" support means a handful of hand-built models: 5 in MarineGym, 3-5 in HoloOcean.
Survey context: Hong, Liu, Peng, Zhang, "Control of Marine Robots in the Era of Data-Driven Intelligence", Annual Review of Control, Robotics, and Autonomous Systems 9:243-272 (2026), DOI 10.1146/annurev-control-022723-033729, arXiv 2506.21063 [V]. It lists PINNs and physics-embedded learning as the key direction and catalogues open-source resources. It names no generator-based benchmark.

---

## (a) Ranked novelty threats

| # | Paper | Overlap | Our differentiation (must hold) |
|---|---|---|---|
| 1 | FM-UKF container-ship benchmark (Holtmann et al., CDC 2025, arXiv 2509.04213) | A synthetic family of 1,000 vessel parametrizations, a transformer pretrained across vessels, zero-shot on unseen ships, an open dataset | Geometry-first generator with consistent coefficients (not ±30% coefficient noise) across AUV/ROV/ASV classes; actuation allocation and failures; explicit parameter or coefficient identification; comparison against per-vehicle optimisation; published real-data anchor |
| 2 | Panetsos & Kyriakopoulos, ICRA 2026 (arXiv 2609.16786) | Tank-constrained optimal excitation for coupled 4-DOF UV identification, validated in a tank | Excitation designed or learned *across* morphologies, amortised versus per-vehicle; treat their condition-number Bezier design as a **baseline** |
| 3 | Kanazawa et al. 2023 / 2026 T-ASE (ship-to-ship transfer) | Reusing known vessels' models to identify a new vessel | Underwater and surface classes; morphology-conditioned rather than nearest-similar-ship; controlled generator splits |
| 4 | Forgione/Piga ICL SysID line (2308.13380 to 2610.13411); synthetic-pretraining foundation models (2412.00395, 2602.07173) | In-context identification learned from a synthetic class | A physically grounded marine class with interpretable outputs (M_A, D, B); the 2412.00395 zero-shot hardware failure is our motivation |
| 5 | QWM (2604.08780), GraphOp-WM (2608.20936), embodiment-conditioned multirotor (2606.10857), MetaMorph | Morphology-conditioned dynamics or control over generated families | Marine physics (added mass, buoyancy, hydrodynamic damping, allocation); characterisation, not control |
| 6 | Variable-structure UV FS-RL hydrodynamic ID (Ocean Eng. 2025) | Geometry-parameter to hydrodynamic-response mapping from a CFD dataset | Heterogeneous classes, not one morphing body; dynamics and actuation; benchmark release |
| 7 | HLAR (Ocean Eng. 2024); DRL coefficient ID (Ocean Eng. 2024) | "Automatic" marine-vehicle identification | Cross-vehicle amortisation, experiment design, generator-based evaluation |
| 8 | ASPIRE (arXiv 2611.13114), A-SID | LLM agent runs the SysID pipeline | Marine, closed-loop experiment execution, and quantitative comparison with the generator as ground truth. Only claim this if we actually build an agent |
| 9 | MarineGym / HoloOcean / FinsSim | Multi-UUV GPU simulation with domain randomization | A procedural *generator* rather than fixed models; physically coupled randomization |
| 10 | Dagon multi-context / online learning (1809.06179, 1903.05355); FTC thruster-fault ID (2509.17237, 2503.18348) | Re-identification after payload, damage or thruster failure | Failure and payload changes as generator axes, with cross-morphology re-characterisation cost measured |
| 11 | Ship-D / ShipGen / ShipHullGAN / DrivAerNet++ | Geometry to hydrodynamic or aerodynamic coefficient datasets | Dynamic (6-DOF manoeuvring) coefficients plus actuation and sensors, not calm-water resistance |

## (b) Gaps this study could fill
1. A **procedural generator spanning AUV, ROV and ASV classes** in which mass, inertia, buoyancy, added mass, damping and actuation are *derived from geometry and components*, not sampled independently. No existing simulator or benchmark does this (section 4).
2. A **multi-fidelity hydrodynamic dataset**, with analytic/strip-theory or empirical, BEM (Capytaine) and sparse RANS tiers, pairing geometry with *6-DOF manoeuvring coefficients and added mass*, not just drag (unlike Ship-D, the 2304.12420 surrogate and CORL-AUV).
3. A **controlled head-to-head comparison** of morphology-conditioned amortised identification against per-vehicle optimisation (LS with optimal excitation, per Panetsos 2026), using interpolation, extrapolation and held-out-combination splits (GraphOp-WM, AirfRANS style). The FM-UKF benchmark lacks per-vehicle identification baselines and has no geometry.
4. **Actuation heterogeneity and failures inside the identification benchmark**: fixed or steerable thrusters, allocation matrices and loss of effectiveness. In the current literature, FTC handles this per vehicle and benchmarks ignore it.
5. **Experiment design across morphologies under pool constraints**, meaning excitation that is transferable or learned per morphology. RL excitation exists only for generic mechatronics (2606.00059, 2611.18229).
6. **Anti-circular evaluation protocol for simulation-only marine SysID.** Truth comes from a higher-fidelity or perturbed generator than the identifier's model class, plus published measured data (BlueROV2 Heavy: Wu 2018 thesis, open benchmark simulator; ship free-running data). This copies the nonlinear-benchmark principles.
7. A practical **automated characterisation workflow for ArduSub-class vehicles**. Only manual PID tuning is documented.

## (c) Do-not-claim list
- Do not claim "first in-context or learned system identification across systems". Forgione/Piga (2023 onward) and FM-UKF (2025) are earlier.
- Do not claim "first cross-vessel or zero-shot learned dynamics for marine vehicles". FM-UKF covers 1,000 container ships, and Kanazawa covers ship-to-ship transfer.
- Do not claim "first optimal excitation design for underwater vehicle identification". Panetsos & Kyriakopoulos (ICRA 2026) and earlier Fourier/PMM work came first.
- Do not claim "first morphology-conditioned dynamics model". QWM, GraphOp-WM and MetaMorph-style work exist. Claim it only for **marine vehicles across classes**, and only after a final search.
- Do not claim "first GPU or RL marine simulator with domain randomization" (MarineGym, FinsSim), "first multi-vehicle marine simulator" (HoloOcean, LOTUSim, Stonefish), or "first LLM agent for SysID" (ASPIRE, A-SID).
- Do not claim "first geometry-to-hydrodynamics ML dataset for ships" (Ship-D, ShipHullGAN) or "first CFD surrogate for AUV dynamics" (CORL-AUV, Wang/Petillot/Mastalli 2026, 2304.12420).
- Do not claim real-world validity from simulation-only results. Say "validated in simulation against higher-fidelity truth and against published measured coefficients" and nothing stronger.
- Do not claim "thruster-fault identification" as new. It is mature in FTC; claim only cross-morphology benchmarking of it.
- Do not claim the absence of ArduSub or PX4 marine autotune as fact without checking current firmware and the parameter lists.

## (d) Generator design lessons (what makes it physically meaningful)
1. **Geometry first, coefficients derived.** Sample components (hull tubes, frames, foam, thrusters, payloads, sensors) and derive m, I, CG, displaced volume, CB, added mass and damping from them. Never scale coefficients independently (the MarineGym-style 0.8-1.2 factors). This keeps B = rho g V, keeps M_A consistent with the geometry (positive definite and symmetric up to known couplings), and lets damping follow projected area and Reynolds number.
2. **Use a components library, as RoboGen did.** Use real thruster curves (T200 data as MarineGym does: quadratic with a dead zone and asymmetric forward/reverse), real hull-tube sizes, and COTS sensors. This bounds the space to vehicles that can be built and avoids the Ship-D failure, where most samples were "low-performing and implausible".
3. **Plausibility filters and a diversity filter.** Reject unstable or unbuildable designs, such as negative metacentric height for ASVs, CB below CG for ROVs, or uncontrollable allocation (rank(B) < required DOF). Then thin near-duplicates (FM-UKF drops about 50% of the nearest neighbours by dissimilarity). Optionally shift sampling toward realism with a generative prior (C-ShipGen).
4. **Use explicit fidelity tiers with known error.** The tiers are empirical or strip-theory build-up, BEM potential flow (Capytaine: added mass only, no viscous damping), and sparse RANS (2 CPU-days per vehicle for steady wrenches, per CORL-AUV). Record the tier per sample and cross-calibrate tiers on a subset. Potential flow alone is wrong for open-frame ROV damping, and RANS of open frames is itself poorly validated (single-vehicle studies only).
5. **Keep added mass explicit.** State-to-force surrogates miss transients (arXiv 2605.18543). The generator's ground-truth simulator should carry M_A, Coriolis from added mass, and the munk moment for slender hulls.
6. **Break circularity.** Generate truth with a model that is *richer* than the identifier's class. Options: higher-order or cross-coupled damping, thruster-hull interaction, thrust loss near the surface or wall, tether drag, sensor bias and latency, CFD-derived spherical-harmonic fields (Wang/Petillot/Mastalli 2026). Report results on (i) same-class truth, (ii) richer truth, and (iii) published measured vehicles.
7. **Define OOD splits by construction**, as in AirfRANS and GraphOp-WM: interpolation, extrapolation in size, Reynolds number and aspect ratio, held-out combinations (for example, a steerable-thruster ASV never seen with a given hull), and held-out *classes*.
8. **Model actuation as allocation geometry.** Use the normalised allocation matrix B (from 2606.10857) as a conditioning descriptor. Failures are column scalings or deletions of B, and steerable thrusters are state-dependent B.
9. **Keep sensors separate from dynamics** (FM-UKF lesson). Generate sensor suites (DVL, IMU, depth, GNSS for ASVs, USBL) with explicit noise and bias models, so that identification can be studied under realistic observability and the dynamics model stays sensor-agnostic.
10. **Excitation must respect pool constraints.** Tank geometry, depth, wall proximity and tether limits shape what can be identified (Panetsos 2026). Include tank bounds in the generator's experiment environment, and expect sway and heave to be poorly identifiable in small pools.
11. **Pitfalls to avoid:**
    - Uniform independent randomization, which produces inconsistent vehicles.
    - Low-fidelity truth used as if it were real (Ship-D's Michell integral is fine for ranking, not for absolute values).
    - Training only on u = 0 or autonomous systems (the 2412.00395 hardware failure).
    - Evaluating on the same simulator class that generated the training data.
    - Reporting generalist performance without the per-vehicle specialist gap (2606.10857 reports 80% against 97%).
