# LIT C: Estimation, model-structure discovery, UQ, and data/sensor quality

Strand C of the hydroid literature review (compiled 2026-12-01).
Scope: the shared core (data quality, identifiability, estimation, model selection, UQ) and what "control-ready" output means.

Verification convention:
- Unmarked entries were checked against a primary or indexing source (publisher page, arXiv abs page, PMLR/NeurIPS proceedings, author page) by web search or fetch in this session.
- [UNVERIFIED] means the entry comes from memory or a secondary mention and was not confirmed in this session. The session's web-search budget ran out partway through section 4/5, so several well-known references are flagged. Check them before citing.
- "Relevance" says what hydroid takes from the entry: a method, a baseline, a threat, or a caveat.

---

## 1. Physics-informed regression for rigid-body / marine dynamics

### 1a. Linear-in-parameters regressors with physical-consistency constraints

- **Wensing, Kim, Slotine (2018).** "Linear Matrix Inequalities for Physically Consistent Inertial Parameter Identification: A Statistical Perspective on the Mass Distribution." IEEE RA-L 3(1):60-67. DOI 10.1109/LRA.2017.2729659; arXiv:1701.04395.
  Writes full physical consistency (mass > 0, PD inertia, triangle inequalities) as one LMI on the 4x4 pseudo-inertia (second-moment) matrix. Least-squares ID becomes an SDP solved to global optimality.
  Relevance: the template for hydroid's constrained estimator. Rigid-body inertia gets the pseudo-inertia LMI. Added mass M_A = M_A^T ⪰ 0 and total M_RB + M_A ≻ 0 are also LMIs. Linear damping D + D^T ⪰ 0 (dissipativity) is an LMI. All of it is convex, so the solve is global and seed-free.

- **Lee, Wensing, Park (2020).** "Geometric Robot Dynamic Identification: A Convex Programming Approach." IEEE T-RO 36(2):348-365. DOI 10.1109/TRO.2019.2926491. Code: github.com/alex07143/Geometric-Robot-DynID.
  Adds a coordinate-invariant regularizer (an entropic / log-det divergence on the pseudo-inertia manifold) to the LMI problem. Reported to be more robust and to generalize better when data are scarce or poorly exciting.
  Relevance: the regularizer to use when logs are weakly exciting, e.g. manually driven or operational data. It pulls estimates toward a prior such as a CAD or CFD model in a geometrically meaningful way.

- **Wensing, Niemeyer, Slotine (2024).** "A geometric characterization of observability in inertial parameter identification." IJRR. DOI 10.1177/02783649241258215; arXiv:1711.03896.
  Characterizes which inertial parameter combinations are unidentifiable, in terms of the mass distribution.
  Relevance: grounds hydroid's identifiability module, which reports which combinations a dataset cannot see, not just a rank count.

- **Sutanto, Wang, Lin, Mukadam, Sukhatme, Rai, Meier (2020).** "Encoding Physical Constraints in Differentiable Newton-Euler Algorithm." L4DC, PMLR 120:804-813. arXiv:2001.08861. Code: github.com/facebookresearch/differentiable-robot-model.
  Reparameterizations (e.g. Cholesky / log-eigenvalue for inertia) make gradient-descent ID physically consistent by construction.
  Relevance: the unconstrained-optimizer alternative to LMIs. Use it when the marine model sits inside a differentiable simulator or neural hybrid, where an SDP is impractical.

- **Morgan, Dadson, Barbalata (2026).** "Uncertainty-Aware Adaptive Dynamics for Underwater Vehicle-Manipulator Robots." arXiv:2603.06548. Code reportedly at github.com/RKinDLab/floating-KinDyn (search snippet; repo not opened).
  BlueROV2 Heavy plus a 4-DOF arm. Moving-horizon estimation over stacked regressors with convex constraints for realizable inertia, damping, friction, and hydrostatics. ROS 2 Jazzy, MOSEK. UQ comes from parameter evolution; CIs reportedly reach about 100% coverage.
  Relevance: **closest prior work** for "physically consistent marine ID with UQ in ROS 2". It is single-platform, online, and lumped-parameter, with no experiment design and no model-structure selection.

- **Underwater-specific statements of the constraints.**
  - Mini-AUV CFD identification, Sensors 21(3):820 (2021). Gives the PD conditions on added mass and damping (e.g. m - X_u̇ > m, X_u > 0, X_u|u| > 0) but does not enforce them with an SDP.
  - "Deep physics for deep seas: Estimating underwater vehicle dynamics with PINNs," Ocean Engineering (2026), ScienceDirect S0029801826017531. Constrains M_A ⪰ 0 and D_l ⪰ 0 and fits closed-loop field data. Authors not retrieved [UNVERIFIED authors].
  - PG-HyNet, J. Mar. Sci. Eng. 14(5):434 (2026). A physics-guided hybrid network identifying 18 UUV hydrodynamic parameters under lumped disturbances, with staged training [authors UNVERIFIED].
  Relevance: the field already accepts PD constraints, but an SDP-based global solve is not yet the norm in marine ID. Novelty must not rest on "we constrain M_A ⪰ 0" alone.

### 1b. Energy-structured neural models

- **Lutter, Ritter, Peters (2019).** "Deep Lagrangian Networks: Using Physics as Model Prior for Deep Learning." ICLR 2019. arXiv:1907.04490.
  Learns a PD mass matrix (via a Cholesky network) and a potential, then assembles Euler-Lagrange dynamics.
  Relevance: a structured-NN baseline. It must be extended with dissipation, added mass, and the marine Coriolis form C_A(ν) before it is a fair comparison.

- **Greydanus, Dzamba, Yosinski (2019).** "Hamiltonian Neural Networks." NeurIPS 2019. arXiv:1906.01563. Code: github.com/greydanus/hamiltonian-nn.
  Relevance: conservative only. Marine vehicles are strongly dissipative, so plain HNNs are a straw man. Cite for lineage only.

- **Cranmer, Greydanus, Hoyer, Battaglia, Spergel, Ho (2020).** "Lagrangian Neural Networks." ICLR 2020 DeepDiffEq workshop. arXiv:2003.04630.
  Relevance: lineage only, for the same reason.

- **Zhong, Dey, Chakraborty (2020).** "Symplectic ODE-Net: Learning Hamiltonian Dynamics with Control." ICLR 2020. arXiv:1909.12077. Code: github.com/d-biswa/Symplectic-ODENet. Dissipative follow-up: arXiv:2002.08860.
  Relevance: the dissipative SymODEN is the closest classical port-Hamiltonian-with-control NN, so it is a usable structured baseline.

- **Desai, Mattheakis, Sondak, Protopapas, Roberts (2021).** "Port-Hamiltonian neural networks for learning explicit time-dependent dynamical systems." Phys. Rev. E 104:034312. DOI 10.1103/PhysRevE.104.034312; arXiv:2107.08024.
  Learns H, the dissipation, and the forcing.
  Relevance: port-Hamiltonian form matches Fossen's model, where kinetic energy uses M_RB + M_A, D is dissipative, and τ is the input port. Passivity then holds by construction.

- **Jin, Lyu, Liu, Lu (2025).** "Physics-Informed Dynamics Modeling: Accurate Long-Term Prediction of Underwater Vehicles with Hamiltonian Neural ODEs." Journal paper, likely JMSE 13 [UNVERIFIED venue].
  Port-Hamiltonian neural ODE for an AUV.
  Relevance: a marine novelty threat for "structured NN for AUVs".

- **Palmer, Hatton, Hollinger (2026).** "Stochastic Physics-Informed Neural Networks on Lie Groups for Learning Underwater Vehicle Dynamics." arXiv:2608.08356.
  Euler-Poincaré, Lie-group-consistent, stochastic dynamics. Tested on a real vehicle maneuvering around harbor pylons.
  Relevance: a 2026 threat on "geometry-consistent learned marine dynamics with uncertainty".

- **Amer, Felsager, Brodskiy, Sarabakha (2025).** "Modelling of Underwater Vehicles using Physics-Informed Neural Networks with Control." IJCNN 2025. arXiv:2504.20019. Open-source PINC implementation.
  Tested on a simulated BlueROV2.
  Relevance: an implementable PINN baseline. Its validation is simulation-only.

### 1c. Grey-box hybrids and universal differential equations

- **Rackauckas et al. (2020/2021).** "Universal Differential Equations for Scientific Machine Learning." arXiv:2001.04385. SciML / DiffEqFlux.jl.
  Known physics plus a NN residual inside an ODE. The learned residual can then be sparsified with SINDy.
  Relevance: the canonical "physics + residual NN → symbolic residual" pipeline, a direct template for hydroid's structural-discrepancy path.
  Note: an arXiv paper titled "Optimal Experimental Design for Universal Differential Equations" exists (arXiv:2408.07143) [authors UNVERIFIED]. It is relevant to strand A and is a potential threat for "OED + hybrid model".

- **Wehbe, Krell (2017).** "Learning Coupled Dynamic Models of Underwater Vehicles using Support Vector Regression." OCEANS'17 Aberdeen. DOI 10.1109/OCEANSE.2017.8084596.
  Follow-ups: IROS 2017 (incremental SVR) and ICRA 2019 (arXiv:1903.05355).
  Relevance: an early marine black-box comparison against total-least-squares damping models, using strictly separated real-world test data. Cite as the pre-deep-learning baseline lineage.

- **Hybrid MMG + SINDy + LSTM residual.** Ocean Engineering (2026), ScienceDirect S0029801826023802 [authors UNVERIFIED].
  Greedy sparse MMG terms plus an LSTM correction.
  Relevance: the ship-domain instance of physics-plus-residual.

### 1d. Error criteria: equation error, output error, prediction error, multiple shooting

- **Ridao, Tiano, El-Fakdi, Carreras, Zirilli (2004).** "On the identification of non-linear models of unmanned underwater vehicles." Control Eng. Practice 12(12):1483-1499.
  Compares the "direct" method (acceleration or equation error) with the "integral" method (one-step velocity prediction) on a UUV.
  Relevance: the marine reference for the EE-vs-OE trade-off. Equation error needs differentiated velocity and gets noise bias; output error is unbiased but nonconvex.

- **Caccia, Indiveri, Veruggio (2000).** "Modeling and identification of open-frame variable configuration unmanned underwater vehicles." IEEE JOE 25(2):227-240.
  Lumped-parameter LS from on-board sensors only, with no tow tank, and includes propeller-hull interaction.
  Relevance: the precedent for "identify from on-board data alone".

- **Ribeiro, Tiels, Umenberger, Schön, Aguirre (2020).** "On the smoothness of nonlinear system identification." Automatica 121:109158. arXiv:1905.00820.
  Simulation-error (output-error) losses become exponentially non-smooth with horizon. The paper proposes **multiple shooting**, where segment length becomes a design knob, and compares it with multi-step prediction error.
  Companion: Ribeiro et al., AISTATS 2020, PMLR 108:2370-2380.
  Relevance: justifies hydroid using multiple-shooting OE on long or marginally stable marine logs instead of single long rollouts.

- **Beintema, Tóth, Schoukens (2021).** "Nonlinear state-space identification using deep encoder networks" (SUBNET). L4DC, PMLR 144:241-250. arXiv:2012.07697.
  Journal version: "Deep subspace encoders for nonlinear system identification," Automatica (2023) [volume/pages UNVERIFIED].
  Continuous-time variant: ECML 2022, code github.com/GerbenBeintema/encoder-CT-ode-ecml-2022.
  An encoder estimates the initial state from past I/O. Truncated simulation-loss sections are a multiple-shooting relative.
  Relevance: strong nonlinear-SS baseline. The deepSI toolbox is [UNVERIFIED this session].

- **Bock (1981/1983).** Multiple shooting for ODE parameter estimation.
  SUBNET papers cite Bock (1981); the exact bibliographic record is [UNVERIFIED].

### 1e. Unmeasured velocity: smoother-based EM and joint state-parameter estimation

- **Schön, Wills, Ninness (2011).** "System identification of nonlinear state-space models." Automatica 47(1):39-49. DOI 10.1016/j.automatica.2010.10.013. Example code on Schön's Uppsala page.
  ML via EM, with a particle smoother in the E-step.
  Relevance: the principled route when only position or attitude is measured (e.g. USBL, mocap, or GNSS without DVL). Velocity becomes latent rather than numerically differentiated.

- **Galioto, Gorodetsky (2020).** "Bayesian system ID: optimal management of parameter, model, and measurement uncertainty." Nonlinear Dynamics 102:241-267. DOI 10.1007/s11071-020-05925-8. Code: github.com/ngalioto/BayesID.
  The likelihood is marginalized through a KF/UKF with process noise, then sampled by MCMC. Shown to regularize better than LS objectives such as the DMD/SINDy style.
  Relevance: **implementable Bayesian baseline** that handles latent velocity and process noise jointly.

- Joint state-parameter estimation (augmented-state EKF/UKF, MHE) is the norm in marine practice; Morgan et al. 2026 above is one example.
  Classical augmented-EKF ship-ID references are [UNVERIFIED this session].

---

## 2. Symbolic / sparse model discovery

- **Brunton, Proctor, Kutz (2016).** "Discovering governing equations from data by sparse identification of nonlinear dynamical systems." PNAS 113(15):3932-3937. arXiv:1509.03580.
  The SINDy baseline: sequentially thresholded least squares over a function library.

- **Brunton, Proctor, Kutz (2016).** "Sparse identification of nonlinear dynamics with control (SINDYc)." IFAC-PapersOnLine 49(18):710-715. DOI 10.1016/j.ifacol.2016.10.249; arXiv:1605.06682.
  Relevance: the form needed for actuated vehicles.

- **Kaheman, Kutz, Brunton (2020).** "SINDy-PI: a robust algorithm for parallel implicit sparse identification of nonlinear dynamics." Proc. R. Soc. A 476:20200279. DOI 10.1098/rspa.2020.0279.
  Relevance: the marine model M(θ)ν̇ + ... = τ is implicit in ν̇ when added mass couples DOFs. SINDy-PI handles rational and implicit forms.

- **Fasel, Kutz, Brunton, Brunton (2022).** "Ensemble-SINDy: Robust sparse model discovery in the low-data, high-noise limit, with active learning and control." Proc. R. Soc. A 478:20210904. DOI 10.1098/rspa.2021.0904.
  Bagging gives inclusion probabilities and coefficient distributions, which then feed active learning and MPC.
  Relevance: **E-SINDy is the default strong sparse baseline**, and its UQ is the bar to beat.

- **Gao, Fasel, Brunton, Kutz (2023).** "Convergence of uncertainty estimates in Ensemble and Bayesian sparse model discovery." arXiv:2301.12649 [venue UNVERIFIED].
  Argues that E-SINDy inclusion probabilities are functionally equivalent to MCMC with sparsifying priors.

- **Messenger, Bortz (2021).** "Weak SINDy: Galerkin-Based Data-Driven Model Selection." Multiscale Model. Simul. 19(3):1474-1497. DOI 10.1137/20M1343166.
  Integrates against test functions, so no derivative estimation is needed and the method is robust to noise.
  Relevance: the right SINDy form for noisy DVL or IMU logs without measured accelerations.

- **Hirsh, Barajas-Solano, Kutz (2022).** "Sparsifying priors for Bayesian uncertainty quantification in model discovery." R. Soc. Open Sci. 9(2):211823. DOI 10.1098/rsos.211823.
  UQ-SINDy with spike-and-slab and regularized-horseshoe priors, giving per-term inclusion probabilities.

- **Fung, Fasel, Juniper (2024).** "Rapid Bayesian identification of sparse nonlinear dynamics from scarce and noisy data." arXiv:2402.15357.
  Bayesian-SINDy with Gaussian approximations: fast, UQ, and entropy for active learning.
  Relevance: a cheap Bayesian sparse baseline, and also a strand-A threat because it uses entropy for active learning.

- **Loiseau, Brunton (2018).** "Constrained sparse Galerkin regression." JFM 838:42-67. DOI 10.1017/jfm.2017.823.
  Adds linear equality constraints (energy-preserving quadratic terms) to SINDy.
  Relevance: the precedent for constrained SINDy, e.g. hydroid's symmetry or sign constraints on hydrodynamic derivatives. PySINDy's ConstrainedSR3 implements this.

- **Mangan, Kutz, Brunton, Proctor (2017).** "Model selection for dynamical systems via sparse regression and information criteria." Proc. R. Soc. A 473:20170009. DOI 10.1098/rspa.2017.0009.
  Takes SINDy Pareto-front candidates, then ranks them by AIC/BIC with strong/weak/no support categories.
  Relevance: the standard model-selection procedure to adopt and then improve with trajectory cross-validation.

- **Kaptanoglu et al. (2022).** "PySINDy: A comprehensive Python package for robust sparse system identification." JOSS 7(69):3994. DOI 10.21105/joss.03994. Code: github.com/dynamicslab/pysindy.
  Includes SINDYc, SINDy-PI, weak form, ensembling, SR3/ConstrainedSR3, stability-promoting optimizers, MIOSR.

- **Tipping (2001).** "Sparse Bayesian Learning and the Relevance Vector Machine." JMLR 1:211-244.

- **Pan, Yuan, Gonçalves, Stan (2016).** "A Sparse Bayesian Approach to the Identification of Nonlinear State-Space Systems." IEEE TAC 61(1):182-187. DOI 10.1109/TAC.2015.2426291; arXiv:1408.3549.
  Relevance: the SBL / ARD route to sparse dictionary ID with evidence-based pruning, an alternative to thresholding.

- **Cranmer (2023).** "Interpretable Machine Learning for Science with PySR and SymbolicRegression.jl." arXiv:2305.01582. Code: github.com/MilesCranmer/PySR.
  Relevance: symbolic regression for residual terms that a fixed library cannot express, e.g. thrust-loss or ventilation forms.

- **Benchmarks of SINDy limits.**
  - "Benchmarking sparse system identification with low-dimensional chaos," arXiv:2302.10787 (Kaptanoglu et al.) [author list UNVERIFIED].
  - "SINDy vs Hard Nonlinearities and Hidden Dynamics: a Benchmarking Study," arXiv:2403.00578 [authors UNVERIFIED].
  Relevance: cite when arguing SINDy fails under hidden states such as thruster dynamics or tether forces.

- **Marine applications of SINDy / sparse regression.**
  - **Hasan (2025).** "Discovering ship maneuvering models from data." J. Mar. Sci. Technol. 30:255-267. DOI 10.1007/s00773-024-01045-9. WyNDA, an observer-based joint structure and parameter estimator, on CyberShip II. Code: github.com/agushasan/shipwynda.
  - "SINDy-based modeling of an uncrewed surface vessel with experimental validation." Applied Ocean Research (2025), S0141118725004110 [authors UNVERIFIED]. 3-DOF longitudinal and lateral split, field trials; the custom library beats polynomial libraries by 26.8% RMSE.
  - A 6-DOF ship-in-waves sparse-regression ID (~2022, ResearchGate 362750653) [venue/authors UNVERIFIED].
  - MARINE 2021, which compares LSTM, neural ODE, and SINDy for maneuvering [UNVERIFIED details].
  - "HLAR" hydrodynamic-dictionary STLSQ with Bayesian optimisation, Liu et al. 2024, known only via a citing paper [UNVERIFIED].
  Relevance: sparse marine ID is established for ships and USVs, so it is not novel. AUV/ROV SINDy is thin and mostly theses.

- **Model-selection criteria.**
  - AIC/BIC: see Mangan et al. above.
  - MDL and Bayesian evidence: SBL above; Laplace evidence via Galioto & Gorodetsky.
  - Trajectory cross-validation, i.e. block or held-out maneuvers rather than shuffled samples: standard practice, demonstrated by CRB20's amplitude-split protocol (section 5).
  - Primary methodological sources for blocked time-series CV are [UNVERIFIED this session].

---

## 3. Uncertainty quantification

### 3a. Bayesian sysID

- **Ninness, Henriksen (2010).** "Bayesian system identification via Markov chain Monte Carlo techniques." Automatica 46(1):40-51.

- **Hendriks, Wills, Ninness, Dahlin (2020/2021).** "Practical Bayesian System Identification using Hamiltonian Monte Carlo." arXiv:2011.04117 (no journal-ref listed).
  HMC removes most MH autocorrelation and scales to sizable nonlinear models.
  Relevance: with Stan, NumPyro, or BlackJAX, HMC is the gold-standard posterior to validate cheaper Laplace or ensemble UQ against.

- **Galioto & Gorodetsky (2020).** See 1e. MCMC over KF/UKF-marginalized likelihoods.

- Laplace (Gauss-Newton / Fisher) covariance is the classical PEM output: θ̂ ± from J^T J. Variational sysID (e.g. arXiv:2012.05072 "Variational System Identification for Nonlinear State-Space Models") was seen in results [authors UNVERIFIED].

- The bootstrap (residual or block bootstrap over maneuvers) is the standard non-Bayesian alternative. E-SINDy is its sparse instance.

### 3b. Parametric vs structural (model-form) uncertainty

- **Kennedy, O'Hagan (2001).** "Bayesian calibration of computer models." JRSS-B 63(3):425-464 (discussion paper). Journal details [UNVERIFIED in session; content verified].
  y = η(x, θ) + δ(x) + ε, with a GP discrepancy δ.

- **Brynjarsdóttir, O'Hagan (2014).** "Learning about physical parameters: the importance of model discrepancy." Inverse Problems 30:114007. DOI 10.1088/0266-5611/30/11/114007.
  Ignoring discrepancy gives biased, over-confident parameters. Discrepancy and θ are confounded, so only informative priors on δ recover the true θ.
  Relevance: **central caveat**. Hydrodynamic coefficients fitted with a too-simple damping structure are "effective" parameters, not physical ones. hydroid must report structural uncertainty separately (model-set spread, residual-model magnitude) and must not equate a tight parametric CI with a correct model.

- **Related follow-ups.** Tuo & Wu (2015/2016) show KOH calibration is inconsistent; Plumlee (2017) gives an orthogonal-discrepancy prior. Both are known only via a review (arXiv:2012.09449) [UNVERIFIED primary].

- **Lindholm, Zachariah, Stoica, Schön (2019).** "Data Consistency Approach to Model Validation." IEEE Access 7:59788-59796. DOI 10.1109/ACCESS.2019.2915109; arXiv:1808.05889.
  The data-consistency criterion: can the model generate data like the observed data?
  Relevance: a model-falsification test hydroid can run per model candidate, detecting structural inadequacy without a reference model.

### 3c. Conformal prediction for multi-step rollouts

- **Stankevičiūtė, Alaa, van der Schaar (2021).** "Conformal Time-series Forecasting." NeurIPS 34:6216-6228. Code: github.com/kamilest/conformal-rnn.
  CF-RNN uses a Bonferroni-style per-horizon split for joint multi-horizon coverage. The Bonferroni detail is from memory; check the paper.
  Coverage holds across i.i.d. trajectories (cross-sectional), not within one series.

- **Gibbs, Candès (2021).** "Adaptive Conformal Inference Under Distribution Shift." NeurIPS 2021. arXiv:2106.00170.
  Online α-update gives long-run coverage with no distributional assumption.
  Relevance: online recalibration as sea state or payload drifts.

- **Cleaveland, Lee, Pappas, Lindemann (2024).** "Conformal Prediction Regions for Time Series Using Linear Complementarity Programming." AAAI 38(19):20984-20992. DOI 10.1609/aaai.v38i19.30089; arXiv:2304.01075.
  Parameterized multi-step scores give much less conservative joint regions than Bonferroni (δ/T).

- **Lindemann, Cleaveland, Shim, Pappas (2023).** "Safe Planning in Dynamic Environments Using Conformal Prediction." IEEE RA-L 8(8):5116-5123. arXiv:2210.10254.
  CP regions feed MPC constraints.

- **Cherenson, Panagou (2026).** "Staggered Integral Online Conformal Prediction for Safe Dynamics Adaptation with Multi-Step Coverage Guarantees." CDC 2026. arXiv:2604.06058.
  Integral scores avoid measuring state derivatives. Multi-step long-run coverage is coupled to robust tube MPC.
  Relevance: **direct template** for "calibrated uncertainty → tube MPC margin" on vehicles without accelerometry-derived forces.

- **Other relevant work seen.**
  - imCP, arXiv:2606.31607: Lipschitz error propagation through recursive rollouts.
  - CP-Traj, arXiv:2508.13362.
  - Local conformal calibration of aleatoric vs epistemic dynamics uncertainty, arXiv:2409.08249.
  - "Forking uncertainties," IEEE JSAIT 2024.
  - Copula CP for multi-step forecasting.
  [All authors/venues UNVERIFIED.]
  A critique of arXiv:2412.10459 notes a **common error**: calibrating on one-step scores with ground-truth inputs and then claiming rollout coverage. hydroid must calibrate on rollout-level scores, e.g. the max-over-horizon error per held-out maneuver.

### 3d. Calibration metrics for multi-step prediction

The standard set:
- empirical coverage vs nominal at each horizon k and jointly over the horizon
- interval width / sharpness
- CRPS or energy score for probabilistic rollouts
- NEES / NIS consistency tests for Gaussian state predictions
- PIT histograms

These are standard tools; primary references were not retrieved this session [UNVERIFIED citations]. Recommended reporting: a coverage-vs-horizon curve per DOF, plus joint-trajectory coverage over held-out maneuvers.

### 3e. Propagating parametric uncertainty to robust / tube MPC

- **Mayne, Seron, Raković (2005).** "Robust model predictive control of constrained linear systems with bounded disturbances." Automatica 41(2):219-224. DOI 10.1016/j.automatica.2004.08.019.
  The tube-MPC reference. Needs a bounded additive set W, which hydroid can supply from conformal residual bounds.

- **Lorenzen, Cannon, Allgöwer (2019).** "Robust MPC with recursive model update." Automatica 103:461-471. DOI 10.1016/j.automatica.2019.02.023.
  Needs a parameter set Θ (a polytope from set-membership) plus bounded disturbance, and has PE conditions for convergence.
  Relevance: the consumer of a parametric uncertainty set. hydroid should export Θ as a polytope or ellipsoid, not only σ's.

- **Hewing, Kabzan, Zeilinger (2020).** "Cautious Model Predictive Control Using Gaussian Process Regression." IEEE TCST. DOI 10.1109/TCST.2019.2949757; arXiv:1705.10702.
  Nominal model plus GP residual, with variance propagated into chance constraints.
  Relevance: the consumer of hydroid's "physics + residual with variance" output.

---

## 4. Data quality and sensor errors in identification

### 4a. Errors-in-variables and closed loop

- **Söderström (2007).** "Errors-in-variables methods in system identification." Automatica 43(6):939-958. DOI 10.1016/j.automatica.2006.11.025.
  Relevance: thrust τ is not measured. It is computed from commanded PWM through a thruster map, so the input is noisy and biased. OLS damping estimates are biased toward zero (attenuation). EIV, instrumental-variable, or joint thruster-map estimation is required.

- **Forssell, Ljung (1999).** "Closed-loop identification revisited." Automatica 35(7):1215-1241. DOI 10.1016/S0005-1098(99)00022-9.
  Direct, indirect, and joint I/O methods.
  Relevance: operational logs are closed-loop (autopilot or pilot feedback). Direct PEM is consistent only if the noise model is right; otherwise use IV with the reference or setpoint as the instrument.

### 4b. Segment selection from historical / operational data

- **Peretzki, Isaksson, Bittencourt, Forsman (2011).** "Data mining of historic data for process identification." AIChE Annual Meeting, pp. 1027-1033. PDF on Bittencourt's LiU page.
  Laguerre-model condition numbers plus moving-average thresholds mark informative intervals.

- **Bittencourt, Isaksson, Peretzki, Forsman (2015).** "An Algorithm for Finding Process Identification Intervals from Normal Operating Data." Processes 3(2):357-383. DOI 10.3390/pr3020357.
  Relevance: **the core prior art for "identify from existing logs"**. It found all known ID experiments plus other useful intervals in plant data, but is SISO, linear, and process-industry only.

- **Shardt, Huang (2013).** "Data quality assessment of routine operating data for process identification." Comput. Chem. Eng. 55:19-27. DOI 10.1016/j.compchemeng.2013.03.029.
  A Fisher-information condition-number data-quality index, sensitive to model structure and controller.
  Follow-up: Shardt et al., IFAC WC 2020 [UNVERIFIED detail].

- **Arengas, Kroll (2017).** "A search method for selecting informative data in predominantly stationary historical records for multivariable system identification." ICSTCC 2017, IEEE Xplore 8107018.
  Journal follow-up: "Data selection for system identification (DS4SID) from logged process records of continuously operated plants," at - Automatisierungstechnik 68(5):347-359 (2020), DOI 10.1515/auto-2019-0055. There is also a recursive-IV selection paper at ECC 2019.
  Relevance: the MIMO extension, and the closest analogue to 6-DOF vehicle logs.

- **Wang, Su, Zhao, Zhou (2018).** "Searching historical data segments for process identification in feedback control loops." Comput. Chem. Eng. 112:6-16. DOI 10.1016/j.compchemeng.2018.01.018.
  Hypothesis tests detect significant reference/output changes in closed-loop data.

- **"Algorithm-aided identification using historic process data."** SBAI 2017, paper 348 (USP, Garcia group).
  Laguerre-based SISO interval search plus a noise model.
  The **"Carvalho" attribution in the task brief could not be confirmed** [UNVERIFIED]. The verified Brazilian work is this SBAI paper, whose author names were not retrieved.

- Also seen, not opened [authors UNVERIFIED]:
  - "Fisher information matrix based time-series segmentation of process data," Chem. Eng. Sci. (2013).
  - "System identification with historical data: a multivariable approach applied to a 50MW petrochemical furnace," Comput. Chem. Eng. (2021).

- Gap: none of this work treats nonlinear 6-DOF vehicle dynamics, physically-constrained regressors, or per-parameter informativeness. All of it is process-control (linear/Laguerre, SISO/MISO).
  hydroid's contribution would be segment scoring by the Fisher information of the *constrained nonlinear* regressor: per-parameter or per-direction excitation, not a scalar condition number. Persistent-excitation testing is then the minimum eigenvalue of windowed Φ^T Φ, restricted to identifiable directions (see Wensing 2024).

### 4c. Timing, latency, spatial calibration

- **Furgale, Rehder, Siegwart (2013).** "Unified temporal and spatial calibration for multi-sensor systems." IROS 2013, pp. 1280-1286. DOI 10.1109/IROS.2013.6696514. Code: github.com/ethz-asl/kalibr.
  Continuous-time B-spline batch estimation of time offsets and extrinsics.
  Relevance: the template for estimating sensor time offsets (DVL, IMU, depth, thruster command) jointly with dynamics, as extra parameters in the OE/multiple-shooting problem.

- **Li, Mourikis (2014).** "Online temporal calibration for camera-IMU systems: Theory and algorithms." IJRR 33(7):947-964. DOI 10.1177/0278364913515286.
  Time offset as a filter state, with an observability analysis that identifies degenerate motions.
  Relevance: the command-to-thrust latency (ESC, MAVLink, BlueOS pipeline) is likewise only observable under certain excitation, so hydroid must report it.

- **Vasconcelos, Elkaim, Silvestre, Oliveira, Cardeira (2011).** "Geometric Approach to Strapdown Magnetometer Calibration in Sensor Frame." IEEE TAES 47(2):1293-1306. DOI 10.1109/TAES.2011.5751259. Earlier version at IFAC NGCUV 2008.
  Ellipsoid fit for hard/soft iron, non-orthogonality, and bias. Relevance: the heading-quality precondition on AUVs/ROVs.

- **[UNVERIFIED, search budget exhausted]**
  - Kinsey & Whitcomb, in-situ DVL/attitude alignment calibration (J. Field Robotics, ~2007).
  - IEEE Std 952 / Allan-variance IMU noise characterization.
  - Rehder et al., "A general approach to spatiotemporal calibration in multisensor systems," IEEE T-RO 2016 (title seen in results; details unverified).
  These are needed for the lever-arm/misalignment items: DVL lever arm, IMU-to-CG offset. The CG/CB offset is itself an identification parameter, via restoring moments.

### 4d. Missing data, irregular sampling, outliers

- Weak SINDy and continuous-time OE/neural-ODE formulations (Beintema ECML 2022) handle irregular sampling natively.
- EM/smoothers (Schön 2011) handle missing samples as latent.
- CRB20's practice of not interpolating across segment boundaries is the minimal hygiene.
- Robust (Huber / Student-t) likelihoods for DVL dropouts and bottom-lock loss are standard; no specific primary source was verified this session [UNVERIFIED].

---

## 5. Control-ready outputs, identification for control, tooling

- **Gevers (2005).** "Identification for control: From the early achievements to the revival of experiment design." Eur. J. Control 11(4-5):335-352. Author PDF: perso.uclouvain.be/michel.gevers/PublisMig/P78.pdf.
  The model's error distribution should be shaped to the control objective. Focus has shifted from nominal models to control-oriented uncertainty sets.
  Relevance: justifies evaluating identified models by closed-loop performance, not only by rollout RMSE.

- **Hjalmarsson (2005).** "From experiment design to closed-loop control." Automatica 41(3):393-438. DOI 10.1016/j.automatica.2004.11.021.
  Relevance: the "least costly / application-oriented" ID framing. Excitation is spent only where the controller is sensitive.

- **What controllers consume (synthesis; per-controller primaries [UNVERIFIED])**
  - LQR, linear MPC: linearized (A, B) at trim points.
  - NMPC: a smooth f(x, u) with cheap Jacobians, i.e. the Fossen form M ν̇ + C(ν)ν + D(ν)ν + g(η) = τ.
  - Sliding mode / adaptive: bounds on uncertainty.
  - Feedforward: M, D, g and the thruster map.
  - Robust / tube MPC: W and Θ sets (Mayne 2005, Lorenzen 2019).
  - Cautious MPC: the residual variance (Hewing 2020).
  - Thrust allocation: the configuration matrix plus thruster dead-zone, saturation, and dynamics.
  Johansen & Fossen, "Control allocation—A survey," Automatica 2013 [UNVERIFIED, search budget exhausted]. Fossen, *Handbook of Marine Craft Hydrodynamics and Motion Control*, 2nd ed., Wiley 2021 [UNVERIFIED].

- **von Benzon, Sørensen, Uth, Jouffroy, Liniger, Pedersen (2022).** "An Open-Source Benchmark Simulator: Control of a BlueROV2 Underwater Robot." J. Mar. Sci. Eng. 10:1898. DOI 10.3390/jmse10121898. Code: github.com/ROV-Simulator/ROV-Simulator (MATLAB/Simulink).
  Fossen model with a test-facility-validated parameter table, an identified 3rd-order thruster transfer function, a tether, and a benchmark SMC.
  Relevance: a **ground-truth simulator** for hydroid's synthetic recovery tests, and a published BlueROV2 Heavy parameter set to compare against.

- **Panetsos, Kyriakopoulos (2026).** "Optimal Excitation Trajectories for System Identification of Underwater Vehicles." ICRA 2026. arXiv:2609.16786.
  Bezier-parameterized, feasibility- and safety-constrained, information-maximizing trajectories, then LS, then tank validation on unseen trajectories.
  The abstract mentions no physical-consistency constraints, UQ, or operational logs.
  Relevance: **direct novelty threat to the experiment-design half** (strand A should treat it in depth).

- **Mwange, Kambara, Wakita, Hosogaya, Maki (2026).** "Development and Identification of a Linear Low-Speed Ship Maneuvering Model from Full-Scale Data." arXiv:2607.01739.
  CMA-ES fit of a linear continuous-time state-space model to full-scale berthing data.
  Relevance: evidence that simple linear models can suffice in narrow regimes. hydroid's model selection should be allowed to pick them.

- **Hong, Liu, Peng, Zhang (2025).** "Control of Marine Robots in the Era of Data-Driven Intelligence." arXiv:2506.21063 (survey, no venue listed).
  Relevance: survey of data-driven marine control plus open-source resources; useful for positioning.

### ROS / ROS 2 and log tooling

- **CRB20/bluerov2-system-identification** (GitHub).
  ROS 2 workflow on a BlueROV2 Heavy that compares 11 model families: Ridge, grey-box quadratic drag, SINDy, weak SINDy, MIMO ARX, MOESP, DMDc/Koopman, GP, and tether-corrected variants.
  Amplitude-split train/val/test, 1/3/5 s rollout RMSE, and per-DOF model selection.
  No license, no parameter constraints, UQ only via the GP, results not published, 2 commits.
  Relevance: **the closest existing open tool**. It already does a "multi-family model comparison with rollout metrics", so hydroid cannot claim that as new. Its gaps (constraints, calibrated UQ, data-quality scoring, log mining, multi-platform) are exactly hydroid's space.

- **Robotic-Decision-Making-Lab/hydrodynamics** (GitHub).
  ROS 2 Jazzy/Rolling library for storing Fossen parameters and computing forward/inverse dynamics. Not identification.
  Relevance: a natural **output format target**, i.e. emit parameters this library can load.

- **RKinDLab/floating-KinDyn.** ROS 2 online constrained ID (Morgan et al. 2026); see 1a.

- **uuv_simulator (ROS 1).** Parameterized by added_mass, linear_damping, and quadratic_damping YAML. A legacy output target.

- **ArduSub / PX4 logs.**
  - ArduPilot has a "System ID" flight mode (chirp injection, SYSID_* parameters) for Copter. Its docs URL returned 404 in this session [UNVERIFIED for ArduSub; Copter feature known from memory].
  - Dataflash/MAVLink logs are parsed by pymavlink; PX4 ULog by pyulog [UNVERIFIED this session].
  - No verified ArduSub-specific hydrodynamic-ID tool was found.

---

## (a) Gaps this study could fill

1. **Constrained global estimation for marine models across platforms.**
   Existing marine ID either fits unconstrained LS/NNs, adds PD constraints ad hoc (PINN penalties), or uses convex MHE on one platform (Morgan 2026).
   Not seen: one SDP formulation that covers
   - rigid-body pseudo-inertia (Wensing 2018),
   - added-mass PD,
   - damping dissipativity,
   - restoring-moment (CG/CB) geometry,
   - thruster-map parameters,
   across AUV, ROV, and ASV parameterizations with a shared code path.
2. **Informative-segment mining for nonlinear 6-DOF vehicles.**
   Log mining (Peretzki 2011, Bittencourt 2015, Arengas & Kroll 2017/2020, Wang 2018) is linear process control.
   Not seen: per-direction Fisher scoring of operational or pilot-driven marine logs under the constrained regressor, with closed-loop (IV) handling.
3. **Separated parametric vs structural uncertainty in marine ID.**
   Marine papers report parameter CIs or GP variance. None verified here reports model-form discrepancy (Brynjarsdóttir & O'Hagan) separately, e.g. a model-set ensemble plus a residual-magnitude term plus a data-consistency test (Lindholm 2019).
4. **Rollout-level calibrated uncertainty for marine models.**
   Multi-step conformal methods (Cleaveland 2024, Cherenson 2026) exist but have not been applied to identified marine models with held-out-maneuver calibration.
5. **Sensor errors estimated inside identification.**
   This means command-to-thrust latency, DVL/IMU time offsets, and the lever arm/CG as parameters in the OE/multiple-shooting problem with observability reporting. Kalibr / Li & Mourikis do this for VIO, not for hydrodynamic ID.
6. **Control-ready export.** Emit M, C, D, g, the thruster map, linearizations, and Θ / W sets in a form tube MPC (Mayne, Lorenzen) and cautious MPC (Hewing) can consume, evaluated by downstream closed-loop performance (Gevers).

## (b) Strong baselines we must compare against (implementable, code available)

1. **Unconstrained OLS / Ridge on the Fossen regressor (equation error).** Trivial; the CRB20 grey-box arm. Floor baseline.
2. **Output-error / multiple-shooting NLS on the same Fossen structure.** Ribeiro 2020. Implement with scipy/CasADi.
3. **LMI-constrained LS (Wensing 2018) and the geometric-regularized version (Lee 2020).** Code: alex07143/Geometric-Robot-DynID; reimplement with CVXPY. hydroid's own estimator must beat or match these on marine data, or be one of them extended.
4. **E-SINDy / SINDYc / weak SINDy / SINDy-PI.** PySINDy. Also Bayesian-SINDy (Fung 2024; no code link found) and UQ-SINDy (Hirsh 2022).
5. **Bayesian KF/UKF-marginal MCMC.** BayesID (Galioto & Gorodetsky 2020). HMC via NumPyro/Stan as a reference posterior (Hendriks 2020).
6. **SUBNET deep encoder state-space model.** Beintema 2021; code for the CT variant (ECML 2022 repo).
7. **Structured NN baselines.** DeLaN (Lutter), dissipative SymODEN (code d-biswa/Symplectic-ODENet), port-Hamiltonian NN (Desai 2021), PINC (Amer 2025, open-source).
8. **GP residual / cautious-MPC style hybrid.** Physics nominal model plus a GP (Hewing 2020); GP is also in CRB20.
9. **UQ baselines.** Laplace/Fisher CI; block bootstrap over maneuvers; E-SINDy bagging; split CP with Bonferroni (CF-RNN); LCP-CP (Cleaveland 2024).
10. **Segment-selection baseline.** A reimplementation of Bittencourt 2015 / Shardt-Huang condition-number scoring, adapted to the vehicle regressor. Needed to show that hydroid's per-direction scoring adds value.
11. **Ground truth.** von Benzon BlueROV2 simulator (open source) for parameter-recovery tests; CRB20's protocol (amplitude split, 1/3/5 s rollout RMSE) as a comparable evaluation.

## (c) Do-not-claim list

- Do not claim to be the **first** to: constrain added mass or damping to be PD (Sensors 2021; PINN 2026; Morgan 2026); use SINDy for marine vehicles (Hasan 2025, USV 2025, ship 6-DOF); use PINNs or port-Hamiltonian NNs for AUVs (Amer 2025, Jin 2025, Palmer 2026); do ROS 2-based BlueROV2 ID with model comparison (CRB20, Morgan 2026); design optimal excitation trajectories for underwater vehicles (Panetsos 2026); or select informative segments from historical data (Peretzki 2011 onward).
- Do not call fitted coefficients "the true hydrodynamic derivatives" unless structural adequacy is checked. Under model discrepancy they are effective parameters (Brynjarsdóttir & O'Hagan 2014).
- Do not claim rollout-coverage guarantees from one-step conformal calibration, or i.i.d. CP guarantees across correlated samples within one maneuver. Guarantees hold over exchangeable held-out maneuvers, or long-run under ACI-style online updates.
- Do not claim "identifiable" from full regressor rank alone. Report the numerically identifiable directions (condition and eigen-spectrum) and the unobservable combinations (Wensing 2024).
- Do not claim unbiased damping from logs where thrust is inferred from PWM without addressing EIV (Söderström 2007), or consistent estimates from closed-loop logs without an IV or noise-model argument (Forssell & Ljung 1999).
- Do not claim "generalizes to all marine robots" from 1-3 platforms. Claim "demonstrated on N platforms of types X, Y".
- Do not equate low rollout RMSE with control readiness. Show a downstream controller result (Gevers 2005).

## (d) Closest prior work / novelty threats 2024-2026

1. **Morgan, Dadson, Barbalata (arXiv:2603.06548, Mar 2026).** Convex physically-consistent MHE ID with UQ, ROS 2, BlueROV2 Heavy plus arm. Threat to: constrained estimation plus UQ plus ROS 2. Differentiators: no OED, no log mining or data-quality scoring, no structure selection, single platform, UQ heuristic (parameter evolution).
2. **Panetsos & Kyriakopoulos (arXiv:2609.16786, ICRA 2026).** Optimal constrained excitation trajectories for UV ID. Threat to: the OED half. Differentiators: no consistency constraints, UQ, or logs per the abstract.
3. **CRB20/bluerov2-system-identification (GitHub, undated, 2 commits).** 11-family model comparison plus per-DOF selection in ROS 2. Threat to: "automated model selection" tooling claims. Differentiators: no constraints, no calibrated UQ, no data-quality module, no license.
4. **Palmer, Hatton, Hollinger (arXiv:2608.08356, Aug 2026).** Stochastic Lie-group PINN for UV dynamics with real harbor data. Threat to: geometry-consistent learned dynamics with uncertainty.
5. **Amer et al. (IJCNN 2025)** and **Jin et al. (2025, pH neural ODE)**. Threat to: structured-NN AUV modelling.
6. **"Deep physics for deep seas" (Ocean Eng. 2026)** and **PG-HyNet (JMSE 2026)**. PD-constrained PINN and hybrid identification of UUV hydrodynamics from closed-loop field data. Threat to: "physics-guided ID from operational closed-loop data". Read both in full before writing related work [authors UNVERIFIED].
7. **Hasan (2025, WyNDA)**, **USV SINDy (Applied Ocean Research 2025)**, **Hybrid MMG SINDy+LSTM (Ocean Eng. 2026)**. Threat to: sparse structure discovery for surface vessels.
8. **Fung, Fasel, Juniper (2024, Bayesian-SINDy with entropy for active learning)** and the **OED for UDEs** preprint (arXiv:2408.07143). Threat to: "information-optimal experiments for discovered or hybrid models" (domain-general, not marine).
9. **Cherenson & Panagou (CDC 2026, SI-OCP).** Multi-step online conformal coupled to tube MPC. Threat to: "calibrated UQ feeding robust MPC" (domain-general; quadcopter in simulation).

**Net positioning:** every component exists somewhere. What was not found in 2024-2026 marine work is their integration into one platform-agnostic pipeline, specifically:
- (i) global convex physically-consistent estimation with an explicit identifiability report,
- (ii) Fisher-based mining of manual or operational logs plus EIV/closed-loop handling,
- (iii) separated parametric and structural UQ with rollout-level calibrated coverage,
- (iv) a control-ready export evaluated by closed-loop performance,
all on ≥2 vehicle classes. Frame the contribution as this integration plus a validation protocol, not as any single new estimator.

Session note: the web-search budget ran out before sections 4c (DVL/lever arm), 5 (control allocation, Fossen handbook, ArduSub/PX4 tooling), and some 3d metrics could be verified; those items are marked. Re-verify them before citing.
