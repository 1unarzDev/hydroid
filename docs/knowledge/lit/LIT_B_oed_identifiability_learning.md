# LIT-B: Experiment design, identifiability, learned/amortized design

Strand B of the lit review for the marine-robot sysID / hydrodynamic-characterization study.
Compiled 2026-12-01. Sources checked by web search or by opening the arXiv/publisher page
this session, unless tagged.

Tags:
- **[UNVERIFIED]**: I could not check this one online this session, because the session's web-search
  budget ran out partway through. The citation is from memory and is believed correct, but check
  the venue, pages and DOI before citing.
- **[partial]**: the title and ID were checked, but some details (authors or venue) were not.

Relevance key: **R-OED** (design of experiments), **R-ID** (identifiability), **R-LOG** (identification
from operational or closed-loop logs), **R-GEN** (learned generalization across vehicles),
**R-STOP** (termination), **R-SAFE** (constrained or safe excitation), **R-MAR** (marine-specific).

---

## 1. Classical optimal input design for (nonlinear) dynamical sysID

**Mehra, R.K. (1974).** "Optimal input signals for parameter estimation in dynamic systems: survey and new results." *IEEE TAC* 19(6):753-768. doi:10.1109/TAC.1974.1100701.
Foundational survey. It derives the Fisher information matrix (FIM) for MIMO systems with process noise and frames input design as optimizing a scalar function of the FIM under power constraints.
Relevance: R-OED. This is the canonical root citation for FIM-based input design.

**Goodwin, G.C. & Payne, R.L. (1977).** *Dynamic System Identification: Experiment Design and Data Analysis.* Academic Press. [UNVERIFIED]
The standard text for D-, A- and E-optimal design in system identification, including frequency-domain design and constraints on input and output power.
Relevance: R-OED. This is where the criteria and asymptotic-covariance arguments come from.

**Pronzato, L. & Pázman, A. (2013).** *Design of Experiments in Nonlinear Models: Asymptotic Normality, Optimality Criteria and Small-Sample Properties.* Springer Lecture Notes in Statistics 212. [UNVERIFIED]
A rigorous treatment of local, average (Bayesian) and maximin design for nonlinear models, and of where FIM asymptotics break down at small sample sizes.
Relevance: R-OED, R-STOP. Our pool experiments are short, so small-sample validity is a real issue for any claim that "FIM-optimal implies best".

**Schroeder, M.R. (1970).** "Synthesis of low-peak-factor signals and binary sequences with low autocorrelation." *IEEE Trans. Inf. Theory* 16(1):85-89. doi:10.1109/TIT.1970.1054411.
The source of the Schroeder-phase multisine, which gives low crest factor for a prescribed power spectrum.
Relevance: R-OED, R-SAFE. Low crest factor means more excitation energy per unit of peak excursion, which is exactly the trade-off in a small pool.

**Klein, V. & Morelli, E.A. (2006).** *Aircraft System Identification: Theory and Practice.* AIAA Education Series. A 2nd edition was published by Sunflyte (2016). [partial: confirmed via citing works]
The flight-test reference for input design (doublets, 3-2-1-1, multisines), equation-error and output-error estimation, and data compatibility.
Relevance: R-OED. This is the practical playbook our "conventional" arm should copy.

**Morelli, E.A.: orthogonal phase-optimized multisines.** The original is Morelli (2003), "Multiple input design for real-time parameter estimation in the frequency domain," IFAC SYSID 2003 [UNVERIFIED venue]. See also Morelli (2021), "Practical aspects of multiple-input design for aircraft system identification flight tests," AIAA Aviation, doi:10.2514/6.2021-2795, and Morelli & Grauer (2023), "Advances in aircraft system identification at NASA Langley," *J. Aircraft* [partial].
Each input channel gets disjoint harmonics, so all channels can be excited at once and stay mutually orthogonal. The phases are optimized for minimum relative peak factor, which keeps the vehicle near its trim point. The designs are implemented in SIDPAC (`mkmsswp.m`).
Relevance: R-OED, R-SAFE. **This is a must-have baseline.** It is cheap, model-free and space-economical, and it carries straight over to multi-thruster ROVs and ASVs.

**Octocopter hover sysID with full-harmonic orthogonal multisines (arXiv 2609.29832, 2026).** [partial: title only]
Shows the Morelli design carrying over from aircraft to a multirotor.
Relevance: R-OED. This is cross-domain evidence that orthogonal multisines work for hovering, thruster-driven vehicles, which are the closest aerial analogue to ROVs.

**Swevers, J., Ganseman, C., Tükel, D.B., De Schutter, J., Van Brussel, H. (1997).** "Optimal robot excitation and identification." *IEEE T-RA* 13(5):730-740.
Uses periodic finite-Fourier-series excitation trajectories and maximum-likelihood estimation. The design criterion is based on the FIM or the condition number, under joint limits.
Relevance: R-OED, R-SAFE. Periodic trajectories allow averaging over periods and noise estimation. This is the template for designs that respect workspace limits.

**Gautier, M. & Khalil, W. (1992).** "Exciting trajectories for the identification of base inertial parameters of robots." *IJRR* 11(4). [UNVERIFIED]
Introduces the base (identifiable) parameter set and condition-number-based excitation.
Relevance: R-ID, R-OED. The "base parameters" idea is the robotics version of reparameterizing so that only identifiable combinations are estimated.

**Bonnet, V., Fraisse, P., Crosnier, A., Gautier, M., González, A., Venture, G. (2016).** "Optimal exciting dance for identifying inertial parameters of an anthropomorphic structure." *IEEE T-RO* 32(4):823-836.
Combines a new excitation criterion with a quadratic program, a decomposition into subproblems, and constrained trajectories, all on a floating-base system.
Relevance: R-OED, R-SAFE. It is a floating-base system with balance constraints, which makes it structurally similar to a vehicle with stopping constraints.

**Ayusawa, K., Rioux, A., Yoshida, E., Venture, G., Gautier, M. (2017).** "Generating persistently exciting trajectory based on condition number optimization." ICRA 2017, pp. 6518-6524. (Checked via a reference list.)
**Rackl, W., Lampariello, R., Hirzinger, G. (2012).** "Robot excitation trajectories for dynamic parameter estimation using optimized B-splines." ICRA 2012, pp. 2042-2047. (Checked via a reference list.)
Relevance: R-OED. These are the B-spline and condition-number design variants. Panetsos 2026 (below) applies this family to an underwater vehicle.

**Gevers, M., Bazanella, A.S., Bombois, X., Miskovic, L. (2009).** "Identification and the information matrix: how to get just sufficiently rich?" *IEEE TAC* 54(12):2828-2840. doi:10.1109/TAC.2009.2034199.
Gives the minimum input richness needed for a nonsingular FIM, for arbitrary model structures, including closed loop.
Relevance: R-ID, R-LOG. It provides a formal test for whether a log contains enough excitation.

### 1b. Applications-oriented design, least-costly design, and MPC with excitation (dual control)

**Annergren, M., Larsson, C.A., Hjalmarsson, H., Bombois, X., Wahlberg, B. (2017).** "Application-oriented input design in system identification: optimal input design for control." *IEEE Control Systems Magazine* 37(2):31-56. doi:10.1109/MCS.2016.2643243.
Design the experiment so that the model is just good enough for the intended application. The required accuracy is stated as an "application set" or ellipsoid, and the experiment is the least-costly one that reaches it. Mostly convex and LTI. The MOOSE2 toolbox implements it (Annergren & Larsson, *SoftwareX* 5:96-100, 2016).
Relevance: R-OED, R-STOP. **This is the conceptual basis for "control-ready, knows when to stop":** stop when the uncertainty set fits inside the application set. We should borrow this framing explicitly.

**Larsson, C.A., Annergren, M., Hjalmarsson, H., Rojas, C.R., Bombois, X., Mesbah, A., Modén, P.E. (2013).** "Model predictive control with integrated experiment design for output error systems." ECC 2013, pp. 3790-3795.
**Larsson, C.A., Rojas, C.R., Bombois, X., Hjalmarsson, H. (2015).** "Experimental evaluation of model predictive control with excitation (MPC-X) on an industrial depropanizer." *J. Process Control* 31:1-16. doi:10.1016/j.jprocont.2015.03.011.
Add an excitation constraint, stated as an application ellipsoid, to an MPC. The plant keeps operating while it generates informative data.
Relevance: R-OED, R-SAFE, R-LOG. This is the closest classical analogue to "excite while respecting state constraints", and it was demonstrated on industrial hardware.

**Bombois, X., Scorletti, G., Gevers, M., Van den Hof, P.M.J., Hildebrand, R. (2006).** "Least costly identification experiment for control." *Automatica* 42(10). [UNVERIFIED]
Find the minimum-cost experiment, measured in input or output power, that still guarantees robust control performance.
Relevance: R-OED, R-STOP.

**Mesbah, A. (2018).** "Stochastic model predictive control with active uncertainty learning: a survey on dual control." *Annual Reviews in Control* 45. [UNVERIFIED]
A survey of implicit and explicit dual control (Feldbaum) and of tractable approximations.
Relevance: R-OED, R-SAFE. Use it to frame the trade-off between exploration and safety.

**Liu, D. & Khosravi, M. (2026).** "Safe performance-aware online input design (SPOID)." arXiv:2611.12822.
Dual-control-inspired online excitation of uncertain linear systems. Bayesian uncertainty updates, high-probability safety constraints, and no informative initial data needed.
Relevance: R-SAFE, R-OED. This is a very recent safe online design for linear systems. It lacks nonlinear hydrodynamics, spatial bounds and stopping.

**Wang, Y., Rapisarda, P., Lu, J., Liu, Y. (2026).** "Active informativity: online input design for data-driven control." arXiv:2609.37683.
Online input design inside the data-informativity (LMI/QMI) framework. Inputs are chosen so that data quality never decreases.
Relevance: R-OED, R-STOP. "Informativity reached" gives a natural stopping certificate, but only for LTI systems.

**Liu, Y., Kiss, M., Tóth, R., Schoukens, M. (2025).** "On space-filling input design for nonlinear dynamic model learning: a Gaussian process approach." *IEEE L-CSS*, doi:10.1109/LCSYS.2025.3582509. arXiv:2502.17042.
Uses GP posterior variance over the joint input-state space for offline space-filling design. A third-party summary says it beats Schroeder multisines on state-space coverage.
Relevance: R-OED. **This is a strong baseline for nonparametric (learned-residual) models**: it targets coverage of a region of interest rather than parameter variance. Related titles: arXiv 2504.02653 and 2605.02517 ("least costly space-filling"), and 2611.34712 [partial: titles only].

## 1c. Safe active learning of dynamics, and boundary-respecting exploration

**Schreiter, J., Nguyen-Tuong, D., Eberts, M., Bischoff, B., Markert, H., Toussaint, M. (2015).** "Safe exploration for active learning with Gaussian processes." ECML-PKDD, LNCS 9284:133-149. doi:10.1007/978-3-319-23461-8_9.
A GP classifier learns where it is safe to measure, and a differential-entropy criterion picks the next point. This is the original safe active learning paper.
Relevance: R-SAFE.

**Buisson-Fenet, M., Solowjow, F., Trimpe, S. (2020).** "Actively learning Gaussian process dynamics." L4DC, PMLR 120:5-15.
Information-theoretic active learning of GP dynamics that respects the reachability imposed by the system dynamics. Jointly optimizing the control sequence beats greedy or myopic exploration.
Relevance: R-OED, R-SAFE. **This is the reference baseline for receding-horizon active sysID of nonparametric dynamics.**

**Capone, A., Noske, G., Umlauft, J., Beckers, T., Lederer, A., Hirche, S. (2020).** "Localized active learning of Gaussian process state space models." L4DC, PMLR 120:490-499. arXiv:2005.02191.
LocAL steers the system to the most informative points inside a bounded subset of state-action space. (This is the "Lederer" item in the brief.)
Relevance: R-SAFE, R-OED. "Bounded region of interest" maps directly onto "the pool envelope".

**Yu, H.S.A., et al. (2021).** "Active learning in Gaussian process state space model." arXiv:2108.00819 (ECML 2021). [partial]
Active learning when the latent states are not measured.
Relevance: R-ID. Relevant to the case with no velocity measurement (no DVL).

**Koller, T., Berkenkamp, F., Turchetta, M., Krause, A. (2018).** "Learning-based model predictive control for safe exploration." CDC 2018, pp. 6059-6066. doi:10.1109/CDC.2018.8619572. The extended version is arXiv:1906.12189.
SafeMPC with a GP model and a high-probability guarantee that a feasible return trajectory to a safe set always exists.
Relevance: R-SAFE. **"Always keep a feasible stopping or return trajectory" is exactly the stopping-distance constraint** for a vehicle that coasts in a pool.

**Berkenkamp, F., Turchetta, M., Schoellig, A., Krause, A. (2017).** "Safe model-based reinforcement learning with stability guarantees." NeurIPS. [UNVERIFIED]
Expands a region of attraction safely using Lyapunov functions and GPs.
Relevance: R-SAFE.

**Li, C.-Y., Toussaint, M., Rakitsch, B., Zimmer, C. (2026).** "Amortized safe active learning for real-time data acquisition: pretrained neural policies from simulated nonparametric functions." AISTATS 2026. arXiv:2501.15458.
Pretrains a neural active-learning policy on functions sampled from GPs. At run time it chooses informative, safe queries in a single forward pass. Baselines include DAD and PFN-based active learning.
Relevance: R-SAFE, R-GEN. **This is the nearest existing "amortized + safe" design policy.** It is not for dynamical trajectories and is not conditioned on morphology.

---

## 2. Bayesian / sequential OED and amortized design policies

**Rainforth, T., Foster, A., Ivanova, D.R., Bickford Smith, F. (2023/24).** "Modern Bayesian experimental design." arXiv:2302.14545 (published in *Statistical Science* 2024 [UNVERIFIED venue]).
The reference review of expected information gain (EIG) estimators, variational bounds and policy-based design.
Relevance: R-OED. Cite it for the definitions.

**Huan, X., Jagalur, J., Marzouk, Y. (2024).** "Optimal experimental design: formulations and computations." *Acta Numerica*. [UNVERIFIED]
A broad review covering sequential OED as dynamic programming and policy-gradient methods.
Relevance: R-OED.

**Foster, A., Ivanova, D.R., Malik, I., Rainforth, T. (2021).** "Deep Adaptive Design: amortizing sequential Bayesian experimental design." ICML, PMLR 139:3384-3395. arXiv:2103.02438.
Trains a policy network offline on the sPCE lower bound of total EIG, so each design takes one forward pass at run time. Requires a differentiable likelihood and a continuous design space.
Relevance: R-OED, R-GEN. **This is the core template for "amortized design".**

**Ivanova, D.R., Foster, A., Kleinegesse, S., Gutmann, M.U., Rainforth, T. (2021).** "Implicit Deep Adaptive Design (iDAD)." NeurIPS 34:25785-25798. arXiv:2111.02329.
Extends DAD to simulator-only (likelihood-free) models.
Relevance: R-OED. Our hydrodynamic simulators may be implicit (CFD-in-the-loop, stochastic disturbances), and iDAD covers that case.

**Blau, T., Bonilla, E.V., Chades, I., Dezfouli, A. (2022).** "Optimizing sequential experimental design with deep reinforcement learning." ICML, PMLR 162:2107-2128. arXiv:2202.00821.
Casts sequential BOED as an MDP and solves it with deep RL. Handles discrete or non-differentiable designs.
Relevance: R-OED. The RL route is the natural one when the "design" is a thruster command subject to hard constraints.

**Lim, V., Novoseller, E., Ichnowski, J., Huang, H., Goldberg, K. (2022).** "Policy-based Bayesian experimental design for non-differentiable implicit models (RL-DAD)." arXiv:2203.04272.
Note that the authors are the Berkeley/Goldberg group, not Rainforth's.
Relevance: R-OED. It comes from a robotics group.

**Blau, T., Chades, I., Dezfouli, A., Steinberg, D., Bonilla, E.V. (2023).** "Statistically efficient Bayesian sequential experiment design via RL with cross-entropy estimators." arXiv:2305.18435. [partial]

**Hedman, M., Ivanova, D.R., Guan, C., Rainforth, T. (2025).** "Step-DAD: semi-amortized policy-based Bayesian experimental design." ICML, PMLR 267:22904-22923. arXiv:2507.14057.
Fine-tunes the amortized policy partway through an experiment on the data collected so far. The paper's motivation is explicitly that fixed amortized policies fail when real data deviate from the training conditions.
Relevance: R-GEN. **This is direct evidence for "amortize, then adapt per instance"**, and a likely winning hybrid.

**Guo, Y., Huang, D., Zhang, X., Katt, S., Kaski, S., Bharti, A. (2026).** "Constrained Bayesian experimental design via online planning (COPEx)." ICML 2026. arXiv:2605.26990. Code: github.com/yujiag21/COPEx.
Semi-amortized. An amortized policy proposes designs for an online scenario-tree lookahead that enforces budget and design-dependent feasibility constraints. Its stated motivating example is "physical systems such as robots can only move gradually."
Relevance: R-OED, R-SAFE. **This is the closest ML-side novelty threat to constrained-space OED.** It is generic: no vehicle dynamics, no stopping distances, no closed-loop safety.

**Zhao, Z., Huang, D., Wen, X., Kaski, S. (2026).** "Amortized Bayesian experimental design with in-context knowledge conditioning (IMBUE)." arXiv:2611.11512.
A Transformer design policy that accepts deployment-time priors and previous experiment instances in context, without retraining. Identifies a failure mode of runtime conditioning in amortized BED.
Relevance: R-GEN. **This is the mechanism for "condition the design policy on the vehicle".** Today it is not conditioned on morphology or geometry.

**Huang, D., et al. (2024).** "Amortized Bayesian experimental design for decision-making." NeurIPS 2024. arXiv:2411.02064. [partial]
Amortized design aimed at downstream decision utility rather than parameter EIG.
Relevance: R-OED, R-STOP. "Control-ready" is a decision-oriented utility, so this is the amortized analogue of Annergren 2017.

**PASOA: particle-based Bayesian optimal adaptive design.** arXiv:2402.07160 [partial: title only].
A non-amortized SMC (sequential Monte Carlo) sequential design method.
Relevance: a strong per-instance baseline for sequential BOED.

**Shen, W., Huan, X., et al.** "Variational sequential optimal experimental design using reinforcement learning." arXiv:2306.10430 [partial].
**"Sequential Bayesian OED in infinite dimensions via policy-gradient RL."** arXiv:2601.05868 [partial: title only].

**Nyaupane, R. & Bhupatiraju, A. (2026).** "When does feedback help? Auditing learned voltage-clamp experimental design." NeurIPS 2026 AgenticLS workshop. arXiv:2610.27632.
An audit of learned design policies. Five recurrent policies collapsed to repeating one fixed protocol, masking the observed signal changed no decision, and a correctly specified Bayesian design tied the learned policies. The lesson: a learned controller can beat a misspecified planner without using feedback at all.
Relevance: R-GEN. **This sets audit requirements for our study.** Any "learned adaptive design wins" claim must include (i) a best-fixed-protocol control, (ii) an observation-masking ablation and (iii) a correctly specified Bayesian reference.

**TestBED: an open-source toolkit for Bayesian experimental design.** arXiv:2611.06633 [partial: title only]. Possibly usable as baseline infrastructure.

**Transition-constrained Bayesian optimization via MDPs.** arXiv:2402.08406 [partial: title only].
Design under movement constraints: the next query must be reachable from the current one.
Relevance: R-SAFE. Maps onto pool repositioning cost.

### 2b. Stopping rules, sequential termination, and information sufficiency

Note: the web-search budget ran out before this subsection could be checked. The items below are from memory.
- **Application-set stopping** (Annergren 2017; Bombois 2006, above). Stop when the confidence ellipsoid fits inside the set of models that achieve the required control performance. Verified source; this is the most defensible "control-ready" rule.
- **Sequential-analysis and optimal-stopping framing.** Wald's sequential probability ratio test (SPRT), and Bayesian sequential design as dynamic programming with a cost per observation (DeGroot, *Optimal Statistical Decisions*, 1970). [UNVERIFIED]
- **Cramér-Rao / FIM-based stopping.** Stop when the predicted relative standard deviation of each control-relevant parameter, from the inverse FIM, falls below a threshold. This is standard practice in flight-test data-sufficiency checks (Klein & Morelli 2006, ch. on data analysis). [partial]
- **Active-learning stopping criteria.** Examples: Vlachos (2008), confidence-based stopping (*Computer Speech & Language*); Bloodgood & Vijay-Shanker (2009), stabilizing predictions; Ishibashi & Hino (2020), stopping based on generalization bounds (AISTATS). [UNVERIFIED, all three]
- **Data-informativity certificates** (Wang et al. 2026, above). Stop once data are informative for the control task (LTI only).
- **Gap.** No source found gives a stopping rule for sequential, constrained, nonlinear sysID that is calibrated against a downstream control metric, or one that accounts for the cost of resetting or repositioning in a confined space. See section 6(a).

---

## 3. Identifiability

### 3a. Structural (a priori) identifiability: tools

**Bellu, G., Saccomani, M.P., Audoly, S., D'Angiò, L. (2007).** "DAISY: a new software tool to test global identifiability of biological and physiological systems." *Comput. Methods Programs Biomed.* 88(1):52-61. doi:10.1016/j.cmpb.2007.07.002.
Uses differential algebra and input-output equations. Handles rational ODEs.
Relevance: R-ID. Rational only; |u|u drag terms need to be rewritten in polynomial form.

**Hong, H., Ovchinnikov, A., Pogudin, G., Yap, C. (2019).** "SIAN: software for structural identifiability analysis of ODE models." *Bioinformatics* 35(16):2873-2874. doi:10.1093/bioinformatics/bty1069.
Checks global identifiability parameter by parameter. Written in Maple.

**Dong, R., Goodbrake, C., Harrington, H.A., Pogudin, G. (2023).** "Differential elimination for dynamical models via projections with applications to structural identifiability." *SIAM J. Appl. Algebra Geom.* 7(1):194-235. doi:10.1137/22M1469067. This is the paper behind **StructuralIdentifiability.jl** (SciML).
Local and global identifiability, identifiable functions of parameters (the combinations to reparameterize into), and discrete-time local checks.
Relevance: R-ID. **This is the practical tool to run on the Fossen 6-DOF model family.** Its output of identifiable functions directly supports automated reparameterization.

**Villaverde, A.F., Barreiro, A., Papachristodoulou, A. (2016).** "Structural identifiability of dynamic systems biology models." *PLoS Comput. Biol.* 12(10):e1005153. doi:10.1371/journal.pcbi.1005153. This is the **STRIKE-GOLDD** toolbox (note the spelling: not "GOLDI").
Treats parameters as constant states and runs an observability rank test with Lie derivatives. It covers parameter identifiability and state observability together, handles non-rational models, and finds symmetries for automatic reparameterization. Version 4.0: Díaz-Seoane et al. (2023). A Python port, StrikePy, exists.
Relevance: R-ID. **Best fit for the question "no DVL velocity: are the states and the parameters still jointly recoverable?"** Abs/sign drag terms fit its non-rational support. Main limitation: it gives local results only.

### 3b. Practical identifiability, sloppiness, and subset selection

**Raue, A., Kreutz, C., Maiwald, T., Bachmann, J., Schilling, M., Klingmüller, U., Timmer, J. (2009).** "Structural and practical identifiability analysis of partially observed dynamical models by exploiting the profile likelihood." *Bioinformatics* 25(15):1923-1929. doi:10.1093/bioinformatics/btp358.
A flat profile means structural non-identifiability; a profile that flattens out means practical non-identifiability. Profiles also give finite-sample confidence intervals.
Relevance: R-ID, R-STOP. Profile-likelihood confidence intervals are a better stopping signal than FIM intervals for short pool runs. Related: Wieland et al. (2021), "On structural and practical identifiability," arXiv:2102.05100, which argues the structural problem is largely solved and the practical one is not.

**Brun, R., Reichert, P., Künsch, H.R. (2001).** "Practical identifiability analysis of large environmental simulation models." *Water Resour. Res.* 37(4):1015-1030. doi:10.1029/2000WR900350.
Sensitivity ranking plus a collinearity index γ for every parameter subset. γ above roughly 15-20 means the subset is poorly identifiable. Implemented in the R package FME.
Relevance: R-ID. **A cheap, automatable subset-selection rule** for deciding which hydrodynamic coefficients to fit and which to fix or merge.

**Gutenkunst, R.N., Waterfall, J.J., Casey, F.P., Brown, K.S., Myers, C.R., Sethna, J.P. (2007).** "Universally sloppy parameter sensitivities in systems biology models." *PLoS Comput. Biol.* 3(10):e189. doi:10.1371/journal.pcbi.0030189.
In all 17 models studied, the FIM eigenvalues are spread roughly evenly over many decades. Predictions can be well constrained even when individual parameters are not.
**Transtrum, M.K., Machta, B.B., Brown, K.S., Daniels, B.C., Myers, C.R., Sethna, J.P. (2015).** "Perspective: sloppiness and emergent theories in physics, biology, and beyond." *J. Chem. Phys.* 143:010901. doi:10.1063/1.4923066.
The information-geometry view, including the manifold-boundary approximation for model reduction.
Relevance: R-ID, R-STOP. **This argues for stopping on prediction or control uncertainty, not on parameter uncertainty.** Related title: "The limitations of model-based experimental design and parameter estimation in sloppy systems," arXiv:1602.05135 [partial].

### 3c. Marine-specific identifiability

**Luo, W., et al. (2016).** "Parameter identifiability of ship manoeuvring modeling using system identification." *Math. Probl. Eng.* doi:10.1155/2016/8909170. See also "Measures to diminish the parameter drift in the modeling of ship manoeuvring using system identification," *Applied Ocean Research* (S0141118716303881).
"Parameter drift" (cancellation between coefficients) in Abkowitz-type models is caused by multicollinearity. The proposed fixes are difference methods and added signals.
Relevance: R-ID, R-MAR. This is the classic marine evidence that large polynomial hydrodynamic models are practically unidentifiable from typical maneuvers.

**"Regularized machine learning for system identification of ship free-running manoeuvres from CFD-based synthetic data" (2026).** arXiv:2606.17121.
A reduced coefficient set extrapolates better from one maneuver. The full set does better when several maneuvers are available. Ridge regression is preferred over Lasso. Uses VIF (variance inflation factor) diagnostics. Coefficients converge after about four zig-zag overshoots.
Relevance: R-ID, R-MAR, R-STOP. **It shows that model order should depend on how rich the excitation is**, which argues for adapting model structure to excitation.

**Ljungberg, F., Linder, J., Enqvist, M., Tervo, K. (2022).** "Experiment design for identification of marine models." arXiv:2210.05496. [venue not confirmed]
Chooses the most informative combination from a dictionary of sub-experiments, for an instrumental-variable (IV) estimator on second-order modulus models, then stitches the chosen sub-experiments into one feasible motion plan. Tested on a model ship and on a full-scale vessel.
Relevance: R-OED, R-MAR, R-SAFE. **This is the prior work that already joins information-optimal design with motion planning for vessels.** It is a must-cite and a must-compare.

**Panetsos, F. & Kyriakopoulos, K.J. (2026).** "Optimal excitation trajectories for system identification of underwater vehicles." Accepted to ICRA 2026. arXiv:2609.16786.
Uses Bézier-curve trajectories that minimize the condition number of the least-squares regressor. Constraints cover pose (stay inside the tank), velocity, acceleration and C² continuity, all through the convex-hull property. Coupled 4-DOF model (surge, sway, heave, yaw). Hardware: a VideoRay Defender in a lab tank, positioned by an ArUco board and downward camera. Validated on unseen trajectories and teleoperation.
What it does not cover: no information-theoretic criterion, no uncertainty quantification or stopping, no explicit stopping-distance or disturbance handling, one vehicle only, no learned generalization.
Relevance: R-OED, R-SAFE, R-MAR. **This is the closest direct novelty threat for "space-constrained optimal excitation of a UV".** It is also a ready-made per-vehicle baseline.

**Karras, G.C., Marantos, P., Bechlioulis, C.P., Kyriakopoulos, K.J. (2019).** "Unsupervised online system identification for underwater robotic vehicles." *IEEE JOE* 44(3):642-663. (Checked via a reference list.)
Online recursive least squares for a 4-DOF vehicle with open-loop periodic and step inputs, plus collision avoidance inside a constrained tank.
Relevance: R-SAFE, R-MAR. **Prior art for automated identification inside a tank with boundary avoidance.**

**Martin, S.C. & Whitcomb, L.L. (2014).** "Experimental identification of six-degree-of-freedom coupled dynamic plant models for underwater robot vehicles." *IEEE JOE* 39(4):662-671. (Checked via a reference list.)
Relevance: R-MAR. A 6-DOF coupled baseline using least squares and total least squares, with excitation that is closed-loop for translation and open-loop for rotation.

**Nouri, N.M., et al. (2018).** A-optimal APRBS (amplitude-modulated PRBS) design for AUV hydrodynamic derivatives. Also "Robust input design for nonlinear dynamic modeling of AUV," *ISA Transactions* (2017), S0019057817302288. [partial: authors and venue details not confirmed]
Relevance: R-OED, R-MAR. A-optimal and robust (parameter-insensitive) input design for AUVs already exists, but it is offline and per vehicle.

**AUV observability without DVL.** No paper was found that formally analyzes the joint observability and identifiability of hydrodynamic coefficients in an augmented-state filter without DVL velocity (search 2026-12-01). The evidence is indirect:
- *JMSE* 13(2):276 (2025) reports convergence problems with an augmented-state EKF and works around them by excluding horizontal position.
- Zhou, Gezer, Zhao, McConnell, Yuan (2026), "Learning-based system identification for DVL-constrained AUV localization," arXiv:2611.25854 (IEEE JOE), learns velocities from dynamics-motivated inputs.
Relevance: R-ID, R-MAR. **This is a real gap.** See section 6(a).

**Other marine sysID context.** These overlap with other strands and are listed only for completeness:
- Sheltraw, Lazouski, Ghaffari, Papalia (2026), "Sim-to-real RL for ASVs using SysID," arXiv:2610.12202 (submitted to ICRA 2027). Initializes from CAD plus a BEM solver, then refines with CMA-ES on short field trajectories, on a BlueBoat.
- "Physics-informed identification of marine vehicle dynamics using hydrodynamic dictionary library-inspired adaptive regression," *Ocean Eng.* 2024 (S0029801824003500) [partial]. Validated on ship and AUV data, so it is cross-platform.
- "Localization-free system identification for underwater vehicles using a universal adaptive stabilizer," *Ocean Eng.* 2023 (S0029801823003979) [partial].
- "Uncertainty-aware adaptive dynamics for UVMS," arXiv:2603.06548 [partial]. Moving-horizon estimation (MHE) of parameters with uncertainty.

### 3d. Closed-loop identifiability (identification from operational logs)

**Forssell, U. & Ljung, L. (1999).** "Closed-loop identification revisited." *Automatica* 35(7):1215-1241. doi:10.1016/S0005-1098(99)00022-9.
Unifies the direct, indirect and joint input-output approaches. Indirect methods turn out to be direct methods whose noise model contains the regulator. The direct prediction-error method is consistent if the noise model is correct, and is biased otherwise because input and noise are correlated through feedback.
Relevance: R-LOG. **This is the formal basis for identifying from manual or autopilot logs.** With an autopilot, the regulator correlates input and noise, so open-loop least squares on logs is biased unless there is an external reference excitation or an IV or noise model.

**Gustavsson, I., Ljung, L., Söderström, T. (1977).** "Identification of processes in closed loop: identifiability and accuracy aspects." *Automatica* 13. doi:10.1016/0005-1098(77)90009-7.
The classic statement that a simple, noise-free linear feedback law can destroy identifiability unless there is external excitation or the controller switches.
Relevance: R-LOG. **This implies a concrete log-qualification test:** check whether the controller was switching, the setpoint excitation, and operator dither.

**Ljung, L. (1999).** *System Identification: Theory for the User*, 2nd ed. Prentice Hall. [UNVERIFIED]
Relevance: the general reference for prediction-error methods, informative experiments, and closed loop.

**Gevers et al. (2009).** Listed above. Gives richness conditions that also hold in closed loop.

---

## 4. Learned generalization of identification across systems

### 4a. In-context / meta sysID (class models)

**Forgione, M., Pura, F., Piga, D. (2023).** "From system models to class models: an in-context learning paradigm." *IEEE L-CSS* 7:3513-3518. doi:10.1109/LCSYS.2023.3335036. arXiv:2308.13380.
A Transformer meta-model trained on an unbounded stream of simulated systems drawn from a prior (LTI, Wiener-Hammerstein). Given a context window of input/output data, it predicts or simulates a new system without any per-system fitting. Baseline: n4sid fitted per system.
Relevance: R-GEN. **This is the canonical "learned class model".** It is the direct form of our key question.

**Piga, D., Pura, F., Forgione, M. (2024).** "On the adaptation of in-context learners for system identification." IFAC SYSID 2024. arXiv:2312.04083.
Shows some generalization to unseen classes by interpolating between classes, and shows that fine-tuning is needed for systems outside the class.

**Rufolo, M., Piga, D., Maroni, G., Forgione, M. (2024).** "Enhanced Transformer architecture for in-context learning of dynamical systems." arXiv:2410.03291.
A probabilistic formulation with recurrent patching for long contexts.

**Rufolo, Piga, Pura, Forgione [author list partial] (2026).** "In-context learning for system identification: probabilistic formulation, long-sequence handling, and benchmark validation." *Automatica* (in press). arXiv:2610.13411.
The authors state that the meta-model complements classical sysID rather than replacing it. Competitive on an out-of-distribution benchmark.
Relevance: R-GEN. **This is the field's own position: complement, not replacement.**

**Rufolo, M., Piga, D., Forgione, M. (2025).** "Distributionally robust minimization in meta-learning for system identification." arXiv:2506.18074.
Optimizes the tail (worst-task) loss to reduce failures in and out of distribution.
Relevance: R-GEN. Implies that average-case meta-learning has bad tails, which matters for safety-critical vehicles.

**Busetto, R., Breschi, V., Forgione, M., Piga, D., Formentin, S. (2024/25).** "One controller to rule them all." arXiv:2411.06482 (PMLR 2025 [venue partial]).
An in-context model-reference controller for a whole class of systems. The authors note that per-system oracles still perform better.
Relevance: R-GEN. **Direct evidence that per-instance optimization still beats the class model on performance.**

**Bianchi Bazzi, M., Shahid, A.A., Agia, C., Alora, J., Forgione, M., Piga, D., Braghin, F., Pavone, M., Roveda, L. (2024).** "RoboMorph: in-context meta-learning for robot dynamics modeling." arXiv:2409.11815.
A Transformer meta-model of Franka arm dynamics. The authors themselves say that generalizing across control-action types is "structurally unfeasible" for a black-box model, and that fine-tuning helps.
Relevance: R-GEN. **Evidence against pure black-box generalization.**

**Moroncelli, A., Rufolo, M., Aydin, G.C., Shahid, A.A., Roveda, L. (2026).** "Diffusion sequence models for generative in-context meta-learning of robot dynamics." arXiv:2604.13366.
Diffusion meta-models are much more robust than a Transformer under distribution shift. Inpainting works best.
Relevance: R-GEN. Points to generative or probabilistic meta-models for out-of-distribution robustness and calibrated uncertainty.

**Liu, S., Zhang, X., Huang, P., Han, W., Lyu, Y., Xu, M., Zhao, D. (2024/25).** "Dynamics as prompts: in-context learning for sim-to-real system identification (CAPTURE)." arXiv:2410.20357.
A causal Transformer iteratively proposes simulator parameters from the history of sim and real rollouts.
Relevance: R-GEN. An amortized replacement for sim-parameter search (CMA-ES or BayesSim style). It is a natural template for "learned optimizer of physical parameters".

**Jian, T., Dai, T., Yu, T. (2026).** "Learning nonlinear systems in-context: from synthetic data to real-world motor control." arXiv:2602.07173.
Pretrained on synthetic linear and nonlinear systems, it generalizes to real motors from a few examples.
Relevance: R-GEN. A real-hardware demonstration that synthetic-prior pretraining works, but only for low-dimensional actuators.

### 4b. Foundation models for dynamics and time series used for sysID

**Won, H.-I. (2026).** "Attenuated in-context identification in time-series foundation models: diagnosis under counterfactual inputs and repair by synthetic forced-system fine-tuning." arXiv:2610.08118.
Through their default interfaces, TimesFM-2.5 and TabPFN-TS ignore input dynamics (they respond memorylessly). Chronos-2 captures only 0.33-0.80 of the true input effect. On the measured Wiener-Hammerstein benchmark, NARX (0.125) and ARX/OE (0.175-0.184) beat every foundation model, including fine-tuned ones (0.18-0.20). Classical identification also won on Silverbox and on the author's rig.
Relevance: R-GEN. **The strongest current evidence that per-system classical identification beats general foundation models on real forced systems.** Must-cite.

**"On foundation models for dynamical systems from purely synthetic data" (2024/25).** arXiv:2412.00395 [authors partial].
Pretrained on smooth random (RKHS) dynamics. Zero-shot performance on real hardware was not competitive because pretraining used no inputs (u ≡ 0).
Relevance: R-GEN. Shows that how well the synthetic prior matches reality, for example whether it includes forcing, decides transfer.

**Holtmann, T., Stenger, D., Posada-Moreno, A., Solowjow, F., Trimpe, S. (2025).** "Sailing towards zero-shot state estimation using foundation models combined with a UKF (FM-UKF)." CDC 2025. arXiv:2509.04213.
Pairs a Transformer dynamics prior with analytic sensor models in a UKF. Released a container-ship benchmark with 400k trajectories across 1000 parametrizations.
Relevance: R-GEN, R-MAR. **This is the only marine-vessel zero-shot dynamics foundation model found.** Its benchmark could serve as a test bed. It does not do experiment design.

**Other zero-shot ODE and dynamical-system models:**
- FIM-ODE, arXiv:2602.08733 (ICML 2026) [partial].
- DynaMix, arXiv:2505.13192 [partial].
- DynaBase, arXiv:2607.14937 [partial]. Shows that a two-parameter nearest-neighbour recurrence competes with these foundation models, which suggests some benchmarks are easy.
Relevance: R-GEN. These are mostly autonomous (unforced) systems, so they do not apply directly to thruster-driven vehicles.

### 4c. Adaptation priors and physics-informed meta-learning

**Harrison, J., Sharma, A., Pavone, M. (2018).** "Meta-learning priors for efficient online Bayesian regression (ALPaCA)." WAFR 2018. arXiv:1807.08912. doi:10.1007/978-3-030-44051-0_19.
Meta-learns a feature basis offline; online it does closed-form Bayesian linear regression on the last layer, which gives calibrated posteriors.
Relevance: R-GEN, R-STOP. **This is the natural "learned prior + per-vehicle Bayesian update" baseline.** Its posterior also gives a stopping signal.

**O'Connell, M., Shi, G., Shi, X., Azizzadenesheli, K., Anandkumar, A., Yue, Y., Chung, S.-J. (2022).** "Neural-Fly enables rapid learning for agile flight in strong winds." *Science Robotics* 7(66):eabm6597. doi:10.1126/scirobotics.abm6597. Code is public.
DAIML learns a wind-invariant basis from 12 minutes of flight; online, an adaptive law with exponential-stability guarantees mixes the basis elements linearly.
Relevance: R-GEN. **The best-validated example of "learned representation + online linear adaptation".** Its generalization is across conditions (wind), not across vehicles.

**Kumar, A., Fu, Z., Pathak, D., Malik, J. (2021).** "RMA: Rapid Motor Adaptation for legged robots." RSS 2021. doi:10.15607/RSS.2021.XVII.011. arXiv:2107.04034.
An adaptation module infers a latent extrinsics vector from history. Trained purely in simulation and deployed without fine-tuning.
Relevance: R-GEN. Implicit system identification: it gives a latent embedding, not interpretable parameters or uncertainty, so it is not "control-ready" in a model-based-control sense.

**Context and meta-adaptation variants:**
- Evans, B., et al. (2022), "Context is everything: implicit identification for dynamics adaptation (IIDA)," arXiv:2203.05549 [partial]. Reports that explicit identification struggles when many factors change.
- Continual-MAML for vehicle dynamics, arXiv:2409.14950 [partial].
- Kalman-filter meta-adaptation for off-road vehicles, arXiv:2504.16923 [partial].
- Meta-iLaD, arXiv:2610.27180 [partial]. Claims identifiable latents that extrapolate out of distribution on CartPole.

### 4d. Morphology-conditioned models (GNNs and Transformers over the robot graph)

**Wang, T., Liao, R., Ba, J., Fidler, S. (2018).** "NerveNet: learning structured policy with graph neural networks." ICLR 2018.
**Huang, W., Mordatch, I., Pathak, D. (2020).** "One policy to control them all: shared modular policies for agent-agnostic control." ICML, PMLR 119:4455-4464. arXiv:2007.04976.
**Kurin, V., Igl, M., Rocktäschel, T., Boehmer, W., Whiteson, S. (2021).** "My body is a cage: the role of morphology in graph-based incompatible control (Amorpheus)." ICLR 2021. arXiv:2010.01856.
Finds that GNN message passing over the morphology graph hurts, and a Transformer that ignores the graph does better.
**Gupta, A., Fan, L., Ganguli, S., Fei-Fei, L. (2022).** "MetaMorph: learning universal controllers with transformers." ICLR 2022. arXiv:2203.11931.
Conditions on morphology tokens and achieves zero-shot transfer to unseen morphologies; without the morphology tokens, performance collapses.
Relevance: R-GEN. **These are the architectural templates for conditioning on thruster layout, hull geometry and mass properties.** Caveats: (1) they are policies, not identifiers or experiment designers; (2) the evidence comes from MuJoCo planar or modular families with shared primitives; (3) Amorpheus vs MetaMorph shows the benefit of explicit morphology input is contested. Marine analogue: **thruster allocation matrix + hull descriptors** as tokens.

**Marine meta-learning found:**
- Federated meta-learning for unmanned-marine-vehicle swarms, *JMSE* 14(1):82, doi:10.3390/jmse14010082 [partial]. An RL planner and controller that adapts to "unseen vessel dynamics".
- An AMAML / meta-RL survey for AUV tracking, Springer *IJDC* 2025 [partial].
Neither is an identifier.

### 4e. Evidence summary: does learned generalization beat per-instance optimization?

- **Against, or "not yet":**
  - Won 2026: classical NARX, ARX and OE beat time-series foundation models on real benchmarks.
  - Busetto 2024: oracles beat the class controller.
  - RoboMorph 2024: black-box generalization across control types is "structurally unfeasible".
  - Piga 2024: systems outside the class need fine-tuning.
  - Synthetic-data foundation model 2412.00395: not competitive zero-shot on real hardware.
  - Nyaupane 2026: learned design policies can collapse to a fixed protocol.
  - Step-DAD 2025: fixed amortized policies fail under deviation.
- **For, in distribution or with fast adaptation:**
  - Forgione 2023: matches n4sid in class.
  - Neural-Fly 2022: real hardware, large tracking gains.
  - MetaMorph 2022: zero-shot to unseen morphologies within one family.
  - Jian 2026: few-shot on real motors.
  - Diffusion meta-models 2026: much better out of distribution than a Transformer.
- **Pattern:** learned or amortized methods win on **speed (one forward pass)** and in the **low-data, in-distribution** regime. Per-instance optimization or fine-tuning wins on **accuracy at convergence and out of distribution**. Semi-amortized hybrids (Step-DAD, COPEx, IMBUE, ALPaCA, Neural-Fly) consistently come out best.
- **Prediction for our question:** learned generalization should win on the time and data needed to reach a control-ready threshold for in-family vehicles. It is unlikely to beat per-vehicle optimization at convergence or on truly out-of-family vehicles unless it adapts per instance.

---

## 5. Active learning and experiment selection with multi-fidelity simulation, and Bayesian optimization of experiments

Note: this section was mostly written after the search budget ran out. Entries are [UNVERIFIED] unless stated.
- **Kandasamy, K., Dasarathy, G., Oliva, J., Schneider, J., Póczos, B. (2016).** "Gaussian process bandit optimisation with multi-fidelity evaluations (MF-GP-UCB)." NeurIPS. [UNVERIFIED]
- **Kennedy, M.C. & O'Hagan, A. (2000/2001).** Autoregressive multi-fidelity GP (co-kriging), and Bayesian calibration of computer models (*JRSS-B* 2001). [UNVERIFIED]
  Relevance: the KOH model-discrepancy framework is the right way to treat strip theory, BEM or CFD versus the pool as fidelity levels for added mass and damping priors.
- **Ramos, F., Possas, R., Fox, D. (2019).** "BayesSim: adaptive domain randomization via probabilistic inference for robotics simulators." RSS. [UNVERIFIED]
  Relevance: likelihood-free posterior over simulator parameters from real rollouts. A strong learned baseline for sim-parameter identification.
- **Sheltraw et al. (2026)** [verified, section 3c]. A real ASV example of multi-fidelity identification: BEM priors, then CMA-ES refinement on short field data.
- **"Bayesian adaptive calibration and optimal design."** arXiv:2405.14440 [partial: title only]. Sequential design specifically for calibrating simulators. Directly relevant.
- **Gap.** No study was found that chooses which fidelity to query (CFD run, pool experiment or field trial) for marine hydrodynamic identification, while trading off information against cost and risk.

---

## 6. Synthesis

### (a) Gaps this study could fill

1. **Constrained-space OED with stopping distances.**
   - What exists: Panetsos 2026 enforces tank pose bounds, but with a condition-number criterion, no uncertainty, and no braking or coast-down model. Karras 2019 adds collision avoidance but uses heuristic inputs. Ljungberg 2022 stitches information-optimal sub-experiments into a feasible plan for ships, but in open water. COPEx 2026 handles generic feasibility constraints. Koller 2018 guarantees a return trajectory with a GP model.
   - What is missing: **no one combines (i) an information or application-oriented criterion, (ii) a stopping-distance or reachable-braking constraint that depends on the uncertain, still-being-identified drag model, and (iii) disturbances such as wall effects, currents and tethers.** The circularity is the novel point: the uncertain parameters set how far the vehicle needs to brake, so the safety margins must shrink as identification proceeds.
2. **Morphology-conditioned amortized design.**
   - What exists: amortized BOED (DAD, iDAD, Step-DAD, IMBUE, COPEx, Li 2026) conditions on history, and now on priors in context, but never on a vehicle descriptor. Morphology-conditioned networks (MetaMorph and similar) learn policies, not experiments.
   - The gap: **a design policy conditioned on thruster layout, mass properties and pool geometry has not been published**, as of searches on 2026-12-01.
3. **A joint manual, autonomous and log pipeline.**
   - What exists: closed-loop identifiability theory (Forssell & Ljung 1999; Gustavsson 1977; Gevers 2009) is mature but has not been applied to marine operational logs. Marine identification uses either designed maneuvers or ad hoc logs.
   - The gap: **automatically qualifying logs** (richness, controller-correlation and switching checks), **fusing them with designed experiments**, and **designing the next experiment to cover what the logs left unexcited.** No prior work found.
4. **Termination.**
   - What exists: application-set stopping is LTI-only and offline. Profile-likelihood intervals and sloppiness argue for stopping on prediction or control uncertainty. Active-learning stopping rules are heuristic.
   - The gap: **a calibrated, control-metric stopping rule for nonlinear, constrained, sequential sysID**, validated by showing that "stopped" models meet the control specification at the claimed rate, with coverage checked by hold-out.
5. **Joint observability and identifiability without DVL.** No formal analysis was found. STRIKE-GOLDD or StructuralIdentifiability.jl on the Fossen model, under each sensor suite (IMU + depth, + USBL, + vision), would make a small, clean, publishable contribution.

### (b) Strong baselines we must compare against (concrete, implementable)

1. **Orthogonal phase-optimized multisines** (Morelli/SIDPAC `mkmsswp`), with Schroeder phases as an ablation, amplitude-scaled to fit the pool. Model-free, per channel.
2. **Panetsos-style Bézier trajectories with minimum regressor condition number** under pose, velocity and acceleration box constraints (CasADi). Per vehicle, deterministic.
3. **Per-vehicle locally D-optimal trajectory optimization** (log det of the FIM from a nominal model), and a **robust or Bayesian-D version** averaged over the prior. Re-plan in a receding horizon after each segment, which gives **sequential D-optimal MPC** (the MPC-X style).
4. **Ljungberg dictionary selection + motion planning**: choose sub-maneuvers (zig-zags, turning circles, spirals, thruster steps) by information gain, then stitch them.
5. **Safe active GP exploration** (Buisson-Fenet 2020 / LocAL) for the residual model.
6. **Amortized BOED**: DAD or iDAD trained on a vehicle-family prior, and **Step-DAD fine-tuning** as the hybrid.
7. **Learned identifiers**: an in-context Transformer class model (Forgione/Piga), **ALPaCA-style meta-learned basis + Bayesian last layer**, and a CMA-ES / BayesSim sim-parameter fit (Sheltraw 2026).
8. **Classical estimators on whatever data each design produces**: least squares or total least squares on the Fossen regressor, prediction-error methods (PEM), and NARX/ARX. Per Won 2026, these are hard to beat.
9. **Heuristic practice**: per-DOF steps, PRBS or APRBS, standard zig-zag and turning maneuvers. This is the "what labs actually do" floor.
10. **Stopping baselines**: a fixed time budget; FIM-based relative standard deviation below a threshold; parameter-change below a threshold; the best fixed protocol (the Nyaupane control).

Audit controls to include, following Nyaupane 2026:
- the best fixed protocol;
- the adaptive policy with observations masked;
- a correctly specified Bayesian design;
- a misspecified-model condition.

### (c) Do-not-claim list

- Do not claim to be the **"first optimal excitation design for underwater vehicles."** Nouri 2017/18, Panetsos 2026 and Ljungberg 2022 came first.
- Do not claim the **"first automated or online UV identification in a constrained tank."** Karras et al. (JOE 2019) did this.
- Do not claim the **"first amortized or learned experimental design"** (DAD 2021 onward), nor the **"first constrained amortized BED"** (COPEx 2026).
- Do not claim the **"first safe active learning of dynamics"** (Schreiter 2015; Koller 2018; Buisson-Fenet 2020; Capone 2020).
- Do not claim the **"first in-context or meta sysID across systems"** (Forgione 2023 onward), nor the **"first marine dynamics foundation model"** (FM-UKF container ships, 2025).
- Do not claim that **"learned generalization beats per-vehicle optimization"** in general. The literature says the opposite at convergence and out of distribution (Won 2026; Busetto 2024; RoboMorph). Claim only the specific regime measured, such as time to a control-ready threshold for in-family vehicles.
- Do not claim **calibrated uncertainty** unless empirical coverage of the held-out predictions is reported. FIM ellipsoids are not calibrated for short, nonlinear runs (Pronzato & Pázman; Raue 2009).
- Do not claim that parameters are **"identified"** when they belong to unidentifiable or sloppy combinations. Report identifiable functions or combinations (StructuralIdentifiability.jl) or prediction-level accuracy.
- Do not claim **unbiased identification from closed-loop logs** without addressing controller-induced correlation (Forssell & Ljung 1999).
- Do not claim that an adaptive learned policy **uses feedback** without the masking and fixed-protocol controls.
- Do not cite the [UNVERIFIED] items above until they have been checked.

### (d) Closest prior work and novelty threats, 2024-2026 (ranked)

1. **Panetsos & Kyriakopoulos, ICRA 2026 (arXiv 2609.16786).** Optimal excitation trajectories for a UV inside tank bounds. This is the direct threat to "constrained-space optimal excitation". We differ through the information/application criterion, the stopping-distance coupling, uncertainty and stopping, multiple vehicle types, and learned generalization.
2. **COPEx, Guo et al., ICML 2026 (arXiv 2605.26990).** Semi-amortized constrained BED with lookahead. The threat is to the method itself. We differ through dynamical-system trajectories, physical safety and reachability constraints, and real vehicles.
3. **IMBUE, Zhao et al., 2026 (arXiv 2611.11512)** and **Li et al., AISTATS 2026 (arXiv 2501.15458).** In-context-conditioned and safe amortized design. Adding a morphology descriptor on top of IMBUE is a short step; we should expect it soon.
4. **Ljungberg et al. 2022 (arXiv 2210.05496).** Information-optimal sub-experiment selection plus motion planning for vessels.
5. **Rufolo/Piga/Forgione line, 2024-2026 (Automatica 2026; DRO 2025)** and **FM-UKF, CDC 2025.** These cover learned class models, including container ships. A marine in-context identifier from this group is plausible at any time.
6. **Sheltraw et al. 2026 (arXiv 2610.12202).** An automated CAD-to-BEM-to-CMA-ES pipeline for an ASV. It overlaps with "automated marine sysID" but has no experiment design and no uncertainty.
7. **Step-DAD (ICML 2025).** The obvious method for the "amortize, then adapt" hybrid; we need to beat it or build on it.
8. **Won 2026 (arXiv 2610.08118).** Not a threat, but the evidence any learned-generalization claim must answer.
