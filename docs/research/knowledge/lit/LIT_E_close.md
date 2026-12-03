# LIT-E: literature closure (R7, open searches, 2025-2026 threats, T4 datasets)

Strand E of the hydroid literature review. Compiled 2026-12-01 by the lit-close worker.
Every entry was checked against a primary page (arXiv abstract, publisher, proceedings or repository) by web
search or fetch in this session, unless it is tagged:
- **[snip]**: existence and venue confirmed only from search-result snippets;
- **[UNVERIFIED]**: not confirmed; do not cite until checked.

Threat levels: **HIGH** (could pre-empt a claim as written), **MED** (must be cited and differentiated),
**LOW** (background or baseline only).

---

## 1. R7: measure / moment-SOS / SDP bounds for optimal experiment design and constrained information

### 1a. Design over measures (classical approximate design)
- **Kiefer, J. & Wolfowitz, J. (1960). "The equivalence of two extremum problems." *Canadian J. Math.* 12:363-366.
  doi:10.4153/CJM-1960-030-4.**
  The D/G-equivalence theorem for approximate (measure) designs. Designing over a probability measure on the design
  space, not over point sequences, is 66 years old. Threat: LOW (foundational; must be cited as the root of C1).

### 1b. Moment-SOS hierarchies for optimal design (static regression)
- **De Castro, Y., Gamboa, F., Henrion, D., Hess, R., Lasserre, J.-B. (2019). "Approximate optimal designs for
  multivariate polynomial regression." *Ann. Statist.* 47(1):127-155. doi:10.1214/18-AOS1683; arXiv:1706.04059.**
  Moment-SOS SDP hierarchy computes approximate optimal designs on compact semialgebraic design spaces; convergence
  proof; Christoffel-polynomial dual certificate of optimality. Static regression: no dynamics, no Liouville
  constraint, no reachability. Threat: MED (closest "moment-SDP OED" prior art; C1 must cite it and state it is the
  static special case).
- **De Castro, Gamboa, Henrion, Lasserre. "Dual optimal design and the Christoffel-Darboux polynomial."
  *Optimization Letters* (2021).** [snip; cited inside arXiv:2111.04610] Dual side of the above. Threat: LOW.
- **Lasserre, J.-B. (2021). "The Moment-SOS hierarchy and the Christoffel-Darboux kernel." *Optimization Letters*
  15:1835-1845.** [snip; HAL hal-03008801] Background. Threat: LOW.

### 1c. Occupation measures for dynamics (control, peak bounds, parameter sets)
- **Lasserre, J.-B., Henrion, D., Prieur, C., Trélat, E. (2008). "Nonlinear optimal control via occupation
  measures and LMI-relaxations." *SIAM J. Control Optim.* 47(4):1643-1666. doi:10.1137/070685051.**
  Initial/terminal/occupation measures + Liouville constraint; LMI hierarchy gives monotone **lower** bounds on a
  minimised cost, i.e. **upper bounds on a maximised reward**, with state and input constraints. This is exactly the
  certified-bound direction C1 needs (R1 fix in theory.md §2 follows its finite-horizon form). Threat: MED
  (mechanism prior art; C1's information objective is the new part).
- **Miller, J., Henrion, D., Sznaier, M. et al. "Peak estimation and recovery with occupation measures."
  arXiv:2009.06120.** Moment-SOS outer approximations give certified upper bounds on peak state functionals; the
  closest template for a "certificate over all admissible trajectories". Threat: LOW.
- **Streif, S., Rumschinski, P., Henrion, D., Findeisen, R. (2013). "Estimation of consistent parameter sets for
  continuous-time nonlinear systems using occupation measures and LMI relaxations." arXiv:1303.4615.**
  Occupation measures for parameter **estimation** (set-membership, inner/outer consistent sets, infeasibility
  certificates) with pointwise state/output constraints. Not experiment design, no Fisher information. Threat: MED
  (only prior use of occupation measures in identification found; cite in C1 and C3).
- Newer occupation-measure work (peak VaR of stochastic processes arXiv:2303.16064; extreme events over infinite
  horizon arXiv:2609.30821; stochastic OCP via measure relaxations arXiv:2508.00886) handles the stochastic
  generator and discounted measures that R1(3) asks for. Threat: LOW (tools for the disturbed case).

### 1d. Stationary-measure / dispersion input design for nonlinear dynamic systems
- **Valenzuela, P.E., Rojas, C.R., Hjalmarsson, H. (2015). "A graph theoretical approach to input design for
  identification of nonlinear dynamical models." *Automatica* 51:233-242. doi:10.1016/j.automatica.2014.10.097.
  Conference version: CDC 2013, pp. 5740-5745, arXiv:1310.4706.**
  Designs a stationary distribution of a finite-alphabet input Markov chain (prime cycles of the de Bruijn graph) to
  maximise a convex function of the FIM; convex in the measure. Input-space measure, no state constraints, no
  bound/certificate role. Threat: MED.
- **Valenzuela, P.E., Dahlin, J., Rojas, C.R., Schön, T.B. (2017). "On robust input design for nonlinear dynamical
  models." *Automatica* 77:268-278.** [snip; Uppsala page] Robust (over parameter set) version of the above.
  Note: the G0 review's author list was wrong; Hjalmarsson is not an author. Threat: MED (robust-over-Θ₀ is also C1's
  item (ii); C1 must not claim robustness over Θ₀ as new per se).
- **De Cock, A., Gevers, M., Schoukens, J. (2016). "D-optimal input design for nonlinear FIR-type systems: a
  dispersion-based approach." *Automatica* 73:88-100. doi:10.1016/j.automatica.2016.04.052; arXiv:1703.08401.**
  Kiefer-Wolfowitz dispersion function used for nonlinear FIR input design over a finite input alphabet; notes that
  the unconstrained optimal measure need not be realisable as a time sequence (the realisability gap that C1's
  upper-bound reading turns into an advantage). Threat: MED.
- **Kiss, M., Tóth, R., Schoukens, M. (2024). "Space-filling input design for nonlinear state-space
  identification." IFAC SYSID 2024; arXiv:2405.18207.** Designs inputs whose state trajectories fill the operating
  region; relevant to the validity-envelope term (R2), not a bound. Threat: LOW.

### 1e. Convex relaxations that give upper bounds on achievable information (linear systems)
- **Manchester, I.R. (2010). "Input design for system identification via convex relaxation." CDC 2010
  pp. 2041-2046; arXiv:1009.5614.** Amplitude-constrained time-domain input design; SDP relaxation gives an
  **upper bound on achievable information within 2/π** of the true maximum. Linear systems, input (not state)
  constraints. Threat: MED (prior art for "SDP upper bound on achievable information under amplitude limits"; C1's
  differentiator is nonlinear dynamics + state/arena constraints + use as an infeasibility certificate).
- **Maidens, J. & Arcak, M. (2016). "Semidefinite relaxations in optimal experiment design with application to
  substrate injection for hyperpolarized MRI." ACC 2016; arXiv:1510.00455.** Same idea for linear state-space with
  amplitude + ℓ1/ℓ2 constraints; relaxation certifies a design is within 0.9873 of optimal. Threat: MED (same).
- **Umenberger, J. & Schön, T.B. (2020). "Nonlinear input design as optimal control of a Hamiltonian system."
  *IEEE Control Systems Letters* (doc. 8733899); arXiv:1903.02250.** Input design for nonlinear SSMs posed as
  optimal control. Feasible-design (lower-bound) side. Threat: LOW.

### 1f. Constrained adaptive design and fundamental limits (dynamic systems)
- **Hu, J., Zachariah, D., Wigren, T., Stoica, P. (2025). "Adaptive experiment design for nonlinear system
  identification with operational constraints." arXiv:2502.20941 (v3 Nov 2025).** Receding-horizon online input
  design + sequential estimator, state and input box constraints, nonlinear models. Threat: MED for C2 (a generic,
  non-marine "constrained receding-horizon adaptive design" baseline; add to the baseline list next to
  receding-horizon D-optimal).
- **Arbelaiz, J., Arora, A., Pillow, J.W. (2026). "Information-theoretic receding-horizon active learning of
  nonlinear dynamical systems." CDC 2026; arXiv:2609.36712.** Non-myopic receding-horizon mutual-information design
  over a compact target region of state-input space, features linear in parameters. Threat: MED for C2 (same class
  as 2502.20941; strong generic baseline).
- **Mania, H., Jordan, M.I., Recht, B. (2022). "Active learning for nonlinear system identification with
  guarantees." *JMLR* 23(32):1-30; arXiv:2006.10277.** Plan-track-re-estimate loop for dynamics linear in a known
  feature map; parametric rate. Threat: LOW (theory precedent for "excite features by planning trajectories").
- **Wagenmaker, A. & Jamieson, K. (2020). "Active learning for identification of linear dynamical systems." COLT,
  PMLR 125:3487-3582.** Finite-time active-ID guarantees and lower bounds (linear). Threat: LOW.
- **Chatzikiriakos, N., Jamieson, K., Iannelli, A. (2026). "High effort, low gain: fundamental limits of active
  learning for linear dynamical systems." AISTATS 2026 (spotlight); arXiv:2509.11907.** Input-dependent lower bounds
  give a test for whether experiment design can help at all; finds the gain is often small. Threat: MED as a
  **framing risk**: reviewers will ask whether arena-constrained design gains are large; C1/Π analysis should
  report where design helps and where it does not (a natural ally for the "verdict" story).

### 1g. Searches that returned nothing
Searched (several phrasings): occupation-measure or moment-SOS relaxation of Fisher-information experiment design
for ODEs; reachability- or state-constraint-limited bounds on achievable Fisher information; "information capacity"
of a constrained test space; infeasibility certificates for identification experiments. **No paper found that
(a) maximises an information functional over dynamic occupation measures with state constraints, (b) produces a
certified finite-horizon upper bound, or (c) uses such a bound as an a-priori "this test space cannot identify
direction v to precision ε" verdict.** Closest neighbours: Manchester 2010 / Maidens & Arcak 2016 (linear, input
constraints), De Castro et al. 2019 (static), Streif et al. 2013 (occupation measures for estimation, not design).

### 1h. Verdict on C1
C1 **remains novel**, but only as the combination; no single ingredient is new. Required framing:
1. Name the lineage in one sentence: approximate design over measures (Kiefer-Wolfowitz), moment-SOS design
   (De Castro et al. 2019), occupation-measure relaxations (Lasserre et al. 2008), stationary-measure input design
   for nonlinear systems (Valenzuela et al. 2015/2017; De Cock et al. 2016), SDP upper bounds for amplitude-limited
   linear design (Manchester 2010; Maidens & Arcak 2016).
2. Claim: (i) a **finite-horizon, state-constrained (arena) occupation-measure relaxation of equation-error Fisher
   information** whose value is a **certified upper bound** on any admissible experiment (outer supports only);
   (ii) its use as a **directional information-infeasibility certificate for a physical test space**, separate from
   the envelope certificate; (iii) the nondimensional Π scaling and its empirical comparison with the SDP bound.
3. Do **not** claim: design over measures; moment-SDP optimal design; robustness over a parameter set by itself;
   "first SDP upper bound on achievable information"; "occupation-measure capacity" as a concept.
4. Suggested name: "arena information bound" or "test-space information certificate" rather than "capacity"
   (capacity invites an information-theory channel-capacity comparison the study does not make).

---

## 2. Open searches from literature.md §5 (closed)

### 2a. SIMMAN data availability
- **SIMMAN 2020 workshop (KRISO host; KVLCC2, KCS, ONRT; captive + free-running, deep/shallow, waves).**
  https://simman2020.kr/ (pages KVLCC2.php, KCS.php). Geometry (IGES hull, rudder, propeller + open-water data) is
  downloadable from the site; captive and free-running data were distributed by FTP to registered participants and
  promised for download after the workshop. A current public download link was **not** confirmed.
- **ITTC Recommended Procedure 7.5-02-06-06, "Benchmark data for validation of manoeuvring predictions."**
  https://www.ittc.info/media/9691/75-02-06-06.pdf. States that data from all SIMMAN workshops are open (bare-hull
  data without appendages) and indexes SIMMAN 2014/2020 datasets. Use it as the citation for availability.
- **FHR report WL2019R17_001_1 (Flanders Hydraulics Research), SIMMAN 2020 shallow-water EFD for KCS/KVLCC2.**
  https://www.vliz.be/imisdocs/publications/67/340567.pdf. Open PDF with test descriptions/results.
- Verdict: ship-scale T4 data **exist and are nominally open**, but obtaining files may need registration; budget an
  e-mail to KRISO/MARIN. Relevance: ASV-family T4 anchor (ships, not small ASVs). Threat: n/a.

### 2b. Robot-dynamics-learning / sysID benchmarks
- **Nonlinear System Identification Benchmarks (nonlinearbenchmark.org)**: Wiener-Hammerstein (Schoukens & Ljung,
  SYSID 2009), Silverbox / cascaded tanks / coupled drives (Wigren & Schoukens 2013, "Three free data sets for
  development and benchmarking in nonlinear system identification", ECC 2013), Bouc-Wen, F-16 GVT, EMPS; a
  submission platform with baselines exists (White Rose eprint 245745). [snip for the platform paper]
  Relevance: none is a robot or marine vehicle; all are single-system benchmarks scored by simulation RMSE, which is
  the "parameter/prediction error only" scoring that hydroid's control-regret metric replaces. Threat: LOW.
- **In-context sysID benchmarks** now exist (Forgione/Piga line; arXiv:2610.13411 "In-context learning for system
  identification: probabilistic formulation, long-sequence handling, and benchmark validation", 2026) but are
  synthetic system classes, not vehicle morphologies. Threat: LOW-MED (C6 baseline infrastructure).
- **No benchmark found** that pairs many vehicle morphologies with independent truth and scores control readiness.
  The C5 gap stands.

### 2c. Pool/tank-constrained identification beyond Karras 2019 and Panetsos 2026
- **Panetsos, F. & Kyriakopoulos, K.J. (2026). "Fault diagnosis for underwater vehicles using moving horizon
  estimation and Gaussian processes." IROS 2026; arXiv:2609.14539.** Same group as the tank-excitation paper; MHE
  lumped-disturbance + GP residual + GLRT on a VideoRay Defender in a tank. Relevance: C7 (recharacterisation after
  change / actuator faults) baseline. Threat: MED for C7.
- **Wall-effect identification near walls**: "Hydrodynamic calculation and analysis of a complex-shaped ROV moving
  near the wall based on CFDs", *JMSE* 13(6):1183 (2025), doi:10.3390/jmse13061183 [snip; authors not checked]. CFD
  + regression of wall coefficients vs. distance; wall force "cannot be ignored" when near the wall. Relevance: H9 /
  confined-water truth term; supports modelling walls in the truth with a mechanism distinct from the identifier.
  Threat: LOW.
- **Eidsvik, O.A. (2015). "Identification of hydrodynamic parameters for remotely operated vehicles." NTNU MSc
  thesis.** https://ntnuopen.ntnu.no/ntnu-xmlui/handle/11250/2350869 [snip]. Towing/rotation tank tests on Neptunus
  and VideoRay Pro 4; relative uncertainty up to about 100 %. Relevance: evidence for "nobody can say which numbers
  to trust". Threat: LOW.
- **Gabl, R. et al. "Hydrodynamic loads on a restrained ROV under waves and current." (BlueROV2 in FloWave,
  eight-tether restraint).** https://ira.lib.polyu.edu.hk/bitstream/10397/92240/1/Gabl_Hydrodynamic_Loads_Restrained.pdf
  [snip; venue not checked]. Captive BlueROV2 force data. Relevance: T4 candidate for BlueROV2 drag. Threat: LOW.
- **Marinarium (KTH): Torroba, I. et al. (2026). "Marinarium: a modular experimental facility for reproducible
  maritime and space-analog field robotics." arXiv:2602.23053 (v2 Jul 2026).** Indoor mo-cap basin; BlueROV2 Heavy
  sysID datasets (Fossen, Koopman/EDMDc and PINN fits) open-sourced. Relevance: T4 data source (§4) and a
  data-driven-dynamics baseline. Threat: LOW.
- No further paper found that (i) designs pool experiments against wall constraints with a braking model or (ii)
  issues feasibility verdicts. The C1/C2 gap stands.

### 2d. Active-GP identification for AUVs
- **Ariza Ramirez, W., Kocijan, J., Leong, Z., Nguyen, H., Jayasinghe, S.G. (2021). "Dynamic system
  identification of underwater vehicles using multi-output Gaussian processes." *Int. J. Automation and Computing*,
  doi:10.1007/s11633-021-1308-x; arXiv:2006.02194.** GP
  sysID of REMUS-100 simulated data; passive data, no experiment selection. Threat: LOW.
- **Actively sampled GP surrogates of submarine-UUV interaction from CFD** (MIT thesis; *J. Ship Research* 67(4);
  *Ocean Eng.* 2023 "non-myopic multi-fidelity active learning") [snip]. Active learning over **CFD runs**, not over
  vehicle manoeuvres. Relevance: multi-fidelity / C5 prior campaign design. Threat: LOW.
- Verdict: no active-GP (or any active-learning) **manoeuvre selection** for AUV hydrodynamic ID found besides
  Panetsos 2026 (non-adaptive) and Karras 2019 (online RLS). Safe-GP baselines must be imported from general robotics.

### 2e. Cross-vessel transfer beyond Kanazawa
- **Kanazawa, M., Wang, T., Ichinose, Y., Skulstad, R., Li, G., Zhang, H. (2023). "Bridging similar ships' dynamics
  for safeguarding the system identification of maneuvering models." *Ocean Engineering* 280:114874.** (already in
  LIT_D; re-verified). ℓ2 prior to a similar ship's coefficients; 161 m → 175 m container ship. Threat: MED for C6.
- **Wang, T., Skulstad, R., Kanazawa, M., Li, G., Zhang, H. (2023). "Knowledge transfer strategy for enhancement of
  ship maneuvering model." *Ocean Engineering*, doi via ScienceDirect S0029801823015068.** [snip] Similarity
  feature vector between vessels; two full-scale vessels. Threat: MED for C6.
- **Guzelbulut, C. (2025). "Identification of ship maneuvering behavior using singular value decomposition-based
  hydrodynamic variations." *J. Mar. Sci. Eng.* 13(3):496. doi:10.3390/jmse13030496.** SVD modes of a database of
  20 ships' hydrodynamic coefficient sets generate synthetic ships; a NN maps main particulars + turning/zig-zag
  indices to coefficients; tested on two vessels. **Closest marine precedent to "learned prior over a population of
  vessels"**, but single family (single-screw merchant ships), coefficient-space generation (not geometry-first),
  no actuation variety, no experiment design. Threat: MED for C5/C6 (must cite; sharpens the "geometry-first,
  cross-family" wording).
- **"A small-sample transfer learning framework for cross-domain ship motion prediction in extreme sea states."
  *JMSE* 14(15):1353 (2026).** [snip] Source-to-target vessel adaptation of a black-box predictor. Threat: LOW.
- **Efficient transfer learning of robot dynamic models using morphological similarity. arXiv:2607.05665 (2026).**
  [snip; authors not checked] Autoencoder domain adaptation between two fin-actuated soft underwater robots (U-CAT
  → Micro-CAT). Only underwater cross-morphology dynamics transfer found; two robots, no explicit morphology
  conditioning. Threat: LOW-MED for C6.

### 2f. CFD-vs-tow-tank error figures (for T3 anchor credibility)
- **Zheku, V.V., Villa, D., Piaggio, B., Gaggero, S., Viviani, M. (2023). "Assessment of numerical captive model
  tests for underwater vehicles: the DARPA SUB-OFF test case." *JMSE* 11(12):2325. doi:10.3390/jmse11122325.**
  RANS (OpenFOAM) vs DTRC captive data: bare hull main forces about 15 % expected error; fully appended within 5 %
  (linear range) and 15 % (high drift); k-ω models 19 %/7 % error vs k-ε 10 %/2 % on lateral force/yaw moment;
  sail stall predicted at about 10° vs about 16° measured. Use as the citable CFD-error figure.
- Additional figures [snip, not individually verified]: virtual PMM on SUBOFF < 8.5 % error; Pan et al. 2012
  SUBOFF derivatives < 12 %; surface-vessel virtual PMM 5-21 % by coefficient; two experimental facilities on the
  same hull disagreed with CFD by 14 % and 16 % (and with each other). PMM nonlinear coefficients themselves are
  unreliable at small amplitudes.
- **ITTC Specialist Committee on CFD in Marine Hydrodynamics report** (https://ittc.info/media/6097/sc-cfd.pdf) [snip]
  for the general statement that linear derivatives are predicted better than nonlinear/rotary ones.
- Implication: T3 CFD anchors carry about 5-20 % coefficient error; H-tests that use T3 must have tolerance bands of
  at least that size, and "CFD truth" must be called "independent truth with stated error", not ground truth.

### 2g. Licences of datasets and simulators
| Item | Licence | Source |
|---|---|---|
| Stonefish (+ stonefish_ros/ros2) | GPL-3.0-or-later | github.com/patrykcieslak/stonefish; stonefish.readthedocs.io/en/latest/license.html |
| HoloOcean | MIT (Python client) + Unreal Engine EULA (engine); no longer on PyPI, GitHub after EULA acceptance | pypi.org/project/holoocean |
| MarineGym (IROS 2025) | MIT (code); depends on Isaac Sim (NVIDIA licence); site CC BY-SA 4.0 | github.com/Marine-RL/MarineGym |
| Fossen MSS / PythonVehicleSimulator | MIT (as recorded in LIT_A; not re-checked here) | github.com/cybergalactic |
| BlueROV2 + tether dataset (Zenodo 17360027) | CC BY 4.0 | zenodo.org/records/17360027 |
| Marinarium bluerov2_dynamics | MIT | github.com/ViktorNfa/bluerov2_dynamics |
| oceansystemslab Bluerov2_trajectory_dataset | **no licence file** (all rights reserved by default; ask authors) | github.com/oceansystemslab/Bluerov2_trajectory_dataset |
| FM-UKF container-ship benchmark | see repo (not checked) | github.com/Data-Science-in-Mechanical-Engineering/fm-ukf |
Note GPL-3.0 for Stonefish: linking it into the C8 tool would make the tool GPL; keep Stonefish behind a process
boundary (it is a truth tier, not a dependency of the core).

### 2h. Stopping-rule sources (LIT_B §2b [UNVERIFIED] items, now checked)
- **Bombois, X., Scorletti, G., Gevers, M., Van den Hof, P.M.J., Hildebrand, R. (2006). "Least costly
  identification experiment for control." *Automatica* 42(10):1651-1662. doi:10.1016/j.automatica.2006.05.016.**
  Verified. Cheapest experiment whose uncertainty set meets robust-control specs (LTI). Threat: MED for C4 (the
  conceptual ancestor of control-calibrated stopping).
- **Annergren, M., Larsson, C.A., Hjalmarsson, H., Bombois, X., Wahlberg, B. (2017). "Application-oriented input
  design in system identification: optimal input design for control." *IEEE Control Systems Magazine* 37(2):31-56.
  doi:10.1109/MCS.2016.2643243.** Verified. Application set + MPC on a water-tank process. Threat: MED for C4.
- **Ishibashi, H. & Hino, H. (2020). "Stopping criterion for active learning based on deterministic generalization
  bounds." AISTATS, PMLR 108:386-397; arXiv:2005.07402.** Verified. GP active-learning stopping. Threat: LOW.
- **Cheng, C. & Huan, X. (2025/2026). "Optimal stopping for sequential Bayesian experimental design."
  arXiv:2509.21734 (v3 Jun 2026).** Joint design + stopping as a finite-horizon decision problem; stop when terminal
  reward ≥ continuation value; policy-gradient design with value-based stopping. Threat: **MED-HIGH for C4** (a
  general, learned design-and-stop policy; C4 must differ by calibration to control regret, anytime validity,
  model-form bias allowance and the infeasibility verdict).
- **Palanques-Tost, E., Weiss, R., Belta, C. (2026). "Experimental design for controller selection in synthetic
  biology." CDC 2026; arXiv:2609.22773.** Experiments chosen to minimise posterior **controller-selection risk**
  over a finite controller set, stopping once residual model uncertainty no longer changes the controller choice.
  Threat: **MED-HIGH for C4** (decision-/control-oriented stopping is now published, albeit finite hypothesis and
  controller sets, biology, no safety, no continuous dynamics).
- **Aolaritei, L. & Jordan, M.I. (2025). "Stopping rules for stochastic gradient descent via anytime-valid
  confidence sequences." arXiv:2512.13123.** [snip for authors] Template for anytime-valid stopping; not sysID.
  Threat: LOW (tool).
- Not re-checked (still [UNVERIFIED]): Vlachos 2008; Bloodgood & Vijay-Shanker 2009; DeGroot 1970. They are generic;
  drop rather than verify unless needed.

### 2i. Multi-fidelity sources (LIT_B §5)
- **Kennedy, M.C. & O'Hagan, A. (2000). "Predicting the output from a complex computer code when fast
  approximations are available." *Biometrika* 87(1):1-13. doi:10.1093/biomet/87.1.1.** Verified (AR(1) co-kriging).
- **Kennedy & O'Hagan (2001), "Bayesian calibration of computer models", JRSS-B** remains [UNVERIFIED] here (very
  likely correct: JRSS-B 63(3):425-464).
- **Ramos, F., Possas, R.C., Fox, D. (2019). "BayesSim: adaptive domain randomization via probabilistic inference
  for robotics simulators." RSS XV, doi:10.15607/RSS.2019.XV.029; arXiv:1906.01728.** Verified.
- **Oliveira, R., Sejdinovic, D., Howard, D., Bonilla, E.V. (2024). "Bayesian adaptive calibration and optimal
  design." NeurIPS 2024; arXiv:2405.14440.** Verified. Batch EIG design of simulator-calibration runs.
- **Demiroglu & Kaya (2026). "A system identification study of an autonomous underwater vehicle by using
  multi-fidelity surrogate modeling." NATO STO paper.** [snip] Multi-fidelity GP combining CFD and test data for AUV
  sysID. Threat: LOW-MED (closest marine multi-fidelity sysID; does not choose which fidelity to query).
- Kandasamy et al. 2016 (MF-GP-UCB, NeurIPS) still [UNVERIFIED]; generic.
- Gap stands: nobody chooses among CFD / pool / field queries for marine hydrodynamic ID by information per cost.

### 2j. ArduSub / PX4 autotune status
- **ArduSub flight modes page** (https://ardupilot.org/sub/docs/modes.html, fetched 2026-12-01): MANUAL, ACRO,
  STABILIZE, ALT_HOLD, AUTO, GUIDED, CIRCLE, SURFACE, POSHOLD, MOTOR_DETECT, SURFTRAK. **No AUTOTUNE mode.** ArduCopter
  (mode 15) and ArduPlane (mode 8) have AutoTune; Sub does not. Tuning remains manual (parameter pages only).
- **PX4 multicopter/fixed-wing autotune** (https://docs.px4.io/main/en/config/autotune_mc): in-flight sysID of a
  per-axis SISO 2-pole/2-zero model, then gain computation; no underwater/surface-vessel autotune.
- Verdict: the C8 utility gap ("ArduSub documents only manual tuning") is **confirmed**. Note the PX4 precedent
  (onboard sysID → gains) in related work so the tool is not presented as the first firmware-level autotune.

### 2k. Final "morphology-conditioned marine" search
- Searched "morphology-conditioned dynamics marine/underwater", "cross-embodiment sysID underwater", "meta-learning
  / in-context sysID ship or AUV 2026", "foundation model ship manoeuvring". Found: FM-UKF (container ships only, no
  2026 follow-up found; IEEE Xplore doc 11313025), Guzelbulut 2025 (ship coefficient database), arXiv:2607.05665
  (two soft underwater robots), a federated meta-RL framework for marine vehicle swarms (*JMSE* 14(1):82, 2026
  [snip]; control, not sysID), MERL TR2025-159 "Meta-learning for physically-constrained neural system
  identification" [snip]. Land-robot morphology-conditioned models continue to grow (QWM 2604.08780; KING
  2608.01015; PolyMorph 2610.19615; RoboMorpher 2611.24816).
- Verdict: **no morphology-conditioned dynamics or design model spanning AUV/ROV/ASV found.** "First across marine
  vehicle classes" is defensible as of 2026-12-01, worded narrowly and re-searched before submission.

---

## 3. Newest threats (2025-2026) to C2, C4, C6, with updates on the watch list

### 3a. Watch-list updates
- **Panetsos & Kyriakopoulos (2026), arXiv:2609.16786, ICRA 2026.** Re-checked: Bézier-parameterised trajectories,
  safety limits, condition-number-type data-quality objective, 4-DOF coupled (surge, sway, heave, yaw), VideoRay,
  least squares, forward-simulation validation on unseen trajectories; low-speed (linear damping dominant). No new
  version or follow-up on adaptive/UQ design found. Companion: fault diagnosis via MHE + GP, IROS 2026,
  arXiv:2609.14539 (§2c). Threat: MED (per-vehicle baseline, unchanged).
- **Morgan, E., Dadson, N.K., Barbalata, C. (2026). "Uncertainty-aware adaptive dynamics for underwater
  vehicle-manipulator robots." arXiv:2603.06548.** Re-checked: linear-in-lumped-parameters model, convex physical
  consistency in moving-horizon estimation, uncertainty from parameter evolution, BlueROV2 Heavy + Reach Alpha 5 in a
  50 m² pool, median 0.023 s/update; weaker sway/pitch fit attributed to weak excitation. **The ROS 2 claim in
  literature.md §1 is not confirmed by the abstract** (check full text before citing it that way). Threat: MED for
  C3 (unchanged). Its weak-excitation finding is evidence *for* C2.
- **FM-UKF (arXiv:2509.04213; IEEE Xplore doc 11313025).** Benchmark and code are public
  (github.com/Data-Science-in-Mechanical-Engineering/fm-ukf; 400k trajectories, 1,000 container-ship
  parameterisations, 100 unseen). No 2026 follow-up to real vessels or other families found. Threat: MED for C6
  (unchanged).
- **COPEx: Guo, Y., Huang, D., Zhang, X., Katt, S., Kaski, S., Bharti, A. (2026). "Constrained Bayesian experimental
  design via online planning." ICML 2026 (PMLR 306); arXiv:2605.26990; code github.com/yujiag21/COPEx.**
  Semi-amortized: pretrained policy + posterior net + online scenario-tree lookahead; budget and
  transition (design-dependent feasibility) constraints; benchmarks are classic BED toys (location finding, CES).
  No dynamics, no morphology conditioning. Threat: MED-HIGH for C2's "constrained adaptive design" framing; still
  one step from a morphology-conditioned design policy.
- **IMBUE: Zhao, Z., Huang, D., Wen, X., Kaski, S. (2026). "Amortized Bayesian experimental design with in-context
  knowledge conditioning." NeurIPS 2026; arXiv:2611.11512.** Conditions an amortized design transformer at
  deployment on user priors and past-experiment observations, with a learned reliability filter. Not robots or
  dynamics. Threat: **HIGH for C2/C6 timing**: "condition the design policy on vehicle-description tokens" is a
  direct application of IMBUE; the Kaski group (COPEx + IMBUE + ALINE) is the most likely team to publish a
  physical-system version.
- **Li, C.-Y., Toussaint, M., Rakitsch, B., Zimmer, C. (2026). "Amortized safe active learning for real-time data
  acquisition: pretrained neural policies from simulated nonparametric functions." AISTATS 2026 (PMLR 300);
  arXiv:2501.15458.** Pretrained safe-AL policy from GP-sampled functions; GP removed from deployment loop. Threat:
  MED for C2 (amortized safe-design baseline).

### 3b. New since the G0 review
- **Hu, Zachariah, Wigren, Stoica (2025), arXiv:2502.20941** and **Arbelaiz, Arora, Pillow (2026), CDC 2026,
  arXiv:2609.36712** (§1f): generic receding-horizon constrained/information-theoretic adaptive design for nonlinear
  systems. Threat: MED for C2 (baselines; they remove "receding-horizon constrained adaptive design" as a novelty
  axis entirely).
- **Shin, S., Anilkumar, A., Gao, R., Hanna, J.P. (2026). "Informationally decoupled trajectory design for
  sim-to-real system identification." arXiv:2610.10905; code github.com/jsw7460/IDTD.** Fisher-Schur-complement
  score, per-parameter segment selection so each segment exposes a separable subset; Go2, G1, Crazyflie, real K1;
  39.6 % lower parameter error than the best active-exploration baseline. Threat: MED for C2 (cross-platform
  identifiability-aware trajectory design; per-robot, no safety-dependent constraints, no stopping).
- **Cheng & Huan (2025/26), arXiv:2509.21734** and **Palanques-Tost, Weiss, Belta (2026), CDC 2026,
  arXiv:2609.22773** (§2h): joint design-and-stop and controller-selection-risk stopping. Threat: MED-HIGH for C4.
- **Chatzikiriakos, Jamieson, Iannelli (2026), AISTATS, arXiv:2509.11907** (§1f): experiment design often gains
  little (linear). Framing risk for C2's headroom; MVE headroom kill-test (≥ 1.3×) is the right answer.
- **Wang, H., Petillot, Y., Mastalli, C. (2026). "Differentiable hydrodynamics for whole-body MPC of underwater
  robots." arXiv:2611.25373.** Spherical-harmonic force fields + coupled added inertia identified from CFD, closed-form
  derivatives, Stonefish closed-loop. Relevance: C5 (CFD→analytic model chain) and a candidate model class for
  HydroTruth; also signals the Heriot-Watt group's interest in control-ready hydro models. Threat: LOW-MED.
- **Derner, E., Kubalík, J., Babuška, R. (2026). "ASPIRE: an agentic system-identification platform for iterative
  reasoning and exploration." arXiv:2611.13114.** LLM agent selects/executes sysID, symbolic models; mobile robot,
  dry-friction rotor, fermenter. Related: ASIA, arXiv:2605.10480 [snip]. Threat: LOW-MED for C8 (agentic tooling;
  no experiment design in water, no marine).
- **Zhou, M., Gezer, E.C., Zhao, L., McConnell, W., Yuan, C. (2026). "Learning-based system identification for
  DVL-constrained AUV localization." arXiv:2611.25854; IEEE JOE doi:10.1109/JOE.2026.3733634.** NN velocity models
  from field data replace DVL for dead reckoning. Relevance: no-DVL Case I motivation. Threat: LOW.
- **In-context / meta sysID (2026)**: arXiv:2610.13411 (probabilistic ICL sysID with benchmark), arXiv:2609.24117
  (PAC-Bayesian meta-learning, LTI), arXiv:2610.31318 (transfer meta-learning for state-space autoencoders)
  [titles from search; not individually opened]. None marine or morphology-conditioned. Threat: LOW-MED for C6.

### 3c. Net assessment
- **C2**: "constrained, receding-horizon, information-optimal adaptive design" is now crowded (Hu 2025, Arbelaiz
  2026, COPEx 2026, Li 2026, IDTD 2026, Panetsos 2026). What remains unclaimed: (i) constraints whose dynamics are
  the identified drag (braking-distance safe set that grows as the posterior contracts), with the "probe braking
  first" result as a function of Π; (ii) generation of the design from a **vehicle description** (allocation,
  actuator dynamics, priors) that transfers across AUV/ROV/ASV; (iii) human-executable recommendations from the
  same planner; (iv) control-regret objective. Lead with (i) and (ii).
- **C4**: control/decision-oriented stopping exists (Bombois 2006, Annergren 2017 for LTI; Palanques-Tost 2026 for
  finite controller sets; Cheng & Huan 2025 learned design-stop). Unclaimed: an **anytime-valid** stopping rule for
  nonlinear constrained sysID calibrated against **closed-loop regret on an independent truth**, with a
  model-form-bias allowance and an explicit **information-infeasibility verdict** (tied to C1).
- **C6**: no morphology-conditioned marine sysID or design found. Closest: FM-UKF (one ship type), Guzelbulut 2025
  (20-ship coefficient database), Kanazawa/Wang 2023 (pairwise transfer). The time risk is IMBUE-style conditioning
  applied by a strong ML group; publish the C5 benchmark + controlled answer early.

---

## 4. Public marine-vehicle data usable as T4-data

### 4a. Logs with actuator commands + motion measurements (experimental)
| # | Dataset | Vehicle / setting | Contents | Size | Licence | URL |
|---|---|---|---|---|---|---|
| D1 | **Khanmeh, J., Simetti, E., Indiveri, G., Wehbe, B. "Tracking data of a remotely operated vehicle and its tether using underwater motion capture system and a tension sensor." *Sci. Data* 13:35 (2026), doi:10.1038/s41597-025-06347-0; Zenodo v3 (2025-10-15) doi:10.5281/zenodo.17360027** | BlueROV2 (DFKI tank), piloted circles/serpentine/random + fixed-tether trials | MAVLink ATTITUDE, IMU_RAW/SCALED, RC_IN, **RC_OUT (thruster PWM)**, battery (voltage), pressure; Qualisys mo-cap pose + velocity of ROV and tether; tether tension; MATLAB readers | 223 MB zip | CC BY 4.0 | https://zenodo.org/records/17360027 |
| D2 | **Marinarium BlueROV2 Heavy sysID data (Torroba et al. 2026, arXiv:2602.23053)** | BlueROV2 Heavy in KTH Marinarium basin, mo-cap | 3 datasets of > 15 min; 12-D state (x..psi, u..r) + 8 thruster commands, CSV at 50 Hz (Git LFS); Fossen, Koopman (EDMDc) and PINN fits + eval scripts | not stated (LFS, "quite large") | MIT (repo) | https://github.com/ViktorNfa/bluerov2_dynamics |
| D3 | **oceansystemslab Bluerov2_trajectory_dataset (Heriot-Watt)** | BlueROV2, 8 thrusters (Heavy, inferred), tank | pose (quaternion), body velocities, normalised and body-frame forces/torques, raw PWM 1-8 | not stated | **none stated** (contact authors before use) | https://github.com/oceansystemslab/Bluerov2_trajectory_dataset |
| D4 | **Blue Robotics T200 public performance data (Sept 2019), 10-20 V** | T200 thruster on test jig | thrust, RPM, current, power vs PWM at several voltages + test notes | 1 xlsx | public download, no explicit licence | https://bluerobotics.com/store/thrusters/t100-t200-thrusters/t200-thruster-r2-rp/ |
| D5 | **SIMMAN 2014/2020 benchmark data (KVLCC2, KCS, ONRT; 5415M in 2014)** | model-scale ships, captive + free-running zig-zag/turning, deep/shallow | rudder, propeller rpm, trajectories; captive forces | per case | "open" per ITTC 7.5-02-06-06; access via workshop FTP/registration | https://simman2020.kr/ ; https://www.ittc.info/media/9691/75-02-06-06.pdf |
| D6 | **Ship-shore cooperative USV platform, *JMSE* 14(18):1712 (2026); Zenodo doi:10.5281/zenodo.21831587** [snip] | small USV, field | GNSS, compass, IMU 100 Hz, vessel state, shore control commands (raw motor commands not confirmed) | not checked | not checked | https://doi.org/10.5281/zenodo.21831587 |
| D7 | **State-dependent Nomoto modelling for high-speed ASVs, Zenodo doi:10.5281/zenodo.21426806 (Jul 2026)** [snip] | high-speed ASV | u, v, r, x, y, roll/pitch/yaw, rudder angle, u̇ at 200 Hz; one 80 s test, no throttle | 1 small file | CC BY 4.0 [snip] | https://zenodo.org/records/21426806 |

Candidates **not usable** (checked): AQUAACT (arXiv:2610.25534; 1.9 h real joystick + IMU + images, no download or
licence stated); ALPHA AUV field data (arXiv:2611.25854; IMU 100 Hz, thruster commands 10 Hz, DVL 5 Hz, but not
released); DIVO quarry dataset (to be released later); Girona/Sparus/LAUV (no public actuator logs found); Red Sea
AUV FLC/FLS (Zenodo 10544811; navigation only); IIT Madras KCS/Mariner (Zenodo 19030617) and MARUS iSCSS26
(arXiv:2606.12349) are **simulated** (T0-external at most, never T4).

Assessment: real thrust-command + pose logs exist for **one vehicle type (BlueROV2, three labs: D1-D3)** plus model
ships (D5). Each BlueROV2 set gives an independent T4 check on the same platform (different labs, payloads, tanks),
which suits a "published parameter sets disagree by 2×" demonstration and the log pathway (c). No public AUV
(torpedo) or small-ASV log with thrust commands and adequate ground truth was found; that family must rely on
coefficient sets (§4b) and D5.

### 4b. Published coefficient sets (toward the ≥ 20 goal)
Verified sources this session are marked V; others are standard references recorded in LIT_A (check there).
| # | Vehicle | Family | Source |
|---|---|---|---|
| 1 | BlueROV2 (standard) | ROV | Wu, C. (2018) thesis (LIT_A; never ran its own ID experiments) |
| 2 | BlueROV2 Heavy | ROV | von Benzon, Sørensen, Uth, Jouffroy, Liniger, Pedersen (2022) *JMSE* 10(12):1898, doi:10.3390/jmse10121898, sim github.com/ROV-Simulator/ROV-Simulator (V) |
| 3 | BlueROV2 Heavy (Marinarium fit) | ROV | D2 repo (V; identified Fossen model shipped with data) |
| 4 | BlueROV2 Heavy + manipulator (lumped) | ROV | Morgan et al. 2026, arXiv:2603.06548 (V) |
| 5 | VideoRay Pro 4 | ROV | Eidsvik 2015 NTNU thesis [snip] |
| 6 | ROV Neptunus | ROV | Eidsvik 2015 [snip] |
| 7 | VideoRay (Panetsos tank) | ROV | Panetsos & Kyriakopoulos 2026, arXiv:2609.16786 (V; check that values are tabulated) |
| 8 | REMUS 100 | AUV | Prestero 2001 (LIT_A); MSS remus100 |
| 9 | NPS AUV II | AUV | Healey & Lienard 1993 (IEEE JOE) [UNVERIFIED here] |
| 10 | MARIUS | AUV | Aage et al., PMM tests, DTU (orbit.dtu.dk Aage.pdf) [snip] |
| 11 | Infante | AUV | Silvestre/Pascoal (derived from MARIUS) [snip] |
| 12 | DARPA SUBOFF | AUV/sub | Roddy 1990 (LIT_A); CFD vs exp. in Zheku et al. 2023 (V) |
| 13 | DSRV | sub | Fossen MSS / PythonVehicleSimulator (V, file list) |
| 14 | LAUV "Marie" | AUV | MSS SIMlauvMarie (V, file list) |
| 15 | Otter USV (MSS-Capytaine) | ASV | MSS otter (V, file list) |
| 16 | CyberShip II | ASV (model ship) | Skjetne et al. 2004 (LIT_A) |
| 17 | Offshore supply vessel (DP) | ship | MSS supply/osv (V) |
| 18 | 175 m container ship | ship | MSS container (Son & Nomoto) (V) |
| 19 | Mariner cargo ship | ship | MSS mariner demo (V) |
| 20 | Tanker | ship | MSS tanker (V) |
| 21 | KVLCC2 (MMG standard) | ship | Yasukawa & Yoshimura (2015) *J. Mar. Sci. Technol.* 20(1):37-52, doi:10.1007/s00773-014-0293-y (V) |
| 22 | KCS | ship | SIMMAN (D5) |
| 23-40 | 18 merchant/fishing vessels (linear hull derivatives) | ship | Yoshimura & Masumoto (2011/2012) *J. JASNAOE* 14:63-73 database (V); tabulated in *JMSE* 9(12):1392 (2021) [snip]; 20-ship set in Guzelbulut 2025 (V) |
Counting: ≥ 22 distinct vehicles before the ship database, about 40 with it. **Caveat for the ≥ 20 target:** only
about 7 are ROVs and 7 AUVs, several AUV sets are semi-empirical or CFD-derived (not experimental), and the MSS
entries are re-codings of the original papers (cite the originals). For T4 claims, report per family and flag which
sets are experimental (PMM/tank/free-running) versus semi-empirical; do not pool families into one "≥ 20" headline.

---

## 5. Proposed changes to literature.md / do-not-claim

Edits for the orchestrator to apply (this worker did not edit literature.md):
1. **§1 Experiment design**: add the measure/moment lineage: Kiefer & Wolfowitz 1960; De Castro et al. 2019;
   Lasserre et al. 2008; Valenzuela, Rojas, Hjalmarsson 2015 + Valenzuela, Dahlin, Rojas, Schön 2017 (fix the author
   list in G0 R7 and theory.md §2, which name Hjalmarsson on the robust paper); De Cock, Gevers, Schoukens 2016;
   Manchester 2010; Maidens & Arcak 2016; Streif et al. 2013.
2. **§1 Experiment design**: add generic constrained adaptive design: Hu et al. 2025 (2502.20941); Arbelaiz et al.
   2026 (2609.36712); IDTD 2026 (2610.10905); Mania et al. 2022; Chatzikiriakos et al. 2026.
3. **§1 Estimation**: Morgan et al. 2026: remove "in ROS 2" until the full text confirms it; title is
   "Uncertainty-aware adaptive dynamics for underwater vehicle-manipulator robots".
4. **§1 Learned generalization**: add Guzelbulut 2025 (20-ship coefficient database → NN prior), Wang et al. 2023
   (similarity-based transfer), arXiv:2607.05665 (two soft underwater robots).
5. **§1 Datasets**: replace "BlueROV2 trajectories (oceansystemslab, Sci. Data 2025, CRB20 logs)" with the three
   distinct sources D1 (DFKI/Genoa, Sci. Data 2026, CC BY 4.0), D2 (Marinarium, MIT), D3 (oceansystemslab, no
   licence). The Sci. Data paper is not from oceansystemslab.
6. **§2 Gaps**: keep C1, C5, C6 gaps; reword C2 gap to "safe set whose dynamics are the identified drag + design
   generated from a vehicle description across families"; reword C4 gap to "anytime-valid, regret-calibrated
   stopping for nonlinear constrained sysID with an infeasibility verdict" (decision-oriented stopping per se now
   exists); ArduSub manual-only status confirmed.
7. **§4 Threats**: add Cheng & Huan 2025 and Palanques-Tost et al. 2026 (C4); Hu et al. 2025, Arbelaiz et al. 2026,
   IDTD 2026 (C2); raise IMBUE to the top time-sensitive item (Kaski group: COPEx + IMBUE).
8. **§5 Open searches**: mark all closed except (a) SIMMAN file access (needs an e-mail), (b) Kennedy & O'Hagan 2001,
   Kandasamy 2016, Healey & Lienard 1993 venue checks, (c) re-run the "morphology-conditioned marine" and IMBUE/COPEx
   follow-up search before each submission.

New **do-not-claim** entries:
- First design over measures / occupation measures for experiment design; first moment-SOS/SDP optimal design;
  first SDP **upper bound** on achievable information (Manchester 2010; Maidens & Arcak 2016).
- Robust-over-parameter-set input design for nonlinear models as new (Valenzuela et al. 2017).
- First receding-horizon / constrained / information-theoretic adaptive design for nonlinear sysID (Hu 2025;
  Arbelaiz 2026; COPEx 2026).
- First identifiability-aware (parameter-decoupling) trajectory design across robot platforms (IDTD 2026).
- First control- or decision-oriented stopping rule (Bombois 2006; Annergren 2017; Palanques-Tost 2026); first joint
  design-and-stopping policy (Cheng & Huan 2025).
- First learned prior over a population of ships' coefficients (Guzelbulut 2025); first cross-vessel transfer
  (Kanazawa 2023; Wang 2023).
- First firmware-integrated autotune via onboard sysID (PX4 autotune exists; claim only "for underwater/surface
  vehicles in a confined arena").
- First open BlueROV2 sysID dataset (D1-D3 exist).
- "CFD truth" as error-free: cite 5-20 % CFD-vs-captive error (Zheku et al. 2023).

---

## 6. Novelty verdict per C1-C8 (as of 2026-12-01)

| C | Verdict | Defensible claim (narrowed) | Main prior art to cite |
|---|---|---|---|
| C1 arena information bound + feasibility predictor | **Novel as a combination** (no paper found doing it) | finite-horizon, state(arena)-constrained occupation-measure relaxation of equation-error Fisher information giving a **certified upper bound**, used as a **directional information-infeasibility certificate** for a physical test space, plus the Π scaling compared with it. Rename "capacity" → "information bound/certificate". | Kiefer-Wolfowitz 1960; De Castro et al. 2019; Lasserre et al. 2008; Valenzuela et al. 2015/2017; De Cock et al. 2016; Manchester 2010; Maidens & Arcak 2016; Streif et al. 2013 |
| C2 vehicle-informed adaptive characterization | **Partly novel; generic part is crowded** | braking/stopping-distance safe set whose dynamics are the identified parameters (feasible set grows as posterior contracts), "probe braking first" as a function of Π, design generated from a vehicle description and shown to transfer across AUV/ROV/ASV, human-executable recommendations | Panetsos 2026; Karras 2019; Hu 2025; Arbelaiz 2026; COPEx 2026; Li 2026; IDTD 2026; Koller 2018 |
| C3 unified estimation core | **Integration** (as G0 R8 said) | only qualification of closed-loop/log segments + identifiable reparameterisation under thrust-scale ambiguity + log-completion recommendation | Morgan 2026; Forssell & Ljung 1999; Streif et al. 2013 |
| C4 control-calibrated stopping + infeasibility | **Novel only in narrowed form**; threat rising | anytime-valid stopping for nonlinear, constrained sysID calibrated to closed-loop regret on an independent truth, with model-form-bias allowance and an information-infeasibility verdict | Bombois 2006; Annergren 2017; Cheng & Huan 2025; Palanques-Tost 2026 |
| C5 HydroGen geometry-first generator + benchmark | **Novel** | geometry → hydro/actuation/sensor generator spanning AUV/ROV/ASV with independent truth tiers and familiar/unusual/unseen-family splits | MarineGym (±20 % jitter); FM-UKF benchmark (1 ship type); Guzelbulut 2025 (coefficient-space SVD); Wang/Petillot/Mastalli 2026 (CFD→analytic) |
| C6 morphology-conditioned learned components + controlled answer | **Novel for marine cross-family; time-sensitive** | controlled learned-vs-per-vehicle comparison at three generalization distances across AUV/ROV/ASV, judged on control regret | FM-UKF 2025; IMBUE 2026; Kanazawa/Wang 2023; Guzelbulut 2025; QWM 2026; Won 2026 |
| C7 recharacterization after change | **Weakly novel** | short re-test plan updating only changed directions, using C1/C2 machinery | Panetsos fault diagnosis 2026 (MHE+GP+GLRT); thruster-fault literature (LIT_A) |
| C8 tool + ROS 2 adapter | **Utility, not novelty**; gap confirmed | first marine tool that outputs control-ready model cards with feasibility verdicts; ArduSub has no autotune | PX4 autotune; ASPIRE 2026; ASIA 2026 |

**Framing change required:** C1's novelty is the **certificate use** (certified bound + infeasibility verdict for
a physical arena), not "design over occupation measures". C2 should lead with the braking-safe-set result and
cross-morphology generation, not with "constrained adaptive design". C4 should be presented as the
anytime-valid, regret-calibrated companion of C1's verdict, citing decision-oriented stopping as prior art.
