# LIT-A: Marine-vehicle dynamics modeling and identification (physics side)

Strand A of the hydroid literature review. Compiled 2026-12-01.
Each entry was checked against a primary or publisher/repository page through web search, unless it is
tagged [UNVERIFIED]. The session's web-search budget ran out before the CFD-accuracy and license checks
were finished. Every claim left open by that is tagged [UNVERIFIED] and is listed again in section 9.

Conventions: "Relevance" says how the entry bears on hydroid, which is automated, information-optimal,
space-constrained sysID across AUV/ROV/ASV with calibrated uncertainty, validated in sim plus published data.

---

## 1. Model structures

### 1.1 General 6-DOF rigid-body + hydrodynamics (the default structure)
- **Fossen, T. I. (2021). *Handbook of Marine Craft Hydrodynamics and Motion Control*, 2nd ed. Wiley.
  ISBN 978-1-119-57505-4.** https://github.com/cybergalactic/FossenHandbook
  - Establishes the matrix-vector model M_RB + M_A, C_RB + C_A, D(ν) (linear + quadratic), g(η), plus
    wind/wave/current models, thruster models and maneuvering models (Nomoto, MMG-like, Abkowitz-like).
    The 2nd edition adds UUV/USV material. The book's repo says a 3rd edition is due in 2027.
  - Relevance: this is the lingua franca and the parameterization hydroid should emit, as a "control-ready"
    model. The MSS/PythonVehicleSimulator code that goes with it (section 7) supplies reference vehicles.

### 1.2 Ship / ASV maneuvering models
- **Abkowitz, M. A. (1964). *Lectures on Ship Hydrodynamics: Steering and Manoeuvrability*. Hydro- og
  Aerodynamisk Laboratorium, Lyngby, Report Hy-5.** (TRID / Google Books record; no full text found.)
  - The origin of the third-order Taylor-expansion "whole-ship" maneuvering model.
  - Relevance: it has many coefficients and they are highly collinear, which is the classic case where
    experiment design matters (see Yoon & Rhee below).
- **Nomoto, K., Taguchi, T., Honda, K., Hirano, S. (1957). On the steering qualities of ships. *Int.
  Shipbuilding Progress* 4(35):354-370. doi:10.3233/ISP-1957-43504.** The full text is on the TU Delft repository.
  - Introduces the first/second-order K-T yaw response models.
  - Relevance: the minimal ASV yaw model. It is a natural lowest rung of a model-structure ladder and is
    identifiable from short runs.
- **Yasukawa, H., Yoshimura, Y. (2015). Introduction of MMG standard method for ship maneuvering
  predictions. *J. Marine Science and Technology* 20(1):37-52. doi:10.1007/s00773-014-0293-y.**
  - JASNAOE's standardized modular (hull/propeller/rudder) model, with captive-test procedure and analysis.
  - Relevance: a modular structure that maps onto heterogeneous actuators. It is a strong prior structure
    for displacement ASVs.
- **Sonnenburg, C. R., Woolsey, C. A. (2013). Modeling, identification, and control of an unmanned surface
  vehicle. *J. Field Robotics* 30(3):371-398. doi:10.1002/rob.21452.**
  - Compares several experimentally identified planar models across speeds and planing regimes. It
    proposes a speed-scheduled model, and a first-order sideslip lag helps at low speed.
  - Relevance: the key ASV sysID reference. It shows that structure has to change with regime, and it is
    an ASV baseline for structure selection.
- **Skjetne, R., Smogeli, Ø. N., Fossen, T. I. (2004). A nonlinear ship manoeuvering model: Identification
  and adaptive control with experiments for a model ship. *Modeling, Identification and Control* 25(1):3-27.
  doi:10.4173/MIC.2004.1.1.** The companion paper is "Modeling, identification, and adaptive maneuvering of
  CyberShip II", IFAC CAMS 2004, IFAC Proc. Vol. 37(10):203-208.
  - Nearly all CyberShip II (1:70 supply ship) hydrodynamic coefficients were identified in a towing tank.
  - Relevance: a published lab-scale vessel with a full coefficient set, usable as external validation (section 6).

### 1.3 Torpedo AUVs
- **Prestero, T. (2001). Verification of a six-degree of freedom simulation model for the REMUS
  autonomous underwater vehicle. MS thesis, MIT/WHOI. doi:10.1575/1912/3040.** The conference version is
  OCEANS'01, pp. 450-455.
  - Coefficient-based 6-DOF REMUS model. Most coefficients come from analytical/semi-empirical methods
    (slender body, crossflow drag, fin lift). The model was checked against at-sea rudder/sternplane step
    responses. The propeller model holds only for small perturbations about steady state.
  - Relevance: the most-reused AUV coefficient set. It is in Fossen's remus100 model and is the canonical
    "semi-empirical prior" for torpedo AUVs.
- **Hegrenæs, Ø., Hallingstad, O., Jalving, B. (2007). A comparison of mathematical models for the HUGIN
  4500 AUV based on experimental data. IEEE Int. Symp. Underwater Technology (UT'07), Tokyo.**
  - Fits and compares several model structures to HUGIN field data using dedicated maneuvers and LS.
  - Relevance: precedent for comparing structures from field data. The authors later used the model for
    model-aided INS (section 5).
- **Wang, A., Xia, A., Wang, Z., Hao, L. (2026). A differentiable composite approximation framework for
  AUV maneuvering modeling from sea-trial data. arXiv:2606.19711.**
  - A polynomial hydrodynamic model plus a neural adaptive basis, calibrated jointly. Ocean current is
    estimated from turning motion and compensated. Data are from 7 m AUV sea trials.
  - Relevance: a recent hybrid baseline that identifies from operational sea-trial data with current
    compensation, which overlaps hydroid's "identify from logs" claim.

### 1.4 Open-frame ROVs
- **Caccia, M., Indiveri, G., Veruggio, G. (2000). Modeling and identification of open-frame variable
  configuration unmanned underwater vehicles. *IEEE J. Oceanic Eng.* 25(2):227-240.**
  - A lumped-parameter model with propeller-hull and propeller-propeller interaction terms. LS from onboard
    sensors only, with no tow tank (ROMEO vehicle).
  - Relevance: the founding "identify in situ from onboard sensors" paper for open frames. Interaction
    terms are needed.
- **Wang, W., Clark, C. M. (2006). Modeling and simulation of the VideoRay Pro III underwater vehicle.
  OCEANS'06 Asia Pacific.** PDF: https://www.hmc.edu/lair/publications/2006/wang_oceans_2006.pdf
  - Strip theory plus oscillation-rig experiments. Assumes decoupled axes, which is reasonable in the
    operating envelope.
  - Relevance: a micro-ROV parameter set that combines semi-empirical and small-rig methods.
- **Wu, C.-J. (2018). 6-DoF modelling and control of a remotely operated vehicle. Master's thesis, Flinders
  University.** https://flex.flinders.edu.au/file/27aa0064-9de2-441c-8a17-655405d5fc2e/1/ThesisWu2018.pdf
  - The source of the widely reused BlueROV2 Heavy added-mass/damping tables (diagonal, decoupled).
    **Caveat: the proposed sysID experiments were never carried out because of hardware delays.** The
    parameters are largely estimated, not identified.
  - Relevance: the "community default" BlueROV2 parameters are weakly grounded. That is a motivation for hydroid.
- **von Benzon, M., Sørensen, F. F., Uth, E., Jouffroy, J., Liniger, J., Pedersen, S. (2022). An
  open-source benchmark simulator: Control of a BlueROV2 underwater robot. *J. Mar. Sci. Eng.* 10(12):1898.
  doi:10.3390/jmse10121898.** Code: https://github.com/ROV-Simulator/ROV-Simulator (MATLAB/Simulink).
  - A Fossen-based BlueROV2 Heavy model with thruster dynamics, tether and constant current. Heave-related
    coefficients were estimated and validated experimentally. A secondary source reports the values as
    m = 13.5 kg, added mass (6.36, 7.12, 18.68) kg, and quadratic damping (141, 217, 190) N s²/m². Other
    papers use quite different BlueROV2 sets, such as m = 11.26 kg with heave linear damping -31.87.
  - Relevance: the de facto BlueROV2 reference model. The spread across "BlueROV2 parameters" in the
    literature is itself evidence that uncertainty is not calibrated.
- **Avila, J. P. J., Adamowski, J. C. (2011). Experimental evaluation of the hydrodynamic coefficients of a
  ROV through Morison's equation. *Ocean Eng.* 38:2162-2170.** PMM forced-oscillation tests on a full-scale
  open-frame ROV. Added mass and damping vary with oscillation amplitude and frequency.
- **Avila, J. P. J., Adamowski, J. C., Maruyama, N., Takase, F. K., Saito, M. (2012). Modeling and
  identification of an open-frame underwater vehicle: the yaw motion dynamics. *J. Intell. Robot. Syst.*
  66:37-56. doi:10.1007/s10846-011-9625-x.** 1-DOF yaw identification by the integral method, done in a test
  tank and a diving pool with sinusoidal thruster inputs.
- **Avila, J. P. J., Donha, D. C., Adamowski, J. C. (2013). Experimental model identification of open-frame
  underwater vehicles. *Ocean Eng.* 60:81-94.** LAURS ROV, identified in the University of São Paulo
  swimming pool (2008). The protocol has three steps: (i) actuator force calibration, (ii) drag from
  constant-velocity runs, (iii) inertia/coupling from oscillatory runs.
  - Relevance: the clearest published pool-only identification protocol for an open-frame ROV. It is a
    natural hand-designed baseline for hydroid's automated design.
- **Martin, S. C., Whitcomb, L. L. (2014). Experimental identification of six-degree-of-freedom coupled
  dynamic plant models for underwater robot vehicles. *IEEE J. Oceanic Eng.* 39(4):662-671.
  doi:10.1109/JOE.2013.2280492.** The preliminary version is ICRA 2013 pp. 2962-2969.
  - Compares six candidate coupled 6-DOF second-order models (JHU ROV), with parameters estimated from
    free-motion trials.
  - Relevance: the key paper for comparing coupled versus decoupled structures. Model selection should be
    automated on top of this kind of comparison.
- **Martin, S. C., Whitcomb, L. L. (2016). Fully actuated model-based control with six-DOF coupled
  dynamical plant models for underwater vehicles. *IJRR*. doi:10.1177/0278364915620032.** Shows identified
  coupled models pay off in control, which supports "control-ready" as a metric.

### 1.5 Multihull / catamaran ASVs
- **Sarda, E. I., Qu, H., Bertaska, I. R., von Ellenrieder, K. D. (2016). Station-keeping control of an
  unmanned surface vehicle exposed to current and wind disturbances. *Ocean Eng.*
  doi:10.1016/j.oceaneng.2016.09.037. arXiv:1702.04941.**
  - 3-DOF maneuvering model of the WAM-V USV16 (twin hull, azimuthing thrusters), from bollard pull,
    acceleration, circle and zigzag tests. **The model was tuned by hand**, and the authors list automatic
    identification as future work.
- **Bertaska, I. R., von Ellenrieder, K. D., et al. (2016). Experimental testing of an adaptive controller
  for USVs with uncertain displacement and drag. *IEEE J. Oceanic Eng.* doi:10.1109/JOE.2016.2571158.
  arXiv:1702.05314.** WAM-V USV14 (4.3 m, 150 kg, inflatable catamaran, waterjets). Coefficients are
  identified from open-loop maneuvering data, and the thesis notes that coupling terms matter.
  - Relevance for both: catamarans are underserved, and the existing identification is manual. VRX's
    WAM-V (section 7) gives a sim twin.

### 1.6 Thruster models
- **Yoerger, D. R., Cooke, J. G., Slotine, J.-J. E. (1990). The influence of thruster dynamics on
  underwater vehicle behavior and their incorporation into control system design. *IEEE J. Oceanic Eng.*
  15(3):167-178.** A one-state (propeller rate) nonlinear thruster model. Thruster dynamics can produce
  limit cycles at low speed.
- **Healey, A. J., Rock, S. M., Cody, S., Miles, D., Brown, J. P. (1995). Toward an improved understanding
  of thruster dynamics for underwater vehicles. *IEEE J. Oceanic Eng.* 20(4):354-361. doi:10.1109/48.468242.**
  A two-state four-quadrant model (motor + fluid) with sinusoidal lift/drag that includes ambient-flow
  effects. Some papers misprint the volume as 29.
- **Bachmayer, R., Whitcomb, L. L., Grosenbaugh, M. A. (2000). An accurate four-quadrant nonlinear
  dynamical model for marine thrusters: theory and experimental validation. *IEEE J. Oceanic Eng.*
  25(1):146-159.** Replaces sinusoidal lift/drag with empirical lookup tables and matches transient and
  steady state. Follow-up: Bachmayer & Whitcomb (2003), adaptive parameter identification of the thruster
  model, *J. Dyn. Sys. Meas. Control* 125(3):491-494.
- **Kim, J., Chung, W. K. (2006). Accurate and practical thruster modeling for underwater vehicles.
  *Ocean Eng.* 33(5-6):566-586. doi:10.1016/j.oceaneng.2005.07.008.** Includes ambient-flow velocity and
  incidence angle (tested at 0.4-0.8 m/s, 0-180° in 5° steps) and uses only measurable states.
  - Relevance for all four: thrust is the input that sysID depends on. An actuator model that is wrong
    biases every hydrodynamic coefficient. Advance-ratio effects are small in a pool at low speed, but the
    transient and dead-zone effects are not.
- **Battery-voltage dependence (BlueRobotics T200, official product data).**
  https://bluerobotics.com/store/thrusters/t100-t200-thrusters/t200-thruster-r2-rp/
  - Full-throttle forward thrust is 3.71 kgf at 12 V, 5.25 kgf at 16 V and 6.7 kgf at 20 V, so the same
    PWM command gives about 1.8x thrust across the operating range. A public raw dataset covers 10-20 V
    (T200-Public-Performance-Data-10-20V-September-2019.xlsx). Thrust is roughly a function of RPM
    regardless of voltage (BlueRobotics forum, which is not peer reviewed). Reverse thrust is about 79% of
    forward. Low-command dead band: [UNVERIFIED exact width; it is visible in the public curves].
  - Relevance: identification from logs has to model voltage. Otherwise the drag gain absorbs it, and the
    uncertainty claims fail.
- **Thruster-hull and thruster-thruster interaction.**
  - Caccia et al. (2000), above, give the first open-frame evidence.
  - Song, Y. S., Arshad, M. R. (2017). Thruster modeling for a hovering AUV considering thruster-thruster and
    thruster-hull interaction. IEEE conference (IEEE Xplore 7893930) [venue name UNVERIFIED]. Bollard-pull
    tests found efficiency lost to the hull, and the thruster-thruster effect was negligible for thrusters
    far apart.
  - Palmer, A. R., Hearn, G. E., Stevenson, P. (2009). Thruster interactions on AUVs. ASME OMAE2009,
    pp. 503-511. Summarizes reported losses of up to about 25% for thruster-hull interaction and 30-40% worst
    case for thruster-thruster interaction. Thruster-hull loss grows with forward speed.
- **Ventilation (ASV and near-surface ROV/AUV).**
  - Koushan, K. (2007). DP Conference paper. https://dynamic-positioning.com/proceedings/dp2007/thrusters_koushan.pdf
    Ventilation thrust loss is above 40% when well submerged and about 90% when partially submerged, with
    a sharp drop for 0 ≤ h/R ≤ 1. It is worse at heavy loading (J → 0, i.e. bollard/station-keeping).
  - Smogeli, Ø. N. Control of Marine Propellers. PhD thesis, NTNU [year UNVERIFIED; commonly cited as 2006].
    Ventilation and in/out-of-water effects, with loss estimation and an anti-spin controller.
  - Relevance: small ASVs and surface-transiting ROVs in pools run at high loading and shallow depth, so
    ventilation episodes have to be detected and masked, or modeled. These sources are for ships and DP
    vessels; there is no AUV/ROV-specific quantification yet.

---

## 2. Sources of hydrodynamic priors

- **Semi-empirical slender-body / crossflow (DATCOM-like).** Jorgensen, L. H. (1973). NASA TN D-7228 (slender
  bodies with lifting surfaces, 0-90°) and TN D-6996 (0-180°). https://ntrs.nasa.gov/citations/19730006261 .
  The 1977 "very high angles of attack" report is usually cited as NASA TR R-474 [report number UNVERIFIED].
  It combines slender-body potential flow with an empirical viscous crossflow term (C_dc, η).
  - This is the method family behind Prestero's REMUS coefficients. It works for axisymmetric hulls and
    **does not apply to open frames**: Villa et al. (2021, *Appl. Sci.* 11:11891) state that strip theory
    is unusable for Girona 500.
- **Strip theory for small ROVs.** Wang & Clark (2006), above. Rough, but cheap.
- **Panel / BEM potential flow for added mass.** Ancellin, M., Dias, F. (2019). Capytaine: a Python-based
  linear potential flow solver. *JOSS* 4(36):1341. doi:10.21105/joss.01341. A rewrite of Nemoh.
  Gazebo's Hydrodynamics docs explicitly recommend Capytaine for vehicle added-mass matrices.
  - Relevance: a cheap, automatable added-mass prior from CAD/mesh, which can be the prior mean for M_A.
    The infinite-frequency (or deeply submerged) limit is what matters for maneuvering. Open-frame
    accuracy: [UNVERIFIED; we found no published BlueROV2 Capytaine-vs-experiment comparison].
    WAMIT is the commercial reference [no primary source checked].
- **RANS CFD (virtual PMM / rotating arm / free-decay).**
  - KCS RaNS PMM study (*Ocean Eng.* 2015, ScienceDirect S0029801815003960 [authors UNVERIFIED]): compared
    with tow-tank and circulating-channel PMM. The authors conclude RaNS shows "high potential".
  - DARPA SUBOFF is the standard CFD validation hull. Captive data are in Roddy (1990) (section 6).
  - Castillo-Zamora, J. J., et al. (2021). Mini-AUV hydrodynamic parameters identification via CFD
    simulations... *Sensors* 21(3):820. doi:10.3390/s21030820. ANSYS CFX single-DOF virtual tests with LS
    fitting. **There is no physical validation**, the damping estimates have standard deviation about
    equal to the value, and several estimates break physical sign constraints. This is a cautionary example:
    a CFD prior is only as good as its fitting procedure.
  - Mansoorzadeh, S., Javanmard, E. (2014). *J. Fluids & Structures*. Free-surface effects on AUV drag and
    lift, with CFD compared against experiment at depths of 0.75-4 D [paper details as reported by a
    secondary source; DOI UNVERIFIED].
  - Typical RANS error against tow tank for linear derivatives of streamlined hulls: [UNVERIFIED; the
    usually quoted range is about 5-15% on Y_v and N_r, with worse results for rotary and cross-coupled
    terms. We could not confirm a primary source before the search budget ran out.]
- **Free-decay / pendulum experiments as cheap priors.** Eng, Y. H., Lau, M. W. S., Low, E., Seet, G. G. L.,
  Chin, C. S. (2008). Estimation of the hydrodynamics coefficients of an ROV using free decay pendulum
  motion. *Engineering Letters* 16(3), EL_16_3_09. Scaled-model pendulum (translational) and torsion-pendulum
  (rotational) tests, scaled up to full size. A companion paper (2009) reports agreement with CFD for an
  "eyeball" ROV.
  - Relevance: decay tests need almost no space. They are a natural primitive for a space-constrained
    experiment designer.
- **Amplitude/frequency dependence.** Avila & Adamowski (2011) find that ROV added mass and damping vary
  with oscillation amplitude and frequency, so a single constant-coefficient prior is structurally biased
  for open frames. Model-form uncertainty should therefore be part of the calibrated uncertainty.

---

## 3. Identification practice for marine vehicles

### 3.1 Classical offline / decoupled
- **Ridao, P., Tiano, A., El-Fakdi, A., Carreras, M., Zirilli, A. (2004). On the identification of
  non-linear models of unmanned underwater vehicles. *Control Eng. Practice* 12(12):1483-1499.**
  Compares the "direct" method (acceleration-error LS) with the "integral" method (one-step velocity-error
  LS) on URIS. The integral method avoids differentiating noisy velocity and works better.
  - Relevance: hydroid's log-based estimator needs the integral or output-error form, because no IMU
    gives clean acceleration.
- **Avila et al. (2012, 2013), Eng et al. (2008), Caccia et al. (2000)**: see sections 1.4 and 2. Each
  identifies one DOF at a time, in a pool or rig, with decay/sinusoid/constant-velocity tests.
- **Hegrenæs et al. (2007)**: field maneuvers with LS (section 1.3).
- **Yoon, H. K., Rhee, K. P. (2003). Identification of hydrodynamic coefficients in ship maneuvering
  equations of motion by Estimation-Before-Modeling technique. *Ocean Eng.* 30(18):2379-2404.
  doi:10.1016/S0029-8018(03)00106-9.** A two-stage method: EKF plus modified Bryson-Frazier smoother
  first, then regression, using a 113K tanker sea trial and an Abkowitz model.
  **Their finding: standard zigzag/turning trials cannot identify the coefficients because of strong
  multicollinearity.** Ridge regression was used to curb parameter drift.
  - Relevance: the clearest published statement that standard maneuvers are uninformative. It motivates
    information-optimal design directly.

### 3.2 Kalman-filter / online / adaptive identification
- **Tiano, A., Sutton, R., Lozowicki, A., Naeem, W. (2007). Observer Kalman filter identification of an
  autonomous underwater vehicle. *Control Eng. Practice* 15(6):727-739. doi:10.1016/j.conengprac.2006.08.004.**
  Online OKID, yaw only (Hammerhead AUV), discrete-time model. Motivated by payload reconfiguration.
- **Karras, G. C., Marantos, P., Bechlioulis, C. P., Kyriakopoulos, K. J. (2019). Unsupervised online system
  identification for underwater robotic vehicles. *IEEE J. Oceanic Eng.* 44(3):642-663.** 4-DOF recursive LS
  with open-loop periodic and step excitation, **and collision avoidance to keep the vehicle inside a
  constrained tank** (verified through Panetsos & Kyriakopoulos's reference list, not read directly).
  - Relevance: the first prior work we found that treats the tank boundary inside an automated sysID loop.
    It is a must-cite and a baseline.
- **Whitcomb group, adaptive identification.**
  - McFarland, C. J., Whitcomb, L. L. (2021). Stable adaptive identification of fully-coupled second-order 6-DOF
    nonlinear plant models for underwater vehicles. *Int. J. Adapt. Control Signal Process.* 35:786-810.
    doi:10.1002/acs.3235.
  - Harris, Z. J., Paine, T. M., Whitcomb, L. L. (2018). Preliminary evaluation of null-space dynamic process
    model identification with application to cooperative navigation of underwater vehicles. IROS 2018,
    pp. 3453-3459.
  - Harris, Z. J., Mao, A. M., Paine, T. M., Whitcomb, L. L. (2023). Stable nullspace adaptive parameter
    identification of 6-DOF plant and actuator models for underactuated vehicles. *IJRR*.
    doi:10.1177/02783649231191184.
  - Relevance: the adaptive identifiers have convergence guarantees and handle actuator parameters, and they
    are built for underactuated vehicles. They are strong baselines for "identify from operational data".
    The nullspace work addresses parameters that the operating data cannot excite.
- **Online identification of Girona 500**: Bechlioulis, Leonetti, Palomeras et al. (Imperial / PANDORA;
  derivative-free global optimizer) [venue and year UNVERIFIED]. Villa, J., Vallicrosa, G., Aaltonen, J.,
  Ridao, P., et al. (2021). *Appl. Sci.* 11:11891. 4-DOF offline estimation from field data.

### 3.3 Experiment / excitation design (the closest prior art to hydroid's core claim)
- **Panetsos, F., Kyriakopoulos, K. J. (2026). Optimal excitation trajectories for system identification of
  underwater vehicles. arXiv:2609.16786 (stated as accepted at ICRA 2026).**
  - Bézier-parameterized trajectories, optimized to **minimize the condition number of the LS regressor**.
    Pose constraints keep the vehicle inside the tank through the convex-hull property, and velocity and
    acceleration limits are also enforced. Coupled 4-DOF model with a VideoRay Defender in a lab tank (the
    dimensions extract as "63m × 37m × 18m", probably 6.3 × 3.7 × 1.8 m [UNVERIFIED]). State comes from a
    downward camera on an ArUco board, depth sensor and AHRS fused in a KF, with no DVL. Validated by
    forward-simulating velocity on unseen and teleoperation trajectories (R² reported).
  - **What it does not do** (from the full text): use a Fisher-information or Bayesian criterion, calibrate
    uncertainty, cover roll/pitch (future work), cover ASVs or torpedo AUVs, model wall/surface effects, or
    identify from manual logs.
  - Relevance: **the most direct competitor.** hydroid has to differentiate on its criterion
    (Fisher/Bayesian versus condition number), on heterogeneity, on calibrated UQ, on log-based
    identification, and on explicit confined-water effects.
- **Ljungberg, F., Linder, J., Enqvist, M., Tervo, K. (2022). Experiment design for identification of marine
  models. arXiv:2210.05496.**
  - A dictionary of candidate sub-experiments. Because the FIM of a sequence is a convex combination of the
    sub-experiment FIMs, the design is convex. Uses an IV estimator suited to second-order modulus models,
    then turns the chosen sub-experiments into a feasible trajectory by motion planning. Tested on a model
    ship and a full-scale vessel. The most-used primitive turned out to be the slow, steep zig-zag.
  - Relevance: **the second direct competitor**, for surface vessels. Its convex FIM-mixing trick is a
    baseline to beat or extend. It does not appear to treat space constraints as a primary design variable
    [stated from the abstract only].
- **Ship optimal input design (FIM-based).**
  - *Ocean Eng.* ~2019 (S0029801819308789): D-optimal m-level pseudo-random rudder sequences by ant-colony
    optimization, Mariner ship [authors UNVERIFIED].
  - *Eng. Appl. Comput. Fluid Mech.* 2025, doi:10.1080/19942060.2025.2566860: PINN identification plus a
    FIM-maximizing excitation. Lower variance than a 25°/25° zigzag of equal duration [authors UNVERIFIED].
  - Both cite Revestido Herrero & Velasco González (2012), "zigzag is not designed for identification"
    [UNVERIFIED primary].
  - Relevance: FIM-optimal input design is **already established for ships in open water**. hydroid cannot
    claim FIM-optimal maneuver design as new. The novelty has to come from space constraints,
    heterogeneity, calibrated UQ and logs.

### 3.4 Learning-based marine dynamics (2018-2026)
- **Gaussian processes**
  - Ariza Ramirez, W., Leong, Z. Q., Nguyen, H., Jayasinghe, S. G. (2018). Non-parametric dynamic system
    identification of ships using multi-output Gaussian processes. *Ocean Eng.* 166:26-36.
  - Ariza Ramirez, W., Kocijan, J., Leong, Z. Q., Nguyen, H. D., Jayasinghe, S. G. (2021). Dynamic system
    identification of underwater vehicles using multi-output Gaussian processes. *Int. J. Autom. Comput.*
    18(5):681-693. doi:10.1007/s11633-021-1308-x. arXiv:2006.02194. Trained on simulated REMUS 100 data;
    beats RNNs and gives confidence measures.
  - Xue, Y., Liu, Y., Ji, C., Xue, G., Huang, S. (2020). System identification of ship dynamic model based
    on Gaussian process regression with input noise. *Ocean Eng.* (S0029801820308301). Noisy-input GP
    trained on zigzag data.
  - Follow-ups include online FITC noisy-input GP (2022, which also uses USV random-maneuver data), local
    GP, sparse GP, and GP with uncertainty propagation validated on SIMMAN data (*JMSE* 9(8):804, 2021).
- **PINNs / neural ODE / hybrid**
  - "Modelling of underwater vehicles using physics-informed neural networks with control" (2025).
    arXiv:2504.20019. PINC on BlueROV2, simulated validation, open source [authors not recorded].
  - Palmer, E. F., Hatton, R. L., Hollinger, G. A. (2026). Stochastic physics-informed neural networks on Lie
    groups for learning underwater vehicle dynamics. arXiv:2608.08356. Euler-Poincaré structure, stochastic
    output, tested on a modified BlueROV2 Heavy in a harbor.
  - "Domain-aware control-oriented neural models for AUVs" (2022). arXiv:2208.07333. Neural state-space,
    neural ODE and hybrid models.
  - KVLCC2 PINN identification: *Ships Offshore Struct.* 2026, doi:10.1080/17445302.2026.2648148, and SSA-PINN
    (ACM, doi:10.1145/3804601.3804808) [authors UNVERIFIED].
- **Koopman.** Liu, Z., Zhao, X., Cai, P., Cong, B. (2025). Optimizing AUV speed dynamics with a data-driven
  Koopman operator approach. arXiv:2503.09628. EDMD + MPC, surge only.
- **SINDy.** A SINDy-based online model update for USV control (arXiv:2311.17297). A University of Hawaiʻi
  thesis applies PySINDy to a simulated VRX WAM-V (scholarspace.manoa.hawaii.edu). Liu et al. (2024) use
  SINDy for ship-model parameter reduction, cited in a Chalmers thesis (research.chalmers.se/publication/545492)
  [primary UNVERIFIED]. **We found no SINDy work on real AUV/ROV data** [search not exhaustive].
- **Review.** Hong, L., Liu, L., Peng, Z., Zhang, F. (2025/2026). Control of marine robots in the era of
  data-driven intelligence. arXiv:2506.21063, *Annu. Rev. Control Robot. Auton. Syst.* Surveys
  model-based, model-free and hybrid data-driven methods and lists open-source resources.
- **Relevance of 3.4:** GPs already give "uncertainty" for ship and AUV dynamics, so hydroid has to show
  *calibration* (coverage, NLL, PIT) and not just the presence of error bars. Most of these papers train on
  simulated data or on big open-water datasets, not on short space-limited runs.

---

## 4. Constrained-water and small-tank effects

- **Blockage (ITTC procedures).** ITTC 7.5-02-02-01 (Resistance Test), https://www.ittc.info/media/9595/75-02-02-01.pdf ,
  and 7.5-01-01-01 (Ship Models). The blockage parameter m is model section area divided by tank section area.
  Standard corrections assume a breadth:depth of about 2:1. For m much larger than 0.03 or Fr_h > 0.7,
  Graff (1969) is the suggested correction. A Harbin study (China Ocean Eng. 2019) recommends m < 1.5% for
  surface ships.
- **Blockage for underwater bodies.** "Blockage effect on the drag of an axisymmetric underwater body in towing
  tank tests" (University of Tasmania, eCite 148809) [authors and year UNVERIFIED]. CFD shows the drag
  increase is linear in the blockage ratio and independent of Re over the range tested. Modified Tamura
  and wind-tunnel formulas correct it adequately.
  - Relevance: a BlueROV2 (about 0.25 × 0.34 m frontal) in a 2 m deep, 4 m wide lane pool has m ≈ 1%. That
    is small for steady drag, but in a pool the closer walls and the floor are sources of proximity bias
    that conventional tanks avoid. [The numeric example is our own estimate.]
- **Bank and shallow-water effects (ships).**
  - Lataire, E., Vantorre, M. (2018). The influence of the ship's speed and distance to an arbitrarily shaped
    bank on bank effects. *J. Offshore Mech. Arct. Eng.* 140(2):021304. doi:10.1115/1.4038804. Gives
    dimensionless velocity, depth and blockage dependence, and two sway forces at the perpendiculars.
  - Lataire, E., Vantorre, M. (2017). Hydrodynamic interaction between ships and restricted waterways.
    *IJME* 159(A1).
  - Lataire, Raza, Vantorre et al. Boundary layer influence on ship model tests in extremely shallow and
    confined water. *J. Hydrodynamics* (Springer, 2023): in extremely shallow water the bank force can flip
    from attraction to repulsion.
  - Delefortrie, G., Vantorre, M. (2007). Modeling the maneuvering behavior of container carriers in shallow
    water. *J. Ship Research* 51(4):287-296.
  - Relevance: ASVs in "restricted waterways" (canals, marinas) are exactly the hydroid scenario. Bank and
    shallow effects are structured, parameterizable corrections, not noise.
- **Seabed proximity for AUVs.** "Experimental and numerical investigation of the hydrodynamic characteristics
  of AUVs over sea-beds with complex topography" (*Ocean Eng.* 2020; arXiv:1904.13305) [authors UNVERIFIED].
- **Free-surface proximity for AUVs.**
  - Mansoorzadeh & Javanmard (2014): drag rises near the surface from wave-making, more so at higher speed
    and smaller depth/D (0.75-4 D tested).
  - Tian et al. (2019, *Ocean Eng.*): coefficients oscillate under surface waves.
  - "CFD research on the hydrodynamic performance of submarine sailing near the free surface with
    long-crested waves" (*JMSE* 10(1):90, 2022): a bow-up moment grows near the surface.
  - Relevance: pools are shallow, so torpedo AUVs and ROVs often run within 2-4 D of the surface, and
    surface-proximity terms need to be modeled or the region excluded by the designer.
- **Pools and limited runs: what goes wrong.**
  - Short runs never reach steady state for slow, heavy vehicles, so quadratic drag is confounded with added
    mass (the multicollinearity of Yoon & Rhee).
  - Stopping distance limits top speed, so the identified envelope lies below operational speed. This is
    our synthesis from Avila 2013 (constant-velocity tests needed for drag) and Panetsos 2026 (pose and
    velocity bounds) [no single primary source states it].
  - Reflected waves and wall return flow in a closed basin. Free-surface sloshing in pools [no primary
    source verified].
- **Pool/tank identification papers (verified).** Avila 2012/2013 (USP pool), Karras 2019 (tank with
  collision avoidance), Panetsos 2026 (tank, Bézier pose bounds). An Arctic AUV identified in an indoor
  pool (*Machines* 9(6):109, 2021, doi:10.3390/machines9060109). Lin, Yang, Li (2020), Hybrid strategy based
  model parameter estimation of irregular-shaped underwater vehicles for predicting velocity, *Robot.
  Auton. Syst.* 127:103480 (UWB + compass in a pool, horizontal plane only). An open-frame vehicle with QPSO
  (*Intell. Robot.* 2024, ir.2024.14). LSTM + EKF damping instead of a tow tank (*JMSE* 13(2):276, 2025).

---

## 5. Disturbances and sensing realities

- **Currents, wind, waves.** Fossen (2021) chapters on environmental models. von Benzon 2022 models current
  as a constant velocity plus tether drag. Sarda 2016 identifies WAM-V wind and current feed-forward.
  Wang et al. 2026 estimate current from turning motion before learning.
- **No DVL means velocity is weakly observable.**
  - Hegrenæs, Ø., Hallingstad, O. (2011). Model-aided INS with sea current estimation for robust underwater
    navigation. *IEEE J. Oceanic Eng.* 36(2):316-337. doi:10.1109/JOE.2010.2100470. A kinetic vehicle model
    stands in for velocity aiding, and the result depends on model accuracy and current estimation.
  - Harris, Z. J., Whitcomb, L. L. (2018). Preliminary evaluation of cooperative navigation of underwater
    vehicles without a DVL utilizing a dynamic process model. ICRA 2018, pp. 4897-4904.
    doi:10.1109/ICRA.2018.8460970. Iver3 with modem, attitude and depth only, plus a GPS surface vehicle.
  - Relevance: the coupling cuts both ways. Without a DVL, identifying the model and estimating velocity
    are one joint problem, and current is unidentifiable from body-relative measurements unless position
    is observed. hydroid's UQ has to propagate the state-estimation error, which is an errors-in-variables
    problem.
- **Typical pool sensing stacks (verified examples).**
  - Panetsos 2026: a downward camera on an ArUco board, depth and AHRS in a KF.
  - Lin 2020: UWB and a compass.
  - BlueROV2 tether dataset (*Sci. Data* 2025, doi:10.1038/s41597-025-06347-0): motion capture, onboard
    sensors and a tether tension sensor.
  - Velocity is obtained by differentiating position, so the noise is amplified. This supports the
    integral/output-error estimator of Ridao et al. (2004).
- **ASV sensing.** GNSS (position and course over ground) and IMU. Speed through water usually goes
  unmeasured, so current biases surge-drag identification [general knowledge; no single primary source checked].
- **Latency, bias, timing.** ESC and command latency, and AHRS bias. [No dedicated marine sysID latency paper
  verified. hydroid should model a per-channel delay as a nuisance parameter.]

---

## 6. Published experimental datasets / models for external validation

| Dataset / model | What is measured | Availability / license | URL |
|---|---|---|---|
| **REMUS 100 (Prestero 2001)** | Full 6-DOF coefficient set (semi-empirical), at-sea step responses | Thesis open in WHOI repository; coefficients reproduced in Fossen remus100 (MIT) | https://hdl.handle.net/1912/3040 |
| **DARPA SUBOFF (Roddy 1990)** | Captive straight-line and rotating-arm stability and control derivatives, 6 configurations | DTIC, public release (ADA227715) | https://apps.dtic.mil/sti/citations/ADA227715 ; geometry: Groves, Huang & Chang (1989) |
| **SIMMAN 2008/2014 (KVLCC1/2, KCS, DTMB 5415)** | Captive PMM and free-running zigzag/turning model tests (MARIN, HSVA, FHR, etc.); KVLCC2 shallow-water free-running at h/T = 1.2, 1.5 | Released after the workshop; obtained by application/FTP; **site availability as of 2026 UNVERIFIED** | https://simman2014.dk/about-simman2014/model-test-plan/ ; Stern et al. 2011, *J. Ship Res.* doi:10.5957/jsr.2011.55.2.135 |
| **CyberShip II** | Tow-tank identified 3-DOF coefficients | Published in paper (MIC is open access) | doi:10.4173/MIC.2004.1.1 |
| **BlueROV2 Heavy (von Benzon 2022)** | Model plus heave-validated parameters; Simulink code | Paper CC-BY (MDPI); code on GitHub [license UNVERIFIED] | https://github.com/ROV-Simulator/ROV-Simulator |
| **BlueROV2 trajectory dataset (oceansystemslab)** | World pose, quaternions, body velocities, normalized and actual forces/torques, raw PWM to 8 thrusters | GitHub [license UNVERIFIED] | https://github.com/oceansystemslab/Bluerov2_trajectory_dataset |
| **BlueROV2 Heavy sysID workflow (CRB20)** | ROS 2 logs at 50 Hz; compares linear/nonlinear/sparse/Koopman models; tether disturbance calibration | GitHub [license and provenance UNVERIFIED] | https://github.com/CRB20/bluerov2-system-identification |
| **BlueROV2 + tether mocap dataset** | Motion capture, onboard sensors, tether tension and shape | *Scientific Data* 2025 (open) | doi:10.1038/s41597-025-06347-0 |
| **BlueRobotics T200 performance data** | Thrust, current, RPM and efficiency against PWM at 10-20 V | Free download from vendor | product page (section 1.6) |
| **Otter USV (Fossen otter.py)** | Model parameters for a 2 m twin-hull USV (sim reference) | MIT | https://github.com/cybergalactic/PythonVehicleSimulator |
| **WAM-V USV16 / USV14** | Identified 3-DOF coefficients | In papers (arXiv preprints) | arXiv:1702.04941, 1702.05314 |
| **HUGIN 4500, Girona 500, Hammerhead** | Identified models | In papers; raw data not public [UNVERIFIED] | see section 3 |

Note: a real-AUV sea-trial dataset with ground-truth coefficients, open, and covering several vehicles was
**not found**. Wang et al. 2026 (a 7 m AUV) do not state that their data are released [UNVERIFIED].

---

## 7. Open simulators / libraries with marine dynamics

| Tool | Dynamics fidelity | Speed / batching | License | API / notes |
|---|---|---|---|---|
| **Fossen MSS** (MATLAB/Octave) | Reference Fossen models: ships, AUVs, USVs, thrusters, waves | Single, CPU | [UNVERIFIED; MIT likely] | https://github.com/cybergalactic/mss |
| **PythonVehicleSimulator** | Python port of MSS vessels (otter, remus100, DSRV, frigate, ...) | Single, CPU, easy to vectorize | **MIT** (verified on repo) | https://github.com/cybergalactic/PythonVehicleSimulator ; README says REMUS L = 1.6 m but fossen.biz says 1.9 m, so check the parameters |
| **Stonefish** (Cieślak 2019, OCEANS Marseille, doi:10.1109/OCEANSE.2019.8867434) | Geometry-based hydrodynamics on Bullet; thrusters, tethers (2025 update) | Real-time-ish, CPU; no GPU batching mentioned | [UNVERIFIED; GPL-3.0 believed] | C++ plus stonefish_ros. ML update: Grimaldi et al. 2025, arXiv:2502.11887 |
| **UUV Simulator** (Manhães et al. 2016, OCEANS Monterey, doi:10.1109/OCEANS.2016.7761080) | Fossen plugin in Gazebo Classic | CPU | Apache-2.0 [UNVERIFIED] | **Discontinued** |
| **DAVE** (Zhang et al. 2022, IEEE/OES AUV Symp.; arXiv:2209.02862) | Builds on UUV Simulator; more vehicles and sensors | CPU | [UNVERIFIED] | Gazebo/ROS |
| **Plankton** | ROS 2 port of UUV Simulator, Gazebo Classic | CPU | [UNVERIFIED] | Appears stale (ROS 2 Eloquent/Foxy era) |
| **Gazebo (gz-sim) Hydrodynamics system** | Fossen linear+quadratic damping; added mass via SDF `<fluid_added_mass>` (DART integrates implicitly) | CPU | Apache-2.0 [UNVERIFIED] | **The plugin had a sign bug on the added-mass Coriolis term, fixed in PR #4209.** Sims and datasets built on older versions carry that error. Docs recommend Capytaine for M_A |
| **VRX** (Bingham et al. 2019, OCEANS Seattle, doi:10.23919/OCEANS40490.2019.8962724) | WAM-V catamaran, waves, wind, buoyancy | CPU | [UNVERIFIED; Apache-2.0 believed] | Release 3.0: Gazebo Harmonic + ROS 2 Jazzy |
| **HoloOcean** (Potokar et al. 2022, ICRA, doi:10.1109/ICRA46639.2022.9812353) | UE4; dynamics simplified in v1; **2.0 adds Fossen dynamics** (arXiv:2510.06160) | Rendering-bound | [UNVERIFIED; MIT believed] | `pip install holoocean`; sonar models |
| **MarineGym** (Chu et al. arXiv:2410.14117; 2025 version arXiv:2503.09203) | Fossen-based hydrodynamics plugin on Isaac Sim; BlueROV, BlueROV-Heavy, CUREE models | **GPU-batched: more than 8,000 envs, up to 250k FPS on an RTX 3060** | [UNVERIFIED] | Gym API; domain-randomization toolkit |
| **OceanSim** (Song et al. 2025, IROS; arXiv:2503.01074) | Perception-focused; dynamics are "external forces approximating Fossen", which the authors call sub-optimal | GPU rendering | [UNVERIFIED] | Isaac Sim 5/6 |
| **DUNE** (LSTS) | Onboard runtime (navigation, control, supervision); not a hydrodynamics simulator | n/a | Non-SPDX custom license, so check before use | https://github.com/LSTS/dune ; includes StreamEstimator (current estimation) |

Relevance: for hydroid's simulation-only validation, **PythonVehicleSimulator (MIT, analytic Fossen)** is
the cleanest truth model to wrap and vectorize. MarineGym shows that GPU batching of Fossen dynamics is
already done, so hydroid should not claim "GPU-batched marine sim" as a contribution. Truth-model
diversity can come from Stonefish's geometry-based hydrodynamics, so the identifier is not tested only
on models with its own structure, which is an inverse-crime check.

---

## (a) Gaps this study could fill
1. **Space-constrained, information-optimal design with calibrated UQ, across vehicle classes.**
   Panetsos 2026 uses a condition number (no FIM, no UQ) for one ROV in 4-DOF. Ljungberg 2022 uses
   FIM-convex design for surface vessels without first-class space constraints. Karras 2019 handles the
   tank only through collision avoidance. Nobody unifies the three for AUV, ROV and ASV.
2. **Identification from manual/operational logs with honest uncertainty.** The adaptive (Whitcomb) and
   hybrid (Wang 2026) methods identify from operational data, but calibration of predictive uncertainty
   (coverage) is not reported. GP papers give variances without calibration checks on real short runs.
3. **Confined-water physics as explicit nuisance terms in sysID.** Bank and shallow models exist for ships
   (Lataire/Vantorre), and free-surface and seabed effects are known from CFD for AUVs. No sysID framework
   we found models wall, floor and surface proximity, or designs experiments to avoid or estimate it.
4. **Actuator realism inside the design loop.** Voltage-dependent thrust (T200 data), dead zones, ventilation
   and thruster-hull loss are known individually. They are rarely estimated jointly with the hydrodynamics,
   and never as part of the experiment design.
5. **Structure and prior selection.** The BlueROV2 community parameters vary about 2x across sources
   (von Benzon vs others), and Wu 2018 never ran its experiments. Automated structure selection with
   CFD/BEM/semi-empirical priors weighted by stated accuracy is open.
6. **A cross-vehicle external benchmark.** There is no open benchmark combining REMUS, SUBOFF, SIMMAN,
   CyberShip II, BlueROV2 and Otter as identification targets. hydroid could assemble one.

## (b) Strong baselines we must compare against
- **Hand-designed protocols:** decoupled single-DOF pool tests (Avila 2013); free-decay (Eng 2008);
  standard zigzag/turning (ITTC/SIMMAN). Integral-method LS (Ridao 2004) as the estimator.
- **Optimal-excitation baselines:** Panetsos & Kyriakopoulos 2026 (condition-number Bézier, tank pose
  bounds); Ljungberg et al. 2022 (FIM-convex sub-experiment dictionary + IV); a D-optimal PRS rudder
  sequence (*Ocean Eng.* 2019).
- **Online/adaptive:** Karras 2019 (recursive LS with tank collision avoidance); Harris/Whitcomb 2023
  nullspace adaptive; EKF augmented-state (Yoon & Rhee 2003 EBM style).
- **Learning-based:** a multi-output GP (Ariza Ramirez 2021); a hybrid polynomial+NN (Wang 2026); a
  PINN/neural ODE (arXiv:2504.20019, 2208.07333); SINDy (PySINDy).
- **Prior-only:** Prestero-style semi-empirical coefficients, Capytaine added mass, and community BlueROV2
  parameters (von Benzon 2022) with no identification at all. This is the floor any sysID must beat.

## (c) Candidate external-validation data
1. SIMMAN KVLCC2/KCS free-running zigzag and turning (+ shallow-water KVLCC2), the ship/ASV-class external
   check, if still downloadable.
2. DARPA SUBOFF captive derivatives (Roddy 1990), a torpedo-AUV coefficient ground truth.
3. REMUS 100 coefficients and sea-trial step responses (Prestero 2001).
4. CyberShip II tow-tank coefficients (Skjetne 2004).
5. BlueROV2: oceansystemslab trajectory dataset (with PWM), the *Sci. Data* 2025 mocap+tether set, and the
   CRB20 sysID logs. These are real open-frame data for the "identify from logs" claim, as long as licenses
   check out.
6. T200 performance data, an actuator ground truth for voltage-aware thrust models.

## (d) Do-not-claim list (already done)
- "First optimal excitation design for underwater vehicle sysID": Panetsos & Kyriakopoulos 2026.
- "First FIM-based experiment design for marine vessels": Ljungberg et al. 2022 and ship D-optimal input papers.
- "First to identify in a pool/tank" or "without a tow tank": Caccia 2000, Avila 2012/2013, Karras 2019, and others.
- "First to keep a vehicle inside the tank during automated sysID": Karras 2019 (collision avoidance) and
  Panetsos 2026 (pose bounds).
- "First uncertainty-aware data-driven marine dynamics": GP papers 2018-2021, stochastic PINN 2026.
- "First hybrid physics+NN AUV model from sea trials": Wang et al. 2026.
- "First GPU-batched marine simulator": MarineGym 2024/2025.
- "Standard maneuvers are poorly informative": Yoon & Rhee 2003, Revestido Herrero 2012.
- "Thruster-hull/thruster-thruster interaction matters": Caccia 2000, Palmer 2009.
- "First coupled 6-DOF identification of open-frame vehicles": Martin & Whitcomb 2014.

## 9. Open verification items (search budget exhausted)
- Primary numbers for RANS-vs-tow-tank error on maneuvering derivatives (REMUS, SUBOFF, KCS).
- Licenses: MSS, Stonefish, UUV Simulator, DAVE, Plankton, gz-sim, VRX, HoloOcean, MarineGym, OceanSim, and
  the BlueROV2 dataset repos.
- Whether simman2014.dk data downloads still work.
- Authors of several 2019-2026 journal items marked [UNVERIFIED] above.
- The Panetsos tank dimensions (PDF text extraction garbled the decimal points).
