# Framing proposal A: hydroid long journal paper (T-RO / RA-L style)

Written 2026-12-02 by a framing agent. Sources read: `paperloop/BRIEF.md`, `framework_v2/main.tex`,
`docs/reviews/G2_final_review_v2.md`, `docs/goal.md`, REPORTs (Q2-F1B, STRUCT-SEL, P3-T3/STRUCT-T3/AUDIT, C4B,
C1-SPARSE, EST-OE, T4-DATA), `REV-WAVES/analysis_plan_rev.json` + `analysis_rev.json`, `REV-LOCAL/stored_results.json`.

## 0. What the revision evidence changes (one paragraph, the basis for everything below)

The v2 thesis "model-form error, not data quantity" was attacked because no budget extension existed and because
data visibly help early (protocol_ls regret 2.53 at 300 s → 0.20 at 900 s, Q2-F1B). R1 now supplies the missing test
and it came out on the pre-registered "model_form_supported" branch: on fresh F1b seeds 500–519 protocol_ls mean final
regret is 0.187 (900 s), 0.188 (1800 s), 0.185 (3600 s); paired 3600−1800 Δ −0.003 [−0.010, +0.004]; final-state ready
at ε = 0.1 on 0/20 at every budget. On T3 (seeds 440–459) protocol_ls sits at 0.46 at all three budgets. So the
truthful claim is not "data do not matter" but **"more of the same water stops helping after roughly a quarter of an
hour, at a level set by model form"**. Combined with the in-class optimum φ* (mean regret 0.013, Q2-F1B) this gives a
sharp, defensible puzzle: *the identifier's class contains a control-ready model, and least squares on more data
converges to a different one*. R2 turns the reviewer's clamp objection into a finding: the prior-informed reverse-gain
clamp binds at 83 % of protocol_ls checkpoints (k_r negative at 80 %), and with raw or minimally projected cards no
non-clairvoyant arm reaches ε = 0.1 on any seed; headroom shrinks from 1.43 to 1.10 without the clamps, while drift does
not depend on them. Two things the new evidence does NOT license: (i) "data content does not matter" (R1c, u·v-exciting
excitation, is pending; STRUCT-SEL's 0/20 readiness was attributed to poor u·v excitation), and (ii) a tested mechanism
for the drift (the pseudo-true-parameter explanation is an interpretation; R3 mechanism check not reported). Also note
for honesty: on T3 the clairvoyant ceiling does still gain from more water (0.47 → 0.39, 17/20 seeds better, R1b), so
"more water" helps a planner that chooses data with truth access, not the practitioner protocol.

---

## 1. Title options

1. **What a Test Pool Can Decide: Control-Ready Identification of Marine Robots under Model-Form Error** ← PICK
   Rationale: promises exactly the constructive boundary the evidence supports (relative decisions yes, absolute
   certification no; more of the same water no, prior constraints and control validation yes) without the
   over-reaching "not data" contrast; "model-form error" names the cause; readable without internal terms.
2. **When More Water Stops Helping: Control-Oriented System Identification of Underwater Vehicles under Model-Form Error**
   Rationale: leads with the new, pre-registered plateau result (R1); vivid for practitioners; risk: invites the
   "data content vs data quantity" objection until R1c lands, and under-sells the relative-validation result.
3. **Best Fit, Wrong Controller: Why Identified Marine-Robot Models Fail in Closed Loop, and What Fixes Them**
   Rationale: names the mechanism (prediction-optimal ≠ control-optimal parameters; 0.6 % prediction vs divergence);
   catchy; risk: "what fixes them" over-promises, because no fix delivers absolute readiness certification.
4. **Judging Identified Models by the Controllers They Produce: A Pre-Registered Study of Marine-Robot Characterization in Confined Water**
   Rationale: foregrounds the evaluation methodology and pre-registration, which are genuine strengths; reads as a
   careful empirical study; risk: sounds like a benchmark paper and hides the findings.
5. **The Model Class Contains a Control-Ready Model; Least Squares Does Not Find It: Characterizing Marine Robots for Control**
   Rationale: states the central puzzle directly (φ* 0.013 vs plateau 0.19); memorable; risk: too long and
   statement-titles irritate some T-RO editors; true only for the F1b ROV (on T3 the base class needs added terms).
6. **Control-Ready Characterization of Marine Robots without a Velocity Log: An Estimation Core, an Arena Information Bound, and the Limits of In-Pool Certification**
   Rationale: the tools-first title, safest for a methods venue; risk: repeats v2's "tools then findings" dilution and
   puts the weakest-evidenced components (in-class OE gain, 1-DOF-only certificate) in the headline.

## 2. Narrative architectures

### Architecture I: "The fit-versus-control gap" (diagnosis first, tools as instruments)  ← PICK
Order the reader experiences:
1. Problem and measuring stick: control regret on truth outside the identifier's class; ε; time to readiness; truth
   tiers (F1b, CFD-anchored T3 validated on SUBOFF, real logs). Pre-registration and disjoint seeds stated once.
2. Instruments, compactly (one section, ~2.5 pp): the estimation core and the arena information certificate, each
   with its own validation, honestly labelled (OE vs EE in-class; real-log thrust finding; certificate exact and
   lag-aware but 1-DOF only, H1b not supported). Their role in the story: they narrow the two obvious alternative
   explanations ("the estimator was weak", "the pool did not contain the information"); the certificate does so only
   for decoupled 1-DOF modes, and CORE-TTR (pending) is what would close the first for time to readiness.
3. The puzzle: the class contains a near-ideal model (φ* 0.013), the tuned protocol approaches but plateaus (0.19 at
   15, 30 and 60 min; 0/20 ready; T3 0.46 flat). More of the same water stops helping.
4. The mechanism: least squares converges to prediction-optimal parameters, which under model-form error are
   physically implausible (negative reverse gains, low sway inertia). Prior-informed constraints are load-bearing
   (R2: without them nothing practical becomes ready). On CFD truth a 0.6 %-prediction lift term decides divergence.
   Prior-informed vs minimal admissibility (T3 floor 29.6) is spelled out here.
5. Consequences for any criterion computed inside the class: adaptive design misses existing headroom (clairvoyant
   1.33–1.87× at ε 0.1, ε- and clamp-dependent), parameter-uncertainty stopping fires falsely or never, readiness once
   reached is usually lost (hysteresis-robust counts). The two killed adaptive designs appear here as predicted
   failures, not as a list of disappointments.
6. What outside-the-class signals can do: closed-loop validation ranks candidates on the same vehicle → structure
   selection and best-card retention work (relative); an absolute threshold cannot certify readiness because the
   reference cost is unobservable (C4b). A short formal observation makes the relative/absolute split precise.
7. Discussion: what this means for practice (constrain with priors, select structure by control, spend validation
   water on comparisons, report the plateau), open problem (estimating the reference cost), scope.

Contribution hierarchy: (1) EMPIRICAL, primary: the account of what limits control-ready characterization under
model-form error (plateau, implausible-parameter mechanism, prior constraints load-bearing, in-class criteria fail
for design/stopping, fragile readiness). (2) METHODOLOGICAL: control-validated relative decisions (structure selection,
best-card retention) and the relative-vs-absolute observation (light THEORETICAL content: a one-line proposition that
the reference cost cancels in within-vehicle comparisons and is required for any absolute threshold). (3)
METHODOLOGICAL + THEORETICAL instruments: estimation core; arena information certificate (exact-arithmetic moment-SOS
bound). (4) BENCHMARK / INFRASTRUCTURE: out-of-class truth tiers incl. CFD-anchored ROV, regret protocol with
pre-registered plans, model-card exports and ROS 2 adapter.

### Architecture II: "The practitioner's decisions" (one section per decision of a characterization campaign)
Sections follow the goal anchor's decision variables: which data to trust (qualification, closed-loop detection, real
logs) → what this pool can teach (certificate) → how to excite (design arms, headroom) → what model to fit (structure,
prior constraints) → how much water (plateau) → when to stop (C4, C4b; relative vs absolute). Each section ends with a
verdict line: solved / partly solved / open. Hierarchy: methodological and empirical weighted equally per decision;
tools are contributions in the decision they serve. Strength: maps 1:1 to the goal and to how a lab works; easy to
read selectively. Weakness: it is the v2 eight-item list in a different order; the unifying cause appears only in the
discussion, so reviewers again see "many partial results"; the most striking finding (plateau + implausible
parameters) is buried in the middle.

### Architecture III: "Instruments and benchmark" (methods paper; findings as what the benchmark reveals)
Leads with the estimation core and certificate as the main contributions, then the out-of-class benchmark and regret
protocol, then "what the benchmark reveals" as a results section. Hierarchy: methodological/theoretical primary,
infrastructure second, empirical third. Strength: conventional for T-RO, credits the engineering. Weakness: the
tools' strongest numbers are in-class (OE 4–7×) or modest on real data (cross-bag gain roughly 8–13 %), the
certificate's 3-DOF hypothesis failed, and CORE-TTR (the tool's effect on time to readiness, required by the goal) is
still pending; a reviewer would judge the paper on its weakest evidence. It also invites the same "tools then
unrelated findings" critique the v2 review made.

### Why Architecture I
- It is the only architecture in which every finding, including the negative ones, is an instance of one stated
  cause, which replaces the reviewer-rejected "every failure has the same cause" assertion with a demonstrated chain:
  puzzle (R1 + φ*) → mechanism (AUDIT, R2, STRUCT-T3) → consequences (Q2-F1B, C2B, C4-STOP, drift) → remedy with a
  limit (STRUCT-SEL, C4B).
- The new evidence makes its opening load-bearing and pre-registered: the plateau is a frozen reading rule's outcome,
  not an interpretation, and R2 converts the clamp weakness into the mechanism section's central experiment.
- It gives the tools a precise, defensible role (narrowing the "weak estimator" and "not enough information"
  explanations, with φ* 0.013 showing the class itself is not the bottleneck on F1b) without resting the paper on
  in-class numbers.
- It ends constructively (relative decisions work) and names the open problem precisely (reference cost), which is
  what T-RO reviewers reward over a list of failures.
- It keeps the merged contribution list at four items.

## 3. Abstract (pick; ~225 words, 8 numbers)

> A team that builds or modifies a marine robot needs a model its controller can rely on, yet usually has only a
> small pool, no Doppler velocity log and logs of uncertain quality. We judge identified models by the closed-loop
> regret of controllers synthesized from them, on simulated vehicles richer than the identifier's model class, one
> with hydrodynamics from validated CFD. Our instruments are an estimation core for designed, manual
> and logged data without velocity sensing, and an exactly certified bound on the information a pool can yield. For
> an open-frame ROV the model class contains a nearly ideal model (mean regret 0.013), yet a tuned least-squares
> protocol plateaus at regret 0.19 whether given 15 or 60 minutes of water, ready on 0 of 20 vehicles. Least squares
> absorbs the missing physics into parameters no vehicle has: without prior-informed physical constraints no
> practical method becomes ready, and on CFD-anchored truth two lift terms that change held-out prediction by 0.6 %
> decide whether the closed loop diverges. Criteria computed inside the model class mislead alike: information-based
> adaptive designs miss headroom a clairvoyant planner reveals, uncertainty-based stopping fires falsely or never,
> and readiness once reached is usually lost. In-pool closed-loop validation supports relative decisions:
> selecting structure by it lowers deployed regret by 0.16 using 52 s of water. Certifying absolute readiness remains
> open: the the reference cost is unobservable in the pool.

Number trace (comment list, for `claims_trace.csv`):
- "mean regret 0.013" — `docs/experiments/Q2-F1B/REPORT.md` ("phi_star mean regret 0.013"), F1b seeds 0–19.
- "regret 0.19" — `docs/experiments/REV-WAVES/analysis_rev.json` R1a.per_budget.{900,3600}.protocol_ls.final_regret.mean
  = 0.1867 / 0.1847 (R1_reading.protocol_ls_mean_final_regret_3600 = 0.1847), F1b seeds 500–519.
- "15 or 60 minutes" — same file, budgets 900 s and 3600 s (`analysis_plan_rev.json` R1a.budget).
- "0 of 20" — same file, R1_reading.protocol_ls_final_ready_eps0p1_3600 = 0.0 (and eps0.1.final_ready 0.0 at 900/1800).
- "without prior-informed constraints no practical method becomes ready" (no number, but traced) — `analysis_rev.json`
  R2.per_variant.{raw,min}.per_arm.{protocol_ls,c2}.eps0.1.n_crossed = 0.
- "0.6 %" — `docs/experiments/P3-T3/REPORT.md` (STRUCT-T3 section: "median held-out gain 0.6 %"); divergence 10/20
  base vs 0/20 augmented, same file.
- "0.16" — `docs/experiments/STRUCT-SEL/REPORT.md` paired (b) − (a) −0.157 [−0.279, −0.059].
- "52 s" — same file, "Validation water 52.2 s/seed".
- "readiness once reached is usually lost" (no number in abstract) — `docs/experiments/REV-LOCAL/stored_results.json`
  drift_pooled.ceiling_ttr.0.1 n_hyst 14 / n_crossed 21; protocol_ls 5/8; R1a ceiling hyst 0.92 (`analysis_rev.json`).
- "CFD validated against experiment" — `docs/experiments/CFD-LEAN/REPORT.md` (SUBOFF drag −4.5 %, side force −10.7 %).
- "misses headroom that a clairvoyant planner reveals" — Q2-F1B 1.43 [1.19, 1.81]; C2B 1.33 [1.10, 1.71]; R1a 1.87
  [1.45, 2.68] (`analysis_rev.json` R1a.contrasts.900.protocol_ls/ceiling_ttr@eps0.1); C2 0.97/0.93, C2b 0.94.

Abstract notes: "no practical method" = no non-clairvoyant arm (protocol_ls, C2); the clairvoyant ceiling crosses on
4/20 raw, which the results section must say. The ε-dependence and clamp-dependence of the headroom go in the results,
not the abstract (the abstract makes no headroom magnitude claim for exactly that reason).

## 4. Introduction draft (LaTeX-ready, ~1,150 words)

```latex
\section{Introduction}\label{sec:intro}
Every team that builds or modifies a marine robot has to characterize it: identify the added mass, damping, thrust
maps and actuator lag that its controller depends on. The test space is usually a pool too small for the vehicle to
reach steady state, velocity from a Doppler velocity log (DVL) is often unavailable, and the logs a team already has
are closed-loop, misaligned in time and record commanded rather than delivered thrust~\cite{forssell1999,soderstrom2007}.
Standard manoeuvres leave coefficients collinear~\cite{yoon2003}, and the most reused parameter table for a popular
commercial ROV was estimated rather than identified~\cite{wu2018,vonbenzon2022}. The field has answered with better and
more data: identification from onboard sensors~\cite{caccia2000,avila2013}, automated tank identification with
collision avoidance~\cite{karras2019}, optimised excitation inside a tank~\cite{panetsos2026}, and physically
consistent estimation with uncertainty~\cite{morgan2026}. These works judge the outcome by parameter or prediction
error, and mostly against data generated by the identifier's own model.

A team, however, does not want parameters; it wants a controller that works. We therefore judge every identified
model by its \emph{control regret}: the relative increase in closed-loop cost when a controller, synthesized from the
model by a fixed recipe, flies the true vehicle, compared with the same recipe applied to an oracle-data model fitted
to unlimited noise-free data. A model is \emph{control-ready} at level $\varepsilon$ if its regret is at most
$\varepsilon$; we use $\varepsilon=0.1$ throughout. This is the identification-for-control
view~\cite{gevers2005,hjalmarsson2005} made operational for a confined test space and a finite water budget. The
second ingredient is the truth that regret is measured on. A real vehicle is always richer than the model class an
identifier fits, and we call the unrepresentable part \emph{model-form error}. We therefore evaluate on simulated
vehicles built outside the identifier's class: a gate truth that adds cross-flow drag, thruster--hull interaction,
wall effects, fluid memory and tether drag to a standard Fossen-class model~\cite{fossen2021handbook}, and a truth
whose ROV hydrodynamics are replaced by RANS-CFD force fields validated against DARPA
SUBOFF~\cite{roddy1990,liu1998suboff}. Model-form error is known to bias physical parameter
estimates~\cite{brynjarsdottir2014} [NEW-CITE: Kennedy and O'Hagan 2001, Bayesian calibration of computer models] and to
make covariance-based uncertainty unreliable~\cite{raue2009}. What has not been measured is what it does to the
decisions of a characterization campaign: how much water to spend, how to excite the vehicle, which model structure to
fit, and when to stop.

Measured this way, the difficulty is not where the usual answer looks for it. For an open-frame ROV, the identifier's
model class contains a nearly ideal model, with mean regret 0.013 over twenty randomized vehicles. A tuned
practitioner protocol fitted by least squares closes most of the gap from the prior in its first quarter hour and then
stops improving: on twenty fresh vehicles its mean regret is 0.19 after 15, 30 and 60 minutes of water, and none of
them is control-ready at the end of any of these budgets, an outcome that an analysis rule fixed before the runs
classifies as limited by model form rather than by data quantity. On the CFD-anchored truth the same protocol sits at
0.46 at all three budgets. Least squares converges to the parameters that best predict the logged data, and under
model-form error these are not the parameters that best serve the controller [NEW-CITE: Ljung 1999, System
Identification, ch.~8 on bias distribution and the pseudo-true parameter]. Often they are not parameters any vehicle
could have: the fits return negative reverse thrust gains and too little sway inertia. Without bounds on those
quantities taken from the prior model, neither the tuned protocol nor an adaptive design reaches readiness on any of
twenty vehicles. On the CFD-anchored truth, two lift terms that the identifier lacks change held-out prediction by
0.6\% yet decide whether the closed loop diverges.

The same misalignment accounts for a series of failures that would otherwise look unrelated. A criterion computed
inside the identifier's class, such as fit residual, parameter covariance or the regret a model predicts about
itself, is being asked a question about the true vehicle, and under model-form error it answers wrongly. Information-
optimal and readiness-aimed adaptive designs both lose to the tuned protocol, although a planner with access to the
truth shows that the choice of excitation could reach readiness markedly sooner. Stopping rules based on parameter
uncertainty stop falsely or never, and readiness, when it is reached, is usually lost again as data accumulate. What
works draws on information from outside the class. Prior-informed physical constraints keep the fit where controllers
behave. Short closed-loop validation flights in the pool rank candidate models on the same vehicle correctly, so they
can choose between model structures or retain the best model seen so far; selecting structure this way rather than by
prediction lowers deployed regret, using under a minute of validation water per vehicle. Validation cannot, however,
certify that a single model is ready, because regret is relative to the cost achieved by the oracle-data controller
on that vehicle, and the pool never reveals that cost. A pool can make relative decisions; it cannot, by itself,
certify absolute readiness.

Two instruments make these measurements possible and narrow the alternative explanations. The first is an estimation core that turns designed experiments, manual driving and existing logs into the same model
card through one code path, without DVL. It qualifies logs automatically, fits only the parameter ratios that are
identifiable without a force reference, by multiple-shooting output error~\cite{ribeiro2020} with input delay and
lag, and detects closed-loop segments~\cite{forssell1999}. On public BlueROV2 logs from two
laboratories~\cite{khanmeh2026,torroba2026} it traces naive mass estimates of 1.6--2.9 times the published values to
installed thrust of about half the bench thruster curve. The second is an arena information certificate: an
occupation-measure moment-SOS upper bound~\cite{lasserre2008,decastro2019} on the Fisher information that any admissible
finite-horizon experiment in a given pool can collect, certified in exact arithmetic and aware of actuator lag. It is
tight for decoupled modes and can declare in advance that a pool cannot identify a coefficient; our results show that
on out-of-class truth, information is seldom what decides readiness.

The contributions are four.
\begin{enumerate}
\item An evaluation methodology for characterization that scores models by closed-loop regret on truths outside the
  identifier's class, including a CFD-anchored ROV, with analysis plans fixed before results, tuning seeds disjoint
  from report seeds, water time that charges decision latency and resets, and an independent reproduction from raw
  data (Secs.~\ref{sec:problem}, \ref{sec:repro}).
\item An empirical account of what limits control-ready characterization under model-form error: a plateau in regret
  that more of the same water does not remove, its mechanism in physically implausible least-squares parameters, the
  load-bearing role of prior-informed constraints, and the resulting failure of in-class criteria for adaptive design
  and stopping, including two adaptive designs of our own that their pre-registered rules rejected
  (Secs.~\ref{sec:plateau}--\ref{sec:inclass}).
\item Control-validated relative decisions: structure selection and model retention by short in-pool closed-loop
  validation, which outperform prediction-based selection, together with the observation that the unknown reference
  cost cancels in such comparisons but blocks any absolute in-pool certificate of readiness (Sec.~\ref{sec:relative}).
\item Two instruments: an estimation core for autonomous, manual and log data without DVL, demonstrated on real
  BlueROV2 logs from two laboratories, and an exactly certified arena information bound with a feasibility predictor;
  both are implemented in a simulator-agnostic tool that exports controller-ready model cards and a ROS~2 adapter
  (Sec.~\ref{sec:instruments}).
\end{enumerate}
We do not claim novelty for optimal excitation of underwater vehicles, automated tank identification, physically
consistent added mass, the identification-for-control principle or decision-oriented
stopping~\cite{karras2019,panetsos2026,wensing2018,gevers2005,bombois2006,cheng2025stopping}; our addition is to
measure, on truth outside the identifier's class, where control readiness is actually won and lost. The design, drift
and stopping results concern one vehicle family, one $18\times12$~m pool and LQR synthesis, on truths we constructed;
no result is a claim about real-world performance, and Sec.~\ref{sec:limits} states the remaining gaps once.
Whether richer excitation of the missing coupling, rather than more of the same protocol, lifts the plateau is tested
in Sec.~\ref{sec:plateau} \pending{R1c}.
```

Notes on the intro:
- Numbers used: 0.013 (Q2-F1B), 0.19 at 15/30/60 min and 0/20 (REV-WAVES R1a), 0.46 (REV-WAVES R1b protocol_ls
  final_regret.mean 0.462/0.462/0.465), "twenty vehicles" for raw/min no-readiness (REV-WAVES R2), 0.6 % (STRUCT-T3 in
  P3-T3/REPORT.md), 1.6–2.9 and "about half" (T4-DATA, EST-QUAL: k = 0.48 ± 0.08, 0.59 ± 0.10).
- "readiness, when reached, is usually lost": REV-LOCAL drift_pooled (ceiling 14/21, protocol_ls 5/8 at ε 0.1,
  hysteresis rule); R1a ceiling 12/13 (0.92). The results section must add that protocol_ls's ε 0.2 crossings show 0
  hysteresis re-exceedances (single-checkpoint excursions only), so "usually lost" applies at ε 0.1.
- "markedly sooner": intentionally unquantified in the intro; the results give 1.43 [1.19, 1.81], 1.33 [1.10, 1.71],
  1.87 [1.45, 2.68] at ε 0.1, together with ε 0.2 (1.09 [0.75, 1.77], no headroom) and the raw/min clamp variant (1.10).
- Kill rules referenced: C2 0.97 [0.87, 1.07] and 0.93 [0.84, 0.99] (Q2-F1B), C2b 0.94 [0.88, 0.99] (C2B).
- Section labels (sec:plateau, sec:inclass, sec:relative, sec:instruments, sec:limits) assume Architecture I.
- \pending{R1c} must be removed or rewritten when R1c lands; if R1c shows u·v excitation makes the augmented class
  ready, the intro's last paragraph and contribution 2 should read "more of the same water" explicitly (already
  phrased that way) and add a sentence that data *content* matters where quantity does not.

## 5a. Five undercommunicated strengths

1. The study tried hard to make its own methods win and reported when they lost. Both adaptive designs (information-
   optimal C2 and readiness-aimed C2b) were killed by rules written before the confirmatory runs, and the R1 reading
   rule fixed three possible thesis outcomes in advance. Readers should see that the negative results are the output of
   a falsification design, not of a weak implementation.
2. The baseline is a strong one. The winner is a practitioner protocol tuned on the same budget and disjoint
   development seeds as every other arm, water time charges decision latency, resets and validation flights, and the
   clairvoyant ceiling gives an explicit upper reference. Few identification-for-control studies compare against a
   tuned, not textbook, practitioner baseline.
3. The out-of-class truth has an external anchor. The CFD pipeline was validated on DARPA SUBOFF against experiment
   (drag −4.5 %, side force −10.7 %, yaw moment +3.2 %, with grid-convergence indices), and its held-out anchors
   exposed concrete errors in hand-built cards (a REMUS-like N_r|r| about 12× the CFD value; missing catamaran hull lift,
   sway force under-predicted 5.8–6.4×). That is a reusable result for anyone who builds marine simulators.
4. The real-log result is practically useful on its own. In two independent laboratories' BlueROV2 data the core
   explains inflated naive masses (1.6–2.9×) by installed thrust near half the bench T200 curve (k = 0.48 ± 0.08 and
   0.59 ± 0.10). This plausibly explains part of the up-to-2× spread of published parameter sets and tells a team what
   to anchor.
5. The evidence was audited and reproduced, and the audits changed the paper. Every headline number was recovered
   from raw per-run data by independent code within 5 %, 205 oracle cards were refitted after the T3 audit, a silent
   NaN-passes-the-floor bug was found and disclosed, and the EE baseline window was re-tuned when the reproducer
   flagged it. The R2 reproduction check (prior variant vs the original runs, max relative difference < 1 %) adds to
   this. A short "audit trail" paragraph with these items earns more reviewer trust than repeated hedges.

(Runner-up: the measuring stick itself separates a model-form floor (best in-class model vs oracle) from estimation
error, so "is the class adequate" and "did we estimate well" are answered separately; v2 never said this plainly.)

## 5b. Five hedges to state once (and where)

1. Scope (one family, one pool, LQR, constructed truths, no real pool trial). State once in the last intro paragraph
   (done above) and once in Limitations; individual results sections then say only "ROV, F1b" in table captions.
2. Prior-informed constraints. Define the projection once in the problem section (added mass ≥ 0.5 rigid-body mass,
   dissipative damping, reverse gain ≥ 0.2 of the prior card's), state that every F1b design arm uses it, and give R2
   there as a finding (binds at 83 % of checkpoints; without it no practical arm is ready; headroom 1.43 → 1.10; drift
   unchanged). After that, do not re-caveat each design or drift number; distinguish once from minimal admissibility
   (T3 floor 29.6).
3. The clairvoyant ceiling. Say once that it plans with truth rollouts, is an existence proof of headroom and not a
   method, and is not a global optimum (cheaper LQR proxy). Thereafter call it "the clairvoyant ceiling" without
   repeating why it is not deployable.
4. Confirmatory / exploratory / post-hoc status. One table (or a status column in the main results table) labels
   each result: confirmatory (Q2-F1B, C2B, STRUCT-SEL, C4B, R1, R2), exploratory (T3 design wave, P3 formally not met),
   post-hoc (H_R rescale after the torpedo look, 20-s sandwich block length, K9b). The text then uses the labels
   without re-explaining.
5. In-class vs out-of-class evidence for the estimation core. Label the OE-vs-EE table once as "simulated logs, truth
   in the identifier's class" and give the torpedo range and the modest real-log gain in the same table; do not attach
   "in-class" to every sentence about the core. Similarly the ε-dependence of headroom: one table with all ε levels
   and both tiers, referenced rather than re-hedged.
