# R1: review from an adjacent-field reader (ML / model-based RL / control, not marine robotics)

Read cold: `main.tex` and `build/main.pdf` (11 pp.). I did not open `proposals/`, other `reviews/` files or `BRIEF.md`.
Line numbers refer to `main.tex`.

---

## 0. The five fixes that matter most

1. **Explain the three model classes and the two references early.** "Identifier's class", "base class", "rich class",
   "oracle-data model $M^\star$", "floor" and "true-dynamics MPC" are all in play by p. 4. As an ML reader I could not
   tell whether $M^\star$ sits inside the identifier's class, so I could not tell what a negative "floor" means. One
   paragraph and one small nested-sets sketch would fix this (§3, C-6 to C-9).
2. **Give the central mechanism an intuition before the CFD details.** The paper's main idea is that least squares
   converges to the parameter that predicts best, and when a term is missing that parameter can be physically
   impossible. It is stated as a fact ("does what least squares must"), never explained. A two-line toy example would
   carry the whole paper (§3, C-16; §4, W-1).
3. **Say in Sec. III/IV, not on p. 6, that every arm already uses the prior-informed constraints.** I learned at line
   474 that the design results all depend on the constraints, and that the bounds were active on 83% of checkpoints.
   That reframed everything I had read before it (C-20).
4. **Make Proposition 1 match the failure it explains.** As written it is a soundness statement: a threshold certifies
   only vehicles with large $J^\star$. Yet the observed failure is that the bound (0.84) sits *below* every vehicle's
   reference cost (1.7 to 4.2), so it never fires. The reader has to work out alone that a 2.5× spread in $J^\star$
   across vehicles means no single bound can be both safe and reachable (C-31).
5. **Remove internal IDs and overloaded symbols.** Q2-F1B, C2B, C4-STOP, C4B, STRUCT-SEL, K9b, R1c and REV-LOCAL appear
   in the text. $\tau$ means task, thrust and Kendall's $\tau_b$. $\phi$ and $\varphi$ are different objects. "Sec. X"
   (Roman ten) looks like an unfilled placeholder (C-2, C-12, C-37).

---

## 1. Reading log, section by section

Severity: **H** means I lost the thread, **M** means I had to guess, **L** means a small speed bump.

### Title and abstract
- **C-1 (M)** "oracle-data model": I read it as "a model with access to the true dynamics" (a model-based RL oracle).
  It is actually *a model of a fixed rich form fitted to perfect data*. These are very different references. The
  first is an upper bound; the second can be beaten, as the paper later shows with negative signed regret.
- **C-1b (M)** "scale-free model card": neither "card" nor "scale-free" is explained here. "Card" made me think of
  ML model cards (documentation), not a parameter file plus exports.
- **C-1c (L)** "an exactly certified bound on what a pool can identify": I could not tell whether "exactly" means
  tight or verified in exact arithmetic. It means the latter.
- **C-1d (M)** "negative reverse thrust": does it mean the thruster pushes the wrong way when reversed? I had to guess.
  A short gloss would help: "a model in which reversing a thruster pushes the vehicle *forward*".
- **C-1e (M)** "quadrupling the water": "water" as a unit of time is a pleasant phrase, but the abstract never says
  "water time". Write "quadrupling the pool time".
- **C-1f (M)** "leaves its regret at 0.19 against a readiness threshold of 0.10": I could not tell whether 0.19 is
  close or far. It is about 2× the threshold, while the unconstrained methods sit at 238. Give one anchor.
- **C-1g (H)** "lowers deployed regret by 0.16": this reads as a large practical win. In Sec. VIII-C the regret
  falls from 1.30 to 1.14, about 11× the threshold, and *no* selector reaches readiness. The abstract should say so
  (see §2).

### I. Introduction
- **C-2 (M)** DVL is expanded, but its role is not: a DVL measures velocity directly, so without one the velocity
  must be inferred from position or heading. Lines 64–65 nearly say this; make it explicit.
- **C-3 (L)** "estimated rather than identified" [wu2018]: the distinction is unclear to an outsider. Does
  "estimated" mean guessed from geometry or CAD?
- **C-4 (M)** "carry thrust only as a command": the point, that the force actually produced is unknown, is left
  implicit.
- **C-5 (M)** Line 92 has "a gate truth" and "a second truth". "Truth" used as a count noun is unusual. "Gate" is
  never explained. I guessed it meant the truth used for go/no-go decisions; in fact it is a simulator. Define it at
  first use: "*truth* = the simulator that plays the real vehicle".
- **C-5b (L)** $uv$ (line 99): $u$ and $v$ are not defined as surge and sway velocity until never. The paper uses
  SNAME notation ($Y_{uv}$, $N_{ur}$, $M_u$) throughout without introducing it.
- **C-5c (M)** "the reverse-gain constraint is active at 83%... checkpoints": "checkpoint" is not defined anywhere.
  I assume it means each re-fit after a primitive.
- **C-5d (M)** Line 111, "crosses the readiness threshold on 13 of 20... only one is still ready at the end": "the
  end" here is 900 s, although the experiment was the 3600 s budget extension. I had to reconcile this with line 520.
- **C-5e (L)** "kill rules": a clinical-trial term that works, but say once that a kill rule is a pre-registered
  rule that stops a method if it misses a target.
- **C-2b (L)** Line 145: "Sec. X states the remaining limits once." In IEEE Roman numerals, X is ten, but every
  reader will take it as a placeholder. Write "Section X (Limitations)" or use `\ref` plus a name.

### II. Related work
- Fine for an ML reader. The objective-mismatch link (line 174) is the most useful sentence for my community; move a
  version of it into the intro (it is there briefly, but the related-work wording is sharper).

### III. Control-Ready Characterization
- **C-6 (H)** Eq. (1): $M^\star_v$ is the "best model in a rich class". Is the rich class a superset of the
  identifier's class? Is it fitted by the same least squares and so also physically implausible? (The appendix
  suggests oracle cards were audited, so it can be.) Why is the reference not the controller synthesized on the true
  dynamics? I had to infer the answer: the reference is meant to isolate the regret caused by *data*. Say this.
- **C-7 (H)** Negative signed regret and clipping: "a physically constrained card can beat it on a task". Why would a
  model with *less* data beat the oracle-data model? The reader needs the reason. LQR is a linear controller on a
  nonlinear vehicle, so the model that gives the best LQR gain is not the model that predicts best. This is the paper's
  thesis in miniature and should be said here, as a preview.
- **C-8 (M)** "floor" is defined in a subordinate clause inside the task-gate sentence. The idea is "the best regret
  this model class can ever reach, with infinite perfect data". It deserves its own sentence and symbol, for example
  $R_{\min}$.
- **C-9 (M)** Why must the floor be at most $\varepsilon/3$ rather than $\varepsilon$? Table II's caption then says
  "ready needs $\le\varepsilon/3$", which made me think readiness had two thresholds.
- **C-10 (M)** RMST appears without intuition. TTR is censored (most runs never become ready), so the mean is
  undefined. RMST is the area under the "not yet ready" survival curve up to the budget, that is, the mean TTR when
  every never-ready run is counted as taking the full budget.
- **C-11 (M)** "prior regret $\ge0.3$ and a gap to a no-model controller": what is a "no-model controller" (PID?) and
  what is "prior regret" (the regret of the card before any data)? "Prior card" itself is never defined. Where does it
  come from: datasheets, CAD, a hand-built Fossen model?
- **C-12 (H)** The truth ladder: F1, F1b, T3, T4. Why "F" and then "T"? Where are T1 and T2? A reader expects a
  numbered series. The method figure helps, but text and figure should present one ladder with one naming scheme.
- **C-12b (M)** "reproduces to $10^{-12}$": relative residual?
- **C-12c (L)** Jargon in the F1b list (Coandă interaction, rudder slipstream, wall images, fluid memory) is fine as
  a list, but a one-clause gloss of "wall images" and "fluid memory" would help.

### IV. Instruments
- **C-13 (H)** In $\dot\nu=C(\phi)\psi(\nu,a,V)$, $\nu$ is never defined as body-frame velocity $(u,v,r)$. $\Theta$ is
  undefined; I guess it is the damping and Coriolis coefficients. $C(\cdot)$ is undefined; I guess it reshapes $\phi$
  into a matrix.
- **C-14 (M)** The scale null direction is well explained for an expert, but the one-line physical intuition is
  missing: double the mass, the damping and the thrust, and the vehicle accelerates exactly the same, so without a
  scale or force sensor the data cannot tell them apart (see the replacement text).
- **C-15 (M)** Estimator vocabulary: multiple-shooting OE, AR(1) disturbance knots, noise-aware likelihood,
  block-sandwich covariance. ML readers know OE/EE as "rollout loss vs one-step loss". Saying so would immediately
  connect to model-based RL's multi-step loss literature.
- **C-15b (L)** "with known controller structure a detector tests whether the command is explained by state
  feedback": why does closed-loop data matter? The identifiability problem (inputs correlated with noise) is assumed
  knowledge.
- **C-16 (M)** Prior-informed constraints: the numbers (0.2, half, 10%) look arbitrary. How were they chosen, before
  or after seeing failures? What happens to sensitivity?
- **C-17 (H)** Arena certificate: here $\varphi(\nu)$ is a regressor while $\phi$ two sections earlier was the
  coefficient vector, and $F_T$ is then written with $\psi$. $\Sigma_a$ is undefined. Occupation measures, the
  Liouville equation and moment-SOS are packed into one paragraph. $\ell_D$ (drag length), $u_c$ (crossover speed),
  $U_{\rm term}$, $\Pi_3$ and $\Pi_4$ are named but not defined by formula. I could not reconstruct what was computed.
  I also lost track of *why* this section matters: Sec. VI-C closes by saying it is "rarely the question that decides
  readiness".

### V. Experimental Protocol
- **C-18 (M)** "arms" (trial vocabulary) works once defined; define it at first use as "competing
  characterization strategies".
- **C-19 (H)** $H_R$, "regret Hessian": the Hessian of what with respect to what, evaluated where? I assume it is
  $\nabla^2_\phi R$ at the current card, computed *under the identifier's model*. That assumption is exactly why C2
  fails later, so it must be explicit.
- **C-19b (M)** C2/C2b: where are C1 and C3? I later find C1 (certificate?) and C4 (stopping). Either use descriptive
  names ("greedy-info", "rollout-TTR") or explain the numbering. Also unclear: "structure-ensemble bias term",
  "null-space thruster patterns", "prior only".
- **C-19c (M)** Line 302–303 switches reference without warning: "leaves ROV MPC 80% more costly than MPC on the
  true dynamics". This is a *different* reference from $M^\star$. A reader who has just learned Eq. (1) is confused.
- **C-19d (L)** "the eight marginally, floor 0.0329 against 0.033": a pass by 0.0001 invites suspicion. Acknowledge it
  in one clause.
- **C-19e (M)** "Clairvoyant ceiling ... is not a global optimum": then why call it a ceiling? I suggest
  "clairvoyant reference design" or "oracle design". Its final regret on F1b (0.34) is *worse* than the tuned
  protocol's (0.19), which is surprising for something called a ceiling (C-24).
- **C-19f (M)** Statistics: the list of confirmatory IDs (Q2-F1B, C2B, C4-STOP, C4B, STRUCT-SEL) means nothing to a
  reader. Use section references.

### VI. Do the instruments work?
- **C-20a (L)** "NRMSE" and "5-s NRMSE": the rollout-horizon meaning is clear only after thought. Say "error of a 5-s
  open-loop prediction".
- **C-20b (M)** "Qualification matters more than the estimator": qualification of what? "Log qualification" (data
  cleaning) is introduced in Sec. IV-A but by name only.
- **C-20c (M)** Real logs: "bench T200 curve" assumes the reader knows the T200 thruster. The mass-inflation
  explanation is the clearest real-world story in the paper and deserves one intuitive sentence (see the replacement
  text). "$M_u/k=31.6$": units?
- **C-20d (L)** The certificate results (99 test cells, certified-to-numeric ratio, AUC) are dense, and their
  relation to the main story is unclear.

### VII. What decides control readiness
- **C-16b (H)** Lines 420–424: "does what least squares must: it returns the best predictor it can represent,
  absorbing the missing lift into $Y_{ur}$, $Y_v$ and the actuator model". This is *the* key sentence, and there is no
  intuition for why absorbing a missing term produces *negative* thrust gains. It is a classic
  omitted-variable-bias story and should be told as one.
- **C-16c (M)** "7.50 [2.13, 12.87], seventy-five times the readiness threshold": the bracketed interval is not
  labelled (95% CI of the mean?). And 75× compares to $\varepsilon$, while the floor criterion is $\varepsilon/3$.
- **C-16d (M)** "converting to shared thruster gains alone leaves the mean reverse gain negative": what are shared
  gains (one gain for all thrusters)? Why would that help?
- **C-16e (M)** "a held-out predictive adequacy test flags the omission on 8 of 20": which test? This is important:
  it says that standard model checking catches the problem 40% of the time.
- **C-16f (M)** Table II: with MPC, the constrained base class has floor 3.43 on the step task, so the constraints do
  *not* rescue MPC. The text says "constraints suffice where the task tolerates the missing structure". This
  qualification of the headline deserves equal billing with the LQR result. Readers who only read the abstract will
  think constraints are a general fix.
- **C-20 (H)** Lines 466–474: "where it had been hidden by the constraints". This is the point where I realized every
  F1b result had always used prior-informed projection. Say it upfront (Sec. V, "All arms share... the constraints"
  is too quiet).
- **C-21 (M)** "regret at the evaluation cap of $10^3$" and the medians of 238 and 447: what does a regret of 238
  mean physically? Probably a near-divergent controller. Give one gloss.
- **C-22 (H)** Plateau, line 498: "Least squares on more of the same data converges to a different member." This is
  the second key insight and gets one sentence. Explain the *pseudo-true parameter*: with more data, least squares
  converges to the parameter minimizing *prediction* error under the protocol's input distribution. That parameter is
  fixed by the data distribution, not by the controller, and it is not the identifier-class member with regret
  0.013.
- **C-23 (L)** Fig. 6 plots *median* and IQR; the text reports *means* (0.187). Make them consistent.
- **C-24 (H)** The ceiling's final regret is worse than the protocol's (0.34 vs 0.19), yet it reaches readiness
  1.4–1.9× faster. I had to read Sec. VII-C to resolve this (it reaches readiness, then drifts away). Put one sentence
  at line 501 pointing forward.
- **C-25 (H)** Fragility: "lost readiness ... on 12 of those 13, and was still ready on only one vehicle at 900 s".
  Fig. 7 panels show "21 of 60 runs reached" and "n = 40", which do not obviously match any number in the text, and
  the caption does not say which seed sets are pooled. The *why* is a single hedged sentence ("later data pulling the
  fit toward the best predictor"). An ML reader would immediately ask: is this just noise around the threshold? The
  hysteresis rule answers that, but say so explicitly ("not threshold chatter: we require 1.5ε on two consecutive
  checkpoints").
- **C-26 (M)** "headroom": define it once as "how much faster a better experiment could reach readiness, measured by
  the clairvoyant reference".
- **C-27 (M)** Sec. VII-E is explicitly exploratory and hard to follow. "Under the minimal admissibility projection the
  frozen task gate finds no TTR task there" needs unpacking: no task qualifies because the floor is too high.
- **C-27b (L)** Kendall $\tau_b$: yet another $\tau$.

### VIII. What a pool can decide
- **C-28 (H)** C4: $S_t=W_t+B_t$, "anytime-valid confidence ellipsoid", "structure ensemble", "pseudo-true
  parameters" (first use of this crucial term, and it should come in Sec. VII), "extreme points", "envelope verdicts"
  (never defined) and "trend only". Too much is new at once.
- **C-29 (M)** "overstating it 20–150×": overstated relative to what? The quadratic map vs the true regret?
- **C-30 (M)** Table IV: "C4b, in-pool validation: no stops (both arms)": which two arms?
- **C-31 (H)** Proposition 1: see §0, item 4. I also could not tell whether the in-pool validated cost $\hat J$ is the
  *same* task cost as $J$ in Eq. (1). If validation flies a shorter, pool-sized version of the task, $\hat J$ and $J$
  differ, and "comparison is equivalent to comparing regrets" holds only up to that mismatch (Spearman 0.61/0.41
  suggests a large mismatch). State the assumption.
- **C-32 (M)** "Keeping the best-validated card instead of the last one counters drift": this is a nice practical
  result, but it is buried, and its result is "partial".
- **C-33 (H)** Sec. VIII-C: "picked the oracle-best class on 15 of 20" and "no selector, the oracle included, reached
  a control-ready class on any vehicle". The oracle here is an *oracle selector*, a third use of "oracle". Also: mean
  deployed regret is 1.14, so even after the "fix" the deployed controller is 11× from ready. This is the biggest gap
  between what the abstract makes me think and what the paper shows.
- **C-33b (L)** "tied on 12": both selectors picked the same class, I assume.

### IX–XI, Appendices
- **C-34 (M)** Discussion: "the constraints, not the data, decided controllability in every tier we tested". Yet
  Table II shows step/MPC at 3.43 even with constraints. "Every tier" overreaches unless it is qualified as "under
  LQR".
- **C-35 (L)** Limitations: "Stonefish" appears for the first time with no description (an underwater robot
  simulator). Also "rankings were sensitive to damping realism": which rankings?
- **C-36 (L)** Appendix B is entirely pending, and three figures (1, 4, 5, 8) are placeholders. Fig. 4 is the
  "signature figure", and the paper's story currently has no picture.
- **C-37 (L)** Appendix C: "the K9b diagnostic" is meaningless to a reader. Describe what it checks.

---

## 2. What I thought the paper found vs what it found

### After the title, abstract, captions and headings only
1. Fitting marine-robot models by least squares produces models that predict well but describe impossible vehicles,
   and controllers built from them fail. I assumed this was shown on all three vehicles in Fig. 1, possibly including
   real ones.
2. Adding physical constraints fixes this *generally* (for both LQR and MPC, since Fig. 2 names both).
3. More data does not help: regret plateaus at 0.19, so practical methods are "close" to ready.
4. Adaptive experiment design (information-based) does not help.
5. Stopping rules based on uncertainty fail.
6. Validation flights can rank models, and choosing structure by them gives deployable models (regret down by 0.16,
   which I read as "from about 0.25 to ready").
7. Real BlueROV2 logs validate the approach end to end.
8. A certified "what can a pool identify" bound is a central tool used to plan experiments.
9. From Table II's caption: readiness means regret at most $\varepsilon/3=0.033$.

### After the full read
1. Correct in mechanism, but the headline is **one ROV family, simulated, LQR only**. The catamaran and the torpedo
   drop out at the task gate because their prior models are already near-ready.
2. **Not general.** Under MPC the constrained base class still has floor 3.43 on the step task; only adding the
   missing terms rescues MPC. And the design results all *already* used the constraints.
3. **Farther from ready than the abstract suggests.** On CFD-anchored truth the protocol sits at 0.46 at every budget,
   and nothing practical ever ends ready.
4. Correct. The interesting nuance (headroom exists only at $\varepsilon=0.1$ and only with constraints) is missing
   from the abstract.
5. Correct.
6. **Big divergence.** Regret drops from 1.30 to 1.14; no selector, the oracle selector included, reaches readiness.
   The result is that *ranking* works, not that the deployed model is usable.
7. **Divergence.** Real logs test only the estimator (mass and thrust attribution, prediction). No closed-loop or
   readiness claim touches real data.
8. **Divergence.** The certificate is a side instrument, valid usefully only for decoupled 1-DOF modes, and the paper
   itself says it is rarely what decides readiness.
9. **Divergence.** Readiness is $\varepsilon=0.1$; $\varepsilon/3$ is an entry criterion for *tasks*.

**Fixes for the abstract:** add "for an open-frame ROV under LQR, in simulation" next to the headline. Report the
structure-selection result as "from 1.30 to 1.14 (neither ready)", or as the ranking statistic (15/20 vs 10/20 best
structure picked). Say that real logs test the estimator. Change the Table II caption to "a task is admitted only if
the class floor is $\le\varepsilon/3$".

---

## 3. Replacement prose (LaTeX-ready)

### R-A. Notation box for marine terms (insert at the start of Sec. III-A)
```latex
\emph{Notation.} We follow marine convention: $\nu=(u,v,r)$ is body-frame velocity (surge, sway, yaw rate);
a coefficient such as $Y_{uv}$ is the sway force ($Y$) per unit of the product $uv$, and $N_{ur}$ the yaw moment
($N$) per unit $ur$; $M_u$ is the surge inertia including added mass, the water the vehicle must accelerate with it.
A \emph{truth} is the simulator that plays the role of the real vehicle; an \emph{arm} is one complete
characterization strategy (which experiments to run and how to fit); a \emph{checkpoint} is a re-fit after each
experiment primitive.
```

### R-B. Three classes and two references (replace lines 207–212, after Eq. 1)
```latex
Three model classes appear in this paper. The \emph{identifier's class} is the parametric form a team would fit
(the \emph{base} class; Sec.~\ref{sec:core}). A \emph{rich class} adds terms the identifier lacks, and
the \emph{true vehicle} $f_v$ lies outside both. The reference $\Mstar_v$ is the rich-class model fitted to
unlimited noise-free data: it removes the cost of having little or noisy data while keeping the cost of using a
model at all, so regret isolates what better \emph{characterization} could still buy. We do not use a controller
designed on $f_v$ itself as the reference, because no characterization method could approach it and every regret
would be dominated by model form.

$\Mstar_v$ is a reference, not a ceiling. LQR is a linear controller of a nonlinear vehicle, so the model that
predicts best is not necessarily the one whose LQR gain performs best; a card that predicts slightly worse can
produce a better controller. Regret can therefore be negative. We clip it per task, $[\cdot]^+$, so that a win on
one task cannot hide a loss on another, and we report the signed value wherever we compare a class's
\emph{floor}, $R_{\min}$: the regret of the best identifier-class model with infinite perfect data, the most
any amount of data could achieve in that class.
```

### R-C. RMST in one sentence (append after "restricted mean survival time")
```latex
Because many runs never become ready, the mean TTR is undefined; RMST is the area under the ``not yet ready''
curve up to the budget, i.e.\ the mean TTR when a run that never becomes ready is counted as taking the whole budget.
A ratio $\mathrm{RMST}(\text{protocol})/\mathrm{RMST}(\text{arm})>1$ means the arm reaches readiness sooner.
```

### R-D. Scale null direction (replace "Without a force reference ... identifiable" in Sec. IV-A)
```latex
Without a force reference, the data cannot distinguish a vehicle from a copy with twice the mass, twice the
damping and twice the thrust: both accelerate identically under every command. The sensitivity Jacobian
therefore has an exact null direction, and only ratios such as thrust per unit mass, $k/M$, and damping per unit
mass, $D/M$, are identifiable. This is also all an LQR or MPC design needs, since it uses accelerations per
command.
```

### R-E. OE vs EE for ML readers (append to the estimator paragraph)
```latex
In machine-learning terms, equation error is a one-step regression of numerically differentiated velocity
on the regressor, and output error is a multi-step rollout loss on the measured pose; without a DVL the
differentiated velocity is noisy, and the rollout loss avoids differentiating it at all.
```

### R-F. Why the best fit is an impossible vehicle (insert before "Fitted to unlimited noise-free T3 data", line 420)
```latex
Why should more and better data produce a vehicle that cannot exist? Least squares does not look for the true
coefficients; it looks for the coefficients that best \emph{predict} the data, and when a term is missing it lets
the terms it has stand in for it. Suppose the true sway force contains $Y_{uv}uv$, but the model can only write
$Y_v v + k_i\,T_i$ in terms of sway velocity and thruster forces. During a manoeuvre in which surge $u$ correlates
with which thrusters run in reverse, the cheapest way to reproduce the missing $uv$ force is to change the reverse
thrust gains $k_i$, if necessary to negative values. The resulting model predicts nearly as well, because the
correlation holds on the training manoeuvres. A controller, however, uses the model counterfactually: it asks
what happens if it reverses thruster $i$, and the model answers ``the vehicle moves the other way''. The
prediction-optimal parameter is the statistician's \emph{pseudo-true} parameter under misspecification
\cite{brynjarsdottir2014}; nothing forces it to be physically admissible, and nothing forces it to be good for
control.
```
(Check the precise correlation story against what actually happens on T3; if the absorption goes mainly through
$Y_{ur}$, rewrite the toy with $ur$ in place of the thruster correlation. Keep the *counterfactual vs
correlational* framing, which is what will land with ML readers. It is the same reason a confounded regression
fails under intervention.)

### R-G. State the constraint dependence early (add to the end of Sec. IV-B)
```latex
These bounds are not a cosmetic post-processing step: on the gate truth the reverse-gain bound is active at 83\%
of the tuned protocol's checkpoints, and without it no practical arm becomes ready
(Sec.~\ref{sec:plausible}). Every design, drift and stopping result in this paper is therefore a result about
least squares \emph{with} prior-informed constraints.
```

### R-H. Why more data converges elsewhere (replace the last two sentences of Sec. VII-B, para. 1)
```latex
The identifier class is not the obstacle on F1b: its best member reaches mean regret 0.013. But least squares does
not converge to that member. With more data from the same protocol it converges to the member that best
\emph{predicts} the protocol's manoeuvres, the pseudo-true parameter, which is fixed by the distribution of
inputs the protocol produces rather than by what the controller needs. More of the same water only pins the
estimate more tightly to that point; changing \emph{which} manoeuvres are flown is what can move it.
```

### R-I. Bridge the ceiling paradox (insert after "remains worse than the tuned protocol's", line 499)
```latex
That the clairvoyant design reaches readiness sooner (Sec.~\ref{sec:design}) yet ends with higher regret is not
a contradiction: it passes through ready cards early and then, as data accumulate, the fit moves away from them,
which Sec.~\ref{sec:fragile} quantifies.
```

### R-J. Rule out threshold chatter (Sec. VII-C, after the first sentence)
```latex
This is not noise around the threshold: a card counts as having lost readiness only if its regret exceeds
$1.5\eps$ at two consecutive checkpoints, i.e.\ it moved at least 50\% past the threshold and stayed there.
```

### R-K. Proposition 1 discussion (replace lines 644–645, "In our runs the frozen bound...")
```latex
The proposition cuts both ways. A bound $\bar J$ set high certifies readiness falsely on vehicles whose reference
cost is low; a bound set low is never reached on vehicles whose reference cost is high. Because $J^\star_v$
varies across vehicles, no single $\bar J$ is both safe and reachable. Our frozen bound, 0.84, was set safe; the
reference costs of the fresh vehicles ranged from 1.7 to 4.2, so even a perfect card (cost $\approx J^\star_v$) lies
two to five times above the bound, and the rule never stopped. An analogy: ``is my essay within 10\% of the best
possible essay on this topic?'' cannot be answered without the best essay, but ``is essay A better than essay B?''
can be answered by reading both.
```
Also add to the proposition, or immediately after it: "assuming the validation flight measures the same task cost as
deployment; in practice it is a shortened version, which is why the rank correlation is 0.61 and not 1."

### R-L. Honest framing of structure selection (replace the end of the abstract)
```latex
In-pool validation cannot certify readiness, because the vehicle-specific reference cost is unobservable, but it
can rank models: choosing structure by 52~s of closed-loop flights instead of by prediction picks the best
available structure on 15 of 20 vehicles instead of 10 and lowers deployed regret from 1.30 to 1.14, although no
structure reaches readiness with the protocol's data.
```

### R-M. Regret relative to an oracle-data model (intro, after the regret definition, line 89)
```latex
Regret thus asks: how much worse does the controller perform because we characterized the vehicle in a small pool
rather than with unlimited perfect data? A regret of 0.1 means the closed-loop cost is 10\% above what the same
controller recipe would achieve with an ideal data set; a regret of 1 means it is twice as costly.
```

### R-N. Rename the truth ladder
F1 → **S0 (in-class)**, F1b → **S1 (gate, out-of-class)**, T3 → **S2 (CFD-anchored)**, T4 → **R (real logs)**.
Alternatively, keep the names but add one sentence: "F denotes Fossen-form simulators, T denotes truths built from
external data (CFD or real logs); T1–T2 were development tiers not reported." Rename C2 → "greedy-info design",
C2b → "rollout-TTR design", C4 → "uncertainty stop", C4b → "validation stop".

### R-O. Notation clashes
Use $\boldsymbol\psi$ consistently for the regressor (Sec. IV-C currently uses $\varphi$). Use $\boldsymbol\phi$ only
for coefficients. Use $\mathcal T$ or $k$ for tasks (not $\tau$), keep $\tau$ for generalized force, and write
"Kendall's rank correlation" without the symbol. Define $\Sigma_a$, $\ell_D=$ (mass + added mass)/(quadratic drag
coefficient), $u_c$, $U_{\rm term}$, $\Pi_3$ and $\Pi_4$ by formula, or move the $\Pi$ details to an appendix.

---

## 4. Where a worked example, analogy or diagram would help most

- **W-1 (highest value): a 1-D toy for "best fit, wrong vehicle".** Truth: $\dot u = -d\,u + k\,T + c\,u^2\,\mathrm{sign}(T)$.
  Model: $\dot u = -\hat d\,u + \hat k\,T$. Fit on a manoeuvre set, show $\hat k<0$ or $\hat d<0$, show one-step
  prediction error about 1% worse than the truth, and show that the LQR gain from $\hat k$ has the wrong sign. Use a
  half-column inset with 3 lines (truth, fit, constrained fit) plus a bar for LQR cost. This makes the whole paper
  intuitive in 30 seconds and lets Fig. 4 carry the realistic version.
- **W-2: nested-sets diagram of the classes and references.** Draw the identifier class ⊂ rich class, the true vehicle
  outside both, and mark $M^\star$, the floor model, the pseudo-true LS limit and the constrained projection. Use an
  arrow showing that "more data" moves the estimate toward the pseudo-true point, not toward the floor model. This one
  picture answers C-6, C-7, C-8 and C-22. It could be a panel of Fig. 2, whose "truth tiers" ladder already sits on the
  right.
- **W-3: a survival-curve sketch for RMST.** A tiny inset in Table III's area: two "fraction not yet ready vs time"
  curves, with the shaded area up to 900 s for each and the ratio of the areas being the headroom number.
- **W-4: a two-vehicle numerical example for Proposition 1.** Vehicle A has $J^\star=1$ and vehicle B has
  $J^\star=4$, with bound $\bar J=2$. On A, a card with $\hat J=1.9$ is certified, but its regret is 0.9 (a false
  certification). On B, a perfect card with $\hat J=4$ is never certified. Comparing two cards on B (4.1 vs 4.8)
  correctly prefers the first. A five-line table placed under the proposition would do it.
- **W-5: a time-series of one vehicle's regret and its reverse-gain estimate on the same x-axis** to show fragility
  mechanistically. Regret dips below ε exactly while the reverse-gain estimate passes through physical values, then
  rises as the estimate drifts toward its (projected) bound. This would also test the paper's untested interpretation
  ("we have not tested this interpretation directly"), at no compute cost if the per-checkpoint cards are logged.
- **W-6: the mass-inflation analogy for real logs.** "Like weighing yourself on a scale that reads half: if you assume
  the thrusters deliver their bench thrust but they deliver half, the only way the fit can explain the slow
  acceleration is a vehicle twice as heavy." One sentence in Sec. VI-B.
- **W-7: Fig. 7 caption.** State the seed sets and pooling ("60 runs = 3 seed sets × 20"), and reconcile the panel
  counts with the text's 13/20 and 14/21.
- **W-8: the certificate.** Either one schematic (arena box, velocity box, one admissible trajectory, the bound as a
  ceiling on information) or move most of Sec. IV-C to an appendix. As written it is the densest paragraph for the
  least payoff in the main story.
