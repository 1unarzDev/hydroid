# framing_B: titles, abstracts, opening and Introduction (proposal)

Written 2026-12-02 by the framing agent. Read-only use of: BRIEF.md, framework_v2/main.tex, G2_final_review_v2.md,
goal.md, experiments/*/REPORT.md, REV-WAVES/analysis_rev.json, REV-LOCAL/stored_results.json. Nothing outside
`proposals/` was edited.

## 0. The framing decision in one paragraph

v2 led with the thesis "model-form error, not data quantity," and the review (issue 1) took it apart. R1 now supports
the data-quantity half for the tuned protocol under its pre-registered rule, but R1c (richer excitation) is pending and
STRUCT-SEL was data-limited. So the data-quantity claim cannot carry the title. A reader from ML or control should come
away with a mechanism they can picture: **least squares returns the best predictor in a wrong model class, that
predictor is a vehicle that cannot exist, and only the controller notices.** Every result supports this: the T3 audit,
the R2 clamp ablation, drift, failed in-class design and stopping criteria, and relative-vs-absolute validation. It
also does not depend on R1c. So I recommend leading with "best fit, wrong vehicle." Second comes "judge models by
the controller," which is classical (Gevers/Hjalmarsson) and is used as the yardstick, not claimed as novel. Third
comes "the pool can rank models but cannot certify them," because it tells the practitioner what to do. Data quantity
appears only as one measured result ("more of the same water"), never as the thesis.

---

## 1. Title options (ranked)

| Rank | Strategy | Title | Why / risk |
|---|---|---|---|
| 1 | Finding-led | **Best Fit, Wrong Vehicle: Why Marine-Robot Models That Predict Well Can Fail Their Controllers** | Concrete and memorable. A non-specialist gets it at once. It is true on every tier we have (T3 audit: 0.6 % prediction change vs divergence on 10/20; F1b: clamp binds at 83 % of checkpoints). It does not depend on R1c. "Can fail" is not "always fail." |
| 2 | Principle-led | **Judge the Model by Its Controller: Control-Ready Identification of Marine Robots Under Model-Form Error** | Accurate, venue-safe and searchable. The principle is classical, so the title promises a use of the principle rather than a new one. It is less memorable than #1. |
| 3 | Question-led | **How Much Pool Time Does a Marine Robot Need Before Its Model Can Be Trusted by a Controller?** | Matches the goal anchor's objective (water time) and reads well to practitioners. The implied answer ("not mostly time") rests on R1, which covers only the tuned protocol. Fine if R1c confirms. |
| 4 | Problem-led | **Control-Ready System Identification of Marine Robots in Small Pools Without Velocity Sensing** | The safest descriptive title. Good for indexing, but it gives no finding, so it does nothing for first impression. Use it if the venue dislikes cute titles. |
| 5 | Principle-led | **Rank, Don't Certify: What In-Pool Closed-Loop Validation Can and Cannot Tell About a Marine Robot's Model** | Sharp and well supported (C4B, STRUCT-SEL), but it names a secondary contribution and undersells the plausibility result. |
| 6 | Finding-led | **More Water Is Not the Answer: Model-Form Error Limits Control-Ready Identification of Marine Robots** | This is v2's thesis restated. The review's issue 1 targets exactly this, and R1c is pending. Use it only if R1c shows u·v-rich excitation also fails to bring readiness. |

---

## 2. Two alternative abstracts

### Abstract A: problem → mechanism (recommended; 229 words)

> Teams that build or modify marine robots must identify a dynamics model in a small pool, usually without a Doppler
> velocity log, and then trust a controller built from it. We judge such models by what that controller achieves
> on the true vehicle: closed-loop regret against an oracle-data model, on simulated truths richer than the
> identifier's model class, one anchored to RANS-CFD. Our tools are an estimation core that turns
> autonomous, manual and logged data into a scale-free model card, checked on public BlueROV2 logs from two labs, and
> an exact-arithmetic certificate of what a pool can identify. On an open-frame ROV they show that physical
> plausibility, not fit, decides controllability. Least squares absorbs missing hydrodynamics into parameters no
> vehicle has, such as negative reverse thrust. On CFD-anchored truth the resulting controller diverges on 10 of 20
> vehicles. Prior-informed physical constraints or two missing lift terms restore control; the terms change held-out
> prediction by only 0.6%. More of the same water does not help: extending a tuned protocol from 900 to
> 3600 s leaves mean regret at 0.19 (readiness needs 0.10). Readiness, once reached, is usually lost
> again, and adaptive designs scored inside the model class miss available speed-ups. In-pool validation cannot
> certify readiness, because its reference cost is unobservable, but it can rank models. Choosing structure by short
> closed-loop flights instead of prediction lowers deployed regret by 0.16.

Numbers and sources (A):

| Number | Source |
|---|---|
| "two labs" (D1 tank, D2 BlueROV2 Heavy) | `docs/experiments/T4-DATA/REPORT.md` |
| 10 of 20 vehicles diverge (base class, step LQR, T3 seeds 400–419) | `docs/experiments/P3-T3/REPORT.md` l.10, l.23 (STRUCT-T3 section) |
| 0.6 % held-out prediction change (median) | `docs/experiments/P3-T3/REPORT.md` l.28–30 |
| 900 → 3600 s; mean final regret 0.187 → 0.185 ("0.19"), tuned protocol, F1b seeds 500–519 | `docs/experiments/REV-WAVES/analysis_rev.json` → `R1a.per_budget.{900,3600}.protocol_ls.final_regret.mean`; `R1_reading.protocol_ls_mean_final_regret_3600` = 0.1847 |
| readiness threshold 0.10 (ε, frozen) | `docs/goal.md` §2; `docs/experiments/MVE-Q1b` (v2 cites it); BRIEF §1 |
| "usually lost again": 12/13 crossed ceiling runs re-exceed (R1a, 900 s), 14/21 pooled (REV-LOCAL) | `analysis_rev.json` → `R1a.per_budget.900.ceiling_ttr.eps0.1.hyst_reexceed` = 0.923, `n_crossed` = 13; `REV-LOCAL/stored_results.json` → `drift_pooled.ceiling_ttr.0.1` (n_crossed 21, n_hyst 14) |
| 0.16 (0.157 [0.059, 0.279]) lower deployed regret | `docs/experiments/STRUCT-SEL/REPORT.md` l.6–7 |

The abstract does not give the headroom number on purpose. It depends on ε and on the constraints (see §4 numbers), and
it costs more words to state honestly than it earns.

### Abstract B: question-led, with the relative-vs-absolute decision and the tools emphasized (227 words)

> How much pool time does a marine robot need before its identified model is good enough to control it? We pose
> characterization as minimizing water time to a control-ready model. Such a model yields an automatically synthesized
> controller that, flown on the true vehicle, costs at most 10% more than one built from an oracle-data model. We
> evaluate on simulated truths outside the identifier's model class, one with hydrodynamics from RANS-CFD validated on
> DARPA SUBOFF. Our estimation core works without velocity sensing and fits only identifiable parameter ratios. On
> public BlueROV2 logs from two labs it traces naive masses 1.6–2.9× too large to installed thrust about half the
> bench curve. For a simulated open-frame ROV, the answer is mostly not "more". Quadrupling the water given to the
> strongest practical protocol leaves its regret unchanged. What matters is physical plausibility: without
> prior-informed constraints no practical method we tested reaches readiness, because least squares compensates for
> missing physics with negative thrust gains and too little inertia. Criteria computed inside a wrong model class
> fail. Parameter uncertainty stops too early or never, and information-driven adaptive design misses available
> speed-ups. Readiness is also relative to a reference cost the pool cannot observe. In-pool validation can therefore
> rank candidate models but cannot certify that any is ready. Choosing structure by 52 s of validation flights beats
> choosing by prediction on deployed regret.

Numbers and sources (B):

| Number | Source |
|---|---|
| "10%" (ε = 0.10 relative regret) | `docs/goal.md` §2; BRIEF §1 (frozen in MVE-Q1b) |
| DARPA SUBOFF validation (drag −4.5 %, side force −10.7 %, yaw +3.2 %, not quoted in abstract) | `docs/experiments/CFD-LEAN/REPORT.md` |
| "two labs" | `docs/experiments/T4-DATA/REPORT.md` |
| naive masses 1.6–2.9× | `docs/experiments/T4-DATA/REPORT.md` l.28 |
| "about half the bench curve" (k = 0.48 ± 0.08 D2, 0.59 ± 0.10 D1) | `docs/experiments/EST-QUAL/REPORT.md` l.32 |
| "Quadrupling" 900 → 3600 s; regret unchanged (0.187 → 0.185; paired 3600−1800 Δ −0.003 [−0.010, +0.004]) | `analysis_rev.json` → `R1a.per_budget.*.protocol_ls.final_regret`, `R1a.paired_regret.protocol_ls.3600-1800`, `R1_reading.reading` = "model_form_supported" |
| "no practical method we tested reaches readiness" without prior constraints (protocol_ls and C2: frac ready 0/20 under raw and minimal projection, F1b seeds 0–19; raw median final regret at the 10³ divergence cap; minimal 238) | `analysis_rev.json` → `R2.per_variant.{raw,min}.per_arm.{protocol_ls,c2}.eps0.1.frac_ready`, `.final_regret.median`; cap = `hydroid/design/q1regret.py` `CAP = 1e3` |
| "stops too early" (FIM: ROV 3/3, catamaran 7/7 false) / "never" (sandwich) | `docs/experiments/C4-STOP/REPORT.md` l.11–14 |
| "misses available speed-ups" (C2 0.97×/0.93×, C2b 0.94×) | `Q2-F1B/REPORT.md`; `C2B` (v2 Table design; REPRO confirms 0.968, 0.939) |
| reference cost unobservable (threshold 0.84 vs M* validated cost 1.7–4.2) | `docs/experiments/C4B/REPORT.md` l.19 |
| 52 s of validation water (52.2 s/seed) | `docs/experiments/STRUCT-SEL/REPORT.md` l.9 |

Abstract B is more practitioner-friendly. It names the 1.6–2.9× real-log result, the most "real" number we have.
It is weaker on mechanism. Use B if the owner wants the tool and real data up front; use A for T-RO / an ML-control
readership.

---

## 3. Three opening paragraphs for the Introduction

### Opening 1: the team and the pool (problem-led; 125 words). **Recommended.**

> A team that builds a marine robot, or changes one by adding a payload or losing a thruster, needs a dynamics model
> its controller can rely on. Usually they must get it in a pool only a few vehicle lengths across, too small for the
> vehicle to reach steady speed, and often without a Doppler velocity log (DVL), so velocity has to be estimated along
> with the parameters. The standard recipe is steps, zig-zags and free decays, followed by least squares, and it
> leaves hydrodynamic coefficients collinear. The most reused BlueROV2 parameter table was estimated rather than
> identified. Operational logs, the cheapest data a team owns, are recorded in closed loop and carry thrust only as a
> command.

### Opening 2: the adjacent-field reader (principle-led; 120 words)

> System identification usually calls a model good when it predicts data well. A controller uses a model for
> something else: to decide which input to apply. The two uses agree when the true system lies in the model class,
> and can disagree sharply when it does not. In marine robotics it never does. A vehicle in a small pool is subject
> to cross-flow drag, thruster–hull interaction, wall effects and tether loads that no compact model captures. The
> model is then identified from a few minutes of data without velocity sensing. This paper asks what decides whether
> such a model is good enough for control, and how much pool time it takes to get one.

### Opening 3: the striking case (finding-led; 120 words)

> Fit an open-frame underwater robot's model to unlimited, noise-free data from a CFD-anchored simulation, and least
> squares returns a model that predicts held-out motion almost as well as a better one. Yet it has thrusters whose
> reverse thrust points the wrong way. A controller synthesized from it diverges on half the vehicles we tried. The
> fit is not wrong: it is the best predictor the model class allows. The vehicle it describes cannot exist, and only
> the controller notices. This paper is about that gap between fitting data and serving a controller. It matters
> because the people who identify marine robots usually do so in small pools, from brief data, without measuring
> velocity.

Recommendation: **Opening 1**, with the striking case from Opening 3 placed as the topic of paragraph 4 (see §4).
Opening 3 is the most arresting, but in a T-RO introduction a single-case opener reads as cherry-picked before the
reader knows the evaluation. It also forces terms (CFD-anchored, reverse thrust gain) that the reader cannot yet
place. Opening 2 is clean for ML/control readers, but it begins with a principle that reviewers will (rightly) call
classical. Opening 1 sets the goal anchor's objective (water time, small pool, no DVL, logs), cites the known
practical problems, and lets paragraph 2 turn to the yardstick.

---

## 4. Complete Introduction (LaTeX-ready, ~1288 words incl. contributions)

Topic sentences (the argument in nine lines):
1. A team needs a model its controller can rely on, from a small pool, without DVL, often from logs.
2. The yardstick usually applied to such models does not measure what the team needs.
3. We therefore measure water time to a control-ready model, on truths outside the identifier's class.
4. Measured this way, physical plausibility rather than fit decides whether an identified model can be controlled.
5. More of the same water does not substitute for the right physics, and readiness, once reached, does not last.
6. Criteria computed inside the model class also fail when used to design experiments or to decide when to stop.
7. What does work in the pool is a relative decision.
8. (Scope, said once.)
9. Contributions.

```latex
\section{Introduction}\label{sec:intro}
A team that builds a marine robot, or changes one by adding a payload or losing a thruster, needs a dynamics model its
controller can rely on. Usually they must get it in a pool only a few vehicle lengths across, too small for the vehicle
to reach steady speed, and often without a Doppler velocity log (DVL), so velocity has to be estimated along with the
parameters. The standard recipe is steps, zig-zags and free decays, followed by least squares, and it leaves
hydrodynamic coefficients collinear~\cite{yoon2003}. The most reused BlueROV2 parameter table was estimated rather than
identified~\cite{wu2018,vonbenzon2022}. Operational logs, the cheapest data a team owns, are recorded in closed
loop~\cite{forssell1999} and carry thrust only as a command~\cite{soderstrom2007}.

The yardstick usually applied to such models does not measure what the team needs. Identification methods for marine
vehicles are scored by parameter or prediction error~\cite{caccia2000,avila2013,martin2014,karras2019,morgan2026},
often on data generated by a model of the identifier's own form. A controller, however, uses a model to choose inputs.
The part of the model that matters for that choice need not be the part that dominates prediction error. When the true
vehicle lies outside the model class, as a vehicle in water always does, the best-fitting model and the model that best
serves the controller can come apart. That a model should be judged by the controller it produces is the classical
lesson of identification for control~\cite{gevers2005,hjalmarsson2005,bombois2006}. Model-based reinforcement learning
has met the same issue as objective mismatch~[NEW-CITE: Lambert et al., Objective mismatch in model-based
reinforcement learning, L4DC 2020], and decision-focused learning has met it as predict-then-optimize~[NEW-CITE:
Elmachtoub \& Grigas, Smart ``predict, then optimize'', Manag.\ Sci.\ 2022]. What has been missing for marine robots is
a way to measure the gap when the vehicle's physics is not in the model class, and to see what it implies for how a
pool should be used.

We therefore measure the quantity a team cares about: water time to a \emph{control-ready} model. A controller is
synthesized from the identified model by a fixed recipe (LQR or MPC) and flown on the true vehicle. Its
\emph{regret} is the relative increase in closed-loop cost over the same recipe built from an \emph{oracle-data
model} $M^\star$, the best model in a rich class fitted to unlimited noise-free data from the truth. A model is
control-ready when its regret is at most $\eps=0.1$, a threshold fixed before any method was compared. Time to
readiness (TTR) charges all water time, including resets and decision latency. No headline result comes from a truth
inside the identifier's class. The gate truth (F1b) adds cross-flow drag, thruster inflow loss, jet interaction, wall
effects, fluid memory and tether drag to a planar vehicle model. A second truth (T3) replaces the hydrodynamics of an
open-frame ROV with RANS-CFD anchors, validated on DARPA SUBOFF~\cite{roddy1990,liu1998suboff}. Public BlueROV2 logs
from two labs test the estimator on real data~\cite{khanmeh2026,torroba2026}.

Measured this way, physical plausibility rather than fit decides whether an identified model can be controlled. When
the model class misses a term, least squares finds the best predictor in that class, and the best predictor can be a
vehicle that cannot exist. On CFD-anchored truth the base class lacks a sway lift term proportional to $uv$. Fitted to
unlimited noise-free data, it compensates with negative reverse thrust gains and too little sway inertia, and the LQR
built from it diverges on 10 of 20 vehicles. Adding the two missing lift terms restores control, yet those terms
improve held-out prediction by only 0.6\%. Bounding the fit with prior-informed physical constraints also restores
control. Signs and positive-definiteness alone do not. The same failure runs through F1b: the reverse-gain
constraint is active at 83\% of the tuned protocol's checkpoints, and without the prior constraints none of the
practical methods we tested reaches readiness.

More of the same water does not substitute for the right physics, and readiness, once reached, does not last. In a
pre-registered budget extension we gave four times the water to the strongest practical method, a tuned
least-squares practitioner protocol: 3600~s instead of 900~s. Its mean regret on F1b stayed at 0.19 (0.187 to 0.185)
and no vehicle ended ready. On T3 it stayed near 0.46. We use a planner with clairvoyant access to the truth only as a
ceiling on what experiment design could achieve. It does reach readiness on 13 of 20 fresh vehicles within 900~s.
On 12 of those 13, however, regret later rises above $1.5\eps$ for consecutive checkpoints, and only one vehicle is
still ready at 900~s. We interpret this, without having tested it, as later data pulling the fit toward the best
predictor rather than the best model for control.

Criteria computed inside the model class also fail when used to design experiments or to decide when to stop. There
is room for better experiments: at $\eps=0.1$ the clairvoyant ceiling becomes ready 1.3--1.9$\times$ sooner than the
tuned protocol on three disjoint seed sets. This headroom disappears at $\eps=0.2$ and without the prior constraints.
Two adaptive designs pursued it, one greedy in control-weighted information and one aimed at readiness through
posterior rollouts. Neither captured any of it, and both were stopped by their pre-registered kill rules. Stopping
rules based on parameter uncertainty either stopped falsely (all 3 ROV and all 7 catamaran stops) or never stopped.
Each of these criteria reasons about the identifier's own model, and under model-form error it answers a question
about that model rather than about the vehicle.

What does work in the pool is a relative decision. Readiness is a regret relative to the vehicle-specific reference
cost $J(K(M^\star))$, which no experiment in the pool reveals. An absolute validation threshold therefore never fired:
it was frozen at 0.84, while the reference costs of the test vehicles ranged from 1.7 to 4.2. Comparing candidate
models on the same vehicle cancels the unknown reference. Selecting model structure by 52~s of closed-loop validation
flights, rather than by held-out prediction, lowered deployed regret by 0.157 [0.059, 0.279]. It also picked the
oracle-best structure on 15 of 20 CFD-anchored vehicles instead of 10, although with the protocol's data no structure
was ready on any of them. \pending{R1c: whether u$\cdot$v-exciting manoeuvres at equal water time make the augmented
class ready.}

These results come from one vehicle family, an open-frame ROV, in one simulated $18\times12$~m arena under LQR. F1b
and T3 are our own constructions, and no real pool trial was run. Each result is labelled as pre-registered,
exploratory or post hoc where it appears.

Our contributions are:
\begin{enumerate}
\item \emph{A control-readiness evaluation} for marine-robot characterization: regret against an oracle-data model,
  TTR with all water time charged, and truths outside the identifier's class, including a CFD-anchored ROV
  (Sec.~\ref{sec:problem}). The principle is classical~\cite{gevers2005,hjalmarsson2005}. What is new is the
  measurement on out-of-class truth in a confined arena, where prior marine work used parameter or prediction error.
\item \emph{Two tools} (Sec.~\ref{sec:tools}). The first is one estimation core for autonomous, manual and logged data
  without DVL. It fits only identifiable ratios and outputs a model card a controller can load. On real BlueROV2 logs it
  traces naive masses 1.6--2.9$\times$ too large to installed thrust about half the bench curve. The second is an
  exact-arithmetic certificate of what a pool can identify in decoupled modes. Unlike automated tank
  identification~\cite{karras2019} and physically consistent estimation~\cite{wensing2018,morgan2026}, the core uses one
  code path for design and logs without DVL. Unlike moment-based design~\cite{decastro2019,lasserre2008}, the
  certificate is a finite-horizon, arena-constrained bound. \pending{R4 CORE-TTR.}
\item \emph{Evidence that physical plausibility, more than data quantity or information, limits readiness under
  model-form error} (Sec.~\ref{sec:res-readiness}). It comes from a constraint ablation, a pre-registered budget
  extension, a robust drift statistic and two failed pre-registered adaptive designs.
\item \emph{A boundary on in-pool validation} (Sec.~\ref{sec:res-pool}). It supports relative choices but not
  absolute certification, and parameter-uncertainty stopping fails outright. Decision-oriented stopping
  exists~\cite{bombois2006,annergren2017,palanques2026,cheng2025stopping}. We show why, in a pool, the decision can
  only be relative.
\end{enumerate}
```

Notes for the coordinator:
- No roadmap paragraph, to stay near 1,200 words; the outline in §5 is simple enough to need none. The label names
  `sec:problem`, `sec:tools`, `sec:res-readiness`, `sec:res-pool` assume the outline in §5. Rename them if another outline wins.
- `\pending{}` assumes the macro exists in the paperloop preamble. Define it if not.
- Two new references are needed (marked [NEW-CITE]). Both are standard and verifiable: Lambert, Amos, Yadan, Calandra,
  "Objective Mismatch in Model-based Reinforcement Learning," L4DC 2020; Elmachtoub & Grigas, "Smart 'Predict, then
  Optimize'," Management Science 68(1), 2022. They give the ML reader the bridge. Optional third, for the "best
  predictor in a wrong class" sentence: [NEW-CITE: White 1982, Maximum likelihood estimation of misspecified models,
  Econometrica] or Ljung's *System Identification* (pseudo-true parameter); `brynjarsdottir2014` (in refs.bib) can
  stand in.
- The F1b and T3 phrase "our own constructions" goes only in the scope paragraph, the one caveat in the Introduction.
  The Limitations section carries the rest.

Numbers in the Introduction and their sources:

| Number | Source |
|---|---|
| ε = 0.1 frozen | `docs/goal.md` §2; MVE-Q1b (via v2) |
| 10 of 20 diverge; 0.6 % prediction | `P3-T3/REPORT.md` l.10, 23, 28 |
| "Signs and positive-definiteness alone do not" (minimal projection floor 29.6 [13.2, 45.9]) | `P3-T3/REPORT.md` l.57–58 |
| 83 % of checkpoints, reverse-gain clamp active (protocol_ls, F1b 0–19) | `analysis_rev.json` → `R2.clamp.protocol_ls.frac_checkpoints_kr_clamp_binds` = 0.834 |
| none of the practical methods ready without prior constraints | `analysis_rev.json` → `R2.per_variant.{raw,min}.per_arm.{protocol_ls,c2}.eps0.1.frac_ready` = 0 |
| 3600 vs 900 s; 0.187 → 0.185; "no vehicle ended ready" (final-state 0/20 at every budget) | `analysis_rev.json` → `R1a.per_budget.*.protocol_ls.final_regret.mean`, `.eps0.1.final_ready` = 0 |
| T3 "near 0.46" (0.462 / 0.462 / 0.465 at 900/1800/3600 s) | `analysis_rev.json` → `R1b.per_budget.*.protocol_ls.final_regret.mean` |
| ceiling crosses on 13/20 within 900 s; 12/13 hysteresis re-exceed (0.923); 1/20 ready at 900 s | `analysis_rev.json` → `R1a.per_budget.900.ceiling_ttr.eps0.1.{n_crossed, hyst_reexceed, final_ready}` |
| 1.3–1.9× headroom at ε 0.1 (1.43 [1.19, 1.81] seeds 0–19; 1.33 [1.10, 1.71] seeds 200–219; 1.87 [1.45, 2.68] seeds 500–519) | `Q2-F1B/REPORT.md` l.8; `REV-LOCAL/stored_results.json` → `headroom.F1b_200-219.0.1`; `analysis_rev.json` → `R1a.contrasts.900."protocol_ls/ceiling_ttr@eps0.1"` |
| "disappears at ε = 0.2" (1.09 [0.75, 1.77]) and without prior constraints (raw 1.10 [1.00, 1.23]) | `stored_results.json` → `headroom.F1b_0-19.0.2`; `analysis_rev.json` → `R2.rule.P1_eps0p1.raw` |
| both adaptive designs killed (C2 0.97× / 0.93×; C2b 0.94×) | `Q2-F1B/REPORT.md`; C2B (v2 Table design; REPRO) |
| 3/3 ROV, 7/7 catamaran false stops; sandwich never stops | `C4-STOP/REPORT.md` l.11–14 |
| threshold 0.84 vs reference 1.7–4.2 | `C4B/REPORT.md` l.19 |
| 52 s (52.2); −0.157 [−0.279, −0.059]; 15/20 vs 10/20; 0/20 ready | `STRUCT-SEL/REPORT.md` l.5–9 |
| 1.6–2.9× naive mass; ≈ half bench thrust (k 0.48, 0.59) | `T4-DATA/REPORT.md` l.28; `EST-QUAL/REPORT.md` l.32 |

Two corrections found while verifying:
- The BRIEF's "OE gains on real cross-bag prediction 9–13 %" computes to **8–13 %** from EST-OE's D2 table: 0.70→0.61
  is 12.9 %, and 1.70→1.56 is 8.2 %. I did not use the number; if it is used elsewhere, quote 8–13 %.
- In R2, "raw final median regret ≈ 10³" is the **divergence cap** (`CAP = 1e3`, `hydroid/design/q1regret.py`). Say
  "diverges (regret at the 10³ cap)" rather than giving it as a magnitude.

---

## 5. Concept introduction order, section outline, figures

### 5.1 Order in which terms must appear (nothing used before it is defined)

| # | Term | Where first defined | Depends on |
|---|---|---|---|
| 1 | model class; model-form error (truth outside the class) | Intro ¶2, informally; Sec. II formally (f_v vs identifier class) | n/a |
| 2 | controller recipe K(·) (LQR, MPC; fixed, automatic) | Intro ¶3; Sec. II-B | n/a |
| 3 | oracle-data model M* | Intro ¶3; Sec. II-B (with the note that M* is a reference, **not** a ceiling: constrained fits can beat it, hence signed regret) | 1, 2 |
| 4 | regret R (clipped per task; signed version for floors) | Intro ¶3; Sec. II-B, Eq. (1) | 2, 3 |
| 5 | control-ready at ε (ε = 0.1 frozen) | Intro ¶3; Sec. II-B | 4 |
| 6 | TTR (water time incl. resets and latency; RMST censored at budget) | Intro ¶3; Sec. II-C | 5 |
| 7 | truth tiers (F1 dev-only, F1b gate, T3 CFD-anchored, T4 real logs; T2 Stonefish mentioned only in Limitations) | Intro ¶3; Sec. II-D | 1, 4 (tiers are where regret is evaluated) |
| 8 | floor (signed regret of the best identifier-class model vs M*) and the frozen task gate | Sec. II-C | 4, 7 |
| 9 | model card (structure, identifiable-ratio parameters, uncertainty, envelope, exports) | Sec. II-A as the problem's output, so it exists before the tools; Sec. IV-A gives its contents. Intro uses the term only in contributions (§4 item 2, glossed) | 1 |
| 10 | prior-informed constraints (kr ≥ 0.2 kr_card, M_dd ≥ 0.5 M_RB, damping floor), contrasted with minimal admissibility projection | Sec. IV-C (Methods), **before any result**, since every design arm uses them. Intro ¶4 names them in plain words | 9 |
| 11 | ceiling (TTR ceiling: clairvoyant planner; a bound on design headroom, not a method) | Sec. V (protocol, with arms); Intro ¶5 glosses it | 6, 7 |
| 12 | headroom (RMST ratio protocol/ceiling; ε- and constraint-dependent) | Sec. V | 6, 11 |
| 13 | readiness drift (first crossing, then > 1.5ε on ≥ 2 consecutive checkpoints; single-checkpoint version reported alongside) | Sec. V (statistic defined with other statistics), used in Sec. VII | 5, 6 |
| 14 | relative vs absolute validation (reference cost J(K(M*)) unobservable; relative comparisons cancel it) | Foreshadowed in Intro ¶7; defined in Sec. VIII-B before STRUCT-SEL | 3, 4 |

Rule: the Abstract uses only 2, 3 (as "oracle-data model"), 4, 5 (as "readiness"), and plain-language versions of 10
and 14. "TTR", "F1b", "T3", "floor" and "ceiling" never appear in the Abstract.

### 5.2 Section outline

| Sec. | Title | Purpose |
|---|---|---|
| I | Introduction | Problem, yardstick, mechanism, what works; four contributions. |
| II | Control-Ready Characterization | Define vehicle/arena/data, the model card, K(·), M*, regret (clipped and signed), ε, TTR, floor and task gate, and the truth tiers, so every later number has a meaning. |
| III | Related Work | Marine identification (scored by parameters or prediction); identification for control and decision-focused learning (where the principle comes from); misspecification and physically consistent estimation; experiment design over measures. Each paragraph ends with the single difference from us. |
| IV | Tools | A: the estimation core and model card. B: the arena certificate. C: prior-informed constraints vs minimal admissibility, placed here because they are part of the pipeline, not a result. |
| V | Experimental Protocol | Vehicles, tasks, arms (tuned protocol, C2, C2b, D-optimal, multisine, prior only, ceiling), seeds, statistics (RMST, paired bootstrap, drift statistic), and a one-paragraph register of what is pre-registered, exploratory or post hoc. |
| VI | Do the Tools Work? | Short and positive. Core on in-class simulated logs (labelled as such), qualification, closed-loop detection, real BlueROV2 logs (1.6–2.9×, k ≈ 0.5, modest 8–13 % OE gain); certificate (exact, lag-aware, Π AUC; H1b not supported). |
| VII | What Decides Control Readiness | A: physical plausibility (T3 audit, then the F1b clamp ablation R2). B: more of the same water (R1). C: readiness drift. D: adaptive design (headroom, ε- and clamp-dependence, C2/C2b kills, exploratory T3 wave). Ordered so that A explains B–D. |
| VIII | Deciding in the Pool | A: parameter-uncertainty stopping fails (C4). B: absolute validation cannot certify (C4b; the reference-cost argument). C: relative validation works (STRUCT-SEL, best-card retention), with its caveats (0/20 ready; exact ranking on 11/20; gain from 8/20). |
| IX | Discussion | One unifying statement (in-class criteria answer a question about the model, not the vehicle) and three working remedies; open problem: estimating the reference cost. |
| X | Limitations | Single family / arena / LQR; own truths; Stonefish non-transfer; no pool trial; CFD error; R1c / R4 status. |
| XI | Conclusion | Five sentences. |
| App. | Reproducibility; regret-reference sensitivity; discrepancy reconciliation; certificate details | REPRO, AUDIT-CARDS, refscore, reconcile. |

### 5.3 Figures (what a reader must grasp in 10 s)

| Fig. | Content | 10-second message |
|---|---|---|
| 1 | Pipeline schematic: pool + data pathways → estimation core → model card → K(·) → flown on **truth tiers** (ladder: F1 in-class → F1b → T3 CFD → T4 real logs), with regret vs M* as the score | "Models are scored by the controller they produce, on a vehicle richer than the model." |
| 2 | **Best fit, wrong vehicle** (T3). Left: fitted per-thruster reverse gains (raw negative / prior-constrained / +Y_uv,N_ur) vs prior card. Middle: closed-loop step response, raw diverging, constrained and augmented tracking. Right: held-out prediction error for the same three models, nearly identical bars (0.6 %). | "Prediction cannot see what breaks the controller." This should be the paper's signature figure. |
| 3 | Constraint ablation (R2, F1b): final regret per arm under raw / minimal / prior-informed projection (log axis, 10³ cap shown as "diverged"), with the ε line | "Without prior physics nothing practical becomes ready; signs alone are not enough." |
| 4 | **More water** (R1): mean regret vs water time 0–3600 s for the tuned protocol (F1b and T3 panels) and ceiling (to 1800 s), ε band shaded | "The tuned protocol flat-lines above readiness; quadrupling water changes nothing." |
| 5 | Kaplan–Meier "ever ready" vs "ready now" curves for ceiling and tuned protocol (F1b), with drift traces as thin lines | "Reaching readiness and staying ready are different; the gap between the curves is drift." (Also answers the review's missing KM-TTR figure.) |
| 6 | Headroom forest plot: RMST ratios (ceiling, C2, C2b vs tuned protocol) across seed sets and ε, with 1.0 and 1.3 lines | "Room exists at strict ε; information-based designs do not get it." |
| 7 | **Rank, don't certify.** Left: within-seed validated cost vs true regret (lines per seed, monotone). Right: the frozen absolute threshold (0.84) against each vehicle's reference cost (1.7–4.2). | "The pool can order models; it cannot tell you when one is good enough." |
| 8 | Real BlueROV2 logs: naive mass / published mass per lab (1.6–2.9×) collapsing to ≈ 1 once installed-thrust scale k ≈ 0.5 is estimated | "The core finds a real, practically important error in public data." |
| (App.) | Certificate bound vs achieved information (1-DOF), Π-rule ROC | For specialists; not needed for the main argument. |

If space forces cuts, keep 1, 2, 4, 5 and 7. Fig. 3 can become an inset of Fig. 2, and Fig. 6 a table.
