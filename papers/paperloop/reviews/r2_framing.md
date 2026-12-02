# r2 framing review: `main.tex` (draft v2, 2026-12-02)

Reviewer role: framing specialist and independent co-editor. I read `main.tex` (all 927 lines), `BRIEF.md` and
`numbers/DISCREPANCIES.md`. I did not read `proposals/` or `reviews/`. Every AFTER text below uses only numbers that
already appear in `main.tex` and agree with DISCREPANCIES. Places where a number needs a source check are marked **[verify]**.

---

## 0. Verdict in one paragraph

The science is framed honestly, and the signature mechanism ("best fit, wrong vehicle") is strong and well placed. The
draft still reads as **a mechanism paper with an appendix of tools**. The abstract's last sentence calls the estimation
core and the certificate things that "make these measurements possible". Section 4 is titled "Instruments". The
real-log result about installed thrust sits inside "Validation of the core". The CFD audit of three hand-built cards
appears as set-up text in §3.4. The breadth exists, but nothing ties it together.

One idea that is already in the paper can carry all of it. **Motion data in a pool cannot reveal three things: the
absolute scale of the vehicle, the physics its model class leaves out, and the reference cost its readiness is measured
against. Each one has to be brought in from outside the identifier's class.** Every contribution answers one of these
three:

- the scale symmetry, Eq. (2), together with the anchors and the real-log thrust finding;
- the pseudo-true decomposition, Eq. (8), together with the prior bounds, CFD, the plateau and the killed designs;
- Proposition 1 together with structure selection by control.

The certificate is the quantitative version of "what can the data reveal at all". That one sentence turns a list into a
programme. It is also truthful: each "cannot" is either exact (the symmetry and the proposition) or measured (0.6 %
prediction change, 8/20 adequacy flags).

---

## 1. Strongest truthful framing: one programme, not a list

### 1.1 The current shape

The current shape is a sequence: a mechanism (§6.1), then a plateau, fragility, design, robustness, stopping, a
threshold and selection. The tools come earlier and are motivated only as enablers.

The discussion's first paragraph (l.840–845) is the best paragraph in the paper. Its sentence "Everything that worked
brought in information from outside the class" is the thesis, but it arrives on page 12.

### 1.2 The proposed spine: three unobservables, three outside anchors

| What motion data in the pool cannot reveal | Why (exact or measured) | What brings it in from outside | Where in the paper |
|---|---|---|---|
| **Scale**: mass, damping and thrust up to a common factor *c* | Exact symmetry, Eq. (2) | Bench or bollard gain, or a weighed mass | §4.1; real logs: installed thrust ≈ 0.5 bench, the same in two labs |
| **Missing physics**: terms outside the class | Eq. (8): parameters move by Γθ_m, prediction changes only by ΔL; measured 0.6 % | Prior card (bounds), CFD anchors (structure) | §3.4 CFD audit; §6.1 audit and ablation; §6.2 plateau; §6.4 killed designs |
| **Reference cost J\***: what "ready" is relative to | Proposition 1; 2.5-fold spread against an allowed 1.1 | A comparison on the same vehicle cancels it | §7.2–7.3 |

The certificate belongs in the scale and information row. It answers "can this pool identify this coefficient at all?"
with an exact, one-sided bound. The paper's finding is that on out-of-class truth this necessary condition is rarely the
binding one. That is a result, not an aside.

### 1.3 Proposed text: a new intro paragraph

Insert this paragraph just before "Our contributions are four" (l.132). It replaces the bridge sentence at l.152–153.

> These results share one structure. Motion recorded in a pool leaves three things undetermined. The first is the
> vehicle's absolute scale: with thrust known only as a command, doubling mass, damping and thrust changes no
> trajectory. The second is the physics the model class omits: least squares absorbs it into the retained parameters,
> and prediction barely registers the loss. The third is the reference cost against which readiness is defined, which
> no experiment in the pool reveals. Every intervention that worked in this study supplied one of these from outside
> the identifier's class. A weighed mass or bollard pull fixes scale, and on real BlueROV2 logs from two laboratories
> it shows the installed thrust to be about half the bench curve. Prior bounds and CFD-revealed terms supply the missing
> physics. Comparing candidate models on the same vehicle cancels the unknown reference. Every criterion that failed
> was computed from inside the class.

### 1.4 The truth ladder as a named methodological object

F1 → F1b → T3 (CFD, SUBOFF-validated) → T4 (real logs) is already ordered "by their distance from the identifier's class"
(l.269). The method figure placeholder calls it a "truth ladder", but the text never does. Name it once in the intro and
again in §3.4. It is the methodological contribution that makes "out-of-class" checkable, and it gives a quick reader a
reason to trust the T3 numbers.

Suggested sentence for l.90–94: "We evaluate on a *truth ladder* of increasing distance from the identifier's class: an
in-class development truth, a simulated truth with seven out-of-class effects, an ROV whose hydrodynamics come from RANS
CFD validated on DARPA SUBOFF, and public BlueROV2 logs from two laboratories."

---

## 2. Hierarchy and undersold results

### 2.1 Does the reader perceive the right hierarchy?

Partly.

- **Empirical** (mechanism, plateau, fragility, design): primary and clearly perceived. Good.
- **Methodological** (control-readiness evaluation, truth ladder, pre-registered reading rules): listed third, after
  "a boundary". This is what makes every other claim credible, but a quick reader sees it as set-up.
- **Theoretical** (Eq. 8 applied as an explanation; Proposition 1; the exact rational certificate): not labelled as
  theory anywhere.
  - Proposition 1 is introduced as "The proof is immediate". That is accurate, but its consequence is the cleanest
    general statement in the paper.
  - The certificate's exactness (rational SOS, 99/99 cells, 254,778 + 730 trajectories never exceed it) is buried in
    §4.4.
- **Infrastructure** (one core for autonomous, manual and log data; ModelCard; ROS 2 export): appropriately secondary,
  but it is merged with the certificate as "Two instruments", which also demotes the certificate.

**Fix:** type each contribution explicitly. The AFTER text is in §6, rewrite R3.

### 2.2 Undersold findings, each with replacement text

**(a) The clairvoyant planner ends worse than the tuned protocol (F1b).** At l.638–640 this is half a sentence ("stays
above the tuned protocol's, for reasons Sec. 6.3 makes clear"). It is the sharpest evidence that excitation and stopping
are one problem.

- Planner final regret: 0.34 at 900 s and 0.35 at 1800 s.
- Tuned protocol: 0.187.
- The same planner reaches readiness 1.87 times sooner on the same vehicles.

This holds only on F1b. On T3 the planner improves from 0.47 to 0.39 against the protocol's 0.46, so keep it scoped.
Replacement text is in §6, rewrite R6.

**(b) The constrained, misspecified card beats the oracle-data reference.** "about 22 % cheaper" sits mid-paragraph at
l.555–556. It is a clean demonstration that the best predictor is not the best model for control, which is the paper's
title claim. The draft cites Gevers for it, which is appropriate, but it deserves a topic sentence. Replacement text is
in §6, rewrite R5.

Scope it to step/LQR (−0.225). On eight/LQR the constrained base class is +0.165, so the claim does not hold for every
task.

**(c) The CFD anchors expose structural gaps in all three hand-built cards.** At l.287–290 these appear as set-up:

- REMUS-like AUV N_r|r| about 12 times the CFD value;
- catamaran sway force under-predicted 5.8–6.4 times;
- ROV missing Y_uv ≈ −32.

This is an independent finding, useful to readers who never use our identifier: widely used hand-built cards are wrong
in structure, not just in values. Present it as a result of the CFD pipeline, with its own short paragraph.

**[verify]** N_r|r| is a yaw-rate term, and §3.4 says rotating-arm cases were *not* validated on SUBOFF. A factor of 12
far exceeds a 30 % model-form uncertainty, but state that explicitly rather than let a reviewer find it. Check
CFD-LEAN for which case type produced the REMUS number.

Proposed text:

> **A by-product: hand-built cards are wrong in structure.** Applied to the hand-built cards of the three vehicle types,
> the CFD anchors reveal a missing or mis-sized structural term in every one. A REMUS-like AUV card's $N_{r|r|}$ is
> about 12 times the CFD value, far beyond the roughly 30\% model-form uncertainty we assign the anchors. The catamaran
> card lacks hull lift and under-predicts sway force at speed 5.8--6.4 times. The ROV card lacks a strong $uv$
> sway-lift term ($Y_{uv}\approx-32$). These omissions, not parameter values, are what the rest of the paper shows a
> fit cannot see.

**(d) Installed thrust ≈ half the bench curve (real data).** This is the paper's only real-data physical finding, and it
is directly actionable: one bollard pull fixes every coefficient. It currently sits in a subsection titled "Validation of
the core".

- Give it its own subsection: "Real logs: the thrusters deliver half their bench thrust".
- Lead the abstract's real-data sentence with it (§6, rewrite R1).

Precision issue (DISCREPANCIES #19): "1.6–2.9 times the published values" covers m_u and I_r against one reference
(von Benzon et al.). I_r against Wu reaches 6.06. Write "1.6–2.9 times the values of [vonbenzon2022]" or "at least
1.6 times".

Soften "so it is a property of the command-only thrust pathway rather than of either dataset" (l.412–413) to "consistent
with a property of the command-only thrust pathway". There are two labs, and D1's anchor mass is assumed.

**(e) Prediction picks the most flexible class on 19/20 vehicles (l.818).** This is a one-line, memorable confirmation
of the mechanism. Move it into the selection result's first sentence. Rewrite R8 includes it.

**(f) The validation flights cost 6 % of pool time.** The cost-benefit is the practitioner's takeaway. It is already in
the text, but make it the clause that ends the selection paragraph.

---

## 3. Negative results as insight

| Result | Current wording | Assessment | Fix |
|---|---|---|---|
| C2 and C2b killed (l.121–123, l.691–699) | "neither captured any of it, and both were stopped by kill rules" | Good. The Eq. (8) explanation is given at l.697–699. The intro, though, presents it as failure before the explanation. | In the intro, give the reason in the same sentence: "both score experiments by quantities computed inside the class, and Eq. (8) shows these cannot see the absorbed bias." Related work (l.186–188) already frames C2 as "a measured instance … of the regime those results exclude", which is the right register. Echo it in §6.4. |
| P3 transfer not met (l.734–736) | "formally failed" | Apologetic, and it misses the point. The gate refused T3 *because* minimal admissibility leaves the floor at 29.6, which is the mechanism of §6.1. The pre-registered gate caught the mechanism before we understood it. | See §6, rewrite R7. |
| Certificate arena-insensitive in 3-DOF (l.458–459; contribution 4 "in decoupled modes"; l.878) | "does not extend usefully to coupled modes" | Neutral but flat. | "At order 3 the three-degree-of-freedom bound remains valid but no longer separates pools of different size; whether higher relaxation orders restore that sensitivity is open. The certificate is therefore a decoupled-mode tool, and in coupled modes the question it answers, whether there is enough information, is in any case not the one that decided readiness here (Sec. 6)." Do not invent a cause. |
| Stopping fails (§7.1–7.2) | "stops falsely … never stops"; "The reason is structural." | Good. Proposition 1 turns the failure into a theorem-backed boundary. | Lead §7.2 with the consequence: "No fixed in-pool threshold can certify readiness unless reference costs vary by less than 1+ε across vehicles; ours varied 2.5-fold." |
| C4b best-card rule: mean criterion missed (l.806–807) | "was not met … so this result is partial" | Apologetic close to an otherwise positive result. | See §6, rewrite R9. |
| No selector reached readiness (l.823–825) | "The verdict is partial in one respect that matters" | Acceptable. Reframe so the limit is the data, not the selector. | "Selection can only choose among what the data support: with the protocol's data, which excite the $uv$ coupling little, no class was ready on any vehicle, even for an oracle selector (best-class regret 0.65--2.47)." |
| Fragility mechanism untested (l.662–663) | "offers an explanation … but we have not tested it directly" | Fine, stated once. Keep. | none |

---

## 4. Limitations: repetitions and where each should live

The paper states its main scope limit **five times**. Repetition erodes the narrative more than any single caveat. Rule:
each caveat is stated once in Limitations, plus one local qualifier only where a number would otherwise be misread.

| Caveat | Occurrences | Keep at | Remove or shorten at |
|---|---|---|---|
| One ROV type, LQR, one pool (design, drift, stopping) | l.153–154 intro; l.163–164 Fig. 1 caption; l.471–472 §5.1; l.863–864 Discussion; l.868 Limits | **§5.1 l.472** (the reason: the only type whose prior is not near-ready) and **Limits** | Intro l.153–154: keep only "(scope in Sec. 9)". Fig. 1: cut the last two sentences of the scope clause and keep "Illustrative render". Discussion l.863–864: keep "should be measured again elsewhere" but drop the restatement. |
| Simulation only, no pool trial | l.31 thanks; l.153; l.871–872 | Limits plus thanks footnote | Intro l.153 ("All results come from simulation and published logs"): merge into the single scope pointer. |
| Clairvoyant planner is a reference, not an optimum | l.113; l.501–503; l.875 | §5.1 l.501–503 (the definition) | l.875: delete; it is a definition, not a limitation. l.113: keep "used only as a reference" (needed for the reader). |
| TTR is first passage, so headroom presumes a stopping oracle | l.254–256; l.685–688; l.876–877 | §3.3 (definition) and **§6.4 l.685–688**, where it is turned into insight ("one problem, not two") | l.876–877: delete. |
| Lower CI below 1.3 on two of three sets | l.682; l.876 | l.682 | l.876: delete. |
| CFD anchors ≈30 % model-form uncertainty | l.286–287; l.871 | §3.4 | Limits: shorten to "CFD anchors are not ground truth (Sec. 3.4)". |
| Added terms chosen with CFD knowledge / not rediscovered | l.552; l.823–824; l.874–875 | l.552 ("chosen before the run") and l.823–824 | Limits l.874–875: drop the second half. |
| Censoring-dominated headroom | l.514–515 (definition); Table 3 dagger; l.681; l.742 | Definition plus dagger | l.681: "(censoring-dominated)" duplicates the dagger, so keep one. |
| R2 reproduction tolerance missed | l.881; App. A l.903–906 | Appendix A, which also discloses the deviation | l.881: replace with "(deviation disclosed in App. A)" or keep as is; it is short. Keeping it is acceptable for integrity. |
| Certificate decoupled only | l.149–150; l.458–459; l.878 | §4.4 | Contribution 4 can keep "for decoupled modes". l.878: delete. |
| Stonefish rankings did not transfer | l.277–278; l.869–870 | Limits | l.277–278: change to "is discussed in Sec. 9" (already done) and fine as is. |

Net effect: the Limitations section stays complete, and the body loses about eight caveat clauses.

---

## 5. Title

**Current:** *Best Fit, Wrong Vehicle: Control-Ready Identification of Marine Robots under Model-Form Error*

- **For:** the main title is memorable and states the mechanism.
- **Against:** the subtitle reads as if the paper *delivers* control-ready identification. In fact, no practical method
  ended ready on the fresh F1b vehicles at ε = 0.1, and absolute readiness certification is declared open. A reviewer
  could call the subtitle an overclaim. It also hides the paper's second half (what a pool can decide) and the real-data
  and CFD breadth.

**Alternatives:**

1. *Best Fit, Wrong Vehicle: What a Pool Can and Cannot Decide When Identifying Marine Robots for Control*
   - Keeps the hook and names both halves of the paper.
   - "Cannot" signals the negative results as findings.
   - Slightly long.
   - **Recommended.**
2. *Best Fit, Wrong Vehicle: Physical Priors, Closed-Loop Validation and the Limits of Pool Identification for Marine
   Robots*
   - Names the two positive levers and the boundary.
   - Good for keyword search.
   - Reads more like a list.
3. *Rank, Don't Certify: Control-Relevant Identification of Marine Robots under Model-Form Error*
   - Leads with the practical rule.
   - Loses the paper's best image, and it undersells §6, the mechanism, which is the strongest evidence.

A safe minimal edit if the owner wants to keep the current title: change "Control-Ready Identification" to "Identifying
Marine Robots for Control". That removes the implied delivery claim.

---

## 6. Highest-impact BEFORE → AFTER rewrites

### R1: Abstract, final two sentences (instruments demoted to enablers)

**BEFORE (l.49–52):**
> A pool can still rank models: choosing structure by 52~s of closed-loop validation flights
> rather than by prediction picked the best class on 15 of 20 vehicles instead of 10, although no fixed in-pool threshold
> can certify readiness. An estimation core that traces inflated masses in public BlueROV2 logs to installed thrust of
> about half the bench curve, and an exactly certified bound on pool information, make these measurements possible.

**AFTER:**
> A pool can still rank models: choosing structure by 52~s of closed-loop validation flights rather than by prediction
> picked the best class on 15 of 20 vehicles instead of 10. No fixed in-pool threshold can certify readiness, because
> readiness is relative to a reference cost the pool cannot observe. The same pattern holds for scale. On public BlueROV2
> logs from two laboratories, our identifiable-ratio estimation core shows that masses inflated 1.6--2.9 times by a naive
> fit come from thrusters delivering about half their bench thrust. That factor can be fixed only by an anchor from
> outside the motion data. An exactly certified bound on pool information completes the toolkit.

### R2: Abstract sentence on in-class criteria (vague, reads as a list of failures)

**BEFORE (l.47–49):**
> Criteria computed inside the model class misled experiment design and stopping, and readiness, once
> reached, was usually lost.

**AFTER:**
> Criteria computed inside the model class cannot see this bias. Two adaptive designs built on them, one
> information-greedy and one aimed at readiness, were stopped by their own pre-registered kill rules. Parameter-uncertainty
> stopping stopped falsely or never. Readiness, once reached, was usually lost as data accumulated.

### R3: Contributions list (untyped; the methodology is ranked below "a boundary")

**BEFORE (l.132–151):** "Our contributions are four." followed by items 1–4 as in the draft.

**AFTER:**
> Our contributions are of four kinds.
> \begin{enumerate}
> \item \emph{Empirical: where control readiness is won and lost} (Sec.~\ref{sec:readiness}). Under model-form error the
>   best-fitting model can be a physically impossible vehicle. Loose prior-informed bounds, not more pool time or more
>   information, decided readiness, and readiness once reached was fragile. Evidence: a structure audit on CFD-anchored
>   truth, a constraint ablation, a pre-registered budget extension, and two adaptive designs rejected by their own rules.
> \item \emph{Theoretical: what a pool can decide} (Sec.~\ref{sec:pool}). A proposition shows that no fixed in-pool
>   threshold is both safe and reachable when reference costs vary across vehicles, whereas comparisons on one vehicle
>   are reference-free. Experiments confirm both halves: parameter-uncertainty and threshold stopping fail, and
>   control-validated structure selection works.
> \item \emph{Methodological: a control-readiness evaluation on a truth ladder} (Secs.~\ref{sec:problem},
>   \ref{sec:protocol}). It measures regret against an oracle-data model and time to readiness with all pool time
>   charged. The truths lie outside the identifier's class and include RANS-CFD force fields validated on DARPA SUBOFF,
>   which also expose structural errors in the hand-built cards of all three vehicle types. Reading rules were fixed
>   before results, and an independent reproduction was run from raw data.
> \item \emph{Instruments, validated on real data} (Sec.~\ref{sec:tools}). The first is a DVL-free estimation core for
>   autonomous, manual and logged data that fits only identifiable ratios and exports a controller-ready card. On
>   BlueROV2 logs from two laboratories it traces inflated masses to installed thrust of about half the bench curve.
>   The second is a certificate, exact in rational arithmetic, of what a pool cannot identify in decoupled modes.
> \end{enumerate}

### R4: Close of the intro (scope repeated; no unifying thesis)

**BEFORE (l.152–154):**
> The principles we build on are established (Sec.~\ref{sec:related}); our addition is to measure, on truth outside the
> identifier's class, where control readiness is won and lost. All results come from simulation and published logs, and
> the design, drift and stopping results concern one ROV type under LQR in one pool (Sec.~\ref{sec:limits}).

**AFTER:**
> The principles we build on are established (Sec.~\ref{sec:related}). Our addition is to measure, on truth outside the
> identifier's class, where control readiness is won and lost, and to show that it is won only with information the
> pool's motion data do not contain. Scope and limitations are collected in Sec.~\ref{sec:limits}.

The three-unobservables paragraph of §1.3 goes immediately before the contributions list.

### R5: Constrained card beats the reference (buried mid-paragraph)

**BEFORE (l.553–558):**
> Projecting the identifier fit with the prior-informed bounds of Eq.~\eqref{eq:proj} also removes every failure and
> gives a floor of $-0.23$: the constrained, misspecified card yields a controller about 22\% cheaper than the one built
> from the unlimited-data rich model. A cruder model whose errors fall where the controller does not look can serve the
> controller better, a possibility identification for control has long recognised~\cite{gevers2005} and that appears
> here in a physically parameterized marine model.

**AFTER:**
> Projecting the identifier fit with the prior-informed bounds of Eq.~\eqref{eq:proj} also removes every failure. It
> does more: on the step task it yields a controller about 22\% cheaper than the one built from the unlimited-data rich
> model (floor $-0.23$). A constrained, misspecified card thus beats the best predictor the data can produce. This is
> the paper's title in one number: the best fit is not the best model for control. Identification for control has long
> recognised this possibility~\cite{gevers2005}; here it appears in a physically parameterized marine model, and the
> lever is physical plausibility rather than controller-weighted fitting.

### R6: Clairvoyant planner ends worse than the tuned protocol (half a sentence)

**BEFORE (l.638–640):**
> Data chosen with knowledge of the truth behave differently on the two truths. On F1b the clairvoyant planner's final
> regret does not improve with more water either (0.34 at 900~s, 0.35 at 1800~s) and stays above the tuned protocol's, for
> reasons Sec.~\ref{sec:fragile} makes clear; on the CFD-anchored truth it improves from 0.47 to 0.39.

**AFTER:**
> Even data chosen with knowledge of the truth do not escape the plateau on F1b, and they end worse. The clairvoyant
> planner reaches readiness 1.87 times sooner than the tuned protocol on these vehicles (Sec.~\ref{sec:design}). Its
> final regret, however, is 0.34 at 900~s and 0.35 at 1800~s, almost twice the protocol's 0.19. Reaching a good model
> and ending with one are different things (Sec.~\ref{sec:fragile}). On the CFD-anchored truth the planner does improve
> with more water, from 0.47 to 0.39.

### R7: P3 transfer as mechanism, not apology

**BEFORE (l.734–737):**
> The pre-registered transfer of the design results to T3 formally failed: under minimal admissibility the identifier
> class's step floor is far above $\eps/3$, so the frozen task rule admits no task there. With the prior-informed bounds the
> step task qualifies (floor $-0.23$), and an explicitly exploratory design wave on vehicles 400--419 shows the F1b picture
> carrying over.

**AFTER:**
> The pre-registered transfer criterion to T3 was not met, and the reason is the mechanism of Sec.~\ref{sec:plausible}.
> It was caught by a gate written before we understood that mechanism. Under minimal admissibility the identifier
> class's step floor is 29.6, about 900 times the $\eps/3$ the frozen task rule requires, so the rule admits no task. With
> the prior-informed bounds the step task qualifies (floor $-0.23$). An explicitly exploratory design wave on vehicles
> 400--419 then shows the F1b picture carrying over.

29.6 / 0.033 ≈ 900. **[verify]** that the P3 gate was evaluated under minimal admissibility (the draft says so at
l.735).

### R8: Structure selection, with the 19/20 and the cost moved up front

**BEFORE (l.815–818):**
> Control-validated selection lowered mean deployed regret from 1.297 [1.07, 1.57] to 1.140 [0.98,
> 1.34], a paired difference of $-0.157$ [$-0.279$, $-0.059$] (better on 8 vehicles, worse on none, the same choice on 12).
> It picked the regret-optimal class on 15 of 20 vehicles against 10 for prediction. Prediction chose the most flexible
> class on 19 of 20, the expected behaviour of a fit criterion when extra parameters can absorb model-form error.

**AFTER:**
> Prediction chose the most flexible class on 19 of 20 vehicles, as a fit criterion must when extra parameters can absorb
> model-form error. Control validation chose the regret-optimal class on 15 of 20, against 10 for prediction. It lowered
> mean deployed regret from 1.297 [1.07, 1.57] to 1.140 [0.98, 1.34], a paired difference of $-0.157$ [$-0.279$,
> $-0.059$]: better on 8 vehicles, worse on none, the same choice on 12. The cost was 52~s of validation flights, about
> 6\% of the protocol's pool time.

If the 6 % clause is moved here, delete it from l.819–820.

### R9: Best-card rule, without the apologetic close

**BEFORE (l.804–807):**
> and keeping the
> best-validated card instead of the last one counters loss of readiness on most vehicles: median regret change $-0.016$
> [$-0.056$, $-0.002$] with the tuned protocol (15 of 20 better) and $-0.21$ [$-0.36$, $-0.056$] with the information-greedy
> design (16 of 20 better). The pre-registered criterion, a mean improvement with confidence interval below zero in both
> arms, was not met (means $-0.023$ [$-0.047$, $+0.0005$] and $-0.15$ [$-0.47$, $+0.25$]), so this result is partial.

**AFTER:**
> and keeping the best-validated card instead of the last one counters loss of readiness on most vehicles. The median
> regret change was $-0.016$ [$-0.056$, $-0.002$] with the tuned protocol (15 of 20 better) and $-0.21$ [$-0.36$,
> $-0.056$] with the information-greedy design (16 of 20 better). A few vehicles where the last card was better keep the
> pre-registered mean criterion from being met (means $-0.023$ [$-0.047$, $+0.0005$] and $-0.15$ [$-0.47$, $+0.25$]).
> The benefit is typical rather than guaranteed.

**[verify]** that the mean is pulled by a minority of vehicles where the last card was better (4–5 of 20 are not
better). If the source attributes it otherwise, keep only "The pre-registered mean criterion was not met (…); the benefit
is typical rather than guaranteed."

### R10: Discussion opener, stating the thesis as the three unobservables

**BEFORE (l.840–845):**
> One mechanism runs through the results. On out-of-class truth, least squares converges to the best predictor its class
> allows, and that predictor can be a vehicle with negative reverse thrust. [...] Everything that
> worked brought in information from outside the class: prior-informed physical bounds, the structural terms CFD revealed,
> and closed-loop validation used for comparisons.

**AFTER** (keep the middle sentences, replace the last sentence):
> Everything that worked brought in information from outside the class, and it did so for each of the three quantities
> pool motion cannot reveal. A weighed mass or bollard pull fixes the scale that Eq.~\eqref{eq:scale} leaves free; on
> real logs it shows the installed thrust to be half the bench curve. Prior-informed bounds and CFD-revealed terms
> supply the physics that Eq.~\eqref{eq:ovb} hides from prediction. A comparison on one vehicle cancels the reference
> cost that Proposition~\ref{prop:relative} shows no threshold can replace.

---

## 7. Smaller notes

- The abstract opens with the team's problem. That is good for robotics readers. The first *result* sentence ("physical
  plausibility rather than fit decided…") is strong; keep it.
- "is 75 times worse than ready" (l.44) is vivid but unusual. "has regret 75 times the readiness threshold" is more
  precise.
- In §4.3 the subsection title "Validation of the core" hides the real-data result. Split it into "4.3 In-class
  validation" and "4.4 Real logs: half the bench thrust", and renumber the certificate subsection to 4.5.
- Related work l.202–203, "We show it is necessary but far from sufficient", is a good claim for minimal admissibility.
  Echo the word "necessary" in §6.1.
