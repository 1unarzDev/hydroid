# R1 — Scientific-writer review of `main.tex` (paper-loop draft v1, 11 pp)

Reviewer stance: independent co-editor focused on narrative, significance, openings and presentation of contributions.
I read only `BRIEF.md` and `main.tex`. Every rewrite below uses numbers already in the draft. Where a sentence goes
beyond the evidence, I mark it **[evidence]**.

Overall: the draft already has a real argument and a memorable title. The intro's topic sentences tell the story
almost on their own (see §1). The main weaknesses are structural. (a) The unifying thesis ("in-class criteria answer
a question about the model, not the vehicle") arrives at the *end* of intro paragraph 6, when it should frame the
whole paper. (b) The strongest fact, that the failure happens with **unlimited noise-free data**, so it is not a data
problem, is missing from the abstract and comes late in the intro. (c) The headline section (§VI) opens with CFD
validation detail instead of its claim, and it does not start until page ~6, behind a full section of
instrument validation. (d) Several terms are used before they are defined (§6).

---

## Ranked changes (highest impact first)

| # | Change | Where | Impact |
|---|---|---|---|
| 1 | State the thesis (in-class criteria vs the vehicle) at the top of the argument, and repeat it in each section opening | Abstract, intro ¶2/¶4, §VI/§VII openers, Discussion | Turns a list of findings into one argument |
| 2 | Put "even with unlimited noise-free data" into the abstract and the first finding sentence | Abstract, intro ¶4 | Says why this is not a data-quantity story; the most surprising fact is currently buried |
| 3 | Open §VI-A with the claim; move the CFD/SUBOFF validation paragraph into §III-C (T3 definition) | §VI-A ¶1 → §III-C | Headline section starts with its result, not its apparatus |
| 4 | Reorder sections so the findings come before instrument validation (or merge §V into §IV) | Section order | Main result moves up ~1.5 pages; instruments read as the means, not the point |
| 5 | Reorder and sharpen the contributions: mechanism first, pool boundary second, evaluation third, instruments fourth | Intro list | Contributions lead with what is new to know |
| 6 | Rewrite the Discussion's first paragraph (two overreaches; see §4) and add a "what this changes for the field" paragraph | Discussion | Significance is under-stated, and two claims go beyond the evidence |
| 7 | Define *checkpoint*, *practical method*, *prior card*, *gate truth*, *envelope verdict* and *structure ensemble*, and remove internal IDs (Q2-F1B, C4B, …) from the prose | §III–§VII | Removes forward references that stop a quick reader |
| 8 | Cut the defensive tail of the intro (novelty disclaimer and scope) to one sentence each, and move the disclaimer list to Related Work | Intro last ¶ | Intro ends on the contribution, not a hedge; caveats stated once |
| 9 | Give the structure-selection result a scale (1.30 → 1.14; 15 vs 10 of 20) wherever "0.16" appears | Abstract, intro ¶7 | A bare "0.16" invites "relative to what?" |
| 10 | Tighten §VI-D's last sentence, which credits the drift result with something it does not show | §VI-D | Integrity: the drift interpretation is explicitly untested |

---

## 1. Does the narrative build? (topic-sentence test)

Intro topic sentences, read alone:
1. A team … needs a dynamics model its controller can rely on. ✔
2. The yardstick usually applied … does not measure what the team needs. ✔
3. We therefore measure … water time to a control-ready model. ✔
4. Measured this way, physical plausibility rather than fit decides controllability. ✔ (strong)
5. More of the same water does not substitute …, and readiness … does not last. ✔ (two claims in one topic sentence)
6. Criteria computed inside the model class also fail … to design … or stop. ✔
7. What does work in the pool is a relative decision. ✔

This sequence works. Two fixes make it an *argument* rather than a list:
- **Name the mechanism once, early** (end of ¶2). Then ¶4–¶7 each become an instance of it: plausibility (¶4),
  water (¶5), design/stopping (¶6), and the remedy that escapes it (¶7). At present the reader only meets the
  unifying sentence ("answers a question about that model rather than about the vehicle") at the end of ¶6.
- **Split ¶5.** "More water" and "readiness is fragile" are different claims, and the second is the more surprising.
  Alternatively, keep them together but make the topic sentence one claim: *"Neither more water nor a better planner
  holds readiness."*

Section-level topic test (first sentences of §V–§VII) is weaker:
- §V "On simulated logs whose truth lies in the identifier's class, OE …": a detail, not a claim. See R11.
- §VI-A "To give the ROV a truth whose hydrodynamics …": apparatus, not a claim. See R6.
- §VI-B "Data clearly help early": acceptable, but it states the non-finding first. See R7.
- §VII-A "The stopping rule C4 declares …": a definition, not a claim. See R10.

**Proposed section order.** Current: I Intro · II Related · III Problem · IV Instruments · V Do instruments work? ·
VI What decides readiness · VII What a pool can decide · VIII Discussion.
Proposed: I Intro · II Problem (incl. truth tiers + CFD validation) · III Instruments (method **and** their
validation, §V folded in as subsections III-D/E/F, ≈20% shorter) · IV What decides readiness · V What a pool can
decide · VI Related work · VII Discussion · VIII Limitations · IX Conclusion.
Rationale: the findings start about a page earlier, the instruments are read as enabling tools (which is how the
abstract frames them), and Related Work after the results can say exactly *where* this paper differs ("we show a case
where…") without forward references. If the venue norm requires Related Work as §II, at least merge §V into §IV.

---

## 2. Significance under-communicated / buried contributions

- **Unlimited noise-free data** (§VI-A, Table II) is the paper's strongest fact: the controller diverges on 10/20
  vehicles even when the base class is fitted with *no data limitation at all*. The abstract says "on CFD-anchored truth
  the resulting controller diverges", which a reader will take to mean finite pool data. Say "even fitted to unlimited
  noise-free data".
- **"Least squares on more of the same data converges to a different member"** (end of §VI-B) is a crisp, quotable
  mechanism sentence hidden at the end of a paragraph. The class's best member reaches 0.013, yet the protocol sits at
  0.19. That contrast is the cleanest single argument that the limit is the *estimator's target*, not the class or the
  data. Promote it to the section's topic sentence and to the abstract.
- **Real-log finding** (installed thrust ≈ half the bench curve, naive masses 1.6–2.9×) is a practical result with
  community value (it plausibly explains the spread in published BlueROV2 tables). It appears only in contribution 2
  and §V-B. One clause in the abstract is enough; the current abstract mentions the logs only as a "check".
- **The certificate's role in the argument** is stated only at the end of §V-C ("this is rarely the question that
  decides readiness"). That bridge is good. Use it in the intro too: the certificate is what lets the paper say
  *information is not the bottleneck*.
- **Implication for evaluation practice** is never stated. Marine identification methods are scored in-class by
  parameter/prediction error (¶2 says so). The paper shows a 0.6% prediction difference that separates divergence
  from control. A one-sentence recommendation in the Discussion (report closed-loop regret on out-of-class truth) is
  the field-level significance, and it is within the evidence.

## 3. Generic, defensive, repetitive or artificially profound prose

- *Repetitive:* "No headline result/number comes from a truth inside the identifier's class" appears in intro ¶3 and
  §III-C. Keep the §III-C version; in the intro, fold it into the truth description (see R4).
- *Defensive:* the intro's last paragraph (novelty disclaimer plus scope) ends the intro on a hedge. The memory rule
  "caveats once, brief" applies: one sentence pointing to §Limitations, and move the six-item disclaimer to Related Work.
- *Defensive/redundant:* in §IV-B, "The ceiling is not a method: it is an existence proof …, and it is not a global
  optimum." Shorten to "The ceiling is an existence proof, not a method or an optimum."
- *Cryptic:* "Physics, not sign, is what matters" (§VI-A). The reader has to decode it. Use "Prior knowledge, not sign
  constraints, is what restores control."
- *Slightly over-profound, but earned:* "Readiness is therefore a property of a moment in the data stream." Keep it,
  but drop "knowing when to stop matters as much as how to excite". The data do not compare the two magnitudes
  **[evidence]**.
- *Generic opening:* Discussion "The results fit one account." Replace it with the account itself (see §4).
- *Instrument language:* abstract "these instruments show that physical plausibility …". The instruments don't show
  it; the evaluation does.
- *Internal IDs in prose:* §IV-C lists "(Q2-F1B, C2B, C4-STOP, C4B, STRUCT-SEL, …)". Replace them with descriptive
  names (see R12).

## 4. Overreach flags (BRIEF §4)

- Discussion ¶1: "more of the same data converges to it more firmly". The plateau shows flat regret, not firmer
  convergence. **[evidence]** Use "more of the same data does not move it".
- Discussion ¶1: "every criterion computed inside the class … inherits the same blind spot". Only the tested
  criteria are evidenced. Use "each such criterion we tested".
- Discussion ¶2: "the constraints, not the data, decided controllability in every tier we tested". On T3,
  structure terms also restore control; T4 has no controllability test. Use "on both out-of-class truths".
- §VI-D last sentence: "the quantity that the drift above shows to be misleading". §VI-C says the drift interpretation
  is untested. Use "the in-class quantity that §VI-A shows can point away from the vehicle".
- §VI-C: "knowing when to stop matters as much as how to excite". The magnitudes are not compared (see above).

---

## 5. BEFORE → AFTER rewrites (LaTeX-ready)

### R1. Abstract (light-touch revision, same structure)

BEFORE: (lines 34–48, full abstract)

AFTER:
```latex
Teams that build or modify marine robots must identify a dynamics model in a small pool, usually without a Doppler
velocity log, and then trust a controller built from it. We judge such models by what that controller achieves on the
true vehicle: closed-loop regret relative to an oracle-data model, measured on simulated vehicles whose physics lies
outside the identifier's model class, one of them with hydrodynamics anchored to validated CFD. For an open-frame ROV
this measurement shows that physical plausibility, not fit, decides whether an identified model can be controlled.
Even with unlimited noise-free data, least squares absorbs missing hydrodynamics into parameters no vehicle has, such
as negative reverse thrust, and the resulting controller diverges on 10 of 20 CFD-anchored vehicles; the two lift
terms that restore control change held-out prediction by only 0.6\%. Without prior-informed physical constraints no
practical method becomes control-ready. With them, quadrupling the water given to the strongest practical protocol
leaves its regret at 0.19 against a readiness threshold of 0.10, although its own model class contains a member at
0.013. Criteria computed inside the model class mislead experiment design and stopping, and readiness, once reached,
is usually lost again. In-pool validation cannot certify readiness, because the reference cost is unobservable, but
it can rank models: choosing structure by 52~s of closed-loop flights instead of by prediction picks the best class
on 15 of 20 vehicles instead of 10 and lowers deployed regret by 0.16. A scale-free estimation core, checked on public
BlueROV2 logs where it traces inflated masses to installed thrust of about half the bench curve, and an exactly
certified bound on pool information make these measurements possible.
```
Why: the finding moves to sentence 3. The "unlimited data" fact is added. The 0.013 contrast shows that the limit is
the estimator's target, not the class. The tools move to the close, where they read as enablers and still carry the
real-log finding. "readiness" is now anchored by "control-ready" before "readiness threshold".

### R2. Abstract (substantially different version: problem → paradox → mechanism → remedy)

```latex
A controller built from an identified model must work on the real vehicle, yet marine-robot models are judged by how
well they fit data from a model of their own form. We measure instead the closed-loop regret of the controller on
simulated vehicles whose physics the identifier cannot represent, including an open-frame ROV with CFD-anchored
hydrodynamics, and ask what a small test pool without velocity sensing can and cannot deliver. The answer is a
paradox: the best-fitting model can describe a vehicle that cannot exist. Fitted to unlimited noise-free data, least
squares compensates for two missing lift terms with negative reverse thrust, and its controller diverges on 10 of 20
vehicles; adding the terms restores control while changing prediction by 0.6\%. Prior-informed physical constraints,
not data, decide readiness: without them no practical method reaches a regret of 0.10, and with them four times
the water leaves the strongest protocol at 0.19. Every in-class criterion we tested, whether information-driven
design, parameter-uncertainty stopping or self-predicted regret, inherits the same blind spot, and readiness reached
along the way is usually lost. What survives is comparison. Because the reference cost cancels between candidates,
52~s of closed-loop validation flights choose model structure better than prediction does (best class on 15 of 20
vehicles against 10), whereas no in-pool test can certify readiness outright. A scale-free estimation core, validated
on real BlueROV2 logs from two laboratories, and an exactly certified bound on pool information support the
measurements.
```

### R3. Intro ¶2: add the thesis sentence at the end (replace the last two sentences)

BEFORE:
```latex
... meets the same issue as objective mismatch~\cite{lambert2020objective,elmachtoub2022spo}. What has been missing for
marine robots is a way to measure the gap when the vehicle's physics is not in the model class, and to learn what it
implies for how a pool should be used.
```
AFTER:
```latex
... meets the same issue as objective mismatch~\cite{lambert2020objective,elmachtoub2022spo}. For marine robots the gap
has not been measured where it matters: on vehicles whose physics the model class cannot represent. There, every
criterion an identification pipeline can compute for itself (fit, parameter covariance, information, the regret its
own model predicts) answers a question about the model, while the controller is flown on the vehicle. This paper
measures how far apart the two answers are, and what that implies for how a pool should be used.
```

### R4. Intro ¶3: compress the truth description, remove the duplicate "No headline result"

BEFORE:
```latex
at most $\eps=0.1$, a threshold fixed before any method was compared. No headline result comes from a truth inside the
identifier's class: a gate truth adds cross-flow drag, thruster--hull interaction, wall effects, fluid memory and tether
drag to a planar vehicle model, and a second truth replaces the hydrodynamics of an open-frame ROV with RANS-CFD force
fields validated on DARPA SUBOFF~\cite{roddy1990,liu1998suboff}. Public BlueROV2 logs from two
laboratories~\cite{khanmeh2026,torroba2026} test the estimator on real data.
```
AFTER:
```latex
at most $\eps=0.1$, a threshold fixed before any method was compared. Every headline result is measured on a truth the
identifier cannot represent: one adds cross-flow drag, thruster--hull interaction, wall effects, fluid memory and
tether drag to a planar vehicle model, and the other replaces an open-frame ROV's hydrodynamics with RANS-CFD force
fields validated on DARPA SUBOFF~\cite{roddy1990,liu1998suboff}. Public BlueROV2 logs from two
laboratories~\cite{khanmeh2026,torroba2026} test the estimator on real data.
```
(The undefined "gate truth" is removed from the intro; ¶4 then says "the first truth" instead of "the gate truth".)

### R5. Intro ¶4: lead with the unlimited-data fact; define "tuned protocol" and "checkpoint" before using them

BEFORE:
```latex
Measured this way, physical plausibility rather than fit decides whether an identified model can be controlled. When
the model class misses a term, least squares returns the best predictor in that class, and the best predictor can be a
vehicle that cannot exist. On CFD-anchored truth the base class lacks a sway lift term proportional to $uv$. Fitted to
unlimited noise-free data it compensates with negative reverse thrust gains and too little sway inertia, and the LQR
controller built from it diverges on 10 of 20 vehicles. [...] The same failure runs through the gate
truth: the reverse-gain constraint is active at 83\% of the tuned protocol's checkpoints, and without the prior
constraints none of the practical methods we tested ever reaches readiness.
```
AFTER:
```latex
Measured this way, physical plausibility rather than fit decides whether an identified model can be controlled, and
it does so before data quantity enters at all. When the model class misses a term, least squares returns the best
predictor in that class, and the best predictor can be a vehicle that cannot exist. On CFD-anchored truth the base
class lacks a sway lift term proportional to $uv$; fitted to unlimited noise-free data, it compensates with negative
reverse thrust gains and too little sway inertia, and the LQR controller built from it diverges on 10 of 20 vehicles.
Adding the two missing lift terms restores control, yet they improve held-out prediction by only 0.6\%; bounding the
fit with prior-informed physical constraints also restores control, whereas enforcing signs and positive definiteness
alone does not. The same failure runs through the first truth. For a tuned least-squares practitioner protocol, the
strongest non-clairvoyant method we found, the reverse-gain constraint is active at 83\% of the points at which the
card is refitted and scored, and without prior-informed constraints no non-clairvoyant method we tested ever reaches
readiness.
```

### R6. §VI-A opening: claim first; move CFD validation to §III-C

BEFORE (lines 403–411, starting "To give the ROV a truth whose hydrodynamics no hand-built model shares, we computed
RANS force fields …")

AFTER (new §VI-A first paragraph; move the existing CFD paragraph verbatim to the end of §III-C, as a
`\paragraph{CFD anchors}` with `\label{sec:cfd}`):
```latex
The clearest case is the one with no data limitation at all. On the CFD-anchored ROV (T3, Sec.~\ref{sec:cfd}), the
identifier's base class lacks the strong sway-lift term $Y_{uv}$ that CFD reveals. We fitted the base class to
unlimited noise-free T3 data and asked whether the controller built from the best fit can control the vehicle.
```
Then the current ¶2 ("Fitted to unlimited noise-free T3 data, the base class does what least squares must …") follows
unchanged. Effect: §VI opens on its question and answers it within three sentences.

### R7. §VI-B opening: state the result, then the trajectory

BEFORE:
```latex
Data clearly help early: the tuned protocol's mean regret falls from 2.53 at 300~s to 0.20 at 900~s. Whether they keep
helping was tested by a pre-registered budget extension on 20 fresh F1b vehicles, with a reading rule fixed in advance:
```
AFTER:
```latex
Once the fit is constrained, the limit is not water. The tuned protocol's mean regret falls quickly, from 2.53 at
300~s to 0.20 at 900~s, and then stops falling, although the identifier class contains a member at 0.013. We tested
this plateau with a pre-registered budget extension on 20 fresh F1b vehicles and a reading rule fixed in advance:
```
And end the paragraph with the current final sentence, unchanged. It is now the payoff of a set-up:
`Least squares on more of the same data converges to a different member.`

### R8. §VI-C closing (remove the unevidenced comparison)

BEFORE:
```latex
tested this interpretation directly. Readiness is therefore a property of a moment in the data stream, and knowing when
to stop matters as much as how to excite.
```
AFTER:
```latex
tested this interpretation directly. Readiness is therefore a property of a moment in the data stream, which makes
the decision of when to stop as consequential as the choice of what to fly. Section~\ref{sec:pool} asks whether the
pool can make that decision.
```

### R9. §VI-D closing (integrity fix and a link back to the mechanism)

BEFORE:
```latex
fresh vehicles and never ready at $\eps=0.1$. In the budget extension C2b's final regret is about six times the tuned
protocol's (1.19 vs 0.19). Both designs choose experiments by what they reduce in parameter uncertainty or in regret
predicted under the identifier's own class, the quantity that the drift above shows to be misleading.
```
AFTER:
```latex
fresh vehicles and never ready at $\eps=0.1$. In the budget extension C2b's final regret is about six times the tuned
protocol's (1.19 vs 0.19). Both designs score experiments by what they reduce in parameter uncertainty or in regret
predicted under the identifier's own class. Section~\ref{sec:plausible} shows that this in-class quantity can point
away from the vehicle; the clairvoyant ceiling, which scores experiments on the truth, is the only arm that finds the
headroom.
```

### R10. §VII-A opening: claim first

BEFORE:
```latex
The stopping rule C4 declares a card sufficient when $S_t=W_t+B_t\le\eps$, where [...]
```
AFTER:
```latex
If in-class criteria mislead design, they should also mislead the decision to stop, and they do, in both directions.
The stopping rule C4 declares a card sufficient when $S_t=W_t+B_t\le\eps$, where [...]
```
(And delete "it fails in both directions" from the next sentence: "Calibrated on F1b against the true regret of
every run (Table~\ref{tab:stop}), it stops falsely with Fisher-information ellipsoids: …")

### R11. §V opening: say why the section exists

BEFORE:
```latex
\section{Do the Instruments Work?}\label{sec:res-tools}
\subsection{Estimation without velocity sensing}
On simulated logs whose truth lies in the identifier's class, OE with the same sensors as EE (pose, heading, gyro) is
```
AFTER:
```latex
\section{Do the Instruments Work?}\label{sec:res-tools}
Before using the instruments to study model-form error, we check them where the answer is known: on in-class
simulated logs, on real logs from two laboratories, and against exhaustive trajectory search.
\subsection{Estimation without velocity sensing}
On simulated logs whose truth lies in the identifier's class, OE with the same sensors as EE (pose, heading, gyro) is
```

### R12. §IV-C: replace internal IDs with names

BEFORE:
```latex
labelled confirmatory (Q2-F1B, C2B, C4-STOP, C4B, STRUCT-SEL, the budget extension and the constraint ablation),
exploratory (the T3 design wave, Sec.~\ref{sec:t3wave}), or post hoc
```
AFTER:
```latex
labelled confirmatory (the F1b design comparison and C2, C2b, both stopping studies, structure selection, the budget
extension and the constraint ablation), exploratory (the T3 design wave, Sec.~\ref{sec:t3wave}), or post hoc
```

### R13. Contributions list: reordered, finding first

AFTER:
```latex
Our contributions are four.
\begin{enumerate}
\item \emph{A mechanism that limits control readiness under model-form error} (Sec.~\ref{sec:readiness}): the
  best-fitting model can be physically impossible and uncontrollable even with unlimited data, prior-informed
  constraints rather than water or information decide readiness, and readiness once reached is fragile. The evidence
  is a structure audit on CFD-anchored truth, a constraint ablation, a pre-registered budget extension, a robust drift
  statistic and two adaptive designs rejected by their own pre-registered rules.
\item \emph{A boundary on what a pool can decide} (Sec.~\ref{sec:pool}): parameter-uncertainty stopping fails, no
  absolute in-pool threshold can certify readiness, and closed-loop validation supports relative choices of
  structure and model.
\item \emph{A control-readiness evaluation} for marine-robot characterization (Secs.~\ref{sec:problem},
  \ref{sec:protocol}): regret against an oracle-data model, time to readiness with all water time charged, truths
  outside the identifier's class including a CFD-anchored ROV, analysis plans fixed before results, and an
  independent reproduction from raw data.
\item \emph{Two instruments} (Sec.~\ref{sec:tools}): an estimation core for autonomous, manual and logged data without
  DVL that fits only identifiable parameter ratios and exports a controller-loadable model card, which on real
  BlueROV2 logs traces naive masses 1.6--2.9$\times$ too large to installed thrust of about half the bench curve;
  and an exact-arithmetic certificate of what a pool can identify in decoupled modes.
\end{enumerate}
```

### R14. Intro closing paragraph (defensive tail → one pointer)

BEFORE: (lines 141–146, "We do not claim novelty for … states the remaining limits once.")

AFTER:
```latex
The principles we build on (identification for control, physically consistent estimation, optimal excitation and
decision-oriented stopping) are established (Sec.~\ref{sec:related}); our addition is to measure, on truth outside the
identifier's class, where control readiness is won and lost. All results are from simulation and published logs, and
the design, drift and stopping results concern one ROV family under LQR in one pool (Sec.~\ref{sec:limits}).
```
Move the explicit list "We do not claim novelty for … \cite{karras2019,…}" to the end of Related Work ¶1.

### R15. Discussion ¶1 (light-touch revision, with overreach fixes)

BEFORE: (lines 679–685, "The results fit one account. …")

AFTER:
```latex
One mechanism runs through the results. On out-of-class truth, least squares converges to the best predictor its
class allows, and that predictor can be a vehicle with negative reverse thrust. More of the same data does not move
it, readiness reached on the way is lost, and each criterion we tested that is computed inside the class (information,
parameter covariance, self-predicted regret) inherits the same blind spot when it is used to design experiments or to
stop. Everything that worked brought in information from outside the class: prior-informed physical bounds, the
structural terms that CFD revealed, and closed-loop validation used for comparisons.
```

### R16. Discussion ¶1 (substantially different version: significance-first)

```latex
Identification methods for marine vehicles are usually ranked by how well they fit data generated by a model of their
own form. Our results suggest that this ranking can be silent about the property a team needs. Between a model whose
controller diverges on half the vehicles and one that controls them, held-out prediction differed by 0.6\%; between
900~s and 3600~s of a strong protocol, regret did not move although a ready model existed in the class; and two
adaptive designs that maximised in-class information or in-class predicted regret did no better than a written
protocol. The common cause is that a criterion computed inside the model class is answered by the model, not by the
vehicle. The remedies that worked share the opposite property: prior-informed physical bounds, structure revealed by
CFD, and closed-loop flights compared against one another all carry information the class does not contain. For
evaluating identification methods, this argues for reporting closed-loop regret on truth outside the identifier's
class alongside prediction error.
```

### R17. Discussion ¶2 (overreach fix)

BEFORE:
```latex
than with admissibility alone, because the constraints, not the data, decided controllability in every tier we tested.
```
AFTER:
```latex
than with admissibility alone: on both out-of-class truths, prior-informed constraints, not additional data, decided
whether the identified model could be controlled.
```

### R18. Conclusion

BEFORE: (lines 716–721)

AFTER:
```latex
A team characterizing a marine robot wants a model its controller can rely on, and fit is a poor proxy for that.
Measured by closed-loop regret on truths the identifier cannot represent, the best fit described a vehicle that cannot
exist even with unlimited data; prior-informed physical constraints, not more water, decided whether the model could
be controlled; readiness once reached was fragile; and criteria computed inside the model class misled both
experiment design and stopping. The pool is still useful for decisions that compare: a minute of closed-loop
validation flights chose model structure better than prediction did. Certifying in the pool that a model is ready
remains open, because the reference it is measured against cannot be observed there.
```
(Note: "a minute" ≈ 52 s; use "52~s" if a precise figure is preferred.)

---

## 6. Terms used before definition (or never defined)

| Term | First use | Problem / fix |
|---|---|---|
| *readiness*, *readiness threshold* | Abstract l.44–45 | "control-ready" is never said in the abstract before "readiness". Add "control-ready" first (R1 does). |
| *model card* | Abstract l.38 | Unexplained in the abstract; "scale-free model card" can become "scale-free model" or be glossed. |
| *practical method / protocol* | Abstract l.44, intro ¶4 | Never defined. Define once as "non-clairvoyant" (R5). |
| *tuned protocol* | Intro ¶4 (l.96) | Defined only in ¶5 (l.101). Swap the order (R5). |
| *checkpoint(s)* | Intro l.96, 105 | **Never defined anywhere.** Define in §IV-A or B: at what interval the card is refitted and its regret evaluated. |
| *gate truth* | Intro l.95 | "Gate" (task gate) is explained only in §III-B. Drop it from the intro (R4) or define it. |
| *prior card* | §IV-B l.269 | Never defined; "the physics prior" appears in §V-A. Define it in §III-A: "the prior card, built from geometry and component data before any water time". |
| *pseudo-true parameters* | §VII-A l.604 | Undefined; add "(the best in-class parameters for the truth)". |
| *structure ensemble*, *bias term* | §IV-A l.312, §VII-A l.600 | The core's structure ensemble is never introduced in §IV-A. Add one sentence to §IV-A. |
| *envelope verdicts* | §VII-A l.606 | Undefined. Gloss it: "verdicts on whether the arena and actuators allow the task at all". |
| *Trend only* (Table III) | Table before §VII-B | Defined only in the next subsection; add it to the caption. |
| *T2 / Stonefish* | Limitations l.703 | Never introduced. Add one clause to §III-C. |
| *K9b diagnostic* | Appendix C | Unexplained; gloss it in one clause. |
| *seed* vs *vehicle* | §IV-C "development seeds" vs "vehicles 0–19" | State once that one seed = one randomized vehicle. |
| $\varphi$ vs $\phi$ | §IV-C cert ($\varphi(\nu)$) vs §IV-A ($\phi$ coefficients) | Visual clash; rename the cert regressor, e.g. $\chi(\nu)$. |
| Internal IDs (Q2-F1B, C2B, C4-STOP, C4B, STRUCT-SEL, R1c, H1b, P3) | §IV-C, §VI-E, pending slots | Keep them in `% ev:` comments only; use names in prose (R12). "P3 formally not met" in §VI-E is said as "the pre-registered transfer … is formally not met", which is fine. |

## 7. Smaller notes
- Title is strong; keep it. The running head is fine.
- Fig. 4 caption (bestfit): "differs by only 0.6\% between the three models". The text gives 0.6% between base and
  augmented only; check that the constrained model is also within 0.6% or reword. **[evidence]**
- §VI-A "seventy-five times the readiness threshold": 7.50 / 0.10 = 75 ✔, but the comparison bar for floors is ε/3.
  Say "seventy-five times ε" to avoid confusing it with the floor criterion.
- §IV-A "(the eight marginally, floor 0.0329 against $\eps/3=0.033$)": honest and good. Keep it.
- Intro ¶6: "neither captured any of it" is slightly strong given C2+bias at 0.97 [0.87, 1.07]. Use "neither was
  faster than the tuned protocol".
