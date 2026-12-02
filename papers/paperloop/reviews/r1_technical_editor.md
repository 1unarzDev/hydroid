# R1 — Technical editor review (language, terminology, notation)

Reviewer role: independent technical editor (robotics/control journal). Scope: prose, terminology, notation and
number formatting in `main.tex` (draft v1, 2026-12-02) and the text inside the built figures. I did not assess the study
design. Items are ranked by impact within each section; the top-10 list at the end orders the whole review.

Line numbers refer to `main.tex` as of this review. Each BEFORE block is copied verbatim from a single source line, so
a search/replace can apply it (the exceptions, marked "multi-line", contain the source newline).

---

## 1. Terminology audit (ranked by impact)

| # | Term / symbol | Where it is inconsistent or overloaded | Recommended single usage |
|---|---|---|---|
| T1 | **"ceiling" (clairvoyant ceiling)** | A ceiling is an upper bound, but the text says it is "not a global optimum" (l.316), on F1b its final regret is *worse* than the tuned protocol's (0.34 vs 0.19, l.497–499), and it loses readiness more than the protocol does. The word also appears in "$\Mstar$ is a reference, not a ceiling" (l.212) with a different meaning. A control reviewer will read "ceiling" as a bound and object. | Rename to **clairvoyant planner** (or "clairvoyant reference") everywhere, including tables, figures (fig_ttr, fig_fragile, fig_plateau legends say "ceiling") and the headroom definition. Keep "headroom" for the RMST ratio. At l.212 write "not a lower bound on cost". |
| T2 | **"controllability" / "can be controlled"** | Title of Sec. 6.1 ("Physical plausibility decides controllability"), l.40, l.89, l.183, l.688, l.718. In a control journal *controllability* is the Kalman rank property; here it means "the LQR controller synthesized from the card does not diverge on the true vehicle". "Whether an identified model can be controlled" is also a category error (a model is not controlled). | Use **closed-loop usability** or, plainly, "whether a controller synthesized from the model works on the vehicle". Retitle Sec. 6.1 "Physical plausibility decides whether the controller works". Never use "controllability" in the non-technical sense. |
| T3 | **"vehicles" vs "seeds"** | The text says "10 of 20 vehicles", "vehicles 0–19", "fresh vehicles"; the methods say "development seeds", "report seeds", "seed-bootstrap", "seed sets" (l.516), "T3 seeds 440–459" (l.501); every data figure says "seeds" (fig_ttr "fraction of seeds", fig_rank "seeds (T3 420–439)", fig_fragile "n = 40", fig_plateau "fresh seeds 500–519"). A reader can also take "20 vehicles" to mean 20 different designs, when they are random parameter realizations of one ROV design (±30% on T3). | Define once in Sec. 5.1: "each seed draws one realization of the vehicle's parameters, which we call a *vehicle*; vehicle sets are named by their seed ranges." Then use **vehicle** in text, captions and figure labels; keep "seed" only in "seed-paired bootstrap". Replace "seed sets" (l.516, l.577) with "vehicle sets". |
| T4 | **Vehicle-level words: family / type / vehicle** | "three vehicle families" (Fig. 1), "Three planar vehicles are studied" (l.298), "one vehicle family (the ROV)" (l.702), "second vehicle families" (l.710). Once T3 is fixed, "vehicle" means a realization, so these collide. | **Vehicle type** for ROV / catamaran / torpedo; **vehicle** for a realization. "Second vehicle families" → "other vehicle types". |
| T5 | **Model classes: identifier class / base class / rich class / augmented class / identifier's model class** | $\Mstar$ is "the best model in a *rich* class" (l.82, l.205); the floor is the "best *identifier-class* model" (l.217); on T3 the identifier uses a "*base* class" (l.410); l.302 says "best rich-class model" for the MPC gap; l.493 says "the identifier class ... its best member reaches 0.013". The reader cannot tell whether rich class = identifier class (on F1b?) or what $\Mstar$ is on T3. If $\Mstar$ on T3 were the base class fitted to unlimited noise-free data, the base-class floor (7.50) could not be measured against it; the appendix (l.728–729) also mentions "inadmissible oracle cards on T3". | Define all four in Sec. 3.2 in one place: *identifier class* (what the core fits; equals the *base class* on T3), *augmented class* (base + $Y_{uv}$, $N_{ur}$), *rich class* (the class used only to build $\Mstar$), and state explicitly which class $\Mstar$ belongs to on F1b and on T3. Then never use "best rich-class model" for anything except $\Mstar$. |
| T6 | **"floor"** | Defined as "the signed regret of the best identifier-class model" (l.217). Reused at l.303 for "a model-form floor no amount of data removes" (an MPC cost ratio vs true dynamics, *not* a regret vs $\Mstar$), and l.418/423 "step-task floor", "the floor at 29.6", Table II "regret floor". | Keep **floor** = signed regret vs $\Mstar$ of the identifier-class model fitted to unlimited noise-free data (state "fitted to unlimited noise-free truth data" in the definition). At l.303 say "model-form cost gap". Always write "floor (signed)" in tables. |
| T7 | **Constraints: prior-informed constraints / bounds / projection / clamp / "the prior constraints" / "reverse-gain constraint" / "reverse-gain bound"** | All used for the same object (l.94, 96, 97, 268–274, 421, 466–472, 688). | **prior-informed constraints** = the set; **projection** = the operation ("projected onto the prior-informed constraints"); **bound** = one inequality (e.g. "the reverse-gain bound"). Drop "the prior constraints" and "clamp" (fig captions). The minimal alternative is always **minimal admissibility** (not "enforcing signs and positive definiteness alone" in one place and "minimal admissibility projection" in another; pick "minimal-admissibility projection" and define it once at l.271). |
| T8 | **"admissible"** | Three meanings: "admissible region $X_A$" (safety, l.196), "admissible trajectories" (certificate, l.285, l.389), "minimal admissibility"/"admissible fits" (physical consistency, l.271, l.420). | Keep **admissible** only for physical consistency of parameters. Use **safe region** $X_A$ and **feasible trajectories** for the others. |
| T9 | **"tuned protocol" vs "strongest practical method/protocol" vs "tuned least-squares practitioner protocol" vs "the protocol" vs "protocol_ls"/"protocol (LS)" (figures)** | The abstract says "strongest practical protocol"; the intro uses "the tuned protocol's checkpoints" (l.96) one paragraph *before* the term is introduced (l.101); figures say "tuned protocol (LS)", "protocol". | Introduce once in the intro: "a written practitioner protocol fitted by least squares and tuned on development vehicles (the *tuned protocol*)". Use **tuned protocol** thereafter, everywhere including figure legends. Drop "strongest practical method/protocol" or use it once as a description, never as a name. |
| T10 | **Arm codes C2, C2b, C4, C4b; experiment IDs Q2-F1B, C2B, C4-STOP, C4B, STRUCT-SEL, K9b, R1a/R1c, D-opt** | Internal labels. C2B (caps, l.326) vs C2b; C4b appears in Table III (l.612) before it is defined (l.630); "D-opt" in fig_ttr but no code in text; "R1a" in fig_ttr panel title; "K9b" (App. C) never explained; the experiment-ID list at l.326 is meaningless to readers. | Either (a) give each arm a descriptive name with the code as a tag on first use: *information-greedy design (C2)*, *readiness-rollout design (C2b)*, *uncertainty stopping (C4)*, *validation stopping (C4b)*, *H_R-weighted D-optimal design*, *fixed multisine*, *prior-only*; or (b) put all arms in one table in Sec. 5.1 (recommended; see §3). Remove experiment IDs from the text (keep them in `% ev:` comments) and figure panel titles; describe K9b in words. |
| T11 | **"gate"** | "gate truth" (F1b, l.84, l.95, l.466) and "frozen task gate" (admission rule, l.299, l.586). Two unrelated objects share the word. | Call F1b **the F1b truth** (or "the main simulated truth") and reserve **task gate** for the admission rule, named where it is defined (l.215–218). |
| T12 | **Truth names F1, F1b, T2, T3, T4** | Mixed prefixes (F vs T); T2 (Stonefish) appears only in Limitations, unnamed; "truth tiers" appears only in Fig. 2's caption; the intro describes F1b and T3 without their names. | Add one sentence in Sec. 3.3: "We call the truth models *tiers*: F1 (in-class), F1b, T3 (CFD-anchored), T4 (real logs); a Stonefish tier, T2, is discussed in Sec. 9." Name F1b and T3 in parentheses at first mention in the intro (edits E10–E11). |
| T13 | **"model card"** | Defined well (l.199). Note the collision with ML "model cards" (Mitchell et al., 2019, documentation sheets). Also "prior card" (l.269) is never defined, and "oracle cards" (l.728) means $\Mstar$. | Keep **card**; add "(not to be confused with documentation model cards)" only if a reviewer raises it. Define **prior card** $\hat M_0$ in Sec. 4.2 ("the card built from the physics prior before any data"). Replace "oracle cards" with "oracle-data models $\Mstar$". |
| T14 | **"oracle"** | "oracle-data model" ($\Mstar$), "oracle reference" (l.422), "oracle-best class" (l.658), "the oracle included" (l.664, meaning a selector that knows true regret). | **oracle-data model** for $\Mstar$ only. For STRUCT-SEL use **regret-optimal class** and "a selector that knows true regret". |
| T15 | **"envelope"** | "Envelope verdicts" (C4, l.606: an operating-envelope feasibility check, never defined) vs "left the evaluation envelope" (Fig. 6 caption: divergence, regret capped at $10^3$). | **Evaluation cap** for divergence ("regret capped at $10^3$"). Define the C4 envelope verdict in one clause ("whether the arena and actuator authority allow the task at all"). |
| T16 | **"lose readiness" / drift / hysteresis rule / re-exceedance / excursion** | The robust rule is defined at l.324–325 without a name; "hysteresis rule" first appears at l.516; "drift" is used in the contributions (l.135, "a robust drift statistic") before either. | Name the rule where it is defined: "**hysteresis rule**: a card that reached $\eps$ *loses readiness* if its regret later exceeds $1.5\eps$ at two or more consecutive checkpoints". Use **drift** only as the umbrella noun ("readiness drift") after Sec. 6.3, and define **checkpoint** (the evaluation after each primitive / every N s?) in Sec. 5.1; it is used from l.96 on without definition. |
| T17 | **"water", "water time", "budget", "15 minutes"** | "four times the water", "52 s of validation water", "more of the same water", "water time", "budget", "within 15 minutes" (l.104) vs "900 s" everywhere else. | **Water time** in every quantitative statement; "budget" = the water-time limit of a run. Keep "more of the same water" only in the section title. Always seconds (900 s, not 15 minutes). |
| T18 | **regret: signed / clipped / mean / median / final / final-state** | Eq. (1) is clipped; floors are signed; headroom uses clipped; "mean final regret" (l.490) vs "median final regret" (l.471) vs Fig. 7 plotting "median, IQR" while the text quotes means. | State in Sec. 3.2 which statistic each result uses: "Unless stated otherwise, regret is clipped (Eq. 1) and summarized by the mean over vehicles; floors are signed." Then make Fig. 7's caption match (or quote medians). |
| T19 | **"readiness" family** | "ready", "control-ready", "reaches readiness", "crosses $\eps$", "becomes ready", "ever ready", "ready now". Acceptable, but "sufficient" (C4, l.598, Table III "Sufficient-stop") introduces a fifth term. | Use **ready** / **control-ready**; replace "sufficient" by "ready" in Sec. 7.1 and Table III ("Stop outcomes"). |
| T20 | **Π (dimensionless groups vs projection)** | Sec. 4.3 defines $\Pi_1,\Pi_3,\Pi_4$ (dimensionless groups) with $\kappa$ in place of the missing $\Pi_2$; Fig. 2 (`make_fig_method.py` l.215, l.250) labels the prior-informed projection "$\Pi$: prior bounds" and "→ design, $\Pi$". Same symbol, unrelated objects; $\Pi$ is not used for the projection anywhere in the text. | Reserve $\Pi_i$ for dimensionless groups and write $\Pi_2=\kappa$ (or rename $\kappa$ to $\Pi_2$). In Fig. 2 use $\mathcal P_{\mathcal C}$ (projection onto the constraint set $\mathcal C$) or just the words "prior-informed projection". |
| T21 | **"bag"** | ROS jargon (l.229, 363, 375, fig_reallogs "D2 bag 10-30"). | "recording" (or "log") in text; "bag" only once in parentheses where D2 is introduced. |
| T22 | **"primitive"** | Used in l.197 ("bounded primitives") before definition at l.307. | Define at first use or replace at l.197 (edit E22). |
| T23 | **"arm"** | Used at l.268 ("every design arm") before definition at l.308. | Define at first use (edit E26). |
| T24 | **Spelling (IEEE uses US English)** | Mixed: "characterization, synthesized, linearizations, parameterization" (US) vs "summarise" (l.215), "optimise" (×2: l.165, l.176), "optimised" (l.389), "maximising" (l.311), "Modelling" (l.389), "artefact" (l.287), "centred" (l.307), "realisations" (l.660), "manoeuvres" (×3), "favoured" (l.662). | US throughout: summarize, optimize(d), maximizing, Modeling, artifact, centered, realizations, maneuvers, favored. |

---

## 2. Sentence-level edits (BEFORE → AFTER), ranked by impact

Conventions applied: ratios carry no "×" inside CI brackets (write `1.43 [1.19, 1.81]`, and state once that brackets
are 95% CIs from the paired vehicle bootstrap); ranges use `--` with the unit once (`1.6--2.9$\times$`, `0.08--0.34`);
times in seconds with `~s`; CIs and point estimates reported at the same precision (2 significant decimals for
regret, 2 for ratios).

### High impact (precision, jargon before definition, misleading words)

**E1. Abstract, l.40 — "instruments show" (instruments measure; the evaluation shows), and "can be controlled" (T2).**
```latex
these instruments show that physical plausibility, not fit, decides whether an identified model can be controlled.
```
```latex
this evaluation shows that physical plausibility, not fit, decides whether a controller built from the identified model works.
```

**E2. Abstract, l.37 — dangling "one with"; ambiguous whether the CFD vehicle is one of the simulated vehicles.**
```latex
outside the identifier's model class, one with hydrodynamics anchored to validated CFD. To make this measurement we
```
```latex
outside the identifier's model class, including an ROV whose hydrodynamics are anchored to validated CFD. To make this measurement we
```

**E3. Abstract, l.44 — "strongest practical protocol" is undefined; "the water" is colloquial.**
```latex
readiness, and with them, quadrupling the water given to the strongest practical protocol leaves its regret at 0.19
```
```latex
readiness; with them, quadrupling the water time given to the best practical method, a tuned least-squares protocol, leaves its mean regret at 0.19
```

**E4. Abstract, l.47–48 — specify the comparison; the absolute level matters to a quick reader (no class was ready), say it in one clause. (multi-line)**
```latex
reference cost is unobservable, but it can rank models: choosing structure by 52~s of closed-loop flights instead of by
prediction lowers deployed regret by 0.16.
```
```latex
reference cost is unobservable, but it can rank models: choosing model structure by 52~s of closed-loop validation flights
instead of by held-out prediction lowers mean deployed regret from 1.30 to 1.14.
```

**E5. l.96 — "tuned protocol" used one paragraph before it is introduced (T9); "failure" vs Sec. 6.1's "mechanism".**
```latex
control, whereas enforcing signs and positive definiteness alone does not. The same failure runs through the gate
```
```latex
control, whereas the minimal-admissibility projection (signs and positive definiteness only) does not. The same mechanism operates on the F1b
```
and l.97 (continuation):
```latex
truth: the reverse-gain constraint is active at 83\% of the tuned protocol's checkpoints, and without the prior
```
```latex
truth: the reverse-gain bound is active at 83\% of the checkpoints of a tuned least-squares protocol, and without the prior-informed
```

**E6. l.101 — now that the protocol was named in E5, use the name.**
```latex
pre-registered budget extension we gave the strongest practical method, a tuned least-squares practitioner protocol,
```
```latex
pre-registered budget extension we gave this \emph{tuned protocol}, the best practical method we tested,
```

**E7. l.102 — "the water"; missing comma before independent clause; give the budgets.**
```latex
four times the water. Its mean regret stayed at 0.19 and no vehicle ended ready. A planner with clairvoyant access to
```
```latex
four times the water time (3600~s instead of 900~s). Its mean regret stayed at 0.19, and no vehicle ended ready. A planner with clairvoyant access to
```

**E8. l.103 — "ceiling on what experiment design could achieve" contradicts l.316 ("not a global optimum") (T1).**
```latex
the truth, which we use only as a ceiling on what experiment design could achieve, crosses the readiness threshold on
```
```latex
the truth, which we use only as a reference for what better experiments could achieve, crosses the readiness threshold on
```

**E9. l.104 — overlong sentence, "15 minutes" vs 900 s, "for consecutive checkpoints" imprecise (the rule is ≥2).**
```latex
13 of 20 fresh vehicles within 15 minutes, but on 12 of them regret later rises above $1.5\eps$ for consecutive
```
```latex
13 of 20 fresh vehicles within 900~s. On 12 of these 13, regret later exceeds $1.5\eps$ at two or more consecutive
```
and l.105:
```latex
checkpoints, and only one is still ready at the end.
```
```latex
checkpoints, and only one vehicle is still ready at 900~s.
```

**E10. l.84 — jargon ("gate truth") and the two senses of "gate" (T11); name the tier.**
```latex
identifier's class: a gate truth adds cross-flow drag, thruster--hull interaction, wall effects, fluid memory and tether
```
```latex
identifier's class: our main simulated truth (F1b) adds cross-flow drag, thruster--hull interaction, wall effects, fluid memory and tether
```

**E11. l.85 — name T3 at first mention.**
```latex
drag to a planar vehicle model, and a second truth replaces the hydrodynamics of an open-frame ROV with RANS-CFD force
```
```latex
drag to a planar vehicle model, and a second truth (T3) replaces the hydrodynamics of an open-frame ROV with RANS-CFD force
```

**E12. l.315–316 — "ceiling" vs "not a global optimum" (T1). (multi-line)**
```latex
The ceiling is not a method: it is an existence proof that better excitation could reach readiness sooner, and it is
not a global optimum. All arms share the estimator, the constraints of Sec.~\ref{sec:constraints} and the water-time
```
```latex
The clairvoyant planner is neither a usable method nor an upper bound: it is an existence proof that better excitation
can reach readiness sooner. All arms share the estimator, the constraints of Sec.~\ref{sec:constraints} and the water-time
```

**E13. l.212 — second meaning of "ceiling"; "beat" is informal.**
```latex
comparison. $\Mstar$ is a reference, not a ceiling: a physically constrained card can beat it on a task, which is why
```
```latex
comparison. $\Mstar$ is a reference, not a lower bound on cost: a physically constrained card can outperform it on a task, which is why
```

**E14. l.322 — the statistic is a ratio of RMSTs, not of TTRs.**
```latex
corresponding runs. The headroom statistic is the RMST ratio $\mathrm{TTR}(\text{tuned protocol})/\mathrm{TTR}(\text{arm})$
```
```latex
corresponding runs. The \emph{headroom} statistic is $\mathrm{RMST}(\text{tuned protocol})/\mathrm{RMST}(\text{arm})$, the ratio of restricted mean TTRs,
```
(Apply the same change to the Table IV caption, l.555: `RMST ratio TTR(tuned protocol)/TTR(arm)` → `RMST(tuned protocol)/RMST(arm)`.)

**E15. l.324 — name the rule where it is defined (T16); readers meet "hysteresis rule" first at l.516.**
```latex
the C2 kill threshold 1.1. A card that reaches $\eps$ \emph{loses readiness} if its regret later exceeds $1.5\eps$ at
```
```latex
the C2 kill threshold 1.1. Under the \emph{hysteresis rule}, a card that has reached $\eps$ \emph{loses readiness} if its regret later exceeds $1.5\eps$ at
```

**E16. l.326 — internal experiment IDs in running text (T10).**
```latex
labelled confirmatory (Q2-F1B, C2B, C4-STOP, C4B, STRUCT-SEL, the budget extension and the constraint ablation),
```
```latex
labeled confirmatory (the design comparisons of Sec.~\ref{sec:design}, the stopping rules of Sec.~\ref{sec:pool}, structure selection, the budget extension and the constraint ablation),
```

**E17. l.539 — "the first two lower confidence bounds" is an ambiguous referent; state the result directly.**
```latex
point estimates pass the pre-registered threshold of 1.3, although the first two lower confidence bounds do not. The
```
```latex
point estimates exceed the pre-registered threshold of 1.3; the lower confidence bound does so only on vehicles 500--519. The
```

**E18. l.540 — one CI is attached to two thresholds; say what happens at 0.3. (verify the $\eps=0.3$ value against REV-LOCAL before applying)**
```latex
headroom is threshold- and constraint-dependent: at $\eps=0.2$ and $0.3$ on vehicles 0--19 it vanishes (1.09 [0.75,
```
```latex
headroom depends on the threshold and on the constraints: on vehicles 0--19 it vanishes at $\eps=0.2$ (1.09 [0.75,
```
and l.541:
```latex
1.77]), and with raw or minimally projected cards it shrinks to 1.10 [1.00, 1.23].
```
```latex
1.77]) and at $\eps=0.3$ (\pending{value}), and with raw or minimally projected cards it shrinks to 1.10 [1.00, 1.23].
```

**E19. l.544 — "meeting its kill rule" reads as "passing"; × inside a ratio-with-CI (number formatting).**
```latex
Neither adaptive design captures it (Table~\ref{tab:design}). C2 with its bias term is 0.97$\times$ [0.87, 1.07] as fast
```
```latex
Neither adaptive design captures it (Table~\ref{tab:design}). C2 with its bias term has a headroom ratio of 0.97 [0.87, 1.07]
```
and l.545:
```latex
as the tuned protocol, meeting its pre-registered kill rule, and the bias term causes heavy-tailed failures (final
```
```latex
relative to the tuned protocol, which triggers its pre-registered kill rule ($<1.1$), and the bias term causes heavy-tailed failures (final
```

**E20. l.549–550 — vague referent "the drift above"; the causal link is asserted, not shown. (multi-line)**
```latex
protocol's (1.19 vs 0.19). Both designs choose experiments by what they reduce in parameter uncertainty or in regret
predicted under the identifier's own class, the quantity that the drift above shows to be misleading.
```
```latex
protocol's (1.19 vs 0.19). Both designs choose experiments by the reduction they predict in parameter uncertainty or in
regret under the identifier's own class, a quantity that under model-form error need not track true regret
(Secs.~\ref{sec:plausible} and~\ref{sec:fragile}).
```

**E21. l.688 — "every tier we tested" overclaims (the ablation covers F1b and T3, not T4); "controllability" (T2).**
```latex
than with admissibility alone, because the constraints, not the data, decided controllability in every tier we tested.
```
```latex
than with admissibility alone, because on both simulated truths the constraints, not the amount of data, decided whether the controller worked.
```

**E22. l.690 — as written, the advice is not actionable: regret is unobservable in the pool (Sec. 7.2).**
```latex
card seen so far, rather than the latest. Report the regret plateau rather than extending a protocol that has stopped
```
```latex
card seen so far, rather than the latest. When validated cost stops improving, stop the protocol rather than extending it; more of the same water did not help
```
and l.691:
```latex
improving. The open problem is absolute certification: deciding in the pool that a card is ready requires either a
```
```latex
in our tests. The open problem is absolute certification: deciding in the pool that a card is ready requires either a
```
(If the authors mean "report the plateau in papers", say so explicitly instead.)

### Medium impact (wordiness, structure, referents, number formatting)

**E23. l.197 — "primitives" before definition; "not as a research question" is informal.**
```latex
treated as a constraint (bounded primitives with braking margins), not as a research question. Data arrive
```
```latex
enforced by construction (spatially bounded maneuvers with braking margins, Sec.~\ref{sec:protocol}) rather than studied. Data arrive
```

**E24. l.200 — broken parallelism ("a structure, combinations, and exports a controller can load").**
```latex
uncertainty, and exports a controller can load (nominal model, linearizations, allocation, uncertainty sets).
```
```latex
uncertainty, and exports that a controller can load directly (nominal model, linearizations, allocation matrix, uncertainty sets).
```

**E25. l.218 — name the admission rule where it is defined (T11).**
```latex
must be at most $\eps/3$.
```
```latex
must be at most $\eps/3$. We call this admission rule the \emph{task gate}.
```

**E26. l.268 — "arm" before definition (T23).**
```latex
Before a controller is synthesized, every design arm projects its card onto \emph{prior-informed} physical bounds:
```
```latex
Before a controller is synthesized, every experiment-design method (\emph{arm}, Sec.~\ref{sec:protocol}) projects its card onto \emph{prior-informed} physical constraints:
```

**E27. l.269 — mixed fraction/percent formatting within one list; undefined "prior card" (T13).**
```latex
per-thruster reverse thrust gain at least 0.2 of the prior card's, diagonal added mass at least half the rigid-body
```
```latex
per-thruster reverse thrust gain at least 20\% of that of the prior card $\hat M_0$ (the card built from the physics prior alone), diagonal added mass at least 50\% of the rigid-body
```

**E28. l.260–261 — reasoning order inverted (the "because" clause arrives last). (multi-line)**
```latex
passive damping hold by parameterization. Equation error (EE) on qualified segments provides one of three starts, and
the start with the best noise-aware likelihood is kept, because single-start OE can reach a wrong local optimum. The
```
```latex
passive damping hold by parameterization. Because single-start OE can converge to a wrong local optimum, OE is started
from three initial estimates, one an equation-error (EE) fit on qualified segments, and the start with the best
noise-aware likelihood is kept. The
```

**E29. l.222 — repeats l.83 almost verbatim; cut.**
```latex
No headline number comes from a truth inside the identifier's class. \emph{F1} is a planar Fossen-class truth that the
```
```latex
\emph{F1} is a planar Fossen-class truth that the
```

**E30. l.300 — "0.0329 against 0.033" compares two precisions; "the eight" is shorthand.**
```latex
eight marginally, floor 0.0329 against $\eps/3=0.033$). For the catamaran and the torpedo the physics prior is already
```
```latex
figure-eight only marginally, with floor 0.0329 against $\eps/3\approx0.0333$). For the catamaran and the torpedo the physics prior is already
```

**E31. l.303 — second meaning of "floor" (T6); make the consequence for MPC explicit.**
```latex
and 142\% (eight) more costly than MPC on the true dynamics, a model-form floor no amount of data removes. The design,
```
```latex
and 142\% (figure-eight) more costly than MPC on the true dynamics, a model-form cost gap that no amount of data removes. The design,
```

**E32. l.336–337 — "(ROV 0.33/0.46)": which metrics? Readers will map them to Table I's three-number format and fail.**
```latex
better (ROV 0.33/0.46), so the gain comes from the estimator rather than from velocity sensing; estimating delay and lag
```
```latex
better (ROV: \pending{metric names} 0.33 and 0.46), so the gain comes from the estimator rather than from velocity sensing; estimating delay and lag
```

**E33. l.360 — "it" has no antecedent (the subject of the previous sentence is "Qualification", but readers parse "the estimator").**
```latex
Qualification matters more than the estimator on realistic logs. On 80 synthetic logs it detects time offsets in 28/28
```
```latex
On realistic logs, qualification matters more than the choice of estimator. On 80 synthetic logs, it detects time offsets in 28/28
```

**E34. l.363 — "false-alarm rates of at most 0.01" (mix of rate and fraction); "bag" (T21); "but" implies contrast where the 5% is the desired outcome.**
```latex
87--95\% of closed-loop segments at false-alarm rates of at most 0.01 and flags 96\% of D2's stabilized bag but 5\% of
```
```latex
87--95\% of closed-loop segments at a false-alarm rate of at most 1\%; on real data it flags 96\% of D2's stabilized recording and only 5\% of
```
and l.364:
```latex
its manual bags. Autopilot-only mission logs remain uninformative under every method (5-s NRMSE 0.97--1.43), so for
```
```latex
its manually driven recordings. Autopilot-only mission logs remain uninformative under every method (5-s NRMSE 0.97--1.43), so for
```

**E35. l.373–374 — "a finding that ... and tells a team" is a long appended relative clause with a colloquial verb. (multi-line)**
```latex
the bench T200 curve ($k=0.48\pm0.08$ for D2 and $0.59\pm0.10$ for D1), a finding that plausibly explains part of the
up-to-$2\times$ spread among published BlueROV2 parameter sets and tells a team what to anchor. After qualification,
```
```latex
the bench T200 curve ($k=0.48\pm0.08$ for D2 and $0.59\pm0.10$ for D1). This plausibly explains part of the
up-to-$2\times$ spread among published BlueROV2 parameter sets, and it identifies thrust as the quantity a team should
anchor. After qualification,
```

**E36. l.388 — "order-3" is undefined jargon.**
```latex
The one-degree-of-freedom order-3 bound is certified in exact arithmetic on all 99 test cells (certified-to-numeric
```
```latex
The one-degree-of-freedom bound at relaxation order 3 is certified in exact arithmetic on all 99 test cells (certified-to-numeric
```

**E37. l.392 — "AUC 0.977/0.998": slash pairs are ambiguous; state targets.**
```latex
speed), and the fitted $\Pi$ rule reaches AUC 0.977/0.998 with balanced accuracy 0.93; in an underactuated catamaran
```
```latex
speed), and the fitted log-linear rule on the $\Pi$ groups reaches AUC 0.977 and 0.998 for the same two targets, with balanced accuracy 0.93; in an underactuated catamaran
```

**E38. l.405 — "within $-4.5\%$" (a signed number after "within" is incoherent).**
```latex
within $-4.5\%$ of experiment and at $6^\circ$ drift the side force and yaw moment are within $-10.7\%$ and $+3.2\%$, with
```
```latex
$4.5\%$ below experiment and, at $6^\circ$ drift, side force and yaw moment deviate by $-10.7\%$ and $+3.2\%$, with
```
(and on l.404 change `on the fine mesh, drag is` → `on the fine mesh, drag is`; no change needed, the sentence now reads "drag is 4.5% below experiment".)

**E39. l.417–418 — "on the rest", spelled-out number, statistic unstated.**
```latex
too low, and the LQR controller synthesized from this card diverges in closed loop on 10 of 20 vehicles; on the rest the
```
```latex
too low, and the LQR controller synthesized from this card diverges in closed loop on 10 of 20 vehicles; on the other 10 the
```
and l.418:
```latex
step-task floor is 7.50 [2.13, 12.87], seventy-five times the readiness threshold (Fig.~\ref{fig:bestfit},
```
```latex
mean step-task floor is 7.50 [2.13, 12.87], 75 times the readiness threshold (Fig.~\ref{fig:bestfit},
```

**E40. l.422 — "Physics, not sign, is what matters" is a slogan whose content is in the next clause.**
```latex
removes divergence and gives a floor of $-0.23$, better than the oracle reference. Physics, not sign, is what matters:
```
```latex
removes divergence and gives a floor of $-0.23$, i.e.\ better than $\Mstar$. Sign constraints alone do not suffice:
```

**E41. l.466 — "the gate truth" (T11); "where it had been hidden" (by what, when?).**
```latex
The same mechanism runs through the gate truth, where it had been hidden by the constraints. An ablation on F1b
```
```latex
The same mechanism operates on F1b, where the prior-informed constraints had masked it. A constraint ablation on F1b
```

**E42. l.469 — "at 80\% the raw estimate" (80% of what?).**
```latex
checkpoints (on 3.2 of 4 thrusters on average), and at 80\% the raw estimate is negative. Without the prior-informed
```
```latex
checkpoints (on average on 3.2 of the 4 thrusters), and at 80\% of checkpoints the unconstrained estimate is negative. Without the prior-informed
```

**E43. l.471–472 — "238 and 447": which arm is which.**
```latex
diverge (regret at the evaluation cap of $10^3$), and with minimal admissibility their median final regret is 238 and
```
```latex
diverge (regret at the evaluation cap of $10^3$), and with the minimal-admissibility projection their median final regret is 238 (tuned protocol) and
```
and l.472:
```latex
447. Every design result below is therefore a result about least squares \emph{with prior-informed constraints}; the
```
```latex
447 (C2). Every design result below is therefore a result about least squares \emph{with prior-informed constraints}; the
```

**E44. l.492 — "the protocol sits at 0.46" (informal; which statistic).**
```latex
ended ready at any budget. On 20 fresh T3 vehicles the protocol sits at 0.46 at all three budgets. The identifier class
```
```latex
ended ready at any budget. On 20 fresh T3 vehicles, the tuned protocol's mean final regret is 0.46 at all three budgets. The identifier class
```
(Editor's consistency flag: 0.46 is also the 900-s T3 regret on vehicles 400–419 at l.588. Please confirm that the two sets really give the same value.)

**E45. l.516 — "three earlier seed sets" (T3: seeds; "earlier" is ambiguous).**
```latex
those 13, and was still ready on only one vehicle at 900~s (Fig.~\ref{fig:fragile}). Pooled over three earlier seed sets
```
```latex
those 13, and was still ready on only one vehicle at 900~s (Fig.~\ref{fig:fragile}). Pooled over the three vehicle sets of the earlier design experiments
```

**E46. l.522–523 — "a moment" (imprecise); "as much as" is an unsupported comparison.**
```latex
tested this interpretation directly. Readiness is therefore a property of a moment in the data stream, and knowing when
```
```latex
tested this interpretation directly. Readiness is therefore a property of a point in the data stream, so deciding when
```
and l.523:
```latex
to stop matters as much as how to excite.
```
```latex
to stop matters alongside deciding how to excite.
```

**E47. l.585 — a "transfer" is not "met"; a criterion is.**
```latex
The pre-registered transfer of the design results to T3 is formally not met, because under the minimal admissibility
```
```latex
The pre-registered criterion for transferring the design results to T3 was formally not met: under the minimal-admissibility
```

**E48. l.590 — Kendall $\tau_b$ collides with the task index $\tau$ (§4).**
```latex
regret agrees with F1b (Kendall $\tau_b$ 0.80--1.00). Headroom on T3 is 1.41$\times$ [1.14, 1.88] at $\eps=0.2$ but only
```
```latex
regret agrees with F1b (Kendall's $\tau_b=0.80$--$1.00$). Headroom on T3 is 1.41 [1.14, 1.88] at $\eps=0.2$ but only
```
and l.591:
```latex
1.14$\times$ [1.00, 1.33] at $\eps=0.1$, where censoring dominates, and on the fresh T3 vehicles of the budget extension
```
```latex
1.14 [1.00, 1.33] at $\eps=0.1$, where censoring dominates, and on the fresh T3 vehicles of the budget extension
```

**E49. l.598 — C4 introduced by code only; "sufficient" is a fifth readiness word (T19).**
```latex
The stopping rule C4 declares a card sufficient when $S_t=W_t+B_t\le\eps$, where $W_t$ is the worst-case regret over an
```
```latex
The uncertainty-based stopping rule C4 declares a card ready when $S_t=W_t+B_t\le\eps$, where $W_t$ is the worst-case regret over an
```

**E50. l.633 — colon leading into a theorem environment; "both arms" unspecified.**
```latex
either arm, and a model-free trend rule alone stopped falsely in 3 of 3 and 20 of 20 runs. The reason is structural:
```
```latex
either arm (tuned protocol and C2), and a model-free trend rule alone stopped falsely in 3 of 3 and 20 of 20 runs, respectively. The reason is structural.
```

**E51. l.644 — Spearman values without symbol or arm.**
```latex
Validated cost does rank cards (Spearman 0.61 and 0.41 with true regret), and keeping the best-validated card instead of
```
```latex
Validated cost does rank cards (Spearman's $\rho$ with true regret 0.61 for the tuned protocol and 0.41 for C2), and keeping the best-validated card instead of
```

**E52. l.656–657 — mixed precision inside one statement (1.297 [1.07, 1.57]; −0.157 [−0.279, −0.059]).**
```latex
(Fig.~\ref{fig:rank}). Control-validated selection lowered mean deployed regret from 1.297 [1.07, 1.57] to
```
```latex
(Fig.~\ref{fig:rank}). Control-validated selection lowered mean deployed regret from 1.30 [1.07, 1.57] to
```
and l.657:
```latex
1.140 [0.98, 1.34], a paired difference of $-0.157$ [$-0.279$, $-0.059$] (better on 8 vehicles, worse on none, tied on
```
```latex
1.14 [0.98, 1.34], a paired difference of $-0.16$ [$-0.28$, $-0.06$] (better on 8 vehicles, worse on none, tied on
```

**E53. l.658–660 — 60-word sentence with three findings; split. "oracle-best" (T14).**
```latex
12). It picked the oracle-best class on 15 of 20 vehicles against 10 for prediction, which chose the linear-quadratic
```
```latex
12). It picked the regret-optimal class on 15 of 20 vehicles, against 10 for prediction, which chose the linear-quadratic
```
and l.659:
```latex
class on 19 of 20, using 52.2~s of validation water per vehicle against about 894~s of protocol data; validating both
```
```latex
class on 19 of 20. Validation used 52~s of water time per vehicle, against about 894~s of protocol data; validating both
```

**E54. l.663 — "The verdict is partial in one respect that matters:" (throat-clearing); "the oracle included" (T14).**
```latex
selector reliably rediscovered the CFD terms. The verdict is partial in one respect that matters: no selector, the
```
```latex
selector reliably rediscovered the CFD terms. One limitation matters: no selector, not even one that knows true regret,
```
and l.664:
```latex
oracle included, reached a control-ready class on any vehicle, because the protocol's data excited the $uv$ coupling too
```
```latex
reached a control-ready class on any vehicle, because the protocol's data excited the $uv$ coupling too
```

### Lower impact (wordiness, style)

**E55. l.61 — "they" for a singular "team".**
```latex
dynamics model its controller can rely on. Usually they must obtain it in a pool only a few vehicle lengths across,
```
```latex
dynamics model its controller can rely on. The model must usually be obtained in a pool only a few vehicle lengths across,
```

**E56. l.68.**
```latex
The yardstick usually applied to such models does not measure what the team needs. Identification methods for marine
```
```latex
The usual yardstick for such models does not measure what the team needs. Identification methods for marine
```

**E57. l.109 — "1.3–1.9× sooner" (times sooner is ill-formed; it is a ratio of restricted mean TTRs); "ceiling" (T1).**
```latex
is room for better experiments: at $\eps=0.1$ the clairvoyant ceiling becomes ready 1.3--1.9$\times$ sooner than the
```
```latex
is room for better experiments: at $\eps=0.1$ the clairvoyant planner's restricted mean time to readiness is 1.3--1.9 times shorter than the
```

**E58. l.113–114 — "reasons about" anthropomorphizes; tighten. (multi-line)**
```latex
uncertainty either stopped falsely or never stopped. Each of these criteria reasons about the identifier's own model,
and under model-form error it answers a question about that model rather than about the vehicle.
```
```latex
uncertainty either stopped falsely or never stopped. Each of these criteria is computed from the identifier's own model
and, under model-form error, answers a question about that model rather than about the vehicle.
```

**E59. l.122.**
```latex
Our contributions are four.
```
```latex
We make four contributions.
```

**E60. l.130–131 — contribution 2 is a 60-word item with a "which" clause attached to the wrong noun (the card does not trace masses). (multi-line)**
```latex
  without DVL that fits only identifiable parameter ratios and exports a model card a controller can load, which on
  real BlueROV2 logs traces naive masses 1.6--2.9$\times$ too large to installed thrust of about half the bench curve;
```
```latex
  without DVL that fits only identifiable parameter ratios and exports a model card a controller can load (on real
  BlueROV2 logs it traces naive masses 1.6--2.9$\times$ too large to installed thrust of about half the bench curve);
```

**E61. l.246.**
```latex
The card writes the planar dynamics as $\dot\nu=C(\phi)\,\psi(\nu,a,V)$, with a regressor $\psi$ of velocity,
```
```latex
The card represents the planar dynamics as $\dot\nu=C(\phi)\,\psi(\nu,a,V)$, with a regressor $\psi$ of velocity,
```

**E62. l.415 — "The result is not a vehicle." is striking but loose; keep the punch, make it precise.**
```latex
can represent, absorbing the missing lift into $Y_{ur}$, $Y_v$ and the actuator model. The result is not a vehicle.
```
```latex
can represent, absorbing the missing lift into $Y_{ur}$, $Y_v$ and the actuator model. The result describes no physical vehicle.
```

**E63. l.486.**
```latex
Data clearly help early: the tuned protocol's mean regret falls from 2.53 at 300~s to 0.20 at 900~s. Whether they keep
```
```latex
Data help early: the tuned protocol's mean regret falls from 2.53 at 300~s to 0.20 at 900~s. Whether they keep
```

**E64. l.687.**
```latex
For practice this suggests three changes to how a pool is used. Constrain fits with prior physical knowledge rather
```
```latex
In practice, the results suggest three changes to how pool time is used. Constrain fits with prior physical knowledge rather
```

**E65. l.716–717 — "exactly that" / "richer than" (the truths are *outside*, not necessarily richer).**
```latex
A team characterizing a marine robot wants a model its controller can rely on. Measuring exactly that, on truths
```
```latex
A team characterizing a marine robot wants a model its controller can rely on. Measuring that directly, on simulated truths
```
and l.717:
```latex
richer than the identifier's model class, we found that the best fit can describe a vehicle that cannot exist, that
```
```latex
outside the identifier's model class, we found that the best fit can describe a vehicle that cannot exist, that
```

**E66. Spelling (T24), apply globally:** `summarise`→`summarize`, `optimise`→`optimize`, `optimised`→`optimized`,
`maximising`→`maximizing`, `Modelling`→`Modeling`, `artefact`→`artifact`, `centred`→`centered`,
`realisations`→`realizations`, `manoeuvres`→`maneuvers`, `favoured`→`favored`, `labelled`→`labeled`.

---

## 3. Paragraph-level changes (split / merge / move / cut), ranked

1. **Move the CFD-truth construction (l.403–412) out of the results into Sec. 3.3** (or a new subsection 3.4,
   "CFD-anchored truth"), keeping `\label{sec:cfd}` with it. Reason: T3 is defined in Sec. 3.3 with a forward reference
   into Sec. 6.1, and Sec. 6.1 then opens with a methods paragraph (mesh, GCI, SUBOFF validation) before its finding.
   Sec. 6.1 should start with "Fitted to unlimited noise-free T3 data, ..." (l.414). The REMUS and catamaran held-out
   anchors (l.407–409) are a separate finding about hand-built cards; keep them with the validation in Sec. 3, or cut
   them to one sentence.
2. **Replace the arms sentence in Sec. 5.1 (l.308–314) with a table or itemized list.** It is one 120-word sentence
   with seven semicolon-separated arms, two of which carry inline definitions with emphasis. A table "Arm | decision
   criterion | uses truth? | decision time charged" would also give the codes C2/C2b a home and resolve T10. Put C4/C4b
   (stopping rules) in the same table or a second block, so Table III no longer uses C4b before it is defined.
3. **Trim intro paragraphs 4–7 (l.89–120).** They restate the abstract nearly number for number (10 of 20, 0.6%,
   0.19, 52 s, 0.16) and then Sec. 6–7 states the numbers a third time. Keep the mechanism and one number per finding in
   the intro; the contributions list can then point to sections. This also removes the "tuned protocol before
   definition" problem (E5–E6) at its source. Suggested target: about 40% shorter.
4. **Split the post-Proposition paragraph (l.643–648)** at "Validated cost does rank cards". The first part supports
   the Proposition (bound 0.84 vs reference costs 1.7–4.2); the second is a separate, partially met pre-registered
   result (keep the best-validated card) and deserves its own paragraph, or a move to Sec. 7.3, where it fits the
   "relative decisions" theme.
5. **Cut the duplicate reproduction sentence at l.473–474** ("The prior variant reproduces the original runs to within
   1% relative difference."). It is repeated verbatim in Appendix A (l.730–731) and interrupts the paragraph's
   conclusion ("the constraints are part of the method").
6. **Merge the two-sentence paragraph l.461–463** ("Constraints suffice where the task tolerates...") into the
   paragraph that introduces Table II (end of l.419–424, or as the closing sentences of l.427–429). On its own it reads
   as an afterthought, and it is the only text that interprets Table II's three right-hand columns.
7. **Split Limitations (l.701–713) into three paragraphs:** (a) scope of truths and vehicles (one type, one arena, LQR,
   own constructions, Stonefish non-transfer, CFD error); (b) method dependencies (prior-informed constraints, CFD-chosen
   terms, clairvoyant headroom and its CIs, interval under-coverage, certificate limited to decoupled modes); (c) data and
   untested baselines (two-lab BlueROV2 only, manual pathway not run end to end, untested remedies, no pool trial). The
   current single 190-word paragraph is hard to scan, which matters because quick readers check it first.
8. **Remove the duplicated pending slot for R1c.** It appears at l.501 and l.665; keep it in Sec. 7.3 (structure
   selection), where the test belongs, and end Sec. 6.2 with a pointer ("tested in Sec. 7.3").
9. **Move the R4 pending slot (l.698)** from the generalization paragraph of the Discussion to Sec. 5 (results on
   the instruments, after Table I). Its subject is the estimator's effect on TTR, not generalization.
10. **Move the task-gate rule (l.215–218) to Sec. 5.1** or keep it in Sec. 3.2 but name it (E25). Its outcome is
    reported in Sec. 5.1 (l.298–304), and the floor definition it contains is needed for Table II; if moved, keep a
    one-line definition of "floor" in Sec. 3.2.
11. **Cut the duplicated scope statements.** "No headline number comes from a truth inside the identifier's class"
    appears at l.83 and l.222 (E29). The design, drift and stopping scope (one family, one pool, LQR) appears at l.145,
    l.303–304 and l.701. Keep l.145 (brief) and l.701; at l.303–304 shorten to "We therefore study design, drift and
    stopping on the ROV under LQR."
12. **Related work, ¶3 (l.179–183):** the second sentence ("We show a case ...") restates the abstract's claim. Make it
    one clause appended to the first sentence, or cut it.

---

## 4. Equation and notation issues (ranked)

1. **The Proposition is imprecise in three ways (l.635–641).**
   (a) It writes readiness as $\hat J(\hat M)\le(1+\eps)J^\star_v$, which identifies the *validated in-pool* cost with
   the true evaluation cost $J_\tau(K(\hat M);f_v)$ and drops the task sum, weights and clipping of Eq. (1). It needs an
   explicit assumption: a single task (or per-task statement), and $\hat J(\hat M)=J_\tau(K(\hat M);f_v)$, i.e. a
   noise-free validation of the same task.
   (b) **With several tasks the reference does not cancel.** $R$ in Eq. (1) is $\sum_\tau w_\tau(J_\tau/J^\star_\tau-1)^+$.
   Comparing $\sum_\tau w_\tau\hat J_\tau$ between two cards is *not* equivalent to comparing their regrets unless the
   comparison holds task by task (dominance) or costs are normalized per task. This matters because STRUCT-SEL also
   validated "both tasks" (l.659–660). State the proposition per task and add "for a multi-task regret, the comparison
   is reference-free when one card dominates on every task".
   (c) The certification clause describes only *soundness*. In the paper's own example (bound 0.84 < reference costs
   1.7–4.2) the fixed threshold is sound but can never pass, because a ready card has $\hat J\approx J^\star_v\gg\bar J$.
   That is a failure of power, which the clause does not capture. Suggested precise version:

   > **Proposition 1.** Fix a vehicle $v$ and a task, and suppose in-pool validation returns the true closed-loop cost,
   > $\hat J(\hat M)=J(K(\hat M);f_v)$. Let $J^\star_v=J(K(\Mstar_v);f_v)>0$ and $r(\hat M)=\hat J(\hat M)/J^\star_v-1$
   > (signed regret). (i) The test $\hat J(\hat M)\le\bar J$ implies $r(\hat M)\le\eps$ for every card if and only if
   > $\bar J\le(1+\eps)J^\star_v$, and it can accept a card only if $\bar J\ge(1+r_{\min,v})J^\star_v$, where
   > $r_{\min,v}$ is the lowest signed regret attainable. A fixed $\bar J$ is therefore sound and non-vacuous only on
   > vehicles with $J^\star_v\in[\bar J/(1+\eps),\,\bar J/(1+r_{\min,v})]$, and $J^\star_v$ cannot be measured in the
   > pool because $\Mstar_v$ requires unlimited noise-free data. (ii) For two cards,
   > $\hat J(\hat M_1)\le\hat J(\hat M_2)\iff r(\hat M_1)\le r(\hat M_2)$, independently of $J^\star_v$; with clipped
   > regret, $\Leftarrow$ fails only when both cards outperform $\Mstar_v$.

   Also: label it a *Remark* or give the one-line proof; avoid the colon lead-in (E50); and with noisy validation, part
   (ii) becomes a statement in probability. Say so, since the observed Spearman correlations are only 0.41–0.61.
2. **$\tau$ is used for three things:** task index (Eq. 1, l.203), generalized thrust/force (Sec. 4.3: $G_r\tau$,
   $\dot\tau=(c-\tau)/t_a$, and the polynomial in $(\nu,|\nu|,\tau)$) and Kendall's $\tau_b$ (l.590). Keep $\tau$ for
   force (the Fossen convention), index tasks by $j$ (or $q$), and write "Kendall's $\tau_b$" in words.
3. **$M$ is both the mass matrix ($\phi=M^{-1}[\Theta|\text{gains}]$, l.248; $k/M$, $D/M$) and the model card
   ($\hat M$, $\Mstar$).** Use $\mathbf M$ (or $M_{\mathrm{RB}}+M_A$) for inertia and $\hat{\mathcal M}$, $\mathcal M^\star$
   for cards, or keep $\hat M$ for cards and write inertia as $\mathbf M$.
4. **Regressor notation changes between Sec. 4.1 and 4.3.** Sec. 4.1: $\dot\nu=C(\phi)\psi(\nu,a,V)$ with coefficients
   $\phi$. Sec. 4.3: $\dot\nu=\Theta_r\varphi(\nu)+G_r\tau+w$ with $\varphi$ (varphi) as the *regressor*, then
   $F_T=\int\psi^\top\Sigma_a^{-1}\psi\,dt$ uses $\psi$ again. $\phi$ and $\varphi$ are the same letter in two fonts with
   different meanings. Use $\psi$ for the regressor in both sections, and state the relation between
   $(\Theta_r,G_r)$ and $\phi$ ("the 1-DOF restriction of $\phi$").
5. **Undefined or half-defined symbols:** $\Sigma_a$ (l.279; acceleration-noise covariance?), $\Sigma$ in
   $\tfrac12\mathrm{tr}(H_R\Sigma)$ (l.312; parameter covariance), $c$ and $t_a$ (l.286; command and actuator time
   constant), $\ell_D$, $u_c$, $U_{\mathrm{term}}$ (l.290; drag length, crossover speed, terminal speed: give formulas),
   $\Pi_3$, $\Pi_4$ (no formulas), $C(\cdot)$ (l.246), $\Theta$ and "gains" (l.248), $H_R$ ("regret Hessian of the
   deployed recipe", l.310: Hessian of $R$ w.r.t. $\phi$, evaluated where?), $k$ (thrust gain, first used l.249 without
   definition), $M_u$ (l.362, l.375: surge inertia including added mass?), "pseudo-true parameters" (l.603: define as
   the KL/LS-optimal parameters within the class), $\delta_s$ and $X_A$ (l.196; never used again, so either use them or
   drop the symbols).
6. **Missing $\Pi_2$.** The groups are $\Pi_1$, $\kappa$, $\Pi_3$, $\Pi_4$. Either rename $\kappa\to\Pi_2$ or renumber.
   Fix the figure's $\Pi$ (T20).
7. **The Liouville constraint (Sec. 4.3) is underspecified.** State that $g$ ranges over polynomial test functions of
   $x$ (if $g$ depends on $t$ a $\partial_t g$ term is needed), that $\mu$ is the *normalized* occupation measure (which
   is why the factor $T$ appears), and that $f$ is the controlled vector field $f(x,u)$ with $u$ a measure variable.
   The equation has no label; add `\label{eq:liouville}` if it is cited.
8. **$B$ (thruster allocation, l.194) vs $B_t$ (ensemble shift, l.598).** Rename the latter $\Delta_t$ or $b_t$.
9. **$T$ (horizon) vs T3/T4 (truth tiers)**: minor; use $t_f$ or $H$ for the horizon if convenient.
10. **Eq. (1):** add "$[x]^+=\max(x,0)$" and state $\sum_\tau w_\tau=1$. The prose (l.212–213) says clipping is per
    task. The notation already shows that, so keep the sentence about why, not where.
11. **Units missing:** $Y_{uv}\approx-32$ (l.410, l.420, "CFD $-32\pm11$") needs units (kg/m in the usual Fossen
    convention); "frozen bound 0.84" and "reference costs 1.7–4.2" need "(dimensionless LQR cost)" or units; the T3
    perturbation "30% per vehicle" (l.411) vs "about 30% in model form" error (l.704) are two different 30%s and should
    be distinguished.
12. **Statistic labels:** CIs appear as `[a, b]` without saying, at first use in the text, that they are 95% paired
    vehicle-bootstrap CIs on the *mean*. Say so once (Sec. 5.2 does for the headroom ratio only). The floor
    "7.50 [2.13, 12.87]" is a mean over 10 vehicles; say "mean (95% CI)". Write "Spearman's $\rho$" consistently
    (l.393, l.605, l.644, l.661).

---

## 5. Text–figure consistency (found while auditing terminology)

- **fig_rank** panel (a) says "Spearman = 1 on 12/20 seeds"; the text (l.661) says "ranked ... exactly as true regret
  did on 11 of 20 vehicles". One is wrong; the `% ev:` comment at l.666 already asks for verification.
- **fig_plateau** caption says "top"/"bottom" and "median and interquartile band", but the figure has panels (a)/(b)
  and the text quotes means (0.187, 0.185). Align the statistic, or say in the caption that the text quotes means.
- **fig_fragile** caption describes two curves (solid/dashed), but the figure has three panels; panel (b) shows the
  tuned protocol at $\eps=0.2$ (37 of 60 runs), while the text discusses the protocol at $\eps=0.1$ (5 of 8). The
  caption should describe all three panels and state each panel's $\eps$.
- **fig_ttr.pdf** exists and shows the three headroom panels (with "R1a" and "D-opt" in labels), but `main.tex`
  never includes it; Fig. 9 points to a placeholder `fig_headroom.pdf`. Decide which one is used.
- All data figures say "seeds", "protocol (LS)", "ceiling". Relabel per T1, T3 and T9.
- **fig_method** uses $\Pi$ for the projection (T20).
- fig_reallogs labels recordings "D2 bag 10-30"; the text gives 8–13% surge improvement while the figure shows
  −8.5% / −12.9%. Either write "8.5–12.9%" or round the figure the same way.

---

## 6. Top 10 overall (do these first)

1. T1/E8/E12/E13/E57: rename "ceiling" → clairvoyant planner; it is not a bound, and it is beaten on F1b.
2. §4.1: make the Proposition precise (single task, validated = true cost, soundness vs power; the multi-task
   reference does *not* cancel).
3. T2/E1/E21: stop using "controllability" / "can be controlled" for "the synthesized controller works".
4. T5: define identifier / base / augmented / rich class and say which class $\Mstar$ belongs to on each truth.
5. T3/T4: vehicles = parameter realizations; one word in text and figures.
6. §3.1: move CFD construction to Sec. 3; §3.2: arms table (resolves C2/C2b/C4/C4b jargon and use-before-definition).
7. E5/E6/E9/T9/T16: tuned protocol, hysteresis rule, checkpoint, arm, primitive all used before definition.
8. §4.2–4.4: τ / M / φ–φ–ψ symbol collisions, and undefined Σ_a, Σ, ℓ_D, u_c, U_term, H_R evaluation point.
9. §3.3: trim the intro's third restatement of the numbers.
10. Number formatting: one CI convention, no × inside ratio-CI pairs, matched precision (E14, E19, E39, E48, E52),
    seconds not minutes, US spelling (E66).
