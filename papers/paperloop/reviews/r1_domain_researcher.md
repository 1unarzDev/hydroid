# R1 — Domain researcher (marine sysID / identification for control), co-editor review

Draft reviewed: `papers/paperloop/main.tex` (v1, 2 Dec 2026). Sources checked: `BRIEF.md`, `docs/experiments/*/REPORT.md`
(P3-T3, T4-DATA, CFD-LEAN, C1-SPARSE, MVE-Q3, EST-CORE, EST-OE, EST-QUAL, CORE-CARD, STRUCT-SEL, Q1-F1B, Q2-F1B,
Q2-BUILD, F1B, C4-STOP, C4B, MVE-Q1, MVE-Q1b), `REV-WAVES/analysis_plan_rev.json`, `REV-LOCAL/stored_results.json`,
and, where the paper describes code behaviour, `hydroid/design/model.py::sanitize` and `hydroid/control.py`
(`lqr_gain`, `allocate`). I did not read `proposals/` or `reviews/`.

Bottom line as an associate editor: the study is more sophisticated than the draft lets on. The draft states results
cleanly but almost never says *why a choice was made* or *what the classical theory predicts*. An expert reader will
recognise the mechanism (least squares converging to a pseudo-true parameter under undermodelling; variance-only
experiment design failing when bias dominates) and will want the paper to name it, write it down and say how this
study goes beyond it. Doing that turns "we observed X" into "classical theory predicts X only in this form, and we
measured where it decides control". Section A (accuracy) lists three things to fix before anything else, because an
expert will check them.

Writing suggestions are in Sections A–F. Study-design suggestions are only in Section G.

---------------------------------------------------------------------------------------------------------------------

## A. Three accuracy items an expert will catch (fix first)

### A1. The prior-informed added-mass bound is misdescribed (Sec. IV-B)
`design/model.py::sanitize` enforces `M[i,i] >= 0.5 * mrb[i,i]`. Its docstring reads "added mass >= -0.5 M_RB". So the
bound is on the **total** diagonal inertia (rigid body plus added mass): it allows added mass down to −0.5 M_RB. It
does **not** require added mass ≥ 0.5 M_RB. The text says the opposite. The difference matters. A surge added mass
of half the rigid-body mass is close to published BlueROV2 values, so the text as written implies a tight,
truth-revealing bound. The real bound is loose. The real bound also helps the paper, because it shows that weak
priors are enough.

BEFORE: "per-thruster reverse thrust gain at least 0.2 of the prior card's, diagonal added mass at least half the
rigid-body mass, and diagonal damping at least 10\% of the prior's."

AFTER: "Each per-thruster reverse thrust gain is at least 0.2 of the prior card's. Each diagonal inertia $M_{ii}$
(rigid body plus added mass) is at least half the rigid-body value, which allows added mass down to $-0.5M_{RB,ii}$.
Each diagonal damping coefficient keeps the prior's sign and at least 10\% of its magnitude. These bounds are loose:
they exclude only parameter values that no vehicle of this type can have, and they were fixed in the design code
before any reported design run."

(Check the last clause. `sanitize` dates from commit 87b1fff, 1 Dec, which is before Q2-F1B, the T3 audit and
REV-WAVES. Also report how often the box excludes the **true** parameters of the truth draws. I expect never. If so,
say "the bounds never exclude a true parameter value on any truth draw". That sentence answers the obvious objection
that the priors leak the truth.)

### A2. "The LQR controller diverges on 10 of 20 vehicles": say what diverging means
`control.allocate` inverts the thrust map as `c = sign(f) * sqrt(|f| / k)`, with `k = kr` whenever reverse force is
requested. If `kr < 0`, the square root is of a negative number and the command is NaN. `q1_analyze` then scores the
episode as non-finite (+inf). P3-T3 REOPEN shows that the 10 diverging vehicles are exactly the 10 with a negative
reverse gain. The likely reading is therefore that **the recipe cannot invert the model's thrust map**, not that the
loop goes unstable. Both readings say the card is unusable for control. But "diverges in closed loop" asserts a
dynamic instability, and an expert who reads the code would call that wording inaccurate. A second pathway exists:
`lqr_gain` sets the input weight by Bryson's rule from the model's thrust capacity,
$R=\mathrm{diag}\big((0.3\,|B|k_r)^{-2}\big)$, so an implausible $k_r$ also corrupts the LQR weights. Verify which
pathway fires, then use the precise wording.

BEFORE (Sec. VI-A): "and the LQR controller synthesized from this card diverges in closed loop on 10 of 20 vehicles;
on the rest the step-task floor is 7.50 [2.13, 12.87]"

AFTER: "On 10 of 20 vehicles the card cannot be used by the controller at all: a negative reverse gain makes the
thrust map non-invertible. The allocation asks for a reverse command for which the model predicts forward force, and
the episode is scored as failed. On the other 10 vehicles every gain is positive, yet the step-task floor is still
7.50 [2.13, 12.87], seventy-five times the readiness threshold. Clipping the negative gains to small positive values
(minimal admissibility) removes the failures but raises the 20-vehicle floor to 29.6."

This version is **stronger** than the current one. It shows the problem is not only the sign: sign-admissible base
fits are 75× off. Apply the same change to the abstract ("the resulting controller diverges on 10 of 20 vehicles" →
"the resulting card is unusable by the controller on 10 of 20 vehicles and 75× from ready on the rest"). If the
non-finite costs are in fact dynamic divergence, keep "diverges" and add one clause saying so.

### A3. Real-log claim about the published parameter spread
"plausibly explains part of the up-to-$2\times$ spread among published BlueROV2 parameter sets" has no source in
T4-DATA or EST-QUAL. T4-DATA says the opposite in caution ("not evidence that published sets are wrong") and notes
that D2's physics model reuses von Benzon, so the two "sets" are not independent. Also, D1's mass anchor
(17.5 ± 2.9 kg) is **assumed**, while D2's is published. Readers need to know which.

BEFORE: "a finding that plausibly explains part of the up-to-$2\times$ spread among published BlueROV2 parameter sets
and tells a team what to anchor."

AFTER: "The same factor appears in two laboratories and two configurations (a standard six-thruster vehicle and a
Heavy). It is a property of the command-only thrust pathway, not of either dataset. Any coefficient identified from
commanded thrust and a bench curve is scaled by it. It also tells a team what to anchor: one bollard pull or one
tether-tension measurement fixes the scale for every coefficient. (D2's anchor uses the published mass; D1's is an
assumed mass of 17.5 ± 2.9 kg.)"

Also, in "OE improves cross-bag 5-s surge prediction on D2 by 8–13\%", the 8% case has NRMSE 1.56 vs 1.70 (EST-OE §5).
That is worse than predicting the mean, because it extrapolates beyond the training bag's speed and voltage
envelope. An expert will spot this in the figure. Add: "(in the 11_06→10_30 direction both methods extrapolate beyond
the training envelope, NRMSE > 1)".

---------------------------------------------------------------------------------------------------------------------

## B. Methodological decisions that need a one-to-three-sentence justification

Each item below is a decision an expert will question. Most need two sentences. The equations they refer to are in
Section D.

### B1. Why output error with multiple shooting (Sec. IV-A)
The draft says what OE does but not why. Three reasons should be stated. (i) Equation error needs accelerations from
twice-differentiated pose, which puts noise in the regressors and gives errors-in-variables bias. (ii) Single-shooting
OE over minute-long logs has many local optima, and simulating a lightly damped, latent-velocity model in open loop
for that long diverges. (iii) Multiple shooting keeps each simulated arc short, so the latent velocity at each node is
estimated as a decision variable. This is what replaces the DVL.

AFTER (insert before "The default estimator is ..."):
"Equation error regresses accelerations obtained by differentiating pose twice. The regressors are then noisy and the
estimate is biased (errors in variables~\cite{soderstrom2007}). Simulation (output) error avoids differentiation, but
a single simulation over a minute-long log of a lightly damped vehicle whose velocity is not measured is badly
conditioned and multimodal. Multiple shooting~\cite{ribeiro2020} breaks the log into short arcs, treats each arc's
initial velocity as an unknown, and couples the arcs through continuity. The velocity a DVL would measure thus
becomes a set of estimated node states. The arc length (1~s) is short enough that open-loop integration error stays
below the pose noise, and long enough for delay and lag (tens to hundreds of milliseconds) to be identifiable."
(Check the arc-length rationale against EST-OE and adjust the numbers. Also state whether continuity is a hard
equality or a penalty; see Eq. D2.)

Also add the result that makes this choice persuasive. Equation error **given ground-truth velocity** is no better
than equation error from pose (ROV 0.33/0.46). This is already in the text but buried. Promote it: "A DVL would not
have rescued equation error: given true velocity, its parameter error is unchanged (0.33 vs 0.35). The gain comes from
avoiding errors-in-variables and from estimating delay and lag, which account for about half of it."

### B2. Why the scale-free φ (Sec. IV-A)
The argument is right but stated too quickly. Write the symmetry (Eq. D1). Say that it is exact in the planar model
because there is no restoring force. Say what breaks it: any force reference (bollard pull, tether tension, known
$W-B$ in heave or roll). Make "Controllers need exactly these ratios" precise. LQR and MPC acting on commands depend
on the model only through $M^{-1}D$, $M^{-1}C$ and $M^{-1}Bk$, so the controller is invariant along the null
direction. The anchor matters only for force-level outputs: absolute coefficients, thrust margins in newtons, and
transfer to another vehicle.

AFTER (replace "Without a force reference, ... Controllers need exactly these ratios."):
"With thrust known only as a command, the planar Fossen model $M\dot\nu+C(\nu)\nu+D(\nu)\nu=B\,\mathrm{diag}(k)\,
g(a)$ is invariant under $(M,C,D,k)\mapsto c\,(M,C,D,k)$ for every $c>0$ (Eq.~\eqref{eq:scale}). No measurement
of motion can resolve $c$. The sensitivity Jacobian has an exact null direction, and a naive fit that fixes $k$ at
its bench value moves every mass and damping coefficient by the same factor. The core therefore estimates
$\phi=M^{-1}[\Theta\,|\,k]$, which is identifiable, and introduces absolute scale only through explicit anchors: a
bench or bollard gain, or a weighed mass with an added-mass prior, propagated by Monte Carlo. Model-based controllers
acting on commands depend on the model only through $\phi$, so their gains are invariant along the null direction.
The anchor matters only for force-level quantities. In six degrees of freedom a known $W-B$ breaks the symmetry; in
the planar problem nothing does."

### B3. Why RMST of time to readiness (Sec. V-B)
The draft never says why RMST is used rather than a median or hazard ratio. Give the definition (Eq. D6) and the
reason. With 80–95% of runs censored at 900 s (Q2-F1B), the median TTR is undefined for most arms. A hazard ratio
needs proportional hazards, which crossing survival curves (ceiling fast early, protocol late) violate. RMST is
well defined under any censoring and is in seconds. Also say what a ratio of 1.43 means in water: the protocol's
expected time to readiness, capped at the budget, is 43% longer. Cite Royston & Parmar (2013) (add to bib).

AFTER (Statistics paragraph, first sentence):
"Time to readiness is censored at the budget in most runs (80–95\% at $\eps=0.1$ for the practical arms), so medians
are undefined, and survival curves cross, which rules out hazard ratios. We therefore summarise each arm by the
restricted mean survival time $\mathrm{RMST}(B)=\mathbb E[\min(\mathrm{TTR},B)]=\int_0^B S(t)\,dt$, where $S(t)$ is
the fraction of vehicles not yet ready at water time $t$~\cite{royston2013rmst}. We report the ratio of the tuned
protocol's RMST to the arm's. A ratio of 1.43 means the protocol needs 43\% more expected water, capped at
$B=900$~s, to reach readiness."

### B4. TTR is first passage. Say what that implies, because Sec. VI-C undercuts it
This is the most important framing gap. TTR is the **first** time regret falls below ε, so it assumes an oracle that
stops at exactly that moment. Sec. VI-C then shows the ceiling loses readiness on 12 of 13 crossings. An expert will
ask whether the 1.87× headroom is real if 12/13 of the crossings it counts do not last. The honest and more
interesting statement is that design headroom and stopping cannot be separated. The ceiling's advantage is real only
together with a stopping rule that can see the crossing. That links Secs. VI-D and VII into one argument and should be
said explicitly.

AFTER (add to Sec. III-B after the TTR definition):
"TTR is a first-passage time: it credits an arm with readiness at the first checkpoint where $R\le\eps$, as if a
stopping oracle froze the card there. It therefore measures what experiment design makes reachable, not what a team
would deploy. Sec.~\ref{sec:fragile} shows how far apart the two are, and Sec.~\ref{sec:pool} asks whether any
in-pool rule can stand in for the oracle."

AFTER (end of Sec. VI-D, first paragraph):
"Because TTR is first passage, this headroom is reachable only by a stopping rule that recognises the crossing.
Twelve of the ceiling's thirteen crossings on vehicles 500--519 are later lost (Sec.~\ref{sec:fragile}). Better
excitation and knowing when to stop are therefore one problem, not two."

### B5. Why an oracle-data reference rather than the true-dynamics controller (Sec. III-B)
Experts will ask why regret is not measured against a controller synthesized on the true dynamics. The reasons are in
the reports but not in the paper. (i) The true vehicle (fluid memory states, strip drag, wall images) is not in the
recipe's model class, so "LQR on the truth" is undefined without another approximation. (ii) Against a true-dynamics
MPC, the gap is dominated by the model-form floor of the rich class itself: ROV +0.80 step and +1.42 eight (Q1-F1B).
Every model would then be "not ready", and the experiment-design question would be lost. (iii) $M^\star$ answers the
question a team can act on: what would unlimited data in a rich class give this recipe? Also state what $M^\star$ is
mathematically: the least-squares pseudo-true parameter of the rich class under a stated envelope sampling measure
(Eq. D3, using `fit_oracle`, 20 000 truth samples). It is prediction-optimal and therefore not control-optimal. That
is exactly why signed regret can be negative, and why the per-task clipping and signed reporting exist.

AFTER (replace "$\Mstar$ is a reference, not a ceiling: ..."):
"We measure regret against $\Mstar_v$ rather than against a controller built on the true dynamics, for two reasons.
The true vehicles carry states and effects (fluid memory, wall images, strip drag) that the recipes cannot represent,
so such a controller would need its own approximation. And the rich class's own model-form gap (MPC on $\Mstar$ is
80\% and 142\% costlier than MPC on the truth for the ROV step and eight) would make every card unready and hide the
data question. $\Mstar_v$ is the least-squares pseudo-true parameter of the rich class under a fixed envelope sampling
measure (Eq.~\eqref{eq:pseudotrue}). It is the model unlimited data would produce, not the model that is best for
control. A physically constrained card can therefore beat it on a task, which is why the clipping $[\cdot]^+$ is
applied per task and why we report signed regret wherever a floor is compared."

Also state the task weights. MVE-Q1 proposes $w_\tau = 1/|\mathcal T|$ after relative normalisation. Write
"$w_\tau=1/|\mathcal T_{\rm in}|$" explicitly.

### B6. Why these prior-informed bounds, and why a clamp
After fixing A1, add one sentence per bound on where the number comes from, and one sentence on the operator. The
current operator is an element-wise clamp on physical parameters, applied to the fitted card **without refitting**
the remaining parameters (Eq. D4). An expert will ask why the fit is not constrained instead, as Wensing et al. do
with LMIs. Answer in the text: the clamp is the cheapest operator that is identical across arms and needs no change
to the estimator, and a constrained refit is left as an untested improvement (see G2). Suggested text:

"The operator is an element-wise clamp of the physical parameters recovered from the card, applied after estimation
and before synthesis, identically in every arm (Eq.~\eqref{eq:clamp}). The bounds are deliberately loose. Reverse
thrust of a symmetric-blade thruster such as the T200 is a substantial fraction of forward thrust, so 0.2 of the
prior's reverse gain excludes only sign errors and near-zero gains. A total inertia below half the rigid-body mass
would require large negative added mass. A damping term at under 10\% of its prior is effectively absent. We did not
tune the bounds. A constrained refit (rather than a clamp) would be the principled alternative and is not tested
here."
(Check the T200 reverse/forward ratio against the bench xlsx in D2 and cite the value.)

### B7. The certificate's construction (Sec. IV-C). Name the scalarisation, the direction and what is exact
Four details are missing. (i) **Which scalar** is bounded? "The supremum of information" is not defined for a matrix.
MVE-Q3/C1-SPARSE report a relative standard deviation per parameter, which is a $c$-optimal criterion. Write it as the
SDP in Eq. D8. (ii) **Direction**: the SDP gives an upper bound on information, hence a **lower bound on achievable
variance**. Its value is as a certified **infeasibility** test ("no admissible experiment of length $T$ in this pool
reaches relative SD below $r$"). This is why "no false-infeasible calls" is the right metric and should be stated as
a property, not just observed. (iii) **What is exact**: weak duality holds for any dual-feasible point. Rounding to
rationals with PSD blocks written as $QQ^\top$ makes feasibility exactly checkable. This is the Peyrl–Parrilo
construction; cite it (add `peyrl2008`). (iv) **What is assumed**: equation-error information with noise $\Sigma_a$
on measured $(\nu,\dot\nu)$, the lifting $s=|u|$ with $s^2=u^2$, $s\ge0$, so that $|u|$ becomes polynomial, and
support sets that contain every admissible trajectory.

AFTER (replace "turns the supremum of information over all admissible finite-horizon trajectories into a moment-SOS
hierarchy whose value is an upper bound ... so it is a certificate rather than a numerical estimate."):
"For a parameter direction $c$ we lower-bound the best achievable variance $c^\top F_T^{-1}c$ over every admissible
trajectory of length $T$ in the arena. The information $F_T$ is linear in the occupation measure. With Schur
complements the problem becomes a moment program (Eq.~\eqref{eq:cert}), and its Lasserre relaxation of order $d$
gives a bound valid for every $d$. Because it is a lower bound on variance, the certificate is one-sided: it proves
that a pool \emph{cannot} identify a coefficient to a given precision, never that it can. To make the bound exact
rather than numerical, we round the dual solution to rationals, write each positive-semidefinite block as $QQ^\top$
with rational $Q$, re-solve the equality multipliers by linear programming, and evaluate the dual objective in exact
arithmetic~\cite{peyrl2008}. Weak duality then holds without floating-point tolerance."

Then give the $\Pi$ groups a physical reading (see E5).

### B8. The C2 criterion and the expansion point of $H_R$
State that $H_R$ is the Gauss–Newton Hessian of closed-loop cost **at the prior mean** and that C2 is variance-only
unless the bias term is on (Eq. D5). Add one sentence that pre-empts the obvious critique and is itself a finding:
the quadratic $\tfrac12\delta^\top H_R\delta$ assumes regret is minimised at the in-class pseudo-true parameter, but
the constrained cards that beat $\Mstar$ show it is not. This is a second, mechanistic reason C2 cannot see the
headroom. (C4-STOP's Spearman ≤ 0.5 and its 20–150× overstatement are the empirical evidence.)

---------------------------------------------------------------------------------------------------------------------

## C. Under-communicated innovations and findings (with replacement text)

### C1. The mechanism has a name and a formula. Use them
"least squares absorbs missing hydrodynamics into parameters no vehicle has" is the omitted-variable bias of the
pseudo-true parameter (Eq. D3b). This one formula explains three findings the paper presents separately:
(a) **implausible parameters**: the part of the missing regressor that is collinear with base regressors is absorbed
into their coefficients, including the reverse gains;
(b) **why prediction barely notices**: the prediction-loss increase equals only the part of the missing regressor
that the base class *cannot* absorb (Eq. D3c), which is small when $uv$ has little energy in pool data (STRUCT-SEL:
"protocol data barely excite $u\cdot v$");
(c) **why readiness drifts**: the pseudo-true parameter depends on the data's empirical distribution $\mu_t$, so as an
experiment accumulates data of different kinds, $\theta^\circ(\mu_t)$ and its regret move non-monotonically.
This is a real gain in explanatory power. The current text says of drift "we have not tested this interpretation
directly". With Eq. D3, the paper can state a precise prediction (and G1 gives the test).

AFTER (new paragraph at the start of Sec. VI-A, before the CFD paragraph, or in Sec. III):
"Under model-form error, least squares does not converge to the vehicle. It converges to the pseudo-true parameter
$\theta^\circ(\mu)$, the best predictor in the class under the distribution $\mu$ of the data~\cite{ljung1999}
(Eq.~\eqref{eq:pseudotrue}). If the class omits a regressor $\psi_m$ with coefficient $\theta_m$, the fit shifts every
retained coefficient by the projection of $\psi_m\theta_m$ onto the retained regressors (Eq.~\eqref{eq:ovb}). The
fit's prediction loss, however, rises only by the energy of the part that cannot be projected. A term can thus be
nearly invisible to prediction, because it is almost collinear with retained terms or rarely excited, and at the
same time move retained parameters far from any physical vehicle. Because $\theta^\circ$ depends on $\mu$, it also
moves as an experiment changes the mix of data it has collected. The rest of this section measures what these
classical facts do to a controller."

### C2. Why $Y_{uv}$ matters to LQR specifically
`lqr_gain` linearises at the task's nominal speed ($u_0=0.3U$ for the step, $U$ for the eight). The sway entry of $A$
is therefore $(Y_v+Y_{uv}u_0)/M_{vv}$. The CFD anchors give $Y_v\approx-32$ and $Y_{uv}\approx-32$ (CFD-LEAN). At the
eight's nominal speed the lift term changes the local sway damping by a factor $1+u_0Y_{uv}/Y_v$, comparable to the
linear term itself. This is the clearest possible illustration of "matters for control, not for prediction": the
controller sees the model only through its Jacobian at a moving trim, while the data are dominated by low-$|uv|$
samples. It also explains why the eight (higher $u_0$) and MPC (which uses the full model along the trajectory) are
the tasks where constraints alone do not suffice (Table II). Suggested text (Sec. VI-A, after "For the ROV, CFD
reveals a strong $uv$ sway-lift term"):

"Its magnitude matches the linear sway damping ($Y_{uv}\approx Y_v\approx-32$ in CFD units). An LQR linearised about a
forward speed $u_0$ sees sway damping $Y_v+Y_{uv}u_0$, which at the figure-eight's nominal speed differs from $Y_v$ by
a factor of $1+u_0Y_{uv}/Y_v$. Standard BlueROV2 models have diagonal damping and omit this term~\cite{vonbenzon2022}."
(Fill in the value of $U$ for the ROV; check units. Note the anchor scaling for the BlueROV2 frame vs the study's ROV.)

### C3. Minimal admissibility vs prior-informed bounds is a sharp, citable finding. Make it a sentence a reader can quote
The fact that Wensing-style physical consistency (necessary conditions for a real body) does not restore control
(floor 29.6) while loose vehicle-type priors do (−0.225) is the most quotable result for the physically-consistent
estimation community. Currently it sits mid-paragraph. Proposed Sec. VI-A closing sentence:

"Physical consistency, meaning parameters some body could have, is necessary but far from sufficient: clipping the
base fit to it leaves the floor at 29.6. What restores control is plausibility for this kind of vehicle, a box a few
times wider than the prior's uncertainty that no admissible-but-wrong fit can satisfy."
(Replace "a few times wider" with a measured statement once A1's check is done.)

### C4. Constrained cards beat the oracle-data reference
A signed floor of −0.225 means a constrained, misspecified, finitely-fitted class produces a **better controller than
the unlimited-data rich model**. This is objective mismatch in its purest form, and an identification-for-control
reader will find it the most striking number in the paper. Currently it is a parenthesis ("better than the oracle
reference"). Promote it:

"The constrained base card is not just usable: its controller outperforms the one built from the oracle-data model
by 23\% (signed floor $-0.225$). The model fitted to unlimited data is the best predictor in the rich class, not the
best model for this controller. A cruder model whose errors fall where the controller does not look can serve the
controller better. In identification for control this possibility is well known~\cite{gevers2005}, and here it
appears in a physically parameterised marine model."

### C5. The CFD validation is better than "validated", and its scope should be explicit
Two things are under-sold and one is over-generalised.
Under-sold: (i) the fine-mesh side force at 6° drift is −10.7% against a published OpenFOAM study's −5 to −35% on the
same case, and grid convergence is quantified (GCI). Say "comparable to or better than the published OpenFOAM
reference". (ii) The CFD exposes structural gaps in **every** hand-built card it checked, not only the ROV: REMUS
$N_{r|r|}$ 12× too large, catamaran sway force 5.8–6.4× too small at speed because of missing hull lift. This is
evidence that the base-class omission is typical of hand-built marine cards, not a quirk of one vehicle. That makes
the T3 finding generalise in the way the paper wants.
Over-generalised: the rotating-arm (MRF) cases were **not** validated on SUBOFF, and $N_{ur}$ and the yaw-rate anchors
come from them. $Y_{uv}$ comes from drift cases, which are the validated case type. Say so. It strengthens the
headline term and is honest about the second one. The BlueROV2-frame anchors carry about 30% model-form uncertainty,
and some cases did not finish (sway 0.25 m/s, spin 1.0 rad/s, fine surge). Also, the T3 draws clamp diagonal damping
to ≤ 0 on 17/20 vehicles because some anchors straddle zero. One sentence disclosing that is enough.

AFTER (Sec. VI-A, after the SUBOFF numbers):
"This is within the scatter of a published OpenFOAM study of the same case~\cite{zheku2023}. The drift cases that
determine $Y_{uv}$ are the case type validated on SUBOFF. Rotating-arm cases ($N_{ur}$, yaw-rate terms) were not
validated and carry the 30\% model-form uncertainty we assign to the open-frame anchors. Applied to hand-built cards
of three vehicles, the same anchors reveal a structural gap in each: the REMUS card's $N_{r|r|}$ is about $12\times$
the CFD value, the catamaran card lacks hull lift and under-predicts sway force at speed by $5.8$--$6.4\times$, and
the ROV card lacks the $uv$ lift term. Omitting cross-flow lift appears to be the norm for hand-built marine cards,
not the exception."

### C6. The real-log installed-thrust finding deserves its own framing
This is the result practitioners will remember. Recast the subsection opening: the scale ambiguity is a structural
fact (B2), the naive fit's inflated masses are its signature, and the anchor resolves it. Add the error-propagation
statement so the ±0.08 is interpretable:
$k = (k/M_u)\cdot(m + X_{\dot u}^{\rm prior})$. So $\sigma_k/k$ combines the ratio's uncertainty (2.5% for D2) with the
anchor's (≈17%). The anchor dominates. Practical message: "weigh the vehicle and look up added mass, or pull on a
bollard; either fixes every coefficient." Also note that D1 contains a tether-tension sensor. That is a force
reference which could anchor scale independently (see G4); say so in one clause as an outlook.

Also foreground the qualification result on D1: tether-limited runs agree with unlimited runs **only after**
qualification ($M_u/k$ 31.6 ± 1.3 vs 29.5 ± 1.7, and negative before, per EST-QUAL). This shows that qualification
changes conclusions on real data, not just error bars.

### C7. Pre-registration design: describe the three-way reading rule, not just "pre-registered"
"Pre-registered" is now common and readers discount it. What is unusual here is the **falsifiable three-outcome
reading rule** (REV-WAVES: "data_quantity_supported" if ≥ 70% ready; "model_form_supported" if ≤ 30%, mean > 0.10 and
plateau; otherwise "mixed, soften the thesis"). It also includes **kill rules that fired** (C2, C2b) and a
**pre-registered transfer that failed** (P3), all reported. Say this in one sentence in Sec. V-B, because it turns the
plateau result from an observation into a test that could have failed:

"Each confirmatory analysis fixed in advance not only its statistic but also the reading of each outcome. For the
budget extension, $\ge$70\% of vehicles ready at 3600~s would have been read as data-limited, $\le$30\% together with
a plateau as model-form-limited, and anything else as mixed, which would have required weaker claims. Plans were
committed with a SHA-256 hash before the runs. Two kill rules (C2, C2b) and one transfer criterion (P3) failed, and
are reported as findings."

### C8. Headroom is in time, and large early
Q2-F1B: at 300 s the ceiling's regret is 0.33 against the protocol's 2.53, a factor of 7.7. By 900 s both are about
0.2. This is the most intuitive picture of the headroom (better excitation front-loads information), and it is
currently absent from Sec. VI-D. Add: "The advantage is concentrated early: at 300~s the ceiling's mean regret is
0.33 against the protocol's 2.53, and by 900~s they are similar (0.24 vs 0.20)."

### C9. Prediction-based selection prefers flexibility
Prediction picked the most flexible class (linear-quadratic cross terms) on 19 of 20 vehicles. This is the textbook
symptom of a fit criterion rewarding parameters that absorb model-form error. Say it: "Prediction chose the most
flexible class on 19 of 20 vehicles, which is the expected behaviour of a fit criterion when extra parameters can
absorb model-form error; control validation chose it on 13 and picked the oracle-best class on 15."

---------------------------------------------------------------------------------------------------------------------

## D. Equations to add (LaTeX ready; check notation against the paper)

**D1. Scale symmetry (Sec. IV-A).**
```latex
\begin{equation}
M\dot\nu + C(\nu)\nu + D(\nu)\nu = B\,\mathrm{diag}(k)\,g(a)
\;\Longleftrightarrow\;
\dot\nu = \underbrace{M^{-1}[\,-C(\nu)-D(\nu)\;\big|\;B\,\mathrm{diag}(k)\,]}_{\phi}\,\psi(\nu,a),
\qquad (M,C,D,k)\mapsto c\,(M,C,D,k)\ \text{leaves}\ \phi\ \text{unchanged}\ \forall c>0.
\label{eq:scale}
\end{equation}
```
Follow it with: "Anchors fix $c$: $k=\phi_k\,M_u^{\rm anchor}$ with $M_u^{\rm anchor}=m+X_{\dot u}^{\rm prior}$."

**D2. Multiple-shooting output-error objective (Sec. IV-A).** Write what the code does. Below is the generic form;
adjust the continuity term (hard or soft) and the disturbance model:
```latex
\begin{equation}
\min_{\phi,\,\ell,\,t_a,\,\{x_s\},\,\{w_j\}}\;
\sum_{s}\sum_{t_k\in[t_s,t_{s+1})}\big\|y_k-h\big(x(t_k;\,x_s,\phi,\ell,t_a,w)\big)\big\|^2_{R^{-1}}
+\sum_{s}\big\|x_{s+1}-x(t_{s+1}^-;\,x_s,\cdot)\big\|^2_{Q_c^{-1}}
+\sum_j\big\|w_{j+1}-\alpha w_j\big\|^2_{Q_w^{-1}},
\label{eq:oe}
\end{equation}
```
where $x_s$ are the node states (pose and the **unmeasured velocity**) at 1-s arc starts, $w_j$ AR(1) disturbance
knots every 0.25 s, $\ell$ the input delay and $t_a$ the actuator lag, with $M\succ0$ and $D$ passive by
parameterisation. One sentence: "the node velocities are what replaces the DVL".

**D3. Pseudo-true parameter, omitted-variable bias, and the prediction-loss gap (Sec. III or VI-A).**
```latex
\begin{equation}
\theta^\circ(\mu)=\arg\min_{\theta\in\Theta}\;\mathbb E_{(x,a)\sim\mu}\big\|f_v(x,a)-\Psi(x,a)\theta\big\|^2_{W}
=\big(\mathbb E_\mu[\Psi^\top W\Psi]\big)^{-1}\mathbb E_\mu[\Psi^\top W f_v],
\label{eq:pseudotrue}
\end{equation}
% If the truth is f_v = Psi theta_b + psi_m theta_m (missing regressor psi_m):
\begin{equation}
\theta^\circ_b(\mu)=\theta_b+\underbrace{\big(\mathbb E_\mu[\Psi^\top W\Psi]\big)^{-1}\mathbb E_\mu[\Psi^\top W\psi_m]}_{\Gamma(\mu)}\theta_m,
\qquad
\Delta L_{\rm pred}(\mu)=\theta_m^\top\,\mathbb E_\mu\big[(P^\perp_\mu\psi_m)^\top W(P^\perp_\mu\psi_m)\big]\,\theta_m ,
\label{eq:ovb}
\end{equation}
```
with $P^\perp_\mu$ the projection onto the complement of the span of $\Psi$ in $L^2(\mu)$. Text: "$\Gamma(\mu)\theta_m$
is what the fit absorbs into retained parameters, including the reverse gains; $\Delta L_{\rm pred}$ is all that
prediction sees; and both depend on the data distribution $\mu$, which an experiment changes as it runs." Also note
that $\Mstar_v=\theta^\circ_{\rm rich}(\mu_{\rm env})$ for the envelope sampler used by `fit_oracle`, and the
identifier-class floor is $R(\theta^\circ_{\rm base}(\mu_{\rm env}))$. The finite-data estimate after $t$ seconds
satisfies $\hat\theta_t\to\theta^\circ(\mu_t)$, with $\mu_t$ the empirical measure of the experiment so far.
(Cite Ljung 1999 Ch. 8 / Ljung 1978; add to bib.)

**D4. Prior-informed clamp (Sec. IV-B), matching `sanitize`.**
```latex
\begin{equation}
\Pi_{\rm prior}(\hat\theta):\quad
k_{r,i}\leftarrow\max(k_{r,i},\,0.2\,\bar k_{r,i}),\quad
M_{jj}\leftarrow\max(M_{jj},\,0.5\,M_{RB,jj}),\quad
D_{jb}\leftarrow\min(D_{jb},\,0.1\,\bar D_{jb})\ \ (\bar D_{jb}<0),
\label{eq:clamp}
\end{equation}
```
for thrusters $i$, DOFs $j$ and diagonal damping bases $b\in\{\cdot,\ \cdot|\cdot|\}$, with bars denoting the prior
card. All other parameters are unchanged, with no refit. Minimal admissibility is
$k_{r,i}\leftarrow\max(k_{r,i},10^{-3}\bar k_{r,i})$ with $M$ eigen-floored only if not positive definite. Write
both, so that the 29.6 vs −0.225 contrast is between two operators the reader can see.

**D5. Control-relevant expansion and C2 (Sec. V-A).**
```latex
\begin{equation}
R(\phi)\approx\tfrac12(\phi-\phi^\circ)^\top H_R(\phi-\phi^\circ),\qquad
H_R=\sum_\tau\frac{w_\tau}{J_\tau^\star}\,\mathcal J_\tau^\top\mathcal J_\tau\Big|_{\phi=\bar\phi_0},
\label{eq:hr}
\end{equation}
\begin{equation}
p_{t+1}=\arg\max_{p\in\mathcal P_{\rm safe}}\frac{\tfrac12\mathrm{tr}\big(H_R\Sigma_t\big)-\tfrac12\mathrm{tr}\big(H_R(\Sigma_t^{-1}+F_p(\hat\phi_t))^{-1}\big)+\lambda\,\Delta b_p}{T_p},
\label{eq:c2}
\end{equation}
```
where $\mathcal J_\tau$ is the Jacobian of the closed-loop stage residuals with respect to $\phi$ at the prior mean
$\bar\phi_0$, $F_p$ the predicted information of primitive $p$, $T_p$ its charged water time, and $\Delta b_p$ the
optional structure-ensemble bias reduction ($\lambda=0$ for unbiased C2). One sentence: "Eq.~\eqref{eq:c2} reduces
variance about the class's own pseudo-true parameter; by Eq.~\eqref{eq:ovb} it has no access to $\Gamma(\mu)\theta_m$."
For C2b, add: $p_{t+1:t+h}=\arg\min\ \mathbb E_{\phi\sim\mathcal N(\hat\phi_t,\Sigma_t)}[\widehat{\mathrm{TTR}}]$ over
candidate sequences, with exact LQR regret per posterior sample.

**D6. RMST and the headroom ratio (Sec. V-B).**
```latex
\begin{equation}
\mathrm{TTR}_A=\min\{t_j:\,R(\hat M_{t_j})\le\eps\},\quad
\mathrm{RMST}_A(B)=\int_0^B S_A(t)\,dt=\mathbb E[\min(\mathrm{TTR}_A,B)],\quad
\rho_A=\frac{\mathrm{RMST}_{\rm tuned}(B)}{\mathrm{RMST}_A(B)},
\label{eq:rmst}
\end{equation}
```
with $t_j$ the primitive-completion checkpoints (all water time charged) and $S_A$ the Kaplan–Meier survival of
"not yet ready".

**D7. Loss-of-readiness rule (Sec. V-B).**
```latex
\begin{equation}
\text{lost}\iff\exists\,j>j_c:\ R(\hat M_{t_j})>1.5\eps\ \wedge\ R(\hat M_{t_{j+1}})>1.5\eps,
\qquad j_c=\min\{j:R(\hat M_{t_j})\le\eps\}.
\label{eq:hyst}
\end{equation}
```
Mention the band ($\eps$ to $1.5\eps$), that checkpoints are primitive completions (give the typical spacing in
seconds), and that a noise-floor variant ($>\max(1.5\eps,\eps+2\sigma)$, in REV-LOCAL) gives the same picture, if it
does. That pre-empts "drift is checkpoint noise".

**D8. Certificate program (Sec. IV-C).**
```latex
\begin{equation}
\underline v_d(c)=\min_{y,\,t}\ t\quad\text{s.t.}\quad
\begin{bmatrix}T\,F(y)&c\\ c^\top&t\end{bmatrix}\succeq0,\quad
L_y(g\,|\,\mu_T)-L_y(g\,|\,\mu_0)=T\,L_y(\nabla g\cdot f\,|\,\mu)\ \ \forall g\in\mathbb R[x]_{2d},\quad
M_d(y)\succeq0,\ M_{d-d_i}(h_i\,y)\succeq0,
\label{eq:cert}
\end{equation}
```
where $F(y)=\int\psi^\top\Sigma_a^{-1}\psi\,d\mu$ is linear in the moments $y$, the $h_i\ge0$ describe arena, velocity,
input and lag-state sets, and $\underline v_d(c)\le\inf_{\text{admissible}}c^\top F_T^{-1}c$ for every order $d$.
Replace with the actual scalarisation if it differs (e.g. per-parameter relative SD via $c=e_i/\theta_i$).

**D9. Sharpened Proposition 1 (Sec. VII-B).** The current proposition is correct but nearly tautological. Two
additions make it a result. (a) A **sound and complete** fixed threshold exists iff the reference cost varies by less
than $1+\eps$ across vehicles, and here it varies by $4.2/1.7\approx2.5$. (b) Relative comparisons are scale-free, and
their error depends only on validation noise.
```latex
\begin{proposition}\label{prop:relative}
Let $J^\star_v$ be unknown and range over $[J^\star_{\min},J^\star_{\max}]$ across vehicles. A fixed in-pool
threshold $\bar J$ is \emph{sound} (never accepts a card with $R>\eps$) only if $\bar J\le(1+\eps)J^\star_{\min}$, and
\emph{complete} for reference-quality cards (accepts every card with $J\le J^\star_v$) only if
$\bar J\ge J^\star_{\max}$. Both hold iff $J^\star_{\max}/J^\star_{\min}\le1+\eps$. For two cards on the same vehicle,
$R(\hat M_1)-R(\hat M_2)=\big(J(\hat M_1)-J(\hat M_2)\big)/J^\star_v$, so the sign of a validated difference is
independent of $J^\star_v$. With validation noise $\hat J=J+\eta$, $\eta\sim\mathcal N(0,\sigma^2)$, the ranking is
correct with probability $\Phi\big(|J_1-J_2|/(\sqrt2\sigma)\big)$, again independent of $J^\star_v$.
\end{proposition}
```
Follow it with: "In our runs $J^\star_{\max}/J^\star_{\min}=4.2/1.7\approx2.5\gg1.1$; no fixed threshold could have
been both safe and useful." (The proof is three lines; put it inline.)

**D10. C4 sufficiency statistic (Sec. VII-A).** Make $W_t$ explicit, because the closed form shows why sandwich
ellipsoids never stop:
$W_t=\max_{\phi\in\mathcal E_t}\tfrac12(\phi-\hat\phi_t)^\top H_R(\phi-\hat\phi_t)=\tfrac12 r_t^2\,
\lambda_{\max}\big(\Sigma_t^{1/2}H_R\Sigma_t^{1/2}\big)$, where $\mathcal E_t=\{\phi:(\phi-\hat\phi_t)^\top\Sigma_t^{-1}
(\phi-\hat\phi_t)\le r_t^2\}$ and $r_t$ is the anytime-valid radius. One unexcited direction with a large sandwich
variance and non-negligible $H_R$ weight dominates $\lambda_{\max}$.

**D11. Π groups (Sec. IV-C).** Define them: $\ell_D=M_u/X_{u|u|}$ (the distance over which quadratic drag removes a
fraction $1-e^{-1}$ of surge speed when coasting), $u_c=X_u/X_{u|u|}$ (the speed at which linear and quadratic drag
are equal), and $U_{\rm term}$ the terminal speed at full thrust. Then $\Pi_1=L/\ell_D$ says whether the pool is long
enough for the quadratic term to act, and $\kappa=u_c/U_{\rm term}$ whether the linear term is visible within the
reachable speed range. (Check against `theory.md` §2 definitions.)

---------------------------------------------------------------------------------------------------------------------

## E. Positioning: sharper related-work sentences; overreach and undersell

### E1. Proposed related-work rewrites (Sec. II)

Paragraph 1 ending. BEFORE: "These works evaluate parameter or prediction error, mostly against data generated in the
identifier's own class; we evaluate the controller."
AFTER: "Karras et al.\ make tank identification autonomous and safe, and Panetsos and Kyriakopoulos make it
information-efficient, maximising the conditioning of the regressor inside tank limits. Both score the result by
parameter convergence or prediction. Morgan et al.\ add physically consistent uncertainty. [Check: bib title is
'Uncertainty-aware adaptive dynamics for underwater vehicle-manipulator robots'; describe that work accurately.] Our
findings bear on all three. Information-efficient excitation is the class of criterion we show to be blind to
model-form bias (Sec.~\ref{sec:design}), and safe automation is necessary but does not decide readiness. We take the
autonomy and safety these works provide as given and ask what the resulting model does for a controller when the
vehicle is not in the model class."

Paragraph 2 (identification for control). Add the one distinction that matters most to this community.
"Least-costly and application-oriented experiment design~\cite{bombois2006,hjalmarsson2005,annergren2017} assumes that
the true system lies in the model set, so the only error to be reduced is variance, and its regret approximation
$\tfrac12\delta^\top H_R\delta$ is centred on the true parameter. Under undermodelling, the classical remedy is to
shape the bias rather than the variance: identify in closed loop with the controller in place, or prefilter, so that
the fit is accurate where the controller is sensitive~\cite{schrama1992,zang1995,gevers2005}. Our C2 is a faithful
variance-only design. Its failure is a measured instance, on a nonlinear marine vehicle, of the regime these
results exclude, and the closed-loop validation that works in Sec.~\ref{sec:select} is a selection-only form of the
bias-shaping remedy."
(Add `schrama1992` "Accurate identification for control: the necessity of an iterative scheme", IEEE TAC 1992 and
`zang1995` Zang, Bitmead & Gevers, "Iterative weighted least-squares identification and weighted LQG control
design", Automatica 1995. Verify both.)

Paragraph 2, objective mismatch. BEFORE: "...are the machine-learning names for the same gap."
AFTER: "Objective mismatch~\cite{lambert2020objective} shows that the likelihood of a learned dynamics model correlates
poorly with the reward of the policy built from it, and predict-then-optimise~\cite{elmachtoub2022spo} trains the
model on the downstream decision loss. Both treat the model as a black box. In a physically parameterised model the
mismatch takes a specific and diagnosable form: the fit absorbs missing physics into the remaining physical
parameters (Eq.~\eqref{eq:ovb}), and the absorption is visible as implausibility before any controller is built. That
is what makes a physical prior, rather than a decision-focused loss, an effective remedy here."

Paragraph 3, physical consistency. BEFORE: "...and physically consistent identification restricts parameters to
admissible values~\cite{wensing2018,morgan2026}. We show a case where ..."
AFTER: "Physically consistent identification~\cite{wensing2018} restricts rigid-body inertial parameters to those of
some physical body, using linear matrix inequalities in the fit. Hydrodynamic and actuator parameters have no such
complete characterisation. The natural analogue, positive-definite total inertia, dissipative damping and positive
thrust gains, is what we call minimal admissibility. We show it is necessary but far from sufficient: the admissible
projection of a misspecified fit is still 300 times from ready, while loose bounds drawn from a prior card of the
vehicle type restore control."
("300 times": 29.6/0.1. Use whatever ratio you prefer, but be consistent with the 75× used for the 7.5 floor.)

Also add one sentence on Brynjarsdóttir & O'Hagan. Their message, that without a discrepancy model parameters are
biased and their uncertainty is wrong, is exactly what C4's coverage failure shows (FIM coverage of the pseudo-true
parameter 0.44 on F1b trajectories). Say so where C4 is discussed.

### E2. Overreach (wording to tone down)
1. **Discussion: "the constraints, not the data, decided controllability in every tier we tested."** Table II
   contradicts this. For step/MPC the constrained base class stays at 3.43, and for eight under LQR and both MPC tasks
   the augmented class is better on 18–20 of 20 vehicles. AFTER: "Physical constraints decided controllability under
   LQR on the step task in both tiers. Where the controller looks at the model more closely (the figure-eight, and
   MPC) the missing structure itself has to be added."
2. **Abstract/intro: "physical plausibility, not fit, decides whether an identified model can be controlled".** As a
   general statement it outruns one ROV family under LQR. AFTER: "...for the open-frame ROV we study, physical
   plausibility rather than fit decided whether ..." One qualifier is enough; do not repeat caveats.
3. **"In-pool validation cannot certify readiness"** is fine, but it is a property of *fixed absolute thresholds*.
   With D9 you can say exactly that, which is stronger and avoids the impression of a general impossibility theorem.
4. **Hero figure caption: "Three vehicle families characterized in an 18×12 m test pool".** The design, drift and
   stopping results are ROV-only, and the catamaran and torpedo were removed by the frozen task gate. The figure
   implies breadth the headline results lack. AFTER: "...The study's vehicle families (estimator and certificate
   results cover all three; design, drift and stopping results concern the ROV, the only family whose prior is not
   already near-ready)." That turns a weakness into a reasoned scope.
5. **"a model-form floor no amount of data removes" (Sec. V-A, ROV MPC 80%/142%)** compares MPC on $\Mstar$ with MPC on
   the true dynamics. That is the floor of the *rich class*, not the identifier's. Say "the rich model class's own
   floor".
6. **"Prediction does not notice any of this."** The adequacy test flags 8 of 20 vehicles. AFTER: "Prediction barely
   notices: ... flags the omission on 8 of 20 vehicles, below the power needed to rely on it."

### E3. Undersell (claims that can be stated more strongly, with evidence already in hand)
1. Abstract and intro never mention that **the constrained card beats the oracle-data reference** (C4). It belongs in
   the abstract as half a sentence.
2. **"Two instruments" contribution**: the certificate is described as a feasibility checker. Its distinctive
   property is that it is a *one-sided, exact* proof of infeasibility for a physical test space, with zero violations
   in 254 778 random and 730 optimised trajectories and no false-infeasible calls. Say "certified no-go test".
3. **Qualification on real data**: 28/28 offsets with 0/52 false positives, and qualification turning a negative
   tether-limited estimate into agreement with unlimited runs. This is a practical contribution that deserves a
   clause in the contributions list.
4. **The 52-s figure**: control-validated selection used 52 s of water against about 894 s of protocol data, i.e. 6%
   overhead for a 0.16 regret reduction. State the percentage. Practitioners respond to it.

---------------------------------------------------------------------------------------------------------------------

## F. Results experts will find most interesting, and how to foreground them

Recommended order of emphasis (abstract → intro paragraph 4 → Sec. VI ordering → figures):

1. **0.6% vs unusable (signature).** Keep Fig. 4, but make its middle panel the *mechanism*. Plot $\Gamma(\mu)\theta_m$
   (absorbed shift in each retained parameter, including $k_r$) beside the tiny $\Delta L_{\rm pred}$. That shows
   Eq. D3 visually. Caption lead: "The missing lift term is 0.6\% of prediction error and decides control."
2. **Minimal admissibility (29.6) vs prior-informed (−0.225).** One line in the abstract. This is the sentence the
   physically-consistent estimation community will cite.
3. **A cruder constrained model beats the unlimited-data reference** (signed −0.225). One clause in the abstract, a
   short paragraph in Sec. VI-A (C4).
4. **The pre-registered plateau with a three-way reading rule** (C7). Fig. 6 should mark the 1800→3600 paired change
   and its CI directly on the plot.
5. **Readiness drift as pseudo-true drift** (D3 + G1). Even before G1 is run, state the prediction. Fig. 7 already
   shows "ever ready" vs "ready now". Add one sentence linking the gap to $\theta^\circ(\mu_t)$.
6. **First-passage TTR + fragility ⇒ design and stopping are one problem** (B4). This merges Secs. VI-D and VII into
   one argument and is the most original *conceptual* point after the mechanism.
7. **Variance-only design fails under bias** (C2/C2b killed by their own rules), positioned as an empirical instance
   of the in-model-set assumption failing (E1).
8. **Sound-and-complete threshold impossibility, $J^\star_{\max}/J^\star_{\min}=2.5\gg1.1$** (D9). It replaces a
   tautological proposition with a quantitative one. Fig. 8 (right) should show the $[J^\star_{\min},J^\star_{\max}]$
   band and the $(1+\eps)J^\star_{\min}$ line.
9. **Installed thrust ≈ half bench, in two labs** (C6). Lead Sec. V-B with it, not with the list of log defects.
10. **CFD finds a structural gap in every hand-built card** (C5). This supports the generality of finding 1.

Abstract restructure (suggested, ~same length):
"...On CFD-anchored truth, least squares returns the best predictor its class allows, and that predictor is not a
vehicle. Its reverse thrust gains are negative, so the controller cannot use it on half the vehicles, and it is 75
times from ready on the rest. Two missing lift terms that fix this change held-out prediction by only 0.6\%.
Clipping the fit to physically admissible values does not help (regret floor 29.6). Loose bounds from a prior card of
the vehicle type do, and the result even outperforms a model fitted to unlimited data. ..."

---------------------------------------------------------------------------------------------------------------------

## G. Future experiments (study-design suggestions; kept separate from the writing)

Each is one cheap run that converts an interpretation into a result.

- **G1. Test the drift mechanism directly.** For each checkpoint $t$ of the ceiling runs that crossed and lost
  readiness, refit on *noise-free* truth data with the **same input sequence** up to $t$. That gives $\theta^\circ(\mu_t)$.
  Then compute its regret. If its trajectory reproduces the loss of readiness, the drift is pseudo-true drift
  (Eq. D3), not noise. That removes the "we have not tested this interpretation" sentence. Cost: refits plus LQR
  evaluations only, no new water.
- **G2. Constrained refit instead of a post-hoc clamp.** Put the prior-informed box (and minimal admissibility, for
  contrast) inside the OE/LS fit and re-run the T3 floor and the F1b ablation on the same seeds. If the constrained
  refit is at least as good, the paper can recommend it; if the clamp is better, that is itself interesting.
- **G3. Bias shaping through the classical remedy.** Feed C4b's closed-loop validation data back into the estimator,
  possibly weighted, in the iterative identification-for-control style of Zang/Bitmead/Gevers. This is the experiment
  an identification-for-control referee will ask for. It also tests whether closed-loop data reduce drift.
- **G4. Independent check of installed thrust.** D1 logs tether tension. Use tension, during segments where the
  tether is taut and the vehicle is quasi-static, as a force anchor and check $k\approx0.5$ without a mass or
  added-mass assumption.
- **G5. Realisable time to readiness.** Report TTR under a realisable stopping policy (for example, best-validated
  card at a fixed budget) next to first-passage TTR. Then compute the ceiling's headroom under that policy, to
  quantify B4.
- **G6. Certificate for the control-relevant scalar.** Bound $\mathrm{tr}(H_RF_T^{-1})$ instead of a per-parameter
  relative SD. That links C1 to readiness directly and could test whether "information was rarely the binding
  constraint" holds as a certified statement.
- **G7. Already pending/listed:** R1c ($uv$-exciting primitive at equal water time), R4 CORE-TTR, an MPC design wave
  and a second vehicle family. R1c is the one that most strengthens the paper, because it tests whether the
  augmented class *plus* the right excitation reaches readiness.

---------------------------------------------------------------------------------------------------------------------

### Bibliography additions implied above (verify each before citing)
`ljung1999` (System Identification: Theory for the User, 2nd ed., Ch. 8) or Ljung 1978 (convergence under
misspecification); `white1982` (maximum likelihood under misspecification, sandwich covariance; for the block-sandwich
choice); `royston2013rmst` (Royston & Parmar, BMC Med. Res. Methodol. 2013); `peyrl2008` (Peyrl & Parrilo, rational
SOS certificates, Theor. Comput. Sci. 2008); `schrama1992`; `zang1995`; optionally Bock & Plitt 1984 (multiple
shooting).
