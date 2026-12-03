# SOLUTIONS.md: candidate fixes for the failures found (owner D0084: ideate and implement without further permission)

Each failure below has a proposed mechanism and the evidence that it might work. All candidates follow one protocol:
- develop on DEV seeds (F1b 800–819);
- freeze a hashed plan;
- confirm on fresh seeds (F1b 820–859 and fresh T3 vehicles), then on the GEN-X families once G0 qualifies cells;
- compare at MATCHED total pool water, so validation flights are charged to the method.

The CTRL-EST rule flaw (charging validation shortens the data stream) is avoided by comparing at matched water AND matched stream data.

| # | Failure (evidence) | Candidate solution | Why it might work | Priority |
|---|---|---|---|---|
| S1 | Readiness is temporary; LS regret falls to 0.135 at about 620 s, then rises to 0.187 (CTRL-EST, D0079; drift D0066) | **Validation-gated card retention (VGR):** short in-pool closed-loop validation flight per checkpoint; deploy the best-validating card so far, not the latest | Validation cost ranks cards well (Spearman 0.80, CTRL-EST). Free-clock selection was ready 0.60 vs EE 0.30. Retention blocks late degradation | 1 |
| S5 | Stopping rules fail: the absolute reference is unobservable (D0050, D0054) | **Relative plateau stopping:** stop when the validated-cost improvement of the retained card stays below δ, by bootstrap over validation realisations, for k checkpoints. This certifies "no further gain from this data", not readiness | It needs only relative, observable quantities. It pairs with S1 | 1 (with S1) |
| S3 | Fidelity/prediction is misaligned with control; the class can be ready with the right parameters (φ* 0.013) but LS on protocol data converges elsewhere (D0065, D0068) | **Closed-loop-consistent identification (CLID):** fit φ to minimise the mismatch between predicted and MEASURED closed-loop validation trajectories/costs, regularised toward the LS/prior solution and with prior-informed constraints | It targets the effective model the controller needs, the "effective surge mass ≈ 8 kg" observation (CORE-TTR). It differs from H_R weighting (no gain), which only reweights open-loop equation errors | 2 |
| S2 | More of the same data plateaus, and WHICH data matters (ceiling 70 % reaches readiness) | **Validation-driven experiment selection (VDES):** choose the next primitive that maximises the expected reduction in disagreement of predicted CLOSED-LOOP cost across an ensemble of plausible cards (bootstrap refits + structure variants). It does not use information or self-predicted regret, both of which failed by Eq. (6) | It targets the control-relevant directions where the candidate models disagree under misspecification, rather than parameter variance (which is in-class) | 3 |
| S4 | Missing structure on T3 (u·v lift etc.); no estimator escapes (T3-LS, R1C-FIN) | **Residual-augmented model:** physics class + a small regularised residual (linear in RBF features of ν, u) fitted on the same data; LQR on the linearisation including the residual Jacobian | The model-form floor is the limit on T3; a residual can absorb unmodelled forces without hand-picking terms | 4 |
| S6 | OE fails (perr worst, never ready) | Wait for OE-ABL; if one factor explains it, fix that factor in est.core | — | after OE-ABL |

**Kill rules** (pre-registered per candidate): no gain over LS-latest at matched water on the DEV set → stop, report as a negative result.

**Cost discipline:** DEV ≤ $0.5 per candidate; confirm ≤ $1.5 per candidate. GEN-X replication only for candidates that pass confirmation on the ROV.
