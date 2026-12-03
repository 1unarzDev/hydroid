# G1-style mid-study critique (independent reviewer agent, 2026-12-01 ~17:15 CST; saved verbatim-condensed by orchestrator)
Verdict: infrastructure good, negatives honest; but (a) F1 truth is effectively inside the rich identifier class
(M* reproduces truth to 1e-12; oracle_mask within 0.005) so every readiness/regret/TTR number is T0-like (§6 forbids
as headline); (b) no experiment has yet computed TTR at ε against a non-degenerate anchor (Q2 regret dJ_raw < 0 for most
arms → clipped ≈ 0). Closest to a result: C3 (OE branch). C2/C6 drifting negative on near-circular truth. C4 nothing.
## Threats (ranked)
1 C2: pilot negative; H_R built from ctpid (demoted in D0028) → C2 aimed at wrong recipe; P1 unreadable (oracle not
  regret ceiling); stronger misspecification will hurt H_R-concentrated designs unless bias term works.
2 C6: cv5 learned beats physics prior (ΔCRPS −0.25…−0.32) but LOFO mostly worse; OOD flag AUROC ≈ 1 only detects
  family identity; AUROC for "learned worse than P" 0.37–0.49 → no working H8 detector; metric is coefficients not TTR.
3 C1: certificate only; order ≥ 3 not reached; not rounding-certified; labels from own optimiser; H1b only path.
4 C3: qualification −30–40 %, OE ≈ 4–5× better than EE, but on logsim/F1; ee_gtvel uses GT velocity (DVL-like);
  design does not import est (no one core yet); UQ item null; K9 re-check not done.
5 C4: nothing; needs calibrated UQ and non-degenerate anchor.
## Methodological flaws
Circularity (truth in M* class; prior and truth share generator code; P2b shift is parametric, in-class); K9 a gate;
regret anchor (dJ<0 15.8–17.4 % Q1, most arms Q2; frozen-at-M* hyperparameters penalise tuning distance; 1/J weights
amplify near-floor tasks) → report clipped mass, two-sided regret, re-tune per M̂, ε sweep; no-model arm tuned on
truth for free (must enter TTR race charged for tuning water time, not used only to drop tasks); baselines hand-tuned,
no published-figure reproduction, missing Karras RLS, safe GP, DAD, in-context identifier, plain-LS practitioner,
Panetsos; one vehicle per family (no vehicle-clustered bootstrap); 5 seeds; Q1b rule no multiplicity control;
Q1 seeds 0–4 reused in Q1b 0–19; ε committed after INFRA tables visible; TTR grid 60 s; tuning/identification time
uncharged; human driver time not modelled; space/energy/risk not reported. Seed hygiene for TEST/UNSEEN good.
## Frozen Q1 rule attacks
Drops "oracle ≤ ε/3" clause (vacuous on F1, binding on T1/T2, no defined behaviour); ε lacks physical meaning → report
readiness curves over ε ∈ {0.05, 0.1, 0.2, 0.3}; suite chosen by PRIOR-chain regret (truth-tier dependent); torpedo
heading knife-edge; one vehicle per family → re-run rule on ~10 DEV vehicles/family for membership stability.
## Cheapest missing pieces
F1b out-of-class truth (coupled |v|r/|r|v drag, thruster–hull interaction, wall images, added-mass memory) + K9
should then fail; regret oracle ceiling; no-model arm charged water time; plain-LS practitioner + Karras RLS; DEV300
n ≥ 10/family with vehicle-clustered bootstrap (fix class-keyed omega_for); OE without GT velocity.
## Drift: MVE-2/GEN report coefficient metrics only (wire learned prior into Q2 TTR or pause); CORE-CARD keep minimal;
CFD pilot only after P2b shows a damping term changes rankings; C1-SPARSE must name which arena verdict H1b changes.
## Top 8 actions: (1) F1b misspecified truth + K9 + key Q1/Q2 cells; (2) H_R from lqr/mpc, two-sided regret, clipped
mass, re-tune option, ε sweep; (3) regret-oracle P1 ceiling, then 10 DEV/family; (4) Q2 formal on DEV300 subsets with
fairness fixes, all arms on hydroid/est core; (5) Q1b on DEV vehicles, Holm, fresh seeds, oracle-floor rule;
(6) one structurally independent tier (Stonefish or CFD field) + P3; (7) C3 consolidation (UQ/K9 under F1b, OE vs EE
without GT velocity, D1/D2 multi-step coverage); (8) C6 pivot to TTR + regret-based fallback detector.
G0 blockers R10 and R13 only closed on paper until the truth leaves the identifier class.
