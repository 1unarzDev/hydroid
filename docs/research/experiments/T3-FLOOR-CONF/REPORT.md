# T3-FLOOR-CONF report (worker "t3conf", 2026-12-02)

**Headline: step/LQR is CONFIRMED and step/MPC is NOT CONFIRMED.** On 20 fresh T3 vehicles (seeds 480–499), with the AUDIT code frozen:
- **Step/LQR:** the identifier+P vs M* floor is **−0.262, seed-bootstrap 95 % CI [−0.370, −0.162]**. 17/20 seeds are below 0, the median is −0.260, and 0 seeds diverge. The upper bound is below 0, so the claim is confirmed. This replicates the post-hoc AUDIT value (−0.225 on seeds 400–419).
- **Step/MPC:** the floor is **+5.97 [3.38, 9.41]**. 0/20 seeds are below 0 (median 2.98, range 0.70–31.1). The lower bound is above 0, so the claim is not confirmed. Under MPC the bounded fit is much worse than M*, so "beats M*" is specific to LQR.

**Method.** The plan was committed alone (0fc61de, sha256 eb736c87…) before any run.
- `structsel.run_audit` and `structsel.analyze_audit` are unchanged from that commit (runner hydroid.design.structsel, cell kind "audit").
- identifier+P is `oracle_mask_san`: the noise-free identifier-class oracle, projected to shared gains, then sanitized with M_dd ≥ 0.5 M_RB, dissipative diagonal damping and kr ≥ 0.2 card kr.
- M* is `cell.p_rich`, raw. Evaluation uses Q1_HYPER and the variant paired to the seed.
- The per-seed floor is (J − J*) / mean J*, taken verbatim from `analyze_audit`.
- CI: seed bootstrap with B = 10000, rng 7, percentile, normaliser held fixed. Non-finite seeds would count as +inf; there were none.

**Sensitivities (not used for the verdict):**
- AUDIT t-CI: LQR [−0.375, −0.149]; MPC [2.66, 9.29].
- Ratio bootstrap (normaliser resampled): LQR [−0.350, −0.169]; MPC [3.35, 9.55].

**Secondary descriptives (same wave, not tested):**
- Raw identifier class on step/LQR: 7.10, with 13/20 seeds non-finite. This replicates the "7.5 floor" artefact.
- Augmented class, step/LQR: raw −0.118, sanitized −0.144.
- Augmented class, step/MPC: raw +0.18, sanitized +0.73.
- identifier+P on eight: LQR +0.153 [0.085, 0.222]; MPC +0.432.
- Augmented sanitized on eight/MPC: +0.008.

**Diagnostics (all pass):** 21/21 jobs done, 0 failed; 20/20 seeds in each tested row; M* finite everywhere; 0 non-finite episodes in the tested rows.

**Deviations:** both plans were in one plan-only worker commit (see R1C-FIN). There were no analysis deviations.

**Cost:** about $0.16 of the $1.0 cap: 1.67 job-h on hydroid-t3floor-1 (21 jobs including the canary, `needs.mem_gb` 3). This is a share of the $0.26 the two waves cost together.

**Proposed verdict:** valid. "identifier+P beats M* on T3 step/LQR" becomes confirmatory, with the prior-informed-constraints qualifier. Do not claim it for MPC.

Files are in `/home/lunarz/hydroid/docs/experiments/T3-FLOOR-CONF/`: analysis_plan.json, plan_freeze.sha256, results.json, audit_floors.json, provenance.json (vehicle_set_hash d4852785dd2dd34e), diagnostics.json, verdict_proposal.json. Code: `/home/lunarz/hydroid/hydroid/design/t3floor.py` (new; cells and bootstrap only).