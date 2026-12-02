# GEN-X brief (D0074, D0081): generalization across vehicle types, shapes and thrust layouts

**Goal (goal.md: generalizability).** Test whether the ROV findings hold across procedurally generated vehicles of other families, shapes and thrust layouts. The findings in question:
- More of the same data plateaus at a non-ready model.
- Which data is collected decides readiness (φ* can be ready).
- Prior-informed constraints are needed.
- Readiness drifts.
- Control-validated selection beats prediction-based selection.

The owner wants this heavily and in parallel, with wide box counts. Envelope: $85 crane.

## Families and layouts (`hydroid/gen/grammar.py`)
- **Core:** rov (5 layouts), torpedo, mono (boat/ASV), multi (catamaran/multihull, eqN/vM).
- **Held-out, confirmation only:** sphere, glider, workclass. Their seeds are reserved, and they are never touched before G5.
- **Planar-tier runnable:** 10 of 13 core family × layout cells (GENX-G0/diagnostics.json).
- **Not runnable in the planar tier:** torpedo hover (thrusters + fins), mono azimuth and multi azimuth (steerable thrusters). Depth tasks are not runnable either. These need a 3D tier (T2 Stonefish adapter, `hydroid/adapters/t2_stonefish.py`). That is a later phase.

## Known blockers (GENX-G0/diagnostics.json)
1. The F1b truth uses the named vehicles' fixed dimensions for every draw. Generator geometry must be passed through (worker genx-truth).
2. The LQR recipe only knows four task names. Generic, family-appropriate tasks scaled by each vehicle's own thrust-to-mass and V_max need a wrapper (worker genx-tasks).
3. Earlier Q1 found no qualifying task for cat/torpedo, because the prior was near-ready and the tasks lacked dynamic range. The new tasks must create dynamic range by one scaling rule, not by per-vehicle tuning.

## Seed ranges (reserved; disjoint from all earlier experiments)
| Use | Seeds |
|---|---|
| DEV | 3,000,000–3,099,999 |
| Core-family draws, G0 | 10,000–10,999 |
| Core-family draws, G1 | 11,000–11,999 |
| Core-family draws, G2 | 12,000–12,999 |
| Core-family draws, G3 | 13,000–13,999 |
| Held-out families, G5 | 20,000–20,999 |

## Stages
| Stage | Content | Cap |
|---|---|---|
| G0 | Qualification gate | $2.5 |
| G1 | Core replication (plateau, φ*, clamp ablation) | $4 |
| G2 | Selection | $2 |
| G3 | Drift + independent-noise ceiling | $2 |
| G4 | CFD anchors for new shapes | $6 |
| G5 | Held-out confirmation | $1.5 |

Each stage is pre-registered with a hashed plan before its runs.

## Rules
- The usual hydroid rules apply: docs/README.md, cluster/RECIPE.txt, canary first, needs.mem_gb, cancel after 30 min with no completions, no `pgrep -f` waits.
- Workers report in their final reply. The orchestrator owns the tracking docs.
