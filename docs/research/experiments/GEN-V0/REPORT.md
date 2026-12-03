# GEN-V0 report (worker "hydrogen", saved by orchestrator from the worker's final reply, 2026-12-01)
Corpus: 800 vehicles (200/family) at ~/.cache/marine-runs/2026-12/hydroid/gen_v0; git d96f954 (dirty); 523 CPU-s; $0.
Code: hydroid/gen/{grammar,geom,truth,prior,coeffs,filters,shard,named,p2}.py; tests/test_gen.py (20 pass).

## Grammar (deterministic from (family, seed))
- ROV open-frame: plate/tube frame; layouts vectored6, heavy8, eps6 (pitch unactuated), simple4, red10 (redundant).
- Torpedo AUV: Myring hull L/D 4–12, cruciform/X fins, keel ballast; stern prop or hover (4 tunnel thrusters).
- Monohull ASV; catamaran/trimaran ASV: twin, azimuth (steerable), diff+bow, X4.
- All: asymmetric poses/payloads, ~12 % failed and ~12 % derated thrusters, sensor descriptor.
- Output: 6-DOF marine6-layout params + planar projection over planar.BASIS (truth L1 coupled terms by LS
  projection of the element model; median R² ≥ 0.997, ROV yaw 0.87).

## Chain independence
- Prior sees only envelope dims, displaced volume, weighed mass, datasheet power/prop diameter; never thruster
  health (tested).
- Truth refs: Lamb ellipsoids per part, strip theory on true profile, Lewis sections, Hoerner component drag with
  shielding, Holtrop–Mennen, Inoue, open-water Kt. Prior refs: DNV block coeffs, Blevins/Prestero spheroid, Clarke
  1983, Söding, ITTC-57 + DATCOM form factor, Helmbold fins, momentum-theory thrust.
- WEAK: torpedo axial added mass (spheroid theory in both); ASV hull-lift Yuv/Nur agree within 2–4 % with no
  spread (prior unrealistically good); torpedo prior error is mostly a constant bias.

## Filters (pass rate; main rejections)
ROV 97.1 % (controllability, failed thrusters); torpedo 95.7 %; monohull 62.7 % (GM < 1 cm, heel); multihull
89.3 %. No near-duplicate thinning yet.

## P2 first pass (ratio chain/published)
| Vehicle | Truth median | Prior median | In support |
|---|---|---|---|
| REMUS 100 (Prestero 2001) | 1.49× (20/25 within 2×) | 1.20× (19/25) | 6/6 |
| BlueROV2 Heavy (von Benzon 2022 / Wu 2018) | 2.7× | 2.5× | 4/6, 3/6 |
| Otter (Fossen PVS) | 2.6× | 2.0× | 4/5 |
- REMUS: fin lift too high (Yur 2.1, Nur 2.9, rudder 1.7); Nvv sign opposite (convention check).
- BlueROV2: published sets disagree up to 8× on damping; truth added mass sway/heave ~2× high; rotational damping
  0.2–0.6×; thrust 0.93/1.00×. Published quadratic damping outside corpus range both ways.
- Otter: surge force at 2 m/s 0.3× Fossen (catamaran resistance too low; encoded Otter fails own speed filter);
  Fossen yaw quadratic damping far above corpus max.

## Risks
- Possible REMUS Nrr transcription issue in planar.py (-94 vs -9.40) → sent to harness worker to verify.
- Quadratic-damping support too narrow → need perturbation layer anchored to published ~2× spread.
- ASV hull-lift collapse needs an independent truth mechanism. Holtrop extrapolated for slender hulls. ASV
  heave/roll/pitch damping placeholders; marine6 lacks waterplane term (separate field). Hover torpedo loses rudder in
  planar form (planar model can't mix thruster + fin actuation).
## L2/L3 value
L2 Capytaine BEM: whole-mesh added mass with interaction (fixes ~2× ROV added-mass error). L3 RANS anchors:
independent viscous damping, cross-flow coupling, hull lift; breaks ASV collapse; multi-fidelity error bars.
## Proposed verdict
valid as dev infrastructure; P2 NOT met (1/3 named vehicles fully in support).
