# Fig. 2 (method overview) iteration log

Build: `./render.sh <n>` (runs `make_fig_method.py` → `fig_method.pdf`, then 150-dpi, print-size 100-dpi and grayscale
PNGs in `renders/`). Canvas is the true print size (7.16 in wide), so font sizes are print sizes; body text 7 pt,
titles 8 pt, formulas 8.5–9 pt.

## Round 1 (`renders/r1_*`, 7.16 × 3.55 in)
Layout: single left-to-right row of stages in a blue "model class" band over an orange hatched "true vehicle" band;
decision legend + truth-tier staircase in a right column.
Critique: loop-back arrow and its label ran through the band title; "→" and "✗" glyphs missing in Noto Sans;
"fixed protocol | adaptive arms" clipped by the design box; badges sat on stage titles; data arrow crossed the
criteria row diagonally; regret written with `\frac` (numerator/denominator shrink to ~5.6 pt, below the 7-pt floor);
M* chip ran into the ladder; ladder "F1" overlapped by link arrow; separate decision legend forced eye travel;
prior card not connected to anything.

## Round 2 (`renders/r2_*`, 3.80 in)
Changes: decisions moved inline (badge + italic line inside each stage; badge 4 on the loop-back arrow); in-class
criteria grouped in a dashed panel directly ABOVE the regret box so the proxy arrow is a short vertical crossing of
the band gap; data block placed directly under Qualification (vertical arrow); regret rewritten as a ratio without
`\frac`; mathtext `\rightarrow`; prior card with green arrow into design; ladder full-height in right column.
Critique: proxy label collided with "deploy"; data arrow pierced the trace; ROV icon covered "vehicle + arena";
ladder label sat on its own arrow; tiers had empty space; criteria→card double arrow ambiguous.

## Round 3 (`renders/r3_*`, 3.92 in)
Changes: band gap enlarged to hold a two-line proxy label ("used as a proxy for R: **wrong under model-form error**");
criteria chips carry the badges of the decisions that use them (replaces the ambiguous double arrow); tier boxes get
three descriptive lines and a rising staircase; icons repositioned.
Critique: "in-class pred. regret" chip truncated by its badges; "Π prior projection" clipped at the card edge; card
icon touched the decision line; ladder title floated above empty space.

## Round 4 (`renders/r4_*`, incl. grayscale check)
Changes: criteria panel widened to 2.78 in (deploy arrow moved to the controller's right edge); Π chip text
"Π: prior bounds"; smaller card icon; taller tiers.
Grayscale check: bands separate by hatch vs plain tint; tier ramp monotone in lightness; green Π and purple badges
remain distinct by shape. Print-size check (100 dpi): all text readable, nothing below 7 pt except math subscripts.
Critique: "deploy" label clipped by the band edge; loop-back label knock-out hid the line junction at the card.

## Round 5–7 (`renders/r5_*`…`r7_*`)
Changes: "deploy" right-aligned left of its arrow; loop-back label shifted so the line visibly turns down into the
card; criteria panel subtitle "computable; badges = decisions using it" (round 5 overlap with the title fixed in 6);
badge assignment checked against framework_v2 §IV (C2 info, C2b in-class predicted regret → 1; segment checks and
posterior-trace mining → 2; prediction-based structure choice → 3; C4 Σ-ellipsoid through H_R and capacity-bound
verdicts → 4); catamaran moved off the pool label; tiers fill the column.
Final: no crossings except the three intentional vertical band crossings (commands, data, deploy) plus the dashed
proxy arrow; all fonts Type-42 embedded (pdffonts); page 7.16 × 3.92 in.
Open choices for the coordinator: (i) if Fig. 2 must be shorter, drop the third line of each tier box and the
"pose + IMU, no DVL" line (saves ~0.3 in); (ii) badge-to-criterion mapping should be re-checked once the text of §IV
is final.
