# Figure critique, round 1 (independent visual critic)

Scope: `figs/method/fig_method.pdf`, `figs/data/fig_{bestfit,clamp,plateau,fragile,headroom,rank,reallogs}.pdf`.
Context read: the title, abstract and figure captions in `main.tex` only. I did not read ITERATIONS.md or reviews/.
Renders: print size (column 3.5 in = 350 px, figure* 7.16 in = 716 px, each scaled exactly as `main.tex` includes it), 300 dpi, and grayscale.
I estimated font sizes from `pdftotext -bbox` word heights after applying the inclusion scale, so treat them as ±0.3 pt.

Order is by impact. Section 0 is a blocker that affects four figures.

---

## 0. BLOCKER: four "column" figures are drawn at 6–7.5 in and shrunk to 3.5 in

| figure | native width | included at | scale | body text at print |
|---|---|---|---|---|
| fig_plateau | 6.17 in | `\columnwidth` | 0.57 | **4.5 pt** |
| fig_fragile | 6.06 in | `\columnwidth` | 0.58 | **4.6 pt** (some glyphs 1–3 pt) |
| fig_headroom | 7.45 in | `\columnwidth` | 0.47 | **3.7 pt** |
| fig_rank | 6.18 in | `\columnwidth` | 0.57 | **4.5 pt** |
| fig_bestfit | 6.67 in | `\textwidth` | 1.07 | 8.5 pt (ok) |
| fig_method | 7.16 in | `\textwidth` | 1.00 | 8.0 pt (ok) |
| fig_clamp | 3.82 in | `\columnwidth` | 0.92 | 7.3 pt (ok) |
| fig_reallogs | 3.56 in | `\columnwidth` | 0.98 | 7.8 pt (ok) |

At print size, plateau, fragile, headroom and rank are unreadable: no tick label, legend or annotation reaches 7 pt.
Each needs one of these fixes:
- **(a)** Change it to `figure*` (this scales it up to 1.16–0.96 and the fonts become fine). That uses four more full-width floats, which is too many.
- **(b) (recommended)** Redraw it at 3.5 in wide with panels stacked vertically, or cut it to the one or two panels that carry the claim. Sections 3–6 give the per-figure version, and Section 10 gives the space budget.

Caption/figure mismatches I found while checking (fix these whatever else changes):
- **plateau:** the caption says "(top) … (bottom)", but the panels sit side by side, (a) left and (b) right.
- **fragile:** the caption says "ever been ready (solid) … current card ready (dashed)". The figure uses **dotted = ever** and **solid = now**.
- **rank:** the caption says "Left … Right", but the figure has three panels (a)(b)(c).
- **fragile:** panel (a) says n = 40, while (b)/(c) say "of 60 runs". The reader cannot reconcile the denominators. State both, or use the same population.

---

## 1. fig_bestfit (signature figure, figure*)

**10-second read:** "Least squares gives negative reverse thrust. That kills the controller on half the vehicles, and bounds or two extra terms fix it, while prediction barely changes." The message lands. This is the strongest figure in the set.

**What works:** The three panels tell the story in order: what the fit says, then what control sees, then what prediction sees. The shaded `k_r<0` "impossible" band in (a) is a good device. The grey "controller fails" band with 10/20 is clear. Fonts are 8.5 pt at print.

**Problems (by impact):**
1. **Negative regret in (b) will confuse readers.** The prior-constrained and +Y_uv,N_ur cards sit at about −0.4, which means they beat the oracle-data model M*. A quick reader takes "regret < 0" as an error. Either annotate the region below 0 inside the axes ("below 0: beats the oracle-data fit of the same class") or say it in one caption clause. It actually supports the thesis (M* is itself the best-fit wrong vehicle), so make that point on purpose.
2. **(a) also shows that the repaired models are not the true vehicle.** Prior-constrained and augmented gains are about 0.17, while the true value is about 0.65. A reviewer will ask "so the fix is also 4× wrong?" Pre-empt it: add a small bracket or label between the true cluster and the repaired clusters, e.g. "plausible ≠ true: still 4× low, but control works", or one caption sentence.
3. **(b) symlog axis:** the decades 1–100 sit above a linear segment 0.1 → 0 → −0.5, and the tick spacing makes 0.1 to 0 look like a decade. Either add a visible axis break (two small diagonal ticks) between 0.1 and 1, or split (b) into a log upper part and a linear lower part with a break.
4. **Median bars are missing for raw LS in (b),** even though they appear on the other three groups. Add one (over the 10 executable vehicles) or drop all bars.
5. **Colour clash.** (a) uses orange for "true vehicle", which matches the method figure, but the other data figures use orange for C2/C2b. The orange `k_r<0` band also makes "impossible" and "true vehicle" the same hue. Make the impossible band light grey or a red hatch, and see Section 9 for the truth colour.
6. **(c) wastes about a third of the width.** The y-range is 0.90–1.10 while the data spans 0.96–1.005, and two categories get a full-width panel. Shrink (c) to about 60% width, set the y-range to 0.95–1.01, and give the space to (b).
7. **Panel titles describe instead of state the claim.** Proposed titles:
   - (a) "Best fit: reverse thrust < 0 on 10/20 vehicles"
   - (b) "Control: fails or ≥10× worse unless bounded"
   - (c) "Prediction: only 0.6% apart"
8. **Grayscale:** prior-constrained (green) and +Y (pink) become the same mid-grey. Position keeps them apart in (a)/(b), but give them different markers (circle vs diamond) for safety.
9. The "ε" label at the right end of the dashed line is easy to miss. Write "ε = 0.1 (ready)" as the other figures do.

**Alternative design (substantially different, stronger):** make the title itself the plot.
- Use one main panel with x = held-out prediction cost (relative to the best class, linear, about 0.95–1.05) and y = closed-loop regret (symlog, with a fail band on top).
- Each vehicle gets a short connected path, raw LS → prior-constrained → +Y_uv,N_ur.
- The paths are almost vertical: about 1% horizontal movement against 2–3 decades of vertical movement. That reads as "prediction cannot see what control sees" with no text at all.
- Keep (a) as a narrow strip on the left (gain ratio).
- This turns three panels into two and makes the 0.6% vs 75× contrast instantly visible.

---

## 2. fig_method (figure*)

**10-second read:** "A pipeline (design → qualify → fit → card → controller) lives inside the model class. The true vehicle lives outside it, and in-class criteria are a wrong proxy for regret. Truth tiers sit on the right." That is mostly right, and the inside/outside framing is a good idea.

**Problems:**
1. **The thesis arrow is the weakest mark on the page.** The thin pink dashed "used as a proxy for R: wrong under model-form error" arrow carries the paper's central claim but is visually lighter than the plain data arrows.
   - Make it 2× thicker and red, and end it in a broken-link or "≠" glyph at the regret box.
   - Move the italic label so it does not compete with "deploy".
2. **Overlaps and overflow:**
   - The title "One estimation core" touches both box borders. Shorten it to "Estimation core" or widen the box by about 4 mm.
   - The "when to stop" feedback line passes through the text "(not ready → more water)", striking out "water)". Move the label about 2 mm above the line, or route the line above the label.
   - The "commands u" vertical arrow cuts through "prior card → design, Π" (it crosses the word "card"). Move the prior-card glyph and label left by about 8 mm, or start the arrow further right.
   - F1b text "memory" overflows the F1b box at the right, and the T4 box runs to the page edge. Narrow the tier text ("strip drag, inflow, walls, tether, memory" → two short lines) or widen the column by taking about 5 mm from the left panel.
   - The pill "in-class pred. regret" touches its ①④ badges. Add 1 mm of padding.
3. **The prior card feeds both experiment design and Π (prior bounds),** as the abstract stresses, but only the arrow to design is drawn. Add a green arrow to the Π box. Bounds are the load-bearing fix in the results, so the figure should show where they come from.
4. **"(a) autonomous (b) human driver (c) fixed logs"** borrows panel-label syntax inside a single-panel figure. Use bullets.
5. **Colours:**
   - Orange/amber means "true vehicle" and truth tiers here but C2/C2b in the data figures. See Section 9.
   - Pink means "decision badges" here and the augmented class in bestfit.
   - Badges do not need colour: use dark-grey discs with white numerals and keep red for the proxy arrow only.
6. The truth-tier staircase is nice, and the dashed in-class F1 at the bottom is clever. Two changes:
   - The tier colour ramp (sand → orange → rust) reads as a severity scale. Add the word "harder ↑" or delete the vertical "further from the model class" text, which is 8 pt rotated and redundant with the staircase.
   - F1b/T3 are the tiers the results actually use, so mark them (e.g. small "Figs 3–8" tags) and readers can map the tiers to the plots.
7. **Grayscale is fine:** the box fills separate, and the hatched truth zone survives. The green Π outline disappears, so make the Π box text bold or give it a double border.
8. **Density:** the in-class criteria box plus the badge legend is a lot of reading. "badges = decisions using it" is unclear. Use "①–④ = which decision uses it".

---

## 3. fig_plateau (column, currently 4.5 pt: unreadable)

**10-second read (at 300 dpi):** "Regret flattens after about 400 s at about 0.2 (F1b) or 0.45 (T3), above ε. More water does nothing." Correct and strong, but not readable at print.

**Fixes:**
1. **Redraw at 3.5 × 3.6 in with (a) above (b),** which also makes the caption's "top/bottom" true. Share the x-axis, and put the legend once in a row on top (2 × 2 entries).
2. **Delete both text blocks** ("ready at ε 0.1 at end of budget 900/1800/3600 s: protocol 0/0/0 …"). They are a table rendered as prose at 4.5 pt, and the zeros belong in the caption ("no arm was ready at 900, 1800 or 3600 s on either set"). Also delete the floating ΔR annotation. Its leader line points at empty space, and the number belongs in text.
3. **y-range:** set 0.08–3 rather than 0.03–5. The bottom third of the axes holds only the text block. The protocol spike to more than 5 near 300 s is clipped at the top edge. Either clip it deliberately with an arrow marker or ignore it.
4. **The ceiling ends at 1800 s with a black dot, unexplained.** Add "(run to 1800 s)" in the legend.
5. **The ceiling rises from 0.12 to 0.4 after about 400 s on F1b.** That is the fragility story (Section 4) seen from another angle. Point at it: a tiny "readiness lost" arrow, or merge the figures (Section 10).
6. **Colours:** C2b is vermilion here while C2 is amber in clamp/rank. The two oranges are close in hue and near-identical in grayscale. Line styles save it here (dash-dot), but see Section 9.
7. Single-vehicle thin blue lines plus the grey IQR band of the ceiling make (a) busy. Lighten the vehicle traces to alpha 0.25 and drop the "protocol, single vehicles" legend entry (say it in the caption).
8. **Proposed panel titles:**
   - (a) "F1b: protocol stalls at R ≈ 0.18, twice ε"
   - (b) "CFD-anchored ROV: stalls at R ≈ 0.45"

---

## 4. fig_fragile (column, currently 4.6 pt: unreadable)

**10-second read:** "(a) Ever-ready rises to 0.45 for the ceiling but ready-now hovers at 0.1–0.3, so readiness gets lost. (b)/(c) are spaghetti after first readiness." (a) works. (b)/(c) need effort and their text overlaps the data.

**Problems:**
1. Unreadable at print (Section 0). The caption line-style mismatch is also listed in Section 0.
2. **(b) text block overlaps the grey traces.** "21 of 60 … ready at 900 s: 5/21" sits on top of the light-grey sub-threshold lines.
3. **(b) uses ε = 0.1 and (c) uses ε = 0.2,** so the panels look comparable but are not. Readers will compare them anyway.
4. **(c) wastes space:** the y-axis spans 0.1–20 while the data spans 0.8–1.5. (b) shades no hysteresis band, while (c) shades 1–1.5.
5. "hysteresis loss (dark)" and "single-checkpoint loss" are jargon at figure level.

**Alternative design (recommended): swimmer / raster plot, column width.**
- One row per run (40 or 60), sorted by time of first readiness. x = water time 0–900 s.
- Each cell is coloured by state:
  - light grey = not yet ready
  - black = ready now
  - red or hatched = was ready, lost it
- Use two blocks, ceiling on top and protocol below, about 1.6 in each.
- The reader sees "reach → lose" as black runs breaking into red without any text. The ever/now gap in (a) becomes the red area.
- Put the counts (14/21, 23/37) in the caption.

If you keep the current form instead: keep only (a), put the ceiling and protocol solid/dotted lines in their arm colours (black and blue), move (b)/(c) to the appendix, and **merge (a) into the plateau figure** (Section 10).

**Proposed title for (a):** "Readiness is reached, then lost: ever-ready 0.45, ready-now ≤ 0.3".

---

## 5. fig_rank (column, currently 4.5 pt: unreadable)

**10-second read:** "(b) Choosing the class by closed-loop validation picks better models than prediction does (arrows go down). (c) In-pool cost cannot certify: the only ready card has cost 2.6, inside the band of M* costs, and the frozen bound sits below everything." (b) and (c) are excellent. (a) is spaghetti.

**Fixes:**
1. Unreadable at print (Section 0). **Drop (a) to the appendix.** Its claim ("Spearman = 1 on 12/20") fits in one sentence. Redraw (b) and (c) side by side at 3.5 in (each about 1.65 in) or stacked. Then fix the caption: "Left/Right" becomes true.
2. **(a), if kept:** about 60 overlapping grey lines with three marker shapes. Use small multiples instead (a 4 × 5 grid of tiny 3-point slopes), or a single histogram of per-vehicle Spearman ρ.
3. **(b):**
   - "vehicles (T3 420–439), 12 ties | 8 gains" is cryptic as an x-label. Make it "20 vehicles, sorted; right of line: validation picks a different class".
   - Label the arrows "validation's choice" directly.
   - Move "ΔR −0.157 [−0.279, −0.059]" to the caption.
   - Keep "best class picked 15/20 vs 10/20": it is the headline. Make it bold and put it at the top.
4. **(c):**
   - The leader line for "only ready card: cost 2.60" crosses several points. Place the label left of the ε line and point straight right.
   - "M* scores 1.7–4.2" text sits inside the grey band over two points. Move it outside, right-aligned at the band's right edge.
   - The legend markers (n = 20) are tiny dots. Enlarge them to the plotted size.
   - The vertical ε line is dotted while the horizontal frozen bound is dashed. Label it "ε = 0.1 (ready)" at the top, not at the bottom where it collides with the axis.
5. **Proposed titles:**
   - (b) "Validation picks the better class (15/20 vs 10/20)"
   - (c) "…but no in-pool threshold certifies readiness"

---

## 6. fig_clamp (column, 7.3 pt, ok)

**10-second read:** "Raw and minimally constrained cards fail or are 100× off. Prior bounds bring the protocol to about 0.2, still above ε, and almost nobody gets ready." Clear.

**Problems:**
1. **The counts "20 / 14 / 7" above the fail band have no label** and collide with the panel title. Put them inside the band ("20 fail") or add "n failed" as a row label, mirroring "n ready" at the bottom. That is a neat symmetric device.
2. **Panel (b) is secondary.**
   - The "83%" label sits on top of C2's CI bar.
   - The tuned-protocol 83% point has no visible CI.
   - The x-label wraps past the panel and is 2.5 lines' worth of words.
   - Its content ("bounds bind on most checkpoints") fits in one sentence.
   - **Move (b) to the appendix or the text.** That shrinks the figure by about 35% in height.
3. **The ceiling is black here, while bestfit uses dark grey for raw LS.** Black vs dark grey means two different things across figures (an arm vs an identifier variant). Acceptable, but see Section 9.
4. **The C2 raw group shows 14 fails plus 6 finite points.** Fine. Consider hollow markers for raw/min and filled for prior so the three treatments read as a progression in grayscale.
5. **Title:** "(a) constraints on the card before LQR synthesis" is descriptive. Use "Only prior-informed bounds make cards controllable".
6. The ε = 0.1 label sits under the line and touches the "n ready" divider. Move it right-aligned above the line.

---

## 7. fig_headroom (column, currently 3.7 pt: worst offender)

**10-second read (300 dpi):** "Against the ceiling, ratios are mostly > 1 at ε = 0.1. Against C2/C2b they are ≈ 1 or < 1." It takes about 30 s, not 10. Ratio direction "protocol / arm" with "> 1: arm better" needs a footnote to decode.

**Problems:**
1. **Unreadable at print, 3.7 pt.** The footnote at the bottom runs off the right edge even at native size.
2. **The ratio is defined so that the reader must invert it.** Plot the "arm's speed-up over the tuned protocol (×)" with an arrow under the axis: "← slower | faster →".
3. **Internal labels leak through:** "(R1a)", "(expl.)", "R2", "F1b 0–19, ε 0.1, R2 raw LS/minimal". Remove them all. Explain vehicle-set IDs in the caption.
4. **The bottom row is text-only** ("protocol never ready … not estimable"). Delete the row and say it in the caption.
5. **Reference lines are inconsistent:** the x = 1 line is thick in (c) and thin in (a)/(b).
6. C2 amber vs C2b vermilion are indistinguishable in grayscale.

**Alternative design (column width):** one panel, with rows = vehicle set × ε (drop ε = 0.05 rows: they are all ≈ 1 and censored) and three arms as offset markers in their arm colours on a shared log x-axis (ceiling black ●, C2 amber ▲, C2b vermilion ■). Or go further and show **ε = 0.1 only** in the main text (4 rows × 3 arms). Then the "consistent at 0.1, set-dependent at looser ε" point becomes "consistent at 0.1" in the figure plus one appendix forest plot. Either way it fits 3.5 × 2.2 in at ≥ 7 pt.

**Strong recommendation:** demote the full grid to the appendix.

---

## 8. fig_reallogs (column, 7.8 pt, ok)

**10-second read:** "Naive fits inflate mass/inertia 1.6–2.9×. Installed thrust is about half the bench curve. OE beats EE cross-bag." The first two are the caption claim, and the third is not in the caption at all.

**Problems:**
1. **(b) has collisions:**
   - "2.1 (D2)" sits on the x-axis baseline.
   - The "0.59 ±0.10" / "0.48 ±0.08" labels crowd the error bars.
   - **Fix:** delete the "1/k = …" lines (put them in the caption), and put the values above each marker.
2. **(c) has collisions:**
   - "−8.5%" overlaps the legend box and the bar top.
   - The legend touches the bars.
   - **Fix:** move the legend below the title in one row, or label the bars directly in the first group ("EE", "OE").
3. **(c) is not part of the caption's claim.** Either add a caption clause ("output error generalises across bags better than equation error") or move (c) to the appendix next to the OE/EE figure (the figure at `main.tex` line 384 makes the same comparison).
4. **Colour clash:** blue = OE estimator here, while blue = tuned protocol elsewhere. Use black (OE) vs light grey (EE) in (c) and in the (b) markers.
5. **(a):** "D1 circle" surge mass is about 1.0, i.e. not inflated, while the title says "inertia 1.6–2.9× too high". Correct (title says inertia), but a reader scanning dots sees one at 1.0. Make the title "pooled fits: mass and inertia 1.6–2.9× published" to match the bold pooled rows.
6. The x-label "naive estimate / von Benzon 2022 (dashed: 1 = published)" is long. Use "naive estimate / published value", put the citation in the caption, and label the dashed line directly with "published" at its top.

---

## 9. Colour consistency across the set

Current mapping:

| hue | method | bestfit | clamp | plateau | fragile | headroom | rank | reallogs |
|---|---|---|---|---|---|---|---|---|
| blue | model class (zone) | — | tuned protocol | tuned protocol | tuned protocol | — | tuned protocol | **OE estimator** |
| black | arrows | — | ceiling | ceiling | ceiling | ceiling | (b) val. choice | pooled fits |
| amber/orange | **true vehicle, truth tiers** | **true vehicle**, impossible band | C2 | — | — | C2 | C2 | — |
| vermilion | — | — | — | C2b | — | C2b | — | — |
| green | prior card, Π | prior-constrained | — | — | — | — | — | — |
| pink | **decision badges, proxy arrow** | **+Y_uv,N_ur** | — | — | — | — | — | — |
| greys | — | raw LS / min proj | — | ceiling IQR | sub-threshold | — | (a) all | EE, single fits |

The arm colours (protocol blue, ceiling black, C2 amber, C2b vermilion) are consistent across the data figures. Good. There are four conflicts:
1. **Orange = truth (method, bestfit) vs orange = C2/C2b (data figures).** Recommended fix: give truth its own non-arm colour.
   - Use a warm sand/khaki hatch with dark-brown text for the truth zone and tiers, e.g. fill #E8DFC8, ink #6B4E16. Or use a neutral grey ramp for the tiers.
   - Draw the true vehicle in bestfit (a) as hollow black stars labelled "true".
   - Then orange in the data figures always means C2.
2. **C2 amber vs C2b vermilion** are close in hue and identical in grayscale. Keep the hues, but always pair them with distinct marker/line (C2 ▲ solid, C2b ■ dash-dot). Or make C2b a darker shade (#A04000) so luminance separates them.
3. **Pink:** decision badges in method vs augmented class in bestfit. Make the badges dark grey with white numerals. Keep pink for the augmented class only.
4. **Blue = OE estimator in reallogs.** Recolour to black/grey.

Green = prior bounds is consistent between method and bestfit. Good: keep it and use it in clamp too (the "prior" groups could get a green median bar).

---

## 10. Merges, demotions, space

Current float cost: 2 figure* plus 6 column figures (4 of which must grow or be redrawn).

Recommended main-text set (2 figure* + 4 column):
1. **fig_method:** keep as figure*.
2. **fig_bestfit:** keep as figure*, with the scatter redesign or the trimmed (c).
3. **fig_clamp:** keep panel (a) only, column. Move (b) to the appendix.
4. **plateau + fragile(a) merged:** "More water does not buy readiness, and readiness reached is lost."
   - Column width, three stacked rows: F1b regret, T3 regret, ever/now fraction.
   - Or make it a figure* with three panels in a row (each about 2.3 in).
   - Move fragile (b)/(c) to the appendix, or replace them with the swimmer plot.
5. **fig_rank (b)+(c):** column. Move (a) to the appendix.
6. **fig_reallogs (a)+(b):** column, about 25% shorter. Move (c) to the appendix or merge it into the OE/EE figure.
7. **fig_headroom:** move to the appendix, with an ε = 0.1-only compact forest in main text if the headroom claim needs a figure at all. Its message is secondary to the abstract, which never mentions headroom ratios.

That saves about 0.6 column of height and fixes all of Section 0.

---

## 11. Visual identity of the set

- **Coherent overall.**
  - The data figures share Noto Sans text with STIX math, bold lowercase "(a) …" panel titles and despined axes.
  - They also share the grey "controller fails" band (bestfit, clamp), the dashed ε line and point-plus-median-bar strips.
  - The method figure's blue-zone/sand-zone framing is distinct but compatible.
- **Inconsistencies to unify:**
  - **ε labelling** varies: "ε", "ε = 0.1", "ε = 0.1 (control-ready)", and "ε" placed bottom-left. Pick "ε = 0.1 (ready)", right-aligned above the line, everywhere.
  - **Panel titles** mix description ("what the controller sees", "constraints on the card before LQR synthesis") with claims ("naive fits: inertia 1.6–2.9× too high"). Make every panel title a claim. Sections 1–8 propose titles.
  - **Reference lines:** use the same weight everywhere (0.6 pt grey solid for 0, 0.8 pt dashed for ε).
  - **The fail band** should look identical in bestfit and clamp: same grey, same "controller fails" label, and the count inside the band.
  - **Statistics inside axes** (ΔR [CI], Spearman, readiness tables) appear in plateau, fragile, rank and bestfit(c). Keep at most one headline number per panel and move CIs to captions.
