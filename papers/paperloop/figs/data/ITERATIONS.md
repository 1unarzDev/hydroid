# RESULTS figure iterations (figs/data), 2026-12-02

Each round: render with `pdftoppm -r 100` (print size) and `-r 300`, inspect, critique, revise. Fork logs for fig_rank
and fig_reallogs are in ITERATIONS_rank.md / ITERATIONS_reallogs.md (summarised at the end).

## fig_plateau (figure*, R1)
1. Draft: median+IQR per arm, faint protocol traces, direct labels inside the axes. Critique: labels sat on the lines,
   the ε labels collided with the traces at t≈0, and the y floor of 0.02 wasted space.
2. Shared one-row legend above both panels, ready-count text, and ΔR annotation. Critique: the ready text collided with
   the ε=0.1 label, the "runs end" note collided with the ΔR note, and a stray "lines: median" note sat on the legend.
3. Dropped the "runs end" note (the dot plus the caption explain it). Moved the ready counts into the empty band below ε.
   Put the ε labels on panel (b) only. Critique: the ΔR text was too long and was clipped at the right edge.
4. ΔR on two lines in the free region (1900–3600 s, R 0.25–0.5); plain-number log ticks (0.05…5); wspace up so the
   "3600" and "0" ticks of the two panels no longer collide. Final checks at 100 and 300 dpi pass. In grayscale the
   arms differ by dash pattern.
5. Corrections: "seeds" → "vehicles" in titles and legend; font changed to Noto Sans to match figs/method.

## fig_fragile (figure*)
1. Draft: aligned-at-crossing traces for ceiling ε 0.1 and protocol ε 0.2, plus ever-vs-now curves. Counts reproduced
   exactly (21/14, 37/0, asserted against stored_results). Critique: the stats box sat on the traces.
2. Lost runs drawn dark and kept runs light in the arm colour; stats box at lower right on white; ylim 0.1; direct
   labels in (c). Critique: the legend covered traces and the band label covered lines.
3. Removed the legend ("dark" explained in the stats box) and the band label (explained in the caption).
4. Coordinator reorder: the ever-vs-now panel becomes (a), the main message. Shorter titles; wspace raised so the direct
   labels do not hit the next panel.
5. Corrections: the hysteresis rule is the primary statistic, so its count is listed first; single-checkpoint is secondary.
   Labels say "vehicles".

## fig_clamp (single column, R2)
1. Draft: strip per arm × projection, capped values in a top band. Assertion caught an off-by-one-checkpoint
   definition: the source uses the run's last card, which can land up to 5 s past 900 s. Fixed to match exactly.
2. Group labels moved under the ticks with brackets; "n ready" row and "diverged" band set as y-tick labels.
   Critique: ceiling/prior was clipped and the ε label sat on points.
3. Wider xlim; ε label placed in the gap; (b) legend. Critique: the legend sat on CIs.
4. Legend moved to the empty right margin, with the axis spine bounded at 100 %.
5. Corrections: "diverged" → "controller fails" (non-finite cost, not instability), and the failed count is printed
   above each column. No mean is plotted; a median bar is drawn only when fewer than half the vehicles fail.
   "prior-informed constraints"; "inertia floor" (total diagonal M_ii).

## fig_headroom (figure*, forest)
1. Draft: 3 comparator panels × seed sets × ε; hollow markers mark censoring-dominated cells. Critique: the projection
   rows' group labels collided and the footnote was too long.
2. Merged the projection rows into one group and shortened the footnote. Critique: the group label collided with the
   tick labels and "not run" sat on the 1.3 line.
3. Shorter labels; "not run" moved left.
4. Corrections: raw/minimal-card rows replaced by the text "protocol never ready with these cards: ratio not
   estimable" (values kept in provenance only).

## fig_bestfit (signature, figure*, T3 400–419)
1. Draft: kr/kf strip (recomputed cards), per-vehicle step-LQR regret (cluster artefacts), held-out cost slope.
   Critique: the prior-card points were hidden under the count text, the "impossible" label was off-axis, the panel (b)
   ylabel collided with (a), and the x labels overlapped.
2. Count text moved, xlim −0.15…0.85, wspace 0.62, short x labels. Critique: the "impossible" label sat on the aug points.
3. Label moved to the top of the shaded band. Colours re-mapped to figs/method/PALETTE.md roles: true vehicle orange,
   prior card and prior-informed constraints green, raw LS grey, structure term pink, impossible region true-tint.
4. Corrections: "diverged" → "controller fails"; "vehicles".

## fig_ttr (supplementary; superseded by fig_headroom)
2 rounds: wspace up so the direct labels are not clipped, and "never ready" placed in a free band; ≤ glyph via mathtext.

## Global
- Font changed from DejaVu to Noto Sans + STIX-sans math (as fig_method). Noto lacks ≤ and →, which were replaced by
  mathtext.
- Every script asserts its recomputed numbers against the source analysis json.

## fig_rank / fig_reallogs (fork logs)
See ITERATIONS_rank.md (6 rounds) and ITERATIONS_reallogs.md (4 rounds). Post-fork corrections: fig_rank labels say
"vehicle(s)". fig_reallogs (a) was reworked to show m_u and I_r against one reference set (von Benzon 2022), because
1.6–2.9× spans those two quantities, not two references. The 1/k label in (b) was moved off the error bar.
