"""fig_headroom: forest plot of RMST(TTR) ratios, tuned protocol / arm, across seed sets and eps (all from source json)."""
import json, os
import numpy as np, matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
import style
from common import jload, SRC, EXP, write_prov

style.setup()
st, an = jload("stored"), jload("analysis_rev")
q2 = jload("q2_analysis")["ratios"]
c2b = json.load(open(f"{EXP}/Q2-F1B/c2b/analysis_c2b.json"))["comparisons"]
t3x = json.load(open(f"{EXP}/P3-T3/exploratory/analysis_c2b.json"))["comparisons"]
EPS4, EPS3 = ["0.05", "0.1", "0.2", "0.3"], ["0.05", "0.1", "0.2"]


def d(x):            # dict with ratio/ci/censoring_dominated
    return x["ratio"], x["ci"][0], x["ci"][1], bool(x["censoring_dominated"])


def r1(key):         # analysis_rev contrast -> same tuple; censoring-dominated = both arms > 50 % censored
    v = an["R1a"]["contrasts"]["900"][key]
    return v["rmst_ratio"][0], v["rmst_ratio"][1], v["rmst_ratio"][2], bool(min(v["cens"]) > 0.5)


GROUPS = [("F1b 0–19", EPS4), ("F1b 200–219", EPS4), ("F1b 500–519 (R1a)", EPS3), ("T3 400–419 (expl.)", EPS4),
          ("F1b 0–19, card projection", ["raw", "min"])]
DATA = {"ceiling_ttr": {}, "c2": {}, "c2b": {}}
for e in EPS4:
    DATA["ceiling_ttr"][("F1b 0–19", e)] = d(st["headroom"]["F1b_0-19"][e])
    DATA["ceiling_ttr"][("F1b 200–219", e)] = d(st["headroom"]["F1b_200-219"][e])
    DATA["ceiling_ttr"][("T3 400–419 (expl.)", e)] = d(st["headroom"]["T3_400-419"][e])
    DATA["c2"][("F1b 0–19", e)] = d(q2[e]["C2"])                       # protocol_ls / c2_bias (pre-registered pick)
    DATA["c2"][("F1b 200–219", e)] = d(c2b[e]["protocol_ls_vs_c2"])
    DATA["c2"][("T3 400–419 (expl.)", e)] = d(t3x[e]["protocol_ls_vs_c2"])
    DATA["c2b"][("F1b 200–219", e)] = d(c2b[e]["C2b_vs_protocol_ls"])
    DATA["c2b"][("T3 400–419 (expl.)", e)] = d(t3x[e]["C2b_vs_protocol_ls"])
for e in EPS3:
    DATA["ceiling_ttr"][("F1b 500–519 (R1a)", e)] = r1(f"protocol_ls/ceiling_ttr@eps{e}")
    DATA["c2b"][("F1b 500–519 (R1a)", e)] = r1(f"protocol_ls/c2b@eps{e}")
for v in ("raw", "min"):
    x = an["R2"]["per_variant"][v]["contrasts"]["protocol_ls/ceiling_ttr@eps0.1"]
    DATA["ceiling_ttr"][("F1b 0–19, card projection", v)] = (x["rmst_ratio"][0], x["rmst_ratio"][1], x["rmst_ratio"][2], bool(min(x["cens"]) > 0.5))
# consistency: R2 'prior' variant reproduces the stored pre-registered headroom
assert np.isclose(an["R2"]["rule"]["P1_eps0p1"]["prior"][0], st["headroom"]["F1b_0-19"]["0.1"]["ratio"], rtol=1e-6)

# y layout
ys, ylab, gpos, y = {}, [], [], 0.0
for g, eps in GROUPS:
    y0 = y
    for e in eps:
        ys[(g, e)] = y; ylab.append((y, f"ε {e}" if e[0] == "0" else {"raw": "raw LS", "min": "minimal"}[e])); y += 1
    gpos.append((g, y0, y - 1)); y += 0.7
fig, axs = plt.subplots(1, 3, figsize=(style.COL2, 3.6), sharey=True, gridspec_kw=dict(wspace=0.06))
prov = []
for ax, arm, ttl in zip(axs, ["ceiling_ttr", "c2", "c2b"], ["vs ceiling (clairvoyant)", "vs C2 info. design", "vs C2b readiness-aimed"]):
    col = style.ARM[arm][1]
    for (g, e), (r, lo, hi, cd) in DATA[arm].items():
        yy = ys[(g, e)]
        if e in ("raw", "min"):
            prov.append(f"{arm} | {g} | {e}: {r:.3f} [{lo:.3f}, {hi:.3f}] -> NOT plotted: protocol_ls never ready under this card (censoring artefact)")
            continue
        degenerate = lo == hi == r == 1.0
        if not degenerate:
            ax.plot([lo, hi], [yy, yy], color=col, lw=1.6 if e in ("0.1", "raw", "min") else 0.9, solid_capstyle="butt")
        ax.plot(r, yy, "o", ms=4.2 if e in ("0.1", "raw", "min") else 3.4, mfc="white" if cd else col, mec=col, mew=0.9, zorder=4)
        prov.append(f"{arm} | {g} | eps {e}: {r:.3f} [{lo:.3f}, {hi:.3f}] censoring_dominated={cd}")
    ax.axvline(1.0, color=style.INK, lw=0.7, zorder=1)
    ax.axvline(1.3, color=style.EPSC, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.set_xscale("log"); ax.set_xlim(0.33, 3.2)
    xt = [0.5, 1, 1.3, 2, 3]
    ax.xaxis.set_major_locator(FixedLocator(xt)); ax.xaxis.set_major_formatter(FixedFormatter(["0.5", "1", "1.3", "2", "3"]))
    ax.xaxis.set_minor_locator(NullLocator())
    for g, a, b in gpos[1:]:
        ax.axhline(a - 0.85, color=style.GRID, lw=0.6, zorder=0)
    style.panel(ax, "abc"[["ceiling_ttr", "c2", "c2b"].index(arm)], ttl)
    ax.set_xlabel("RMST ratio  protocol / arm")
    if arm != "ceiling_ttr":
        ax.text(0.97, 0.02, "not run", transform=ax.transAxes, alpha=0) if False else None
if True:
    axs[0].text(0.36, 0.5 * (ys[("F1b 0–19, card projection", "raw")] + ys[("F1b 0–19, card projection", "min")]),
                "protocol never ready with these\ncards: ratio not estimable",
                ha="left", va="center", fontsize=7, color=style.INK2, linespacing=1.0)
axs[0].set_yticks([p for p, _ in ylab]); axs[0].set_yticklabels([l for _, l in ylab], fontsize=7)
axs[0].tick_params(axis="y", length=0)
axs[0].set_ylim(y - 0.4, -1.0)
for g, a, b in gpos:
    axs[0].text(-0.36, (a + b) / 2, g.replace(", ", ",\n").replace(" (", "\n(").replace("card projection", "ε 0.1, R2"), transform=axs[0].get_yaxis_transform(),
                ha="right", va="center", fontsize=7, color=style.INK, fontweight="bold")
axs[1].text(0.36, 0.5 * (gpos[2][1] + gpos[2][2]), "not run", ha="left", va="center", fontsize=7, color=style.INK2)
axs[2].text(0.36, 0.5 * (gpos[0][1] + gpos[0][2]), "not run", ha="left", va="center", fontsize=7, color=style.INK2)
axs[0].annotate("", xy=(3.0, -0.75), xytext=(2.15, -0.75), arrowprops=dict(arrowstyle="->", lw=0.6, color=style.INK2)) if False else None
fig.text(0.99, -0.01, "> 1: arm reaches ε sooner than the tuned protocol;  hollow: censoring-dominated;  dashed: pre-registered 1.3 bar", ha="right", va="top", fontsize=7, color=style.INK2)
fig.savefig("fig_headroom.pdf", bbox_inches="tight", pad_inches=0.02)
write_prov("fig_headroom_provenance.txt", [
    "fig_headroom.pdf  (make_fig_headroom.py)",
    f"inputs: {SRC['stored']} headroom (protocol_ls/ceiling_ttr: F1b 0-19, F1b 200-219, T3 400-419; eps 0.05-0.3)",
    f"        {SRC['q2_analysis']} ratios.<eps>.C2 (protocol_ls / c2_bias, the pre-registered C2 variant; seeds 0-19)",
    f"        {EXP}/Q2-F1B/c2b/analysis_c2b.json comparisons (protocol_ls_vs_c2, C2b_vs_protocol_ls; seeds 200-219)",
    f"        {EXP}/P3-T3/exploratory/analysis_c2b.json comparisons (T3 400-419, exploratory)",
    f"        {SRC['analysis_rev']} R1a.contrasts.900 (seeds 500-519; censoring-dominated = both cens fractions > 0.5) and "
    "R2.per_variant.{raw,min}.contrasts (F1b 0-19 card projection ablation)",
    "all ratios = RMST(TTR, protocol_ls) / RMST(TTR, arm), censored at 900 s, paired seed bootstrap 95 % CI, as stored. "
    "Degenerate ratios (both arms 100 % censored: 1.0 [1.0, 1.0]) drawn as hollow markers without CI.",
] + prov)
print(len(prov), "rows")
