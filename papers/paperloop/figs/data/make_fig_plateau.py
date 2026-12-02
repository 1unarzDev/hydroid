"""fig_plateau (figure*): more pool time does not buy readiness, and readiness reached is lost.
REV-WAVES R1a (F1b, vehicles 500-519) and R1b (T3, vehicles 440-459)."""
import numpy as np, matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
from matplotlib.lines import Line2D
import style
from common import load_rev, hold_on_grid, final_at, ttr, jload, SRC, write_prov

style.setup()
GRID = np.arange(0, 3601, 5.0)
YLO, YHI = 0.08, 3.0
ARMS = ["c2b", "ceiling_ttr", "protocol_ls"]   # draw order (protocol on top)


def band(ax, R, arm):
    seeds = sorted(s for a, s in R if a == arm)
    Y = np.array([hold_on_grid(*R[(arm, s)], GRID) for s in seeds])
    lab, col, ls = style.ARM[arm]
    if arm == "protocol_ls":
        for y in Y:
            ax.plot(GRID, np.clip(y, YLO, YHI), color=col, lw=0.35, alpha=0.2, zorder=2)
    ok = np.sum(~np.isnan(Y), axis=0) >= 0.75 * len(seeds)
    q25, q50, q75 = (np.nanpercentile(Y[:, ok], q, axis=0) for q in (25, 50, 75))
    g = GRID[ok]
    ax.fill_between(g, np.clip(q25, YLO, YHI), np.clip(q75, YLO, YHI), color=col, alpha=0.14, lw=0, zorder=3)
    ax.plot(g, np.clip(q50, YLO, YHI), color=col, ls=ls, lw=1.4, zorder=5)
    if g[-1] < 3000:
        ax.plot(g[-1], q50[-1], marker="o", ms=2.8, color=col, zorder=6)
    return seeds, g, q50


def regret_panel(ax, R, letter, title, eps_label):
    out = {a: band(ax, R, a) for a in ARMS}
    ax.set_yscale("log"); ax.set_ylim(YLO, YHI); ax.set_xlim(0, 3600)
    yt = [0.1, 0.2, 0.5, 1, 2]
    ax.yaxis.set_major_locator(FixedLocator(yt)); ax.yaxis.set_major_formatter(FixedFormatter([f"{v:g}" for v in yt]))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_locator(FixedLocator([0, 900, 1800, 2700, 3600]))
    ax.set_xlabel("pool time (s)")
    for b in (900, 1800):
        ax.axvline(b, color=style.GRID, lw=0.8, zorder=0)
    if eps_label:
        style.eps_ready(ax, 3560)
    else:
        ax.axhline(0.1, color=style.EPSC, lw=0.8, ls=(0, (3, 2)), zorder=1)
    style.panel(ax, letter, title)
    return out


def finals(R):
    res = {}
    for arm in ("protocol_ls", "ceiling_ttr", "c2b"):
        seeds = sorted(s for a, s in R if a == arm)
        tmax = min(R[(arm, s)][0][-1] for s in seeds)
        res[arm] = {B: (sum(final_at(*R[(arm, s)], B) <= 0.1 for s in seeds),
                        float(np.median([final_at(*R[(arm, s)], B) for s in seeds])),
                        float(np.mean([final_at(*R[(arm, s)], B) for s in seeds])))
                    for B in (900, 1800, 3600) if tmax >= B - 30}
    return res


A = load_rev("R1a"); B = load_rev("R1b")
an = jload("analysis_rev")
fA, fB = finals(A), finals(B)
assert np.isclose(fA["protocol_ls"][3600][2], an["R1_reading"]["protocol_ls_mean_final_regret_3600"])
fig, axs = plt.subplots(1, 3, figsize=(style.COL2, 2.3), gridspec_kw=dict(wspace=0.36, width_ratios=[1, 1, 1]))
regret_panel(axs[0], A, "a", f"F1b: protocol stalls at R ≈ {fA['protocol_ls'][3600][1]:.2f}", False)
regret_panel(axs[1], B, "b", f"CFD-anchored: stalls at R ≈ {fB['protocol_ls'][3600][1]:.2f}", True)
axs[0].set_ylabel("closed-loop regret $R$")

# (c) ever ready vs ready now, same F1b vehicles as (a)
ax = axs[2]
G = np.arange(0, 3600.1, 5.0)
cnt = {}
for arm in ("ceiling_ttr", "protocol_ls"):
    lab, col, _ = style.ARM[arm]
    seeds = sorted(s for a, s in A if a == arm)
    tend = min(A[(arm, s)][0][-1] for s in seeds)
    g = G[G <= tend + 1e-6]
    ever = np.mean([g >= ttr(*A[(arm, s)], 0.1) for s in seeds], 0)
    now = np.mean([hold_on_grid(*A[(arm, s)], g) <= 0.1 for s in seeds], 0)
    ax.plot(g, ever, color=col, ls=":", lw=1.3)
    ax.plot(g, now, color=col, ls="-", lw=1.3)
    i9 = np.searchsorted(g, 900)
    cnt[arm] = dict(n=len(seeds), ever_900=float(ever[i9]), now_900=float(now[i9]), ever_end=float(ever[-1]),
                    now_end=float(now[-1]), now_max=float(now.max()), t_end=float(g[-1]))
ax.set_xlim(0, 3600); ax.set_ylim(0, 0.8)
ax.xaxis.set_major_locator(FixedLocator([0, 900, 1800, 2700, 3600]))
ax.set_xlabel("pool time (s)")
ax.set_ylabel("fraction of vehicles (n = 20)")
c = cnt["ceiling_ttr"]
p = cnt["protocol_ls"]
ax.text(1000, c["ever_end"] + 0.03, "clairvoyant: ever ready", fontsize=7, va="bottom", ha="left", color=style.INK)
ax.text(560, 0.40, "ready now", fontsize=7, va="center", ha="left", color=style.INK)
ax.text(1900, p["ever_end"] + 0.025, "protocol: ever ready", fontsize=7, va="bottom", ha="left", color=style.ARM["protocol_ls"][1])
style.panel(ax, "c", "Readiness reached, then lost")
h = [Line2D([], [], color=style.ARM[a][1], ls=style.ARM[a][2], lw=1.4,
            label=style.ARM[a][0] + (" (run to 1800 s)" if a == "ceiling_ttr" else "")) for a in ("protocol_ls", "ceiling_ttr", "c2b")]
h += [Line2D([], [], color=style.INK2, ls=":", lw=1.3, label="ever ready (c)"), Line2D([], [], color=style.INK2, ls="-", lw=1.3, label="ready now (c)")]
fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.985), ncol=5, handlelength=2.4, columnspacing=1.1)
fig.savefig("fig_plateau.pdf", bbox_inches="tight", pad_inches=0.02)
pr = an["R1a"]["paired_regret"]["protocol_ls"]["3600-1800"]["mean"]
write_prov("fig_plateau_provenance.txt", [
    "fig_plateau.pdf  (make_fig_plateau.py), figure* 7.16 in",
    f"inputs: {SRC['runs_a']} (R1a: F1b vehicles 500-519; R1b: T3 ROV [t3_rov, tier F1b:crossflow=0] vehicles 440-459; card_sanitize=prior; key 'reg')",
    f"        {SRC['analysis_rev']} (R1_reading, paired_regret: cross-checks / caption numbers)",
    "(a,b) regret of the current card (step-hold between primitive completions), 5-s grid; median line + IQR band while >= 75 % "
    "of vehicles still running; faint lines = tuned protocol per vehicle; y clipped to [0.08, 3] for display (early protocol median spike > 3 near 300 s is clipped).",
    "      clairvoyant runs end at 1800 s (pre-registered cost rule) -> dot.",
    "final-state counts ready (R<=0.1) / median / mean at B = 900/1800/3600: R1a " + str(fA) + " ; R1b " + str(fB),
    f"protocol paired 3600-1800 (R1a): {pr}; R1 reading: {an['R1_reading']['reading']}",
    "(c) same R1a vehicles: ever ready by t = first completion with R <= 0.1 at or before t; ready now = current card R <= 0.1. " + str(cnt),
    "    analysis_rev R1a hysteresis re-exceedance (clairvoyant, eps 0.1): 900 s "
    + str(an["R1a"]["per_budget"]["900"]["ceiling_ttr"]["eps0.1"]["hyst_reexceed"]) + ", 1800 s "
    + str(an["R1a"]["per_budget"]["1800"]["ceiling_ttr"]["eps0.1"]["hyst_reexceed"]),
])
print(cnt, {k: v for k, v in fA.items()}, fB["protocol_ls"])
