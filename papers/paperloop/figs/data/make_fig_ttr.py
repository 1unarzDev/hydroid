"""fig_ttr: fraction of seeds that have reached readiness (eps 0.1) by water time t, per arm, three seed sets."""
import csv
import numpy as np, matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
from matplotlib.lines import Line2D
import style
from common import load_csv_runs, load_rev, ttr, jload, SRC, write_prov

style.setup()
E, B = 0.1, 900.0
G = np.arange(0, B + 0.1, 1.0)
stored, an = jload("stored"), jload("analysis_rev")
SETS = [
    ("a", "F1b vehicles 0–19 (pre-reg.)", load_csv_runs("q2_regret"), ["ceiling_ttr", "protocol_ls", "c2_bias", "rhD_HR", "multisine"],
     stored["headroom"]["F1b_0-19"]["0.1"], "q2_curves"),
    ("b", "F1b vehicles 200–219 (repl.)", load_csv_runs("c2b_regret"), ["ceiling_ttr", "protocol_ls", "c2", "c2b"],
     stored["headroom"]["F1b_200-219"]["0.1"], "c2b_curves"),
    ("c", "F1b fresh vehicles 500–519", load_rev("R1a"), ["ceiling_ttr", "protocol_ls", "c2b"],
     dict(zip(("ratio", "lo", "hi"), an["R1a"]["contrasts"]["900"]["protocol_ls/ceiling_ttr@eps0.1"]["rmst_ratio"])), None),
]


def rmst(T):
    return np.maximum(np.minimum(T, B), 1.0).mean()


fig, axs = plt.subplots(1, 3, figsize=(style.COL2, 2.25), sharey=True, gridspec_kw=dict(wspace=0.5))
prov = []
for ax, (L, title, R, arms, hr, ckey) in zip(axs, SETS):
    curves, Ts = {}, {}
    for arm in arms:
        seeds = sorted(s for a, s in R if a == arm)
        T = np.array([ttr(*R[(arm, s)], E) for s in seeds])
        Ts[arm] = T
        curves[arm] = np.array([(T <= g).mean() for g in G])
    # headroom area between ceiling and protocol
    ax.fill_between(G, curves["protocol_ls"], curves["ceiling_ttr"], where=curves["ceiling_ttr"] >= curves["protocol_ls"],
                    step="post", color="#000000", alpha=0.07, lw=0)
    zeros = []
    for arm in arms[::-1]:
        lab, col, ls = style.ARM[arm]
        if curves[arm][-1] == 0:
            zeros.append(style.SHORT[arm]); continue
        ax.step(G, curves[arm], where="post", color=col, ls=ls, lw=1.4 if arm in ("ceiling_ttr", "protocol_ls") else 1.1)
        n = len(Ts[arm]); k = int((Ts[arm] <= B).sum())
        ax.text(B + 8, curves[arm][-1], f"{style.SHORT[arm]} {k}/{n}", ha="left", va="center", fontsize=7,
                color=style.INK, clip_on=False)
    ratio = Ts["protocol_ls"].clip(1, B).mean() / Ts["ceiling_ttr"].clip(1, B).mean()
    ref = hr["ratio"]; lo = hr.get("lo", hr.get("ci", [None, None])[0]); hi = hr.get("hi", hr.get("ci", [None, None])[1])
    assert abs(ratio - ref) < 1e-6, (ratio, ref)
    ax.text(0.03, 0.97, f"RMST ratio protocol / ceiling\n= {ref:.2f} [{lo:.2f}, {hi:.2f}]", transform=ax.transAxes,
            ha="left", va="top", fontsize=7, color=style.INK)
    if zeros:
        ax.text(0.97, {"a": 0.38, "b": 0.31}.get(L, 0.3), "never ready by 900 s:\n" + ", ".join(zeros), transform=ax.transAxes, ha="right", va="bottom",
                fontsize=7, color=style.INK2)
    if ckey:  # cross-check against the experiment's own 30-s readiness curve at 900 s
        rc = {r["arm"]: float(r["frac_ready"]) for r in csv.DictReader(open(SRC[ckey])) if r["eps"] == "0.1" and float(r["t"]) == 900.0}
        for arm in arms:
            assert abs(rc[arm] - curves[arm][-1]) < 1e-9, (arm, rc[arm], curves[arm][-1])
    ax.set_xlim(0, B); ax.set_ylim(0, 0.75)
    ax.xaxis.set_major_locator(FixedLocator([0, 300, 600, 900]))
    ax.set_xlabel("water time t (s)")
    style.panel(ax, L, title)
    prov.append(f"({L}) {title}: arms {arms}; ready-by-900 {{arm: k/n}} = "
                + str({a: f"{int((Ts[a] <= B).sum())}/{len(Ts[a])}" for a in arms})
                + f"; RMST ratio recomputed {ratio:.4f} == source {ref:.4f} [{lo:.3f}, {hi:.3f}]")
axs[0].set_ylabel("fraction of vehicles ready by t\n(first time $R \\leq 0.1$)")
fig.savefig("fig_ttr.pdf", bbox_inches="tight", pad_inches=0.02)
write_prov("fig_ttr_provenance.txt", [
    "fig_ttr.pdf  (make_fig_ttr.py)",
    f"inputs: {SRC['q2_regret']} (a), {SRC['c2b_regret']} (b) [column lqr, t <= 900 s];",
    f"        {SRC['runs_a']} rev R1a card_sanitize prior (c) [3600-s protocol/c2b runs and 1800-s ceiling runs, read up to 900 s];",
    f"        ratios + CIs: {SRC['stored']} headroom.F1b_0-19/F1b_200-219 eps 0.1; {SRC['analysis_rev']} R1a.contrasts.900.protocol_ls/ceiling_ttr@eps0.1",
    f"        cross-check of 900-s endpoints: {SRC['q2_curves']}, {SRC['c2b_curves']}",
    "TTR = first primitive completion with regret <= 0.1 (no hysteresis); RMST censored at 900 s with 1-s floor (stored.py rule).",
    "C2 in (a) = c2_bias (pre-registered DEV pick of the C2 variant); C2 in (b) = c2 (unbiased).",
    "(c) adaptive arms evaluated at 900 s are the 3600/1800-s policy's anytime state (REV-WAVES plan note).",
] + prov)
print("\n".join(prov))
