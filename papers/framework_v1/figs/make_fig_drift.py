"""Fig. drift: ROV regret vs water time on F1b, fresh seeds 200-219 (C2B data, read-only).
Source: docs/experiments/Q2-F1B/c2b/results_regret.csv (column 'primary' = frozen LQR regret)."""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
src, out = sys.argv[1], sys.argv[2]
d = pd.read_csv(src)
grid = np.arange(0, 900.1, 5.0)
arms = [("ceiling_ttr", "TTR ceiling (clairvoyant)", "#257de0", "-"),
        ("protocol_ls", "protocol_ls", "#f47230", "--"),
        ("c2b", "C2b", "#00b894", "-."),
        ("c2", "C2", "#f2a600", ":")]
def hold(h):  # step-hold regret onto the grid
    h = h.sort_values("t"); i = np.searchsorted(h.t.values, grid, side="right") - 1
    return h.primary.values[np.clip(i, 0, None)]
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.5})
fig, (ax, bx) = plt.subplots(2, 1, figsize=(3.4, 3.0), sharex=True, gridspec_kw={"height_ratios": [1.6, 1]})
for arm, lab, c, ls in arms:
    g = d[d.arm == arm]
    M = np.array([hold(h) for _, h in g.groupby("seed")])
    if arm == "ceiling_ttr":  # thin traces of the runs that reached eps = 0.1
        for row in M:
            if (row <= 0.1).any(): ax.plot(grid, row, color=c, lw=0.4, alpha=0.35)
    ax.plot(grid, np.median(M, 0), color=c, ls=ls, lw=1.3, label=lab)
    bx.plot(grid, (M <= 0.1).mean(0), color=c, ls=ls, lw=1.3)
ax.axhline(0.1, color="#191919", lw=0.6); ax.text(905, 0.1, r"$\varepsilon$", va="center", fontsize=7)
ax.set_yscale("log"); ax.set_xlim(0, 900); ax.set_ylim(0.02, 20)
ax.set_ylabel("median LQR regret")
bx.set_ylabel("fraction ready now\n" + r"($\varepsilon=0.1$)"); bx.set_ylim(0, 0.5); bx.set_xlabel("water time (s)")
for z in (ax, bx):
    z.grid(axis="y", lw=0.3, color="#cccccc"); [z.spines[s].set_visible(False) for s in ("top", "right")]
ax.legend(frameon=False, fontsize=6, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.22))
fig.tight_layout(h_pad=0.4); fig.savefig(out)
