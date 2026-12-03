"""Fig. CLID: median deployed regret vs charged pool water, LS-latest vs CLID (raw M*), SOL-CLID confirmation runs.
Reuses hydroid.est.sol_clid_analyze (load, series) so the curves use the same clock as the verdict.
  python papers/framework_v3/figs/make_fig_clid.py   (from repo root)"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.getcwd())
from hydroid.est.sol_clid_analyze import load, series, final

C = os.path.expanduser("~/.cache/marine-runs/2026-12/hydroid/cluster")
SETS = [("F1b, fresh seeds 860--899", "hydroid-solclid-conf-1", range(860, 900)),
        ("T3 (CFD-anchored), seeds 500--519", "hydroid-solclid-t3-1", range(500, 520))]
grid = np.linspace(0, 900, 451)
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
for ax, (title, camp, seeds) in zip(axs, SETS):
    runs = load([os.path.join(C, camp, "results")], seeds=set(seeds))
    arms = list(next(iter(runs.values()))["regret"])
    clid = [a for a in arms if a != "ls"][0]
    for arm, lab, col in (("ls", "LS-latest", "#c0392b"), (clid, "CLID", "#1f4e9c")):
        Y = []
        for sd, x in sorted(runs.items()):
            s = series(x, arm, "raw", "charged")
            ts = np.array([p[0] for p in s]); rs = np.array([p[1] for p in s])
            idx = np.searchsorted(ts, grid, side="right") - 1
            Y.append(np.where(idx >= 0, rs[np.clip(idx, 0, None)], np.nan))
        Y = np.array(Y)
        med = np.nanmedian(Y, 0); lo, hi = np.nanpercentile(Y, [25, 75], 0)
        ax.plot(grid, med, color=col, lw=1.4, label=lab)
        ax.fill_between(grid, lo, hi, color=col, alpha=0.18, lw=0)
        fr = np.mean([final(series(x, arm, "raw", "charged"))[1] for x in runs.values()])
        print(title, arm, "n", len(runs), "final mean", round(fr, 3))
    ax.axhline(0.1, color="k", ls="--", lw=0.8); ax.axhline(0.2, color="k", ls=":", lw=0.8)
    ax.set_yscale("log"); ax.set_ylim(0.02, 20); ax.set_xlim(0, 900)
    ax.set_title(title, fontsize=8); ax.set_xlabel("pool water incl. validation flights (s)", fontsize=8)
    ax.tick_params(labelsize=7)
axs[0].set_ylabel("deployed regret (raw $M^\\star$)", fontsize=8)
axs[0].legend(fontsize=7, frameon=False, loc="upper right")
fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fig_clid.pdf")
fig.savefig(out); print("wrote", out)
