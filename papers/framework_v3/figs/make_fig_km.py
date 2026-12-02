"""Fig. KM: Kaplan-Meier fraction of ROV seeds that have reached eps (first crossing), F1b, step+eight, LQR.
Sources (read-only): docs/experiments/Q2-F1B/results_regret.csv (seeds 0-19) and
docs/experiments/Q2-F1B/c2b/results_regret.csv (seeds 200-219); column 'primary' = frozen clipped LQR regret.
Censoring is administrative at 900 s for every run, so KM equals the empirical first-crossing CDF.
Usage: python make_fig_km.py <q2f1b.csv> <c2b.csv> <out.pdf> [eps]"""
import sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
a, b, out = sys.argv[1:4]; eps = float(sys.argv[4]) if len(sys.argv) > 4 else 0.1
T = 900.0
style = {"ceiling_ttr": ("TTR ceiling (clairvoyant)", "#257de0", "-"),
         "protocol_ls": ("protocol_ls", "#f47230", "--"),
         "c2_bias": ("C2 + bias", "#8e44ad", (0, (3, 1, 1, 1))),
         "c2": ("C2", "#f2a600", ":"),
         "c2b": ("C2b", "#00b894", "-."),
         "prior": ("prior only", "#888888", "-")}
def km(d, arm):
    g = d[(d.arm == arm) & (d.t <= T)]
    ft = []
    for _, h in g.groupby("seed"):
        hit = h[h.primary <= eps]
        ft.append(hit.t.min() if len(hit) else np.inf)
    ft = np.sort(np.array(ft)); n = len(ft)
    grid = np.linspace(0, T, 901)
    return grid, np.searchsorted(ft, grid, side="right") / n, n, ft
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.5})
fig, axs = plt.subplots(1, 2, figsize=(3.45, 1.9), sharey=True)
summ = {}
for ax, (src, title) in zip(axs, [(a, "seeds 0-19"), (b, "seeds 200-219 (fresh)")]):
    d = pd.read_csv(src)
    for arm in [x for x in style if x in d.arm.unique()]:
        lab, c, ls = style[arm]
        g, f, n, ft = km(d, arm)
        summ[f"{title}|{arm}"] = {"n": n, "frac_reached_by_900": float(f[-1]),
                                  "median_first_cross_s": float(np.median(ft[np.isfinite(ft)])) if np.isfinite(ft).any() else None}
        ax.step(g, f, where="post", color=c, ls=ls, lw=1.1, label=lab)
    ax.set_title(title, fontsize=7); ax.set_xlim(0, T); ax.set_xlabel("water time (s)")
    ax.grid(axis="y", lw=0.3, color="#cccccc"); [ax.spines[s].set_visible(False) for s in ("top", "right")]
axs[0].set_ylabel(f"fraction ever ready\n" + r"($\varepsilon=$" + f"{eps:g})"); axs[0].set_ylim(0, 1)
h, l = [], []
for ax in axs:
    for hh, ll in zip(*ax.get_legend_handles_labels()):
        if ll not in l: h.append(hh); l.append(ll)
fig.legend(h, l, frameon=False, fontsize=5.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.07))
fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=0.6); fig.savefig(out, bbox_inches="tight")
json.dump(summ, open(out.rsplit(".", 1)[0] + "_summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
