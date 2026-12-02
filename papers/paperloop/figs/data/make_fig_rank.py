"""fig_rank: rank, don't certify. (a) within-seed validated cost vs true regret (STRUCT-SEL, T3 seeds 420-439);
(b) prediction-based vs control-validated class choice, paired deployed regret; (c) C4B: deployed card's validated
cost vs true regret against the frozen absolute stop bound and the range of M*'s own validated cost."""
import csv, json, os
import numpy as np, matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
from matplotlib.lines import Line2D
from scipy.stats import spearmanr
import style
from common import write_prov

style.setup()
EXP = os.path.expanduser("~/hydroid/docs/experiments")
SRC = {"structsel": f"{EXP}/STRUCT-SEL/analysis_structsel.json",
       "c4b_runs": f"{EXP}/C4B/results_runs.csv",
       "c4b_an": f"{EXP}/C4B/analysis_c4b.json"}
S = json.load(open(SRC["structsel"]))
A4 = json.load(open(SRC["c4b_an"]))
rows = S["rows"]
CL = ["base", "aug", "base_linquad"]
CLAB = {"base": "base", "aug": "+Y$_{uv}$,N$_{ur}$", "base_linquad": "+lin-quad"}
MK = {"base": "o", "aug": "^", "base_linquad": "s"}

# ---- checks against source ----
sp = [spearmanr([r["val_" + c] for c in CL], [r["regret_" + c] for c in CL]).correlation for r in rows]
assert np.allclose(sp, S["spearman_val_regret_within_seed"]["values"])
d = np.array([r["regret_" + r["b_primary"]] - r["regret_" + r["a_primary"]] for r in rows])
P = S["paired"]["b_primary-a_primary"]
assert abs(d.mean() - P["mean"][0]) < 1e-9
nb, nw, nt = int((d < 0).sum()), int((d > 0).sum()), int((d == 0).sum())
assert (nb, nw, nt) == (P["n_first_better"], P["n_second_better"], P["n_tie"])
ob_b = sum(r["b_primary"] == r["oracle"] for r in rows); ob_a = sum(r["a_primary"] == r["oracle"] for r in rows)
assert ob_b / 20 == S["summary"]["b_primary"]["oracle_agreement"][0] and ob_a / 20 == S["summary"]["a_primary"]["oracle_agreement"][0]
n_exact = int(np.sum(np.isclose(sp, 1.0)))
water_b = S["water"]["b_primary_s_per_seed"]

fig, axs = plt.subplots(1, 3, figsize=(style.COL2, 2.45), gridspec_kw=dict(wspace=0.5, width_ratios=[1, 1, 1.05]))

# (a) within-seed: each seed's classes relative to that seed's best
ax = axs[0]
for r, s in zip(rows, sp):
    x = np.array([r["val_" + c] for c in CL]); y = np.array([r["regret_" + c] for c in CL])
    xr, yr = x / x.min(), y / y.min()
    o = np.argsort(xr)
    col = style.INK if np.isclose(s, 1.0) else "#9A9A9A"
    ax.plot(xr[o], yr[o], color=col, lw=0.6, alpha=0.75, zorder=2, ls="-" if s > 0 else (0, (2, 1.2)))
    for c, xi, yi in zip(CL, xr, yr):
        ax.plot(xi, yi, MK[c], ms=3.2, mfc="white", mec=col, mew=0.6, zorder=3)
ax.set_xscale("log"); ax.set_yscale("log")
for a_ in (ax.xaxis, ax.yaxis):
    t = [1, 1.2, 1.5, 2]
    a_.set_major_locator(FixedLocator(t)); a_.set_major_formatter(FixedFormatter([f"{v:g}" for v in t]))
    a_.set_minor_formatter(NullFormatter())
ax.set_xlim(0.97, 1.6); ax.set_ylim(0.97, 2.25)
ax.set_xlabel("validated cost / vehicle's lowest")
ax.set_ylabel("true regret / vehicle's lowest")
style.panel(ax, "a", "ranking within a vehicle")
ax.text(0.03, 0.97, f"Spearman = 1 on {n_exact}/20 vehicles\n(median 1); reversed on 1 (dashed)",
        transform=ax.transAxes, ha="left", va="top", fontsize=7)
h = [Line2D([], [], ls="", marker=MK[c], ms=3.5, mfc="white", mec=style.INK, mew=0.6, label=CLAB[c]) for c in CL]
ax.legend(handles=h, loc="lower right", fontsize=7, handletextpad=0.2, borderaxespad=0.1, labelspacing=0.25)

# (b) paired: regret of the class chosen by held-out prediction vs by control validation
ax = axs[1]
ya = np.array([r["regret_" + r["a_primary"]] for r in rows]); yb = ya + d
yo = np.array([r["regret_" + r["oracle"]] for r in rows])
order = np.argsort(-d)  # ties first, biggest gains last
xs = np.arange(20)
for i, k in enumerate(order):
    if d[k] != 0:
        ax.annotate("", xy=(i, yb[k]), xytext=(i, ya[k]),
                    arrowprops=dict(arrowstyle="-|>", lw=0.7, color=style.INK, mutation_scale=5, shrinkA=1.5, shrinkB=0.5))
ax.plot(xs, ya[order], "o", ms=3.4, mfc="white", mec="#777777", mew=0.7, zorder=3, label="held-out prediction")
ax.plot(xs, yb[order], "o", ms=2.6, color=style.INK, zorder=4, label="closed-loop validation")
ax.set_yscale("log")
yt = [0.3, 0.5, 1, 2, 3]
ax.yaxis.set_major_locator(FixedLocator(yt)); ax.yaxis.set_major_formatter(FixedFormatter([f"{v:g}" for v in yt]))
ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_ylim(0.22, 4.5); ax.set_xlim(-0.8, 19.8)
ax.set_xticks([])
ax.set_xlabel(f"vehicles (T3 420–439), {nt} ties | {nb} gains")
ax.axvline(nt - 0.5, color=style.GRID, lw=0.8, zorder=0)
ax.set_ylabel("true regret of chosen class")
style.panel(ax, "b", "choosing the model class")
lo, hi = P["mean"][1], P["mean"][2]
m = lambda v: f"{v:+.3f}".replace("-", "−")
ax.text(0.03, 0.03, f"ΔR {m(P['mean'][0])} [{m(lo)}, {m(hi)}]\nbest class picked: {ob_b}/20 vs {ob_a}/20\n"
        f"cost: {water_b:.0f} s validation water", transform=ax.transAxes, ha="left", va="bottom", fontsize=7)
ax.legend(loc="upper left", fontsize=7, handletextpad=0.2, borderaxespad=0.1, labelspacing=0.25)

# (c) C4B: absolute bound vs the vehicle's own reference
ax = axs[2]
rr = [x for x in csv.DictReader(open(SRC["c4b_runs"])) if x["policy"] == "validation_best"]
diag = A4["diagnostics"]["protocol_ls"]
bound = diag["bound_used"]; vlo, vhi = diag["V_star_range"]
assert abs(bound - A4["frozen_rule"]["bound"] * (1 - A4["frozen_rule"]["margin"])) < 1e-6
ax.axhspan(vlo, vhi, color="#000000", alpha=0.07, lw=0, zorder=0)
ax.text(0.98, np.sqrt(vlo * vhi), f"M* scores\n{vlo:.1f}–{vhi:.1f}", transform=ax.get_yaxis_transform(),
        ha="right", va="center", fontsize=7, color=style.INK2)
ax.axhline(bound, color=style.INK, lw=0.8, ls=(0, (3, 2)))
ax.text(0.98, bound * 1.05, f"frozen stop bound {bound:.2f}", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=7)
ax.axvline(0.1, color=style.EPSC, lw=0.7, ls=(0, (1, 1.5)))
ax.text(0.107, 0.56, "ε = 0.1", ha="left", va="bottom", fontsize=7, color=style.INK2)
cnt = {}
for arm in ("protocol_ls", "c2"):
    lab, col, _ = style.ARM[arm]
    xs_ = np.array([float(x["regret_deployed"]) for x in rr if x["arm"] == arm])
    ys_ = np.array([float(x["best_V"]) for x in rr if x["arm"] == arm])
    ax.plot(xs_, ys_, "o", ms=3.0, color=col, mec="white", mew=0.3, alpha=0.9, label=f"{style.SHORT[arm]} (n = {len(xs_)})", zorder=3)
    cnt[arm] = dict(n=len(xs_), below_bound=int((ys_ <= bound).sum()), ready=int((xs_ <= 0.1).sum()),
                    V_of_ready=ys_[xs_ <= 0.1].round(3).tolist(), V_min=float(ys_.min()))
rd = [(float(x["regret_deployed"]), float(x["best_V"])) for x in rr if x["arm"] == "protocol_ls" and float(x["regret_deployed"]) <= 0.1]
for (xr_, yr_) in rd:
    ax.annotate(f"only ready card: cost {yr_:.2f}", xy=(xr_, yr_), xytext=(0.075, 1.42), fontsize=7, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", lw=0.5, color=style.INK2, shrinkB=2))
ax.set_xscale("log"); ax.set_yscale("log")
xt = [0.1, 0.3, 1, 3]; yt = [0.5, 1, 2, 5, 10]
ax.xaxis.set_major_locator(FixedLocator(xt)); ax.xaxis.set_major_formatter(FixedFormatter([f"{v:g}" for v in xt]))
ax.yaxis.set_major_locator(FixedLocator(yt)); ax.yaxis.set_major_formatter(FixedFormatter([f"{v:g}" for v in yt]))
ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_xlim(0.05, 4); ax.set_ylim(0.5, 30)
ax.set_xlabel("true regret of deployed card")
ax.set_ylabel("in-pool validated cost")
style.panel(ax, "c", "certifying readiness")
ax.legend(loc="upper center", ncol=2, fontsize=7, handletextpad=0.1, borderaxespad=0.1, columnspacing=0.8)
fig.savefig("fig_rank.pdf", bbox_inches="tight", pad_inches=0.02)

write_prov("fig_rank_provenance.txt", [
    "fig_rank.pdf  (make_fig_rank.py)",
    f"inputs: {SRC['structsel']} (rows: val_<class> = primary control validation cost, regret_<class>, a_primary, b_primary, oracle; paired; spearman; water)",
    f"        {SRC['c4b_runs']} (policy validation_best: best_V, regret_deployed per run; F1b seeds 300-319)",
    f"        {SRC['c4b_an']} (diagnostics.protocol_ls.bound_used, V_star_range; frozen_rule)",
    f"(a) per-seed Spearman recomputed == source; exact (=1) on {n_exact}/20; values {np.round(sp, 2).tolist()}",
    "    axes: val_c / min_c val_c and regret_c / min_c regret_c within each seed; dark = rank-exact, grey = partial (0.5), dashed = reversed (-0.5).",
    f"(b) b_primary - a_primary paired: mean {P['mean']} (source CI), better/worse/tie {nb}/{nw}/{nt}; oracle-best {ob_b}/20 (validation) vs {ob_a}/20 (prediction); water {water_b} s/seed",
    "    all chosen classes have regret > 0.1 (0/20 ready for every selector, source summary.frac_ready).",
    f"(c) bound = 1.684*(1-0.5) = {bound:.4f}; M* validated cost range {vlo:.3f}-{vhi:.3f} (range only; per-vehicle values not stored); per arm {cnt}",
])
print(n_exact, nb, nw, nt, ob_b, ob_a, cnt)
