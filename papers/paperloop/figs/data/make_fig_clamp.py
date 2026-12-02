"""fig_clamp: the prior-informed projection is load-bearing (REV-WAVES R2, F1b seeds 0-19, 900 s)."""
import numpy as np, matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
import style
from common import load_rev, final_at, jload, SRC, write_prov

style.setup()
ARMS = ["protocol_ls", "c2", "ceiling_ttr"]
VARS = [("raw", "raw"), ("min", "min."), ("prior", "prior")]
CAP = 1000.0
an = jload("analysis_rev")
fig, (ax, bx) = plt.subplots(2, 1, figsize=(style.COL1, 3.45), gridspec_kw=dict(height_ratios=[2.5, 1], hspace=0.75))
rng = np.random.default_rng(0)   # display jitter only
prov, xt, xl = [], [], []
for i, arm in enumerate(ARMS):
    lab, col, _ = style.ARM[arm]
    for j, (v, vl) in enumerate(VARS):
        x0 = i * 3.6 + j
        R = load_rev("R2", sanitize=(v if arm == "ceiling_ttr" else "prior"), reg="reg_" + v)
        seeds = sorted(s for a, s in R if a == arm)
        f = np.array([R[(arm, s)][1][-1] for s in seeds])   # final card of the 900-s run (as analysis_rev)
        src = an["R2"]["per_variant"][v]["per_arm"][arm]["final_regret"]
        assert np.isclose(f.mean(), src["mean"][0], rtol=1e-5) and np.isclose(np.median(f), src["median"], rtol=1e-5), (arm, v)
        capped = f >= CAP - 1e-6
        jx = x0 + rng.uniform(-0.22, 0.22, len(f))
        yy = np.where(capped, CAP * np.exp(rng.uniform(-0.25, 0.25, len(f))) * 1.25, f)
        ax.scatter(jx[~capped], yy[~capped], s=7, color=col, alpha=0.75, lw=0, zorder=3)
        ax.scatter(jx[capped], yy[capped], s=7, marker="x", color=col, alpha=0.75, lw=0.6, zorder=3)
        if capped.any():
            ax.text(x0, CAP * 3.2, f"{int(capped.sum())}", ha="center", va="bottom", fontsize=7, color=style.INK)
        if capped.sum() * 2 < len(f):
            ax.plot([x0 - 0.32, x0 + 0.32], [np.median(f)] * 2, color=style.INK, lw=1.2, zorder=4)
        ax.text(x0, 0.016, f"{int((f <= 0.1).sum())}", ha="center", va="center", fontsize=7, color=style.INK)
        xt.append(x0); xl.append(vl)
        prov.append(f"{arm}/{v}: n={len(f)} mean {f.mean():.4g} median {np.median(f):.4g} capped {int(capped.sum())} "
                    f"ready<=0.1 {int((f <= 0.1).sum())}")
    ax.text(i * 3.6 + 1, -0.17, {"protocol_ls": "tuned protocol", "c2": "C2", "ceiling_ttr": "ceiling"}[arm],
            transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7.5, color=style.INK, fontweight="bold")
    ax.plot([i * 3.6 - 0.3, i * 3.6 + 2.3], [-0.15, -0.15], transform=ax.get_xaxis_transform(), color=style.INK2,
            lw=0.6, clip_on=False)
ax.axhspan(CAP * 0.7, CAP * 5.5, color="#000000", alpha=0.07, lw=0, zorder=0)
ax.axhline(0.1, color=style.EPSC, lw=0.8, ls=(0, (3, 2)), zorder=1)
ax.text(3.0, 0.1 * 0.9, "ε = 0.1", ha="center", va="top", fontsize=7, color=style.INK2)
ax.set_yscale("log"); ax.set_ylim(0.011, 7000)
yt = [0.016, 0.1, 1, 10, 100, CAP * 1.25]
ax.yaxis.set_major_locator(FixedLocator(yt))
ax.yaxis.set_major_formatter(FixedFormatter(["n ready", "0.1", "1", "10", "100", "controller\nfails"]))
ax.axhline(0.03, color=style.GRID, lw=0.6)
ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_xticks(xt); ax.set_xticklabels(xl, fontsize=7)
ax.tick_params(axis="x", length=0)
ax.set_xlim(-0.6, 9.7)
ax.set_ylabel("final regret at 900 s")
style.panel(ax, "a", "constraints on the card before LQR synthesis")
ax.title.set_position((-0.2, 1.0)) if False else None

# (b) how often the clamps bind
C = an["R2"]["clamp"]
rows = [("frac_checkpoints_kr_clamp_binds", "$k_r$ floor binds"), ("frac_checkpoints_kr_negative", "some fitted $k_r$ < 0"),
        ("frac_checkpoints_Mdd_clamp_binds", "inertia floor binds")]
for k, (key, lab) in enumerate(rows):
    for m, arm in enumerate(("protocol_ls", "c2")):
        p, lo, hi = C[arm][key]
        y = k + (m - 0.5) * 0.36
        bx.plot([lo, hi], [y, y], color=style.ARM[arm][1], lw=1.0)
        bx.plot(p, y, "o", ms=3.2, color=style.ARM[arm][1])
        if k == 0 and arm == "protocol_ls":
            bx.text(hi + 0.012, y, f"{100 * p:.0f} %", va="center", ha="left", fontsize=7, color=style.INK)
        prov.append(f"clamp {arm} {key}: {p:.4f} [{lo:.4f}, {hi:.4f}]")
from matplotlib.lines import Line2D
bx.legend(handles=[Line2D([], [], color=style.ARM[a][1], marker="o", ms=3.2, lw=1.0, label=l)
                   for a, l in (("protocol_ls", "tuned protocol"), ("c2", "C2"))],
          loc="center right", fontsize=7, handlelength=1.4, borderaxespad=0.0)
bx.set_yticks(range(len(rows))); bx.set_yticklabels([r[1] for r in rows], fontsize=7)
bx.invert_yaxis(); bx.set_xlim(0.4, 1.3); bx.spines["bottom"].set_bounds(0.4, 1.0); bx.tick_params(axis="y", length=0)
bx.xaxis.set_major_locator(FixedLocator([0.4, 0.6, 0.8, 1.0]))
bx.xaxis.set_major_formatter(FixedFormatter(["40 %", "60 %", "80 %", "100 %"]))
bx.set_xlabel("share of identification checkpoints (mean over vehicles, 95 % CI)")
style.panel(bx, "b", "how often the prior-informed constraints bind")
fig.savefig("fig_clamp.pdf", bbox_inches="tight", pad_inches=0.02)
write_prov("fig_clamp_provenance.txt", [
    "fig_clamp.pdf  (make_fig_clamp.py)",
    f"inputs: {SRC['runs_a']} rev R2 (F1b seeds 0-19, 900 s): protocol_ls and c2 = card_sanitize 'prior' runs with regret "
    "re-evaluated under each projection (reg_raw / reg_min / reg_prior); ceiling_ttr = separate run per projection (its own reg_<v>).",
    f"        {SRC['analysis_rev']} R2.per_variant.*.per_arm.*.final_regret (mean/median asserted equal) and R2.clamp (panel b, plotted as-is).",
    "final regret = regret of the run's last card (last completion of the 900-s budget run, may end up to ~5 s past 900 s; same as analysis_rev). Regret values of exactly 1000 are the evaluator's divergence cap: = controller fails (non-finite closed-loop cost: negative k_r makes thrust allocation sqrt(|f|/k_r) undefined; control.allocate, q1regret CAP); drawn as x in the 'controller fails' band with the count (vertical jitter for display only); median bar omitted when >= half the seeds are capped.",
    "'ready' row = number of seeds with final regret <= 0.1.",
] + prov)
print("\n".join(prov))
