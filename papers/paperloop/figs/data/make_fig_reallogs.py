"""fig_reallogs: real BlueROV2 logs (D1 tank lab, D2 BlueROV2 Heavy). Naive fits inflate mass 1.6-2.9x;
scale-free fit + weighed-mass anchor traces it to installed thrust ~0.5x bench T200; OE cross-bag gain on D2."""
import csv, os
import numpy as np, matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
import style
from common import write_prov

style.setup()
EXP = os.path.expanduser("~/hydroid/docs/experiments")
S_T4 = f"{EXP}/T4-DATA/fit_results.csv"
S_EQ = f"{EXP}/EST-QUAL/real_reparam.csv"
S_OE = f"{EXP}/EST-OE/d2_crossbag_oe.csv"
rows = lambda p: list(csv.DictReader(open(p)))

# ---- (a) naive surge mass / published (T4-DATA sanity fit, open-loop segments, bench T200 thrust) ----
t4 = {(r["group"], r["param"]): r for r in rows(S_T4) if r["param"] in ("M_u", "M_r") and r["closed_loop"] == "False"}
A = [  # (label, group, pooled?)
    ("D1 circle", "D1_circle", False), ("D1 random", "D1_random", False), ("D1 serpentine", "D1_serpentine", False),
    ("D1 pooled", "D1_unlimited", True),
    ("D2 bag 10-30", "D2_rosbag2_2025_10_30-16_31_20", False), ("D2 bag 11-06", "D2_rosbag2_2025_11_06-manual", False),
    ("D2 pooled", "D2_manual", True),
]
# ---- (b) installed thrust factor k (EST-QUAL scale-free fit + weighed-mass anchor) ----
eq = {(r["group"], r["quantity"], r["kind"]): r for r in rows(S_EQ)}
K = [("D1", "D1_unlimited"), ("D2", "D2_manual")]
kv = {lab: (float(eq[(g, "k", "anchor weighed mass")]["value"]), float(eq[(g, "k", "anchor weighed mass")]["sd"])) for lab, g in K}
assert abs(kv["D2"][0] - 0.48) < 0.005 and abs(kv["D2"][1] - 0.08) < 0.005, kv
assert abs(kv["D1"][0] - 0.59) < 0.005 and abs(kv["D1"][1] - 0.10) < 0.005, kv
# ---- (c) D2 cross-bag 5-s surge multi-step error, EE (pose-differentiated) vs OE ----
oe = {(r["train"], r["test"], r["method"]): float(r["ms_surge"]) for r in rows(S_OE)}
C = [("10-30\n$\\rightarrow$ 11-06", "A_1030", "B_1106m"), ("11-06\n$\\rightarrow$ 10-30", "B_1106m", "A_1030")]

fig = plt.figure(figsize=(style.COL1, 3.3))
gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], width_ratios=[1, 1.15], hspace=0.62, wspace=0.62)
ax = fig.add_subplot(gs[0, :])
y = np.arange(len(A))[::-1].astype(float)
y[:4] += 0.5   # gap between labs
ratios = {}
for yi, (lab, g, pooled) in zip(y, A):
    mu, ir = float(t4[(g, "M_u")]["ratio_VB2022"]), float(t4[(g, "M_r")]["ratio_VB2022"])
    ratios[lab] = (mu, ir)
    c = style.INK if pooled else "#8C8C8C"
    ax.plot([min(mu, ir), max(mu, ir)], [yi, yi], color=c, lw=0.7, zorder=2)
    ax.plot(mu, yi, "o", ms=4.2 if pooled else 3.3, color=c, zorder=3)
    ax.plot(ir, yi, "^", ms=4.4 if pooled else 3.5, mfc="white", mec=c, mew=0.9, zorder=3)
assert np.isclose(ratios["D1 pooled"][0], 1.645) and np.isclose(ratios["D2 pooled"][1], 2.87, atol=0.01)
ax.axvline(1.0, color=style.EPSC, lw=0.8, ls=(0, (3, 2)), zorder=1)
ax.set_yticks(y); ax.set_yticklabels([a[0] for a in A])
for tl, a in zip(ax.get_yticklabels(), A):
    if a[2]:
        tl.set_fontweight("bold")
ax.set_xlim(0.8, 3.1); ax.set_ylim(y.min() - 0.6, y.max() + 1.6)
ax.xaxis.set_major_locator(FixedLocator([1, 1.5, 2, 2.5, 3]))
ax.set_xlabel("naive estimate / von Benzon 2022   (dashed: 1 = published)")
ax.plot([], [], "o", color=style.INK, ms=3.5, label="surge mass $m_u$")
ax.plot([], [], "^", mfc="white", mec=style.INK, ms=3.8, label="yaw inertia $I_r$")
ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.06), fontsize=7, handletextpad=0.2, borderaxespad=0.1)
style.panel(ax, "a", "naive fits: inertia 1.6–2.9× too high")

ax = fig.add_subplot(gs[1, 0])
for i, (lab, _) in enumerate(K):
    v, s = kv[lab]
    ax.errorbar(i, v, yerr=s, fmt="o", ms=4, color=style.ARM["protocol_ls"][1], capsize=2.5, elinewidth=0.9, mew=0.9)
    ax.text(i + 0.12, v, f"{v:.2f}\n±{s:.2f}", ha="left", va="center", fontsize=7, color=style.INK)
ax.axhline(1.0, color=style.EPSC, lw=0.8, ls=(0, (3, 2)))
ax.text(-0.35, 1.03, "bench T200 curve", ha="left", va="bottom", fontsize=7, color=style.INK2)
ax.text(0.65, 0.13, f"1/k = {1 / kv['D1'][0]:.1f} (D1)\n         {1 / kv['D2'][0]:.1f} (D2)", ha="center", va="center", fontsize=7, color=style.INK)
ax.set_xlim(-0.4, 1.7); ax.set_ylim(0, 1.25)
ax.set_xticks([0, 1]); ax.set_xticklabels(["D1", "D2"])
ax.set_ylabel("installed thrust / bench")
style.panel(ax, "b", "installed thrust")

ax = fig.add_subplot(gs[1, 1])
w = 0.36
gains = []
for i, (lab, tr, te) in enumerate(C):
    ee, o = oe[(tr, te, "ee_pos")], oe[(tr, te, "oe_planar")]
    gains.append(1 - o / ee)
    ax.bar(i - w / 2, ee, w * 0.92, color="#B5B5B5", lw=0)
    ax.bar(i + w / 2, o, w * 0.92, color=style.ARM["protocol_ls"][1], lw=0)
    ax.text(i, max(ee, o) + 0.05, f"−{100 * (1 - o / ee):.1f} %", ha="center", va="bottom", fontsize=7, color=style.INK)
ax.set_xticks([0, 1]); ax.set_xticklabels([c[0] for c in C], fontsize=7)
ax.set_xlim(-0.6, 1.6); ax.set_ylim(0, 2.45)
ax.set_ylabel("5-s surge error (NRMSE)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#B5B5B5", label="EE (pose)"), Patch(color=style.ARM["protocol_ls"][1], label="OE")], loc="upper center", ncol=2, fontsize=7, handlelength=1.0, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.0)
ax.set_xlabel("train bag $\\rightarrow$ test bag", fontsize=7)
style.panel(ax, "c", "D2 cross-bag")

fig.savefig("fig_reallogs.pdf", bbox_inches="tight", pad_inches=0.02)
write_prov("fig_reallogs_provenance.txt", [
    "fig_reallogs.pdf  (make_fig_reallogs.py)",
    f"(a) {S_T4}: params M_u (filled circle) and M_r = I_r (open triangle), closed_loop False; column ratio_VB2022 only (one reference set, von Benzon 2022). Values (m_u, I_r): {ratios}",
    "    pooled rows D1_unlimited (m_u 1.645, I_r 1.920) and D2_manual (m_u 2.419, I_r 2.868) give the '1.6-2.9x' range (T4-DATA REPORT table, VB column); per-run/per-bag rows grey.",
    "    D1 limited-cable runs excluded (tether, M_u negative in T4 raw fit), as in T4-DATA/EST-QUAL.",
    f"(b) {S_EQ}: quantity k, kind 'anchor weighed mass' (scale-free phi + weighed-mass/added-mass anchor, MC sd): {kv}",
    "    D1 anchor mass is 'assumed' per EST-QUAL REPORT; error bars = +-1 sd as reported.",
    f"(c) {S_OE}: ms_surge (5-s multi-step surge NRMSE) for method ee_pos vs oe_planar; OE relative gain = {[round(g, 4) for g in gains]}",
    "    NOTE: gains are 12.9 % and 8.5 % -> '8-13 %' (coordinator) is right; '9-13 %' (BRIEF) rounds 8.5 up.",
    "    EST-OE REPORT also says OE slightly worse on yaw one-step; D1 cross-run OE improves 5-s surge in 3/4 pairs (not plotted).",
])
print(ratios, kv, gains)
