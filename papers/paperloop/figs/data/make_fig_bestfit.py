"""fig_bestfit (signature): best fit, wrong vehicle. T3 CFD-anchored ROV, seeds 400-419.
(a) per-thruster reverse/forward gain ratio kr/kf of each card; (b) per-seed closed-loop step-LQR regret of the
same cards; (c) held-out prediction cost, augmented vs base class (per seed)."""
import csv, glob, json, os
from collections import defaultdict
import numpy as np, matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter, NullLocator
import style
from common import jload, SRC, write_prov

style.setup()
HERE = os.path.dirname(os.path.abspath(__file__))
CL = os.path.expanduser("~/.cache/marine-runs/2026-12/hydroid/cluster")
SEEDS = list(range(400, 420))
# --- inputs ---------------------------------------------------------------------------------------------------
cards = {s: json.load(open(f"{HERE}/derived/bestfit_cards_s{s}.json"))["models"] for s in SEEDS}
proj = jload("p3_proj")
for s in SEEDS:   # recomputed raw cards == stored admissibility of the evaluated cards
    a = proj["admissibility_raw"][str(s)]["oracle_mask"]
    kr = np.array(cards[s]["raw"]["kr"])
    assert np.isclose(kr.min(), a["kr_min"], rtol=1e-6) and int((kr < 0).sum()) == a["kr_neg"], s


def costs(pattern):
    J = defaultdict(dict)
    for f in glob.glob(f"{CL}/{pattern}"):
        for r in csv.DictReader(open(f)):
            J[r["model"]][int(r["seed"])] = float(r["cost"])
    return J


Js = costs("hydroid-p3t3struct-*/results/*/artifacts/eval_struct_s*_step_lqr.csv")
Jp = costs("hydroid-p3t3proj-2/results/*/artifacts/eval_proj_s*_step_lqr.csv")
o = np.array([Js["oracle"][s] for s in SEEDS])
assert np.allclose(o, [Jp["oracle_min"][s] for s in SEEDS])
REG = {}   # P3-T3 floor definition: (J_model - J_M*) / mean_seeds(J_M*), signed; NaN = closed loop diverged
REG["raw"] = (np.array([Js["oracle_mask"][s] for s in SEEDS]) - o) / o.mean()
REG["min"] = (np.array([Jp["oracle_mask_min"][s] for s in SEEDS]) - o) / o.mean()
REG["san"] = (np.array([Jp["oracle_mask_san"][s] for s in SEEDS]) - o) / o.mean()
REG["aug"] = (np.array([Js["oracle_mask_aug"][s] for s in SEEDS]) - o) / o.mean()
REG["prior"] = (np.array([Jp["prior_min"][s] for s in SEEDS]) - o) / o.mean()
fl = jload("p3_struct")["floors"]
assert np.isclose(np.nanmean(REG["raw"]), fl["step/lqr/oracle_mask"]["finite_mean"]) and np.isnan(REG["raw"]).sum() == fl["step/lqr/oracle_mask"]["n_nonfinite"]
assert np.isclose(REG["aug"].mean(), fl["step/lqr/oracle_mask_aug"]["finite_mean"])
assert np.isclose(REG["min"].mean(), proj["min"]["regret"]["step/lqr/oracle_mask"]["mean"])
assert np.isclose(REG["san"].mean(), proj["san"]["regret"]["step/lqr/oracle_mask"]["mean"])
held = {}
for f in glob.glob(f"{CL}/hydroid-p3t3struct-*/results/*/artifacts/struct_s*.json"):
    d = json.load(open(f))
    held[d["seed"]] = (d["adequacy"]["cal_cost"]["base"], d["adequacy"]["cal_cost"]["aug"],
                       d["adequacy"]["tests"]["power_base_vs_aug"]["rel_gain"], d["adequacy"]["tests"]["power_base_vs_aug"]["flag"])
adq = jload("p3_struct")["adequacy"]["power_base_vs_aug"]
assert np.isclose(np.median([held[s][2] for s in SEEDS]), adq["median_rel_gain"]) and sum(held[s][3] for s in SEEDS) == adq["k"]

# --- figure ---------------------------------------------------------------------------------------------------
C_RAW, C_SAN, C_AUG, C_MIN = "#5A5A5A", "#009E73", "#CC79A7", "#A8A8A8"   # PALETTE.md roles: raw grey, prior/projection green, structure (decision) pink
fig, axs = plt.subplots(1, 3, figsize=(style.COL2, 2.55), gridspec_kw=dict(width_ratios=[1.25, 1.25, 0.85], wspace=0.62))
rng = np.random.default_rng(1)   # display jitter only

# (a) kr/kf per thruster
ax = axs[0]
rows = [("truth", "true vehicle", "#E69F00"), ("prior", "prior card", "#007A59"), ("raw", "best fit (raw LS)", C_RAW),
        ("san", "prior-constrained", C_SAN), ("aug", "+ $Y_{uv}, N_{ur}$ (raw LS)", C_AUG)]
ratio = {}
for i, (k, lab, col) in enumerate(rows):
    r = np.array([np.array(cards[s][k]["kr"]) / np.array(cards[s][k]["kf"]) for s in SEEDS]).ravel()
    ratio[k] = r
    ax.scatter(r, i + rng.uniform(-0.2, 0.2, r.size), s=5, color=col, alpha=0.7, lw=0, zorder=3)
    if k == "raw":
        ax.text(0.14, i, f"{(r < 0).sum()}/{r.size} thrusters < 0\n({sum((np.array(cards[s]['raw']['kr']) < 0).any() for s in SEEDS)}/20 vehicles)",
                ha="left", va="center", fontsize=7, color=style.INK)
ax.axvspan(-0.15, 0, color="#FCEBCB", lw=0, zorder=0)
ax.axvline(0, color=style.INK, lw=0.7)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[1] for r in rows], fontsize=7)
ax.tick_params(axis="y", length=0); ax.set_ylim(4.5, -0.5)
ax.set_xlim(-0.15, 0.85)
ax.set_xlabel("reverse / forward thrust gain $k_r/k_f$\n(4 thrusters × 20 vehicles)")
ax.text(-0.14, -0.42, "$k_r<0$:\nimpossible", fontsize=7, color="#9C4A00", va="top", ha="left")
style.panel(ax, "a", "what the fit says the vehicle is")

# (b) closed-loop regret per seed, symlog
bx = axs[1]
cols = [("raw", "raw\nLS", C_RAW), ("min", "min.\nproj.", C_MIN), ("san", "prior-\nconstr.", C_SAN),
        ("aug", "+$Y_{uv}$,\n$N_{ur}$", C_AUG)]
TOP = 400.0
for j, (k, lab, col) in enumerate(cols):
    r = REG[k]; div = np.isnan(r)
    x = j + rng.uniform(-0.2, 0.2, r.size)
    bx.scatter(x[~div], r[~div], s=7, color=col, alpha=0.8, lw=0, zorder=3)
    if div.any():
        bx.scatter(x[div], TOP * np.exp(rng.uniform(-0.3, 0.3, div.sum())), s=9, marker="x", color=col, lw=0.7, zorder=3)
        bx.text(j + 0.32, TOP, f"{div.sum()}/20", ha="left", va="center", fontsize=7, color=style.INK)
    med = np.median(np.where(div, np.inf, r))
    if np.isfinite(med):
        bx.plot([j - 0.3, j + 0.3], [med, med], color=style.INK, lw=1.2, zorder=4)
bx.set_yscale("symlog", linthresh=0.1, linscale=0.6)
bx.axhspan(TOP * 0.45, TOP * 4.5, color="#000000", alpha=0.07, lw=0)
bx.axhspan(-0.6, 0.1, color="#000000", alpha=0.0)
bx.axhline(0.1, color=style.EPSC, lw=0.8, ls=(0, (3, 2)))
bx.text(3.45, 0.1 * 1.15, "ε", fontsize=7, color=style.INK2, ha="right", va="bottom")
bx.axhline(0, color=style.GRID, lw=0.6, zorder=0)
bx.set_ylim(-0.6, TOP * 6)
yt = [-0.5, 0, 0.1, 1, 10, 100, TOP]
bx.yaxis.set_major_locator(FixedLocator(yt)); bx.yaxis.set_major_formatter(FixedFormatter(["−0.5", "0", "0.1", "1", "10", "100", "controller\nfails"]))
bx.yaxis.set_minor_locator(NullLocator())
bx.set_xticks(range(len(cols))); bx.set_xticklabels([c[1] for c in cols], fontsize=7); bx.tick_params(axis="x", length=0)
bx.set_xlim(-0.55, 3.55)
bx.set_ylabel("step-LQR regret vs $M^*$ (signed)")
style.panel(bx, "b", "what the controller sees")

# (c) held-out prediction cost, aug relative to base
cx = axs[2]
rel = np.array([held[s][1] / held[s][0] for s in SEEDS])
for s, v in zip(SEEDS, rel):
    cx.plot([0, 1], [1, v], color=style.INK2, lw=0.5, alpha=0.6)
cx.scatter(np.zeros(20), np.ones(20), s=7, color=C_RAW, zorder=3)
cx.scatter(np.ones(20), rel, s=7, color=C_AUG, zorder=3)
cx.set_xticks([0, 1]); cx.set_xticklabels(["base\nclass", "+ $Y_{uv}$,\n$N_{ur}$"], fontsize=7); cx.tick_params(axis="x", length=0)
cx.set_xlim(-0.4, 1.4); cx.set_ylim(0.9, 1.1)
cx.yaxis.set_major_locator(FixedLocator([0.9, 0.95, 1.0, 1.05, 1.1]))
cx.yaxis.set_major_formatter(FixedFormatter(["0.90", "0.95", "1.00", "1.05", "1.10"]))
cx.set_ylabel("held-out prediction cost\n(relative to base class)")
cx.text(0.5, 1.085, f"median gain {100 * adq['median_rel_gain']:.1f} %\nsignificant on {adq['k']}/20",
        ha="center", va="top", fontsize=7, color=style.INK)
style.panel(cx, "c", "what prediction sees")
fig.savefig("fig_bestfit.pdf", bbox_inches="tight", pad_inches=0.02)

prov = ["fig_bestfit.pdf  (make_fig_bestfit.py)",
        "truth: T3 CFD-anchored ROV (hydroid.truth.t3_rov, tier F1b:crossflow=0), seeds 400-419, pool18x12.",
        f"(a) {HERE}/derived/bestfit_cards_s<seed>.json, recomputed by compute_bestfit_cards.py with the repo's own P3-T3 code "
        "(design.run.Cell -> p_star = 'oracle_mask' base-class LS fit on 20000 noise-free truth samples; design.model.sanitize; "
        "p3t3.aug_view + fit.fit_ls as p3t3.run_struct). Asserted: per-seed kr_min and #kr<0 equal "
        f"{SRC['p3_proj']} admissibility_raw.oracle_mask (the cards that were evaluated in closed loop).",
        f"    kr/kf medians: " + ", ".join(f"{k} {np.median(v):.3f} (min {v.min():.3f})" for k, v in ratio.items()),
        f"(b) per-seed step-LQR costs from cluster artifacts {CL}/hydroid-p3t3struct-{{1,2}} (oracle, oracle_mask, oracle_mask_aug) "
        f"and {CL}/hydroid-p3t3proj-2 (oracle_mask_min, oracle_mask_san, prior_min); regret = (J - J_M*)/mean(J_M*) as p3t3.struct_analyze. "
        f"Asserted equal to {SRC['p3_struct']} floors (raw finite mean 7.497, 10/20 non-finite; aug -0.112) and {SRC['p3_proj']} (min 29.56, san -0.220).",
        "    per model: " + "; ".join(f"{k}: n_div {int(np.isnan(v).sum())}, median {np.nanmedian(v):.3f}, mean(finite) {np.nanmean(v):.3f}, n<=0.1 {int((v <= 0.1).sum())}" for k, v in REG.items()),
        f"(c) held-out (last 30 % of protocol_ls data) cost cal_cost base vs aug from cluster struct_s<seed>.json adequacy "
        "(models fitted on the first 70 % of the finite protocol_ls data, NOT the noise-free oracle data of (a)/(b)); "
        f"median rel gain {adq['median_rel_gain']:.4f}, flagged {adq['k']}/20 (asserted vs struct_t3.json adequacy.power_base_vs_aug).",
        "    per-seed aug/base held-out cost: " + ", ".join(f"{s}:{v:.4f}" for s, v in zip(SEEDS, rel))]
write_prov("fig_bestfit_provenance.txt", prov)
print("\n".join(prov[3:4] + prov[5:6]))
