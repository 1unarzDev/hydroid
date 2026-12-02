"""fig_fragile_app (appendix, figure*): regret after first reaching eps, aligned at the crossing, hysteresis rule.
Stored Q2-F1B (F1b 0-19), C2B (F1b 200-219) and P3-T3 exploratory (T3 400-419) runs, t <= 900 s (REV-LOCAL rule)."""
import numpy as np, matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
import style
from common import load_csv_runs, jload, SRC, write_prov

style.setup()
SETS = {"F1b 0–19": "q2_regret", "F1b 200–219": "c2b_regret", "T3 400–419": "t3x_regret"}
RUNS = {k: load_csv_runs(v) for k, v in SETS.items()}
P = jload("stored")["drift_pooled"]; D = jload("stored")["drift"]


def drift(t, r, e, hyst=1.5, nconsec=2):   # = REV-LOCAL/scripts/stored.py drift_one
    k = next((i for i, x in enumerate(r) if x <= e), None)
    if k is None:
        return None
    post = r[k + 1:]
    run, hy = 0, False
    for a in post > hyst * e:
        run = run + 1 if a else 0
        if run >= nconsec:
            hy = True; break
    return dict(k=k, hyst=hy, single=bool(np.any(post > e)), final=bool(r[-1] <= e))


def aligned(ax, arm, e, ylim, yt):
    col = style.ARM[arm][1]
    n = dict(cr=0, hy=0, si=0, fin=0, runs=0, per_set={})
    for name, R in RUNS.items():
        ps = [0, 0]
        for (a, s), (t, r) in R.items():
            if a != arm:
                continue
            n["runs"] += 1
            d = drift(t, r, e)
            if d is None:
                continue
            n["cr"] += 1; n["hy"] += d["hyst"]; n["si"] += d["single"]; n["fin"] += d["final"]
            ps[0] += 1; ps[1] += d["hyst"]
            tt = np.r_[t[d["k"]:], 900.0] - t[d["k"]]
            ax.step(tt, np.clip(r[d["k"]:].tolist() + [r[-1]], ylim[0], ylim[1]) / 1.0 / e, where="post", color=col,
                    lw=0.8 if d["hyst"] else 0.6, alpha=0.9 if d["hyst"] else 0.3, zorder=3 if d["hyst"] else 2)
        n["per_set"][name] = tuple(ps)
    ax.axhspan(1.0, 1.5, color="#000000", alpha=0.06, lw=0, zorder=0)
    ax.axhline(1.0, color=style.EPSC, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.axhline(1.5, color=style.EPSC, lw=0.6, ls=(0, (1, 1.5)), zorder=1)
    ax.set_yscale("log"); ax.set_ylim(ylim[0] / e, ylim[1] / e)
    ax.yaxis.set_major_locator(FixedLocator(yt)); ax.yaxis.set_major_formatter(FixedFormatter([f"{v:g}" for v in yt]))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(0, 700); ax.set_xlabel("pool time since first reaching ε (s)")
    return n


fig, axs = plt.subplots(1, 4, figsize=(style.COL2, 2.2), gridspec_kw=dict(width_ratios=[1, 0.72, 1, 0.72], wspace=0.12))
nA = aligned(axs[0], "ceiling_ttr", 0.1, (0.03, 2.0), [0.5, 1, 1.5, 2, 5, 10, 20])
nB = aligned(axs[2], "protocol_ls", 0.2, (0.08, 0.4), [0.5, 1, 1.5])
assert (nA["cr"], nA["hy"], nA["si"]) == (P["ceiling_ttr"]["0.1"]["n_crossed"], P["ceiling_ttr"]["0.1"]["n_hyst"], P["ceiling_ttr"]["0.1"]["n_single"])
assert (nB["cr"], nB["hy"], nB["si"]) == (P["protocol_ls"]["0.2"]["n_crossed"], P["protocol_ls"]["0.2"]["n_hyst"], P["protocol_ls"]["0.2"]["n_single"])
axs[0].set_ylabel("regret / ε")
style.panel(axs[0], "a", "Clairvoyant planner loses readiness (ε = 0.1)")
style.panel(axs[2], "b", "Tuned protocol stays within 1.5ε (ε = 0.2)")
for tx, n, e in ((axs[1], nA, 0.1), (axs[3], nB, 0.2)):
    tx.axis("off")
    lines = [("runs reaching ε", f"{n['cr']}/{n['runs']}"), ("lost (hysteresis)", f"{n['hy']}/{n['cr']}"),
             ("lost (single checkpt)", f"{n['si']}/{n['cr']}"), ("ready at 900 s", f"{n['fin']}/{n['cr']}"), ("", ""),
             ("hysteresis loss by set:", "")]
    lines += [(f"  {k}", f"{v[1]}/{v[0]}" if v[0] else "–") for k, v in n["per_set"].items()]
    for i, (a, b) in enumerate(lines):
        tx.text(0.1, 0.95 - i * 0.105, a, transform=tx.transAxes, fontsize=7, va="top", ha="left", color=style.INK)
        tx.text(1.08, 0.95 - i * 0.105, b, transform=tx.transAxes, fontsize=7, va="top", ha="right", color=style.INK)
fig.savefig("fig_fragile_app.pdf", bbox_inches="tight", pad_inches=0.02)
write_prov("fig_fragile_app_provenance.txt", [
    "fig_fragile_app.pdf  (make_fig_fragile_app.py), appendix figure* 7.16 in",
    "inputs: " + ", ".join(SRC[v] for v in SETS.values()) + " (column lqr, t <= 900 s)",
    f"        {SRC['stored']} drift_pooled (counts asserted equal)",
    "hysteresis loss = regret > 1.5 eps on >= 2 consecutive checkpoints after first crossing (primary); single = any later checkpoint > eps (secondary).",
    "traces: regret/eps from the crossing checkpoint to 900 s, step-hold; dark = hysteresis loss, light = not; values clipped to the axis range for display.",
    f"(a) clairvoyant eps 0.1: {nA}", f"(b) protocol eps 0.2: {nB}",
])
print(nA, nB)
