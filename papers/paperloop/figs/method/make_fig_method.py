"""Fig. 2 (method overview) for the hydroid paper.

Reproducible: ~/.cache/hydroid-venv/bin/python make_fig_method.py  ->  fig_method.pdf (vector, Type-42 fonts)
All geometry is in inches on a 7.16-in (IEEE figure*) canvas so font sizes are true print sizes.
Palette: PALETTE.md (the same hex codes are defined once below in PAL).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import (Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle,  # noqa: E402
                                Ellipse)

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------- palette (keep in sync with PALETTE.md)
PAL = dict(
    model="#0F5A9C",       # identifier's model class: everything computable from the model (dark blue)
    model_tint="#E4EEF8",
    true="#2E2E2E",        # the TRUE out-of-class vehicle and anything measured on it (near-black + hatch)
    true_dark="#2E2E2E",   # text/lines on the true side
    true_tint="#EDEDED",
    true_hatch="#7A7A7A",
    prior="#009E73",       # prior information and the prior-informed bounds P (bluish green)
    decision="#3A3A3A",    # decision-variable badges (neutral dark grey, white numerals)
    thesis="#B2182B",      # the single thesis mark: in-class criterion used as proxy for R (dark red, nowhere else)
    oracle="#6E6E6E",      # oracle-data reference M* (grey: not available to any method)
    ink="#1A1A1A",
    muted="#5A5A5A",
)

W, H = 7.16, 4.02
FS = 7.0          # body text (minimum allowed at print size)
FS_T = 8.0        # stage titles
FS_B = 8.0        # band titles

plt.rcParams.update({
    "font.family": "Noto Sans",
    "mathtext.fontset": "stixsans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": FS,
    "hatch.linewidth": 0.5,
})


# ---------------------------------------------------------------- helpers
def box(ax, x, y, w, h, fc, ec, lw=0.8, r=0.06, ls="-", z=2, hatch=None, alpha=1.0):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls,
                       zorder=z, hatch=hatch, alpha=alpha)
    ax.add_patch(p)
    return p


def txt(ax, x, y, s, fs=FS, c=None, ha="center", va="center", w="normal", z=6, style="normal", **kw):
    return ax.text(x, y, s, fontsize=fs, color=c or PAL["ink"], ha=ha, va=va, fontweight=w, zorder=z,
                   fontstyle=style, **kw)


def arrow(ax, p0, p1, c=None, lw=1.1, ms=7, style="-|>", ls="-", rad=0.0, z=5, shrinkA=0, shrinkB=0):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=c or PAL["ink"], lw=lw, ls=ls,
                        connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=shrinkA, shrinkB=shrinkB,
                        capstyle="butt", joinstyle="miter")
    ax.add_patch(a)
    return a


def badge(ax, x, y, n, r=0.075):
    ax.add_patch(Circle((x, y), r, fc=PAL["decision"], ec="none", zorder=8))
    txt(ax, x, y - 0.004, str(n), fs=FS, w="bold", z=9, c="white")


# --- icons (top-view silhouettes, drawn in a local frame then placed) --------------------------------
def _place(pts, x, y, s, ang=0.0):
    pts = np.asarray(pts, float)
    c, sn = np.cos(ang), np.sin(ang)
    R = np.array([[c, -sn], [sn, c]])
    return pts @ R.T * s + [x, y]


def icon_rov(ax, x, y, s=0.16, ang=0.0, ec=None, fc="white", z=7):
    ec = ec or PAL["ink"]
    frame = [(-1, -0.75), (1, -0.75), (1, 0.75), (-1, 0.75)]
    ax.add_patch(Polygon(_place(frame, x, y, s, ang), closed=True, fc=fc, ec=ec, lw=0.7, zorder=z))
    tube = [(-0.75, -0.22), (0.85, -0.22), (0.95, 0), (0.85, 0.22), (-0.75, 0.22)]
    ax.add_patch(Polygon(_place(tube, x, y, s, ang), closed=True, fc=ec, ec=ec, lw=0.4, zorder=z + 0.1))
    for cx, cy in [(-0.72, -0.5), (0.72, -0.5), (-0.72, 0.5), (0.72, 0.5)]:
        px, py = _place([(cx, cy)], x, y, s, ang)[0]
        ax.add_patch(Circle((px, py), 0.2 * s, fc="white", ec=ec, lw=0.5, zorder=z + 0.2))


def icon_torpedo(ax, x, y, s=0.16, ang=0.0, ec=None, fc="white", z=7):
    ec = ec or PAL["ink"]
    t = np.linspace(0, 2 * np.pi, 60)
    body = np.c_[1.25 * np.cos(t), 0.26 * np.sin(t)]
    body[:, 0] = np.where(body[:, 0] < 0, body[:, 0] * 1.0, body[:, 0])
    ax.add_patch(Polygon(_place(body, x, y, s, ang), closed=True, fc=fc, ec=ec, lw=0.7, zorder=z))
    for sg in (1, -1):
        fin = [(-1.0, 0.18 * sg), (-1.35, 0.55 * sg), (-1.2, 0.12 * sg)]
        ax.add_patch(Polygon(_place(fin, x, y, s, ang), closed=True, fc=ec, ec=ec, lw=0.4, zorder=z))


def icon_cat(ax, x, y, s=0.16, ang=0.0, ec=None, fc="white", z=7):
    ec = ec or PAL["ink"]
    t = np.linspace(0, 2 * np.pi, 50)
    for sg in (1, -1):
        hull = np.c_[1.15 * np.cos(t), 0.17 * np.sin(t) + 0.55 * sg]
        ax.add_patch(Polygon(_place(hull, x, y, s, ang), closed=True, fc=fc, ec=ec, lw=0.7, zorder=z))
    deck = [(-0.45, -0.45), (0.45, -0.45), (0.45, 0.45), (-0.45, 0.45)]
    ax.add_patch(Polygon(_place(deck, x, y, s, ang), closed=True, fc=ec, ec=ec, lw=0.4, zorder=z - 0.1))


def icon_card(ax, x, y, w, h, ec, fc="white", lines=3, z=6, lw=0.8):
    f = 0.22 * min(w, h)
    pts = [(x, y), (x + w, y), (x + w, y + h - f), (x + w - f, y + h), (x, y + h)]
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=lw, zorder=z))
    ax.add_patch(Polygon([(x + w - f, y + h), (x + w - f, y + h - f), (x + w, y + h - f)], closed=True, fc=ec,
                         ec=ec, lw=0.4, zorder=z + 0.1))
    for i in range(lines):
        yy = y + h * (0.72 - 0.2 * i)
        ax.plot([x + 0.12 * w, x + (0.78 if i == 0 else 0.62) * w], [yy, yy], color=ec, lw=0.6, zorder=z + 0.2)


def trace(ax, x0, x1, y, amp, seed=3, c=None, lw=0.7, z=6):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, 220)
    sig = 0.55 * np.sin(2 * np.pi * 3.1 * t) + 0.35 * np.sin(2 * np.pi * 7.3 * t + 1) + 0.12 * rng.standard_normal(t.size)
    ax.plot(x0 + (x1 - x0) * t, y + amp * sig, color=c or PAL["ink"], lw=lw, zorder=z, solid_joinstyle="round")


# ---------------------------------------------------------------- figure
def decision_line(ax, x, y, n, s):
    badge(ax, x + 0.075, y, n)
    txt(ax, x + 0.18, y, s, fs=FS, ha="left", style="italic")


def hatch_over(ax, x, y, w, h, r=0.08, alpha=0.45, z=0.5):
    box(ax, x, y, w, h, "none", PAL["true_hatch"], lw=0, r=r, z=z, hatch="////", alpha=alpha)


def build(out: Path):
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    MH, MS = r"\hat{\mathcal{M}}", r"\mathcal{M}^\star"

    # ---- bands -------------------------------------------------------------------------------------------------
    XL, XR = 0.04, 5.52
    yT0, yT1 = 0.04, 1.30          # true-vehicle band
    yM0, yM1 = 1.66, H - 0.04      # model-class band
    box(ax, XL, yM0, XR - XL, yM1 - yM0, PAL["model_tint"], PAL["model"], lw=0.9, r=0.08, z=0)
    box(ax, XL, yT0, XR - XL, yT1 - yT0, PAL["true_tint"], PAL["true"], lw=1.6, r=0.08, z=0)
    hatch_over(ax, XL, yT0, XR - XL, yT1 - yT0)

    txt(ax, 1.22, yM1 - 0.12, "INSIDE THE IDENTIFIER'S MODEL CLASS", fs=FS_B, c=PAL["model"], ha="left", w="bold")
    txt(ax, 3.80, yM1 - 0.12, "what the method can compute", fs=FS, c=PAL["model"], ha="left", style="italic")
    txt(ax, XL + 0.10, yT0 + 0.11, r"THE TRUE VEHICLE $\mathbf{f_v}$", fs=FS_B, c=PAL["true_dark"], ha="left",
        w="bold", z=8, bbox=dict(fc=PAL["true_tint"], ec="none", pad=0.6))
    txt(ax, XL + 1.36, yT0 + 0.11, "out of class: seen only through data and closed-loop cost", fs=FS,
        c=PAL["true_dark"], ha="left", style="italic", z=8, bbox=dict(fc=PAL["true_tint"], ec="none", pad=0.6))

    # ---- stages (top band) -------------------------------------------------------------------------------------
    yS0, yS1 = 2.54, 3.46
    hS = yS1 - yS0
    ym = yS0 + hS / 2
    stages = dict(design=(0.14, 0.98), qual=(1.24, 0.88), core=(2.24, 0.98), card=(3.34, 0.92), ctrl=(4.80, 0.66))

    def stage_box(key, title):
        x, w = stages[key]
        box(ax, x, yS0, w, hS, "white", PAL["model"], lw=0.9, r=0.05, z=2)
        txt(ax, x + w / 2, yS1 - 0.11, title, fs=FS_T, w="bold")

    # experiment design
    stage_box("design", "Experiment design")
    x, w = stages["design"]
    decision_line(ax, x + 0.03, yS1 - 0.30, 1, "what to excite")
    txt(ax, x + w / 2, yS0 + 0.12, "fixed or adaptive", fs=FS)
    gy = yS0 + 0.36
    ax.add_patch(matplotlib.patches.Arc((x + 0.18, gy), 0.18, 0.18, theta1=30, theta2=320, color=PAL["ink"], lw=0.8,
                                        zorder=6))
    arrow(ax, (x + 0.245, gy - 0.07), (x + 0.27, gy - 0.02), lw=0.8, ms=5)
    tt = np.linspace(0, 1, 80)
    ax.plot(x + 0.36 + 0.28 * tt, gy + 0.07 * (np.sin(2 * np.pi * 2 * tt) + 0.5 * np.sin(2 * np.pi * 5 * tt)),
            color=PAL["ink"], lw=0.8, zorder=6)
    arrow(ax, (x + 0.72, gy + 0.04), (x + 0.90, gy + 0.04), lw=0.8, ms=5)
    arrow(ax, (x + 0.90, gy - 0.04), (x + 0.72, gy - 0.04), lw=0.8, ms=5)

    # qualification
    stage_box("qual", "Qualification")
    x, w = stages["qual"]
    decision_line(ax, x + 0.02, yS1 - 0.30, 2, "which data")
    sx = x + 0.07
    segw = (w - 0.14) / 3
    for i, fc in enumerate(["white", "#D9D9D9", "#8C8C8C"]):
        ax.add_patch(Rectangle((sx + i * segw, yS0 + 0.25), segw, 0.22, fc=fc, ec=PAL["ink"], lw=0.5, zorder=5))
        trace(ax, sx + i * segw + 0.02, sx + (i + 1) * segw - 0.02, yS0 + 0.36, 0.06, seed=i, lw=0.5)
    txt(ax, x + w / 2, yS0 + 0.11, "use · weight · reject", fs=FS)

    # estimation core
    stage_box("core", "Estimation core")
    x, w = stages["core"]
    txt(ax, x + w / 2, yS1 - 0.32, r"$\phi = M^{-1}[\,\Theta \mid \mathrm{gains}\,]$", fs=8.5, c=PAL["model"])
    txt(ax, x + w / 2, yS1 - 0.52, "scale-free ratios", fs=FS)
    txt(ax, x + w / 2, yS1 - 0.65, "output error", fs=FS)
    txt(ax, x + w / 2, yS1 - 0.78, "no DVL, one code path", fs=FS)

    # model card
    stage_box("card", "Model card")
    x, w = stages["card"]
    decision_line(ax, x + 0.02, yS1 - 0.30, 3, "which structure")
    icon_card(ax, x + 0.10, yS0 + 0.12, 0.22, 0.30, PAL["model"])
    txt(ax, x + 0.40, yS0 + 0.36, rf"${MH}$", fs=10, ha="left", c=PAL["model"])
    txt(ax, x + 0.40, yS0 + 0.18, "+ posterior", fs=FS, ha="left")

    # prior-informed bounds P: its own node between card and controller (double ring = grayscale cue)
    nx = (stages["card"][0] + stages["card"][1] + stages["ctrl"][0]) / 2
    ax.add_patch(Circle((nx, ym), 0.165, fc="white", ec=PAL["prior"], lw=1.3, zorder=6))
    ax.add_patch(Circle((nx, ym), 0.125, fc="white", ec=PAL["prior"], lw=0.7, zorder=6))
    txt(ax, nx, ym, r"$\mathcal{P}$", fs=10, c=PAL["prior"], z=7)
    for k, l in enumerate(["prior-", "informed", "bounds"]):
        txt(ax, nx, ym - 0.25 - 0.115 * k, l, fs=FS, c=PAL["prior"], w="bold")

    # controller
    stage_box("ctrl", "Controller")
    x, w = stages["ctrl"]
    txt(ax, x + w / 2, yS1 - 0.29, "LQR / MPC", fs=FS)
    box(ax, x + 0.08, yS0 + 0.27, w - 0.16, 0.28, PAL["model_tint"], PAL["model"], lw=0.8, r=0.03, z=4)
    txt(ax, x + w / 2, yS0 + 0.41, rf"$K({MH})$", fs=9, c=PAL["model"])
    txt(ax, x + w / 2, yS0 + 0.12, "fixed recipe", fs=FS)

    def right(k):
        return stages[k][0] + stages[k][1]

    for a, b in [("qual", "core"), ("core", "card")]:
        arrow(ax, (right(a) + 0.02, ym), (stages[b][0] - 0.02, ym), lw=1.2, ms=8)
    arrow(ax, (right("card") + 0.02, ym), (nx - 0.175, ym), lw=1.2, ms=8)
    arrow(ax, (nx + 0.175, ym), (stages["ctrl"][0] - 0.02, ym), lw=1.2, ms=8)

    # prior card (top-left) -> design and -> P, along the top lane (no crossings)
    pcx, pcy = 0.16, yM1 - 0.34
    icon_card(ax, pcx, pcy, 0.19, 0.25, PAL["prior"], lines=2)
    txt(ax, pcx + 0.26, yM1 - 0.12, "prior card", fs=FS_T, c=PAL["prior"], ha="left", w="bold")
    yg = yM1 - 0.27
    ax.plot([pcx + 0.19, nx, nx], [yg, yg, ym + 0.20], color=PAL["prior"], lw=1.1, zorder=4,
            solid_joinstyle="miter")
    arrow(ax, (nx, ym + 0.30), (nx, ym + 0.175), lw=1.1, ms=7, c=PAL["prior"])
    arrow(ax, (pcx + 0.095, pcy - 0.01), (pcx + 0.095, yS1 + 0.01), lw=1.1, ms=7, c=PAL["prior"])

    # loop-back (when to stop) on its own lane, line broken around its label
    xa = stages["card"][0] + stages["card"][1] / 2
    xb = stages["design"][0] + 0.78
    yl = yS1 + 0.11
    lab0, lab1 = 1.40, 3.42
    ax.plot([xa, xa, lab1 + 0.04], [yS1, yl, yl], color=PAL["ink"], lw=1.0, zorder=4, solid_joinstyle="miter")
    ax.plot([lab0 - 0.04, xb], [yl, yl], color=PAL["ink"], lw=1.0, zorder=4)
    arrow(ax, (xb, yl + 0.005), (xb, yS1 + 0.01), lw=1.0, ms=7)
    decision_line(ax, lab0, yl, 4, "when to stop")
    txt(ax, lab0 + 0.85, yl, r"(not ready $\rightarrow$ more water)", fs=FS, ha="left", c=PAL["muted"])

    # ---- in-class criteria panel -------------------------------------------------------------------------------
    cx0, cx1 = 2.24, 5.20
    cy0, cy1 = 1.76, 2.40
    box(ax, cx0, cy0, cx1 - cx0, cy1 - cy0, "white", PAL["model"], lw=0.8, r=0.05, z=2, ls=(0, (3, 1.5)))
    txt(ax, cx0 + 0.08, cy1 - 0.11, "In-class criteria", fs=FS_T, w="bold", ha="left", c=PAL["model"])
    txt(ax, cx1 - 0.08, cy1 - 0.11, "computable; badge = which decision uses it", fs=FS, ha="right",
        c=PAL["muted"], style="italic")
    # badges per criterion (C2: information, C2b: in-class predicted regret -> 1; qualification checks + mining by
    # posterior trace -> 2; prediction-based structure choice -> 3; C4 stopping: Sigma-ellipsoid through H_R and
    # capacity-bound verdicts -> 4)
    chips = [[("fit residual", [2, 3]), (r"$\Sigma$, FIM", [2, 4])],
             [("in-class pred. regret", [1, 4]), ("information bound", [1, 4])]]
    cw = (cx1 - cx0 - 0.11) / 2
    for r_, row in enumerate(chips):
        xx = cx0 + 0.04
        for lab, ns in row:
            yy = cy1 - 0.36 - r_ * 0.21
            box(ax, xx, yy - 0.085, cw, 0.17, PAL["model_tint"], PAL["model"], lw=0.5, r=0.08, z=3)
            txt(ax, xx + 0.08, yy, lab, fs=FS, c=PAL["model"], ha="left")
            for k, n in enumerate(ns[::-1]):
                badge(ax, xx + cw - 0.09 - 0.14 * k, yy, n, r=0.062)
            xx += cw + 0.03

    # ---- true band -----------------------------------------------------------------------------------------------
    poolx, pooly, poolw, poolh = 0.14, 0.30, 0.98, 0.88
    ax.add_patch(Rectangle((poolx, pooly), poolw, poolh, fc="white", ec=PAL["true_dark"], lw=1.0, zorder=3))
    ax.add_patch(Rectangle((poolx + 0.05, pooly + 0.05), poolw - 0.10, poolh - 0.10, fc="none", ec=PAL["muted"],
                           lw=0.4, ls=(0, (2, 2)), zorder=3))
    tt = np.linspace(0, 2 * np.pi, 120)
    ax.plot(poolx + poolw / 2 + 0.30 * np.sin(tt), pooly + 0.38 + 0.18 * np.sin(2 * tt), color=PAL["muted"], lw=0.9,
            zorder=4, ls=(0, (3, 1.5)))
    icon_rov(ax, poolx + 0.19, pooly + 0.40, s=0.075)
    icon_cat(ax, poolx + 0.76, pooly + 0.55, s=0.085, ang=0.3)
    icon_torpedo(ax, poolx + 0.52, pooly + 0.15, s=0.085, ang=-0.1)
    txt(ax, poolx + 0.07, pooly + poolh - 0.11, "vehicle + arena", fs=FS, c=PAL["true_dark"], ha="left", w="bold",
        z=8, bbox=dict(fc="white", ec="none", pad=0.5))

    dx = 1.24
    txt(ax, dx, 1.12, "Data", fs=FS_T, w="bold", ha="left")
    trace(ax, dx + 0.40, dx + 0.90, 1.11, 0.05, seed=7, c=PAL["true_dark"], lw=0.7)
    for k, l in enumerate(["autonomous", "human driver", "fixed logs"]):
        txt(ax, dx, 0.92 - 0.14 * k, "•  " + l, fs=FS, ha="left")
    txt(ax, dx, 0.46, "pose + IMU, no DVL", fs=FS, ha="left", c=PAL["muted"])

    rx, rw = 2.24, 3.22
    ry0, ry1 = 0.30, 1.20
    box(ax, rx, ry0, rw, ry1 - ry0, "white", PAL["true_dark"], lw=1.2, r=0.05, z=2)
    txt(ax, rx + 0.08, ry1 - 0.12, "Closed-loop regret on the true vehicle", fs=FS_T, w="bold", ha="left",
        c=PAL["true_dark"])
    txt(ax, rx + 0.08, ry1 - 0.38,
        rf"$R({MH})=\sum_\tau w_\tau\,\left[\,J_\tau(K({MH});f_v)\,/\,J_\tau(K({MS});f_v)-1\,\right]^+$",
        fs=8.5, ha="left")
    txt(ax, rx + 0.08, ry1 - 0.62, r"control-ready if $R\leq\varepsilon=0.10$;", fs=FS, ha="left")
    txt(ax, rx + 0.08, ry1 - 0.76, "TTR = water time to ready", fs=FS, ha="left")
    icon_card(ax, rx + 1.98, ry0 + 0.10, 0.17, 0.21, PAL["oracle"], lines=2)
    txt(ax, rx + 2.21, ry0 + 0.25, rf"${MS}$: oracle-data", fs=FS, ha="left", c=PAL["oracle"])
    txt(ax, rx + 2.21, ry0 + 0.13, "model, unobservable", fs=FS, ha="left", c=PAL["oracle"])

    # ---- cross-band arrows -------------------------------------------------------------------------------------
    ymid = (yT1 + yM0) / 2
    xc = stages["design"][0] + 0.56
    arrow(ax, (xc, yS0 - 0.02), (xc, pooly + poolh + 0.02), lw=1.3, ms=8)
    txt(ax, xc + 0.05, ymid, r"commands $u$", fs=FS, ha="left", style="italic")
    xq = dx + 0.65
    arrow(ax, (xq, 1.19), (xq, yS0 - 0.02), lw=1.3, ms=8)
    txt(ax, xq - 0.05, ymid, "data $y$", fs=FS, ha="right", style="italic")
    xk = stages["ctrl"][0] + stages["ctrl"][1] - 0.12
    arrow(ax, (xk, yS0 - 0.02), (xk, ry1 + 0.02), lw=1.3, ms=8)
    txt(ax, xk - 0.05, ymid, "deploy", fs=FS, ha="right", style="italic")

    # THE THESIS MARK: in-class criteria used as a proxy for R -- thick dark-red arrow with a "not equal" disc
    xs = 4.05
    arrow(ax, (xs, cy0 - 0.01), (xs, ry1 + 0.01), lw=2.6, ms=13, c=PAL["thesis"], z=7)
    ax.add_patch(Circle((xs, ymid), 0.105, fc="white", ec=PAL["thesis"], lw=1.6, zorder=8))
    txt(ax, xs, ymid - 0.005, r"$\neq$", fs=11, c=PAL["thesis"], w="bold", z=9)
    txt(ax, xs - 0.16, ymid + 0.075, r"used as a proxy for $R$:", fs=FS, ha="right", c=PAL["thesis"],
        style="italic")
    txt(ax, xs - 0.16, ymid - 0.075, "wrong under model-form error", fs=FS_T, ha="right", c=PAL["thesis"],
        w="bold")

    # ---- evaluation ladder -------------------------------------------------------------------------------------
    lx0 = 5.60
    txt(ax, lx0, H - 0.16, r"Truth tiers for $f_v$", fs=FS_T, w="bold", ha="left")
    tiers = [("F1", ["in-class", "development only"], False, PAL["model_tint"], PAL["model"], (0, (3, 1.5)),
              PAL["ink"]),
             ("F1b", ["out-of-class gate", "+ unmodelled effects"], True, "#E3E3E3", PAL["true"], "-", PAL["ink"]),
             ("T3", ["CFD-anchored ROV", "RANS k-ω SST"], True, "#BDBDBD", PAL["true"], "-", PAL["ink"]),
             ("T4", ["real BlueROV2 logs", "D1 tank, D2 Heavy"], False, "#4A4A4A", PAL["true"], "-", "white")]
    base = 0.06
    sh = (H - 0.40 - base) / 4
    bw = 1.20
    for i, (name, lines, main, fc, ec, ls, tc) in enumerate(tiers):
        yy = base + i * sh
        x0 = lx0 + 0.16 + 0.055 * i
        box(ax, x0, yy, bw, sh - 0.07, fc, ec, lw=0.9, r=0.04, z=3, ls=ls)
        if i > 0:
            hatch_over(ax, x0, yy, bw, sh - 0.07, r=0.04, alpha=0.30 if i < 3 else 0.0, z=3.5)
        txt(ax, x0 + 0.07, yy + sh - 0.22, name, fs=9, w="bold", ha="left", c=tc,
            bbox=None if i == 3 else dict(fc=fc, ec="none", pad=0.4))
        for k, l in enumerate(lines):
            txt(ax, x0 + 0.07, yy + sh - 0.40 - 0.13 * k, l, fs=FS, ha="left", c=tc,
                bbox=None if i == 3 else dict(fc=fc, ec="none", pad=0.4))
        if main:
            txt(ax, x0 + bw - 0.07, yy + sh - 0.22, "main results", fs=FS, ha="right", style="italic", w="bold",
                c=PAL["ink"], bbox=dict(fc="white", ec=PAL["ink"], lw=0.5, boxstyle="round,pad=0.18"))
    arrow(ax, (lx0 + 0.07, base), (lx0 + 0.07, base + 4 * sh - 0.07), lw=0.9, ms=6, c=PAL["muted"])
    txt(ax, lx0 + 0.07, base + 4 * sh + 0.03, "harder", fs=FS, c=PAL["muted"], ha="left", style="italic")

    fig.savefig(out, format="pdf")
    plt.close(fig)


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "fig_method.pdf"
    build(out)
    print("wrote", out)
