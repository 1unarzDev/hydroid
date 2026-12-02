"""Shared style for the RESULTS figures (figs/data).

Arm palette (round 2): Okabe-Ito (colour-blind safe), defined here because figs/method/PALETTE.md did not
exist when these figures were started (2026-12-02). Chromatic slots validated with the dataviz
validator (light surface): lightness / chroma / normal-vision pass; worst all-pairs CVD dE 7.6
(D-opt vs multisine, deutan) -> every arm is also given a distinct line style + direct label.
Neutrals are deliberate: ceiling (clairvoyant reference) = near-black dashed, prior only = grey dotted.
figs/method/PALETTE.md (semantic roles, appeared later) is used for role colours in fig_bestfit
(true vehicle orange, prior/projection green, raw grey); the per-arm colours below are the data-figure arm key.
"""
import matplotlib as mpl

ARM = {
    # key: (legend label, colour, linestyle); markers in MK. Final mapping (round 2), mirrored in figs/method/PALETTE.md
    "ceiling_ttr": ("clairvoyant planner", "#1A1A1A", (0, (4, 1.6))),
    "protocol_ls": ("tuned protocol", "#0072B2", "-"),
    "c2":          ("information-greedy (C2)", "#D55E00", "-"),
    "c2_bias":     ("information-greedy (C2)", "#D55E00", "-"),
    "c2b":         ("readiness-rollout (C2b)", "#CC79A7", (0, (5, 1.5, 1.2, 1.5))),
    "rhD_HR":      ("D-optimal", "#56B4E9", (0, (2, 1.2))),
    "multisine":   ("multisine", "#E69F00", (0, (1, 1))),
    "prior":       ("prior only", "#8C8C8C", (0, (1, 1.5))),
}
MK = {"ceiling_ttr": "o", "protocol_ls": "s", "c2": "^", "c2_bias": "^", "c2b": "D", "rhD_HR": "v", "multisine": "P",
      "prior": "x"}
SHORT = {"ceiling_ttr": "clairvoyant", "protocol_ls": "protocol", "c2": "C2", "c2_bias": "C2", "c2b": "C2b",
         "rhD_HR": "D-opt", "multisine": "multisine", "prior": "prior"}
# identifier-variant / role colours (bestfit, clamp)
ROLE = {
    "truth": "#1A1A1A",        # true vehicle: near-black, hollow stars; hatched where it is an area
    "raw": "#5A5A5A",          # raw least squares (best fit, wrong class)
    "min": "#A8A8A8",          # minimal admissibility projection
    "bounded": "#009E73",      # prior-informed bounds P (green)
    "aug": "#56B4E9",          # augmented class +Y_uv, N_ur (sky blue)
    "prior": "#8C8C8C",        # prior card
    "fail": "#E6E6E6",         # 'failed' band
}
EPS_LABEL = "ε = 0.1 (ready)"

INK = "#222222"       # text
INK2 = "#555555"      # secondary text
GRID = "#E3E3E3"
EPSC = "#7A7A7A"      # epsilon reference lines

COL1 = 3.5    # IEEE column width (in)
COL2 = 7.16   # IEEE page width (in)


def setup():
    mpl.rcParams.update({
        "font.family": ["Noto Sans", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "font.size": 7.5,
        "axes.titlesize": 8,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.edgecolor": "#444444",
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": "#444444",
        "ytick.color": "#444444",
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "lines.linewidth": 1.3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "figure.dpi": 100,
        "legend.frameon": False,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
    })


def panel(ax, letter, title=None):
    """Bold panel letter + optional plain title, left-aligned above the axes."""
    t = f"({letter})" + (f" {title}" if title else "")
    ax.set_title(t, fontsize=7.5, fontweight="bold", loc="left", pad=3)


def eps_line(ax, y, label=None, x=None, **kw):
    ax.axhline(y, color=EPSC, lw=0.7, ls=(0, (3, 2)), zorder=1)
    if label:
        ax.text(x if x is not None else 1.0, y, label, transform=ax.get_yaxis_transform() if x is None else ax.transData,
                ha="right", va="bottom", fontsize=7, color=INK2, **kw)


def eps_ready(ax, x, y=0.1, ha="right", text=None, xycoords="data"):
    """Identical epsilon line + label everywhere: dashed 0.8 pt grey, label just above the line."""
    ax.axhline(y, color=EPSC, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.annotate(text or EPS_LABEL, (x, y), xycoords=xycoords, xytext=(0, 1.2), textcoords="offset points",
                ha=ha, va="bottom", fontsize=7, color=INK2)
