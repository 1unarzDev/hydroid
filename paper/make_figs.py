"""Figures, generated tables and number macros for paper/main.tex, all from result CSVs.

    .venv/bin/python paper/make_figs.py                                   # current results/ (legacy file names)
    PAPER_RESULTS=<final>/results .venv/bin/python paper/make_figs.py     # a bench/final.py results directory

PAPER_RESULTS points every input at a bench/final.py output directory (bb_28_heldout.csv, *_ci.csv, *_paired.csv,
...). Any single input can still be redirected with PAPER_<KEY> (keys in FINAL below, upper-case), e.g.
PAPER_DETECTION=results/detection_v2.csv. Missing inputs are skipped: their tables/macros fall back to placeholders
(numbers.tex uses \\providecommand for the macros generated here, and autonums.tex is read first).

Intervals: where an input carries *_lo/*_hi columns (95 % bootstrap, bench/stats.py) or a matching *_ci.csv /
*_paired.csv, tables print "value [lo, hi]" and every macro \\X has a companion \\XCI with the interval (\\XCI = \\X
when there is none). No number in a figure or a generated table is typed by hand.

Every generated value is wrapped in \\TODOFINAL{} (coloured while the draft switch is on): until the final runs on
the method tag these are dev/current-method numbers, not paper numbers.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'
OUT = Path(__file__).resolve().parent / 'figures'
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------------------------------------- inputs
FINAL = {   # key: file name in a bench/final.py results directory
    'bags_a': 'bb_28_heldout.csv', 'bags_a_paired': 'bb_28_paired.csv',
    'bags_b': 'bb_27_heldout.csv', 'bags_b_paired': 'bb_27_paired.csv',
    'coverage': 'band_coverage_bb_28.csv', 'coverage_all': 'band_coverage_all.csv',
    'generality': 'generality.csv', 'generality_v2': 'generality_v2.csv',
    'generality_ci': 'generality_ci.csv', 'generality_paired': 'generality_paired.csv',
    'detection': 'detection.csv', 'detection_ci': 'detection_ci.csv',
    'd2': 'd2_baselines.csv', 'd2_ci': 'd2_ci.csv', 'd2_paired': 'd2_paired.csv',
    'ttr_ci': 'ttr_ci.csv', 'ttr_paired': 'ttr_paired.csv', 'm1_ci': 'm1_ci.csv',
    'quality': 'quality.csv', 'quality_ci': 'quality_ci.csv',
    'd1': 'd1_baselines.csv', 'd1_ci': 'd1_ci.csv', 'd1_paired': 'd1_paired.csv',
    'osl': 'osl.csv',
    'g2_paired': 'g2_select_paired.csv', 'g1_paired': 'g1_prior_paired.csv',
}
LEGACY = {  # key: file name in the repo's results/ before the final harness
    'bags_a': 'bb_28_heldout_ms6.0_xt1.csv', 'bags_b': 'bb_27_heldout_ms6.0_xt1.csv',
    'coverage': 'band_coverage_bb_28.csv', 'generality': 'generality.csv', 'generality_v2': 'generality_v2.csv',
    'detection': 'detection.csv', 'd2': 'd2_baselines.csv', 'osl': 'osl_baselines.csv',
}
RDIR = Path(os.environ['PAPER_RESULTS']).expanduser() if os.environ.get('PAPER_RESULTS') else None


def src(key):
    """Path of input ``key`` or None if it does not exist (env override > PAPER_RESULTS > legacy results/)."""
    env = os.environ.get(f'PAPER_{key.upper()}')
    if env:
        p = Path(env).expanduser()
    elif RDIR is not None:
        p = RDIR / FINAL[key]
    elif key in LEGACY:
        p = RES / LEGACY[key]
    else:
        p = RES / FINAL[key]
    return p if p.exists() and p.stat().st_size > 0 else None


def read(key):
    p = src(key)
    if p is None:
        return None
    d = pd.read_csv(p)
    return d if len(d) else None


USED = {}

# Palette: reference categorical slots (dataviz skill, light mode) for the two fits; greys for the trivial baselines.
C_PEM, C_EE, C_ZERO, C_CV = '#257de0', '#f47230', '#c4c4c4', '#8a8a8a'
INK, INK2 = '#191919', '#666666'
plt.rcParams.update({
    'font.family': 'serif', 'font.size': 7.5, 'axes.titlesize': 7.5, 'axes.labelsize': 7.5,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 6.8, 'axes.edgecolor': INK2,
    'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.5,
    'axes.axisbelow': True, 'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
})
COL_W = 3.45   # IEEE column width, inches

# ---------------------------------------------------------------------------------------------------------- format
macros: dict[str, str] = {}


def fin(x):
    try:
        return x is not None and np.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def f2(x, d=2):
    return f'{float(x):.{d}f}' if fin(x) else '--'


def tf(x) -> str:
    return r'\TODOFINAL{' + str(x) + '}'


def civ(v, lo=None, hi=None, d=2, bold=False, two_line=False):
    """'v [lo, hi]' (or two lines for narrow table cells); just 'v' without a finite interval."""
    s = f2(v, d)
    if bold and s != '--':
        s = r'\textbf{' + s + '}'
    if not (fin(lo) and fin(hi)):
        return s
    iv = f'[{f2(lo, d)}, {f2(hi, d)}]'
    return r'\makecell{' + s + r'\\[-1pt]{\tiny ' + iv + '}}' if two_line else f'{s} {iv}'


def mac(name, v, lo=None, hi=None, d=2):
    """Register \\name (value) and \\nameCI (value [lo, hi]). Strings are stored as given."""
    assert name.isalpha(), name
    if isinstance(v, str):
        macros[name] = v
        macros[name + 'CI'] = v
        return
    macros[name] = f2(v, d)
    macros[name + 'CI'] = civ(v, lo, hi, d)


def macint(name, v):
    assert name.isalpha(), name
    macros[name] = str(int(v)) if fin(v) else '--'


# ---------------------------------------------------------------------------------------------------------- 1. bags
MODELS = [('zero', 'hold still', C_ZERO), ('const_vel', 'const. velocity', C_CV), ('ee', 'EE', C_EE),
          ('pem', 'PEM (ours)', C_PEM)]
REGIMES = [('all', 'all'), ('spin', 'spins'), ('turn', 'turns'), ('straight', 'straights')]
MN = {'zero': 'Zero', 'const_vel': 'Cv', 'ee': 'Ee', 'pem': 'Pem'}
RN = {'all': 'All', 'spin': 'Spin', 'turn': 'Turn', 'straight': 'Str'}


def _row(df, reg, mod, h=10.0):
    r = df[(df.regime == reg) & (df.model == mod) & np.isclose(df.horizon, h)]
    return r.iloc[0] if len(r) else None


def _g(r, col):
    return float(r[col]) if r is not None and col in r.index and fin(r[col]) else np.nan


def _paired(pdf, reg, quantity, comp='pem vs ee', h=10.0):
    if pdf is None:
        return None
    r = pdf[(pdf.regime == reg) & np.isclose(pdf.horizon, h) & pdf.quantity.str.startswith(quantity)
            & (pdf.comparison == comp)]
    return r.iloc[0] if len(r) else None


def bags():
    da, db = read('bags_a'), read('bags_b')
    pa, pb = read('bags_a_paired'), read('bags_b_paired')
    if da is None:
        print('  bags: no input, skipped', file=sys.stderr)
        return
    fig, axs = plt.subplots(1, 2, figsize=(COL_W * 2 + 0.3, 1.55), gridspec_kw={'width_ratios': [1.6, 1]})
    ax = axs[0]
    w = 0.19
    x = np.arange(len(REGIMES))
    for k, (m, lab, c) in enumerate(MODELS):
        rows = [_row(da, r, m) for r, _ in REGIMES]
        v = np.array([_g(r, 'pos_med_m') for r in rows])
        lo = np.array([_g(r, 'pos_med_lo') for r in rows])
        hi = np.array([_g(r, 'pos_med_hi') for r in rows])
        ax.bar(x + (k - 1.5) * w, v, w * 0.9, color=c, label=lab, edgecolor='white', linewidth=0.6)
        if np.isfinite(lo).any():
            ax.errorbar(x + (k - 1.5) * w, v, yerr=[np.clip(v - lo, 0, None), np.clip(hi - v, 0, None)],
                        fmt='none', ecolor=INK2, elinewidth=0.6, capsize=1.2)
    ns = [int(_g(_row(da, r, 'pem'), 'n')) if _row(da, r, 'pem') is not None else 0 for r, _ in REGIMES]
    ax.set_xticks(x, [f'{lab}\n(n={n})' for (_, lab), n in zip(REGIMES, ns)])
    ax.set_ylabel('10 s position error, median (m)')
    ax.legend(ncol=4, frameon=False, loc='lower left', bbox_to_anchor=(0.0, 0.98), handlelength=1.0,
              columnspacing=0.8, borderaxespad=0.0)
    ax.set_title('(a) Same-plant split within one day: 10 s free run by regime', loc='left', pad=14)
    ax = axs[1]
    for m, lab, c in MODELS:
        hs = sorted(da[(da.regime == 'all') & (da.model == m)].horizon.unique())
        rows = [_row(da, 'all', m, h) for h in hs]
        v = np.array([_g(r, 'yaw_med_rad') for r in rows])
        ax.plot(hs, v, '-o', color=c, lw=1.5, ms=3.5, label=lab)
        lo = np.array([_g(r, 'yaw_med_lo') for r in rows])
        hi = np.array([_g(r, 'yaw_med_hi') for r in rows])
        if np.isfinite(lo).all():
            ax.fill_between(hs, lo, hi, color=c, alpha=0.12, linewidth=0)
    ax.set_xlabel('horizon (s)')
    ax.set_ylabel('yaw error, median (rad)')
    ax.set_title('(b) Yaw error vs horizon, all anchors', loc='left', pad=14)
    ax.set_xticks([1, 3, 10])
    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT / 'fig_bags.pdf')
    plt.close(fig)
    USED['fig_bags'] = [src('bags_a')]

    for tag, df, pdf in (('A', da, pa), ('B', db, pb)):
        if df is None:
            continue
        for reg, _ in REGIMES:
            for m, _, _ in MODELS:
                r = _row(df, reg, m)
                k = f'bag{tag}{RN[reg]}{MN[m]}'
                mac(k, _g(r, 'pos_med_m'), _g(r, 'pos_med_lo'), _g(r, 'pos_med_hi'))
                mac(k + 'Yaw', _g(r, 'yaw_med_rad'), _g(r, 'yaw_med_lo'), _g(r, 'yaw_med_hi'))
                mac(k + 'Mean', _g(r, 'pos_mean_m'), _g(r, 'pos_mean_lo'), _g(r, 'pos_mean_hi'))
            macint(f'bag{tag}{RN[reg]}N', _g(_row(df, reg, 'pem'), 'n'))
            for q, qn in (('pos_err_m', 'Pos'), ('yaw_err_rad', 'Yaw')):
                p = _paired(pdf, reg, q)
                k = f'bag{tag}{RN[reg]}Diff{qn}'
                mac(k, _g(p, 'med_diff'), _g(p, 'med_diff_lo'), _g(p, 'med_diff_hi'))
                macros[k + 'Wins'] = (f"{int(_g(p, 'wins_a'))}/{int(_g(p, 'n'))}" if p is not None and fin(_g(p, 'n'))
                                      else '--')
        # table rows: EE, PEM (with intervals) and the paired PEM - EE difference (median over blocks)
        L = []

        def row(reg, label, col, lo, hi, q=None, use_mean=False):
            rE, rP = _row(df, reg, 'ee'), _row(df, reg, 'pem')
            vE, vP = _g(rE, col), _g(rP, col)
            bE = fin(vE) and fin(vP) and round(vE, 2) < round(vP, 2)
            bP = fin(vE) and fin(vP) and round(vP, 2) < round(vE, 2)
            cE = civ(vE, _g(rE, lo), _g(rE, hi), bold=bE, two_line=True)
            cP = civ(vP, _g(rP, lo), _g(rP, hi), bold=bP, two_line=True)
            p = _paired(pdf, reg, q) if q else None
            if p is not None:
                dc = 'mean_diff' if use_mean else 'med_diff'
                cD = civ(_g(p, dc), _g(p, dc + '_lo'), _g(p, dc + '_hi'), two_line=True)
            else:
                cD = '--'
            L.append(f'{label} & {tf(cE)} & {tf(cP)} & {tf(cD)} \\\\')

        n = lambda r: int(_g(_row(df, r, 'pem'), 'n')) if _row(df, r, 'pem') is not None else 0
        row('all', f'{tag}, all ({n("all")}), m', 'pos_med_m', 'pos_med_lo', 'pos_med_hi', 'pos_err_m')
        row('all', f'{tag}, all, rad', 'yaw_med_rad', 'yaw_med_lo', 'yaw_med_hi', 'yaw_err_rad')
        row('all', f'{tag}, all, mean m', 'pos_mean_m', 'pos_mean_lo', 'pos_mean_hi', 'pos_err_m', use_mean=True)
        regs = [('spin', 'spins'), ('turn', 'turns'), ('straight', 'straights')] if tag == 'A' else [('spin', 'spins')]
        for r, lab in regs:
            row(r, f'{tag}, {lab} ({n(r)}), m', 'pos_med_m', 'pos_med_lo', 'pos_med_hi', 'pos_err_m')
        (OUT / f'tab_bags{tag}.tex').write_text('\n'.join(L) + '\n')
        USED[f'tab_bags{tag}'] = [src(f'bags_{tag.lower()}'), src(f'bags_{tag.lower()}_paired')]


# ---------------------------------------------------------------------------------------------------------- 2. bands
def coverage():
    d = read('coverage')
    if d is None:
        print('  coverage: no input, skipped', file=sys.stderr)
        return
    fig, ax = plt.subplots(figsize=(COL_W, 1.6))
    x = np.arange(len(d))
    w = 0.36
    ax.bar(x - w / 2, d.raw_coverage_test_half, w * 0.92, color=C_ZERO, label='parameter posterior only',
           edgecolor='white')
    ax.bar(x + w / 2, d.conformal_coverage_test_half, w * 0.92, color=C_PEM, label='+ split-conformal scale',
           edgecolor='white')
    if 'conformal_coverage_lo' in d:
        v = d.conformal_coverage_test_half.values
        ax.errorbar(x + w / 2, v, yerr=[np.clip(v - d.conformal_coverage_lo.values, 0, None),
                                        np.clip(d.conformal_coverage_hi.values - v, 0, None)],
                    fmt='none', ecolor=INK, elinewidth=0.7, capsize=1.5)
    ax.axhline(0.9, color=INK, lw=0.8, ls='--')
    ax.text(len(d) - 0.45, 0.9, 'nominal\n0.90', ha='left', va='center', color=INK, fontsize=6.2)
    for i, r in d.iterrows():
        ax.text(i + w / 2, 0.06, f'{r.conformal_coverage_test_half:.2f}', ha='center', fontsize=6.5, color='white')
        ax.text(i - w / 2, r.raw_coverage_test_half + 0.02, f'{r.raw_coverage_test_half:.2f}', ha='center',
                fontsize=6.5, color=INK)
    ax.set_xticks(x, [f'{h:g} s\n(scale ×{s:.0f})' for h, s in zip(d.horizon, d.conformal_scale)])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('coverage of 90 % band')
    ax.set_xlim(-0.6, len(d) - 0.4)
    ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=6.5, borderaxespad=0.0)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_coverage.pdf')
    plt.close(fig)
    USED['fig_coverage'] = [src('coverage')]
    nm = {1.0: 'One', 3.0: 'Three', 10.0: 'Ten'}
    for _, r in d.iterrows():
        k = nm.get(float(r.horizon))
        if k is None:
            continue
        mac(f'covRaw{k}', r.raw_coverage_test_half, d=3)
        mac(f'covRawAll{k}', r.raw_coverage, d=3)
        mac(f'covConf{k}', r.conformal_coverage_test_half, r.get('conformal_coverage_lo'),
            r.get('conformal_coverage_hi'))
        mac(f'covScale{k}', r.conformal_scale, d=0)
        mac(f'covRadius{k}', r.median_r90_m, d=3)
        mac(f'covErr{k}', r.median_err_m)
    macint('covN', d.n.iloc[0])
    n0 = int(d.n.iloc[0])   # legacy files have no n_cal/n_test: they split the anchors in halves by time
    macint('covNcal', d.n_cal.iloc[0] if 'n_cal' in d else n0 // 2)
    macint('covNtest', d.n_test.iloc[0] if 'n_test' in d else n0 - n0 // 2)
    ratio = d.median_err_m / d.median_r90_m
    mac('covRatioLo', float(ratio.min()), d=0)
    mac('covRatioHi', float(ratio.max()), d=0)
    # cross-day transfer of the card's scale (final harness only)
    a = read('coverage_all')
    for key, pat in (('covXdayAB', 'card bb_28'), ('covXdayBA', 'card bb_27')):
        r = None
        if a is not None:
            s = a[a.case.str.startswith(pat) & np.isclose(a.horizon, 10.0)]
            r = s.iloc[0] if len(s) else None
        if r is None:
            mac(key, '--')
        else:
            mac(key, r.conformal_coverage_test_half, r.get('conformal_coverage_lo'), r.get('conformal_coverage_hi'))
    if a is not None:
        USED['coverage_all'] = [src('coverage_all')]


# ---------------------------------------------------------------------------------------------------------- 3. generality
FAM = {'cat_asv': ('cat. ASV', 'o'), 'mono_asv': ('mono. ASV', 's'), 'rov_small': ('small ROV', '^'),
       'rov_work': ('work ROV', 'v'), 'torpedo_auv': ('torpedo AUV', 'D'), 'hover_auv': ('hover AUV', 'P')}


def generality():
    g1, g2 = read('generality'), read('generality_v2')
    if g1 is None:
        print('  generality: no input, skipped', file=sys.stderr)
        return
    sets = [g1] + ([g2] if g2 is not None else [])
    g = pd.concat(sets, ignore_index=True)
    if 'scored' in g:
        g = g[g.scored.astype(str) == 'True']
    ok = g.st_pem == 'ok'
    win = ok & (g.pem_pos_10 < g.ee_pos_10)     # a PEM crash / unsupported counts as a loss (bench/generality.py)
    fig, ax = plt.subplots(figsize=(COL_W, 2.45))
    lim = (0.15, 8.0)
    ax.plot(lim, lim, color=INK2, lw=0.8, ls='--', zorder=1)
    for fam, (lab, mk) in FAM.items():
        s = g[(g.family == fam) & ok]
        if len(s):
            ax.scatter(s.ee_pos_10, s.pem_pos_10, marker=mk, s=16, facecolor=C_PEM, edgecolor='white',
                       linewidth=0.5, label=f'{lab} ({len(s)}/{(g.family == fam).sum()})', zorder=3)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_locator(FixedLocator([0.2, 0.5, 1, 2, 5]))
        a.set_minor_locator(NullLocator())
        a.set_major_formatter(FormatStrFormatter('%g'))
    ax.set_xlabel('EE: 10 s displacement error (m)')
    ax.set_ylabel('PEM: 10 s displacement error (m)')
    ax.text(1.1, 5.5, 'PEM worse', color=INK2, fontsize=6.5)
    ax.text(2.2, 0.2, 'PEM better', color=INK2, fontsize=6.5)
    ax.legend(frameon=False, fontsize=6.2, loc='upper left', bbox_to_anchor=(0.0, 0.93), handletextpad=0.2)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_generality.pdf')
    plt.close(fig)
    USED['fig_generality'] = [src('generality'), src('generality_v2')]

    macint('genN', len(g))
    macint('genWins', int(win.sum()))
    macint('genUnsupported', int((~ok).sum()))
    macint('genSets', len(sets))
    macros['genSeeds'] = f'{int(g.seed.min())}--{int(g.seed.max())}'
    macros['genSeedsCI'] = macros['genSeeds']
    gci, gp = read('generality_ci'), read('generality_paired')
    for m, mm in (('zero', 'Zero'), ('const_vel', 'Cv'), ('ee', 'Ee'), ('pem', 'Pem')):
        r = None
        if gci is not None:
            s = gci[(gci.group == 'ALL') & np.isclose(gci.horizon, 10.0) & (gci.quantity == 'pos') & (gci.model == m)]
            r = s.iloc[0] if len(s) else None
        if r is not None:
            mac(f'gen{mm}', r['median'], r.median_lo, r.median_hi)
        else:
            col = g[f'{m}_pos_10'][ok] if m == 'pem' else g[f'{m}_pos_10']
            mac(f'gen{mm}', float(np.nanmedian(col)))
    macint('genBeatZeroEe', int((g.ee_pos_10 < g.zero_pos_10).sum()))
    macint('genBeatZeroPem', int((ok & (g.pem_pos_10 < g.zero_pos_10)).sum()))
    r = None
    if gp is not None:
        s = gp[gp.comparison.str.startswith('pem vs ee') & np.isclose(gp.horizon, 10.0)
               & (gp.group == 'ALL')]
        r = s.iloc[0] if len(s) else None
    if r is not None:
        mac('genDiff', r.med_diff, r.med_diff_lo, r.med_diff_hi)
    else:
        mac('genDiff', float(np.nanmedian((g.pem_pos_10 - g.ee_pos_10)[ok])))
    mac('genMassLo', float(g.mass.min()), d=0)
    mac('genMassHi', float(g.mass.max()), d=0)
    macint('genThrLo', int(g.n_thr.min()))
    macint('genThrHi', int(g.n_thr.max()))
    macint('genLayouts', int(g.layout.nunique()))
    macint('genFamilies', int(g.family.nunique()))


# ---------------------------------------------------------------------------------------------------------- 4. detection
TYPES = ('reversed', 'permuted', 'dead', 'derated', 'misoriented')


def detection():
    d = read('detection')
    if d is None:
        print('  detection: no input, skipped', file=sys.stderr)
        return
    d = d[~d.source.astype(str).str.startswith('sensors')]

    def fam(r):
        if str(r.source).startswith('motordetect'):
            return r.source
        return f"{r.source}/{'imu' if r.suite != 'mocap_only' else 'pose'}"

    d = d.assign(fam=d.apply(fam, axis=1))
    out = {}
    for k, s in d.groupby('fam'):
        e = {}
        for t in TYPES + ('any',):
            tp, fp, fn = (int(s[f'{t}_{x}'].sum()) for x in ('tp', 'fp', 'fn'))
            e[t] = [tp / (tp + fp) if tp + fp else np.nan, tp / (tp + fn) if tp + fn else np.nan,
                    np.nan, np.nan, np.nan, np.nan]
        h = s[s.healthy.astype(int) == 1]
        fa = sum(any(x not in ('ok', 'inconclusive', 'untested') for x in json.loads(v)) for v in h.verdicts)
        e['fa'] = [fa, len(h), np.nan, np.nan]
        e['pool'] = float(np.median(s.pool_s))
        out[k] = e
    ci = read('detection_ci')
    if ci is not None:   # intervals (and the point values bench/final_tables.py computed, which must agree)
        for _, r in ci.iterrows():
            e = out.get(r.method)
            if e is None:
                continue
            if r.type == 'false_alarm_rate':
                e['fa'][2:] = [r.precision_lo, r.precision_hi]
            elif r.type in e:
                e[r.type][2:] = [r.precision_lo, r.precision_hi, r.recall_lo, r.recall_hi]
    show = [('pulses/imu', 'hydroid, pulses'), ('manual/imu', 'hydroid, manual log'),
            ('motordetect', 'MOTORDETECT (stock)'), ('motordetect_tuned', 'MOTORDETECT (tuned)')]
    L = [r'\begin{tabular}{l' + 'c' * (len(TYPES) + 2) + '}', r'\toprule',
         r'method & rev. & perm. & dead & derate & misor. & any & FA \\', r'\midrule']
    for k, lab in show:
        if k not in out:
            continue
        e = out[k]
        cells = []
        for t in TYPES + ('any',):
            p, r, plo, phi, rlo, rhi = e[t]
            if not fin(p) and (not fin(r) or r == 0):
                cells.append('--')
                continue
            s = f'{f2(p)}/{f2(r)}'
            if fin(plo) or fin(rlo):
                iv = f'[{f2(plo)}, {f2(phi)}]/[{f2(rlo)}, {f2(rhi)}]'.replace('[--, --]', '--')
                s = r'\makecell{' + s + r'\\[-1pt]{\tiny ' + iv + '}}'
            cells.append(tf(s))
        fa, nh, flo, fhi = e['fa']
        s = f'{int(fa)}/{int(nh)}'
        if fin(flo):
            s = r'\makecell{' + s + r'\\[-1pt]{\tiny [' + f2(flo) + ', ' + f2(fhi) + ']}}'
        cells.append(tf(s))
        L.append(f'{lab} & ' + ' & '.join(cells) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}']
    (OUT / 'tab_detection.tex').write_text('\n'.join(L) + '\n')
    USED['tab_detection'] = [src('detection'), src('detection_ci')]
    for k, nm in (('pulses/imu', 'det'), ('manual/imu', 'detMan'), ('motordetect_tuned', 'detMd')):
        if k in out:
            p, r, plo, phi, rlo, rhi = out[k]['any']
            mac(nm + 'P', p, plo, phi)
            mac(nm + 'R', r, rlo, rhi)
    e = out.get('pulses/imu')
    if e:
        mac('detFA', f"{e['fa'][0]}/{e['fa'][1]}")
        mac('detPool', e['pool'], d=0)
    macros['detSeeds'] = f"{int(d.seed.min())}--{int(d.seed.max())}"
    macros['detSeedsCI'] = macros['detSeeds']


# ---------------------------------------------------------------------------------------------------------- 5. D2
def d2():
    d, ci, pr = read('d2'), read('d2_ci'), read('d2_paired')
    if d is None and ci is None:
        print('  d2: no input, skipped', file=sys.stderr)
        return
    models = [('hold_x0', 'hold start state'), ('fossen_vonbenzon_untuned', r'Fossen, nominal \cite{vonbenzon2022}'),
              ('di_like_ls', 'DI-like LS \\cite{torroba2026marinarium}'),
              ('koopman_edmdc_rbf', 'Koopman EDMDc \\cite{korda2018koopman,torroba2026marinarium}'),
              ('hydroid_ee', 'hydroid EE'), ('hydroid_pem', 'hydroid PEM (ours)')]
    sets = [('2025_11_06_manual/split8020', 'manual'), ('2025_11_06_stabilized/split8020', 'stabilized')]

    def val(ds, m, h, metric='rmse12_raw'):
        """(value, lo, hi) with the causal start state; *_ci.csv first, then the legacy long format."""
        if ci is not None:
            r = ci[(ci.dataset == ds) & (ci.model == m) & (ci.horizon == h) & (ci.metric == metric)
                   & ci.start.astype(str).str.contains('x0causal')]
            if len(r):
                r = r.iloc[0]
                return float(r.value), float(r.value_lo), float(r.value_hi)
        if d is not None and 'metric' in d:
            for met in (metric + '_x0causal', metric):
                r = d[(d.dataset == ds) & (d.model == m) & (d.horizon == h) & (d.metric == met)]
                if len(r):
                    return float(r.value.iloc[0]), np.nan, np.nan
        return np.nan, np.nan, np.nan

    L = [r'\begin{tabular}{lcccc}', r'\toprule',
         r' & \multicolumn{2}{c}{manual} & \multicolumn{2}{c}{stabilized} \\',
         r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}', r'model & $H{=}10$ & $H{=}100$ & $H{=}10$ & $H{=}100$ \\',
         r'\midrule']
    best = {(ds, h): np.nanmin([val(ds, m, h)[0] for m, _ in models] + [np.inf]) for ds, _ in sets for h in (10, 100)}
    for m, lab in models:
        cells = []
        for ds, _ in sets:
            for h in (10, 100):
                v, lo, hi = val(ds, m, h)
                b = fin(v) and np.isclose(v, best[(ds, h)])
                cells.append(tf(civ(v, lo, hi, d=3, bold=b, two_line=True)) if fin(v) else '--')
        L.append(f'{lab} & ' + ' & '.join(cells) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}']
    (OUT / 'tab_d2.tex').write_text('\n'.join(L) + '\n')
    USED['tab_d2'] = [src('d2'), src('d2_ci')]
    man, st = sets[0][0], sets[1][0]
    for nm, ds, m in (('dPem', man, 'hydroid_pem'), ('dEe', man, 'hydroid_ee'), ('dKoop', man, 'koopman_edmdc_rbf'),
                      ('dHold', man, 'hold_x0'), ('dStabPem', st, 'hydroid_pem'),
                      ('dStabKoop', st, 'koopman_edmdc_rbf'), ('dStabHold', st, 'hold_x0')):
        mac(nm, *val(ds, m, 100), d=3)
    mac('dPemUnit', val(man, 'hydroid_pem', 100, 'rmse12_unitnorm')[0])
    mac('dKoopUnit', val(man, 'koopman_edmdc_rbf', 100, 'rmse12_unitnorm')[0])
    r = None
    if pr is not None:
        s = pr[(pr.dataset == man) & (pr.horizon == 100) & pr.start.astype(str).str.contains('x0causal')
               & (pr.comparison == 'hydroid_pem vs koopman_edmdc_rbf')]
        r = s.iloc[0] if len(s) else None
    if r is not None:
        mac('dDiffKoop', r.med_diff, r.med_diff_lo, r.med_diff_hi, d=3)
        macros['dDiffKoopWins'] = f'{int(r.wins_a)}/{int(r.n)}'
    else:
        mac('dDiffKoop', '--')
        macros['dDiffKoopWins'] = '--'


# ---------------------------------------------------------------------------------------------------------- 6. time to ready
TTR_ROWS = [('adaptive', r'\hyd{} loop (designed)'), ('quick', 'fixed: quick plan'),
            ('standard', 'fixed: standard plan'), ('fixed_len', 'fixed, equal pool time'),
            ('manual', 'manual driving'), ('team', 'team gains, no model'),
            ('oracle', 'true parameters (diagnostic)')]


def ttr():
    d = read('ttr_ci')
    L = [r'\begin{tabular}{lccccc}', r'\toprule',
         r'excitation & ready & \makecell{pool s\\to ready} & \makecell{false\\ready} & \makecell{task\\success} & '
         r'\makecell{task\\error} \\', r'\midrule']
    if d is None:
        for _, lab in TTR_ROWS:
            L.append(f'{lab} & ' + ' & '.join([tf('--')] * 5) + r' \\')
        print('  ttr: no input, placeholder table', file=sys.stderr)
    else:
        a = d[d.scenario == 'ALL']
        for m, lab in TTR_ROWS:
            s = a[a.method == m]
            if not len(s):
                continue
            r = s.iloc[0]
            rd = f'{int(r.n_ready)}/{int(r.n)}'
            c = [civ(r.ttr_s_mean, r.ttr_s_mean_lo, r.ttr_s_mean_hi, d=0, two_line=True),
                 civ(r.false_ready_rate, r.false_ready_rate_lo, r.false_ready_rate_hi, two_line=True),
                 civ(r.success_rate, r.success_rate_lo, r.success_rate_hi, two_line=True),
                 civ(r.task_err_mean, r.task_err_mean_lo, r.task_err_mean_hi, two_line=True)]
            L.append(f'{lab} & {tf(rd)} & ' + ' & '.join(tf(x) for x in c) + r' \\')
        get = lambda m: a[a.method == m].iloc[0] if (a.method == m).any() else None
        r = get('adaptive')
        if r is not None:
            mac('ttrAdaptive', r.ttr_s_mean, r.ttr_s_mean_lo, r.ttr_s_mean_hi, d=0)
            mac('ttrFalse', r.false_ready_rate, r.false_ready_rate_lo, r.false_ready_rate_hi)
            mac('ttrSuccess', r.success_rate, r.success_rate_lo, r.success_rate_hi)
        fx = [get(m) for m in ('quick', 'standard') if get(m) is not None]
        if fx:
            r = min(fx, key=lambda r: r.ttr_s_mean)
            mac('ttrFixed', r.ttr_s_mean, r.ttr_s_mean_lo, r.ttr_s_mean_hi, d=0)
        r = get('manual')
        if r is not None:
            mac('ttrManual', r.ttr_s_mean, r.ttr_s_mean_lo, r.ttr_s_mean_hi, d=0)
        macint('ttrScen', d[d.scenario != 'ALL'].scenario.nunique())
        macint('ttrSeeds', int(r.n) if r is not None else np.nan)
        USED['tab_ttr'] = [src('ttr_ci')]
        p = read('ttr_paired')
        if p is not None:
            for q, comp, nm in (('ttr', 'adaptive vs quick', 'ttrDiffQuick'), ('ttr', 'adaptive vs manual',
                                                                              'ttrDiffManual'),
                                ('task_err', 'adaptive vs fixed_len', 'ttrDiffEqual')):
                s = p[(p.scenario == 'ALL') & (p.quantity == q) & (p.comparison == comp)]
                if len(s):
                    r = s.iloc[0]
                    mac(nm, r.med_diff, r.med_diff_lo, r.med_diff_hi, d=0 if q == 'ttr' else 2)
    L += [r'\bottomrule', r'\end{tabular}']
    (OUT / 'tab_ttr.tex').write_text('\n'.join(L) + '\n')


# ---------------------------------------------------------------------------------------------------------- 7. M1
def m1():
    d = read('m1_ci')
    if d is None:
        print('  m1: no m1_ci input; M1 numbers stay in numbers.tex', file=sys.stderr)
        return
    spec = [('mRovEe', 'rov_fig8_fast', 'ee_standard', 'rms_pos_mean'), ('mRovPem', 'rov_fig8_fast', 'pem', 'rms_pos_mean'),
            ('mRovTeam', 'rov_fig8_fast', 'team', 'rms_pos_mean'), ('mRovKarras', 'rov_fig8_fast', 'karras', 'rms_pos_mean'),
            ('mRovField', 'rov_fig8_fast', 'field', 'rms_pos_mean'),
            ('mRovPredPem', 'rov_fig8_fast', 'pem', 'pred_pos_5s_mean'),
            ('mRovPredEe', 'rov_fig8_fast', 'ee_standard', 'pred_pos_5s_mean'),
            ('mAuvEe', 'auv_depth_steps', 'ee_standard', 'rms_pos_mean'),
            ('mAuvPem', 'auv_depth_steps', 'pem', 'rms_pos_mean'),
            ('mAuvTeam', 'auv_depth_steps', 'team', 'rms_pos_mean'),
            ('mAuvYawPem', 'auv_depth_steps', 'pem', 'pred_yaw_5s_mean'),
            ('mAuvYawEe', 'auv_depth_steps', 'ee_standard', 'pred_yaw_5s_mean')]
    got = 0
    for nm, sc, m, col in spec:
        s = d[(d.scenario == sc) & (d.method == m)]
        if len(s) and fin(s.iloc[0][col]):
            r = s.iloc[0]
            mac(nm, r[col], r.get(col + '_lo'), r.get(col + '_hi'))
            got += 1
    USED['m1'] = [src('m1_ci')]
    print(f'  m1: {got}/{len(spec)} macros from m1_ci (the rest stay in numbers.tex)', file=sys.stderr)


# ---------------------------------------------------------------------------------------------------------- 8. quality labels
# Accepted layouts (the harness format was not fixed when this was written): long, one row per metric, with columns
# metric/quantity + value (+ value_lo/value_hi or lo/hi), optional frame/pose column ('pool' = pool-frame pose);
# or wide, metric names as columns (+ <name>_lo/<name>_hi). Metric names are matched loosely; whatever is not
# mapped is printed, and the hand values in numbers.tex stay for it.
Q_MAP = [  # (macro, metric-name keywords that must all appear, frame, scale, decimals)
    ('qPrec', ('precision',), 'odom', 1, 2), ('qPrecPose', ('precision',), 'pool', 1, 2),
    ('qFalse', ('false',), 'odom', 100, 1), ('qFalsePose', ('false',), 'pool', 100, 1),
    ('qRecReset', ('recall', 'reset'), 'odom', 1, 2), ('qRecGap', ('recall', 'gap'), 'odom', 1, 2),
    ('qRecDrop', ('recall', 'dropout'), 'odom', 1, 2), ('qRecWall', ('recall', 'wall'), 'odom', 1, 2),
    ('qRecSag', ('recall', 'sag'), 'odom', 1, 2), ('qRecHead', ('recall', 'heading'), 'odom', 1, 2),
    ('qRecGust', ('recall', 'gust'), 'odom', 1, 2),
    ('qPemBefore', ('pem', 'pos', 'unweighted'), None, 1, 2), ('qPemAfter', ('pem', 'pos', 'weighted'), None, 1, 2),
    ('qYawBefore', ('pem', 'yaw', 'unweighted'), None, 1, 2), ('qYawAfter', ('pem', 'yaw', 'weighted'), None, 1, 2),
]


def _qrows(d):
    """-> list of (name, frame, value, lo, hi) from either layout."""
    cols = {c.lower(): c for c in d.columns}
    name_c = next((cols[c] for c in ('metric', 'quantity', 'name') if c in cols), None)
    val_c = next((cols[c] for c in ('value', 'mean', 'median', 'estimate') if c in cols), None)
    fr_c = next((cols[c] for c in ('frame', 'pose', 'wall_frame', 'variant') if c in cols), None)
    out = []
    if name_c and val_c:
        lo_c = next((cols[c] for c in (val_c.lower() + '_lo', 'lo', 'value_lo') if c in cols), None)
        hi_c = next((cols[c] for c in (val_c.lower() + '_hi', 'hi', 'value_hi') if c in cols), None)
        for _, r in d.iterrows():
            out.append((str(r[name_c]).lower(), str(r[fr_c]).lower() if fr_c else '', r[val_c],
                        r[lo_c] if lo_c else np.nan, r[hi_c] if hi_c else np.nan))
    else:
        for _, r in d.iterrows():
            fr = str(r[fr_c]).lower() if fr_c else ''
            for c in d.columns:
                if c == fr_c or c.endswith('_lo') or c.endswith('_hi') or not fin(r[c]):
                    continue
                out.append((c.lower(), fr, r[c], r.get(c + '_lo', np.nan), r.get(c + '_hi', np.nan)))
    return out


def quality():
    d = read('quality_ci')
    d = d if d is not None else read('quality')
    if d is None:
        print('  quality: no input; label numbers stay in numbers.tex', file=sys.stderr)
        return
    rows = _qrows(d)
    used = set()
    for nm, keys, frame, sc, dec in Q_MAP:
        hit = None
        for i, (name, fr, v, lo, hi) in enumerate(rows):
            if not all(k in name for k in keys) or not fin(v):
                continue
            if 'weighted' in keys and 'unweighted' in name:
                continue
            pool = 'pool' in fr or 'pool' in name
            if frame == 'pool' and not pool or frame == 'odom' and pool:
                continue
            hit = i
            break
        if hit is None:
            continue
        used.add(hit)
        name, fr, v, lo, hi = rows[hit]
        mac(nm, float(v) * sc, float(lo) * sc if fin(lo) else None, float(hi) * sc if fin(hi) else None, d=dec)
    for i, (name, fr, v, lo, hi) in enumerate(rows):
        if 'session' in name and fin(v):
            macint('qSessions', v)
            used.add(i)
    left = [r[0] + (f' [{r[1]}]' if r[1] else '') for i, r in enumerate(rows) if i not in used]
    print(f'  quality: {len(used)}/{len(Q_MAP)} macros mapped; unmapped metrics: {left[:20]}', file=sys.stderr)
    USED['quality'] = [src('quality_ci') or src('quality')]


# ---------------------------------------------------------------------------------------------------------- 9. D1 (external)
def d1():
    """DFKI standard-frame BlueROV2 + tether (external, scored once on the method tag; 2-fold cross-fitting by run). Assumes the D2 scorer's layout
    (dataset, model, horizon, start, metric, value, value_lo, value_hi); otherwise prints the columns found."""
    ci, pr = read('d1_ci'), read('d1_paired')
    if ci is None:
        print('  d1: no input; D1 sentence keeps its placeholders', file=sys.stderr)
        return
    need = {'model', 'horizon', 'metric', 'value'}
    if not need <= set(ci.columns):
        print(f'  d1: unexpected columns {list(ci.columns)}; nothing mapped', file=sys.stderr)
        return
    hs = sorted(ci.horizon.unique())
    h = 100 if 100 in hs else hs[-1]

    def val(m, metric='rmse12_raw'):
        r = ci[(ci.model == m) & (ci.horizon == h) & (ci.metric == metric)]
        if 'start' in ci:
            r2 = r[r.start.astype(str).str.contains('x0causal')]
            r = r2 if len(r2) else r
        if not len(r):
            return np.nan, np.nan, np.nan
        r = r.iloc[0]
        return float(r.value), float(r.get('value_lo', np.nan)), float(r.get('value_hi', np.nan))

    for nm, m in (('dOnePem', 'hydroid_pem'), ('dOneEe', 'hydroid_ee'), ('dOneKoop', 'koopman_edmdc_rbf'),
                  ('dOneHold', 'hold_x0'), ('dOneNom', 'fossen_vonbenzon_untuned')):
        mac(nm, *val(m), d=3)
    macint('dOneH', h)
    macint('dOneRuns', ci.n_runs.max() if 'n_runs' in ci else np.nan)   # runs scored (14 in the final)
    if pr is not None and 'comparison' in pr:
        s = pr[(pr.horizon == h) & (pr.comparison == 'hydroid_pem vs koopman_edmdc_rbf')]
        if 'start' in pr:
            s = s[s.start.astype(str).str.contains('x0causal')] if s.start.astype(str).str.contains('x0causal').any() else s
        if len(s):
            r = s.iloc[0]
            mac('dOneDiffKoop', r.med_diff, r.get('med_diff_lo'), r.get('med_diff_hi'), d=3)
            macros['dOneDiffKoopWins'] = f'{int(r.wins_a)}/{int(r.n)}'
    USED['d1'] = [src('d1_ci'), src('d1_paired')]


# ---------------------------------------------------------------------------------------------------------- 10. OSL
def osl():
    """Heriot-Watt OSL BlueROV2 tank set, held out by date; external but previously examined (dev rows exist). Layout of bench/osl_protocol.py
    (split, model, metric, axis, value [, value_lo, value_hi]); 10 s drift median per model."""
    d = read('osl')
    if d is None:
        print('  osl: no input; OSL sentence keeps its placeholders', file=sys.stderr)
        return
    if not {'model', 'metric', 'value'} <= set(d.columns):
        print(f'  osl: unexpected columns {list(d.columns)}; nothing mapped', file=sys.stderr)
        return
    for nm, m in (('oslPem', 'hydroid_pem'), ('oslEe', 'hydroid_ee'), ('oslPrior', 'hydroid_prior'),
                  ('oslZero', 'zero_motion'), ('oslCv', 'constant_velocity'), ('oslLin', 'linear_axis_ee')):
        r = d[(d.model == m) & (d.metric == 'drift10s_median_m')]
        if len(r):
            r = r.iloc[0]
            mac(nm, float(r.value), r.get('value_lo'), r.get('value_hi'))
    for k, met in (('oslTrain', 'n_runs_train'), ('oslTest', 'n_runs_test')):
        r = d[d.metric == met]
        if len(r):
            macint(k, float(r.value.iloc[0]))
    USED['osl'] = [src('osl')]


# ---------------------------------------------------------------------------------------------------------- 11. G1 / G2
G2_MODES = ('verify_all', 'verify', 'learned')   # first one present wins (the offline default is verify_all)


def g12():
    """G2: api.identify select=<mode> vs select=rules; G1: learned vs default prior (bench/final_tables.py g2_select /
    g1_prior; paired per generated config / world seed on bit-identical sessions). 10 s position error; the paired
    median difference (variant - base, m; negative favours the variant) and wins/losses/ties of the variant."""
    p = read('g2_paired')
    if p is not None:
        for b, nm in (('generality', 'gTwoGen'), ('pem_world', 'gTwoPw')):
            s = p[(p.bench == b) & np.isclose(p.horizon, 10.0) & (p.quantity == 'pos')]
            for mode in G2_MODES:
                r = s[s.model == f'primary [{mode} vs rules]']
                if len(r):
                    break
            if not len(r):
                continue
            r = r.iloc[0]
            mac(nm + 'Diff', r.med_diff, r.med_diff_lo, r.med_diff_hi)
            macint(nm + 'N', r.n)
            macros[nm + 'Wins'] = f'{int(r.wins_a)}/{int(r.wins_b)}/{int(r.ties)}'
            macros[nm + 'Mode'] = r'\texttt{' + mode.replace('_', r'\_') + '}'
        USED['g2'] = [src('g2_paired')]
    p = read('g1_paired')
    if p is not None:
        for b, m, nm in (('generality', 'pem', 'gOneGenPem'), ('generality', 'ee', 'gOneGenEe'),
                         ('pem_world', 'pem', 'gOnePwPem')):
            s = p[(p.bench == b) & (p.model == m) & np.isclose(p.horizon, 10.0) & (p.quantity == 'pos')]
            if not len(s):
                continue
            r = s.iloc[0]
            mac(nm + 'Diff', r.med_diff, r.med_diff_lo, r.med_diff_hi)
            macint(nm + 'N', r.n)
            macros[nm + 'Wins'] = f'{int(r.wins_a)}/{int(r.wins_b)}/{int(r.ties)}'
        USED['g1'] = [src('g1_paired')]


def write_macros():
    L = ['% generated by paper/make_figs.py -- do not edit; rerun the script',
         '% inputs: ' + (f'final run {RDIR.parent.name}' if RDIR else 'results/') + '  run: '
         + macros.get('srcRun', '')]   # no absolute paths: this file ships in the arXiv source
    for k in sorted(macros):
        L.append(f'\\newcommand{{\\{k}}}{{{tf(macros[k])}}}')
    (OUT / 'autonums.tex').write_text('\n'.join(L) + '\n')


def provenance():
    """Warn loudly when the inputs are not a final, full, clean run; record it in autonums.tex."""
    if RDIR is None or not (RDIR / 'manifest.json').exists():
        return 'legacy results/ (dev)'
    m = json.loads((RDIR / 'manifest.json').read_text())
    srcm = m.get('source', {})
    tag = f"{m.get('label')} set={m.get('set')} quick={m.get('quick')} commit={str(srcm.get('commit'))[:7]}" \
          f" dirty={srcm.get('dirty')}"
    if m.get('set') != 'final' or m.get('quick') or srcm.get('dirty'):
        print('  WARNING: not a final full clean run (' + tag + '): do NOT ship these numbers', file=sys.stderr)
    return tag


def main():
    print(f'inputs: {RDIR or RES}', file=sys.stderr)
    macros['srcRun'] = provenance().replace('_', r'\_')
    for f in (bags, coverage, generality, detection, d2, ttr, m1, quality, d1, osl, g12):
        f()
    write_macros()
    print(f'wrote {len(macros)} macros to {OUT / "autonums.tex"}', file=sys.stderr)
    for k, v in USED.items():
        print(f'  {k}: ' + ', '.join(str(p) for p in v if p is not None), file=sys.stderr)
    for k in ('genN', 'genWins', 'genPemCI', 'genEeCI', 'genDiffCI', 'detPCI', 'detRCI', 'dPemCI', 'dKoopCI',
              'dDiffKoopCI', 'covConfTenCI', 'bagAAllPemCI', 'bagAAllEeCI', 'bagAAllDiffPosCI', 'ttrAdaptiveCI'):
        print(f'  {k} = {macros.get(k)}', file=sys.stderr)


if __name__ == '__main__':
    main()
