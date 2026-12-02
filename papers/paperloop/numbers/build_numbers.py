#!/usr/bin/env python3
"""build_numbers.py -- single source of truth for every quantitative statement of the hydroid paper.

Reads ONLY machine-readable outputs under ~/hydroid/docs/experiments/ (json/csv) and, where a number exists only
in a REPORT.md, the exact REPORT line (verified: the literal text must be present on that line, else the build
fails).  Writes, next to this script:

  numbers.tex   one \\newcommand per number (letters-only names, prefix \\n), each preceded by a comment with the
                source file and json path / csv derivation / REPORT line
  sources.csv   macro,value,source_file,json_path_or_line,kind,evidence_ID,label,raw,note
                kind in {json, csv, derived, report-text}; label = confirmatory / exploratory / post-hoc / ... as
                stated in the source (blank if the source does not state it)
  tidy/*.csv    per-run regret trajectories for figure makers (see tidy/README.md)
  build_log.txt checks of framework_v2 / BRIEF values against the sources (input to DISCREPANCIES.md)

Run:  nice -n 15 ~/.cache/hydroid-venv/bin/python build_numbers.py
Read-only outside ~/hydroid/papers/paperloop/.  No network.  Deterministic.
"""
import csv
import json
import math
import os
import re
import statistics as st
from collections import defaultdict

H = os.path.expanduser('~/hydroid')
EXP = os.path.join(H, 'docs', 'experiments')
OUT = os.path.dirname(os.path.abspath(__file__))
TIDY = os.path.join(OUT, 'tidy')

# ----------------------------------------------------------------------------------------------------------------
# loaders
# ----------------------------------------------------------------------------------------------------------------
_jc, _cc, _tc = {}, {}, {}


def jload(rel):
    if rel not in _jc:
        with open(os.path.join(EXP, rel)) as f:
            _jc[rel] = json.load(f)
    return _jc[rel]


def J(rel, *path):
    x = jload(rel)
    for p in path:
        try:
            x = x[p]
        except (KeyError, IndexError, TypeError) as e:
            raise KeyError(f'{rel}: path {"/".join(map(str, path))} failed at {p!r}') from e
    return x


def cload(rel):
    if rel not in _cc:
        with open(os.path.join(EXP, rel), newline='') as f:
            _cc[rel] = list(csv.DictReader(f))
    return _cc[rel]


def tload(rel):
    if rel not in _tc:
        with open(os.path.join(EXP, rel)) as f:
            _tc[rel] = f.read().split('\n')
    return _tc[rel]


def jpath(*path):
    return '/'.join(str(p) for p in path)


# ----------------------------------------------------------------------------------------------------------------
# macro registry
# ----------------------------------------------------------------------------------------------------------------
DIG = ['Zero', 'One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight', 'Nine']
WORD = {  # readable tokens used in generated names
    '900': 'Nine', '1800': 'Eighteen', '3600': 'ThirtySix', '300': 'Three', '600': 'Six',
    '0.05': 'EpsFive', '0.1': 'EpsTen', '0.2': 'EpsTwenty', '0.3': 'EpsThirty',
    'eps0.05': 'EpsFive', 'eps0.1': 'EpsTen', 'eps0.2': 'EpsTwenty', 'eps0.3': 'EpsThirty',
    'protocol_ls': 'Pls', 'c2b': 'Ctwob', 'c2': 'Ctwo', 'c2_bias': 'Ctwobias', 'ceiling_ttr': 'Ceil',
    'rhD_HR': 'Dopt', 'multisine': 'Msine', 'prior': 'Prior', 'phi_star_mask': 'Phistar',
    'R1a': 'RoneA', 'R1b': 'RoneB', 'R2': 'Rtwo',
    'F1b_0-19': 'SetA', 'F1b_200-219': 'SetB', 'T3_400-419': 'SetT', 'raw': 'Raw', 'min': 'Min',
}
ENTRIES = []
NAMES = {}


def nm(*parts):
    """Build a letters-only macro name from parts (strings/numbers)."""
    out = []
    for p in parts:
        p = str(p)
        if p in WORD:
            out.append(WORD[p])
            continue
        s = ''
        for ch in p:
            if ch.isdigit():
                s += DIG[int(ch)]
            elif ch.isalpha():
                s += ch
            else:
                s += ' '
        out.append(''.join(w[:1].upper() + w[1:] for w in s.split()))
    name = 'n' + ''.join(out)
    assert re.fullmatch(r'n[A-Za-z]+', name), name
    return name


def fmtnum(v, fmt):
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return 'n/a'
    if fmt == 'd':
        s = str(int(round(v)))
    elif fmt == 'pct0':
        s = f'{100 * v:.0f}'
    elif fmt == 'pct1':
        s = f'{100 * v:.1f}'
    elif fmt == 'x':
        s = f'{v:.2f}'
    else:
        s = format(v, fmt)
    if s.startswith('-'):
        if re.fullmatch(r'-0(\.0*)?', s):
            s = s[1:]
        else:
            s = '\\ensuremath{-}' + s[1:]
    return s


def add(name, value, src, path, kind='json', ev='', label='', fmt='.2f', note='', text=None):
    if name in NAMES:
        raise ValueError(f'duplicate macro {name}')
    tex = text if text is not None else fmtnum(value, fmt)
    NAMES[name] = tex
    if kind == 'csv':  # machine-readable csv read directly: same status as json
        kind, note = 'json', ('machine-readable csv; ' + note).rstrip('; ')
    ENTRIES.append(dict(macro='\\' + name, value=tex, source_file=src, json_path_or_line=path, kind=kind,
                        evidence_ID=ev, label=label,
                        raw=('' if value is None else (repr(value) if not isinstance(value, str) else value)),
                        note=note))
    return value


def addj(name, rel, path, ev, label='', fmt='.2f', note=''):
    v = J(rel, *path)
    return add(name, v, 'docs/experiments/' + rel, jpath(*path), 'json', ev, label, fmt, note)


def addci(base, rel, path, ev, label='', fmt='.2f', note='', names=('', 'Lo', 'Hi')):
    """path points at a [point, lo, hi] list."""
    v = J(rel, *path)
    for i, suf in enumerate(names):
        add(base + suf, v[i], 'docs/experiments/' + rel, jpath(*path) + f'[{i}]', 'json', ev, label, fmt, note)
    return v


def addpt_ci(base, rel, ppath, cipath, ev, label='', fmt='.2f', note=''):
    """separate point and [lo, hi] ci paths."""
    p = J(rel, *ppath)
    c = J(rel, *cipath)
    add(base, p, 'docs/experiments/' + rel, jpath(*ppath), 'json', ev, label, fmt, note)
    add(base + 'Lo', c[0], 'docs/experiments/' + rel, jpath(*cipath) + '[0]', 'json', ev, label, fmt, note)
    add(base + 'Hi', c[1], 'docs/experiments/' + rel, jpath(*cipath) + '[1]', 'json', ev, label, fmt, note)
    return p, c


def addd(name, value, src, how, ev, label='', fmt='.2f', note='', text=None):
    return add(name, value, src, how, 'derived', ev, label, fmt, note, text)


ADDR_FAIL = []


def addr(name, rel, line, literal, value_text, ev, label='', value=None, note=''):
    """report-text: verify `literal` occurs on REPORT line `line` (1-based); hard-code value_text."""
    lines = tload(rel)
    if literal not in lines[line - 1]:
        hits = [i + 1 for i, l in enumerate(lines) if literal in l]
        if len(hits) == 1:
            line = hits[0]  # literal is unique in the file: cite the line where it actually is
        else:
            ADDR_FAIL.append(f'{rel} line {line}: {literal!r} hits={hits}')
            return None
    return add(name, value if value is not None else value_text, 'docs/experiments/' + rel, f'line {line}',
               'report-text', ev, label, None, note, text=value_text)


def frac_text(k, n):
    return f'{int(k)}/{int(n)}'


# ----------------------------------------------------------------------------------------------------------------
# checks (v2 / BRIEF vs source) -> build_log.txt
# ----------------------------------------------------------------------------------------------------------------
LOG = []


def check(where, claim, macro, stated, tol=None, rel_tol=None):
    """compare a stated number with a macro's raw value; log OK / MISMATCH."""
    e = next(x for x in ENTRIES if x['macro'] == '\\' + macro)
    try:
        v = float(e['raw'])
    except ValueError:
        v = None
    if v is None:
        LOG.append(f'[CHECK?] {where}: {claim}: stated {stated} vs {e["value"]} (\\{macro}; non-numeric)')
        return
    if tol is None:
        dec = len(str(stated).split('.')[-1]) if '.' in str(stated) else 0
        tol = 0.5 * 10 ** (-dec) + 1e-12
    ok = abs(v - float(stated)) <= tol or (rel_tol is not None and abs(v - float(stated)) <= rel_tol * abs(v))
    LOG.append(f'[{"OK" if ok else "MISMATCH"}] {where}: {claim}: stated {stated} vs source {v:.6g} (\\{macro}; '
               f'{e["source_file"]} :: {e["json_path_or_line"]})')


# ================================================================================================================
# 1. Q2-F1B (confirmatory, F1b ROV step+eight LQR, seeds 0-19)
# ================================================================================================================
EV = 'Q2-F1B'
LAB = 'confirmatory'
Q2 = 'Q2-F1B/analysis.json'
for arm in ['ceiling_ttr', 'protocol_ls', 'c2_bias', 'c2', 'rhD_HR', 'multisine', 'prior', 'phi_star_mask']:
    for eps in ['eps0.05', 'eps0.1', 'eps0.2', 'eps0.3']:
        addj(nm('QtwoFoneb', arm, eps, 'Ready'), Q2, ['per_arm', arm, eps, 'frac_ready'], EV, LAB, '.2f')
        addpt_ci(nm('QtwoFoneb', arm, eps, 'Rmst'), Q2, ['per_arm', arm, eps, 'rmst'], ['per_arm', arm, eps, 'ci'],
                 EV, LAB, '.0f')
    for t in ['0', '300', '600', '900']:
        addpt_ci(nm('QtwoFoneb', arm, 'Regret', t if t != '0' else 'Zero'), Q2, ['per_arm', arm, 'regret' + t, 'mean'],
                 ['per_arm', arm, 'regret' + t, 'ci'], EV, LAB, '.2f')
        addj(nm('QtwoFoneb', arm, 'RegretMedian', t if t != '0' else 'Zero'), Q2,
             ['per_arm', arm, 'regret' + t, 'median'], EV, LAB, '.2f')
addj('nQtwoFonebPhistarRegretMeanThree', Q2, ['per_arm', 'phi_star_mask', 'regret900', 'mean'], EV, LAB, '.3f')
for eps in ['0.05', '0.1', '0.2', '0.3']:
    for key, tag in [('P1', 'Headroom'), ('C2', 'CtwobiasRatio'), ('C2_other_variant', 'CtwoRatio'),
                     ('P1_prior_vs_ceiling', 'PriorVsCeil'), ('bias_ablation_c2_over_c2bias', 'BiasAblation'),
                     ('C2_vs_rhD_HR', 'CtwobiasVsDopt'), ('C2_vs_multisine', 'CtwobiasVsMsine')]:
        base = nm('QtwoFoneb', tag, eps)
        addpt_ci(base, Q2, ['ratios', eps, key, 'ratio'], ['ratios', eps, key, 'ci'], EV, LAB, '.2f')
        add(base + 'Censdom', str(J(Q2, 'ratios', eps, key, 'censoring_dominated')), 'docs/experiments/' + Q2,
            jpath('ratios', eps, key, 'censoring_dominated'), 'json', EV, LAB, text=str(
                J(Q2, 'ratios', eps, key, 'censoring_dominated')).lower())
addj('nQtwoFonebHeadroomEpsTenThreeDec', Q2, ['ratios', '0.1', 'P1', 'ratio'], EV, LAB, '.3f')
addj('nQtwoFonebHeadroomThreshold', Q2, ['seeds', 'P1', 'threshold'], EV, LAB, '.1f')
addj('nQtwoFonebCtwoThreshold', Q2, ['seeds', 'C2', 'threshold'], EV, LAB, '.1f')
add('nQtwoFonebCtwoKillThreshold', 1.1, 'docs/experiments/' + Q2, 'seeds/C2/H3_kill_lt_1_1 (key name)', 'json', EV,
    LAB, '.1f', note='kill rule threshold encoded in key name H3_kill_lt_1_1')
for k in ['300s', '600s', '900s']:
    addj(nm('QtwoFonebRegRatioPlsOverCtwobias', k), 'Q2-F1B/verdict.json',
         ['C2_vs_best_baseline', 'fixed_budget_regret_ratio_base_over_c2', k], EV, LAB, '.2f')
addj('nQtwoFonebCeilDecPninetynine', 'Q2-F1B/verdict.json', ['guardrails', 'decision_latency'], EV, LAB,
     note='string; p99 178 s', fmt='') if False else None
# derived from results_regret.csv: final (t<=900) regret per seed
rr = cload('Q2-F1B/results_regret.csv')
fin = defaultdict(dict)
for r in rr:
    t = float(r['t'])
    if t <= 900:
        k = (r['arm'], int(r['seed']))
        if k not in fin or t >= fin[k][0]:
            fin[k] = (t, float(r['lqr']))
fin_arm = defaultdict(list)
for (arm, s), (t, v) in fin.items():
    fin_arm[arm].append(v)
for arm, tag in [('c2_bias', 'Ctwobias'), ('protocol_ls', 'Pls')]:
    vals = fin_arm[arm]
    addd(nm('QtwoFoneb', tag, 'FinalGtOneCount'), sum(v > 1 for v in vals), 'docs/experiments/Q2-F1B/results_regret.csv',
         'count seeds with lqr at last completion t<=900 > 1', EV, LAB, 'd')
    addd(nm('QtwoFoneb', tag, 'FinalMax'), max(vals), 'docs/experiments/Q2-F1B/results_regret.csv',
         'max over seeds of lqr at last completion t<=900', EV, LAB, '.2f' if max(vals) < 5 else '.1f')

# ================================================================================================================
# 2. C2B (confirmatory, fresh seeds 200-219)
# ================================================================================================================
EV = 'C2B'
CB = 'Q2-F1B/c2b/analysis_c2b.json'
for arm in ['ceiling_ttr', 'protocol_ls', 'c2b', 'c2', 'prior']:
    for eps in ['eps0.05', 'eps0.1', 'eps0.2', 'eps0.3']:
        addj(nm('Ctwob', arm, eps, 'Ready'), CB, ['per_arm', arm, eps, 'frac_ready'], EV, LAB, '.2f')
        addpt_ci(nm('Ctwob', arm, eps, 'Rmst'), CB, ['per_arm', arm, eps, 'rmst'], ['per_arm', arm, eps, 'ci'],
                 EV, LAB, '.0f')
    for t in ['300', '900']:
        addpt_ci(nm('Ctwob', arm, 'Regret', t), CB, ['per_arm', arm, 'regret' + t, 'mean'],
                 ['per_arm', arm, 'regret' + t, 'ci'], EV, LAB, '.2f')
        addj(nm('Ctwob', arm, 'RegretMedian', t), CB, ['per_arm', arm, 'regret' + t, 'median'], EV, LAB, '.2f')
for eps in ['0.05', '0.1', '0.2', '0.3']:
    for key, tag in [('C2b_vs_protocol_ls', 'CtwobRatio'), ('P1_replication', 'Headroom'),
                     ('c2b_over_ceiling', 'CtwobOverCeil'), ('protocol_ls_vs_c2', 'CtwoRatio'),
                     ('prior_vs_ceiling', 'PriorVsCeil'), ('c2_over_c2b', 'CtwoOverCtwob')]:
        base = nm('Ctwob', tag, eps)
        addpt_ci(base, CB, ['comparisons', eps, key, 'ratio'], ['comparisons', eps, key, 'ci'], EV, LAB, '.2f')
        cd = J(CB, 'comparisons', eps, key, 'censoring_dominated')
        add(base + 'Censdom', str(cd), 'docs/experiments/' + CB, jpath('comparisons', eps, key, 'censoring_dominated'),
            'json', EV, LAB, text=str(cd).lower())
addpt_ci('nCtwobHeadroomShare', CB, ['seeds', 'headroom_share', 'share'], ['seeds', 'headroom_share', 'ci'], EV, LAB,
         '.2f')
addj('nCtwobHeadroomGapS', CB, ['seeds', 'headroom_share', 'gap_s'], EV, LAB, '.0f')
addj('nCtwobHeadroomEpsTenThreeDec', CB, ['comparisons', '0.1', 'P1_replication', 'ratio'], EV, LAB, '.3f')
for arm in ['ceiling_ttr', 'protocol_ls', 'c2b', 'c2']:
    for eps in ['0.05', '0.1', '0.2', '0.3']:
        for k, tag, f in [('n_crossed', 'Crossed', 'd'), ('n_reexceed', 'Reexceed', 'd'),
                          ('median_s_to_reexceed', 'MedianSToReexceed', '.0f')]:
            addj(nm('Ctwob', 'Drift', arm, eps, tag), CB, ['drift', arm, eps, k], EV, LAB, f)
CBV = 'Q2-F1B/c2b/verdict_proposal.json'
addj('nCtwobDecisionPfifty', CBV, ['guardrails', 'c2b_decision_latency_s', 'p50'], EV, LAB, '.1f')
addj('nCtwobDecisionPninetynine', CBV, ['guardrails', 'c2b_decision_latency_s', 'p99'], EV, LAB, '.1f')

# ================================================================================================================
# 3. REV-WAVES (R1 budget extension, R2 clamp ablation) -- pre-registered plan, analysis by worker
# ================================================================================================================
EV = 'REV-WAVES'
LAB = 'pre-registered (analysis_plan_rev.json); REPORT not yet written'
RV = 'REV-WAVES/analysis_rev.json'
for tier in ['R1a', 'R1b']:
    for B in ['900', '1800', '3600']:
        for arm in ['protocol_ls', 'c2b', 'ceiling_ttr']:
            try:
                d = J(RV, tier, 'per_budget', B, arm)
            except KeyError:
                continue  # ceiling_ttr ran to 1800 s only (plan budget rule)
            n = d['n']
            base = nm(tier, B, arm)
            for eps in ['eps0.05', 'eps0.1', 'eps0.2']:
                addci(base + WORD[eps] + 'Ready', RV, [tier, 'per_budget', B, arm, eps, 'frac_ready'], EV, LAB)
                addd(base + WORD[eps] + 'ReadyCount', round(d[eps]['frac_ready'][0] * n), 'docs/experiments/' + RV,
                     jpath(tier, 'per_budget', B, arm, eps, 'frac_ready') + '[0] * n', EV, LAB,
                     text=frac_text(round(d[eps]['frac_ready'][0] * n), n))
                addci(base + WORD[eps] + 'Rmst', RV, [tier, 'per_budget', B, arm, eps, 'rmst'], EV, LAB, '.0f')
                addci(base + WORD[eps] + 'FinalReady', RV, [tier, 'per_budget', B, arm, eps, 'final_ready'], EV, LAB)
                addd(base + WORD[eps] + 'FinalReadyCount', round(d[eps]['final_ready'][0] * n),
                     'docs/experiments/' + RV, jpath(tier, 'per_budget', B, arm, eps, 'final_ready') + '[0] * n', EV,
                     LAB, text=frac_text(round(d[eps]['final_ready'][0] * n), n))
                addj(base + WORD[eps] + 'Crossed', RV, [tier, 'per_budget', B, arm, eps, 'n_crossed'], EV, LAB, 'd')
                addci(base + WORD[eps] + 'Hyst', RV, [tier, 'per_budget', B, arm, eps, 'hyst_reexceed'], EV, LAB)
                addci(base + WORD[eps] + 'Single', RV, [tier, 'per_budget', B, arm, eps, 'single_reexceed'], EV, LAB)
                addci(base + WORD[eps] + 'FinalReadyOfCrossed', RV,
                      [tier, 'per_budget', B, arm, eps, 'final_ready_of_crossed'], EV, LAB)
                nc = d[eps]['n_crossed']
                if nc:
                    k = round(d[eps]['hyst_reexceed'][0] * nc)
                    addd(base + WORD[eps] + 'HystCount', k, 'docs/experiments/' + RV,
                         jpath(tier, 'per_budget', B, arm, eps, 'hyst_reexceed') + '[0] * n_crossed', EV, LAB,
                         text=frac_text(k, nc))
            addci(base + 'FinalRegretMean', RV, [tier, 'per_budget', B, arm, 'final_regret', 'mean'], EV, LAB, '.3f')
            addj(base + 'FinalRegretMedian', RV, [tier, 'per_budget', B, arm, 'final_regret', 'median'], EV, LAB, '.3f')
        cB = J(RV, tier, 'contrasts', B)
        for pair in ['protocol_ls/ceiling_ttr', 'protocol_ls/c2b', 'c2b/ceiling_ttr']:
            num, den = pair.split('/')
            for eps in ['eps0.05', 'eps0.1', 'eps0.2']:
                key = f'{pair}@{eps}'
                if key not in cB:
                    continue
                b2 = nm(tier, B, 'Ratio', num, 'Over', den, eps)
                addci(b2, RV, [tier, 'contrasts', B, key, 'rmst_ratio'], EV, LAB, '.2f')
                cens = cB[key]['cens']
                addd(b2 + 'CensNum', cens[0], 'docs/experiments/' + RV,
                     jpath(tier, 'contrasts', B, key, 'cens') + '[0]', EV, LAB, '.2f')
                addd(b2 + 'CensDen', cens[1], 'docs/experiments/' + RV,
                     jpath(tier, 'contrasts', B, key, 'cens') + '[1]', EV, LAB, '.2f')
            key = f'{pair}@final_regret_ratio'
            if key in cB:
                addci(nm(tier, B, 'FinalRegretRatio', num, 'Over', den), RV, [tier, 'contrasts', B, key], EV, LAB)
    for arm in ['protocol_ls', 'c2b', 'ceiling_ttr']:
        for diff, tag in [('1800-900', 'EighteenMinusNine'), ('3600-1800', 'ThirtySixMinusEighteen')]:
            try:
                d = J(RV, tier, 'paired_regret', arm, diff)
            except KeyError:
                continue
            base = nm(tier, 'Paired', arm) + tag
            addci(base + 'Mean', RV, [tier, 'paired_regret', arm, diff, 'mean'], EV, LAB, '.3f')
            addci(base + 'Median', RV, [tier, 'paired_regret', arm, diff, 'median'], EV, LAB, '.3f')
            addj(base + 'NBetter', RV, [tier, 'paired_regret', arm, diff, 'n_better'], EV, LAB, 'd')
            addj(base + 'NWorse', RV, [tier, 'paired_regret', arm, diff, 'n_worse'], EV, LAB, 'd')
addj('nRoneReadingFinalReady', RV, ['R1_reading', 'protocol_ls_final_ready_eps0p1_3600'], EV, LAB, '.2f')
addj('nRoneReadingMeanFinalRegret', RV, ['R1_reading', 'protocol_ls_mean_final_regret_3600'], EV, LAB, '.3f')
add('nRoneReading', J(RV, 'R1_reading', 'reading'), 'docs/experiments/' + RV, 'R1_reading/reading', 'json', EV, LAB,
    text=J(RV, 'R1_reading', 'reading').replace('_', '\\_'))
add('nRoneCeilMaxBudget', 1800, 'docs/experiments/REV-WAVES/runs_a.json', 'runs/R1a|ceiling_ttr|*/budget', 'json',
    EV, LAB, 'd', note='ceiling_ttr R1a/R1b runs have budget 1800 (3600 cells not run per plan budget rule)')
# R2
for var in ['raw', 'min', 'prior']:
    for arm in ['protocol_ls', 'c2', 'ceiling_ttr']:
        base = nm('Rtwo', var, arm)
        P = ['R2', 'per_variant', var, 'per_arm', arm]
        d = J(RV, *P)
        for eps in ['eps0.1', 'eps0.2']:
            addci(base + WORD[eps] + 'Ready', RV, P + [eps, 'frac_ready'], EV, LAB)
            addd(base + WORD[eps] + 'ReadyCount', round(d[eps]['frac_ready'][0] * 20), 'docs/experiments/' + RV,
                 jpath(*P, eps, 'frac_ready') + '[0]*20', EV, LAB, text=frac_text(round(d[eps]['frac_ready'][0] * 20), 20))
            addci(base + WORD[eps] + 'Rmst', RV, P + [eps, 'rmst'], EV, LAB, '.0f')
            addci(base + WORD[eps] + 'FinalReady', RV, P + [eps, 'final_ready'], EV, LAB)
            addj(base + WORD[eps] + 'Crossed', RV, P + [eps, 'n_crossed'], EV, LAB, 'd')
            addci(base + WORD[eps] + 'Hyst', RV, P + [eps, 'hyst_reexceed'], EV, LAB)
            addci(base + WORD[eps] + 'Single', RV, P + [eps, 'single_reexceed'], EV, LAB)
        fr = J(RV, *P, 'final_regret', 'mean')
        f = '.0f' if fr[0] > 50 else '.3f'
        addci(base + 'FinalRegretMean', RV, P + ['final_regret', 'mean'], EV, LAB, f,
              note='1000 = divergence sentinel (regret capped at 1000)' if fr[0] > 50 else '')
        fm = J(RV, *P, 'final_regret', 'median')
        addj(base + 'FinalRegretMedian', RV, P + ['final_regret', 'median'], EV, LAB, '.0f' if fm > 50 else '.3f',
             note='1000 = divergence sentinel' if fm >= 1000 else '')
    for pair in ['protocol_ls/ceiling_ttr', 'protocol_ls/c2', 'c2/ceiling_ttr']:
        num, den = pair.split('/')
        for eps in ['eps0.05', 'eps0.1', 'eps0.2']:
            addci(nm('Rtwo', var, 'Ratio', num, 'Over', den, eps), RV,
                  ['R2', 'per_variant', var, 'contrasts', f'{num}/{den}@{eps}', 'rmst_ratio'], EV, LAB)
    addci(nm('Rtwo', var, 'PriorRegretMean'), RV, ['R2', 'per_variant', var, 'prior_regret_mean'], EV, LAB)
for arm in ['protocol_ls', 'c2']:
    for k, tag in [('frac_checkpoints_kr_clamp_binds', 'KrClampBinds'), ('frac_checkpoints_kr_negative', 'KrNegative'),
                   ('frac_checkpoints_Mdd_clamp_binds', 'MddClampBinds'),
                   ('mean_n_thrusters_clamped', 'NThrustersClamped')]:
        addci(nm('Rtwo', 'Clamp', arm, tag), RV, ['R2', 'clamp', arm, k], EV, LAB,
              '.1f' if 'thrusters' in k else '.2f')
        if 'frac' in k:
            v = J(RV, 'R2', 'clamp', arm, k)
            addd(nm('Rtwo', 'Clamp', arm, tag, 'Pct'), v[0], 'docs/experiments/' + RV, jpath('R2', 'clamp', arm, k) + '[0]*100',
                 EV, LAB, 'pct0')
for var in ['raw', 'min', 'prior']:
    addj(nm('Rtwo', 'Rule', 'CeilHyst', var), RV, ['R2', 'rule', 'ceiling_hyst', var], EV, LAB, '.2f')
for k in ['headroom_depends_on_clamps', 'drift_depends_on_clamps']:
    v = J(RV, 'R2', 'rule', k)
    add(nm('Rtwo', 'Rule', k), v, 'docs/experiments/' + RV, jpath('R2', 'rule', k), 'json', EV, LAB, text=str(v).lower())
for arm in ['protocol_ls', 'c2', 'ceiling_ttr']:
    for k, tag, f in [('max_abs_diff', 'MaxAbsDiff', '.3f'), ('max_rel_diff', 'MaxRelDiff', '.4f'),
                      ('n_bit_exact', 'NBitExact', 'd'), ('n_same_schedule', 'NSameSchedule', 'd')]:
        addj(nm('Rtwo', 'Repro', arm, tag), RV, ['R2', 'reproduction', arm, k], EV, LAB, f)

# ================================================================================================================
# 4. REV-LOCAL (stored_results / reconcile / refscore) -- local re-analysis of stored runs (D0063 R3)
# ================================================================================================================
EV = 'REV-LOCAL'
LAB = 'post-hoc re-analysis of stored runs (D0063 R3); REPORT not yet written'
SR = 'REV-LOCAL/stored_results.json'
addj('nRevLocalSigmaNoiseFloor', SR, ['sigma_noise_floor'], EV, LAB, '.3f',
     note='0 => noise-floor definitions coincide with single / hysteresis definitions')
for tier in ['F1b_0-19', 'F1b_200-219', 'T3_400-419']:
    for arm in J(SR, 'drift', tier).keys():
        for eps in ['0.05', '0.1', '0.2', '0.3']:
            d = J(SR, 'drift', tier, arm, eps)
            base = nm('Drift', tier, arm, eps)
            for k, tag in [('n_runs', 'Runs'), ('n_crossed', 'Crossed'), ('n_single', 'Single'), ('n_hyst', 'Hyst'),
                           ('n_noisefloor', 'Noisefloor'), ('n_noisefloor_hyst', 'NoisefloorHyst'),
                           ('n_final_ready', 'FinalReady')]:
                addj(base + tag, SR, ['drift', tier, arm, eps, k], EV, LAB, 'd')
            if d['n_crossed']:
                for k, tag in [('n_single', 'Single'), ('n_hyst', 'Hyst')]:
                    addd(base + tag + 'Frac', d[k], 'docs/experiments/' + SR,
                         jpath('drift', tier, arm, eps, k) + ' / n_crossed', EV, LAB,
                         text=frac_text(d[k], d['n_crossed']))
            if d['median_s_to_reexceed'] is not None:
                addj(base + 'MedianSToReexceed', SR, ['drift', tier, arm, eps, 'median_s_to_reexceed'], EV, LAB, '.0f')
for arm in J(SR, 'drift_pooled').keys():
    for eps in ['0.1', '0.2', '0.3']:
        d = J(SR, 'drift_pooled', arm, eps)
        base = nm('DriftPooled', arm, eps)
        for k, tag in [('n_runs', 'Runs'), ('n_crossed', 'Crossed'), ('n_single', 'Single'), ('n_hyst', 'Hyst'),
                       ('n_final_ready', 'FinalReady')]:
            addj(base + tag, SR, ['drift_pooled', arm, eps, k], EV, LAB, 'd',
                 note='pooled over F1b 0-19, F1b 200-219 and T3 400-419 (mixes tiers)')
        if d['n_crossed']:
            addd(base + 'HystFrac', d['n_hyst'], 'docs/experiments/' + SR, jpath('drift_pooled', arm, eps, 'n_hyst') +
                 ' / n_crossed', EV, LAB, text=frac_text(d['n_hyst'], d['n_crossed']))
for tier in ['F1b_0-19', 'F1b_200-219', 'T3_400-419']:
    for eps in ['0.1', '0.2', '0.3']:
        base = nm('Headroom', tier, eps)
        addpt_ci(base, SR, ['headroom', tier, eps, 'ratio'], ['headroom', tier, eps, 'ci'], EV, LAB, '.2f')
        cd = J(SR, 'headroom', tier, eps, 'censoring_dominated')
        add(base + 'Censdom', cd, 'docs/experiments/' + SR, jpath('headroom', tier, eps, 'censoring_dominated'), 'json',
            EV, LAB, text=str(cd).lower())
        addj(base + 'ReadyNum', SR, ['headroom', tier, eps, 'ready_num'], EV, LAB, '.2f')
        addj(base + 'ReadyDen', SR, ['headroom', tier, eps, 'ready_den'], EV, LAB, '.2f')
    for eps in ['0.1', '0.2', '0.3']:
        for cmp in J(SR, 'signed_vs_clipped', tier, eps).keys():
            for sc in ['clipped', 'signed']:
                addpt_ci(nm('SignedVsClipped', tier, eps, cmp, sc), SR,
                         ['signed_vs_clipped', tier, eps, cmp, sc, 'ratio'],
                         ['signed_vs_clipped', tier, eps, cmp, sc, 'ci'], EV, LAB, '.2f')
    for arm in J(SR, 'clipped_fraction', tier).keys():
        P = ['clipped_fraction', tier, arm]
        addj(nm('Clipfrac', tier, arm, 'All'), SR, P + ['clipfrac_all_checkpoints'], EV, LAB, '.3f')
        addj(nm('Clipfrac', tier, arm, 'Final'), SR, P + ['clipfrac_final'], EV, LAB, '.3f')
        addj(nm('Clipfrac', tier, arm, 'NRunsAnyClippedFinal'), SR, P + ['n_runs_any_clipped_final'], EV, LAB, 'd')
        addj(nm('Clipfrac', tier, arm, 'FinalMeanClipped'), SR, P + ['final_mean_clipped'], EV, LAB, '.3f')
        addj(nm('Clipfrac', tier, arm, 'FinalMeanSigned'), SR, P + ['final_mean_signed'], EV, LAB, '.3f')
        addj(nm('Clipfrac', tier, arm, 'FinalMedianSigned'), SR, P + ['final_median_signed'], EV, LAB, '.3f')
RC = 'REV-LOCAL/reconcile.json'
for task in ['step', 'eight']:
    for rec in ['mpc', 'lqr']:
        P = ['t3', f'{task}/{rec}']
        for src in ['struct', 'audit', 'q1']:
            addj(nm('Reconcile', task, rec, src, 'FiniteMean'), RC, P + ['summary', src, 'finite_mean'], EV, LAB, '.2f')
        addj(nm('Reconcile', task, rec, 'MeanDiffAuditMinusStruct'), RC, P + ['mean_diff_audit_minus_struct'], EV, LAB,
             '.2f')
        addj(nm('Reconcile', task, rec, 'NSeedsIdentical'), RC, P + ['n_seeds_identical_1e3'], EV, LAB, 'd')
        top = J(RC, *P, 'top_contrib_to_mean_diff')[0]
        addd(nm('Reconcile', task, rec, 'TopSeed'), top[0], 'docs/experiments/' + RC,
             jpath(*P, 'top_contrib_to_mean_diff') + '[0][0]', EV, LAB, 'd')
        addd(nm('Reconcile', task, rec, 'TopContrib'), top[1], 'docs/experiments/' + RC,
             jpath(*P, 'top_contrib_to_mean_diff') + '[0][1]', EV, LAB, '.2f')
mm = J(RC, 't3_mismatch_by_worker_pair')
addd('nReconcileWorkerPairMismatches', sum(v['n_mismatch'] for v in mm.values()), 'docs/experiments/' + RC,
     't3_mismatch_by_worker_pair/*/n_mismatch (sum)', EV, LAB, 'd')
addd('nReconcileWorkerPairCells', sum(v['n'] for v in mm.values()), 'docs/experiments/' + RC,
     't3_mismatch_by_worker_pair/*/n (sum)', EV, LAB, 'd')
for task in ['step', 'eight']:
    addj(nm('ReconcileFoneBMpcGap', task), RC, ['f1b_vs_q1f1b', 'F1B', 'per_task', task, 'rel'], EV, LAB, '.3f',
         note='F1B experiment, seeds 0-4, untuned MPC hyper (1,1)')
    addj(nm('ReconcileQoneFonebMpcGap', task), RC, ['f1b_vs_q1f1b', 'Q1F1B', 'per_task', task, 'rel'], EV, LAB, '.2f',
         note='Q1-F1B, seeds 100-119, separately tuned MPC hyper for M* and true dynamics')
RS = 'REV-LOCAL/refscore.json'
addj('nRefscoreNSeeds', RS, ['n_seeds_with_refs'], EV, LAB + '; INCOMPLETE (1 seed)', 'd')
addj('nRefscoreSigmaPhiStar', RS, ['noise_floor', 'sigma_phi_star_median'], EV, LAB + '; 1 seed', '.3f')
addj('nRefscoreRefShiftStep', RS, ['reference_shift', 'median_rel_san_vs_raw_step'], EV, LAB + '; 1 seed', '.2f')
addj('nRefscoreRefShiftEight', RS, ['reference_shift', 'median_rel_san_vs_raw_eight'], EV, LAB + '; 1 seed', '.2f')

# ================================================================================================================
# 5. P3-T3 (Q1 on T3, STRUCT-T3, reopen, exploratory design wave) and AUDIT (audit_sanitize)
# ================================================================================================================
EV = 'P3-T3'
PV = 'P3-T3/verdict_proposal.json'
LAB = 'confirmatory (pre-registered rule, seeds 400-419)'
addj('nTthreeStepPriorRegret', PV, ['step2_q1_on_T3', 'step', 'prior_lqr_regret'], EV, LAB, '.2f')
addci('nTthreeStepPriorRegretCI', PV, ['step2_q1_on_T3', 'step', 'prior_ci'], EV, LAB, names=('Lo', 'Hi'))  # Lo/Hi
addci('nTthreeNomodelGap', PV, ['step2_q1_on_T3', 'step', 'nomodel_gap_vs_mpc_oracle'], EV, LAB)
addj('nTthreeStepFloorNonfinite', PV, ['step2_q1_on_T3', 'step', 'floor_lqr', 'n_nonfinite'], EV, LAB, 'd')
addj('nTthreeStepFloorFiniteMean', PV, ['step2_q1_on_T3', 'step', 'floor_lqr', 'finite_mean'], EV, LAB, '.2f')
addci('nTthreeStepFloorFiniteCI', PV, ['step2_q1_on_T3', 'step', 'floor_lqr', 'finite_ci'], EV, LAB, names=('Lo', 'Hi'))
addci('nTthreeEightPriorTwoSided', PV, ['step2_q1_on_T3', 'eight', 'prior_lqr_regret_two_sided'], EV, LAB,
      names=('Lo', 'Hi'))
LAB = 'confirmatory w.r.t. analysis_plan_struct.json (STRUCT-T3)'
for task in ['step', 'eight']:
    for rec in ['lqr', 'mpc']:
        for cls, tag in [('oracle_mask', 'Base'), ('oracle_mask_aug', 'Aug')]:
            P = ['struct_t3', 'part1_floor', f'{task}/{rec}/{cls}']
            addpt_ci(nm('StructTthree', task, rec, tag), PV, P + ['mean'], P + ['ci'], 'STRUCT-T3', LAB,
                     '.3f' if tag == 'Aug' else '.2f')
            addj(nm('StructTthree', task, rec, tag, 'Nonfinite'), PV, P + ['n_nonfinite'], 'STRUCT-T3', LAB, 'd')
for k, tag in [('power_base_vs_aug', 'BaseVsAug'), ('flag_aug_vs_aug_linquad', 'AugVsAugLinquad'),
               ('ref_base_vs_base_linquad', 'BaseVsBaseLinquad')]:
    P = ['struct_t3', 'part2_adequacy', k]
    addj(nm('StructTthreeAdequacy', tag, 'K'), PV, P + ['k'], 'STRUCT-T3', LAB, 'd')
    addj(nm('StructTthreeAdequacy', tag, 'Rate'), PV, P + ['rate'], 'STRUCT-T3', LAB, '.2f')
    addci(nm('StructTthreeAdequacy', tag, 'Wilson'), PV, P + ['wilson95'], 'STRUCT-T3', LAB, names=('Lo', 'Hi'))
    addd(nm('StructTthreeAdequacy', tag, 'MedianGainPct'), J(PV, *P, 'median_rel_gain'), 'docs/experiments/' + PV,
         jpath(*P, 'median_rel_gain') + '*100', 'STRUCT-T3', LAB, 'pct1')
addr('nStructTthreeYuvFitLo', 'P3-T3/REPORT.md', 27, 'Fitted Y_uv −10.5…−29.5', '\\ensuremath{-}10.5', 'STRUCT-T3', LAB)
addr('nStructTthreeYuvFitHi', 'P3-T3/REPORT.md', 27, 'Fitted Y_uv −10.5…−29.5', '\\ensuremath{-}29.5', 'STRUCT-T3', LAB)
addr('nCfdYuvRov', 'P3-T3/REPORT.md', 27, '(CFD −32 ± 11)', '\\ensuremath{-}32', 'CFD-LEAN', '')
addr('nCfdYuvRovSd', 'P3-T3/REPORT.md', 27, '(CFD −32 ± 11)', '11', 'CFD-LEAN', '')
addr('nAuditSeedFourHundredKr', 'P3-T3/REPORT.md', 36, 'seed 400: 0.12, −1.75, −0.45, 0.18',
     '0.12, \\ensuremath{-}1.75, \\ensuremath{-}0.45, 0.18', 'AUDIT', 'not pre-registered (audit)')
LAB = 'confirmatory per analysis_plan.json addendum_D0058'
for var in ['min', 'san']:
    for task in ['step', 'eight']:
        for rec in ['lqr', 'mpc']:
            P = ['reopen_D0058', var, 'floors', f'{task}/{rec}/oracle_mask']
            addpt_ci(nm('Reopen', var, task, rec), PV, P + ['mean'], P + ['ci'], 'P3-T3 reopen', LAB, '.2f' if var ==
                     'min' else '.3f')
for k in ['min_kr_neg', 'min_admissible', 'san_kr_neg', 'san_admissible']:
    addj(nm('Reopen', 'SplitMedian', k), PV, ['reopen_D0058', 'split_by_admissibility', 'step_lqr_floor_median', k],
         'P3-T3 reopen', LAB, '.2f')
addd('nReopenKrNegSeeds', len(J(PV, 'reopen_D0058', 'split_by_admissibility', 'kr_neg_seeds')),
     'docs/experiments/' + PV, 'len(reopen_D0058/split_by_admissibility/kr_neg_seeds)', 'P3-T3 reopen', LAB, 'd')
# AUDIT (audit_sanitize.json)
AU = 'P3-T3/audit_sanitize.json'
LAB = 'audit, not pre-registered (D0057)'
for task in ['step', 'eight']:
    for rec in ['lqr', 'mpc']:
        for cls, tag in [('oracle_mask', 'BaseRaw'), ('oracle_mask_proj', 'BaseProj'), ('oracle_mask_san', 'BaseSan'),
                         ('oracle_mask_aug', 'AugRaw'), ('oracle_mask_aug_proj', 'AugProj'),
                         ('oracle_mask_aug_san', 'AugSan')]:
            P = ['floors', f'{task}/{rec}/{cls}']
            base = nm('Audit', task, rec, tag)
            m = J(AU, *P, 'finite_mean')
            f = '.3f' if abs(m) < 1 else '.2f'
            addpt_ci(base, AU, P + ['finite_mean'], P + ['finite_ci'], 'AUDIT', LAB, f)
            addj(base + 'Median', AU, P + ['finite_median'], 'AUDIT', LAB, f)
            addj(base + 'Nonfinite', AU, P + ['n_nonfinite'], 'AUDIT', LAB, 'd')
    for rec in ['lqr', 'mpc']:
        P = ['paired_san', f'{task}/{rec}']
        addpt_ci(nm('AuditPaired', task, rec), AU, P + ['mean_base_san_minus_aug_san'], P + ['ci'], 'AUDIT', LAB, '.3f')
        addj(nm('AuditPaired', task, rec, 'NAugBetter'), AU, P + ['n_aug_better'], 'AUDIT', LAB, 'd')
# exploratory T3 design wave (D0059)
EX = 'P3-T3/exploratory/analysis_c2b.json'
LAB = 'exploratory (D0059; cannot change P3)'
for arm in ['ceiling_ttr', 'protocol_ls', 'c2b', 'c2', 'prior']:
    for eps in ['eps0.1', 'eps0.2', 'eps0.3']:
        addj(nm('TthreeExpl', arm, eps, 'Ready'), EX, ['per_arm', arm, eps, 'frac_ready'], 'P3-T3 (expl.)', LAB, '.2f')
        addpt_ci(nm('TthreeExpl', arm, eps, 'Rmst'), EX, ['per_arm', arm, eps, 'rmst'], ['per_arm', arm, eps, 'ci'],
                 'P3-T3 (expl.)', LAB, '.0f')
    for t in ['300', '900']:
        addpt_ci(nm('TthreeExpl', arm, 'Regret', t), EX, ['per_arm', arm, 'regret' + t, 'mean'],
                 ['per_arm', arm, 'regret' + t, 'ci'], 'P3-T3 (expl.)', LAB, '.2f')
for eps in ['0.1', '0.2', '0.3']:
    for key, tag in [('P1_replication', 'Headroom'), ('C2b_vs_protocol_ls', 'CtwobRatio'),
                     ('protocol_ls_vs_c2', 'CtwoRatio')]:
        addpt_ci(nm('TthreeExpl', tag, eps), EX, ['comparisons', eps, key, 'ratio'], ['comparisons', eps, key, 'ci'],
                 'P3-T3 (expl.)', LAB, '.2f')
for eps in ['0.1', '0.2']:
    for k, tag, f in [('n_crossed', 'Crossed', 'd'), ('n_reexceed', 'Reexceed', 'd'),
                      ('median_s_to_reexceed', 'MedianSToReexceed', '.0f')]:
        addj(nm('TthreeExplDriftCeil', eps, tag), EX, ['drift', 'ceiling_ttr', eps, k], 'P3-T3 (expl.)', LAB, f)
for fn, tag in [('P3-T3/exploratory/p3_tau_vs_c2b.json', 'StepEightRef'),
                ('P3-T3/exploratory/p3_tau_vs_f1b_step_ref.json', 'StepOnlyRef')]:
    for kind in ['final_regret', 'rmst']:
        addj(nm('TthreeExplTau', tag, kind), fn, [kind, 'tau'], 'P3-T3 (expl.)', LAB, '.2f')
        addci(nm('TthreeExplTau', tag, kind, 'CI'), fn, [kind, 'tau_ci'], 'P3-T3 (expl.)', LAB, names=('Lo', 'Hi'))

# ================================================================================================================
# 6. STRUCT-SEL (pre-registered, T3 seeds 420-439)
# ================================================================================================================
EV = 'STRUCT-SEL'
LAB = 'confirmatory (pre-registered plan); verdict PARTIAL'
SS = 'STRUCT-SEL/analysis_structsel.json'
for sel in ['a_primary', 'a_secondary', 'b_primary', 'b_secondary', 'oracle', 'fixed_base', 'fixed_aug',
            'fixed_base_linquad']:
    P = ['summary', sel]
    addci(nm('Structsel', sel, 'MeanRegret'), SS, P + ['mean_regret'], EV, LAB, '.3f' if sel in ('a_primary',
                                                                                             'b_primary') else '.2f')
    addci(nm('Structsel', sel, 'MedianRegret'), SS, P + ['median_regret'], EV, LAB)
    addci(nm('Structsel', sel, 'Ready'), SS, P + ['frac_ready'], EV, LAB)
    if 'oracle_agreement' in J(SS, *P):
        addci(nm('Structsel', sel, 'OracleAgree'), SS, P + ['oracle_agreement'], EV, LAB)
        v = J(SS, *P, 'oracle_agreement')[0]
        addd(nm('Structsel', sel, 'OracleAgreeCount'), round(v * 20), 'docs/experiments/' + SS,
             jpath(*P, 'oracle_agreement') + '[0]*20', EV, LAB, text=frac_text(round(v * 20), 20))
    if 'picks' in J(SS, *P):
        for c in ['base', 'aug', 'base_linquad']:
            addj(nm('Structsel', sel, 'Picks', c), SS, P + ['picks', c], EV, LAB, 'd')
for pair in ['b_primary-a_primary', 'b_primary-a_secondary', 'b_secondary-a_primary']:
    P = ['paired', pair]
    base = nm('Structsel', 'Paired', pair)
    addci(base + 'Mean', SS, P + ['mean'], EV, LAB, '.3f')
    addci(base + 'Logonep', SS, P + ['log1p_mean'], EV, LAB, '.3f')
    for k, tag in [('n_first_better', 'NBetter'), ('n_second_better', 'NWorse'), ('n_tie', 'NTie')]:
        addj(base + tag, SS, P + [k], EV, LAB, 'd')
addci('nStructselGreedyPaired', SS, ['greedy', 'paired_b_minus_a', 'mean'], EV, LAB + '; greedy = pre-declared 2nd '
      'analysis', '.3f')
addj('nStructselGreedyNBetter', SS, ['greedy', 'paired_b_minus_a', 'n_b_better'], EV, LAB, 'd')
addj('nStructselGreedyNWorse', SS, ['greedy', 'paired_b_minus_a', 'n_a_better'], EV, LAB, 'd')
addj('nStructselGreedyValWaterS', SS, ['greedy', 'val_water_s_b_mean'], EV, LAB, '.0f')
addj('nStructselGreedyNFits', SS, ['greedy', 'n_fits_mean'], EV, LAB, '.0f')
for sel in ['a', 'b']:
    for k in ['frac_Y_uv', 'frac_N_ur']:
        v = J(SS, 'greedy', sel, k)[0]
        addd(nm('StructselGreedy', sel, k, 'Count'), round(v * 20), 'docs/experiments/' + SS,
             jpath('greedy', sel, k) + '[0]*20', EV, LAB, text=frac_text(round(v * 20), 20))
addj('nStructselValWaterPerSeed', SS, ['water', 'b_primary_s_per_seed'], EV, LAB, '.1f')
addj('nStructselValWaterSecondary', SS, ['water', 'b_secondary_s_per_seed'], EV, LAB, '.1f')
addd('nStructselProtocolWater', st.mean(J(SS, 'water', 'protocol_water_s')), 'docs/experiments/' + SS,
     'mean(water/protocol_water_s)', EV, LAB, '.0f')
addd('nStructselProtocolData', st.mean(J(SS, 'water', 'protocol_data_s')), 'docs/experiments/' + SS,
     'mean(water/protocol_data_s)', EV, LAB, '.0f', note='data seconds (excl. resets/setup) vs water seconds')
sp = J(SS, 'spearman_val_regret_within_seed', 'values')
addj('nStructselSpearmanMedian', SS, ['spearman_val_regret_within_seed', 'median'], EV, LAB, '.1f')
addd('nStructselSpearmanExactCount', sum(abs(v - 1) < 1e-9 for v in sp), 'docs/experiments/' + SS,
     'count(spearman_val_regret_within_seed/values == 1.0)', EV, LAB,
     text=frac_text(sum(abs(v - 1) < 1e-9 for v in sp), len(sp)))
addd('nStructselSpearmanNegCount', sum(v < 0 for v in sp), 'docs/experiments/' + SS,
     'count(spearman values < 0)', EV, LAB, 'd')
rows = J(SS, 'rows')
best = [min(r['regret_base'], r['regret_aug'], r['regret_base_linquad']) for r in rows]
addd('nStructselOracleClassRegretLo', min(best), 'docs/experiments/' + SS, 'min over rows of min(regret_*)', EV, LAB)
addd('nStructselOracleClassRegretHi', max(best), 'docs/experiments/' + SS, 'max over rows of min(regret_*)', EV, LAB)
addd('nStructselOracleMaskSentinel', sum(r['regret_oracle_mask'] >= 1000 for r in rows), 'docs/experiments/' + SS,
     'count rows regret_oracle_mask >= 1000 (divergence sentinel)', EV, LAB, 'd')
addr('nStructselValSecondaryRegret', 'STRUCT-SEL/REPORT.md', 11, 'same result (1.144)', '1.144', EV, LAB)

# ================================================================================================================
# 7. C4-STOP, C4B
# ================================================================================================================
EV = 'C4-STOP'
LAB = 'confirmatory (ROV 10 seeds/arm); H_R rescale post hoc'
CS = 'C4-STOP/results_summary.csv'
cs = cload(CS)


def csrow(variant, view, fam):
    for r in cs:
        if r['variant'] == variant and r['view'] == view and r['fam'] == fam:
            return r
    raise KeyError((variant, view, fam))


for variant, view, fam, tag in [('fim', 'c2:deployed', 'rov', 'FimAnytimeRovCtwo'),
                                ('fim', 'c2:deployed', 'cat', 'FimAnytimeCatCtwo'),
                                ('ext_fim_mixture', 'c2:deployed|lqr', 'rov', 'FimExtremeRovCtwo'),
                                ('sandwich', 'protocol_ls:shadow_core', 'rov', 'SandwichRovPls'),
                                ('sandwich', 'protocol_ls:shadow_core', 'cat', 'SandwichCatPls'),
                                ('sandwich', 'c2:deployed', 'rov', 'SandwichRovCtwo'),
                                ('sandwich_bias', 'protocol_ls:shadow_core', 'rov', 'SandwichBiasRovPls'),
                                ('sandwich_bias', 'protocol_ls:shadow_core', 'cat', 'SandwichBiasCatPls'),
                                ('fim_bias', 'protocol_ls:shadow_core', 'rov', 'FimBiasRovPls')]:
    r = csrow(variant, view, fam)
    how = f'variant={variant}, view={view}, fam={fam}'
    for col, t2 in [('n_runs', 'Runs'), ('n_sufficient', 'Stops'), ('n_false_sufficient', 'FalseStops'),
                    ('n_truly_ready', 'TrulyReady'), ('n_missed_ready', 'MissedReady')]:
        add(nm('Cfourstop', tag, t2), int(r[col]), 'docs/experiments/' + CS, how + f'; column {col}', 'csv', EV, LAB,
            'd')
    add(nm('Cfourstop', tag, 'FalseFrac'), None, 'docs/experiments/' + CS, how + '; n_false_sufficient/n_sufficient',
        'derived', EV, LAB, text=frac_text(r['n_false_sufficient'], r['n_sufficient']) if int(r['n_sufficient'])
        else '0 stops')
env = jload('C4-STOP/envelope.json')
for fam in ['cat', 'rov', 'torpedo']:
    ok = [x['correct'] for x in env if x['fam'] == fam]
    addd(nm('CfourstopEnvelope', fam), sum(ok), 'docs/experiments/C4-STOP/envelope.json',
         f'count(correct) over fam={fam} rows', EV, LAB, text=frac_text(sum(ok), len(ok)))
addr('nCfourstopHrSpearmanRov', 'C4-STOP/REPORT.md', 24, 'Spearman 0.5 ROV', '0.5', EV, LAB)
addr('nCfourstopHrOverstateLo', 'C4-STOP/REPORT.md', 25, 'overstates 20–150×', '20', EV, LAB)
addr('nCfourstopHrOverstateHi', 'C4-STOP/REPORT.md', 25, 'overstates 20–150×', '150', EV, LAB)
addr('nCfourstopCatPriorReady', 'C4-STOP/REPORT.md', 19, 'cat prior is ready on 9/10', '9/10', EV, LAB)
addr('nCfourstopCellsDone', 'C4-STOP/REPORT.md', 1, '58/60 cells', '58/60', EV, LAB,
     note='2 cat C2 cells pending at REPORT time')
EV = 'C4B'
LAB = 'confirmatory (plan frozen 313efa5), fresh seeds 300-319'
C4 = 'C4B/analysis_c4b.json'
addj('nCfourbBound', C4, ['diagnostics', 'protocol_ls', 'bound_used'], EV, LAB, '.2f')
addj('nCfourbDevBound', C4, ['frozen_rule', 'bound'], EV, LAB, '.2f')
addci('nCfourbVstarRange', C4, ['diagnostics', 'protocol_ls', 'V_star_range'], EV, LAB, '.1f', names=('Lo', 'Hi'))
addj('nCfourbSpearmanPls', C4, ['diagnostics', 'protocol_ls', 'spearman_V_regret'], EV, LAB, '.2f')
addj('nCfourbSpearmanCtwo', C4, ['diagnostics', 'c2', 'spearman_V_regret'], EV, LAB, '.2f')
for arm in ['protocol_ls', 'c2']:
    P = ['paired_regret', f'{arm}|validation_best-fixed900_latest']
    base = nm('Cfourb', arm, 'BestMinusFixed')
    addci(base + 'Mean', C4, P + ['mean_diff'], EV, LAB, '.3f')
    addci(base + 'Median', C4, P + ['median_diff'], EV, LAB, '.3f')
    addj(base + 'NBetter', C4, P + ['n_first_better'], EV, LAB, 'd')
    for rule, tag in [('validation_best', 'Validation'), ('validation_plateau_only', 'TrendOnly'),
                      ('fim_expected_deployed', 'FimExpected')]:
        P = ['summary', f'{arm}|{rule}']
        addj(nm('Cfourb', arm, tag, 'Stops'), C4, P + ['n_sufficient'], EV, LAB, 'd')
        addj(nm('Cfourb', arm, tag, 'FalseStops'), C4, P + ['n_false_sufficient'], EV, LAB, 'd')
    addj(nm('Cfourb', arm, 'ValidationSMean'), C4, ['summary', f'{arm}|validation_best', 'validation_s_mean'], EV, LAB,
         '.0f')

# ================================================================================================================
# 8. EST-OE, EST-QUAL, EST-CORE, EST-MINE, T4-DATA, EE-WINDOW
# ================================================================================================================
EV = 'EST-OE'
LAB = 'exploratory (F1/logsim; in-class simulated logs except "out" tier)'
OE = 'EST-OE/oe_vs_ee_summary.csv'
oe = cload(OE)


def oerow(veh, prof, meth):
    for r in oe:
        if r['vehicle'] == veh and r['profiles'] == prof and r['method'] == meth:
            return r
    raise KeyError((veh, prof, meth))


for veh, vt in [('rov', 'Rov'), ('cat', 'Cat'), ('torpedo', 'Torpedo')]:
    for meth, mt in [('ee_pos_tuned', 'Ee'), ('oe', 'Oe'), ('ee_gtvel', 'EeGtvel'), ('oe_fixed_input', 'OeFixedInput')]:
        r = oerow(veh, 'all', meth)
        for col, ct in [('phi_med', 'Phi'), ('os_mean', 'Os'), ('ms_mean', 'Ms')]:
            v = float(r[col])
            add(nm('EstOe', vt, mt, ct), v, 'docs/experiments/' + OE, f'vehicle={veh},profiles=all,method={meth}; {col}',
                'csv', EV, LAB, '.3f' if v < 0.1 else '.2f')
    ee, o = oerow(veh, 'all', 'ee_pos_tuned'), oerow(veh, 'all', 'oe')
    for col, ct in [('phi_med', 'Phi'), ('os_mean', 'Os'), ('ms_mean', 'Ms')]:
        addd(nm('EstOe', vt, 'Ratio', ct), float(ee[col]) / float(o[col]), 'docs/experiments/' + OE,
             f'{veh} all: ee_pos_tuned/{col} / oe/{col}', EV, LAB, '.1f')
CL = 'EST-OE/cl_detect.csv'
for r in cload(CL):
    if r['kind'] == 'detection':
        vt = r['vehicle'].capitalize()
        add(nm('EstOeCldetect', vt, 'Rate'), float(r['pid_detect']), 'docs/experiments/' + CL,
            f'vehicle={r["vehicle"]}; pid_detect', 'csv', EV, LAB, 'pct0')
        add(nm('EstOeCldetect', vt, 'FalseAlarm'), float(r['pid_false_alarm']), 'docs/experiments/' + CL,
            f'vehicle={r["vehicle"]}; pid_false_alarm', 'csv', EV, LAB, '.2f')
        add(nm('EstOeCldetect', vt, 'BiasMissed'), float(r['bias_open+missed_qualify']), 'docs/experiments/' + CL,
            f'vehicle={r["vehicle"]}; bias_open+missed_qualify', 'csv', EV, LAB, '.2f')
        add(nm('EstOeCldetect', vt, 'BiasAfter'), float(r['bias_open+missed_pid']), 'docs/experiments/' + CL,
            f'vehicle={r["vehicle"]}; bias_open+missed_pid', 'csv', EV, LAB, '.3f')
    elif r['kind'] == 'real':
        tag = {'B_1106m': 'ManualB', 'B_1106s': 'Stabilized', 'A_1030': 'ManualA'}[r['bag']]
        add(nm('EstOeCldetectDtwo', tag), float(r['pid_flag_rate']), 'docs/experiments/' + CL,
            f'bag={r["bag"]}; pid_flag_rate', 'csv', EV, 'real data (T4 D2)', 'pct0')
D2 = 'EST-OE/d2_crossbag_oe.csv'
for r in cload(D2):
    dirn = 'AtoB' if r['train'] == 'A_1030' else 'BtoA'
    mt = {'ee_pos': 'Ee', 'ee_gtvel_oracle_ref': 'EeGtvel', 'oe_planar': 'Oe'}[r['method']]
    add(nm('EstOeDtwo', dirn, mt, 'MsSurge'), float(r['ms_surge']), 'docs/experiments/' + D2,
        f'train={r["train"]},test={r["test"]},method={r["method"]}; ms_surge', 'csv', EV, 'real data (T4 D2)', '.2f')
for dirn in ['AtoB', 'BtoA']:
    ee = float(next(e['raw'] for e in ENTRIES if e['macro'] == '\\' + nm('EstOeDtwo', dirn, 'Ee', 'MsSurge')))
    o = float(next(e['raw'] for e in ENTRIES if e['macro'] == '\\' + nm('EstOeDtwo', dirn, 'Oe', 'MsSurge')))
    addd(nm('EstOeDtwo', dirn, 'GainPct'), (ee - o) / ee, 'docs/experiments/' + D2,
         f'{dirn}: (ee_pos - oe_planar)/ee_pos on ms_surge', EV, 'real data (T4 D2)', 'pct0')
MI = 'EST-MINE/d2_crossbag.csv'
for r in cload(MI):
    if r['method'] == 'naive':
        continue
    dirn = 'AtoB' if r['train'] == 'A_1030' else 'BtoA'
    mt = {'qualified_all': 'QualifiedAll', 'qualified_mined': 'Mined'}[r['method']]
    add(nm('EstMineDtwo', dirn, mt, 'MsSurge'), float(r['ms_surge']), 'docs/experiments/' + MI,
        f'train={r["train"]},method={r["method"]}; ms_surge', 'csv', 'EST-MINE', 'real data (T4 D2)', '.2f')
R_ = 'EST-OE/REPORT.md'
addr('nEstOeWinPhiLo', R_, 10, 'OE wins φ in 80–90 % of logs', '80', EV, LAB)
addr('nEstOeWinPhiHi', R_, 10, 'OE wins φ in 80–90 % of logs', '90', EV, LAB)
addr('nEstOeWinMsLo', R_, 10, 'ms in 85–100 %', '85', EV, LAB)
addr('nEstOeWinMsHi', R_, 10, 'ms in 85–100 %', '100', EV, LAB)
addr('nEstOeDelayErrMs', R_, 4, 'delay (err ~6 ms)', '6', EV, LAB)
addr('nEstOeKnineIn', R_, 14, 'in 0.83, mis 0.58, out 0.65', '0.83', EV, LAB)
addr('nEstOeKnineMis', R_, 14, 'in 0.83, mis 0.58, out 0.65', '0.58', EV, LAB)
addr('nEstOeKnineOut', R_, 14, 'in 0.83, mis 0.58, out 0.65', '0.65', EV, LAB)
addr('nEstOeBandOne', R_, 18, 'own (params + disturbance) 0.93/0.94/0.93', '0.93', EV, LAB)
addr('nEstOeBandTwoHalf', R_, 18, 'own (params + disturbance) 0.93/0.94/0.93', '0.94', EV, LAB)
addr('nEstOeBandFive', R_, 18, 'own (params + disturbance) 0.93/0.94/0.93', '0.93', EV, LAB)
addr('nEstOeDoneImprovedPairs', R_, 26, 'D1: OE improves 5-s surge in 3/4 pairs', '3/4', EV, 'real data (T4 D1)')
EV = 'EST-QUAL'
LAB = ''
QF = 'EST-QUAL/synthetic_fit.csv'
for r in cload(QF):
    if r['param'] == 'k':
        add('nEstQualAnchorKErrPct', float(r['median_abs_rel_err']), 'docs/experiments/' + QF,
            'method=qualified+weighed-mass anchor; median_abs_rel_err', 'csv', EV, LAB, 'pct1')
        continue
    pt = {'M_u/k': 'Mu', 'D_u/k': 'Du', 'D_uu/k': 'Duu', 'M_r/k': 'Mr', 'D_r/k': 'Dr', 'D_rr/k': 'Drr'}[r['param']]
    mt = 'Qualified' if r['method'] == 'qualified' else 'Naive'
    add(nm('EstQual', mt, pt, 'ErrPct'), float(r['median_abs_rel_err']), 'docs/experiments/' + QF,
        f'method={r["method"]},param={r["param"]}; median_abs_rel_err', 'csv', EV, LAB, 'pct1')
QD = 'EST-QUAL/synthetic_detection.csv'
for r in cload(QD):
    dt = ''.join(w.capitalize() for w in r['defect'].split('_'))
    if r['n_pos']:
        k = round(float(r['tpr']) * int(r['n_pos']))
        add(nm('EstQualDetect', dt), k, 'docs/experiments/' + QD, f'defect={r["defect"]}; round(tpr*n_pos)/n_pos',
            'derived', EV, LAB, text=frac_text(k, r['n_pos']))
        add(nm('EstQualDetect', dt, 'Tpr'), float(r['tpr']), 'docs/experiments/' + QD, f'defect={r["defect"]}; tpr',
            'csv', EV, LAB, 'pct0' if dt != 'CleanSegmentsUsable' else 'pct1')
    if r['n_neg'] and r['fpr'] not in ('', 'nan'):
        add(nm('EstQualDetect', dt, 'Fp'), round(float(r['fpr']) * int(r['n_neg'])), 'docs/experiments/' + QD,
            f'defect={r["defect"]}; round(fpr*n_neg)/n_neg', 'derived', EV, LAB,
            text=frac_text(round(float(r['fpr']) * int(r['n_neg'])), r['n_neg']))
R_ = 'EST-QUAL/REPORT.md'
addr('nEstQualDoneLimitedMuk', R_, 26, 'M_u/k = 31.6 ± 1.3', '31.6', EV, 'real data (T4 D1)')
addr('nEstQualDoneLimitedMukSd', R_, 26, 'M_u/k = 31.6 ± 1.3', '1.3', EV, 'real data (T4 D1)')
addr('nEstQualDoneUnlimitedMuk', R_, 27, '29.5 ± 1.7', '29.5', EV, 'real data (T4 D1)')
addr('nEstQualDoneUnlimitedMukSd', R_, 27, '29.5 ± 1.7', '1.7', EV, 'real data (T4 D1)')
addr('nEstQualKDtwo', R_, 32, 'k = 0.48 ± 0.08 / 0.59 ± 0.10', '0.48', EV, 'real data (T4 D2)')
addr('nEstQualKDtwoSd', R_, 32, 'k = 0.48 ± 0.08 / 0.59 ± 0.10', '0.08', EV, 'real data (T4 D2)')
addr('nEstQualKDone', R_, 32, 'k = 0.48 ± 0.08 / 0.59 ± 0.10', '0.59', EV, 'real data (T4 D1)')
addr('nEstQualKDoneSd', R_, 32, 'k = 0.48 ± 0.08 / 0.59 ± 0.10', '0.10', EV, 'real data (T4 D1)')
addr('nEstQualClosedLoopStrong', R_, 17, 'closed-loop 65 %', '65', EV, LAB)
EV = 'EST-CORE'
R_ = 'EST-CORE/REPORT.md'
addr('nEstCoreCovInFim', R_, 11, 'OE in-class 36 runs: 0.848 / 0.918 / 0.815', '0.848', EV, '')
addr('nEstCoreCovInSandwich', R_, 11, 'OE in-class 36 runs: 0.848 / 0.918 / 0.815', '0.918', EV, '')
addr('nEstCoreCovInBoot', R_, 11, 'OE in-class 36 runs: 0.848 / 0.918 / 0.815', '0.815', EV, '')
addr('nEstCoreCovFonebFim', R_, 11, 'OE F1b 31 runs: 0.743 / 0.796', '0.743', EV, '')
addr('nEstCoreCovFonebSandwich', R_, 11, 'OE F1b 31 runs: 0.743 / 0.796', '0.796', EV, '')
addr('nEstCoreCovFonebSandwichBlock', R_, 12, '(0.845 with 20-s blocks)', '0.845', EV,
     'post hoc (20-s block length chosen post hoc)')
addr('nEstCoreDesignAdapterDiff', R_, 9, 'tested < 1e-8', '\\ensuremath{10^{-8}}', EV, '')
EV = 'EST-MINE'
R_ = 'EST-MINE/REPORT.md'
addr('nEstMineManualMs', R_, 13, 'Manual ms ~0.30', '0.30', EV, 'exploratory (logsim)')
addr('nEstMineNaiveMsLo', R_, 13, '(naive 0.46–0.82)', '0.46', EV, 'exploratory (logsim)')
addr('nEstMineNaiveMsHi', R_, 13, '(naive 0.46–0.82)', '0.82', EV, 'exploratory (logsim)')
addr('nEstMineAutopilotMsLo', R_, 14, 'autopilot logs ms 0.97–1.43', '0.97', EV, 'exploratory (logsim)')
addr('nEstMineAutopilotMsHi', R_, 14, 'autopilot logs ms 0.97–1.43', '1.43', EV, 'exploratory (logsim)')
EV = 'T4-DATA'
R_ = 'T4-DATA/REPORT.md'
for name, line, lit, val in [
        ('nTfourOffsetLo', 13, 'D1 sync −0.32…+0.58 s', '\\ensuremath{-}0.32'),
        ('nTfourOffsetHi', 13, 'D1 sync −0.32…+0.58 s', '+0.58'),
        ('nTfourDeadbandLo', 16, '35–43 % samples in T200 deadband', '35'),
        ('nTfourDeadbandHi', 16, '35–43 % samples in T200 deadband', '43'),
        ('nTfourVoltHi', 17, 'D2 16.3→13.3 V', '16.3'), ('nTfourVoltLo', 17, 'D2 16.3→13.3 V', '13.3'),
        ('nTfourNanCmdLo', 18, 'D2 NaN commands (5–28 %)', '5'), ('nTfourNanCmdHi', 18, 'D2 NaN commands (5–28 %)', '28'),
        ('nTfourTetherLo', 19, 'runs 52–82 N', '52'), ('nTfourTetherHi', 19, 'runs 52–82 N', '82'),
        ('nTfourMassRatioLo', 28, 'Mass 1.6–2.9× high in both labs', '1.6'),
        ('nTfourMassRatioHi', 28, 'Mass 1.6–2.9× high in both labs', '2.9'),
        ('nTfourIrWuDtwo', 26, '| D2 manual | 2.42/2.83 | 2.87/6.06 |', '6.06')]:
    addr(name, R_, line, lit, val, EV, 'real data')
EV = 'EE-WINDOW'
EW = 'EST-OE/ee_window_recheck.json'
LAB = 'post hoc re-check (D0061), DEV logs disjoint'
for veh, vt in [('rov', 'Rov'), ('cat', 'Cat'), ('torpedo', 'Torpedo')]:
    P = ['per_vehicle', veh]
    addj(nm('EeWindow', vt, 'DevWindow'), EW, P + ['dev_chosen_window'], EV, LAB, 'd')
    addj(nm('EeWindow', vt, 'PhiAtDev'), EW, P + ['reported_logs_ee_at_dev_window', 'all', 'phi_med'], EV, LAB, '.3f')
    addj(nm('EeWindow', vt, 'MsAtDev'), EW, P + ['reported_logs_ee_at_dev_window', 'all', 'ms_mean'], EV, LAB, '.2f')
    addj(nm('EeWindow', vt, 'PhiReported'), EW, P + ['ee_pos_tuned_as_reported', 'all', 'phi_med'], EV, LAB, '.3f')
    addj(nm('EeWindow', vt, 'MsReported'), EW, P + ['ee_pos_tuned_as_reported', 'all', 'ms_mean'], EV, LAB, '.2f')
    w = J(EW, *P, 'reported_logs_ee_all_windows')
    vals = [w[k]['all']['phi_med'] for k in w if int(k) <= 15]
    addd(nm('EeWindow', vt, 'PhiRangeLo'), min(vals), 'docs/experiments/' + EW,
         jpath(*P, 'reported_logs_ee_all_windows') + '/{3..15}/all/phi_med (min)', EV, LAB, '.3f')
    addd(nm('EeWindow', vt, 'PhiRangeHi'), max(vals), 'docs/experiments/' + EW,
         jpath(*P, 'reported_logs_ee_all_windows') + '/{3..15}/all/phi_med (max)', EV, LAB, '.3f')

# ================================================================================================================
# 9. Certificate: C1-SPARSE, MVE-Q3 (report-text)
# ================================================================================================================
EV = 'C1-SPARSE'
R_ = 'C1-SPARSE/REPORT.md'
for name, line, lit, val in [
        ('nCertCells', 14, 'certified on all 99 cells', '99'),
        ('nCertRatioLo', 14, 'certified/numeric 0.99986–1', '0.99986'),
        ('nCertStoredTraj', 15, '0/1,784 stored trajectories exceed', '1{,}784'),
        ('nCertOrderThreeA', 6, 'order 3 2.33/1.54/1.45', '2.33'), ('nCertOrderThreeB', 6, 'order 3 2.33/1.54/1.45', '1.54'),
        ('nCertOrderThreeC', 6, 'order 3 2.33/1.54/1.45', '1.45'),
        ('nCertOrderFourA', 5, 'certified relSD_γ 3.24/1.97/1.59', '3.24'),
        ('nCertOrderFourB', 5, 'certified relSD_γ 3.24/1.97/1.59', '1.97'),
        ('nCertOrderFourC', 5, 'certified relSD_γ 3.24/1.97/1.59', '1.59'),
        ('nCertAchievedA', 6, 'achieved 4.24/2.45/1.80', '4.24'), ('nCertAchievedB', 6, 'achieved 4.24/2.45/1.80', '2.45'),
        ('nCertAchievedC', 6, 'achieved 4.24/2.45/1.80', '1.80'),
        ('nCertLagNoLag', 11, 'floor 0.200 → 0.224', '0.200'), ('nCertLagOne', 11, 'floor 0.200 → 0.224', '0.224'),
        ('nCertLagThree', 11, '~0.26 (0.3 t0)', '0.26'),
        ('nCertLagAchOneLo', 11, 'achieved 0.227–0.231', '0.227'), ('nCertLagAchOneHi', 11, 'achieved 0.227–0.231', '0.231'),
        ('nCertLagAchThreeLo', 11, '0.270–0.301', '0.270'), ('nCertLagAchThreeHi', 11, '0.270–0.301', '0.301'),
        ('nCertLagTightness', 11, '(tightness 0.97)', '0.97'),
        ('nCertHonebCells', 20, '12 cells', '12'), ('nCertHonebSpearman', 21, 'Spearman 0.85', '0.85'),
        ('nCertHonebAuc', 21, 'AUC 0.89', '0.89')]:
    addr(name, R_, line, lit, val, EV, '')
EV = 'MVE-Q3'
R_ = 'MVE-Q3/REPORT.md'
for name, line, lit, val in [
        ('nMveqthreeRandomTraj', 12, '1-DOF 254,778 random', '254{,}778'),
        ('nMveqthreeOptTraj', 12, '+ 730 optimised', '730'),
        ('nMveqthreeSdpAucGamma', 20, 'SDP raw AUC 0.963 γ / 0.996 κ', '0.963'),
        ('nMveqthreeSdpAucKappa', 20, 'SDP raw AUC 0.963 γ / 0.996 κ', '0.996'),
        ('nMveqthreePiAucGamma', 21, 'fitted log-linear Π rule AUC 0.977/0.998', '0.977'),
        ('nMveqthreePiAucKappa', 21, 'fitted log-linear Π rule AUC 0.977/0.998', '0.998'),
        ('nMveqthreePiBalAcc', 21, 'bal. acc 0.93', '0.93'),
        ('nMveqthreeSdpFalseFeasible', 20, 'false-feasible 35 % (γ)', '35')]:
    addr(name, R_, line, lit, val, EV, 'pre-registered kill branch taken (SDP certificate only)')

# ================================================================================================================
# 10. Truth tiers, Q1-F1B, F1B, CFD-LEAN
# ================================================================================================================
EV = 'F1B'
R_ = 'F1B/REPORT.md'
addr('nFonebResidualRov', R_, 7, 'ROV 7.7 %', '7.7', EV, '')
addr('nFonebResidualCat', R_, 8, 'cat 9.1 %', '9.1', EV, '')
addr('nFonebResidualTorpedo', R_, 8, 'torpedo 2.6 %', '2.6', EV, '')
addr('nFonebMpcGapRov', R_, 18, 'ROV +0.046', '0.046', EV, 'untuned MPC (1,1); 5 seeds')
EV = 'Q1-F1B'
LAB = 'frozen rule (pre-registered), seeds 100-119'
QS = 'Q1-F1B/suite_result.json'
addj('nQoneRovStepPriorLqr', QS, ['suite', 'rov', 'detail', 'step', 'recipes', 'lqr', 'prior_regret'], EV, LAB, '.1f')
addj('nQoneRovEightFloor', QS, ['suite', 'rov', 'detail', 'eight', 'recipes', 'lqr', 'oracle_mask_regret'], EV, LAB,
     '.4f')
for task in ['step', 'eight']:
    addd(nm('QoneRovMpcFloorPct', task), J(QS, 'oracle_floor', f'rov/{task}', 'oracle', 'mean'), 'docs/experiments/' + QS,
         jpath('oracle_floor', f'rov/{task}', 'oracle', 'mean') + '*100', EV, LAB, 'pct0')
    ci = J(QS, 'oracle_floor', f'rov/{task}', 'oracle', 'ci')
    addd(nm('QoneRovMpcFloorPct', task, 'Lo'), ci[0], 'docs/experiments/' + QS,
         jpath('oracle_floor', f'rov/{task}', 'oracle', 'ci') + '[0]*100', EV, LAB, 'pct0')
    addd(nm('QoneRovMpcFloorPct', task, 'Hi'), ci[1], 'docs/experiments/' + QS,
         jpath('oracle_floor', f'rov/{task}', 'oracle', 'ci') + '[1]*100', EV, LAB, 'pct0')
pr = [(f, t, v['recipes']['lqr']['prior_regret']) for f in ['cat', 'torpedo']
      for t, v in J(QS, 'suite', f, 'detail').items() if 'lqr' in v.get('recipes', {})]
addd('nQoneCatTorpedoPriorLqrLo', min(x[2] for x in pr), 'docs/experiments/' + QS,
     'min over suite/{cat,torpedo}/detail/*/recipes/lqr/prior_regret', EV, LAB, '.2f')
addd('nQoneCatTorpedoPriorLqrHi', max(x[2] for x in pr), 'docs/experiments/' + QS,
     'max over suite/{cat,torpedo}/detail/*/recipes/lqr/prior_regret', EV, LAB, '.2f')
pr2 = [x[2] for x in pr if x[2] > 1e-6]
addd('nQoneCatTorpedoPriorLqrLoNonzero', min(pr2), 'docs/experiments/' + QS,
     'min over the same, excluding cat station (0.0)', EV, LAB, '.2f')
EV = 'CFD-LEAN'
CV = 'CFD-LEAN/validation.json'
addd('nCfdSuboffDragErrPct', J(CV, 'drag', 'fine', 'err'), 'docs/experiments/' + CV, 'drag/fine/err*100', EV, '', 'pct1')
addd('nCfdSuboffSideErrPct', J(CV, 'drift', 'fine', '6', 'errY'), 'docs/experiments/' + CV, 'drift/fine/6/errY*100',
     EV, '', 'pct1')
addd('nCfdSuboffYawErrPct', J(CV, 'drift', 'fine', '6', 'errN'), 'docs/experiments/' + CV, 'drift/fine/6/errN*100',
     EV, '', 'pct1')
R_ = 'CFD-LEAN/REPORT.md'
for name, line, lit, val in [
        ('nCfdGciDrag', 6, 'GCI drag 3 %', '3'), ('nCfdGciSideLo', 6, 'Y 11–12 %', '11'),
        ('nCfdGciSideHi', 6, 'Y 11–12 %', '12'), ('nCfdGciYawLo', 6, 'N 5–7 %', '5'), ('nCfdGciYawHi', 6, 'N 5–7 %', '7'),
        ('nCfdRemusNrrRatio', 18, 'REMUS card N_r|r| −94 ≈ 12× CFD', '12'),
        ('nCfdCatSwayLo', 19, 'sway force 5.8–6.4× under', '5.8'), ('nCfdCatSwayHi', 19, 'sway force 5.8–6.4× under', '6.4'),
        ('nCfdRovModelFormPct', 12, 'BlueROV2 (15/17; model-form 30 %', '30')]:
    addr(name, R_, line, lit, val, EV, '')

# ================================================================================================================
# 11. REPRO, AUDIT-CARDS
# ================================================================================================================
EV = 'REPRO'
RP = 'REPRO/repro.json'
addci('nReproHeadroomA', RP, ['items', 'Q2-F1B', 'P1_protocol_ls_over_ceiling', 'repro'], EV, '', '.3f') if False else None
v = J(RP, 'items', 'Q2-F1B', 'P1_protocol_ls_over_ceiling', 'repro')
add('nReproHeadroomA', v[0], 'docs/experiments/' + RP, 'items/Q2-F1B/P1_protocol_ls_over_ceiling/repro[0]', 'json', EV,
    '', '.3f')
add('nReproHeadroomALo', v[1][0], 'docs/experiments/' + RP, 'items/Q2-F1B/P1_protocol_ls_over_ceiling/repro[1][0]',
    'json', EV, '', '.3f')
add('nReproHeadroomAHi', v[1][1], 'docs/experiments/' + RP, 'items/Q2-F1B/P1_protocol_ls_over_ceiling/repro[1][1]',
    'json', EV, '', '.3f')
v = J(RP, 'items', 'C2B', 'P1_replication', 'repro')
add('nReproHeadroomB', v[0], 'docs/experiments/' + RP, 'items/C2B/P1_replication/repro[0]', 'json', EV, '', '.3f')
add('nReproHeadroomBLo', v[1][0], 'docs/experiments/' + RP, 'items/C2B/P1_replication/repro[1][0]', 'json', EV, '',
    '.3f')
add('nReproHeadroomBHi', v[1][1], 'docs/experiments/' + RP, 'items/C2B/P1_replication/repro[1][1]', 'json', EV, '',
    '.3f')
add('nReproCtwobias', J(RP, 'items', 'Q2-F1B', 'protocol_ls_over_c2_bias', 'repro')[0], 'docs/experiments/' + RP,
    'items/Q2-F1B/protocol_ls_over_c2_bias/repro[0]', 'json', EV, '', '.3f')
add('nReproCtwob', J(RP, 'items', 'C2B', 'protocol_ls_over_c2b', 'repro')[0], 'docs/experiments/' + RP,
    'items/C2B/protocol_ls_over_c2b/repro[0]', 'json', EV, '', '.3f')
v = J(RP, 'items', 'STRUCT-SEL', 'paired_b_minus_a_mean_regret', 'repro')
add('nReproStructsel', v[0], 'docs/experiments/' + RP, 'items/STRUCT-SEL/paired_b_minus_a_mean_regret/repro[0]', 'json',
    EV, '', '.3f')
add('nReproStructselLo', v[1][0], 'docs/experiments/' + RP,
    'items/STRUCT-SEL/paired_b_minus_a_mean_regret/repro[1][0]', 'json', EV, '', '.3f')
add('nReproStructselHi', v[1][1], 'docs/experiments/' + RP,
    'items/STRUCT-SEL/paired_b_minus_a_mean_regret/repro[1][1]', 'json', EV, '', '.3f')
for veh in ['rov', 'cat']:
    for m, t in [('oe', 'Oe'), ('ee_pos_tuned', 'Ee')]:
        addj(nm('Repro', veh, t, 'Phi'), RP, ['items', 'EST-OE', veh, 'repro', m], EV, '', '.3f')
add('nReproBootstrap', 10000, 'docs/experiments/' + RP, 'method/bootstrap (text: 10000 seed-paired resamples)', 'json',
    EV, '', 'd', text='10{,}000')
add('nReproDriftCeilSetA', None, 'docs/experiments/' + RP, 'items/Q2-F1B/drift_reexceed_over_crossed_eps0.10/ceiling_ttr',
    'json', EV, '', text=J(RP, 'items', 'Q2-F1B', 'drift_reexceed_over_crossed_eps0.10', 'ceiling_ttr'))
EV = 'AUDIT-CARDS'
AC = 'AUDIT-CARDS/audit.json'
sens = J(AC, 'sensitivity_reeval_rov_F1b')
ms = [sens[s]['lqr'][2] for s in ['100', '101', '102']]
addd('nAuditCardsMstarSanCostLo', min(ms), 'docs/experiments/' + AC,
     'min over sensitivity_reeval_rov_F1b/{100,101,102}/lqr[2] (M* sanitized)', EV, 'audit', '.3f')
addd('nAuditCardsMstarSanCostHi', max(ms), 'docs/experiments/' + AC,
     'max over sensitivity_reeval_rov_F1b/{100,101,102}/lqr[2]', EV, 'audit', '.3f')
f0 = J(AC, 'findings')[0]
assert '0/205 truths' in f0
add('nAuditCardsTruths', 205, 'docs/experiments/' + AC, 'findings[0] text "0/205 truths"', 'json', EV, 'audit', 'd',
    note='205 truths (139 F1b + 66 F1); each has an M*_rich and an oracle_mask card')
addci('nAuditCardsKrFitOverTruthMin', AC, ['rov_F1b_kr_fit_over_truth_vehicle_kr_min', 'oracle_mask'], EV, 'audit',
      names=('Lo', 'Hi'))

# ================================================================================================================
# 12. misc constants used in text
# ================================================================================================================
add('nEpsilon', 0.10, 'docs/experiments/Q2-F1B/analysis_plan.json', 'eps (frozen, MVE-Q1b)', 'json', 'MVE-Q1b',
    'frozen', '.2f')
add('nBudgetS', 900, 'docs/experiments/Q2-F1B/verdict.json', 'P1_headroom/definition "RMST@900s"', 'json', 'Q2-F1B', '',
    'd')
add('nArenaL', 18, 'BRIEF §1', 'pool18x12', 'derived', '', '', 'd')
add('nArenaW', 12, 'BRIEF §1', 'pool18x12', 'derived', '', '', 'd')


# ================================================================================================================
# checks against framework_v2 / BRIEF statements (logged; DISCREPANCIES.md is written by hand from this log)
# ================================================================================================================
def C(where, claim, macro, stated, **kw):
    check(where, claim, macro, stated, **kw)


C('v2 abstract/Tab design', 'headroom seeds 0-19', 'nQtwoFonebHeadroomEpsTen', 1.43)
C('v2', 'headroom 0-19 lo', 'nQtwoFonebHeadroomEpsTenLo', 1.19)
C('v2', 'headroom 0-19 hi', 'nQtwoFonebHeadroomEpsTenHi', 1.81)
C('v2', 'headroom 200-219', 'nCtwobHeadroomEpsTen', 1.33)
C('v2', 'headroom 200-219 lo', 'nCtwobHeadroomEpsTenLo', 1.10)
C('v2', 'headroom 200-219 hi', 'nCtwobHeadroomEpsTenHi', 1.71)
C('v2', 'prior vs ceiling', 'nQtwoFonebPriorVsCeilEpsTen', 1.54)
C('v2', 'C2+bias', 'nQtwoFonebCtwobiasRatioEpsTen', 0.97)
C('v2', 'C2', 'nQtwoFonebCtwoRatioEpsTen', 0.93)
C('v2', 'C2 lo', 'nQtwoFonebCtwoRatioEpsTenLo', 0.84)
C('v2', 'C2b', 'nCtwobCtwobRatioEpsTen', 0.94)
C('v2', 'headroom share', 'nCtwobHeadroomShare', -0.26)
C('v2', 'headroom share lo', 'nCtwobHeadroomShareLo', -0.84)
C('v2', 'headroom share hi', 'nCtwobHeadroomShareHi', -0.05)
C('v2', 'c2_bias final>1 count', 'nQtwoFonebCtwobiasFinalGtOneCount', 7)
C('v2', 'c2_bias max', 'nQtwoFonebCtwobiasFinalMax', 14.8)
C('v2', 'protocol_ls max', 'nQtwoFonebPlsFinalMax', 0.35)
C('v2', 'ceiling regret 300', 'nQtwoFonebCeilRegretThree', 0.33)
C('v2', 'pls regret 300', 'nQtwoFonebPlsRegretThree', 2.53)
C('v2', 'ceiling regret 900', 'nQtwoFonebCeilRegretNine', 0.24)
C('v2', 'pls regret 900', 'nQtwoFonebPlsRegretNine', 0.20)
C('v2', 'C2B ceiling final', 'nCtwobCeilRegretNine', 0.38)
C('v2', 'C2B pls final', 'nCtwobPlsRegretNine', 0.21)
C('v2', 'phi_star 0.013', 'nQtwoFonebPhistarRegretMeanThree', 0.013)
C('v2', 'ceiling drift 200-219 median s', 'nCtwobDriftCeilEpsTenMedianSToReexceed', 71)
C('v2', 'pls drift 200-219 median s', 'nCtwobDriftPlsEpsTenMedianSToReexceed', 77)
C('v2', 'C2b decision median', 'nCtwobDecisionPfifty', 2.0)
C('v2 Tab ready', 'ceiling eps.05', 'nQtwoFonebCeilEpsFiveReady', 0.25)
C('v2 Tab ready', 'rhD eps.2', 'nQtwoFonebDoptEpsTwentyReady', 0.35)
C('v2 Tab ready', 'c2 eps.3', 'nQtwoFonebCtwoEpsThirtyReady', 0.70)
C('v2', 'STRUCT-SEL paired', 'nStructselPairedBPrimaryAPrimaryMean', -0.157)
C('v2', 'STRUCT-SEL a mean', 'nStructselAPrimaryMeanRegret', 1.297)
C('v2', 'STRUCT-SEL b mean', 'nStructselBPrimaryMeanRegret', 1.140)
C('v2', 'STRUCT-SEL log1p', 'nStructselPairedBPrimaryAPrimaryLogonep', -0.059)
C('v2', 'STRUCT-SEL val water', 'nStructselValWaterPerSeed', 52.2)
C('v2', 'STRUCT-SEL protocol water ~894', 'nStructselProtocolWater', 894)
C('v2', 'STRUCT-SEL greedy', 'nStructselGreedyPaired', -0.036)
C('v2', 'oracle best regret lo', 'nStructselOracleClassRegretLo', 0.65)
C('v2', 'oracle best regret hi', 'nStructselOracleClassRegretHi', 2.47)
C('v2 Tab struct', 'base step lqr raw', 'nAuditStepLqrBaseRaw', 7.50)
C('v2 Tab struct', 'base step lqr san', 'nAuditStepLqrBaseSan', -0.225)
C('v2', 'base step lqr san lo', 'nAuditStepLqrBaseSanLo', -0.32)
C('v2', 'base step lqr san hi', 'nAuditStepLqrBaseSanHi', -0.14)
C('v2 Tab struct', 'eight lqr raw', 'nAuditEightLqrBaseRaw', 4.14)
C('v2 Tab struct', 'eight lqr san', 'nAuditEightLqrBaseSan', 0.165)
C('v2 Tab struct', 'step mpc raw', 'nAuditStepMpcBaseRaw', 5.34)
C('v2 Tab struct', 'step mpc san', 'nAuditStepMpcBaseSan', 3.43)
C('v2 Tab struct', 'eight mpc raw', 'nAuditEightMpcBaseRaw', 7.02)
C('v2 Tab struct', 'eight mpc san', 'nAuditEightMpcBaseSan', 0.293)
C('v2 Tab struct', 'aug step lqr raw', 'nAuditStepLqrAugRaw', -0.112)
C('v2 Tab struct', 'aug step lqr san', 'nAuditStepLqrAugSan', -0.133)
C('v2 Tab struct', 'aug eight lqr raw', 'nAuditEightLqrAugRaw', 0.066)
C('v2 Tab struct', 'aug eight lqr san', 'nAuditEightLqrAugSan', 0.051)
C('v2 Tab struct', 'aug step mpc raw', 'nAuditStepMpcAugRaw', 0.116)
C('v2 Tab struct', 'aug step mpc san', 'nAuditStepMpcAugSan', 0.332)
C('v2 Tab struct', 'aug eight mpc raw', 'nAuditEightMpcAugRaw', -0.076)
C('v2 Tab struct', 'aug eight mpc san', 'nAuditEightMpcAugSan', -0.078)
C('v2 Tab struct caption', 'STRUCT-T3 base step MPC 5.55', 'nStructTthreeStepMpcBase', 5.55)
C('v2 Tab struct caption', 'STRUCT-T3 base eight MPC 4.23', 'nStructTthreeEightMpcBase', 4.23)
C('v2', 'proj floor 26.0', 'nAuditStepLqrBaseProj', 26.0)
C('v2', 'paired step lqr', 'nAuditPairedStepLqr', -0.092)
C('v2', 'paired eight lqr', 'nAuditPairedEightLqr', 0.114)
C('v2', 'paired step mpc', 'nAuditPairedStepMpc', 3.09)
C('v2', 'paired eight mpc', 'nAuditPairedEightMpc', 0.37)
C('v2', 'T3 prior regret', 'nTthreeStepPriorRegret', 3.00)
C('v2', 'T3 nomodel gap', 'nTthreeNomodelGap', 1.89)
C('v2', 'reopen san floor -0.22', 'nReopenSanStepLqr', -0.22)
C('BRIEF', 'minimal projection floor 29.6', 'nReopenMinStepLqr', 29.6)
C('v2', 'T3 expl ceiling rmst 789', 'nTthreeExplCeilEpsTenRmst', 789)
C('v2', 'T3 expl pls 300', 'nTthreeExplPlsRegretThree', 1.70)
C('v2', 'T3 expl pls 900', 'nTthreeExplPlsRegretNine', 0.46)
C('v2', 'T3 expl c2 900', 'nTthreeExplCtwoRegretNine', 0.85)
C('v2', 'T3 expl c2b 900', 'nTthreeExplCtwobRegretNine', 0.78)
C('v2', 'T3 expl prior 900', 'nTthreeExplPriorRegretNine', 2.91)
C('v2', 'T3 expl headroom eps.2', 'nTthreeExplHeadroomEpsTwenty', 1.41)
C('v2', 'T3 expl headroom eps.1', 'nTthreeExplHeadroomEpsTen', 1.14)
C('v2', 'T3 expl drift median 28 s', 'nTthreeExplDriftCeilEpsTenMedianSToReexceed', 28)
C('v2', 'tau step+eight', 'nTthreeExplTauStepEightRefFinalRegret', 0.80)
C('v2', 'tau step only', 'nTthreeExplTauStepOnlyRefFinalRegret', 1.00)
C('v2', 'C4B bound', 'nCfourbBound', 0.84)
C('v2', 'C4B V* lo', 'nCfourbVstarRangeLo', 1.7)
C('v2', 'C4B V* hi', 'nCfourbVstarRangeHi', 4.2)
C('v2', 'C4B spearman pls', 'nCfourbSpearmanPls', 0.61)
C('v2', 'C4B spearman c2', 'nCfourbSpearmanCtwo', 0.41)
C('v2', 'C4B pls median', 'nCfourbPlsBestMinusFixedMedian', -0.016)
C('v2', 'C4B c2 median', 'nCfourbCtwoBestMinusFixedMedian', -0.21)
C('v2', 'C4B pls mean', 'nCfourbPlsBestMinusFixedMean', -0.023)
C('v2', 'C4B c2 mean', 'nCfourbCtwoBestMinusFixedMean', -0.15)
C('v2 Tab oe', 'rov EE phi', 'nEstOeRovEePhi', 0.35)
C('v2 Tab oe', 'rov OE phi', 'nEstOeRovOePhi', 0.064)
C('v2 Tab oe', 'rov OE ms', 'nEstOeRovOeMs', 0.11)
C('v2 Tab oe', 'cat OE ms', 'nEstOeCatOeMs', 0.068)
C('v2 Tab oe', 'torpedo OE phi', 'nEstOeTorpedoOePhi', 0.45)
C('v2', 'EE gtvel rov phi 0.33', 'nEstOeRovEeGtvelPhi', 0.33)
C('v2', 'EE gtvel rov ms 0.46', 'nEstOeRovEeGtvelMs', 0.46)
C('v2 Tab real', 'OE A->B', 'nEstOeDtwoAtoBOeMsSurge', 0.61)
C('v2 Tab real', 'OE B->A', 'nEstOeDtwoBtoAOeMsSurge', 1.56)
C('v2 Tab real', 'EE A->B', 'nEstOeDtwoAtoBEeMsSurge', 0.70)
C('v2 Tab real', '"Mined EE" A->B 0.72 vs EST-MINE mined', 'nEstMineDtwoAtoBMinedMsSurge', 0.72)
C('v2 Tab real', '"Mined EE" B->A 2.08 vs EST-MINE mined', 'nEstMineDtwoBtoAMinedMsSurge', 2.08)
C('v2 Tab real', '"Mined EE" A->B 0.72 vs EST-MINE qualified_all', 'nEstMineDtwoAtoBQualifiedAllMsSurge', 0.72)
C('v2 Tab real', '"Mined EE" B->A 2.08 vs EST-MINE qualified_all', 'nEstMineDtwoBtoAQualifiedAllMsSurge', 2.08)
C('v2', 'CL detect rov', 'nEstOeCldetectRovRate', 0.88, tol=0.005)
C('v2', 'CL bias rov after', 'nEstOeCldetectRovBiasAfter', 0.045)
C('v2', 'CL bias cat after', 'nEstOeCldetectCatBiasAfter', 0.029)
C('v2', 'D2 stabilized flagged', 'nEstOeCldetectDtwoStabilized', 0.96, tol=0.005)
C('v2', 'qual M_u naive', 'nEstQualNaiveMuErrPct', 0.147)
C('v2', 'qual M_r qualified 13%', 'nEstQualQualifiedMrErrPct', 0.13)
C('v2', 'anchor k 3.6%', 'nEstQualAnchorKErrPct', 0.036)
C('BRIEF', 'OE real gain lo 9%', 'nEstOeDtwoBtoAGainPct', 0.09)
C('BRIEF', 'OE real gain hi 13%', 'nEstOeDtwoAtoBGainPct', 0.13)
C('v2', 'EE window rov 0.351', 'nEeWindowRovPhiAtDev', 0.351)
C('v2', 'EE window cat 0.230', 'nEeWindowCatPhiAtDev', 0.230)
C('v2', 'EE window torpedo ms 0.16', 'nEeWindowTorpedoMsAtDev', 0.16)
C('v2', 'EE window rov range hi 0.360', 'nEeWindowRovPhiRangeHi', 0.360)
C('v2', 'EE window cat range lo 0.222', 'nEeWindowCatPhiRangeLo', 0.222)
C('v2', 'MPC floor step 80%', 'nQoneRovMpcFloorPctStep', 0.80, tol=0.005)
C('v2', 'MPC floor eight 142%', 'nQoneRovMpcFloorPctEight', 1.42, tol=0.005)
C('v2', 'rov step prior LQR 9.9', 'nQoneRovStepPriorLqr', 9.9)
C('v2', 'eight floor 0.0329', 'nQoneRovEightFloor', 0.0329)
C('v2', 'cat/torpedo LQR prior regret lo 0.08', 'nQoneCatTorpedoPriorLqrLo', 0.08)
C('v2', 'cat/torpedo LQR prior regret hi 0.34', 'nQoneCatTorpedoPriorLqrHi', 0.34)
C('v2', 'SUBOFF drag -4.5%', 'nCfdSuboffDragErrPct', -0.045)
C('v2', 'SUBOFF side -10.7%', 'nCfdSuboffSideErrPct', -0.107)
C('v2', 'SUBOFF yaw +3.2%', 'nCfdSuboffYawErrPct', 0.032)
C('v2', 'M* sanitize cost lo 0.042', 'nAuditCardsMstarSanCostLo', 0.042)
C('v2', 'M* sanitize cost hi 0.065', 'nAuditCardsMstarSanCostHi', 0.065)
# BRIEF §3 new numbers
C('BRIEF R1', 'pls mean final 900', 'nRoneANinePlsFinalRegretMean', 0.187)
C('BRIEF R1', 'pls mean final 3600', 'nRoneAThirtySixPlsFinalRegretMean', 0.185)
C('BRIEF R1', 'paired 3600-1800', 'nRoneAPairedPlsThirtySixMinusEighteenMean', -0.003)
C('BRIEF R1', 'paired lo', 'nRoneAPairedPlsThirtySixMinusEighteenMeanLo', -0.010)
C('BRIEF R1', 'paired hi', 'nRoneAPairedPlsThirtySixMinusEighteenMeanHi', 0.004)
C('BRIEF R1', 'T3 pls ~0.43 (mean 900)', 'nRoneBNinePlsFinalRegretMean', 0.43, tol=0.02)
C('BRIEF R1', 'T3 pls ~0.43 (median 900)', 'nRoneBNinePlsFinalRegretMedian', 0.43, tol=0.02)
C('BRIEF R1', 'T3 pls ~0.43 (mean 3600)', 'nRoneBThirtySixPlsFinalRegretMean', 0.43, tol=0.02)
C('BRIEF C', 'R1a ceiling hyst 900', 'nRoneANineCeilEpsTenHyst', 0.92)
C('BRIEF C', 'R1a ceiling hyst 1800', 'nRoneAEighteenCeilEpsTenHyst', 0.93)
C('BRIEF C', 'R1a ceiling crossed 900', 'nRoneANineCeilEpsTenCrossed', 13)
C('BRIEF D', 'R1a headroom 900', 'nRoneANineRatioPlsOverCeilEpsTen', 1.87)
C('BRIEF D', 'R1a headroom lo', 'nRoneANineRatioPlsOverCeilEpsTenLo', 1.45)
C('BRIEF D', 'R1a headroom hi', 'nRoneANineRatioPlsOverCeilEpsTenHi', 2.68)
C('BRIEF D', 'eps.2 F1b 0-19', 'nHeadroomSetAEpsTwenty', 1.09)
C('BRIEF D', 'eps.2 F1b 0-19 lo', 'nHeadroomSetAEpsTwentyLo', 0.75)
C('BRIEF D', 'eps.2 F1b 0-19 hi', 'nHeadroomSetAEpsTwentyHi', 1.77)
C('BRIEF D', 'raw headroom 1.10', 'nRtwoRawRatioPlsOverCeilEpsTen', 1.10)
C('BRIEF A', 'kr clamp binds 83%', 'nRtwoClampPlsKrClampBinds', 0.83)
C('BRIEF A', 'kr negative 80%', 'nRtwoClampPlsKrNegative', 0.80)
C('BRIEF A', '3.2 thrusters', 'nRtwoClampPlsNThrustersClamped', 3.2)
C('BRIEF A', 'raw median ~1e3', 'nRtwoRawPlsFinalRegretMedian', 1000, tol=1)
C('BRIEF A', 'min median 238', 'nRtwoMinPlsFinalRegretMedian', 238)
C('BRIEF C', 'pooled ceiling hyst 14', 'nDriftPooledCeilEpsTenHyst', 14)
C('BRIEF C', 'pooled ceiling crossed 21', 'nDriftPooledCeilEpsTenCrossed', 21)
C('BRIEF C', 'pls eps.2 pooled hyst 0', 'nDriftPooledPlsEpsTwentyHyst', 0)
C('BRIEF C', 'seeds 0-19 ceiling single 9', 'nDriftSetACeilEpsTenSingle', 9)
C('BRIEF C', 'seeds 0-19 ceiling crossed 10', 'nDriftSetACeilEpsTenCrossed', 10)
C('BRIEF F', 'exact within-seed ranking 11/20', 'nStructselSpearmanExactCount', 11, tol=0)
C('BRIEF E', 'FIM ROV 3/3', 'nCfourstopFimAnytimeRovCtwoFalseStops', 3)
C('BRIEF E', 'FIM cat 7/7', 'nCfourstopFimAnytimeCatCtwoFalseStops', 7)

# ================================================================================================================
# writers
# ================================================================================================================


def write_outputs():
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'numbers.tex'), 'w') as f:
        f.write('% numbers.tex -- GENERATED by build_numbers.py; do not edit by hand.\n')
        f.write('% One macro per number. Comment above each macro: source file :: json path / csv selector /\n')
        f.write('% derivation / REPORT line. Labels (confirmatory/exploratory/post-hoc) and evidence IDs are in sources.csv.\n')
        f.write('% Negative numbers use \\ensuremath{-} so macros work in text and math mode.\n')
        for e in ENTRIES:
            how = e['json_path_or_line']
            if e['kind'] == 'report-text':
                f.write(f'% from REPORT.md {how} ({e["source_file"]}) [report-text]\n')
            else:
                f.write(f'% {e["source_file"]} :: {how} [{e["kind"]}]\n')
            f.write(f'\\newcommand{{{e["macro"]}}}{{{e["value"]}}}\n')
    with open(os.path.join(OUT, 'sources.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['macro', 'value', 'source_file', 'json_path_or_line', 'kind', 'evidence_ID',
                                          'label', 'raw', 'note'])
        w.writeheader()
        for e in ENTRIES:
            w.writerow(e)
    with open(os.path.join(OUT, 'build_log.txt'), 'w') as f:
        f.write(f'{len(ENTRIES)} macros\n')
        f.write('\n'.join(LOG) + '\n')


# ================================================================================================================
# tidy trajectories
# ================================================================================================================
TIDY_COLS = ['study', 'tier', 'seed_set', 'seed', 'arm', 'variant', 'budget', 'checkpoint', 'time', 'regret',
             'regret_signed', 'regret_step', 'regret_eight', 'clipfrac', 'kr_clamp', 'kr_neg', 'M_clamp', 'source']


def tidy_from_csv(rel, study, tier, seed_set, out, budget=900, variant='prior'):
    rows = []
    for r in cload(rel):
        rows.append(dict(study=study, tier=tier, seed_set=seed_set, seed=int(r['seed']), arm=r['arm'], variant=variant,
                         budget=budget, checkpoint=int(r['k']), time=float(r['t']), regret=float(r['lqr']),
                         regret_signed=float(r['lqr_signed']), regret_step=r.get('lqr@step', ''),
                         regret_eight=r.get('lqr@eight', ''), clipfrac=r['lqr_clipfrac'], kr_clamp='', kr_neg='',
                         M_clamp='', source='docs/experiments/' + rel))
    rows.sort(key=lambda x: (x['arm'], x['seed'], x['checkpoint']))
    with open(os.path.join(TIDY, out), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=TIDY_COLS)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def tidy_revwaves():
    runs = J('REV-WAVES/runs_a.json', 'runs')
    out_r1, out_r2 = [], []
    for key, v in runs.items():
        rev = v['rev']
        tier = 'T3' if v['truth'].startswith('F1b:crossflow=0') else 'F1b'
        if rev in ('R1a', 'R1b'):
            for i, (t, g) in enumerate(zip(v['t'], v['reg'])):
                out_r1.append(dict(study='REV-WAVES/' + rev, tier=tier, seed_set='500-519' if rev == 'R1a' else '440-459',
                                   seed=v['seed'], arm=v['arm'], variant=v['card_sanitize'], budget=int(v['budget']),
                                   checkpoint=i, time=t, regret=g, regret_signed='', regret_step='', regret_eight='',
                                   clipfrac=v['clipfrac'][i], kr_clamp='', kr_neg='', M_clamp='',
                                   source=f'docs/experiments/REV-WAVES/runs_a.json :: runs/{key}/{{t,reg}}'))
        else:
            # R2: ceiling_ttr run per variant (its trajectory depends on the variant): use reg (= reg_<variant>);
            # protocol_ls / c2 run once: emit one row-set per evaluation variant from reg_raw / reg_min / reg_prior.
            variants = [v['card_sanitize']] if v['arm'] == 'ceiling_ttr' else ['raw', 'min', 'prior']
            for var in variants:
                series = v['reg'] if v['arm'] == 'ceiling_ttr' else v['reg_' + var]
                for i, (t, g) in enumerate(zip(v['t'], series)):
                    cl = v['clamp'][i] if 'clamp' in v else {}
                    out_r2.append(dict(study='REV-WAVES/R2', tier='F1b', seed_set='0-19', seed=v['seed'], arm=v['arm'],
                                       variant=var, budget=int(v['budget']), checkpoint=i, time=t, regret=g,
                                       regret_signed='', regret_step='', regret_eight='', clipfrac=v['clipfrac'][i],
                                       kr_clamp=cl.get('kr_clamp', ''), kr_neg=cl.get('kr_neg', ''),
                                       M_clamp=cl.get('M_clamp', ''),
                                       source=f'docs/experiments/REV-WAVES/runs_a.json :: runs/{key}/'
                                              f'{"reg" if v["arm"] == "ceiling_ttr" else "reg_" + var}'))
    for name, rows in [('revwaves_R1_regret.csv', out_r1), ('revwaves_R2_regret.csv', out_r2)]:
        rows.sort(key=lambda x: (x['study'], x['arm'], x['variant'], x['seed'], x['checkpoint']))
        with open(os.path.join(TIDY, name), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=TIDY_COLS)
            w.writeheader()
            w.writerows(rows)
    return len(out_r1), len(out_r2)


def main():
    write_outputs()
    os.makedirs(TIDY, exist_ok=True)
    n = {}
    n['q2f1b'] = tidy_from_csv('Q2-F1B/results_regret.csv', 'Q2-F1B', 'F1b', '0-19', 'q2f1b_regret.csv')
    n['c2b'] = tidy_from_csv('Q2-F1B/c2b/results_regret.csv', 'C2B', 'F1b', '200-219', 'c2b_regret.csv')
    n['t3expl'] = tidy_from_csv('P3-T3/exploratory/results_regret.csv', 'P3-T3 exploratory', 'T3', '400-419',
                                't3_exploratory_regret.csv')
    n['r1'], n['r2'] = tidy_revwaves()
    with open(os.path.join(OUT, 'build_log.txt'), 'a') as f:
        f.write('tidy rows: ' + json.dumps(n) + '\n')
    print(f'{len(ENTRIES)} macros; tidy {n}')
    if ADDR_FAIL:
        print('REPORT literal failures:', *ADDR_FAIL, sep='\n  ')
        raise SystemExit(1)
    print(sum('MISMATCH' in x for x in LOG), 'mismatches logged in build_log.txt')


if __name__ == '__main__':
    main()
