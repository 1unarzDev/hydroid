"""Build results/dashboard.html from results/*.csv and docs/LOG.md (``make dashboard``).

The page is the study's one results view: milestone state, real-data checks against baselines, world build status
and the latest log entries. Summary rows only (no corpus telemetry). Charts are drawn here as inline SVG on one
scale per chart, coloured from theme tokens.
"""
from __future__ import annotations

import csv
import html
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'

# state of each milestone, edited by the lead (ENGINEERING_LOOP §7)
MILESTONES = [
    ('M0', 'World', 'REALITY conditions in the simulator, SOURCES filled, real-data loaders', 'active'),
    ('M1', 'Core system', 'full pipeline end to end in the realistic world; beats field practice on dev', 'next'),
    ('M2', 'Frontier', 'beats the strongest tuned baseline on dev by a paper-worthy margin', 'next'),
    ('M3', 'Stress', 'real-data checks + adversary suite on fresh worlds', 'next'),
    ('M4', 'Paper', 'numbers from data held out after the last method change', 'next'),
]

STATUS_FILE = RES / 'status.csv'      # component,state,note   (lead-maintained)

CSS = """
:root{
  /* layout: a single reading column; summary strip, then one panel per check, log last */
  --bg:#f5f7f8; --panel:#ffffff; --fg:#14232b; --muted:#5b6b73; --line:#d9e1e5; --accent:#0e6f8a;
  --good:#1f7a4d; --warn:#a86a00; --bad:#b3352b; --idle:#8a979e;
  --s1:#0e6f8a; --s2:#c4741b; --s3:#6b5bb5; --s4:#3f8f5e; --s5:#9a4f6e;
  --display:'Space Grotesk',system-ui,sans-serif; --body:'Inter',system-ui,sans-serif; --mono:'JetBrains Mono',ui-monospace,monospace;
}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){
  --bg:#0f171b; --panel:#162227; --fg:#e3ecef; --muted:#93a4ab; --line:#26363d; --accent:#4cb8d6;
  --good:#4cc38a; --warn:#e0a53a; --bad:#ef6b5f; --idle:#6c7c83;
  --s1:#4cb8d6; --s2:#e8994a; --s3:#a596ec; --s4:#6fc690; --s5:#d68aa9; color-scheme:dark}}
:root[data-theme="dark"]{
  --bg:#0f171b; --panel:#162227; --fg:#e3ecef; --muted:#93a4ab; --line:#26363d; --accent:#4cb8d6;
  --good:#4cc38a; --warn:#e0a53a; --bad:#ef6b5f; --idle:#6c7c83;
  --s1:#4cb8d6; --s2:#e8994a; --s3:#a596ec; --s4:#6fc690; --s5:#d68aa9; color-scheme:dark}
body{background:var(--bg);color:var(--fg);font-family:var(--body);line-height:1.5}
.wrap{max-width:1060px;margin:0 auto;padding-block:28px 56px;padding-left:max(16px,env(safe-area-inset-left,0px));
  padding-right:max(16px,env(safe-area-inset-right,0px));display:flex;flex-direction:column;gap:22px}
header h1{font-family:var(--display);font-size:1.75rem;margin:0;letter-spacing:-.01em}
header p{margin:.2rem 0 0;color:var(--muted);max-width:68ch}
.stamp{font-family:var(--mono);font-size:.78rem;color:var(--muted)}
h2{font-family:var(--display);font-size:1.15rem;margin:0 0 .35rem;text-wrap:balance}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:16px 18px;min-width:0}
.panel>p.note{color:var(--muted);margin:.1rem 0 .8rem;max-width:72ch;font-size:.92rem}
.track{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px}
.ms{border:1px solid var(--line);border-radius:6px;padding:10px 12px;background:var(--panel);min-width:0}
.ms b{font-family:var(--mono);font-size:.8rem;color:var(--muted)} .ms h3{margin:.1rem 0;font-size:1rem;font-family:var(--display)}
.ms p{margin:0;font-size:.82rem;color:var(--muted)}
.ms.active{border-color:var(--accent);box-shadow:inset 3px 0 0 var(--accent)}
.ms.done{box-shadow:inset 3px 0 0 var(--good)}
.chip{display:inline-block;font-size:.72rem;letter-spacing:.04em;text-transform:uppercase;padding:1px 7px;border-radius:99px;
  border:1px solid currentColor;font-weight:600}
.chip.active,.chip.build{color:var(--accent)} .chip.done,.chip.pass{color:var(--good)} .chip.next{color:var(--idle)}
.chip.warn{color:var(--warn)} .chip.fail{color:var(--bad)}
.tbl{overflow-x:auto} table{border-collapse:collapse;width:100%;font-size:.86rem;font-variant-numeric:tabular-nums}
th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
th{font-weight:600;color:var(--muted);font-size:.76rem;letter-spacing:.04em;text-transform:uppercase}
td.num{text-align:right;font-family:var(--mono)} td.best{font-weight:700;color:var(--good)}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px;margin-bottom:10px}
.chart{min-width:0} .chart h4{margin:0 0 4px;font-size:.85rem;font-weight:600}
svg text{fill:var(--muted);font-family:var(--mono);font-size:10px} svg .grid{stroke:var(--line);stroke-width:1}
.legend{display:flex;flex-wrap:wrap;gap:12px;font-size:.8rem;color:var(--muted);margin:2px 0 8px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
.log h3{font-family:var(--mono);font-size:.82rem;color:var(--muted);margin:.6rem 0 .2rem}
.log ul{margin:0;padding-left:1.1rem;font-size:.88rem;max-width:80ch} .log li{margin:.15rem 0}
code{font-family:var(--mono);font-size:.85em}
@media (max-width:520px){header h1{font-size:1.4rem}}
"""

SERIES = ['var(--s1)', 'var(--s2)', 'var(--s3)', 'var(--s4)', 'var(--s5)']


def esc(s):
    return html.escape(str(s))


def read_csv(p):
    with open(p, newline='') as f:
        return list(csv.DictReader(f))


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def fmt(v):
    if v is None:
        return '–'
    a = abs(v)
    return f'{v:.3g}' if a < 1000 else f'{v:,.0f}'


def bar_chart(title, groups, models, values, unit=''):
    """Grouped horizontal bars on one linear scale. values[(group, model)] -> float."""
    vals = [v for v in values.values() if v is not None]
    if not vals:
        return ''
    vmax = max(vals) * 1.08 or 1.0
    bh, gap, left, right = 9, 8, 74, 44
    W = 340
    rows = len(groups) * (len(models) * bh + gap)
    H = rows + 22
    x = lambda v: left + (W - left - right) * v / vmax   # noqa: E731
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{esc(title)}">']
    ticks = _ticks(vmax)
    for t in ticks:
        out.append(f'<line class="grid" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="0" y2="{rows}"/>')
        out.append(f'<text x="{x(t):.1f}" y="{rows + 13}" text-anchor="middle">{fmt(t)}</text>')
    y = 0
    for g in groups:
        out.append(f'<text x="{left - 6}" y="{y + len(models) * bh / 2 + 3:.1f}" text-anchor="end">{esc(g)}</text>')
        for i, m in enumerate(models):
            v = values.get((g, m))
            if v is not None:
                out.append(f'<rect x="{left}" y="{y}" width="{max(x(v) - left, 1):.1f}" height="{bh - 1}" '
                           f'fill="{SERIES[i % len(SERIES)]}" rx="1"><title>{esc(m)} {esc(g)}: {fmt(v)}{unit}</title></rect>')
                out.append(f'<text x="{x(v) + 3:.1f}" y="{y + bh - 2}">{fmt(v)}</text>')
            y += bh
        y += gap
    out.append('</svg>')
    return f'<div class="chart"><h4>{esc(title)}</h4>{"".join(out)}</div>'


def _ticks(vmax):
    import math
    step = 10 ** math.floor(math.log10(vmax / 4)) if vmax > 0 else 1
    for m in (1, 2, 5, 10):
        if vmax / (step * m) <= 5:
            step *= m
            break
    return [step * i for i in range(0, int(vmax / step) + 1)]


def legend(models):
    return '<div class="legend">' + ''.join(
        f'<span><i style="background:{SERIES[i % len(SERIES)]}"></i>{esc(m)}</span>' for i, m in enumerate(models)) + '</div>'


def table(rows, cols, best_col=None, lower_better=True, group_cols=()):
    """Plain table; with best_col, the best value within each group (group_cols) is marked."""
    best = {}
    if best_col:
        grp = defaultdict(list)
        for r in rows:
            v = fnum(r.get(best_col))
            if v is not None:
                grp[tuple(r.get(c) for c in group_cols)].append(v)
        best = {k: (min(v) if lower_better else max(v)) for k, v in grp.items()}
    h = ['<div class="tbl"><table><thead><tr>' + ''.join(f'<th>{esc(c)}</th>' for c in cols) + '</tr></thead><tbody>']
    for r in rows:
        tds = []
        for c in cols:
            v = r.get(c, '')
            n = fnum(v)
            if n is not None and c not in ('session', 'horizon', 'n_trials', 'dataset'):
                cls = 'num'
                if c == best_col and best.get(tuple(r.get(g) for g in group_cols)) == n:
                    cls += ' best'
                tds.append(f'<td class="{cls}">{fmt(n)}</td>')
            else:
                tds.append(f'<td>{esc(v)}</td>')
        h.append('<tr>' + ''.join(tds) + '</tr>')
    h.append('</tbody></table></div>')
    return ''.join(h)


# ------------------------------------------------------------------------------------------- sections
def sec_milestones():
    cards = ''.join(f'<div class="ms {st}"><b>{m}</b> <span class="chip {st}">{st}</span><h3>{esc(n)}</h3>'
                    f'<p>{esc(d)}</p></div>' for m, n, d, st in MILESTONES)
    return f'<section class="track" aria-label="Milestones">{cards}</section>'


def sec_status():
    if not STATUS_FILE.exists():
        return ''
    rows = read_csv(STATUS_FILE)
    body = ''.join(f'<tr><td>{esc(r["component"])}</td><td><span class="chip {esc(r["state"])}">{esc(r["state"])}</span>'
                   f'</td><td style="white-space:normal">{esc(r["note"])}</td></tr>' for r in rows)
    return ('<section class="panel"><h2>Build status</h2><p class="note">What exists, what is being built, and the '
            'test or number behind each line.</p><div class="tbl"><table><thead><tr><th>component</th><th>state</th>'
            f'<th>evidence</th></tr></thead><tbody>{body}</tbody></table></div></section>')


BOAT_METRICS = ['pos_err_m@cmd', 'yaw_err_rad@cmd']
BOAT_LABEL = {'pos_err_m@cmd': 'position error, m', 'yaw_err_rad@cmd': 'heading error, rad'}


def sec_boat():
    p = RES / 'boat_heldout.csv'
    if not p.exists():
        return ('<section class="panel"><h2>Owner boat: held-out sessions</h2><p class="note">Fit on 10-23 to 11-04, '
                'predict 11-10 to 11-21 (same four configurations). First numbers pending.</p></section>')
    rows = [r for r in read_csv(p) if r.get('portion', 'all') == 'all' and r['session'] != 'all'
            and r['metric'] in BOAT_METRICS]
    order = ['pem', 'clid', 'fit', 'fit_cfg', 'nominal', 'const_vel', 'zero']
    models = sorted({r['model'] for r in rows}, key=lambda m: (order.index(m) if m in order else 99, m))
    metrics = [m for m in BOAT_METRICS if any(r['metric'] == m for r in rows)]
    charts = []
    for met in metrics[:4]:
        sub = [r for r in rows if r['metric'] == met]
        hz = sorted({r['horizon'] for r in sub}, key=lambda h: fnum(h) or 0)
        agg = defaultdict(list)
        for r in sub:
            v = fnum(r['value'])
            if v is not None:
                agg[(f'{r["horizon"]} s', r['model'])].append(v)
        values = {k: sum(v) / len(v) for k, v in agg.items()}
        charts.append(bar_chart(f'{BOAT_LABEL.get(met, met)} after first command (mean of 4 sessions)', [f'{h} s' for h in hz], models, values))
    summ = defaultdict(list)
    for r in rows:
        v = fnum(r['value'])
        if v is not None:
            summ[(r['metric'], r['horizon'], r['model'])].append(v)
    srows = [dict(metric=k[0], horizon=k[1], model=k[2], mean=sum(v) / len(v), sessions=len(v))
             for k, v in sorted(summ.items(), key=lambda kv: (kv[0][0], fnum(kv[0][1]) or 0, kv[0][2]))]
    note = ('Models: fit = current product fit (planar equation error) pooled over the fit sessions; fit_cfg = one fit '
            'per configuration; nominal = description only; const_vel / zero = trivial baselines.')
    return ('<section class="panel"><h2>Owner boat: held-out sessions</h2>'
            '<p class="note">Fit on sessions 10-23, 10-27, 10-30, 11-04; free-run prediction of 11-10, 11-13, 11-17, '
            '11-21 from logged thruster PWM, scored against the optical reference. Lower is better; the best model '
            'per row is marked.</p>' + legend(models) + f'<div class="charts">{"".join(charts)}</div>'
            + table(srows, ['metric', 'horizon', 'model', 'mean', 'sessions'], 'mean', True, ('metric', 'horizon'))
            + (f'<p class="note" style="margin-top:.8rem">{esc(note)}</p>' if note else '') + '</section>')


def sec_d2():
    p = RES / 'd2_baselines.csv'
    if not p.exists():
        return ('<section class="panel"><h2>KTH Marinarium BlueROV2 (D2)</h2><p class="note">Published bar: Koopman '
                'EDMDc 100-step RMSE 0.1859 (untuned Fossen 0.5788). Data re-download and protocol reproduction in '
                'progress.</p></section>')
    rows = read_csv(p)
    models = sorted({r['model'] for r in rows})
    sub = [r for r in rows if 'norm' not in r.get('metric', '')]
    hz = sorted({r['horizon'] for r in sub}, key=lambda h: fnum(h) or 0)
    vals = {(f'{r["horizon"]} steps', r['model']): fnum(r['value']) for r in sub}
    ch = bar_chart('endpoint RMSE, 12 raw-unit states (their metric)', [f'{h} steps' for h in hz], models, vals)
    return ('<section class="panel"><h2>KTH Marinarium BlueROV2 (D2)</h2><p class="note">Chronological 80/20 split at '
            '50 Hz, open-loop rollout from recorded thruster inputs. Published bar: Koopman 0.1859 at 100 steps.</p>'
            + legend(models) + f'<div class="charts">{ch}</div>'
            + table(rows, list(rows[0].keys()), 'value', True, ('dataset', 'horizon', 'metric')) + '</section>')


def sec_log(n=4):
    p = ROOT / 'docs' / 'LOG.md'
    txt = p.read_text()
    parts = re.split(r'^## ', txt, flags=re.M)[1:]
    out = []
    for part in parts[::-1][:n]:
        head, *body = part.strip().split('\n')
        items, cur = [], ''
        for line in body:
            if line.startswith('- '):
                if cur:
                    items.append(cur)
                cur = line[2:].strip()
            elif line.strip():
                cur += ' ' + line.strip()
        if cur:
            items.append(cur)
        lis = ''.join(f'<li>{_inline(esc(i))}</li>' for i in items)
        out.append(f'<h3>{esc(head)}</h3><ul>{lis}</ul>')
    return f'<section class="panel log"><h2>Log</h2>{"".join(out)}</section>'


def _inline(s):
    return re.sub(r'`([^`]+)`', r'<code>\1</code>', s)


def build(out=RES / 'dashboard.html'):
    now = datetime.now().strftime('%Y-%m-%d %H:%M')
    page = f"""<title>hydroid bench</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=JetBrains+Mono:wght@400;600&family=Space+Grotesk:wght@500;600&display=swap">
<style>{CSS}</style>
<div class="wrap">
<header><h1>hydroid bench</h1>
<p>Poolside system identification for marine robots: state of the build, real-data checks against baselines, and the
latest engineering log. Rebuilt by <code>make dashboard</code>.</p><div class="stamp">updated {now}</div></header>
{sec_milestones()}
{sec_status()}
{sec_boat()}
{sec_d2()}
{sec_log()}
</div>"""
    out.write_text(page)
    return out


if __name__ == '__main__':
    print(build(Path(sys.argv[1]) if len(sys.argv) > 1 else RES / 'dashboard.html'))
