"""What is usable in the real-platform data catalog (lab.data.catalog), per data set and role: sessions, platforms,
hours, channels present, stream rates, command and motion coverage (hydroid.est.envelope) and quality-label
fractions (hydroid.quality.label). For G1/G2 (learned prior, method selector) and the paper's data section.

Held-out roles ('validation', 'final') get loading-level facts only (sessions, hours, channels, rates, schema
problems): no envelopes and no labels, per the catalog split policy.

    .venv/bin/python -m bench.catalog_summary [--datasets a b] [--out results/catalog_summary]
    .venv/bin/python -m bench.catalog_summary --rows part1.json part2.json      (merge runs done in parts)
Writes <out>.md (tables) and <out>.json (per-session rows).
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KEY_STREAMS = ('odom', 'thrusters', 'imu', 'depth', 'steer', 'surfaces', 'body', 'dvl', 'gps', 'battery')


def _rate(s):
    d = np.diff(s.t)
    d = d[d > 0]
    return float(1.0 / np.median(d)) if d.size else float('nan')


def session_row(name, sess, role, log, spec, deep):
    from lab.data import catalog as C
    od = log['odom']
    row = dict(dataset=name, session=sess, role=role, platform=log.meta.get('platform'),
               hours=float(od.t[-1] - od.t[0]) / 3600.0, streams=sorted(log.streams),
               rates={n: round(_rate(s), 2) for n, s in log.streams.items() if s.t.size > 1},
               n_thr=spec.n, n_surf=len(spec.surfaces), n_steer=len(spec.steered), hull=spec.hull,
               schema=C.check(log, spec), truth=log.meta.get('truth', ''))
    try:
        row['consistency'] = C.consistency(log)
    except Exception as e:
        row['consistency_error'] = repr(e)[:200]
    if not deep:
        return row
    from hydroid import quality as Q
    from hydroid.est import envelope as E
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            env = E.of(log)
            row['env'] = dict(lo=env.lo.round(3).tolist(), hi=env.hi.round(3).tolist(),
                              a_lo=env.a_lo.round(2).tolist(), a_hi=env.a_hi.round(2).tolist(),
                              held_bins_covered=float(np.mean(env.held >= E.MIN_HELD_S)) if env.held is not None
                              else None)
        except Exception as e:                                   # report, do not hide
            row['env_error'] = repr(e)[:200]
        try:
            q = Q.label(log, spec)
            w = np.array([x.t1 - x.t0 for x in q.windows])
            lab = np.array([x.label for x in q.windows])
            row['labels'] = {k: float(w[lab == k].sum() / max(w.sum(), 1e-9)) for k in Q.LABELS}
        except Exception as e:
            row['label_error'] = repr(e)[:200]
    return row


def run(names=None, out=None):
    from lab.data import catalog as C
    rows, t0 = [], time.time()
    for name, d in C.DATASETS.items():
        if names and name not in names:
            continue
        for sess, role in C.sessions(name):
            try:
                log = C.load(name, sess, heldout_ok=True)
                spec = C.spec(name, log)
                rows.append(session_row(name, sess, role, log, spec, deep=(role == 'prior')))
            except Exception as e:
                rows.append(dict(dataset=name, session=sess, role=role, error=repr(e)[:200]))
        print(f'{name}: {sum(1 for r in rows if r["dataset"] == name)} sessions ({time.time() - t0:.0f} s)',
              flush=True)
    return rows


def _fmt_range(vals, i):
    lo = np.median([v['lo'][i] for v in vals])
    hi = np.median([v['hi'][i] for v in vals])
    return f'{lo:+.2f}..{hi:+.2f}'


def tables(rows):
    from lab.data import catalog as C
    by = defaultdict(list)
    for r in rows:
        by[(r['dataset'], r['role'])].append(r)
    L = ['| data set | role | sessions | platforms | hours | truth | errors |', '|---|---|---|---|---|---|---|']
    for (ds, role), rs in sorted(by.items()):
        ok = [r for r in rs if 'error' not in r]
        L.append(f'| {ds} | {role} | {len(ok)} | {len({r["platform"] for r in ok})} | '
                 f'{sum(r["hours"] for r in ok):.2f} | {C.get(ds).truth[:60]} | {len(rs) - len(ok)} |')
    roles = Counter()
    for r in rows:
        if 'error' not in r:
            roles[r['role']] += r['hours']
    L += ['', '| role | hours | platforms |', '|---|---|---|']
    for role in ('prior', 'validation', 'final'):
        L.append(f'| {role} | {roles[role]:.1f} | '
                 f'{len({r["platform"] for r in rows if r.get("role") == role and "error" not in r})} |')
    L += ['', '**Channels (fraction of sessions with the stream) and median rates (Hz)**', '',
          '| data set | role | ' + ' | '.join(KEY_STREAMS) + ' | schema problems |',
          '|---|---|' + '---|' * len(KEY_STREAMS) + '---|']
    for (ds, role), rs in sorted(by.items()):
        ok = [r for r in rs if 'error' not in r]
        if not ok:
            continue
        cells = []
        for s in KEY_STREAMS:
            have = [r for r in ok if s in r['streams']]
            if not have:
                cells.append('-')
                continue
            hz = np.nanmedian([r['rates'].get(s, np.nan) for r in have])
            cells.append(f'{len(have) / len(ok):.0%} @{hz:.3g}')
        sp = Counter(p for r in ok for p in r['schema'])
        L.append(f'| {ds} | {role} | ' + ' | '.join(cells) + f' | {dict(sp) if sp else "none"} |')
    L += ['', "**Coverage and quality ('prior' sessions only; medians over sessions of the 2-98 % envelope)**", '',
          '| data set | sessions | u (m/s) | v (m/s) | r (rad/s) | effort lo..hi | held effort bins | trusted | '
          'degraded | suspect | invalid |', '|---|---|---|---|---|---|---|---|---|---|---|']
    for (ds, role), rs in sorted(by.items()):
        if role != 'prior':
            continue
        ev = [r['env'] for r in rs if 'env' in r]
        lb = [(r['labels'], r['hours']) for r in rs if 'labels' in r]
        if not ev:
            continue
        a_lo = np.median([np.min(v['a_lo']) for v in ev])
        a_hi = np.median([np.max(v['a_hi']) for v in ev])
        held = np.nanmedian([v['held_bins_covered'] for v in ev if v['held_bins_covered'] is not None] or [np.nan])
        w = np.array([h for _, h in lb])
        fr = {k: float(np.sum([l[k] * h for l, h in lb]) / max(w.sum(), 1e-9)) for k in
              ('trusted', 'degraded', 'suspect', 'invalid')}
        L.append(f'| {ds} | {len(ev)} | {_fmt_range(ev, 0)} | {_fmt_range(ev, 1)} | {_fmt_range(ev, 2)} | '
                 f'{a_lo:+.2f}..{a_hi:+.2f} | {held:.0%} | {fr["trusted"]:.0%} | {fr["degraded"]:.0%} | '
                 f'{fr["suspect"]:.0%} | {fr["invalid"]:.0%} |')
    L += ['', '**Frame/sign consistency (medians over sessions; see lab.data.catalog.consistency)**', '',
          '| data set | role | yaw rate vs odom r | yaw rate vs gyro z | course - yaw (deg) | surge pose vs odom |',
          '|---|---|---|---|---|---|']
    for (ds, role), rs in sorted(by.items()):
        cs = [r['consistency'] for r in rs if r.get('consistency')]
        med = lambda k: (f'{np.nanmedian([c[k] for c in cs if k in c]):+.2f}' if any(k in c for c in cs) else '-')
        if cs:
            L.append(f'| {ds} | {role} | {med("yawrate_vs_odom_r")} | {med("yawrate_vs_gyro_r")} | '
                     f'{med("course_minus_yaw_deg")} | {med("u_pose_vs_odom")} |')
    errs = [r for r in rows if 'error' in r or 'env_error' in r or 'label_error' in r]
    if errs:
        L += ['', f'**Load / envelope / label errors ({len(errs)})**', '']
        for r in errs[:30]:
            L.append(f'- {r["dataset"]}/{r["session"]}: {r.get("error") or r.get("env_error") or r.get("label_error")}')
    L += ['', '**What each data set can and cannot support**', '', '| data set | role | supports | cannot |',
          '|---|---|---|---|']
    for d in C.DATASETS.values():
        L.append(f'| {d.name} | {d.role}{" (+validation vehicles)" if d.role_by_platform else ""} | {d.supports} | '
                 f'{d.cannot} |')
    return '\n'.join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='*')
    ap.add_argument('--out', default=str(ROOT / 'results' / 'catalog_summary'))
    ap.add_argument('--rows', nargs='*', help='build the tables from earlier <out>.json files (merged, no loading)')
    a = ap.parse_args(argv)
    if a.rows:
        rows = [r for f in a.rows for r in json.load(open(f))]
    else:
        rows = run(a.datasets)
    md = tables(rows)
    print(md)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out + '.md').write_text(md + '\n')
        json.dump(rows, open(a.out + '.json', 'w'), default=str)


if __name__ == '__main__':
    main()
