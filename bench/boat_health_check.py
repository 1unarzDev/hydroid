"""Real-data check of per-segment thruster health on the owner's boat (local corpus, read-only): are the dock trials
with the injected FL derate (0.65, some trials only) flagged per trial?

For each FIT session (10-23, 10-27, 10-30, 11-04) the session's dock trials are concatenated into one Log (one
segment per trial); hydroid.check.thrusters fits the session columns, hydroid.check.health scores each trial
(window = trial). The corpus flag ``derate_fl_1`` is used only here, for scoring, never as input.

    .venv/bin/python -m bench.boat_health_check [--every 1]

Writes aggregate numbers to results/boat_health.md; per-trial rows (derived gains + the scorer flag) stay in the
local cache (~/.cache/hydroid-runs/2026-12/boat/health_trials.csv), never in git.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.boat_heldout import CACHE, FIT_SESSIONS  # noqa: E402
from hydroid import check  # noqa: E402
from lab.data import owner_boat as B  # noqa: E402


def auc(neg, pos):
    """P(score of a positive < score of a negative): low FL gain should mean derated."""
    neg, pos = np.asarray(neg), np.asarray(pos)
    if not len(neg) or not len(pos):
        return float('nan')
    return float(np.mean([(p < neg).mean() + 0.5 * (p == neg).mean() for p in pos]))


def session(s, every=1):
    rows = B.trials(s, ('dock',))[::every]
    logs, flags, ids = [], [], []
    for r in rows:
        tr = B.load_trial(s, r)
        logs.append(tr.log)
        flags.append(float(tr.info['derate_fl_1']) < 0.99)            # scorer only
        ids.append(r['trial_id'])
    cfg = sorted({lg.meta['config_id'] for lg in logs})
    spec = B.spec(cfg)
    big = B.concat(logs)
    del logs
    t0 = time.time()
    res = check.thrusters(big, spec)
    hl = check.health(big, spec, res=res)
    dt = time.time() - t0
    out = []
    by_label = {w.label: w for w in hl.windows}
    for k, (tid, fl) in enumerate(zip(ids, flags)):
        w = by_label.get(f'segment {k}')
        if w is None:
            continue
        out.append(dict(session=s, trial_id=tid, derated=int(fl), fl_gain=float(w.gain[0]), fl_sd=float(w.sd[0]),
                        fl_verdict=w.verdict[0], fl_p=float(w.p_fault[0]),
                        others=';'.join(f'{x:.2f}' for x in w.gain[1:]),
                        others_verdict=';'.join(w.verdict[1:])))
    summ = dict(session=s, n=len(out), cpu_s=round(dt, 1), delay=res.meta['fit'].delay,
                shape=res.meta['fit'].shape, verdicts=[(v.name, v.verdict, round(v.gain, 2)) for v in res.verdicts],
                dropouts=len(hl.dropouts))
    return out, summ


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--every', type=int, default=1)
    a = ap.parse_args(argv)
    allrows, summs = [], []
    for s in FIT_SESSIONS:
        rows, summ = session(s, a.every)
        allrows += rows
        summs.append(summ)
        print(summ, flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(CACHE / 'health_trials.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(allrows[0]))
        w.writeheader()
        w.writerows(allrows)
    L = ['# Boat real data: per-trial thruster health on FIT-session dock trials', '',
         'hydroid.check.health, window = one dock trial; session columns from all of that session\'s dock trials. '
         'derate_fl_1 used only for scoring.', '',
         '| session | trials (derated) | FL gain healthy / derated (median) | ratio | AUC | flagged derated | '
         'flagged healthy | other channels flagged | delay s | exponent |', '|' + '---|' * 10]

    def line(name, rr, sm=None):
        h = [r for r in rr if not r['derated'] and np.isfinite(r['fl_gain'])]
        d = [r for r in rr if r['derated'] and np.isfinite(r['fl_gain'])]
        gh = np.median([r['fl_gain'] for r in h]) if h else float('nan')
        gd = np.median([r['fl_gain'] for r in d]) if d else float('nan')
        fd = np.mean([r['fl_verdict'] in ('derated', 'dead') for r in d]) if d else float('nan')
        fh = np.mean([r['fl_verdict'] in ('derated', 'dead') for r in h]) if h else float('nan')
        oth = np.mean([any(v in ('derated', 'dead') for v in r['others_verdict'].split(';')) for r in rr])
        ex = (f'{sm["delay"]:.2f} | {sm["shape"]:g}') if sm else '- | -'
        L.append(f'| {name} | {len(rr)} ({len(d)}) | {gh:.2f} / {gd:.2f} | {gd / gh:.2f} | '
                 f'{auc([r["fl_gain"] for r in h], [r["fl_gain"] for r in d]):.2f} | {fd:.2f} | {fh:.2f} | {oth:.2f} | '
                 f'{ex} |')
    for sm in summs:
        line(sm['session'][5:], [r for r in allrows if r['session'] == sm['session']], sm)
    line('all', allrows)
    L += ['', 'Session-level verdicts (all trials pooled): ' + '; '.join(
        f'{sm["session"][5:]}: ' + ', '.join(f'{n} {v} {g:+.2f}' for n, v, g in sm['verdicts']) for sm in summs)]
    (ROOT / 'results' / 'boat_health.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
