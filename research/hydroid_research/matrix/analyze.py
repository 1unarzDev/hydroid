"""Gate tables for a matrix wave (docs/validation.md).  python -m hydroid_research.matrix.analyze RESULTS_DIR [OUT.md]"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np


def load(root):
    rows = []
    for f in glob.glob(os.path.join(root, '*', 'artifacts', 'results.jsonl')):
        rows += [json.loads(l) for l in open(f)]
    return rows


def med(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.median(xs)) if xs else float('nan')


def boot_ci(xs, fn=np.median, n=2000, seed=0):
    xs = np.array([x for x in xs if np.isfinite(x)])
    if len(xs) < 3:
        return (float('nan'), float('nan'))
    rng = np.random.default_rng(seed)
    b = [fn(rng.choice(xs, len(xs))) for _ in range(n)]
    return float(np.percentile(b, 5)), float(np.percentile(b, 95))


def table(rows):
    ok = [r for r in rows if 'error' not in r]
    bad = [r for r in rows if 'error' in r]
    out = [f'cells {len(rows)}: ok {len(ok)}, failed {len(bad)}', '']
    if bad:
        errs = defaultdict(int)
        for r in bad:
            errs[(r['vehicle'], r['plan'], r['path'], r.get('ablation'), r['error'][:90])] += 1
        out += ['## Failures', ''] + [f'- {k}: {v}' for k, v in sorted(errs.items(), key=lambda x: -x[1])[:20]] + ['']
    # G1/G2/G5: correction by vehicle x plan x path, no ablation
    out += ['## Correction (G1, G2, G5): median leakage, no ablation', '',
            '| vehicle | plan | path | n | cross raw | cross hydroid (90 % CI) | cross ladder | ratio | still raw | still hydroid | still ratio |',
            '|---|---|---|---|---|---|---|---|---|---|---|']
    grp = defaultdict(list)
    for r in ok:
        if r.get('ablation', 'none') == 'none':
            grp[(r['vehicle'], r['plan'], r['path'], r.get('mixer', 'thrust'))].append(r)
    for (v, p, pa, mx), rs in sorted(grp.items()):
        cr, ch = [r['leak_raw'][0] for r in rs], [r['leak_hyd'][0] for r in rs]
        sr, sh = [r['leak_raw'][1] for r in rs], [r['leak_hyd'][1] for r in rs]
        cl = [r['leak_ladder'][0] for r in rs if 'leak_ladder' in r]
        lo, hi = boot_ci(ch)
        out.append(f'| {v} | {p} | {pa}/{mx} | {len(rs)} | {med(cr):.3f} | {med(ch):.3f} ({lo:.3f}-{hi:.3f}) | '
                   f'{med(cl):.3f} | {med(ch) / max(med(cr), 1e-9):.2f} | {med(sr):.3f} | {med(sh):.3f} | '
                   f'{med(sh) / max(med(sr), 1e-9):.2f} |')
    # G3 prediction (thrusters path)
    out += ['', '## Prediction (G3): median NRMSE u, v, r', '', '| vehicle | path | u | v | r |', '|---|---|---|---|---|']
    g3 = defaultdict(list)
    for r in ok:
        if r.get('ablation', 'none') == 'none' and r['plan'] in ('quick', 'standard'):
            g3[(r['vehicle'], r['path'])].append(r['pred_nrmse'])
    for (v, pa), xs in sorted(g3.items()):
        m = np.median(np.array(xs), axis=0)
        out.append(f'| {v} | {pa} | {m[0]:.2f} | {m[1]:.2f} | {m[2]:.2f} |')
    # G4 coverage
    out += ['', '## Coverage (G4): share with z < 1.645', '', '| quantity | path | n | coverage | median z |',
            '|---|---|---|---|---|']
    cz = defaultdict(list)
    for r in ok:
        for k, z in (r.get('z') or {}).items():
            cz[(k, r['path'])].append(z)
    for (k, pa), zs in sorted(cz.items()):
        zs = np.array(zs, float)
        out.append(f'| {k} | {pa} | {len(zs)} | {np.mean(zs < 1.645):.2f} | {np.median(zs):.2f} |')
    # G6 ablations
    out += ['', '## Robustness (G6): median cross leakage ratio (hydroid / raw), quick plan', '',
            '| ablation | path | n | ratio | worst vehicle ratio |', '|---|---|---|---|---|']
    ab = defaultdict(lambda: defaultdict(list))
    for r in ok:
        if r['plan'] == 'quick':
            ab[(r.get('ablation', 'none'), r['path'])][r['vehicle']].append(r['leak_hyd'][0] / max(r['leak_raw'][0], 1e-9))
    for (a, pa), per in sorted(ab.items()):
        allr = [x for v in per.values() for x in v]
        worst = max(per.items(), key=lambda kv: med(kv[1]))
        out.append(f'| {a} | {pa} | {len(allr)} | {med(allr):.2f} | {worst[0]} {med(worst[1]):.2f} |')
    return '\n'.join(out)


if __name__ == '__main__':
    txt = table(load(sys.argv[1]))
    if len(sys.argv) > 2:
        open(sys.argv[2], 'w').write(txt + '\n')
    print(txt)
