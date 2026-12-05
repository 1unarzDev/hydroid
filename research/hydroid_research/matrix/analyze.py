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
    bad = [r for r in rows if 'error' in r]
    signs_only = [r for r in rows if 'error' not in r and 'leak_hyd' not in r]   # G11 cells stop before any fit
    ok = [r for r in rows if 'error' not in r and 'leak_hyd' in r]
    out = [f'cells {len(rows)}: ok {len(ok) + len(signs_only)} ({len(signs_only)} sign-check only), failed {len(bad)}',
           '']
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
    # G7 no crash: failed cells per vehicle x plan x path (any ablation)
    out += ['', f'## No crash (G7): {len(bad)} of {len(rows)} cells raised (gate 0)']
    if bad:
        g7 = defaultdict(int)
        for r in bad:
            g7[(r['vehicle'], r['plan'], r['path'])] += 1
        out += ['', '| vehicle | plan | path | failed |', '|---|---|---|---|']
        out += [f'| {v} | {p} | {pa} | {n} |' for (v, p, pa), n in sorted(g7.items())]
    # G8 never worse: body path on effort-space mixers, no ablation: median leakage ratio (cross and still)
    out += ['', '## Never worse, body path on effort-space mixers (G8): median leakage ratio (gate <= 1.02)', '',
            '| vehicle | plan | n | cross ratio | still ratio |', '|---|---|---|---|---|']
    g8 = defaultdict(list)
    for r in ok:
        if r['path'] == 'body' and r.get('mixer') == 'effort' and r.get('ablation', 'none') == 'none':
            g8[(r['vehicle'], r['plan'])].append(r)
    for (v, p), rs in sorted(g8.items()):
        c = med([r['leak_hyd'][0] / max(r['leak_raw'][0], 1e-9) for r in rs])
        s = med([r['leak_hyd'][1] / max(r['leak_raw'][1], 1e-9) for r in rs])
        out.append(f'| {v} | {p} | {len(rs)} | {c:.2f} | {s:.2f} |')
    # G9 never worse after the gate: per group, share of cells raising leakage by > 0.02, and the worst rise
    out += ['', '## Never worse after the gate (G9): share of cells raising leakage by > 0.02 (cross or still)', '',
            '| vehicle | plan | path | mixer | ablation | n | share > 0.02 | worst rise |', '|---|---|---|---|---|---|---|---|']
    grp = defaultdict(list)
    for r in ok:
        rise = max(r['leak_hyd'][0] - r['leak_raw'][0], r['leak_hyd'][1] - r['leak_raw'][1])
        grp[(r['vehicle'], r['plan'], r['path'], r.get('mixer', '-'), r.get('ablation', 'none'))].append(rise)
    for k, v in sorted(grp.items()):
        v = np.array(v)
        if np.any(v > 0.02):
            out.append(f'| {" | ".join(k)} | {len(v)} | {np.mean(v > 0.02):.2f} | {v.max():+.3f} |')
    allr = np.array([x for v in grp.values() for x in v])
    if len(allr):
        out.append(f'\nall cells: {len(allr)}, share > 0.02: {np.mean(allr > 0.02):.3f}, worst rise {allr.max():+.3f}')
    # G10 verify
    vg = [r for r in ok if 'verify_good' in r]
    if vg:
        bad_rev = np.mean([r['verify_bad'] == 'revert' for r in vg])
        good_rev = np.mean([r['verify_good'] == 'revert' for r in vg])
        helped = [r for r in vg if r['leak_raw'][0] - r['leak_hyd'][0] >= 0.02]
        keep = np.mean([r['verify_good'] == 'keep' for r in helped]) if helped else float('nan')
        out += ['', '## Verify decides (G10)', '', f'cells {len(vg)}: wrong decoupling -> revert {bad_rev:.2f} '
                f'(gate >= 0.95); exported -> revert {good_rev:.2f} (gate 0); exported that lowers true leakage by '
                f'>= 0.02 ({len(helped)} cells) -> keep {keep:.2f} (gate >= 0.90)']
    # G11 sign check: reversals caught, never judged ok; false alarms on cells with nothing reversed
    rev = [r for r in signs_only + ok if (r.get('signs') or {}).get('kind')]
    clean = [r for r in ok if r.get('signs') and r.get('ablation', 'none') == 'none']
    if rev or clean:
        out += ['', '## Sign check (G11): reversals caught (gate >= 0.95 per kind), judged ok (gate 0), false alarms on '
                'clean cells (gate <= 0.01)', '', '| kind | n | caught | judged ok |', '|---|---|---|---|']
        for kind in ('reversed_thruster', 'reversed_readback'):
            rs = [r['signs'] for r in rev if r['signs']['kind'] == kind]
            if rs:
                out.append(f'| {kind} | {len(rs)} | {np.mean([x["caught"] for x in rs]):.3f} | '
                           f'{int(sum(x["judged_ok"] for x in rs))} |')
        worst = defaultdict(list)
        for r in rev:
            worst[r['vehicle']].append(r['signs']['caught'])
        if worst:
            out.append('\nlowest catch rate by vehicle: ' + ', '.join(
                f'{v} {np.mean(c):.2f}' for v, c in sorted(worst.items(), key=lambda kv: np.mean(kv[1]))[:3]))
        if clean:
            fa = [bool(r['signs']['flagged']) for r in clean]
            out.append(f'\nfalse alarms: {sum(fa)} of {len(clean)} clean cells ({np.mean(fa):.3f})')
    return '\n'.join(out)


if __name__ == '__main__':
    txt = table(load(sys.argv[1]))
    if len(sys.argv) > 2:
        open(sys.argv[2], 'w').write(txt + '\n')
    print(txt)
