"""Gate tables for a matrix wave (docs/validation.md).  python -m hydroid_research.matrix.analyze RESULTS_DIR [OUT.md]"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import Counter, defaultdict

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


from .oracle import G1_REANCHOR, NEVER_WORSE  # noqa: E402  (the oracle is held to hydroid's own per-axis rule)

G1_EXCLUDED = ('torpedo_bow',)                    # validation.md G1: its mixer can only command surge
ANCHOR_FILE = os.path.join(os.path.dirname(__file__), 'g1_anchor.json')   # frozen from dev-8 (OP-185)


def g1_cells(rows):
    """The cells G1 scores: no ablation, a driven plan (not manual: G5), not the body path on effort-space mixers
    (G8), with the oracle recorded."""
    return [r for r in rows if 'leak_best' in r and r.get('ablation', 'none') == 'none'
            and not r['plan'].startswith('manual') and not (r['path'] == 'body' and r.get('mixer') == 'effort')]


def freeze_anchor(rows, source, out=ANCHOR_FILE):
    """OP-185, applied once to the dev-8 cells: per named vehicle the median L_best and L_uncorrected over its G1
    cells; both re-anchor only if BOTH are limited (L_best > 0.5 L_uncorrected), else neither does, and every
    vehicle that is not limited needs docs/FAILURE_G1_FINS.md before confirm-2 runs on it."""
    import subprocess
    if os.path.exists(out):
        raise SystemExit(f'{out} exists: the anchor is frozen once (OP-185); it is never re-decided')
    if 'hydroid-matrix-dev-8' not in str(source):
        raise SystemExit(f'{source}: the anchor is decided on the dev-8 results only (OP-185)')
    per = {}
    for v in G1_REANCHOR:
        rs = [r for r in g1_cells(rows) if r['vehicle'] == v]
        raw, best = med([r['leak_raw'][0] for r in rs]), med([r['leak_best'][0] for r in rs])
        per[v] = dict(cells=len(rs), raw=raw, best=best, limited=bool(rs) and best > 0.5 * raw)
    both = all(p['limited'] for p in per.values())
    doc = dict(rule='OP-185: re-anchor both only if both limited; a failure analysis for each vehicle not limited',
               source=str(source), commit=subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True,
                                                         text=True, cwd=os.path.dirname(__file__)).stdout.strip(),
               vehicles=per, reanchor=list(G1_REANCHOR) if both else [],
               failure_analysis_required=[v for v, p in per.items() if not p['limited']])
    with open(out, 'w') as f:
        json.dump(doc, f, indent=1)
    return doc


def anchored():
    """The vehicles re-anchored for G1, from the frozen file; none (original G1 everywhere) until it exists."""
    try:
        return set(json.load(open(ANCHOR_FILE))['reanchor'])
    except (OSError, ValueError, KeyError):
        return set()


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
    # G1 with the physics re-anchor (validation.md, 2026-12-05): where the truth oracle cannot halve the leakage
    # (median best > 0.5 x median raw), hydroid must capture >= 50 % of the achievable reduction; per-axis never-worse
    reanchor = anchored()
    out += ['', '## G1 verdict per group (re-anchored where limited under the per-axis never-worse constraint)', '',
            f're-anchored vehicles (frozen in g1_anchor.json): {", ".join(sorted(reanchor)) or "none (not frozen)"}',
            '',
            're-anchored vehicles: best known under OP-422 + (i) (OP-450, the verdict); OP-422 alone beside it '
            '(information). Rows whose oracle rule is not recorded (earlier waves) are not scored for them.', '',
            '| vehicle | plan | path | n | raw | hydroid | oracle search | best known | rule | bound | per-axis rise > 0.02 | '
            'verdict | best known (OP-422 alone) | bound (OP-422 alone) | verdict (OP-422 alone) |',
            '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for (v, p, pa, mx), rs in sorted(grp.items()):
        if p.startswith('manual') or (pa == 'body' and mx == 'effort') or v in G1_EXCLUDED:
            continue                                       # G5 / G8 cover these; torpedo_bow: no correction exists
        rb = [r for r in rs if 'leak_best' in r]
        if v in reanchor:
            rb = [r for r in rb if r.get('oracle_rule') == 'OP-422 + (i)']
        if not rb:
            continue
        raw, hyd = med([r['leak_raw'][0] for r in rb]), med([r['leak_hyd'][0] for r in rb])
        best = med([r['leak_best'][0] for r in rb])
        search = med([r.get('leak_best_search', r['leak_best'][0]) for r in rb])
        # OP-164/180/185: only the named vehicles, decided once on dev-8 medians and frozen (g1_anchor.json); the
        # group median is shown beside it but never re-decides it
        limited = v in reanchor
        bound = best + 0.5 * (raw - best) if limited else 0.5 * raw
        lad = [r['leak_ladder'][0] for r in rb if 'leak_ladder' in r]
        rise = [max(np.max(np.subtract(r['rows_hyd'][0], r['rows_raw'][0])),
                    np.max(np.subtract(r['rows_hyd'][1], r['rows_raw'][1]))) for r in rb if 'rows_hyd' in r]
        share = np.mean(np.array(rise) > NEVER_WORSE) if rise else 0.0
        worst = max(rise) if rise else 0.0
        ok_axes = share <= 1 / 30 and worst <= 0.05
        passed = (hyd <= bound if limited else hyd < bound) and (not lad or hyd <= med(lad)) and ok_axes
        alt = ' | | |'
        ri = [r['leak_best_422'][0] for r in rb if 'leak_best_422' in r]
        if limited and len(ri) == len(rb):
            best_alt = med(ri)
            bound_alt = best_alt + 0.5 * (raw - best_alt)
            pass_alt = hyd <= bound_alt and (not lad or hyd <= med(lad)) and ok_axes
            alt = f' {best_alt:.4f} | {bound_alt:.4f} | {"pass" if pass_alt else "FAIL"} |'
        out.append(f'| {v} | {p} | {pa}/{mx} | {len(rb)} | {raw:.3f} | {hyd:.3f} | {search:.3f} | {best:.4f} | '
                   f'{"re-anchored (limited under never-worse)" if limited else "original"} | {bound:.4f} | '
                   f'{share:.2f} (worst {worst:+.3f}) | {"pass" if passed else "FAIL"} |' + alt)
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
    # G10 verify: (a) the exported correction; (b) a harmful perturbation, on harmful cells only (validation.md)
    vg = [r for r in ok if 'verify_good' in r]
    if vg:
        good_rev = np.mean([r['verify_good'] == 'revert' for r in vg])
        helped = [r for r in vg if r['leak_raw'][0] - r['leak_hyd'][0] >= 0.02]
        keep = np.mean([r['verify_good'] == 'keep' for r in helped]) if helped else float('nan')
        harm = [r for r in vg if 'verify_bad' in r and r.get('verify_bad_kind', 'none') != 'none']   # legacy rows out
        bad_rev = np.mean([r['verify_bad'] == 'revert' for r in harm]) if harm else float('nan')
        out += ['', '## Verify decides (G10)', '', f'(a) exported -> revert {good_rev:.2f} (gate 0); exported that '
                f'lowers true leakage by >= 0.02 ({len(helped)} cells) -> keep {keep:.2f} (gate >= 0.90)',
                f'(b) harmful perturbation -> revert {bad_rev:.2f} over {len(harm)} harmful cells (gate >= 0.95)', '',
                '| vehicle | perturbations used | verify cells | harmful | harmful share (escalate < 0.90) | revert '
                '(gate >= 0.95) | verdict |', '|---|---|---|---|---|---|---|']
        per = defaultdict(list)
        for r in vg:
            if 'verify_bad_kind' in r:
                per[r['vehicle']].append(r)
        for v, rs in sorted(per.items()):
            hs = [r for r in rs if r['verify_bad_kind'] != 'none']
            kinds = ', '.join(f'{k} {n}' for k, n in sorted(Counter(r['verify_bad_kind'].split(' ')[0] for r in rs).items()))
            rev = np.mean([r['verify_bad'] == 'revert' for r in hs]) if hs else float('nan')
            flag = 'ESCALATE' if len(hs) / len(rs) < 0.90 else ('pass' if rev >= 0.95 else 'FAIL')
            out.append(f'| {v} | {kinds} | {len(rs)} | {len(hs)} | {len(hs) / len(rs):.2f} | {rev:.2f} | {flag} |')
        out.append(f'\nG10(b) pooled: {"pass" if harm and bad_rev >= 0.95 else "FAIL"} ({bad_rev:.2f} over {len(harm)})')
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
    if len(sys.argv) > 2 and sys.argv[2] == '--freeze-g1':     # once, on the dev-8 results (OP-185)
        print(json.dumps(freeze_anchor(load(sys.argv[1]), sys.argv[1]), indent=1))
        sys.exit(0)
    txt = table(load(sys.argv[1]))
    if len(sys.argv) > 2:
        open(sys.argv[2], 'w').write(txt + '\n')
    print(txt)
