"""Tables of the final runs (bench/final.py finish): merged raw outputs in the paper's schemas plus bootstrap
intervals (bench/stats.py) and paired comparisons, one function per benchmark. Every function tolerates missing
inputs (a benchmark that did not run is reported in the notes, not as an error of the whole step).

Resampling units: world = seeds (detection: rows clustered by seed; M1/TTR/pem_world: one value per seed) or
generated configs; boat bags = bag (cluster) x driving block (contiguous anchors, split at stops and every 30 s);
owner boat / Epsilon corpora = session (cluster) x trial; D2 = contiguous 10 s blocks of test starts (one recording
per dataset). Paired rows: ``a`` vs ``b``, lower is better, diff = a - b; wins_a = units where a is lower.
"""
from __future__ import annotations

import csv
import glob
import json
import math
import traceback
from pathlib import Path

import numpy as np

from bench import stats as ST

TYPES = ('reversed', 'permuted', 'dead', 'derated', 'misoriented')
NB = 10000         # bootstrap resamples for every interval (BENCHMARKS §Final evaluation: 95 %, 10k, paired)


def _read(path):
    with open(path, newline='') as fh:
        rows = list(csv.DictReader(fh))
    return [] if rows and list(rows[0]) == ['note'] and rows[0]['note'] == 'no data' else rows


def _write(path, rows, keys=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('note\nno data\n')        # every planned table exists; empty = "no data", never missing
        return
    keys = keys or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, keys, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) and np.isfinite(v) else v) for k, v in r.items()})


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return np.nan
    return v


def _ci_cols(c, prefix):
    return {prefix: c.est, f'{prefix}_lo': c.lo, f'{prefix}_hi': c.hi}


def _paired_row(label, a, b, **kw):
    p = ST.paired(a, b, n_boot=NB, **kw)
    return dict(comparison=label, **p)


def _lr_row(label, a, b, **kw):
    """The plan's paired log-ratio row (bench.stats.paired_lr; rule in ST.LR_RULE)."""
    return dict(comparison=label, **ST.paired_lr(a, b, n_boot=NB, **kw))


HEADLINES = []          # (claim, file, selector, description): one fixed cell per claim, filled by the table functions


def _headline(claim, file, row, what):
    HEADLINES.append(dict(claim=claim, file=file, what=what, **{k: row.get(k) for k in (
        'comparison', 'n', 'n_fail_a', 'n_fail_b', 'wins', 'losses', 'ties', 'med_lr', 'med_lr_lo', 'med_lr_hi',
        'ratio_med', 'mean_lr', 'mean_lr_lo', 'mean_lr_hi', 'ci_method', 'value', 'value_lo', 'value_hi', 'k')
        if k in row}))
    row['headline'] = 'HEADLINE'


# ---------------------------------------------------------------------------------- planned-unit manifest
def manifest(run):
    """Planned units per set: RUN/planned_units.json (else manifest.json ``planned_units`` / ``planned``, else the
    same mapping at top level) = {set: [unit ids]}, written by bench/final.py before any job runs. Sets / ids:
    'generality/<tier>' config ids, 'pem_world' seeds, 'ttr' 'scenario|seed', 'quality' 'labels|<s>' / 'test|<s>',
    'd1' held-out run names, 'd2' '<dataset>/split8020' / '<dataset>/chrono<k>of5'. Older manifests: derived from
    ``sets`` (generality configs, pem_world seeds, ttr seeds x scenarios, quality label seeds). Ids are strings.
    A set the manifest does not list is planned as 'whatever ran' (reported as such in the notes)."""
    pf = Path(run) / 'planned_units.json'            # bench/final.py planned_units(): written before any job runs
    if pf.exists():
        return {k: [str(u) for u in v] for k, v in json.loads(pf.read_text()).items() if isinstance(v, list)}
    f = Path(run) / 'manifest.json'
    if not f.exists():
        return {}
    m = json.loads(f.read_text())
    src = next((m[k] for k in ('planned_units', 'planned') if isinstance(m.get(k), dict)), m)
    out = {k: [str(u) for u in v] for k, v in src.items() if isinstance(v, list) and not k.startswith(('benches',))
           and k not in ('untracked', 'hosts')}
    sets = m.get('sets') or {}
    if 'generality' not in out and isinstance((sets.get('generality') or {}).get('configs'), list):
        out['generality'] = [str(u) for u in sets['generality']['configs']]
    if 'pem_world' not in out and isinstance((sets.get('pem_world') or {}).get('seeds'), list):
        out['pem_world'] = [str(u) for u in sets['pem_world']['seeds']]
    t = sets.get('ttr') or {}
    if 'ttr' not in out and isinstance(t.get('seeds'), list) and isinstance(t.get('scenarios'), list):
        out['ttr'] = [f'{sc}|{sd}' for sc in t['scenarios'] for sd in t['seeds']]
    if 'quality' not in out and isinstance((sets.get('quality') or {}).get('labels'), list):
        out['quality'] = [str(u) for u in sets['quality']['labels']]
    return out


def planned(run, name, seen):
    """(planned unit ids, source note): the manifest's list for ``name`` (or its base before '/'), else ``seen``."""
    m = manifest(run)
    for k in (name, name.split('/')[0]):
        if k in m:
            return list(m[k]), f'{name}: {len(m[k])} planned units (manifest)'
    return sorted({str(u) for u in seen}, key=_ukey), f'{name}: NO PLANNED-UNIT MANIFEST: planned = units that ran'


def _ukey(u):
    u = str(u)
    return (0, int(u), '') if u.lstrip('-').isdigit() else (1, 0, u)


# ============================================================================================ detection
def detection(run, res):
    files = sorted(glob.glob(str(run / 'out' / 'detection' / 'det_*.csv')))
    rows = [r for f in files for r in _read(f)]
    if not rows:
        return 'detection: no rows'
    keys = sorted({k for r in rows for k in r})
    _write(res / 'detection.csv', rows, keys)
    try:
        from bench import detection as DET
        seeds = sorted({int(r['seed']) for r in rows})
        DET.write_md(rows, res / 'detection.md', f'seeds {seeds[0]}-{seeds[-1]}')
    except Exception:                                                      # noqa: BLE001
        pass
    d = [r for r in rows if not str(r.get('source', '')).startswith('sensors')]

    def fam(r):
        if r['source'].startswith('motordetect'):
            return r['source']
        return f"{r['source']}/{'imu' if r['suite'] != 'mocap_only' else 'pose'}"
    out = []
    fams = sorted({fam(r) for r in d})
    for k in fams:
        s = [r for r in d if fam(r) == k]
        cl = [r['seed'] for r in s]
        for t in TYPES + ('any', 'drop'):
            if t == 'drop' and k.startswith('motordetect'):
                continue
            tp, fp, fn = (np.array([_f(r.get(f'{t}_{x}', 0)) or 0.0 for r in s]) for x in ('tp', 'fp', 'fn'))
            P = ST.ratio_ci(tp, tp + fp, clusters=cl, n_boot=NB)
            R = ST.ratio_ci(tp, tp + fn, clusters=cl, n_boot=NB)
            out.append(dict(method=k, type='dropout' if t == 'drop' else t, tp=int(tp.sum()), fp=int(fp.sum()),
                            fn=int(fn.sum()), **_ci_cols(P, 'precision'), **_ci_cols(R, 'recall'),
                            n_runs=len(s), n_seeds=P.n_units))
        h = [r for r in s if int(_f(r['healthy'])) == 1]
        fa = np.array([any(x not in ('ok', 'inconclusive', 'untested') for x in json.loads(r['verdicts'])) for r in h],
                      float)
        F = ST.ratio_ci(fa, np.ones_like(fa), clusters=[r['seed'] for r in h], n_boot=NB)
        out.append(dict(method=k, type='false_alarm_rate', tp=int(fa.sum()), fp='', fn='', precision=F.est,
                        precision_lo=F.lo, precision_hi=F.hi, n_runs=len(h), n_seeds=F.n_units))
    _write(res / 'detection_ci.csv', out)
    # paired, per drive (vehicle, seed, healthy), resampling seeds: hydroid source vs tuned MOTORDETECT
    unit = lambda r: (r['vehicle'], r['seed'], r['healthy'])                # noqa: E731
    by = {}
    for r in d:
        by.setdefault(fam(r), {})[unit(r)] = r
    pr = []
    md = by.get('motordetect_tuned', {})
    for k in [f for f in fams if not f.startswith('motordetect')]:
        U = sorted(set(by[k]) & set(md))
        if not U:
            continue
        cl = [u[1] for u in U]
        err = lambda r: _f(r['any_fp']) + _f(r['any_fn'])                  # noqa: E731
        pr.append(_paired_row(f'{k} vs motordetect_tuned: wrong verdicts per run (any_fp + any_fn)',
                              [err(by[k][u]) for u in U], [err(md[u]) for u in U], clusters=cl))
        for t in TYPES:
            V = [u for u in U if _f(by[k][u][f'{t}_tp']) + _f(by[k][u][f'{t}_fn']) > 0]
            if not V:
                continue
            miss = lambda r: _f(r[f'{t}_fn']) / (_f(r[f'{t}_tp']) + _f(r[f'{t}_fn']))   # noqa: E731
            pr.append(_paired_row(f'{k} vs motordetect_tuned: {t} miss rate per run (1 - recall)',
                                  [miss(by[k][u]) for u in V], [miss(md[u]) for u in V], clusters=[u[1] for u in V]))
    _write(res / 'detection_paired.csv', pr)
    return f'detection: {len(rows)} rows, {len(fams)} methods, seeds {min(int(r["seed"]) for r in rows)}-' \
           f'{max(int(r["seed"]) for r in rows)}'


# ============================================================================================ generality
TIERS = ('strong', 'indep', 'fossen')            # strong truth leads; fossen = the world's own (Fossen-form) truth


def _tier_dir(run, base, tier):
    return run / 'out' / (base + ('' if tier == 'fossen' else f'_{tier}'))


H1_COMPS = (('pem', 'ee', 'H1 metric'), ('pem', 'zero', 'reference'), ('pem', 'const_vel', 'reference'),
            ('pem', 'truth', 'reference: oracle (true plant)'), ('ee', 'zero', 'reference'),
            ('ee', 'const_vel', 'reference'), ('ee', 'truth', 'reference: oracle (true plant)'))
H1_HEAD = ('H1 (BENCHMARKS Final evaluation): per configuration the free-run 3-D displacement error (m) of each model, '
           'paired log-ratio a/b. ' + ST.LR_RULE + '. Units = configurations (vehicles), resampled i.i.d., 10k '
           'resamples, seed 0. Cells: steering thruster_steered (primary) / fin_steered (PEM unsupported = failure); '
           'a planned configuration that did not produce a record = failure of every model, counted in the primary '
           'cell when its steering is unknown. Headline: strong truth, thruster_steered, ALL, 10 s, pem vs ee; '
           'fossen and indep truths are context rows.')


def _steer(r):
    s = str(r.get('steering') or '')
    if s:
        return 'fin_steered' if 'fin' in s else 'thruster_steered'
    return 'fin_steered' if r.get('st_pem') == 'unsupported' else 'thruster_steered'


def _h1_groups(rows):
    from bench import generality as GEN
    core, unseen = set(getattr(GEN, 'LABGEN_CORE', ())), set(getattr(GEN, 'LABGEN_UNSEEN', ()))
    fams = sorted({r['family'] for r in rows if r['family']})
    g = [('ALL', lambda r: True)]
    if any(f in core for f in fams):
        g.append(('CORE', lambda r: r['family'] in core))
    if any(f in unseen for f in fams):
        g.append(('UNSEEN', lambda r: r['family'] in unseen))
    return g + [(f, (lambda r, f=f: r['family'] == f)) for f in fams]


def h1_tier(tier, rows, plan, res):
    """h1_<tier>.csv (paired log-ratios per steering cell x group x horizon) and h1_abs_<tier>.csv (median error per
    model with failures as inf, failure counts). Returns (paired rows, abs rows)."""
    by = {str(r['seed']): r for r in rows}
    full = []
    for u in plan:
        if u in by:
            full.append(dict(by[u], _missing=False))
        else:
            full.append(dict(seed=u, family='', steering='', st_pem='missing', _missing=True))
    for u, r in by.items():
        if u not in plan:
            full.append(dict(r, _missing=False))            # ran but not planned: kept, flagged in the notes
    models = [m for m in ('zero', 'const_vel', 'nominal', 'ee_raw', 'ee', 'pem', 'truth')
              if any(str(r.get(f'{m}_pos_10', '')).strip() not in ('', 'None') for r in full if not r['_missing'])]

    def val(r, m, q, h):
        if r['_missing']:
            return np.inf
        return _f(r.get(f'{m}_{q}_{h}'))
    pr, ab = [], []
    for steer in ('thruster_steered', 'fin_steered'):
        S = [r for r in full if (_steer(r) if not r['_missing'] else 'thruster_steered') == steer]
        groups = _h1_groups([r for r in S if not r['_missing']]) if S else [('ALL', lambda r: True)]
        for gname, gf in groups:
            G = [r for r in S if r['_missing'] and gname == 'ALL' or not r['_missing'] and gf(r)]
            for h in ('1', '3', '10'):
                for a, b, role in H1_COMPS:
                    base = dict(truth=tier, tier_role='headline tier' if tier == 'strong' else 'context', steering=steer,
                                group=gname, horizon=float(h), quantity='pos_m', role=role)
                    if a not in models or b not in models or not G:
                        pr.append(dict(base, comparison=f'{a} vs {b}', n=len(G), note='no data'))
                        continue
                    row = dict(base, n_missing_records=sum(r['_missing'] for r in G),
                               **_lr_row(f'{a} vs {b}', [val(r, a, 'pos', h) for r in G],
                                         [val(r, b, 'pos', h) for r in G]))
                    if (tier, steer, gname, h, a, b) == ('strong', 'thruster_steered', 'ALL', '10', 'pem', 'ee'):
                        _headline('H1', f'h1_{tier}.csv', row, 'strong truth, thruster-steered, all families, 10 s '
                                  'displacement, median log-ratio PEM/EE')
                    pr.append(row)
                for m in models:
                    for q in ('pos', 'yaw'):
                        v = np.array([val(r, m, q, h) for r in G])
                        v = ST.as_failure(v)
                        c = ST.ci(v, np.median, n_boot=NB, dropna=False)
                        ab.append(dict(truth=tier, steering=steer, group=gname, horizon=float(h), quantity=q,
                                       model=m, role='reference' if m in ('zero', 'const_vel', 'truth') else 'fit',
                                       n=len(v), n_fail=int(np.isinf(v).sum()), **_ci_cols(c, 'median')))
    return pr, ab


def generality(run, res):
    """Per truth tier (strong, indep, fossen): generality_<tier>.csv/.md/_ci/_paired and the plan's H1 tables
    h1_<tier>.csv / h1_abs_<tier>.csv (H1_HEAD). The headline files (generality.csv, _ci, _paired: what make_figs
    reads) are the STRONG tier when it ran (else the first tier that did), with a ``truth`` column. Failures (PEM
    crash / timeout / unsupported, missing planned configurations) are +inf, never dropped."""
    from bench import generality as GEN
    notes, head = [], None
    for tier in TIERS:
        out_dir = _tier_dir(run, 'generality', tier)
        if not list(out_dir.glob('cfg_*.json')):
            for f in (f'h1_{tier}.csv', f'h1_abs_{tier}.csv'):
                _write(res / f, [])
            continue
        GEN.report(out=out_dir, csv_path=res / f'generality_{tier}.csv', md_path=res / f'generality_{tier}.md')
        rows = _read(res / f'generality_{tier}.csv')
        plan, pnote = planned(run, f'generality/{tier}', [r['seed'] for r in rows])
        out, pr = [], []
        for grp in ['ALL'] + sorted({r['family'] for r in rows}):
            g = rows if grp == 'ALL' else [r for r in rows if r['family'] == grp]
            for h in ('1', '3', '10'):
                for q in ('pos', 'yaw'):
                    for m in ('zero', 'const_vel', 'nominal', 'ee_raw', 'ee', 'pem', 'truth'):
                        if f'{m}_{q}_{h}' not in g[0] or all(str(r[f'{m}_{q}_{h}']).strip() in ('', 'None')
                                                                   for r in g):
                            continue
                        v = ST.as_failure([_f(r[f'{m}_{q}_{h}']) for r in g])
                        c = ST.ci(v, np.median, n_boot=NB, dropna=False)
                        out.append(dict(truth=tier, group=grp, horizon=float(h), quantity=q, model=m, n=c.n_rows,
                                        n_fail=int(np.isinf(v).sum()), **_ci_cols(c, 'median')))
            pem = np.array([_f(r['pem_pos_10']) if r['st_pem'] == 'ok' else np.inf for r in g])
            ee = np.array([_f(r['ee_pos_10']) for r in g])
            zero = np.array([_f(r['zero_pos_10']) for r in g])
            cv = np.array([_f(r['const_vel_pos_10']) for r in g])
            for lab, a, b in (('pem vs ee', pem, ee), ('pem vs zero', pem, zero), ('ee vs zero', ee, zero),
                              ('pem vs const_vel', pem, cv)):
                pr.append(dict(truth=tier, group=grp, horizon=10.0,
                               **_paired_row(lab + ' (10 s pos; PEM crash/unsupported = loss)', a, b)))
        for r in rows:
            r['truth'] = tier
        _write(res / f'generality_{tier}.csv', rows)
        _write(res / f'generality_{tier}_ci.csv', out)
        _write(res / f'generality_{tier}_paired.csv', pr)
        h1p, h1a = h1_tier(tier, rows, plan, res)
        _write(res / f'h1_{tier}.csv', h1p)
        _write(res / f'h1_abs_{tier}.csv', h1a)
        if head is None:
            head = tier
            _write(res / 'generality.csv', rows)
            _write(res / 'generality_ci.csv', out)
            _write(res / 'generality_paired.csv', pr)
        n_miss = len(set(plan) - {str(r['seed']) for r in rows})
        notes.append(f'{tier} {len(rows)} ({pnote}; {n_miss} planned without a record = failures)')
    if head is None:
        return 'generality: no configs'
    return f'generality: configs scored per tier ({", ".join(notes)}); headline tables = {head} truth'


# ============================================================================================ pem_world
def pem_world(run, res):
    files = sorted((run / 'out' / 'pem_world').glob('pem_world_owner_cat_*_ms6.0zero_xt1.json'))
    rows = []
    for f in files:
        d = json.loads(f.read_text())
        s = d['args']['seed']
        for m in d['pos']:
            for h in d['pos'][m]:
                rows.append(dict(seed=s, model=m, horizon=float(h), pos_m=d['pos'][m][h], yaw_rad=d['yaw'][m][h]))
    if not rows:
        return 'pem_world: no seeds'
    _write(res / 'pem_world.csv', rows)
    out, pr = [], []
    seeds, pnote = planned(run, 'pem_world', {r['seed'] for r in rows})
    get = {(str(r['seed']), r['model'], r['horizon']): r for r in rows}
    for m in sorted({r['model'] for r in rows}):
        for h in sorted({r['horizon'] for r in rows}):
            for q in ('pos_m', 'yaw_rad'):
                v = ST.as_failure([get[(s, m, h)][q] if (s, m, h) in get else np.nan for s in seeds])
                out.append(dict(model=m, horizon=h, quantity=q, n=len(seeds), n_fail=int(np.isinf(v).sum()),
                                **_ci_cols(ST.ci(v, np.mean, n_boot=NB, dropna=False), 'mean'),
                                **_ci_cols(ST.ci(v, np.median, n_boot=NB, dropna=False), 'median')))
    for h in sorted({r['horizon'] for r in rows}):
        for q in ('pos_m', 'yaw_rad'):
            v = lambda m: [get[(s, m, h)][q] if (s, m, h) in get else np.nan for s in seeds]   # noqa: E731
            for a, b in (('pem', 'ee'), ('pem', 'ee_card'), ('pem', 'zero'), ('pem', 'const_vel'), ('ee', 'zero')):
                pr.append(dict(horizon=h, quantity=q, **_paired_row(f'{a} vs {b}', v(a), v(b)),
                               **{f'lr_{k}': x for k, x in ST.paired_lr(v(a), v(b), n_boot=NB).items()}))
    _write(res / 'pem_world_ci.csv', out)
    _write(res / 'pem_world_paired.csv', pr)
    return f'pem_world: {len(seeds)} seeds ({pnote})'


# ============================================================================================ G1 / G2 rows
def _variant(d):
    f = d / 'variant.json'
    return json.loads(f.read_text()) if f.exists() else {}


def _gen_units(d, pat):
    def uid(f):                       # numeric config seed, or a named lab/gen vehicle (e.g. 'remus100')
        last = f.stem.split('_')[-1]
        return int(last) if last.isdigit() else f.stem.split('_', 1)[-1]
    return {uid(f): json.loads(f.read_text()) for f in d.glob(pat)}


def _pw_units(d):
    out = {}
    for f in d.glob('pem_world_owner_cat_*_ms6.0zero_xt1.json'):
        r = json.loads(f.read_text())
        out[int(r['args']['seed'])] = r
    return out


def _gen_val(rec, m, h, q, status_key=None):
    """A generality-style score; a model whose fit crashed / timed out / is unsupported counts as +inf (a loss)."""
    if rec is None or 'score' not in rec:
        return np.nan
    if status_key and rec.get('status', {}).get(status_key) != 'ok':
        return np.inf
    v = rec['score'].get(m, {}).get(str(float(h)), {}).get(q)
    return np.inf if v is None or not np.isfinite(v) else float(v)


def _pw_val(rec, m, h, q, status_key=None):
    if rec is None or q not in rec:
        return np.nan
    if status_key and rec.get('status', {}).get(status_key, 'ok') != 'ok':
        return np.inf
    v = rec[q].get(m, {}).get(str(float(h)))
    return np.inf if v is None or not np.isfinite(v) else float(v)


def _fp_check(var, base):
    """Units whose two arms saw bit-identical sessions (``session_sha1`` equal). A mismatch (sessions regenerated on
    different machines diverge) or a missing fingerprint is an error, never a silent pair: those units are left out
    of the pairs and counted."""
    ok, bad, missing = set(), [], []
    for s in var:
        a, b = (var[s] or {}).get('session_sha1'), (base.get(s) or {}).get('session_sha1')
        if s not in base:
            continue                                        # no base arm: NaN, counted in n_missing by the pair
        if a is None or b is None:
            missing.append(s)
        elif a != b:
            bad.append(s)
        else:
            ok.add(s)
    return ok, dict(n_fp_match=len(ok), n_fp_mismatch=len(bad), n_fp_missing=len(missing),
                    fp_mismatch_units=' '.join(map(str, sorted(bad))), fp_missing_units=' '.join(map(str, sorted(missing))))


def _bench_rank(b):
    """Table order: generality strong, indep, fossen truth, then the rest."""
    for i, t in enumerate(TIERS):
        if b == f'generality/{t}':
            return i
    return len(TIERS)


def _g_rows(name, res, units, fp=None, claim=None):
    """units: (bench, unit, model, horizon, quantity, a (variant), b (base), stat[, excluded]); writes <name>.csv,
    _ci, _paired. ``excluded`` (session fingerprint mismatch / missing: a protocol error) leaves the unit out of the
    pair, counted in n_excluded; any other missing or failed value is +inf (a loss for that arm), never dropped.
    ``fp``: per bench, the fingerprint counts (_fp_check), added to every paired row. Paired rows carry the plan's
    log-ratio (lr_*: ST.LR_RULE) next to the difference."""
    if not units:
        return 0
    fp = fp or {}
    units = [u if len(u) == 9 else (*u, False) for u in units]
    _write(res / f'{name}.csv', [dict(bench=b, unit=u, model=m, horizon=h, quantity=q, variant=a, base=bb, excluded=ex)
                                 for b, u, m, h, q, a, bb, _, ex in units])
    ci_rows, pr = [], []
    keys = sorted({(b, m, h, q, st) for b, _, m, h, q, _, _, st, _ in units}, key=lambda k: (_bench_rank(k[0]), k))
    for b, m, h, q, st in keys:
        g = [x for x in units if x[0] == b and x[2] == m and x[3] == h and x[4] == q]
        ex = np.array([x[8] for x in g], bool)
        A, B = np.array([x[5] for x in g], float), np.array([x[6] for x in g], float)
        f = np.median if st == 'median' else np.mean
        for arm, v in (('variant', A), ('base', B)):
            v = ST.as_failure(v[~ex])
            c = ST.ci(v, f, n_boot=NB, dropna=False)
            ci_rows.append(dict(bench=b, model=m, horizon=h, quantity=q, arm=arm, stat=st, n=c.n_rows,
                                n_inf=int(np.isinf(v).sum()), n_excluded=int(ex.sum()), **_ci_cols(c, 'value')))
        row = dict(bench=b, model=m, horizon=h, quantity=q, **_paired_row(f'{m}: variant vs base', A, B, exclude=ex),
                   **{f'lr_{k}': x for k, x in ST.paired_lr(A, B, n_boot=NB, exclude=ex).items()}, **fp.get(b, {}))
        if claim and (b, m, h, q) == ('generality/strong', 'pem', 10.0, 'pos'):
            row.update(ST.paired_lr(A, B, n_boot=NB, exclude=ex))
            _headline(claim, f'{name}_paired.csv', row, 'strong truth, PEM, 10 s displacement, median log-ratio '
                      'variant (learned prior) / base (default prior)')
        pr.append(row)
    _write(res / f'{name}_ci.csv', ci_rows)
    _write(res / f'{name}_paired.csv', pr)
    return len({(x[0], x[1]) for x in units})


def g1_prior(run, res):
    """G1: learned vs default prior on the generality configs and pem_world seeds (paired per unit)."""
    units, arms, fp = [], {}, {}
    pd = run / 'out' / 'pem_world_prior'
    for tier in TIERS:                        # bench label generality/<tier>: strong first
        gd = _tier_dir(run, 'generality_prior', tier)
        if not gd.exists():
            continue
        bn = f'generality/{tier}'
        var, base = _gen_units(gd, 'cfg_*.json'), _gen_units(_tier_dir(run, 'generality', tier), 'cfg_*.json')
        arms[bn] = _variant(gd)
        ok, fp[bn] = _fp_check(var, base)
        plan, _ = planned(run, bn, set(var) | set(base))
        for s in sorted(set(var) | set(base) | {int(u) for u in plan if u.lstrip('-').isdigit()}, key=str):
            for m, sk in (('ee', 'ee'), ('pem', 'pem')):
                for h in (1.0, 3.0, 10.0):
                    for q in ('pos', 'yaw'):
                        a, b = _gen_val(var.get(s), m, h, q, sk), _gen_val(base.get(s), m, h, q, sk)
                        units.append((bn, s, m, h, q, a, b, 'median', s in var and s in base and s not in ok))
    if pd.exists():
        var, base = _pw_units(pd), _pw_units(run / 'out' / 'pem_world')
        arms['pem_world'] = _variant(pd)
        ok, fp['pem_world'] = _fp_check(var, base)
        plan, _ = planned(run, 'pem_world', set(var) | set(base))
        for s in sorted(set(var) | set(base) | {int(u) for u in plan if u.lstrip('-').isdigit()}, key=str):
            for m in ('ee', 'ee_card', 'pem'):
                for h in (1.0, 3.0, 10.0):
                    for q in ('pos', 'yaw'):
                        a, b = _pw_val(var.get(s), m, h, q), _pw_val(base.get(s), m, h, q)
                        units.append(('pem_world', s, m, h, q, a, b, 'mean', s in var and s in base and s not in ok))
    n = _g_rows('g1_prior', res, units, fp, claim='H6 (G1 prior)')
    if not n:
        return 'g1_prior: not run'
    (res / 'g1_prior_arms.json').write_text(json.dumps(dict(arms=arms, fingerprints=fp), indent=1))
    err = {b: f for b, f in fp.items() if f['n_fp_mismatch'] or f['n_fp_missing']}
    return (f'g1_prior: {n} units; arms {arms}; sessions matched ' +
            ', '.join(f'{b} {f["n_fp_match"]}' for b, f in fp.items()) +
            (f'; ERROR session fingerprint mismatch/missing (left out of the pairs): {err}' if err else ''))


def _fixed_choice(units, s, err, rules, same):
    """Best-on-average fixed candidate for unit ``s``, chosen on the OTHER units (other families when there are
    several, else leave-one-unit-out; same submerged/surface class): mean log(err / rules err) at 10 s; a candidate
    a unit lacks counts as the rules. None when nothing to choose from."""
    train = [u for u in units if u != s and same(u, s)]
    names = sorted({n for u in train for n in err.get(u, {})})
    best, bv = None, np.inf
    for n in names:
        v = [math.log(max(err[u].get(n, rules[u]), 1e-6) / max(rules[u], 1e-6)) for u in train
             if np.isfinite(rules.get(u, np.nan)) and np.isfinite(err[u].get(n, rules[u]))]
        if v and np.mean(v) < bv:
            best, bv = n, float(np.mean(v))
    return best


def g2_select(run, res):
    """G2 on the same sessions per unit: rules (api.identify select='rules', its primary), per select mode the
    selection's predictor (``<mode>``: the stack when chosen) and the exported single card (``<mode>_card``), the
    best-on-average FIXED candidate (chosen on the other families: leave-one-family-out), and the ORACLE candidate in
    hindsight (best test error among the refitted candidates of the widest arm; context only, uses the truth).
    Verification that deferred (selection mode 'none') scores as the rules (a tie, not an exclusion). Absolute errors
    (median m / rad with intervals over units) in g2_select_ci.csv; paired differences (m) in g2_select_paired.csv;
    strong truth first."""
    benches = [(f'generality/{t}', _tier_dir(run, 'generality_select', t), 'sel_*.json', _gen_val, 'score')
               for t in TIERS] + [('pem_world', run / 'out' / 'pem_world_select', 'pw_select_*.json', _pw_val, 'pos')]
    long, ci_rows, pr, arms, notes = [], [], [], {}, []
    HQ = [(h, q) for h in (1.0, 3.0, 10.0) for q in ('pos', 'yaw')]
    for b, d, pat, val, key in benches:
        if not d.exists():
            continue
        info = _variant(d)
        v = info.get('variant', 'verify')
        modes = [v] if isinstance(v, str) else list(v)
        recs = {u: r for u, r in _gen_units(d, pat).items() if key in r}
        n_to = sum('timeout' in r.get('status', {}) for r in _gen_units(d, pat).values())
        if not recs:
            continue
        wide = 'verify_all' if 'verify_all' in modes else modes[-1]
        units = sorted(recs, key=str)
        plan, _ = planned(run, b, units)
        missing = [u for u in plan if u.lstrip('-').isdigit() and int(u) not in recs]   # no record: every arm fails

        def arm_val(r, m, h, q, ref):
            st = ref if not m.startswith('cand:') else wide
            return val(r, m, h, q, st)
        V = {}                                                     # (arm, unit, h, q) -> value
        deferred = {m: set() for m in modes}
        for u in units:
            r = recs[u]
            for h, q in HQ:
                V[('rules', u, h, q)] = arm_val(r, 'rules', h, q, 'rules')
                for m in modes:
                    if (r.get('arms', {}).get(m) or {}).get('mode') == 'none':
                        deferred[m].add(u)                         # verification deferred to the rules: a tie
                        V[(m, u, h, q)] = V[(f'{m}_card', u, h, q)] = V[('rules', u, h, q)]
                    else:
                        V[(m, u, h, q)] = arm_val(r, m, h, q, m)
                        V[(f'{m}_card', u, h, q)] = arm_val(r, f'{m}_card', h, q, m)
        # candidate errors at 10 s position (fixed choice and oracle)
        err = {u: {m[5:]: x for m in recs[u].get(key, {}) if m.startswith('cand:')
                   for x in [arm_val(recs[u], m, 10.0, 'pos', None)] if np.isfinite(x)} for u in units}
        rules10 = {u: V[('rules', u, 10.0, 'pos')] for u in units}
        fams = {u: recs[u].get('family') for u in units}
        subs = {u: bool(recs[u].get('submerged')) for u in units}
        multi = len(set(fams.values())) > 1
        same = (lambda a, c: fams[a] != fams[c] and subs[a] == subs[c]) if multi else \
            (lambda a, c: subs[a] == subs[c])
        fixed_name, oracle_name = {}, {}
        for u in units:
            fx = _fixed_choice(units, u, err, rules10, same)
            fixed_name[u] = fx
            oracle_name[u] = min(err[u], key=err[u].get) if err[u] else None
            for h, q in HQ:
                V[('fixed', u, h, q)] = arm_val(recs[u], f'cand:{fx}', h, q, None) if fx in err[u] else \
                    V[('rules', u, h, q)]
                V[('oracle', u, h, q)] = arm_val(recs[u], f'cand:{oracle_name[u]}', h, q, None) \
                    if oracle_name[u] else np.nan
        arm_list = ['rules', *[x for m in modes for x in (m, f'{m}_card')], 'fixed', 'oracle']
        role = lambda a: 'context only: oracle in hindsight (truth)' if a == 'oracle' else 'headline'   # noqa
        for a in arm_list:
            for h, q in HQ:
                x = ST.as_failure([V[(a, u, h, q)] for u in units] + [np.inf] * len(missing))
                c = ST.ci(x, np.median, n_boot=NB, dropna=False)
                ci_rows.append(dict(bench=b, arm=a, role=role(a), horizon=h, quantity=q, stat='median',
                                    unit='m' if q == 'pos' else 'rad', n=len(x), n_inf=int(np.isinf(x).sum()),
                                n_missing_records=len(missing),
                                    n_deferred=len(deferred.get(a.replace('_card', ''), ())), n_timeout=n_to,
                                    **_ci_cols(c, 'value')))
                for u, xv in zip(units, x[:len(units)]):
                    long.append(dict(bench=b, unit=u, family=fams[u], arm=a, horizon=h, quantity=q, value=xv,
                                     deferred=u in deferred.get(a.replace('_card', ''), ()),
                                     fixed_name=fixed_name[u] if a == 'fixed' else '',
                                     oracle_name=oracle_name[u] if a == 'oracle' else ''))
        comps = [(m, 'rules') for m in modes] + [(f'{m}_card', 'rules') for m in modes] + \
            [(m, f'{m}_card') for m in modes] + [('fixed', 'rules')] + [(m, 'fixed') for m in modes]
        if 'verify' in modes and 'verify_all' in modes:
            comps.append(('verify_all', 'verify'))
        comps.append(('oracle', 'rules'))
        for a, c in comps:
            for h, q in HQ:
                va = [V[(a, u, h, q)] for u in units] + [np.inf] * len(missing)
                vc = [V[(c, u, h, q)] for u in units] + [np.inf] * len(missing)
                row = dict(bench=b, role=role(a), horizon=h, quantity=q, **_paired_row(f'{a} vs {c}', va, vc),
                           **{f'lr_{k}': x for k, x in ST.paired_lr(va, vc, n_boot=NB).items()})
                if (b, a, c, h, q) == ('generality/strong', modes[0], 'rules', 10.0, 'pos'):
                    row.update(ST.paired_lr(va, vc, n_boot=NB))
                    _headline('H6 (G2 select)', 'g2_select_paired.csv', row, f'strong truth, {modes[0]} vs rules, '
                              '10 s displacement, median log-ratio')
                pr.append(row)
        arms[b] = dict(info, per_unit=[dict(unit=u, fixed=fixed_name[u], oracle=oracle_name[u],
                                            **{f'{m}_{k}': (recs[u].get('arms', {}).get(m) or {}).get(k)
                                               for m in ['rules', *modes] for k in ('primary', 'winner', 'mode',
                                                                                   'seconds')})
                                       for u in units])
        notes.append(f'{b}: {len(units)} units, {len(missing)} planned without a record, {n_to} timeouts, deferred ' +
                     ', '.join(f'{m} {len(deferred[m])}' for m in modes) + ', crashes ' +
                     ', '.join(f'{m} {sum(r.get("status", {}).get(m) == "crash" for r in recs.values())}'
                               for m in ['rules', *modes]))
    if not ci_rows:
        return 'g2_select: not run'
    _write(res / 'g2_select.csv', long)
    _write(res / 'g2_select_ci.csv', ci_rows)
    for r in pr:            # paper/make_figs.py g12 reads model == 'primary [<mode> vs rules]'
        r['model'] = f"primary [{r['comparison']}]"
    _write(res / 'g2_select_paired.csv', pr)
    (res / 'g2_select_arms.json').write_text(json.dumps(arms, indent=1, default=str))
    return 'g2_select: ' + '; '.join(notes)


def repro(run, res):
    """Two-host repeat (repro_<host>/): the rules arm on the same configs / seeds on each host. Per unit: hosts, CPU
    models, session fingerprints (match?), 10 s position error of the rules primary on each host, the spread."""
    dirs = sorted(d for d in (run / 'out').glob('repro_*') if d.is_dir())
    if len(dirs) < 1:
        return 'repro: not run'
    env = {}
    for f in (run / 'env').glob('*.json'):
        e = json.loads(f.read_text())
        env[e.get('hostname')] = e.get('cpu_model')
    data = {}                                              # (bench, unit) -> [(host label, rec)]
    for d in dirs:
        for b, pat in (('generality', 'sel_*.json'), ('pem_world', 'pw_select_*.json')):
            for u, r in _gen_units(d / b, pat).items():
                data.setdefault((b, u), []).append((d.name[len('repro_'):], r))
    rows = []
    for (b, u), lst in sorted(data.items()):
        val = _gen_val if b == 'generality' else _pw_val
        if len(lst) < 2:
            rows.append(dict(bench=b, unit=u, note='only one host ran this unit'))
            continue
        (la, ra), (lb, rb) = lst[:2]
        for h, q in ((10.0, 'pos'), (10.0, 'yaw'), (3.0, 'pos')):
            a, c = val(ra, 'rules', h, q, 'rules'), val(rb, 'rules', h, q, 'rules')
            rows.append(dict(bench=b, unit=u, horizon=h, quantity=q, host_a=la, host_b=lb,
                             machine_a=ra.get('host'), machine_b=rb.get('host'),
                             cpu_a=env.get(ra.get('host')), cpu_b=env.get(rb.get('host')),
                             same_machine=ra.get('host') == rb.get('host'),
                             session_match=ra.get('session_sha1') == rb.get('session_sha1'),
                             primary_a=(ra.get('arms', {}).get('rules') or {}).get('primary'),
                             primary_b=(rb.get('arms', {}).get('rules') or {}).get('primary'),
                             value_a=a, value_b=c, abs_diff=abs(a - c) if np.isfinite(a - c) else np.nan,
                             rel_diff=abs(a - c) / max(abs(a), abs(c), 1e-12) if np.isfinite(a - c) else np.nan))
    _write(res / 'repro.csv', rows)
    sc = [r for r in rows if r.get('quantity') == 'pos' and r.get('horizon') == 10.0]
    m = sum(bool(r['session_match']) for r in sc)
    d = [r['rel_diff'] for r in sc if np.isfinite(r.get('rel_diff', np.nan))]
    same = sum(bool(r['same_machine']) for r in sc)
    return (f'repro: {len(sc)} units on two hosts ({same} on the SAME machine: no cross-host evidence there); '
            f'sessions identical {m}/{len(sc)}; 10 s pos rel. spread median {np.median(d) if d else np.nan:.3g}, '
            f'max {max(d) if d else np.nan:.3g}')


# ============================================================================================ M1
M1_PRIMARY = {'cat_dock': 't_capture', 'cat_fig8_fast': 'rms_pos', 'rov_fig8_fast': 'rms_pos',
              'auv_depth_steps': 'rms_pos'}


def m1(run, res):
    files = sorted(glob.glob(str(run / 'out' / 'm1' / 'rows_*.csv')))
    rows = [r for f in files for r in _read(f)]
    if not rows:
        return 'm1: no rows'
    from bench import m1 as M1
    _write(res / 'm1.csv', rows, M1.FIELDS)
    out, pr = [], []
    T = lambda x: str(x).strip().lower() == 'true'                          # noqa: E731
    for sc in sorted({r['scenario'] for r in rows}):
        S = [r for r in rows if r['scenario'] == sc]
        seeds = sorted({r['seed'] for r in S})
        get = {(r['seed'], r['method']): r for r in S}
        for m in sorted({r['method'] for r in S}):
            ga = [r for r in S if r['method'] == m]                 # crashed runs: success = False (never dropped)
            g = [r for r in ga if not r.get('error')]
            succ = np.array([T(r.get('success')) and not r.get('error') for r in ga], float)
            row = dict(scenario=sc, method=m, n=len(ga), n_error=len(ga) - len(g))
            row.update(_ci_cols(ST.ratio_ci(succ, np.ones_like(succ), n_boot=NB), 'success_rate'))
            for q in ('rms_pos', 'max_pos', 't_capture', 'pred_pos_5s', 'pred_yaw_5s', 'pool_s', 'energy_kJ'):
                row.update(_ci_cols(ST.ci([_f(r.get(q)) for r in g], np.mean, n_boot=NB), f'{q}_mean'))
            out.append(row)
        prim = M1_PRIMARY.get(sc, 'rms_pos')

        def val(s, m, q):
            r = get.get((s, m))
            if r is None or r.get('error'):
                return np.inf if q != 'pred_pos_5s' else np.nan
            v = _f(r.get(q))
            return np.inf if (q == 't_capture' and not np.isfinite(v)) else v
        for a, b in (('pem', 'ee_standard'), ('pem', 'ee_quick'), ('ee_standard', 'team'), ('pem', 'team'),
                     ('pem', 'karras'), ('pem', 'field'), ('ee_standard', 'karras'), ('ee_standard', 'field')):
            if not any(m == a for _, m in get) or not any(m == b for _, m in get):
                continue
            for q in (prim, 'pred_pos_5s'):
                pr.append(dict(scenario=sc, quantity=q, **_paired_row(f'{a} vs {b}', [val(s, a, q) for s in seeds],
                                                                       [val(s, b, q) for s in seeds])))
    for r in out:                    # success = the task tolerance on the TRUE plant (bench.m1 metrics), never oracle-
        r['role'] = ('context only: diagnostic oracle (world truth through the same tuning rule)'   # relative
                     if r['method'] == 'oracle' else 'headline')
    _write(res / 'm1_ci.csv', out)
    _write(res / 'm1_paired.csv', pr)
    return f'm1: {len(rows)} rows'


# ============================================================================================ time to ready
H4_HEAD = ('H4 time to ready. Success = the team controller retuned on the fit meets the team tolerance on the TRUE '
           'plant (track: task error <= tol, no contact; dock: every goal captured). False ready = declared ready and '
           'not a success. TTR (pool s) = ready_s of a ready that is a success, pool_s of a correct setup stop, else the '
           'budget (false ready, never ready, crashed, missing: the budget, the worst score). TTR statistics are on '
           'reachable units (the exact-parameter reference meets the tolerance on that seed: row "reachable", else '
           'the oracle row "feasible"); counts are on every planned unit. False ready: count k of n planned runs with '
           'a Clopper-Pearson 95 % interval. Arms = the methods the rows carry; team = team gains (trivial floor, never '
           'ready); oracle = context only (file ttr_context.csv). Headline: ALL scenarios, reachable, adaptive vs '
           'standard, paired TTR difference (s).')


def _T(x):
    return str(x).strip().lower() == 'true'


def ttr_success(r):
    """Headline success on the true plant, from the row's own columns (independent of bench.time_to_ready._ttr):
    rows written with the 12-07 definitions (``never_ready_feasible`` present) carry it as ``success``; older rows are
    recomputed (track: task_err <= tol and no contact; dock: success_m1). A crashed run is not a success."""
    if r.get('error'):
        return False
    if 'never_ready_feasible' in r or r.get('tol') in ('', None):
        return _T(r.get('success'))
    if r.get('target') not in ('', None) and str(r.get('target')) != 'nan' or r.get('captured_ctrl') in ('', None):
        return _f(r['task_err']) <= _f(r['tol']) and (_f(r.get('contact_s')) or 0.0) == 0.0
    return _T(r.get('success_m1'))


def ttr_false_ready(r):
    return (not r.get('error')) and _T(r.get('ready')) and not ttr_success(r)


def ttr_seconds(r, budget):
    """TTR of one run (H4_HEAD): a false ready is the budget, never its ready time."""
    if r.get('error'):
        return float(budget)
    if _T(r.get('ready')) and str(r.get('ready_s', '')).strip() not in ('', 'None', 'nan') and ttr_success(r):
        return _f(r['ready_s'])
    if _T(r.get('correct_stop')):
        return _f(r['pool_s'])
    return float(budget)


def _cp_cols(k, n, prefix):
    lo, hi = ST.clopper_pearson(k, n)
    return {f'{prefix}_k': int(k), f'{prefix}_n': int(n), f'{prefix}_cp_lo': lo, f'{prefix}_cp_hi': hi}


def ttr(run, res):
    files = sorted(glob.glob(str(run / 'out' / 'ttr' / 'final' / '*.rows.json')))
    rows = [r for f in files for r in json.loads(Path(f).read_text())]
    if not rows:
        for f in ('h4_ttr.csv', 'h4_paired.csv', 'ttr_ci.csv', 'ttr_paired.csv'):
            _write(res / f, [])
        return 'ttr: no rows (time_to_ready not run or not importable)'
    try:
        from bench import time_to_ready as TT
        keys, budget = TT.FIELDS, float(TT.BUDGET_S)
    except Exception:                                                      # noqa: BLE001
        keys, budget = None, 1200.0
    _write(res / 'ttr.csv', rows, keys)
    arms = sorted({r['method'] for r in rows if r['method'] != 'oracle'})
    plan, pnote = planned(run, 'ttr', {f"{r['scenario']}|{r['seed']}" for r in rows})
    get = {(r['scenario'], str(r['seed']), r['method']): r for r in rows}
    # reachable per unit: any row's 'reachable', else the oracle row's 'feasible'
    reach = {}
    for u in plan:
        sc, sd = u.split('|', 1)
        vals = [get[(sc, sd, m)].get('reachable') for m in arms + ['oracle'] if (sc, sd, m) in get]
        vals = [v for v in vals if str(v).strip().lower() in ('true', 'false')]
        o = get.get((sc, sd, 'oracle'), {})
        if vals:
            reach[u] = _T(vals[0])
        elif str(o.get('feasible', '')).strip().lower() in ('true', 'false'):
            reach[u] = _T(o['feasible'])
        else:
            reach[u] = None

    def run_of(u, m):
        sc, sd = u.split('|', 1)
        return get.get((sc, sd, m)) or dict(scenario=sc, seed=sd, method=m, error='missing: planned run without a row')
    out, h4, pr, h4p, ctx = [], [], [], [], []
    scen = sorted({u.split('|', 1)[0] for u in plan})
    for sc in scen + ['ALL']:
        U = [u for u in plan if sc == 'ALL' or u.split('|', 1)[0] == sc]
        UR = [u for u in U if reach[u]]
        for m in arms:
            g = [run_of(u, m) for u in U]
            t_all = np.array([ttr_seconds(r, budget) for r in g])
            succ = np.array([ttr_success(r) for r in g], float)
            ready = np.array([_T(r.get('ready')) and not r.get('error') for r in g], float)
            fr = np.array([ttr_false_ready(r) for r in g], float)
            cs = np.array([_T(r.get('correct_stop')) for r in g], float)
            nerr = sum(bool(r.get('error')) for r in g)
            nrf = sum((not _T(r.get('ready'))) and not _T(r.get('correct_stop')) and ttr_success(r) for r in g)
            row = dict(scenario=sc, method=m, role='trivial floor (team gains, never ready)' if m == 'team' else
                       'arm', n=len(g), n_error=nerr, n_ready=int(ready.sum()), n_correct_stop=int(cs.sum()),
                       n_false_stop=int(sum(_T(r.get('false_stop')) for r in g)), n_never_ready_feasible=int(nrf))
            row.update(_ci_cols(ST.ci(t_all, np.mean, n_boot=NB, dropna=False), 'ttr_s_mean'))
            row.update(_ci_cols(ST.ratio_ci(succ, np.ones_like(succ), n_boot=NB), 'success_rate'))
            row.update(_ci_cols(ST.ratio_ci(fr, ready, n_boot=NB), 'false_ready_rate'))
            row.update(_ci_cols(ST.ci([_f(r.get('task_err')) for r in g], np.mean, n_boot=NB), 'task_err_mean'))
            out.append(row)
            t_r = np.array([ttr_seconds(run_of(u, m), budget) for u in UR])
            hrow = dict(scenario=sc, method=m, role=row['role'], n_units=len(U), n_reachable=len(UR),
                        n_reach_unknown=sum(reach[u] is None for u in U), n_error=nerr,
                        **_ci_cols(ST.ci(t_r, np.median, n_boot=NB, dropna=False), 'ttr_reach_median_s'),
                        **_ci_cols(ST.ci(t_r, np.mean, n_boot=NB, dropna=False), 'ttr_reach_mean_s'),
                        **_cp_cols(int(succ.sum()), len(g), 'success'), **_cp_cols(int(fr.sum()), len(g), 'false_ready'),
                        n_ready=int(ready.sum()), n_correct_stop=int(cs.sum()), n_never_ready_feasible=int(nrf))
            h4.append(hrow)
            sv = [r for r in g if str(r.get('success_vs_oracle', '')).strip().lower() in ('true', 'false')]
            if sv:
                v = np.array([_T(r['success_vs_oracle']) for r in sv], float)
                ctx.append(dict(scenario=sc, method=m, n=len(sv), label='context only: success relative to the '
                                'oracle controller (oracle-relative, not a readiness score; REALITY 2)',
                                **_ci_cols(ST.ratio_ci(v, np.ones_like(v), n_boot=NB), 'context_success_vs_oracle_rate')))
        o = [get[(u.split('|', 1)[0], u.split('|', 1)[1], 'oracle')] for u in U
             if (u.split('|', 1)[0], u.split('|', 1)[1], 'oracle') in get]
        if o:
            k = sum(ttr_success(r) for r in o)
            ctx.append(dict(scenario=sc, method='oracle', n=len(o), label='context only: exact parameters through the '
                            'same retune (diagnostic oracle)', **_cp_cols(k, len(o), 'success')))
        for a in [x for x in ('adaptive',) if x in arms]:
            for b in [x for x in arms if x != a]:
                for q in ('ttr', 'task_err'):
                    UU = UR if q == 'ttr' else U
                    f = (lambda r: ttr_seconds(r, budget)) if q == 'ttr' else \
                        (lambda r: np.inf if r.get('error') else _f(r.get('task_err')))
                    va, vb = [f(run_of(u, a)) for u in UU], [f(run_of(u, b)) for u in UU]
                    prow = dict(scenario=sc, quantity=q + (' (reachable units, s)' if q == 'ttr' else ' (m)'),
                                **_paired_row(f'{a} vs {b}', va, vb))
                    if q == 'ttr' and sc == 'ALL' and b == 'standard':
                        prow['what'] = 'H4 headline'
                        HEADLINES.append(dict(claim='H4', file='h4_paired.csv', what='ALL scenarios, reachable units, '
                                              'adaptive vs standard, median paired TTR difference (s)',
                                              comparison=prow['comparison'], n=prow['n'], wins=prow['wins_a'],
                                              losses=prow['wins_b'], ties=prow['ties'], value=prow['med_diff'],
                                              value_lo=prow['med_diff_lo'], value_hi=prow['med_diff_hi']))
                        prow['headline'] = 'HEADLINE'
                    (h4p if q == 'ttr' else pr).append(prow)
                    if q == 'ttr':
                        pr.append(dict(prow))
    h4 = [dict(rule=H4_HEAD if i == 0 else '', **r) for i, r in enumerate(h4)]
    _write(res / 'h4_ttr.csv', h4)
    _write(res / 'h4_paired.csv', h4p)
    _write(res / 'ttr_ci.csv', out)
    _write(res / 'ttr_paired.csv', pr)
    if ctx:
        _write(res / 'ttr_context.csv', ctx)
    return f'ttr: {len(rows)} rows, arms {arms} ({pnote}; reachable {sum(bool(v) for v in reach.values())}/{len(plan)})'


# ============================================================================================ November bags
def chunk_blocks(bags, t0s, gap=4.5, max_s=30.0):
    """Driving blocks: per bag, anchors in time order split at gaps > ``gap`` s (stops between driven windows) and
    every ``max_s`` s (long windows; 30 s = 3 horizons); returns a block label per row."""
    bags = np.asarray(bags, dtype=object)
    t0s = np.asarray(t0s, float)
    lab = np.empty(len(t0s), dtype=object)
    for b in dict.fromkeys(bags):
        idx = np.where(bags == b)[0]
        ts = np.unique(t0s[idx])
        bid, start, prev, ids = 0, None, None, {}
        for t in ts:
            if prev is not None and (t - prev > gap or t - start >= max_s):
                bid += 1
                start = t
            if start is None:
                start = t
            ids[t] = bid
            prev = t
        for i in idx:
            lab[i] = f'{b}#{ids[t0s[i]]}'
    return lab


def bags_split(run, res, split):
    f = run / 'real' / split / 'per_anchor_ms6.0_xt1.csv'
    if not f.exists():
        return f'{split}: no per-anchor rows'
    rows = _read(f)
    for r in rows:
        r['t0'], r['horizon'] = float(r['t0']), float(r['horizon'])
    blk = chunk_blocks([r['bag'] for r in rows], [r['t0'] for r in rows])
    for r, b in zip(rows, blk):
        r['block'] = b
    out, pr = [], []
    regimes = ['all'] + sorted({r['regime'] for r in rows})
    for reg in regimes:
        R = rows if reg == 'all' else [r for r in rows if r['regime'] == reg]
        for m in sorted({r['model'] for r in R}):
            for h in sorted({r['horizon'] for r in R}):
                x = [r for r in R if r['model'] == m and r['horizon'] == h]
                pe = np.array([_f(r['pos_err_m']) for r in x])
                ye = np.array([_f(r['yaw_err_rad']) for r in x])
                re = np.array([_f(r['r_err_radps']) for r in x])
                cl, bl = [r['bag'] for r in x], [r['block'] for r in x]
                cm = ST.ci(pe, np.median, cl, bl, n_boot=NB)
                cmean = ST.ci(pe, np.mean, cl, bl, n_boot=NB)
                cy = ST.ci(ye, np.median, cl, bl, n_boot=NB)
                out.append(dict(regime=reg, model=m, horizon=h, n=int(np.isfinite(pe).sum()),
                                pos_med_m=round(float(np.nanmedian(pe)), 3), pos_mean_m=round(float(np.nanmean(pe)), 3),
                                yaw_med_rad=round(float(np.nanmedian(ye)), 3),
                                r_med_radps=round(float(np.nanmedian(re)), 3),
                                pos_med_lo=cm.lo, pos_med_hi=cm.hi, pos_mean_lo=cmean.lo, pos_mean_hi=cmean.hi,
                                yaw_med_lo=cy.lo, yaw_med_hi=cy.hi, n_bags=len(set(cl)), n_blocks=len(set(bl)),
                                ci_method=cm.method))
        # paired at the block level (block median of each model), resampling bags then blocks
        for h in sorted({r['horizon'] for r in R}):
            for q in ('pos_err_m', 'yaw_err_rad'):
                blocks = sorted({r['block'] for r in R})
                med = {}
                for r in R:
                    if r['horizon'] == h:
                        med.setdefault((r['block'], r['model']), []).append(_f(r[q]))
                bag_of = {r['block']: r['bag'] for r in R}
                v = lambda m: [float(np.nanmedian(med[(b, m)])) if (b, m) in med else np.nan for b in blocks]  # noqa
                for a, b in (('pem', 'ee'), ('pem', 'zero'), ('pem', 'const_vel'), ('ee', 'zero')):
                    pr.append(dict(regime=reg, horizon=h, quantity=q + ' (block median)',
                                   **_paired_row(f'{a} vs {b}', v(a), v(b), clusters=[bag_of[x] for x in blocks])))
    keys = ['regime', 'model', 'horizon', 'n', 'pos_med_m', 'pos_mean_m', 'yaw_med_rad', 'r_med_radps']
    _write(res / f'{split}_heldout.csv', out, keys + [k for k in out[0] if k not in keys])
    _write(res / f'{split}_paired.csv', pr)
    return f'{split}: {len({r["t0"] for r in rows})} anchors, {len(set(blk))} blocks, ' \
           f'{len({r["bag"] for r in rows})} bags'


# ============================================================================================ band coverage
def _band_rows(run, card, logs, frame):
    f = run / 'out' / 'bands' / f'rows_{card}_on_{logs}_{frame}.csv'
    if not f.exists():
        return None
    rows = _read(f)
    for r in rows:
        for k in ('t0', 'horizon', 'dist', 'r_q'):
            r[k] = float(r[k])
    return rows


def _split_half(rows):
    t0s = sorted({r['t0'] for r in rows})
    cut = t0s[len(t0s) // 2]
    return [r for r in rows if r['t0'] < cut], [r for r in rows if r['t0'] >= cut]


def _cov_ci(test, scale, h):
    x = [r for r in test if r['horizon'] == h]
    if not x or not np.isfinite(scale):
        return ST.CI(np.nan, np.nan, np.nan, 0, len(x), '-')
    ins = np.array([r['dist'] <= scale * max(r['r_q'], 1e-9) for r in x], float)
    blk = chunk_blocks([r['bag'] for r in x], [r['t0'] for r in x])
    return ST.ratio_ci(ins, np.ones_like(ins), clusters=[r['bag'] for r in x], blocks=blk, n_boot=NB)


def h5_files(run):
    """[(set, calibration group file)] of the H5 band rows (bench/bands_gen.py): one file = one card = one calibration."""
    out = []
    for f in sorted((run / 'out' / 'bands').glob('h5_pem_world_*.csv')):
        out.append(('pem_world', f))
    for f in sorted((run / 'out' / 'bands').glob('h5_d1_fit*.csv')):
        out.append(('D1', f))
    for d in sorted((run / 'out').glob('bands_gen*')):
        tier = d.name[len('bands_gen_'):] if d.name != 'bands_gen' else 'fossen'
        out += [(f'generality/{tier}', f) for f in sorted(d.glob('h5_*.csv'))]
    return out


H5_HEAD = ('H5 error bands: split-conformal coverage of the PEM card\'s band (scale from its own held-back calibration '
           'windows, own odometry) on test windows vs truth (frame ref) and own odometry (own); nominal 0.90; the raw '
           'posterior band (scale 1) is the contrast. Cluster bootstrap over units, 10k, seed 0. A calibration group '
           'without a finite scale at a horizon delivers no band: left out of conformal_coverage (counted in '
           'n_groups_uncalibrated) and scored as misses in coverage_uncal_as_miss. CAVEAT: the final design has only '
           '16 calibration anchors per horizon per configuration, below the product\'s own minimum (hydroid/est/'
           'bands.py MIN_ANCHORS: 20 up to 3 s, 60 at 10 s; see median_cal_anchors / below_product_minimum), so the '
           '10 s scale is noisy per configuration; coverage is pooled over configurations. Headline: generality strong '
           'truth, ALL families (pooled), frame ref, 10 s, conformal_coverage.')


def h5_bands(run, res):
    """H5 band coverage: per calibration group (one card) the split-conformal scale from its own 'cal' rows (the
    product's held-back windows, own odometry); coverage of its test rows ('ref': vs truth / the reference; 'own':
    own odometry) pooled over groups, with the raw posterior band (scale 1) as the contrast. Cluster bootstrap by unit
    (configuration / seed / D1 run). Groups whose calibration has too few anchors for a finite scale at a horizon
    (ceil((n + 1) q) > n) are left out at that horizon and counted (n_groups_uncalibrated): a rule on the calibration
    count only."""
    from bench import bands_gen as BG
    from hydroid.est import bands as B
    HS, Q = B.HORIZONS, B.Q
    files = h5_files(run)
    if not files:
        return 'h5_bands: no rows'
    data = {}
    for st, f in files:
        rows = BG.read_rows(f)
        cal = [r for r in rows if r['frame'] == 'cal']
        sc = B.scale_from(cal, HS, Q, 'ratio')
        data.setdefault(st, []).append((f.stem, rows, sc))
    out = []
    for st, groups in data.items():
        fams = sorted({r['family'] for _, rows, _ in groups for r in rows if r['family']})
        for fam in ['ALL'] + (fams if st.startswith('generality') and len(fams) > 1 else []):
            for frame in ('ref', 'own'):
                for h in HS:
                    ins, raw, cl, scs, rad, err, n_unc, n_g = [], [], [], [], [], [], 0, 0
                    ins_all, cl_all, ncal = [], [], []
                    for g, rows, sc in groups:
                        t = [r for r in rows if r['frame'] == frame and r['horizon'] == h
                             and (fam == 'ALL' or r['family'] == fam)]
                        if not t:
                            continue
                        n_g += 1
                        ncal.append(sum(r['frame'] == 'cal' and r['horizon'] == h for r in rows))
                        if not np.isfinite(sc.get(h, np.nan)):
                            n_unc += 1                       # no band delivered: its test rows are misses (ins_all)
                            ins_all += [0.0] * len(t)
                            cl_all += [f"{g}|{r['unit']}" for r in t]
                            continue
                        ins_all += [float(r['dist'] <= sc[h] * max(r['r_q'], 1e-9)) for r in t]
                        cl_all += [f"{g}|{r['unit']}" for r in t]
                        scs.append(sc[h])
                        for r in t:
                            ins.append(float(r['dist'] <= sc[h] * max(r['r_q'], 1e-9)))
                            raw.append(float(r['dist'] <= r['r_q']))
                            cl.append(f"{g}|{r['unit']}")
                            rad.append(sc[h] * r['r_q'])
                            err.append(r['dist'])
                    if not n_g:
                        continue
                    row = dict(set=st, group=fam, frame=frame, horizon=h, nominal=Q, n_groups=n_g,
                               n_groups_uncalibrated=n_unc, n_test=len(ins), n_units=len(set(cl)),
                               median_cal_anchors=float(np.median(ncal)) if ncal else np.nan,
                               product_min_anchors=B.min_anchors(h),
                               below_product_minimum=bool(ncal and np.median(ncal) < B.min_anchors(h)))
                    if ins_all:
                        ca = ST.ratio_ci(np.array(ins_all), np.ones(len(ins_all)), clusters=cl_all, n_boot=NB)
                        row.update(**_ci_cols(ca, 'coverage_uncal_as_miss'))
                    if ins:
                        c = ST.ratio_ci(np.array(ins), np.ones(len(ins)), clusters=cl, n_boot=NB)
                        pc = ST.ratio_ci(np.array(raw), np.ones(len(raw)), clusters=cl, n_boot=NB)
                        row.update(**_ci_cols(c, 'conformal_coverage'), **_ci_cols(pc, 'posterior_coverage'),
                                   median_scale=float(np.median(scs)), median_band_m=float(np.median(rad)),
                                   median_err_m=float(np.median(err)), ci_method=c.method)
                    if (st, fam, frame, float(h)) == ('generality/strong', 'ALL', 'ref', 10.0) and ins:
                        _headline('H5', 'h5_bands.csv', dict(row, value=row.get('conformal_coverage'),
                                                             value_lo=row.get('conformal_coverage_lo'),
                                                             value_hi=row.get('conformal_coverage_hi'),
                                                             comparison=f'coverage vs nominal {Q}', n=len(ins)),
                                  'generality strong truth, all families, 10 s, split-conformal coverage vs truth')
                        row['headline'] = 'HEADLINE'
                    out.append(row)
    if out:
        out[0] = dict(rule=H5_HEAD, **out[0])
    _write(res / 'h5_bands.csv', out)
    n = {st: len(g) for st, g in data.items()}
    return f'h5_bands: calibration groups {n}'


def bands(run, res):
    from hydroid.est import bands as B
    HS, Q = B.HORIZONS, B.Q
    out = []
    cases = []
    for split in ('bb_28', 'bb_27', 'bb_x28'):
        ref, own = _band_rows(run, split, split, 'ref'), _band_rows(run, split, split, 'own')
        if ref:
            cal, test = _split_half(ref)
            cases.append((f'{split} ref: first half -> second half', cal, test, ref))
        if ref and own:
            cal, _ = _split_half(own)
            _, test = _split_half(ref)
            cases.append((f'{split} own>ref: first half -> second half', cal, test, ref))
    for card, logs, a, b in (('bb_28', 'bb_27', '11-28', '11-27'), ('bb_27', 'bb_28', '11-27', '11-28')):
        own_same = _band_rows(run, card, card, 'own')
        ref_other = _band_rows(run, card, logs, 'ref')
        if own_same and ref_other:
            cases.append((f'card {card} own>ref: {a} held-out -> {b}', own_same, ref_other, ref_other))
    for name, lab in (('owner_boat', 'owner boat corpus'), ('epsilon', 'Epsilon corpus')):
        ref, own = _band_rows(run, name, name, 'ref'), _band_rows(run, name, name, 'own')
        if ref:
            cal, test = _split_half(ref)
            cases.append((f'{lab} ref: first half -> second half (session order)', cal, test, ref))
        if ref and own:
            cal, _ = _split_half(own)
            _, test = _split_half(ref)
            cases.append((f'{lab} own>ref: first half -> second half (session order)', cal, test, ref))
    for f in sorted((run / 'out' / 'bands').glob('rows_d2_*_on_test_ref.csv')):
        ds = f.name[len('rows_d2_'):-len('_on_test_ref.csv')]
        test_rows = _band_rows(run, f'd2_{ds}', 'test', 'ref')
        cal_rows = _band_rows(run, f'd2_{ds}', 'cal', 'ref')
        if test_rows:
            cal, test = _split_half(test_rows)
            cases.append((f'D2 {ds}: test first half -> second half', cal, test, test_rows))
        if test_rows and cal_rows:
            cases.append((f'D2 {ds}: train windows not used by the fit -> test', cal_rows, test_rows, test_rows))
    for label, cal, test, allrows in cases:
        sc = B.scale_from(cal, HS, Q, 'ratio')
        for h in HS:
            x = [r for r in allrows if r['horizon'] == h]
            t = [r for r in test if r['horizon'] == h]
            raw_all = np.mean([r['dist'] <= r['r_q'] for r in x]) if x else np.nan
            raw_test = _cov_ci(test, 1.0, h)
            cov = _cov_ci(test, sc.get(h, np.nan), h)
            out.append(dict(case=label, horizon=h, n=len(x), n_cal=sum(r['horizon'] == h for r in cal), n_test=len(t),
                            raw_coverage=raw_all, raw_coverage_test_half=raw_test.est,
                            conformal_scale=sc.get(h, np.nan), conformal_coverage_test_half=cov.est,
                            conformal_coverage_lo=cov.lo, conformal_coverage_hi=cov.hi,
                            median_r90_m=float(np.median([r['r_q'] for r in x])) if x else np.nan,
                            median_err_m=float(np.median([r['dist'] for r in x])) if x else np.nan,
                            n_bags=len({r['bag'] for r in t}), ci_method=cov.method))
    if not out:
        return 'bands: no rows'
    _write(res / 'band_coverage_all.csv', out)
    paper = [r for r in out if r['case'] == 'bb_28 ref: first half -> second half']
    keys = ['horizon', 'n', 'raw_coverage', 'raw_coverage_test_half', 'conformal_scale', 'conformal_coverage_test_half',
            'median_r90_m', 'median_err_m', 'conformal_coverage_lo', 'conformal_coverage_hi', 'n_cal', 'n_test']
    if paper:
        _write(res / 'band_coverage_bb_28.csv', paper, keys)
    return f'bands: {len(cases)} cases'


# ============================================================================================ owner corpora
def owner_boat(run, res):
    d = run / 'real' / 'boat'
    rows = []
    if (d / 'per_trial.csv').exists():
        rows += _read(d / 'per_trial.csv')
    for f in d.glob('pem_*/pem_per_trial_*.csv'):
        rows += [r for r in _read(f) if r['model'] in ('pem', 'ee_ol')]
    if not rows:
        return 'owner_boat: no rows'
    rows = [r for r in rows if r.get('anchor') == 'cmd']
    out, pr = [], []
    portions = ['all'] + sorted({r['portion'] for r in rows})
    for p in portions:
        R = rows if p == 'all' else [r for r in rows if r['portion'] == p]
        for h in sorted({_f(r['horizon']) for r in R}):
            for q in ('pos_err_m', 'yaw_err_rad'):
                for m in sorted({r['model'] for r in R}):
                    x = [r for r in R if r['model'] == m and _f(r['horizon']) == h]
                    v = [_f(r[q]) for r in x]
                    cl, bl = [r['session'] for r in x], [r['trial_id'] for r in x]
                    c1, c2 = ST.ci(v, np.mean, cl, bl, n_boot=NB), ST.ci(v, np.median, cl, bl, n_boot=NB)
                    out.append(dict(portion=p, horizon=h, metric=f'{q}@cmd', model=m, n_trials=c1.n_rows,
                                    n_sessions=c1.n_units, **_ci_cols(c1, 'mean'), **_ci_cols(c2, 'median'),
                                    ci_method=c1.method))
                get = {(r['session'], r['trial_id'], r['model']): _f(r[q]) for r in R if _f(r['horizon']) == h}
                units = sorted({(r['session'], r['trial_id']) for r in R})
                for a, b in (('pem', 'ee_ol'), ('pem', 'fit_cfg'), ('fit_cfg', 'zero'), ('pem', 'zero'),
                             ('fit', 'zero')):
                    va = [get.get((*u, a), np.nan) for u in units]
                    vb = [get.get((*u, b), np.nan) for u in units]
                    if np.isfinite(va).any() and np.isfinite(vb).any():
                        pr.append(dict(portion=p, horizon=h, metric=f'{q}@cmd',
                                       **_paired_row(f'{a} vs {b}', va, vb, clusters=[u[0] for u in units])))
    _write(res / 'owner_boat_ci.csv', out)
    _write(res / 'owner_boat_paired.csv', pr)
    return f'owner_boat: {len({(r["session"], r["trial_id"]) for r in rows})} held-out trials'


def epsilon(run, res):
    f = run / 'real' / 'epsilon' / 'per_window.csv'
    if not f.exists():
        return 'epsilon: no rows'
    rows = [r for r in _read(f) if r['portion'] != 'failure']
    per = {}                                                   # per-trial mean over anchors (bench aggregation)
    for r in rows:
        per.setdefault((r['session'], r['trial_id'], r['model'], _f(r['horizon'])), []).append(r)
    T = []
    for (s, t, m, h), rs in per.items():
        d = dict(session=s, trial_id=t, model=m, horizon=h)
        for q in ('pos_err_m', 'depth_err_m', 'yaw_err_rad'):
            v = np.array([_f(r.get(q)) for r in rs])
            d[q] = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
        T.append(d)
    out, pr = [], []
    for h in sorted({d['horizon'] for d in T}):
        for q in ('pos_err_m', 'depth_err_m', 'yaw_err_rad'):
            for m in sorted({d['model'] for d in T}):
                x = [d for d in T if d['model'] == m and d['horizon'] == h]
                c = ST.ci([d[q] for d in x], np.mean, [d['session'] for d in x], [d['trial_id'] for d in x],
                          n_boot=NB)
                out.append(dict(horizon=h, metric=q, model=m, n_trials=c.n_rows, n_sessions=c.n_units,
                                **_ci_cols(c, 'mean'), ci_method=c.method))
            get = {(d['session'], d['trial_id'], d['model']): d[q] for d in T if d['horizon'] == h}
            units = sorted({(d['session'], d['trial_id']) for d in T})
            for a, b in (('pem', 'ee'), ('pem', 'zero'), ('ee', 'zero'), ('pem', 'const_vel')):
                va = [get.get((*u, a), np.nan) for u in units]
                vb = [get.get((*u, b), np.nan) for u in units]
                if np.isfinite(va).any() and np.isfinite(vb).any():
                    pr.append(dict(horizon=h, metric=q, **_paired_row(f'{a} vs {b}', va, vb,
                                                                       clusters=[u[0] for u in units])))
    _write(res / 'epsilon_ci.csv', out)
    _write(res / 'epsilon_paired.csv', pr)
    return f'epsilon: {len({(d["session"], d["trial_id"]) for d in T})} held-out trials'


# ============================================================================================ D2
D2_BLOCK = 500          # starts per block (10 s at 50 Hz)
H2_MODELS = ('hydroid_pem', 'hydroid_ee', 'koopman_edmdc_rbf', 'fossen_vonbenzon_untuned', 'di_like_ls', 'hold_x0')
H2_COMPS = (('hydroid_pem', 'hydroid_ee', 'H2 metric'), ('hydroid_pem', 'koopman_edmdc_rbf', 'baseline'),
            ('hydroid_pem', 'fossen_vonbenzon_untuned', 'baseline'), ('hydroid_pem', 'di_like_ls', 'baseline'),
            ('hydroid_pem', 'hold_x0', 'reference (zero motion)'), ('hydroid_ee', 'koopman_edmdc_rbf', 'baseline'),
            ('hydroid_ee', 'hold_x0', 'reference (zero motion)'))
H2_HEAD = ('H2 real robots. Error = 3-D position displacement error (m) at the endpoint of an open-loop free run of '
           '1 / 3 / 10 s (50 / 150 / 500 steps at 50 Hz) from every test start; start mode = causal (x0causal: start '
           'velocities estimated from the previous 0.2 s of mocap pose only, no velocity truth, as a user would have). '
           'A diverged start = +inf; a model whose fit failed (or did not run) = +inf at every start of that fold. '
           'Per model: median over starts. Paired unit = 10 s block of starts (block median, inf if most diverged): '
           + ST.LR_RULE + '. D1: two-stage cluster bootstrap (held-out recordings, then blocks inside each), 10k '
           'resamples, seed 0. D2: one recording per dataset, so its intervals resample blocks of that recording '
           '("within-recording"); D2 also carries its home metric (Torroba et al. 2026: 12-state raw RMSE at H = 10 '
           'steps from the mocap state; a diverged start makes it inf). Headline: D1, 10 s, causal, PEM vs EE.')


def _disp(z, m, H, tag, n):
    """Per-start displacement (m) of model m at H steps from its npz 'pos' kind (squared 3-D error); a missing model
    = failed fit -> inf at every start; a diverged start (NaN) -> inf."""
    k = f'{m}|{H}|{tag}|pos'
    if k not in z:
        return np.full(n, np.inf)
    return ST.as_failure(np.sqrt(np.asarray(z[k], float)))


def _h2_rows(label, E, runs, blk, scope, horizon_s, start, claim=None):
    """Per-model median displacement and paired block log-ratios. E: model -> per-start displacement (aligned with
    runs / blk). scope 'two-stage' (D1) or 'within-recording' (D2)."""
    ab, pr = [], []
    two = scope == 'two-stage'
    for m, e in E.items():
        c = ST.ci_idx(len(e), lambda i, e=e: ST.rmedian(e[i]), clusters=runs if two else None, blocks=blk, n_boot=NB)
        ab.append(dict(dataset=label, model=m, horizon_s=horizon_s, start=start, metric='pos_disp_median_m',
                       n_starts=len(e), n_fail=int(np.isinf(e).sum()), n_units=c.n_units, ci_scope=scope,
                       **_ci_cols(c, 'value')))
    ub = list(dict.fromkeys(blk))
    bid = {b: i for i, b in enumerate(ub)}
    bi = np.array([bid[b] for b in blk])
    brun = [runs[np.flatnonzero(bi == i)[0]] for i in range(len(ub))]
    bm = {m: np.array([ST.rmedian(e[bi == i]) for i in range(len(ub))]) for m, e in E.items()}
    for a, b, role in H2_COMPS:
        if a not in bm or b not in bm:
            continue
        row = dict(dataset=label, horizon_s=horizon_s, start=start, quantity='block median displacement (m)',
                   role=role, ci_scope=scope,
                   **_lr_row(f'{a} vs {b}', bm[a], bm[b], clusters=brun if two else None, blocks=ub if two else None))
        if claim and a == 'hydroid_pem' and b == 'hydroid_ee' and horizon_s == 10.0 and start == 'x0causal':
            _headline(claim, 'h2_d1_paired.csv', row, 'D1, 10 s, causal start, block median displacement, median '
                      'log-ratio PEM/EE (two-stage bootstrap)')
        pr.append(row)
    return ab, pr


def _home_rmse(e, idx, nst):
    x = e[idx]
    return float('inf') if np.isnan(x).any() else float(np.sqrt(np.mean(x) / nst))


def d2(run, res):
    from bench import d2_protocol as D2P
    files = sorted((run / 'out' / 'd2').glob('*.csv'))
    npz = sorted((run / 'out' / 'd2').glob('*_errs.npz'))
    if not files and not npz:
        for f in ('h2_d2.csv', 'h2_d2_paired.csv', 'd2_ci.csv', 'd2_paired.csv'):
            _write(res / f, [])
        return 'd2: no datasets'
    rows = [r for f in files for r in _read(f)]
    _write(res / 'd2_baselines.csv', rows, ['dataset', 'model', 'horizon', 'metric', 'value'])
    out, pr, hab, hpr = [], [], [], []
    pool = {}       # chronological folds pooled: (dataset, H, start, other) -> per-block (pem, other) values
    hpool = {}      # (dataset, H) -> per model per-start displacement + block labels (H2 primary, chrono folds pooled)
    def _lab(stem):
        base, _, fk = stem.partition('_chrono')
        return f'{base}/chrono{fk}of5' if fk else f'{stem}/split8020'
    have = {_lab(f.name[:-len('_errs.npz')]) for f in npz}
    plan_d2, pnote = planned(run, 'd2', have)
    for f in npz:
        ds = f.name[:-len('_errs.npz')]
        base, _, fk = ds.partition('_chrono')
        label = f'{base}/chrono{fk}of5' if fk else f'{ds}/split8020'
        z = np.load(f)
        keys = list(z.keys())
        models = sorted({k.split('|')[0] for k in keys} | set(H2_MODELS))
        for H in sorted({int(k.split('|')[1]) for k in keys}):
            n = next((len(z[k]) for k in keys if k.split('|')[1] == str(H)), 0)
            if f'hydroid_pem|{H}|_x0causal|pos' in z or any(k.endswith('|pos') and k.split('|')[1] == str(H)
                                                            for k in keys):
                hs = round(H * D2P.DT, 6)
                E = {m: _disp(z, m, H, '_x0causal', n) for m in models}
                blk = np.array([f'{ds}#{j // D2_BLOCK}' for j in range(n)], dtype=object)
                a_, p_ = _h2_rows(label, E, np.array([ds] * n, dtype=object), blk, 'within-recording', hs, 'x0causal')
                hab += a_
                hpr += p_
                if fk:
                    P = hpool.setdefault((base, hs), dict(E={}, blk=[]))
                    for m, e in E.items():
                        P['E'].setdefault(m, []).append(e)
                    P['blk'].append(blk)
            for tag in ('', '_x0causal'):
                for kind, nst in (('raw', 12), ('unit', 12), ('pose', 6)):
                    blk = {}
                    for m in models:
                        k = f'{m}|{H}|{tag}|{kind}'
                        e = np.asarray(z[k], float) if k in z else np.full(n, np.nan)    # missing = failed fit
                        b = np.arange(len(e)) // D2_BLOCK
                        blk[m] = (e, b)
                        c = ST.ci_idx(len(e), lambda i, e=e: _home_rmse(e, i, nst), blocks=b, n_boot=NB)
                        row = dict(dataset=label, model=m, horizon=H, start=tag or 'mocap_x0',
                                   metric={'raw': 'rmse12_raw', 'unit': 'rmse12_unitnorm',
                                           'pose': 'rmse6_pose_raw'}[kind],
                                   n_starts=len(e), n_diverged=int(np.isnan(e).sum()), n_blocks=c.n_units,
                                   fit_failed=k not in z, ci_scope='within-recording', **_ci_cols(c, 'value'))
                        if H == 10 and tag == '' and kind == 'raw':
                            row['role'] = 'D2 home metric (their protocol: H = 10 steps, mocap start)'
                        out.append(row)
                    if kind != 'raw':
                        continue
                    for other in ('koopman_edmdc_rbf', 'hydroid_ee', 'hold_x0', 'di_like_ls'):
                        (ea, b), (eb, _) = blk['hydroid_pem'], blk[other]
                        nb = int(b.max()) + 1 if len(b) else 0
                        va = [_home_rmse(ea, b == i, nst) for i in range(nb)]
                        vb = [_home_rmse(eb, b == i, nst) for i in range(nb)]
                        pr.append(dict(dataset=label, horizon=H, start=tag or 'mocap_x0',
                                       quantity='rmse12_raw per 10 s block (diverged start = inf)',
                                       ci_scope='within-recording', **_paired_row(f'hydroid_pem vs {other}', va, vb)))
                        if fk:
                            pa, pb = pool.setdefault((base, H, tag or 'mocap_x0', other), ([], []))
                            pa += va
                            pb += vb
    for (base, H, st, other), (va, vb) in sorted(pool.items()):
        pr.append(dict(dataset=f'{base}/chrono5 pooled', horizon=H, start=st, ci_scope='within-recording',
                       quantity='rmse12_raw per 10 s block, all chronological test blocks',
                       **_paired_row(f'hydroid_pem vs {other}', va, vb)))
    for (base, hs), P in sorted(hpool.items()):
        E = {m: np.concatenate(v) for m, v in P['E'].items()}
        blk = np.concatenate(P['blk'])
        a_, p_ = _h2_rows(f'{base}/chrono5 pooled', E, np.array([base] * len(blk), dtype=object), blk,
                          'within-recording', hs, 'x0causal')
        hab += [dict(r, primary='D2 primary (5 chronological folds pooled)') for r in a_]
        hpr += [dict(r, primary='D2 primary (5 chronological folds pooled)') for r in p_]
    miss = [u for u in plan_d2 if u not in have]
    for u in miss:
        hab.append(dict(dataset=u, note='planned D2 fold without an errors file: every model failed (no data)'))
    if not hab:
        hab = [dict(note='no data: the D2 errors files carry no position (pos) kind; final_jobs.d2 must store it')]
    hab[0] = dict(rule=H2_HEAD, **hab[0])
    _write(res / 'h2_d2.csv', hab)
    _write(res / 'h2_d2_paired.csv', hpr)
    _write(res / 'd2_ci.csv', out)
    _write(res / 'd2_paired.csv', pr)
    return f'd2: {len(npz)} datasets ({pnote}; {len(miss)} planned missing)'


# ============================================================================================ quality labels
Q_NAMES = {'heading': 'heading_const', 'headvar': 'heading_var'}     # paper names of bench.quality kinds


def _seed_ratio(seeds, num, den):
    """Ratio of sums over seeds with a seed-bootstrap interval (num, den: per-seed arrays)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    c = ST.ci_idx(len(seeds), lambda i: num[i].sum() / den[i].sum() if den[i].sum() > 0 else np.nan, n_boot=NB)
    return c


H7_LABELS = ('trusted', 'degraded', 'suspect', 'invalid')
H7_TRUE = {          # injected condition -> the label the product's own spec (hydroid/quality.py) assigns it
    'reset': 'invalid', 'gap': 'invalid',
    'dropout': 'suspect', 'cut': 'suspect', 'wall': 'suspect', 'headvar': 'suspect',
    'near_wall': 'degraded', 'sag': 'degraded', 'low_volt': 'degraded', 'gust': 'degraded', 'jet': 'degraded',
    'heading': 'degraded'}
H7_HEAD = ('H7 quality labels. Per window the true label = the most severe label the product spec (hydroid/quality.py '
           'header) assigns to an injected condition present: invalid {reset, gap}; suspect {dropout, cut, wall '
           'contact, varying heading}; degraded {near wall, battery sag / low voltage, gust, jet, constant heading '
           'offset}; trusted = none. Per label: precision = P(true = L | labelled L), recall = P(labelled L | true = '
           'L); 95 % bootstrap over sessions'' seeds (10k, seed 0). Primary frame: pool frame when the run carries it '
           '(sessions_pool), else the odometry frame (stated per row). Trivial floor: every window labelled trusted. '
           'A failed session = every window of it unlabelled (counts against recall; counted in n_failed_sessions). '
           'Headline: primary frame, hydroid, label trusted, precision (vs the floor\'s = the clean base rate); every '
           'label is its own row, nothing pooled.')


def h7_true(truth):
    order = {lab: i for i, lab in enumerate(H7_LABELS)}
    labs = [H7_TRUE[c] for c in truth if c in H7_TRUE]
    return max(labs, key=order.get) if labs else 'trusted'


def h7_rows(sessions, frame, primary, plan_seeds=None):
    """Per-label precision / recall rows for one frame, method 'hydroid' and the floor 'all trusted'."""
    ok = [x for x in sessions if not x.get('error')]
    bad = [x for x in sessions if x.get('error')]
    W = [(str(x['seed']), r['label'], h7_true(r.get('truth', []))) for x in ok for r in x['rows']]
    out = []
    for method in ('hydroid', 'floor: all trusted'):
        for lab in H7_LABELS:
            seeds = [w[0] for w in W]
            pred = np.array([(w[1] if method == 'hydroid' else 'trusted') == lab for w in W], float)
            true = np.array([w[2] == lab for w in W], float)
            P = ST.ratio_ci(pred * true, pred, clusters=seeds, n_boot=NB) if len(W) else ST.CI(*[np.nan] * 3, 0, 0, '-')
            R = ST.ratio_ci(pred * true, true, clusters=seeds, n_boot=NB) if len(W) else ST.CI(*[np.nan] * 3, 0, 0, '-')
            out.append(dict(frame=frame, primary=primary, method=method, label=lab, n_windows=len(W),
                            n_true=int(true.sum()), n_pred=int(pred.sum()), tp=int((pred * true).sum()),
                            **_ci_cols(P, 'precision'), **_ci_cols(R, 'recall'), n_seeds=len(set(seeds)),
                            n_failed_sessions=len(bad)))
    return out


def quality(run, res):
    """bench.quality on the run's world seeds: label precision / false flags / recall per fault type (odometry frame
    and the pool-frame pose variant), the drifting-heading recall, and the label-weighted vs unweighted 10 s free-run
    error. One row per metric (metric, value, value_lo, value_hi, frame); intervals: bootstrap over seeds."""
    from bench import quality as Q
    out, pr = [], []

    def row(metric, c, frame='odom', n=None, **kw):
        out.append(dict(metric=metric, frame=frame, value=c.est, value_lo=c.lo, value_hi=c.hi, n=n,
                        n_seeds=c.n_units, method='seed bootstrap', **kw))
    labs = sorted(glob.glob(str(run / 'out' / 'quality' / 'labels_*' / 'labels.json')))
    sess = {'odom': [], 'pool': []}
    for f in labs:
        d = json.loads(Path(f).read_text())
        sess['odom'] += d['sessions']
        sess['pool'] += d.get('sessions_pool', [])
    prim = 'pool' if sess['pool'] else 'odom'
    h7 = []
    for frame in ('pool', 'odom'):
        if sess[frame]:
            h7 += h7_rows(sess[frame], frame, 'primary' if frame == prim else 'secondary')
    for r in h7:
        if r['primary'] == 'primary' and r['method'] == 'hydroid' and r['label'] == 'trusted':
            r.update(value=r['precision'], value_lo=r['precision_lo'], value_hi=r['precision_hi'])
            _headline('H7', 'h7_labels.csv', r, f'{prim} frame, label trusted, precision (hydroid)')
    qplan, _ = planned(run, 'quality', [])
    seen = {str(x['seed']) for x in sess['odom'] + sess['pool']}
    miss = [u.split('|', 1)[1] for u in qplan if u.startswith('labels|') and u.split('|', 1)[1] not in seen]
    for r in h7:
        r['planned_label_seeds_missing'] = ' '.join(miss)        # INCOMPLETE when non-empty (job failed twice)
    if h7:
        h7[0] = dict(rule=H7_HEAD, **h7[0])
    _write(res / 'h7_labels.csv', h7)
    n_err = 0
    for frame, ss in sess.items():
        ok = [x for x in ss if not x.get('error')]
        n_err += len(ss) - len(ok)
        if not ok:
            continue
        seeds = sorted({x['seed'] for x in ok})
        per = [Q.aggregate([x for x in ok if x['seed'] == sd]) for sd in seeds]
        nf = [a['n_flag'] for a in per]
        row('precision_flag', _seed_ratio(seeds, [a['precision_flag'] * a['n_flag'] for a in per], nf), frame, sum(nf))
        ns = [a['n_suspect'] for a in per]
        row('precision_suspect', _seed_ratio(seeds, [a['precision_suspect'] * a['n_suspect'] for a in per], ns), frame,
            sum(ns))
        cw = [a['clean_windows'] for a in per]
        row('false_flag_rate', _seed_ratio(seeds, [a['false_flag_rate'] * a['clean_windows'] for a in per], cw), frame,
            sum(cw))
        for k in per[0]['recall']:
            n = [a['recall'][k]['n'] for a in per]
            if sum(n) == 0:
                continue
            nm = Q_NAMES.get(k, k)
            row(f'recall_{nm}', _seed_ratio(seeds, [a['recall'][k]['flagged'] * a['recall'][k]['n'] for a in per], n),
                frame, sum(n))
            row(f'recall_suspect_{nm}',
                _seed_ratio(seeds, [a['recall'][k]['suspect'] * a['recall'][k]['n'] for a in per], n), frame, sum(n))
        if frame == 'odom':
            out.append(dict(metric='sessions', frame=frame, value=len(ok), n_seeds=len(seeds), method='count'))
            out.append(dict(metric='seeds', frame=frame, value=f'{seeds[0]}-{seeds[-1]}', n_seeds=len(seeds),
                            method='range'))
    hd = sorted(glob.glob(str(run / 'out' / 'quality' / 'hdrift_*' / 'hdrift.json')))
    rows = [dict(r, seed=x['seed']) for f in hd for x in json.loads(Path(f).read_text())['sessions']
            for r in x.get('rows', []) if np.isfinite(_f(r.get('d_deg')))]
    if rows:
        big = [r for r in rows if abs(r['d_deg']) > 20.0]
        small = [r for r in rows if abs(r['d_deg']) < 10.0]
        for nm, sub, val in (('recall_heading_drift', big, lambda r: r['label'] != 'trusted'),
                             ('recall_suspect_heading_drift', big, lambda r: r['label'] in ('suspect', 'invalid')),
                             ('heading_drift_flag_rate_big', big, lambda r: r['sev'] >= 1),
                             ('heading_drift_flag_rate_small', small, lambda r: r['sev'] >= 1)):
            if sub:
                c = ST.ci([float(val(r)) for r in sub], np.mean, clusters=[r['seed'] for r in sub], n_boot=NB)
                row(nm, c, 'odom', len(sub))
    fits = [x for f in sorted(glob.glob(str(run / 'out' / 'quality' / 'fit_*' / 'fit_final.json')))
            for x in json.loads(Path(f).read_text())]
    if fits:
        seeds = [x['seed'] for x in fits]
        for m in sorted({m for x in fits for m in x['score']}):
            fam, _, w = m.partition('_')
            tag = {'w': 'weighted', 'u': 'unweighted'}.get(w, '')
            for q in ('pos', 'yaw'):
                v = [_f(x['score'].get(m, {}).get(q)) for x in fits]
                c = ST.ci(v, np.mean, clusters=seeds, n_boot=NB)
                row(f'{fam}_{q}_10' + (f'_{tag}' if tag else ''), c, '-', len(v))
        for fam in ('pem', 'ee'):
            for q in ('pos', 'yaw'):
                a = [_f(x['score'].get(f'{fam}_w', {}).get(q)) for x in fits]
                b = [_f(x['score'].get(f'{fam}_u', {}).get(q)) for x in fits]
                pr.append(dict(quantity=f'10 s {q} error per train seed (mean over the clean test windows)',
                               **_paired_row(f'{fam}_weighted vs {fam}_unweighted', a, b)))
    if not out:
        return 'quality: no rows'
    keys = ['metric', 'value', 'value_lo', 'value_hi', 'frame', 'n', 'n_seeds', 'method']
    _write(res / 'quality.csv', out, keys)
    _write(res / 'quality_ci.csv', out, keys)
    _write(res / 'quality_paired.csv', pr)
    return f'quality: {len(out)} rows ({n_err} failed sessions), {len(fits)} fit seeds'


# ============================================================================================ OSL
def osl(run, res):
    """bench/osl_protocol.py layout (split, model, metric, axis, value) + value_lo/value_hi: pooled skill per axis
    (1 - RMSE/RMSE(zero) over the held-out samples), mean per-run skill, pooled RMSE, 10 s drift; intervals:
    bootstrap over held-out runs (whole runs; 14 runs, 2 dates)."""
    from bench import osl_protocol as OP
    f = run / 'out' / 'osl' / 'per_run.csv'
    if not f.exists():
        return 'osl: no rows'
    info = json.loads((run / 'out' / 'osl' / 'info.json').read_text())
    split = info.get('split')
    per = _read(f)
    dr = _read(run / 'out' / 'osl' / 'drift.csv')
    runs = sorted({r['run'] for r in per})
    models = list(dict.fromkeys(r['model'] for r in per))
    out, pr = [], []

    def add(model, metric, axis, c=None, value=None, **kw):
        r = dict(split=split, model=model, metric=metric, axis=axis)
        if c is not None:
            r.update(value=c.est, value_lo=c.lo, value_hi=c.hi, n_runs=c.n_units,
                     method='run bootstrap' if c.method == 'iid' else 'run-cluster bootstrap')
        else:
            r.update(value=value)
        r.update(kw)
        out.append(r)
    add('-', 'n_runs_train', '-', value=info.get('n_train'))
    add('-', 'n_runs_test', '-', value=info.get('n_test'))
    arr = {}
    for m in models:
        for ax in OP.AXES:
            rr = {r['run']: r for r in per if r['model'] == m and r['axis'] == ax}
            se = np.array([_f(rr[k]['se']) for k in runs])
            ss = np.array([_f(rr[k]['ss']) for k in runs])
            n = np.array([_f(rr[k]['n']) for k in runs])
            arr[(m, ax)] = (se, ss, n)
            pooled = ST.ci_idx(len(runs), lambda i: 1 - np.sqrt(se[i].sum() / n[i].sum()) / np.sqrt(ss[i].sum() / n[i].sum()),
                               n_boot=NB)
            add(m, 'skill_pooled', ax, pooled)
            sk = 1 - np.sqrt(se / n) / np.sqrt(ss / n)
            add(m, 'skill_mean_per_run', ax, ST.ci(sk, np.mean, n_boot=NB))
            add(m, 'rmse_pooled', ax, ST.ci_idx(len(runs), lambda i: np.sqrt(se[i].sum() / n[i].sum()), n_boot=NB))
            nbad = sum(int(_f(rr[k]['n_nonfinite'])) for k in runs)
            if nbad:
                add(m, 'n_nonfinite_samples', ax, value=nbad)
        d = [r for r in dr if r['model'] == m]
        v = np.array([_f(r['drift10s_m']) for r in d])
        cl = [r['run'] for r in d]
        fin = np.isfinite(v)
        add(m, 'drift10s_mean_m', '-', ST.ci(v, np.mean, clusters=cl, n_boot=NB))
        add(m, 'drift10s_median_m', '-', ST.ci(v, np.median, clusters=cl, n_boot=NB))
        add(m, 'drift10s_n_windows', '-', value=int(fin.sum()))
        if (~fin).any():
            add(m, 'drift10s_n_diverged', '-', value=int((~fin).sum()))
    for name, vals in OP.PUBLISHED.items():
        for j, ax in enumerate(OP.AXES):
            add(name + '_published', 'skill', ax, value=vals[j])
        add(name + '_published', 'drift10s_m', '-', value=OP.PUBLISHED_DRIFT[name])
    for a, b in (('hydroid_pem', 'hydroid_ee'), ('hydroid_pem', 'linear_axis_ee'), ('hydroid_ee', 'linear_axis_ee'),
                 ('hydroid_pem', 'constant_velocity'), ('hydroid_ee', 'constant_velocity')):
        if a not in models or b not in models:
            continue
        for ax in OP.AXES:
            sa = 1 - np.sqrt(arr[(a, ax)][0] / arr[(a, ax)][2]) / np.sqrt(arr[(a, ax)][1] / arr[(a, ax)][2])
            sb = 1 - np.sqrt(arr[(b, ax)][0] / arr[(b, ax)][2]) / np.sqrt(arr[(b, ax)][1] / arr[(b, ax)][2])
            pr.append(dict(split=split, quantity=f'skill per held-out run, axis {ax} (higher is better: wins_b = a '
                           'better)', **_paired_row(f'{a} vs {b}', -sa, -sb)))
        da = {(r['run'], r['window']): _f(r['drift10s_m']) for r in dr if r['model'] == a}
        db = {(r['run'], r['window']): _f(r['drift10s_m']) for r in dr if r['model'] == b}
        ks = sorted(set(da) & set(db))
        va = [da[k] if np.isfinite(da[k]) else np.inf for k in ks]
        vb = [db[k] if np.isfinite(db[k]) else np.inf for k in ks]
        pr.append(dict(split=split, quantity='10 s drift per window (m; diverged = inf)',
                       **_paired_row(f'{a} vs {b}', va, vb, clusters=[k[0] for k in ks])))
    status = 'development/calibration data (OSL: >= 6 variants scored before the tag); never called held-out'
    for r in out:
        r['status'] = status
    for r in pr:
        r['status'] = status
    keys = ['split', 'model', 'metric', 'axis', 'value', 'value_lo', 'value_hi', 'n_runs', 'method', 'status']
    _write(res / 'osl.csv', out, keys)
    _write(res / 'osl_ci.csv', out, keys)
    _write(res / 'osl_paired.csv', pr)
    return f'osl: {len(runs)} held-out runs ({split}), {len(models)} models'


# ============================================================================================ D1 (external)
def d1(run, res):
    """DFKI D1, 2-fold cross-fitting by run (bench/d1_external.py). H2 primary tables h2_d1.csv / h2_d1_paired.csv
    (H2_HEAD: causal start, displacement at 1/3/10 s, two-stage bootstrap over recordings then 10 s blocks; a failed
    fit or a model missing from a fold = inf at every start of that fold; diverged start = inf). Legacy D2-layout
    RMSE tables (d1_ci / d1_paired) with diverged starts as inf (never averaged away)."""
    from bench import d2_protocol as D2P
    files = sorted((run / 'out' / 'd1').glob('fit*.csv'))
    zf = sorted((run / 'out' / 'd1').glob('fit*_errs.npz'))
    plan, pnote = planned(run, 'd1', [])          # held-out run names (bench/final.py planned_units)
    if not files or not zf:
        for f in ('h2_d1.csv', 'h2_d1_paired.csv', 'd1_ci.csv', 'd1_paired.csv'):  # noqa: B007
            _write(res / f, [])
        return f'd1: no rows ({pnote})'
    rows = [r for f in files for r in _read(f)]
    _write(res / 'd1_baselines.csv', rows, ['dataset', 'model', 'horizon', 'metric', 'value', 'fold_fit'])
    zs = [np.load(f, allow_pickle=False) for f in zf]
    folds_have = [f.name[3:-len('_errs.npz')] for f in zf]
    seen_runs = {str(x) for z in zs for k in z.keys() if k.startswith('run|') for x in np.unique(z[k])}
    folds_missing = [x for x in ('A', 'B') if x not in folds_have]
    runs_missing = [u for u in plan if not u.startswith('fold') and u not in seen_runs] if plan else []
    folds_missing += [u[4:] for u in plan if u.startswith('fold') and u[4:] not in folds_have]
    folds_missing = sorted(set(folds_missing))
    allk = set().union(*[set(z.keys()) for z in zs])
    models = sorted({k.split('|')[0] for k in allk if not k.startswith('run|')} | set(H2_MODELS))
    Hs = sorted({int(k.split('|')[1]) for k in allk if k.startswith('run|')})
    ds = 'D1/cv2fold_by_run'
    out, pr, hab, hpr = [], [], [], []
    for H in Hs:
        parts = [(z, z[f'run|{H}']) for z in zs if f'run|{H}' in z]
        runs = np.concatenate([r for _, r in parts]).astype(object)
        blk = np.empty(len(runs), dtype=object)
        for r in dict.fromkeys(runs):
            idx = np.flatnonzero(runs == r)
            blk[idx] = [f'{r}#{j // D2_BLOCK}' for j in range(len(idx))]
        hs = round(H * D2P.DT, 6)
        if any(k.endswith('|pos') for k in allk):
            E = {m: np.concatenate([_disp(z, m, H, '_x0causal', len(r)) for z, r in parts]) for m in models}
            a_, p_ = _h2_rows(ds, E, runs, blk, 'two-stage', hs, 'x0causal', claim='H2')
            Em = {m: np.concatenate([_disp(z, m, H, '', len(r)) for z, r in parts]) for m in models}
            am, pm = _h2_rows(ds, Em, runs, blk, 'two-stage', hs, 'mocap_x0 (context: uses mocap velocity)')
            hab += a_ + am
            hpr += p_ + pm
        for tag in ('', '_x0causal'):
            for kind, nst in (('raw', 12), ('unit', 12), ('pose', 6)):
                per = {}
                for m in models:
                    k = f'{m}|{H}|{tag}|{kind}'
                    e = np.concatenate([np.asarray(z[k], float) if k in z else np.full(len(r), np.nan)
                                        for z, r in parts])
                    per[m] = e
                    c = ST.ci_idx(len(e), lambda i, e=e: _home_rmse(e, i, nst), clusters=runs, blocks=blk, n_boot=NB)
                    out.append(dict(dataset=ds, model=m, horizon=H, horizon_s=hs, start=tag or 'mocap_x0',
                                    metric={'raw': 'rmse12_raw', 'unit': 'rmse12_unitnorm', 'pose': 'rmse6_pose_raw'}[kind],
                                    n_starts=len(e), n_diverged_or_failed=int(np.isnan(e).sum()),
                                    n_blocks=len(set(blk)), n_runs=len(set(runs)), **_ci_cols(c, 'value')))
                if kind != 'raw':
                    continue
                ub = list(dict.fromkeys(blk))
                bid = {b: i for i, b in enumerate(ub)}
                bi = np.array([bid[b] for b in blk])
                brun = [b.rsplit('#', 1)[0] for b in ub]
                for a, b in (('hydroid_pem', 'koopman_edmdc_rbf'), ('hydroid_pem', 'hydroid_ee'),
                             ('hydroid_pem', 'hold_x0'), ('hydroid_pem', 'di_like_ls'),
                             ('hydroid_pem', 'fossen_vonbenzon_untuned'), ('hydroid_ee', 'koopman_edmdc_rbf'),
                             ('hydroid_ee', 'hold_x0')):
                    va = [_home_rmse(per[a], bi == i, nst) for i in range(len(ub))]
                    vb = [_home_rmse(per[b], bi == i, nst) for i in range(len(ub))]
                    pr.append(dict(dataset=ds, horizon=H, horizon_s=hs, start=tag or 'mocap_x0',
                                   quantity='rmse12_raw per 10 s block (diverged / failed = inf)',
                                   **_paired_row(f'{a} vs {b}', va, vb, clusters=brun)))
    fails = [r for r in rows if r.get('metric') == 'fit_failed']
    if not hab:
        hab = [dict(note='no data: the D1 errors files carry no position (pos) kind; d1_external.job must store it')]
    for r in hab + hpr:
        r['folds_missing'] = ' '.join(folds_missing)
        r['planned_runs_missing'] = ' '.join(runs_missing)          # INCOMPLETE when non-empty
        r['fits_failed'] = ' '.join(f"{x['model']}@{x.get('fold_fit')}" for x in fails)
    hab[0] = dict(rule=H2_HEAD, **hab[0])
    _write(res / 'h2_d1.csv', hab)
    _write(res / 'h2_d1_paired.csv', hpr)
    _write(res / 'd1_ci.csv', out)
    _write(res / 'd1_paired.csv', pr)
    return (f'd1: {len(zf)} folds ({pnote}; folds missing {folds_missing or "none"}, planned runs missing '
            f'{runs_missing or "none"}), {len(models)} models, failed fits '
            f'{len(fails)}')


# ============================================================================================ all
def summary_md(res, notes):
    L = ['# Final runs: summary (bench/final.py)', '', 'Intervals: 95 % percentile bootstrap (bench/stats.py), '
         f'{NB} resamples, fixed seed 0; units as in bench/final_tables.py. Failures are scored as the worst value '
         '(+inf), never dropped; counts per arm are in the tables.', '', '## Notes', *[f'- {n}' for n in notes], '']
    hf = res / 'HEADLINES.csv'
    if hf.exists():
        L += ['## HEADLINE cells (one per claim, fixed in bench/final_tables.py)', '',
              '| claim | what | comparison | n | fail a/b | wins/losses/ties | estimate [95 % CI] |', '|---|---|---|---|---|---|---|']
        for h in _read(hf):
            est = h.get('med_lr') or h.get('value') or ''
            lo = h.get('med_lr_lo') or h.get('value_lo') or ''
            hi = h.get('med_lr_hi') or h.get('value_hi') or ''
            L.append(f"| {h['claim']} | {h['what']} | {h.get('comparison', '')} | {h.get('n', '')} | "
                     f"{h.get('n_fail_a', '')}/{h.get('n_fail_b', '')} | {h.get('wins', '')}/{h.get('losses', '')}/"
                     f"{h.get('ties', '')} | {_fmtv(est)} [{_fmtv(lo)}, {_fmtv(hi)}] |")
        L.append('')

    def tab(name, cols, filt=lambda r: True, title=None):
        f = res / name
        if not f.exists() or not f.read_text().strip():
            return
        rr = [r for r in _read(f) if filt(r)]
        if not rr:
            return
        L.extend([f'## {title or name}', '', '| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)])
        for r in rr[:60]:
            L.append('| ' + ' | '.join(_fmtv(r.get(c, '')) for c in cols) + ' |')
        L.append('')
    tab('detection_ci.csv', ['method', 'type', 'precision', 'precision_lo', 'precision_hi', 'recall', 'recall_lo',
                             'recall_hi', 'n_runs'], lambda r: r['type'] in ('any', 'false_alarm_rate'))
    tab('h1_strong.csv', ['steering', 'group', 'horizon', 'comparison', 'n', 'n_fail_a', 'n_fail_b', 'wins', 'losses',
                          'ties', 'med_lr', 'med_lr_lo', 'med_lr_hi', 'mean_lr', 'headline'],
        lambda r: r.get('group') == 'ALL' and r.get('role') == 'H1 metric', 'H1 (strong truth): ' + H1_HEAD)
    tab('h2_d1_paired.csv', ['horizon_s', 'start', 'comparison', 'n', 'n_fail_a', 'n_fail_b', 'wins', 'losses',
                             'med_lr', 'med_lr_lo', 'med_lr_hi', 'ci_scope', 'headline'],
        lambda r: r.get('start') == 'x0causal', 'H2 D1: ' + H2_HEAD)
    tab('h2_d2_paired.csv', ['dataset', 'horizon_s', 'comparison', 'n', 'n_fail_a', 'n_fail_b', 'wins', 'losses',
                             'med_lr', 'med_lr_lo', 'med_lr_hi', 'ci_scope'],
        lambda r: 'pooled' in r.get('dataset', '') and r.get('role') == 'H2 metric', 'H2 D2 (within-recording)')
    tab('h4_ttr.csv', ['scenario', 'method', 'n_units', 'n_reachable', 'ttr_reach_median_s', 'ttr_reach_median_s_lo',
                       'ttr_reach_median_s_hi', 'success_k', 'success_n', 'false_ready_k', 'false_ready_n',
                       'false_ready_cp_lo', 'false_ready_cp_hi', 'n_error'], lambda r: r['scenario'] == 'ALL',
        'H4: ' + H4_HEAD)
    tab('h7_labels.csv', ['frame', 'primary', 'method', 'label', 'n_true', 'n_pred', 'precision', 'precision_lo',
                          'precision_hi', 'recall', 'recall_lo', 'recall_hi'], title='H7: ' + H7_HEAD)
    tab('generality_paired.csv', ['group', 'comparison', 'n', 'wins_a', 'wins_b', 'med_diff', 'med_diff_lo',
                                  'med_diff_hi'], lambda r: r['group'] == 'ALL')
    tab('pem_world_paired.csv', ['horizon', 'quantity', 'comparison', 'n', 'wins_a', 'wins_b', 'med_diff',
                                 'med_diff_lo', 'med_diff_hi'], lambda r: float(r['horizon']) == 10.0)
    tab('m1_paired.csv', ['scenario', 'quantity', 'comparison', 'n', 'wins_a', 'wins_b', 'med_diff', 'med_diff_lo',
                          'med_diff_hi'])
    tab('ttr_ci.csv', ['scenario', 'method', 'n', 'n_ready', 'ttr_s_mean', 'ttr_s_mean_lo', 'ttr_s_mean_hi',
                       'success_rate', 'success_rate_lo', 'success_rate_hi', 'n_correct_stop',
                       'n_never_ready_feasible'], lambda r: r['scenario'] == 'ALL')
    for s in ('bb_28', 'bb_27', 'bb_x28'):
        tab(f'{s}_heldout.csv', ['regime', 'model', 'n', 'pos_med_m', 'pos_med_lo', 'pos_med_hi', 'yaw_med_rad',
                                 'n_bags', 'n_blocks'], lambda r: float(r['horizon']) == 10.0)
        tab(f'{s}_paired.csv', ['regime', 'quantity', 'comparison', 'n', 'wins_a', 'wins_b', 'med_diff',
                                'med_diff_lo', 'med_diff_hi'],
            lambda r: float(r['horizon']) == 10.0 and r['comparison'] == 'pem vs ee')
    tab('band_coverage_all.csv', ['case', 'horizon', 'n_test', 'raw_coverage_test_half', 'conformal_scale',
                                  'conformal_coverage_test_half', 'conformal_coverage_lo', 'conformal_coverage_hi'])
    tab('owner_boat_paired.csv', ['portion', 'horizon', 'metric', 'comparison', 'n', 'wins_a', 'wins_b', 'med_diff',
                                  'med_diff_lo', 'med_diff_hi'],
        lambda r: r['portion'] == 'all' and float(r['horizon']) == 10.0)
    tab('epsilon_paired.csv', ['horizon', 'metric', 'comparison', 'n', 'wins_a', 'wins_b', 'med_diff', 'med_diff_lo',
                               'med_diff_hi'], lambda r: float(r['horizon']) == 10.0)
    tab('d2_ci.csv', ['dataset', 'model', 'horizon', 'start', 'value', 'value_lo', 'value_hi', 'n_blocks'],
        lambda r: r['metric'] == 'rmse12_raw' and r['horizon'] in ('10', '100') and r['start'] == '_x0causal')
    (res / 'SUMMARY.md').write_text('\n'.join(L) + '\n')


def _fmtv(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(x):
        return '--' if np.isnan(x) else str(x)
    return f'{x:.0f}' if x == int(x) and abs(x) >= 1 else f'{x:.3f}'


PLANNED_TABLES = ('h1_strong.csv', 'h1_abs_strong.csv', 'h1_indep.csv', 'h1_abs_indep.csv', 'h1_fossen.csv',
                  'h1_abs_fossen.csv', 'h2_d1.csv', 'h2_d1_paired.csv', 'h2_d2.csv', 'h2_d2_paired.csv',
                  'detection_ci.csv', 'h3_matched.csv', 'h4_ttr.csv', 'h4_paired.csv', 'h5_bands.csv', 'g1_prior_paired.csv',
                  'g2_select_paired.csv', 'pem_world_paired.csv', 'h7_labels.csv')
CLAIMS = ('H1', 'H2', 'H3', 'H6 (G2 select)', 'H6 (G1 prior)', 'H5', 'H4', 'H7')


def _ci_pair(x):
    try:
        lo, hi = json.loads(x)
        return lo, hi
    except Exception:                                                      # noqa: BLE001
        return None, None


def h3(run, res):
    """H3 tables live in the H3 worker's module bench/final_tables_h3.py (h3_tables(run_dir, res_dir, n_boot, seed);
    its primary cell: pulses/imu vs motordetect_tuned, "any", matched false-alarm rate). Its markdown goes to h3.md;
    the HEADLINE row is taken from its h3_matched.csv primary row when present."""
    try:
        from bench import final_tables_h3 as H3
    except ImportError:
        return 'h3: bench.final_tables_h3 not present (legacy detection tables only)'
    tables, paths = H3.h3_tables(run, res, n_boot=NB, seed=0)
    if not (res / 'h3.md').exists():
        (res / 'h3.md').write_text('\n\n'.join(tables) + '\n')
    f = res / 'h3_matched.csv'
    if f.exists():
        for r in _read(f):
            if r.get('method') == H3.PRIMARY and r.get('baseline') == 'motordetect_tuned' and r.get('kind') == 'any':
                HEADLINES.append(dict(claim='H3', file='h3_matched.csv', what='pulses/imu vs motordetect_tuned, any '
                                      'fault, detection difference at the baseline\'s false-alarm rate',
                                      comparison=f"{r.get('method')} vs {r.get('baseline')}", n=r.get('n_pos'),
                                      value=r.get('diff'), value_lo=_ci_pair(r.get('diff_ci'))[0],
                                      value_hi=_ci_pair(r.get('diff_ci'))[1]))
                break
    return f'h3: {len(tables)} tables, {len(paths)} files'


def all_tables(run, res, n_boot=NB):
    global NB
    NB = n_boot
    run, res = Path(run), Path(res)
    HEADLINES.clear()
    notes = []
    jobs = [('detection', detection), ('h3', h3), ('generality', generality), ('pem_world', pem_world), ('m1', m1),
            ('ttr', ttr), ('bb_28', lambda r, s: bags_split(r, s, 'bb_28')),
            ('bb_27', lambda r, s: bags_split(r, s, 'bb_27')), ('bb_x28', lambda r, s: bags_split(r, s, 'bb_x28')),
            ('bands', bands), ('owner_boat', owner_boat), ('epsilon', epsilon), ('d2', d2), ('quality', quality),
            ('osl', osl), ('d1', d1), ('h5_bands', h5_bands), ('g1_prior', g1_prior), ('g2_select', g2_select),
            ('repro', repro)]
    for name, fn in jobs:
        try:
            notes.append(fn(run, res))
        except Exception as e:                                             # noqa: BLE001
            notes.append(f'{name}: TABLE ERROR {type(e).__name__}: {e} | {traceback.format_exc()[-600:]}')
        print(notes[-1], flush=True)
    for t in PLANNED_TABLES:                    # every planned table exists: "no data" rather than missing
        if not (res / t).exists():
            _write(res / t, [])
    got = {h['claim'] for h in HEADLINES}
    hl = list(HEADLINES) + [dict(claim=c, what='no data (headline cell not produced)') for c in CLAIMS if c not in got]
    hl.sort(key=lambda h: CLAIMS.index(h['claim']) if h['claim'] in CLAIMS else len(CLAIMS))
    _write(res / 'HEADLINES.csv', hl)
    summary_md(res, notes)
    return notes
