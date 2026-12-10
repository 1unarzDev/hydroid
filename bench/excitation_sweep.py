"""Excitation gate sweep (dev seeds only): per-axis excitation measures of the EE and PEM fits, and the held-out
10 s error of the same fit with an axis's parameters replaced by the prior (EE / PEM) or by the EE fit (PEM).

Per adversary FIT scenario (bench.adversary: the same sessions, dev seeds 10k+1 / 10k+7):
  1. ``hydroid.api.identify`` with ``excitation=False`` (the fit before any gate);
  2. per axis (surge, sway, yaw; heave, roll, pitch when the fit has them) and per model (EE, PEM):
       info  data information on the axis's mass / linear / quadratic damping, in prior units: I_data[p,p] * sd_p^2
             (EE: hydroid.est.fit.information; PEM: diag(cov^-1) - 1/sd^2, its Gauss-Newton + prior covariance);
             'info' = max over the three, 'info_m' = the mass alone;
       vel   p90 |velocity| on the axis over the valid samples / the nominal top speed (description: max wrench and
             nominal damping), 'acc' = sd of the acceleration / (max wrench / nominal mass);
  3. scores on the TEST session (bench.generality.score, 1/3/10 s): product, ee, nominal, and for every subset U of
     the axes 'ee_pr:U' (EE with U at its prior), 'pem_pr:U', 'pem_ee:U' (PEM with U from the EE fit).
The sweep (``report``) picks the rule and threshold from these records.

    .venv/bin/python -m bench.excitation_sweep one asv_lazy --out DIR
    .venv/bin/python -m bench.excitation_sweep many --jobs 16 --out DIR
    .venv/bin/python -m bench.excitation_sweep report --out DIR
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AXES = ('surge', 'sway', 'yaw', 'heave', 'roll', 'pitch')


def _subsets(axes):
    for k in range(1, len(axes) + 1):
        for c in itertools.combinations(axes, k):
            yield c


def run_one(name, out):
    from bench import adversary as AD, epsilon_scoring as S, generality as G
    from hydroid import api
    from hydroid.est import dataset as D, excitation as EX, select as SEL
    from hydroid.model import six as SX
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if name.startswith('gen'):                     # a generality dev configuration (seeds 0-99 only)
        seed = int(name[3:])
        assert 0 <= seed < 100, 'generality dev seeds only'
        cfg = G.Config(seed, version=2)
        rec = dict(name=name, what=cfg.summary)
        flog, _, _ = G.session(cfg, G.FIT_S, cfg.fit_seed, 'holds')
        tlog, ttr, _ = G.session(cfg, G.TEST_S, cfg.test_seed, 'pilot')
    else:
        sc = AD.scenarios()[name]
        rec = dict(name=name, what=sc.what)
        vs, fam, lay = sc.veh
        pool = sc.pool
        if pool is None:
            from world import generate as GN
            pool = G.pool_for(GN.profile(vs, fam, lay, version=2)).name
        cfg = AD.Veh(vs, fam, lay, pool, desc=sc.desc, keep_faults=sc.keep_faults)
        fit_seed, test_seed = 10 * vs + 1, 10 * vs + 7
        flog, ftr, _, _ = AD.session(cfg, sc, sc.fit_s, fit_seed, sc.fit_style, 'fit')
        tlog, ttr, _, _ = AD.session(cfg, sc, sc.test_s, test_seed, sc.test_style, 'test')
    t = time.time()
    res = api.identify(flog, cfg.spec, excitation=False, setup_check=False)
    rec['identify_s'] = round(time.time() - t, 1)
    rec['primary'] = res.card['fit'].get('primary')
    ds = D.build(D.finite(flog), labels=res.labels)
    ee_m = EX.ee_measures(res.fit, ds)
    pem_m = EX.pem_measures(res.pem.card) if res.pem is not None else None
    rec['measures'] = dict(ee=ee_m, pem=pem_m, data=EX.data_measures(ds, cfg.spec))
    if res.pem is not None:
        segs = res.pem.card.info.get('segments') or []
        rec['pem_segments'] = segs
        rec['measures']['data_pem'] = EX.data_measures(ds, cfg.spec, segs)
    models = [S.Zero(), S.ConstVel(), G.CardRun(SX.Card.prior(cfg.spec), cfg.spec, 'nominal'),
              AD.Named(api.free_run_model(res, cfg.spec), 'product'),
              AD.Named(SEL.EERun(res.fit, cfg.veh.n_thr), 'ee')]
    ee_axes = [a for a in JUDGED if a in ee_m]
    for U in _subsets(ee_axes):
        u = ','.join(U)
        for how, tag in (('all', 'pr'), ('judged', 'prJ'), ('none', 'pr0'), ('dpm', 'dpm')):
            models.append(AD.Named(SEL.EERun(EX.ee_to_prior(res.fit, ds, U, how), cfg.veh.n_thr), f'ee_{tag}:{u}'))
    if res.pem is not None:
        pax = [a for a in JUDGED if a in pem_m]
        for U in _subsets(pax):
            u = ','.join(U)
            for how, tag in (('all', 'pr'), ('judged', 'prJ'), ('none', 'pr0'), ('dpm', 'dpm')):
                models.append(AD.Named(SEL.CardRun(EX.pem_replace(res.pem.card, U, how=how), cfg.spec),
                                       f'pem_{tag}:{u}'))
            models.append(AD.Named(SEL.CardRun(EX.pem_replace(res.pem.card, U, res.fit), cfg.spec), f'pem_ee:{u}'))
    sc_, _, _ = G.score(models, tlog, ttr, cfg.sub)
    rec['score'] = {m: {str(h): v['pos'] for h, v in d.items()} for m, d in sc_.items()}
    (out / f'{name}.json').write_text(json.dumps(rec, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist')
                                                 else str(o)))
    return rec


def many(out, jobs, names=None, timeout=3600):
    from bench import adversary as AD
    names = names or list(AD.scenarios())
    env = dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2',
               XLA_FLAGS='--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2')
    Path(out).mkdir(parents=True, exist_ok=True)
    todo, run = list(names), []
    while todo or run:
        while todo and len(run) < jobs:
            n = todo.pop(0)
            f = open(Path(out) / f'{n}.log', 'w')
            run.append((n, time.time(), subprocess.Popen([sys.executable, '-m', 'bench.excitation_sweep', 'one', n,
                                                          '--out', str(out)], cwd=ROOT, env=env, stdout=f,
                                                         stderr=subprocess.STDOUT)))
        time.sleep(5)
        for r in list(run):
            n, t0, p = r
            if p.poll() is not None or time.time() - t0 > timeout:
                if p.poll() is None:
                    p.kill()
                run.remove(r)
                print(f'{n}: rc {p.returncode} {time.time() - t0:.0f} s', flush=True)


def load(out):
    return [json.loads(p.read_text()) for p in sorted(Path(out).glob('*.json'))]


JUDGED = ('surge', 'sway', 'yaw', 'heave')


def _low(m, a, key, tau):
    """hydroid.est.excitation.gate's test: judged axis, actuated (records before the unactuated flag carry a huge
    ratio there instead of NaN), under tau."""
    v = (m.get(a) or {}).get(key)
    return a in JUDGED and v is not None and np.isfinite(v) and v < 1e3 and v < tau


def gate_set(m, axes, key, tau):
    return tuple(a for a in axes if _low(m, a, key, tau))


def apply_rule(r, tau, key='vel', kind='pr', h='10.0'):
    """10 s error of the product after the gate at ``tau`` on data measure ``key``: (error, gated axes, how).
    EE primary: the gated axes at the (scaled 'pr' / unscaled 'pr0') prior. PEM primary: gated axes, and axes the
    PEM's stretches excite under tau, at the prior, except those the EE data excite above tau: from the EE fit."""
    ee_m, dm = r['measures']['ee'], r['measures']['data']
    axes = [a for a in AXES if a in ee_m and a in dm]
    U = gate_set(dm, axes, key, tau)
    s0 = r['score']['product'][h]
    if r['primary'] == 'pem' and r['measures'].get('pem'):
        dp = r['measures'].get('data_pem') or dm
        pax = [a for a in axes if a in r['measures']['pem']]
        low = tuple(a for a in pax if _low(dp, a, key, tau))
        to_ee = tuple(a for a in low if not _low(dm, a, key, tau))
        to_pr = tuple(a for a in low if a not in to_ee)
        if not low:
            return s0, U, ''
        if to_ee and to_pr:                       # not scored as a combination: report the prior-only variant
            return r['score'].get(f'pem_{kind}:{",".join(low)}', {}).get(h, np.nan), U, 'pem mixed'
        k = f'pem_ee:{",".join(to_ee)}' if to_ee else f'pem_{kind}:{",".join(to_pr)}'
        return r['score'].get(k, {}).get(h, np.nan), U, k
    if not U:
        return s0, U, ''
    k = f'ee_{kind}:{",".join(U)}'
    return r['score'].get(k, {}).get(h, np.nan), U, k


CLEAN = ('asv_clean', 'rov_clean')


def report(out, h='10.0'):
    """Per threshold of the data measure: mean 10 s error over the scenarios before/after the gate, the gated axes,
    and which scenarios got worse. Clean scenarios (adversary *_clean and the generality dev configs) must not."""
    recs = load(out)
    lines = []
    for key in ('vel',):
        for kind in ('pr', 'prJ', 'pr0', 'dpm'):
            for tau in (0.01, 0.02, 0.03, 0.05, 0.07, 0.09, 0.11, 0.15, 0.2):
                tot0 = tot1 = 0.0
                worse, hits = [], []
                for r in recs:
                    s0 = r['score']['product'][h]
                    s1, U, how = apply_rule(r, tau, key, kind, h)
                    s1 = s0 if not np.isfinite(s1) else s1
                    tot0, tot1 = tot0 + s0, tot1 + s1
                    if how:
                        hits.append(f'{r["name"]}[{",".join(a[:2] for a in U)}|{how}] {s0:.2f}->{s1:.2f}')
                    if s1 > s0 + 0.01:
                        worse.append(f'{r["name"]} {s0:.2f}->{s1:.2f}' + (' CLEAN' if r['name'] in CLEAN or
                                                                       r['name'].startswith('gen') else ''))
                lines.append(f'{key} < {tau:g} ({kind}): n {len(recs)} mean 10 s {tot0 / len(recs):.3f} -> '
                             f'{tot1 / len(recs):.3f}; worse: {"; ".join(worse) or "none"}\n    ' + '; '.join(hits))
    print('\n'.join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('one')
    p.add_argument('name')
    p.add_argument('--out', required=True)
    p = sp.add_parser('many')
    p.add_argument('--out', required=True)
    p.add_argument('--jobs', type=int, default=16)
    p.add_argument('--names', default='')
    p = sp.add_parser('report')
    p.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    if a.cmd == 'one':
        try:
            run_one(a.name, a.out)
        except Exception:
            traceback.print_exc()
            sys.exit(1)
    elif a.cmd == 'many':
        many(a.out, a.jobs, [n for n in a.names.split(',') if n] or None)
    else:
        report(a.out)


if __name__ == '__main__':
    main()
