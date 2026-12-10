"""Poolside warm refit wall time (docs/SYSTEM.md §5: <= 30 s on 4 laptop cores) and its accuracy, per stage.

The product's watch-mode refit: a previous session's card (hydroid.api.identify, rules, cold) is the warm start of
``api.identify(new_log, spec, theta0=prev PEM card, plan='watch')`` on a NEW 180 s session of the same vehicle
(bench/select.py poolside's sessions: previous = fit seed + 3, 300 s holds; new = fit seed, 180 s holds; test = the
held-out 180 s pilot session). Dev seeds only (generated 40000-40999).

    .venv/bin/python -m bench.poolside_time prep 40002          # sessions + previous card -> pickle (any threads)
    taskset -c 0-3 .venv/bin/python -m bench.poolside_time time 40002 [--tag T] [--repeat 2]   (identify as cli.finish: live=True)

``time`` runs in a fresh process with 4 threads (XLA intra-op 4, BLAS 4; set by ``main`` before jax loads, and
HYDROID_JAX_CACHE as in the product), wraps each identify stage, records the XLA compile seconds (jax.monitoring),
the cProfile top functions, the peak RSS, and the 10 s held-out error of api.free_run_model. ``--repeat 2`` refits
twice in the same process (a watch session's second refit: compiled kernels in memory).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get('HYDROID_POOL_CACHE', '~/.cache/hydroid-scratch/g3/pool')).expanduser()
SEEDS = (40002, 40008, 40009, 40003, 40014, 40015, 40004, 40005, 40010)
THREADS = 4


def _threads(n):
    os.environ.update(OMP_NUM_THREADS=str(n), OPENBLAS_NUM_THREADS=str(n), MKL_NUM_THREADS=str(n),
                      JAX_PLATFORMS='cpu',
                      XLA_FLAGS=f'--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads={n}')


def prep(seed):
    from bench import generality as G
    from hydroid import api as A, check as CK
    assert 40000 <= seed < 41000, 'dev seeds only'
    cfg = G.Config(seed)
    prev, _, _ = G.session(cfg, G.FIT_S, cfg.fit_seed + 3, 'holds')
    new, _, _ = G.session(cfg, 180.0, cfg.fit_seed, 'holds')
    tlog, ttr, _ = G.session(cfg, G.TEST_S, cfg.test_seed, 'pilot')
    spec = cfg.spec
    try:
        spec, _ = G.corrected_spec(cfg.spec, CK.thrusters(prev, cfg.spec))
    except Exception:
        pass
    t = time.time()
    rp = A.identify(prev, spec, plan='fit', select='rules', pem=True if not cfg.sub else 'auto')
    cold = time.time() - t
    card = rp.pem.card if rp.pem is not None else None
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(CACHE / f'{seed}.pkl', 'wb') as fh:
        pickle.dump(dict(seed=seed, family=cfg.gen['family'], sub=cfg.sub, spec=spec, new=new, tlog=tlog, ttr=ttr,
                         card=card, prev_card=rp.card, cold_s=cold), fh)
    print(json.dumps(dict(seed=seed, family=cfg.gen['family'], cold_s=round(cold, 1), pem=card is not None)))


class Stages:
    """Wall time of named functions (module attribute wrapping); nested calls are counted in each wrapper."""

    def __init__(self):
        self.t, self.n = {}, {}

    def wrap(self, mod, name, label=None):
        fn = getattr(mod, name)
        label = label or f'{mod.__name__.split(".")[-1]}.{name}'

        def w(*a, **k):
            t0 = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                self.t[label] = self.t.get(label, 0.0) + time.perf_counter() - t0
                self.n[label] = self.n.get(label, 0) + 1
        setattr(mod, name, w)
        return fn


def _variant(PEM, spec):
    """Experimental warm-refit options (comma list) wrapped around hydroid.est.pem.fit, for the speed study only:
    'yb' keep the previous card's heading-bias decision; 'lmN' maxiter_lm=N; 'nogrid' no delay grid; 'capK' substeps
    capped at the bucket >= K x the previous card's free-run substeps (steps needing more are damped)."""
    if not spec:
        return
    opts = spec.split(',')
    fit0 = PEM.fit
    cap0 = PEM.NSUB_CAP

    def fit(*a, **k):
        th = k.get('theta0')
        info = getattr(th, 'info', None) if th is not None and hasattr(th, 'layout') else None
        for o in opts:
            if o == 'yb' and info is not None and k.get('yaw_bias') is None:
                k['yaw_bias'] = bool((info.get('yaw_bias') or {}).get('on'))
            elif o.startswith('lm') and info is not None:
                k['maxiter_lm'] = int(o[2:])
            elif o == 'nogrid' and info is not None:
                k['delay_grid'] = None
        cap = cap0
        for o in opts:
            if o.startswith('cap') and info is not None:
                nm = int(((info.get('nsub') or {}).get('free_run')) or 1)
                cap = next((b for b in PEM.NSUB_BUCKETS if b >= float(o[3:]) * nm), cap0)
        PEM.NSUB_CAP = cap
        try:
            return fit0(*a, **k)
        finally:
            PEM.NSUB_CAP = cap0
    PEM.fit = fit


def time_one(seed, tag='', repeat=1, profile=True, out=None):
    import cProfile
    import io
    import pstats
    import resource
    import numpy as np
    import jax
    import jax.monitoring as JM
    from bench import generality as G
    from hydroid import api as A, quality as Q
    from hydroid.est import dataset as D, fit as F, pem as PEM, excitation as EX
    from hydroid.export import derive as X, card as XC
    with open(CACHE / f'{seed}.pkl', 'rb') as fh:
        d = pickle.load(fh)
    comp = {'n': 0, 's': 0.0, 'ev': {}}

    def lis(event, dur, **kw):
        if 'compil' in event or 'backend_compile' in event or 'trace' in event:
            comp['ev'][event] = comp['ev'].get(event, 0.0) + dur
        if 'backend_compile' in event:
            comp['n'] += 1
            comp['s'] += dur
    JM.register_event_duration_secs_listener(lis)
    _variant(PEM, os.environ.get('HYDROID_POOL_VARIANT', ''))
    st = Stages()
    for mod, name in ((A, '_setup_check'), (A, '_labels'), (D, 'build'), (F, 'fit'), (X, 'with_uncertainty'),
                      (A, 'fit_pem'), (PEM, 'fit'), (EX, 'gate'), (A, '_envelope'), (XC, 'build'),
                      (A, 'pick_segments')):
        st.wrap(mod, name)
    from hydroid.est import signs as SG
    st.wrap(SG, 'require')
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    runs = []
    for i in range(repeat):
        st.t, st.n, comp['n'], comp['s'], comp['ev'] = {}, {}, 0, 0.0, {}
        pr = cProfile.Profile() if (profile and i == 0) else None
        t0 = time.perf_counter()
        if pr:
            pr.enable()
        res = A.identify(d['new'], d['spec'], plan='watch', theta0=d['card'], live=True)   # as cli.finish
        if pr:
            pr.disable()
        wall = time.perf_counter() - t0
        top = ''
        if pr:
            s = io.StringIO()
            pstats.Stats(pr, stream=s).sort_stats('cumulative').print_stats(45)
            top = s.getvalue()
        runs.append(dict(wall_s=round(wall, 2), stages={k: round(v, 2) for k, v in sorted(st.t.items(),
                                                                                       key=lambda x: -x[1])},
                         calls=dict(st.n), compile_n=comp['n'], compile_s=round(comp['s'], 2),
                         jax_events={k: round(v, 2) for k, v in comp['ev'].items()},
                         primary=res.card['fit'].get('primary'), pem=res.card.get('pem', {}).get('reason')
                         if not res.card.get('pem', {}).get('used') else dict(
                             ok=res.card['pem'].get('ok'), seconds=res.card['pem'].get('seconds'),
                             iters=(res.pem.card.info.get('nit') if res.pem is not None else None)),
                         pem_info=None if res.pem is None else {k: res.pem.card.info.get(k) for k in (
                             'timing', 'nsub', 'chunks', 'message', 'warnings', 'yaw_bias', 'segments')},
                         profile=top))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    model = A.free_run_model(res, d['spec'])

    class M:
        name = 'product'

        def run(self, *a):
            return model.run(*a)
    sc, _, _ = G.score([M()], d['tlog'], d['ttr'], d['sub'])
    rec = dict(seed=seed, family=d['family'], tag=tag, threads=THREADS, runs=runs,
               err10=round(float(sc['product'][10.0]['pos']), 4), err3=round(float(sc['product'][3.0]['pos']), 4),
               rss_peak_mb=round(rss / 1024, 0), rss_before_mb=round(rss0 / 1024, 0))
    out = Path(out or CACHE / 'out')
    out.mkdir(parents=True, exist_ok=True)
    (out / f'{seed}{("_" + tag) if tag else ""}.json').write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps({k: v for k, v in rec.items() if k != 'runs'}), flush=True)
    for r in runs:
        print(json.dumps({k: v for k, v in r.items() if k not in ('profile', 'pem_info', 'calls')}), flush=True)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('prep')
    p.add_argument('seed', type=int)
    p = sp.add_parser('time')
    p.add_argument('seed', type=int)
    p.add_argument('--tag', default='')
    p.add_argument('--repeat', type=int, default=1)
    p.add_argument('--no-profile', action='store_true')
    p.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    if a.cmd == 'prep':
        _threads(2)
        prep(a.seed)
    else:
        _threads(THREADS)
        time_one(a.seed, a.tag, a.repeat, not a.no_profile, a.out)


if __name__ == '__main__':
    main()
