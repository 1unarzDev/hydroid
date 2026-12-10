"""PEM speed profile on the world catamaran (bench/pem_world.py sessions): where a multi-step fit spends its time.

    python -m bench.pem_speed --seed 21 --train 300            # cold fit from the EE warm start, profiled
    python -m bench.pem_speed --seed 21 --train 300 --warm     # + a warm refit (previous card + new data)

Timing claims are made with 4 threads: run under ``taskset -c 0-3`` with
XLA_FLAGS='--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4' OMP_NUM_THREADS=4.
Each jitted entry point is wrapped: calls, first-call seconds (trace + compile + run), later seconds. The held-out
10 s error (pem_world.score) is printed so a speed change is never reported without its accuracy.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

CACHE = Path('~/.cache/hydroid-runs/2026-12/pem_speed').expanduser()


class Prof:
    def __init__(self):
        self.calls = defaultdict(int)
        self.first = {}
        self.rest = defaultdict(float)

    def wrap(self, name, fn):
        def w(*a, **k):
            t0 = time.time()
            out = fn(*a, **k)
            try:
                import jax
                jax.block_until_ready(out)
            except Exception:
                pass
            dt = time.time() - t0
            if name not in self.first:
                self.first[name] = dt
            else:
                self.rest[name] += dt
            self.calls[name] += 1
            return out
        return w

    def table(self):
        rows = []
        for n in self.calls:
            c = self.calls[n]
            rows.append(f'  {n:24s} calls {c:5d}  first {self.first[n]:7.1f} s  rest {self.rest[n]:7.1f} s'
                        f'  ({self.rest[n] / max(c - 1, 1):.3f} s/call)')
        return '\n'.join(rows)


def sessions(seed, train, test):
    from bench import pem_world as PW
    from hydroid.est import dataset as D, fit as F
    from lab.data import owner_boat as OB
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f'sess_{seed}_{train:.0f}_{test:.0f}.pkl'
    if p.exists():
        with open(p, 'rb') as fh:
            return pickle.load(fh)
    sp = OB.spec(10101)
    log, tr, veh = PW.session('owner_cat', 'basin', train, seed)
    tlog, ttr, _ = PW.session('owner_cat', 'basin', test, seed + 100)
    ee = F.fit(D.build(log), sp, actuator='thrusters')
    out = dict(sp=sp, log=log, tlog=tlog, ttr=ttr, ph=ee.physical(), current=ee.current)
    with open(p, 'wb') as fh:
        pickle.dump(out, fh)
    return out


def m1_sessions(scen_name, seed):
    """The M1 standard plan's pool data (as bench.m1.m_pem fits) + the held-out task flight (seed + 500)."""
    from bench import m1 as M1
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f'm1_{scen_name}_{seed}.pkl'
    if p.exists():
        with open(p, 'rb') as fh:
            return pickle.load(fh)
    scen = M1.SCENARIOS[scen_name](seed)
    public = M1.public_info(scen)
    log_h, hid_h = M1.run_task(scen, seed + 500, scen.card, None, public)
    pool = M1.PoolSide(scen, seed, M1.BUDGET_S, {})
    log = pool.run(M1.plan_program(public, 'standard'), 'plan_standard', key='plan_standard')
    f = M1._ee_fit(log, public['spec'])
    tr = hid_h['truth']
    out = dict(sp=public['spec'], log=log, imu_lever=public['imu_lever'], ph=f.physical(), current=f.current,
               log_h=log_h, hid_h=dict(truth={k: tr[k] for k in ('t', 'pos', 'rpy', 'nu')}, domains=hid_h['domains']))
    with open(p, 'wb') as fh:
        pickle.dump(out, fh)
    return out


def m1_score(card, S):
    from bench import m1 as M1
    from bench import m1_model as MM
    out = {}
    for name, m in (('ee', MM.from_physical(S['ph'], S['sp'], S['current'], name='ee')),
                    ('pem', MM.from_card(card, S['sp'], name='pem'))):
        e = M1.prediction_error(m, S['log_h'], S['hid_h'])
        out[name] = (round(e['pred_pos_5s'], 3), round(e['pred_yaw_5s'], 3))
    return out


def profiled_fit(PEM, prof, **kw):
    """pem.fit with the Model's jitted entry points and the covariance wrapped by ``prof``."""
    orig_init = PEM.Model.__init__
    orig_lap = PEM.laplace_cov

    def init(self, *a, **k):
        t0 = time.time()
        orig_init(self, *a, **k)
        prof.rest['Model.__init__'] += time.time() - t0
        prof.calls['Model.__init__'] += 1
        prof.first.setdefault('Model.__init__', 0.0)
        for n in ('value_and_grad', 'states', 'ms_value_and_grad', 'objective'):
            if hasattr(self, n):
                setattr(self, n, prof.wrap(n, getattr(self, n)))
    PEM.Model.__init__ = init
    PEM.laplace_cov = prof.wrap('laplace_cov', orig_lap)
    try:
        return PEM.fit(**kw)
    finally:
        PEM.Model.__init__ = orig_init
        PEM.laplace_cov = orig_lap


def score(card, S):
    from bench import boat_scoring as BS
    from bench import pem_world as PW
    from bench.card_model import CardModel
    pos, yaw = PW.score([BS.Physical(S['ph'], S['current'], 'ee'), CardModel(card, S['sp'], 'pem')], S['tlog'],
                        S['ttr'], horizons=(10.0,))
    return {m: (round(pos[m][10.0], 3), round(yaw[m][10.0], 3)) for m in pos}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=21)
    ap.add_argument('--train', type=float, default=300)
    ap.add_argument('--test', type=float, default=180)
    ap.add_argument('--iters', type=int, default=200)
    ap.add_argument('--ms', type=float, default=6.0)
    ap.add_argument('--warm', action='store_true', help='then a warm refit: card of the first half + all data')
    ap.add_argument('--kw', default='{}', help='extra pem.fit kwargs (JSON)')
    ap.add_argument('--out', default=None)
    ap.add_argument('--impl', default='hydroid.est.pem', help='module providing fit (A/B against an older copy)')
    ap.add_argument('--all', action='store_true', help='with --warm: also the cold fit on all data first')
    ap.add_argument('--scenario', default=None, help='bench.m1 scenario (cat_dock, rov_fig8_fast): its standard plan')
    a = ap.parse_args(argv)
    import importlib
    PEM = importlib.import_module(a.impl)
    t0 = time.time()
    if a.scenario:
        S = m1_sessions(a.scenario, a.seed)
        r_imu = S['imu_lever']
        t_a, t_b = S['log'].span()
        seg = (t_a + 3.0, t_b - 0.5)
        scorer = m1_score
    else:
        S = sessions(a.seed, a.train, a.test)
        r_imu = np.array([-0.06, 0.10, -0.10])
        seg = (3.0, a.train - 0.5)
        scorer = score
    print(f'sessions + EE {time.time() - t0:.1f} s; segment {seg[0]:.1f}-{seg[1]:.1f} s', flush=True)
    extra = json.loads(a.kw)
    res = {}
    runs = [('cold', S['ph'], seg)]
    if a.warm:
        runs = [('cold_half', S['ph'], (seg[0], 0.5 * (seg[0] + seg[1]))), ('warm', None, seg)]
    if a.all:
        runs = [('cold', S['ph'], seg)] + runs[-2:] if a.warm else runs
    prev = None
    for name, th0, seg in runs:
        prof = Prof()
        t1 = time.time()
        fp = profiled_fit(PEM, prof, log=S['log'], spec=S['sp'], segments=[seg], pose_stream='odom', r_imu=r_imu,
                          theta0=th0 if th0 is not None else prev, maxiter=a.iters, multistep=dict(h=a.ms),
                          **extra)
        wall = time.time() - t1
        prev = fp.card
        sc = scorer(fp.card, S)
        print(f'[{name}] wall {wall:.1f} s, iters {fp.iters}, {fp.message}', flush=True)
        print(prof.table(), flush=True)
        if 'timing' in fp.card.info:
            print('  timing', json.dumps(fp.card.info['timing']), flush=True)
        print(f'  10 s pos/yaw {sc}', flush=True)
        res[name] = dict(wall=wall, iters=fp.iters, score=sc, timing=fp.card.info.get('timing'),
                         calls=dict(prof.calls), first=prof.first, rest=dict(prof.rest))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
