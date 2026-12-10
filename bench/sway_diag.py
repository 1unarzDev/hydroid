"""Diagnosis (dev seeds only): why does the prior's sway beat the EE fit's sway on ROVs?

Per scenario (bench.adversary ROV fit scenarios, or 'genN' = bench.generality dev config N < 100): the product's EE
fit (labels as in hydroid.api.identify) and variants of its structure, each scored on the held-out TEST session
(bench.generality.score, 10 s): base, current fixed at 0 ('cur0'), diagonal class ('diag'), speed terms on ('spd'),
the sway axis at the scaled prior ('prJ'), and two ORACLE diagnostics that read the world truth (never product code):
sway mass / damping at truth ('tsway'), and the fitted parameters printed against truth.

    .venv/bin/python -m bench.sway_diag one rov_lazy --out DIR
    .venv/bin/python -m bench.sway_diag many --out DIR --jobs 24 [--names a,b]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

ROV_NAMES = None


def _noprox():
    """ORACLE world switch (diagnosis only, HYDROID_DIAG_NOPROX=1): wall/surface proximity off in the plant."""
    import dataclasses
    from world import plant as WP, pool as WPO
    init = WP.Plant.__init__

    def patched(self, vehicle, pool, faults=None, env=None, *a, **kw):
        env = dataclasses.replace(env or WPO.Env(), proximity=False, wall_drag_k=0.0)
        init(self, vehicle, pool, faults, env, *a, **kw)
    WP.Plant.__init__ = patched


def _sessions(name):
    from bench import adversary as AD, generality as G
    if os.environ.get('HYDROID_DIAG_NOPROX') == '1':
        _noprox()
    if name.startswith('gen'):
        seed = int(name[3:])
        assert 0 <= seed < 100, 'generality dev seeds only'
        cfg = G.Config(seed, version=2)
        flog, ftr, _ = G.session(cfg, G.FIT_S, cfg.fit_seed, 'holds')
        tlog, ttr, _ = G.session(cfg, G.TEST_S, cfg.test_seed, 'pilot')
        return cfg, flog, ftr, tlog, ttr
    sc = AD.scenarios()[name]
    vs, fam, lay = sc.veh
    pool = sc.pool
    if pool is None:
        from world import generate as GN
        pool = G.pool_for(GN.profile(vs, fam, lay, version=2)).name
    cfg = AD.Veh(vs, fam, lay, pool, desc=sc.desc, keep_faults=sc.keep_faults)
    flog, ftr, _, _ = AD.session(cfg, sc, sc.fit_s, 10 * vs + 1, sc.fit_style, 'fit')
    tlog, ttr, _, _ = AD.session(cfg, sc, sc.test_s, 10 * vs + 7, sc.test_style, 'test')
    return cfg, flog, ftr, tlog, ttr


def truth_planar(veh):
    """ORACLE: the world vehicle's planar totals (diagnosis only)."""
    m, A, Dl, Dq, rg = veh.mass, 0.5 * (veh.added_mass + veh.added_mass.T), veh.lin_damp, veh.quad_damp, veh.r_g
    I = veh.inertia_cg
    return dict(M0=m + A[0, 0], M1=m + A[1, 1], M2=I[2, 2] + m * (rg[0] ** 2 + rg[1] ** 2) + A[5, 5],
                M26=m * rg[0] + A[1, 5], lin=[Dl[0, 0], Dl[1, 1], Dl[5, 5]], quad=[Dq[0], Dq[1], Dq[5]],
                lin_cross=dict(Y_r=Dl[1, 5], N_v=Dl[5, 1]), rg=list(rg),
                cross_terms=[dict(row=c.get('row'), a=c.get('a'), b=c.get('b'), type=c.get('type'),
                                  value=c.get('value')) for c in (veh.cross_terms or [])])


def with_values(fit, vals):
    f2 = copy.copy(fit)
    s2 = copy.copy(fit.sol)
    s2.mean = np.array(fit.sol.mean, float).copy()
    for k, v in vals.items():
        if k in s2.names:
            s2.mean[s2.names.index(k)] = v
    f2.sol = s2
    return f2


def summary(f):
    s = f.sol
    keys = [n for n in s.names if n in ('M0', 'M1', 'M2', 'M26', 'b0', 'b1', 'b2', 'cgx', 'cgy') or n.startswith('th1_')
            or n.startswith('th2_v') or n.startswith('th2_u') or n in ('th0_u', 'th0_u|u|', 'th2_r', 'th2_r|r|', 'th2_|r|v', 'th1_|r|v', 'th2_|v|r')]
    out = {k: round(s[k], 4) for k in keys}
    out['current'] = [round(float(c), 4) for c in f.current]
    out['delay'], out['lag'] = f.delay, f.lag
    out['sigma'] = {k: round(v, 4) for k, v in s.sigma.items()}
    return out


def run_one(name, out):
    from bench import adversary as AD, epsilon_scoring as S, generality as G
    from hydroid import quality as Q
    from hydroid.est import dataset as D, excitation as EX, fit as F, select as SEL
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg, flog, ftr, tlog, ttr = _sessions(name)
    spec, n = cfg.spec, cfg.veh.n_thr
    try:
        labels = Q.label(flog, spec)
    except Exception:
        labels = None
    ds = D.build(flog, labels=labels)
    rec = dict(name=name, submerged=bool(spec.submerged), truth=truth_planar(cfg.veh), fits={}, score={})
    fits = {}
    from hydroid.model import planar as PL
    PL.CLASSES.update(c_lin=PL.DIAGONAL + ((1, 'r'), (2, 'v')), c_abs=PL.DIAGONAL + ((1, '|v|r'), (2, '|r|v')),
                      c_yrow=PL.DIAGONAL + ((1, 'r'), (1, '|v|r')), c_nrow=PL.DIAGONAL + ((2, 'v'), (2, '|r|v')),
                      # cross-flow parity: a fore-aft symmetric strip body gives Y_|r|v and N_|v|r (odd in v / r)
                      c_par=PL.DIAGONAL + ((1, 'r'), (2, 'v'), (1, '|r|v'), (2, '|v|r')),
                      c_parx=PL.DIAGONAL + ((1, '|r|v'), (2, '|v|r')),
                      c_all=PL.DIAGONAL + ((1, 'r'), (2, 'v'), (1, '|r|v'), (2, '|v|r'), (1, '|v|r'), (2, '|r|v')))
    variants = dict(base={}, cur0=dict(current=np.zeros(2)), diag=dict(cls='diagonal'),
                    spd=dict(speed_terms=True), cur0_diag=dict(current=np.zeros(2), cls='diagonal'),
                    c_lin=dict(cls='c_lin'), c_abs=dict(cls='c_abs'), c_yrow=dict(cls='c_yrow'),
                    c_nrow=dict(cls='c_nrow'), c_par=dict(cls='c_par'), c_parx=dict(cls='c_parx'),
                    c_all=dict(cls='c_all'), c_parxb=dict(cls='c_parx'), c_parb=dict(cls='c_par'),
                    c_parxb_cur0=dict(cls='c_parx', current=np.zeros(2)),
                    c_parxb_spd=dict(cls='c_parx', speed_terms=True), c_par_spd=dict(cls='c_par', speed_terms=True), diag_spd=dict(cls='diagonal', speed_terms=True))
    only = os.environ.get('HYDROID_DIAG_ONLY')
    if only:
        variants = {k: v for k, v in variants.items() if k in only.split(',') or k == 'base'}
    for k, kw in variants.items():
        # variants named *b*: the cross-flow parity terms bounded as damping (<= 0, energy never added)
        bnd = dict(F.DAMPING)
        if k.startswith(('c_parxb', 'c_parb')):
            F.DAMPING.update({'th1_|r|v': ('quadratic', 'sway'), 'th2_|v|r': ('quadratic', 'yaw')})
        try:
            fits[k] = F.fit(ds, spec, actuator='thrusters', **kw)
        except Exception as e:
            rec['fits'][k] = dict(error=f'{type(e).__name__}: {e}')
        F.DAMPING.clear()
        F.DAMPING.update(bnd)
    base = fits['base']
    fits['prJ'] = EX.ee_to_prior(base, ds, ['sway'])
    tr = rec['truth']
    sc = base.sol['M0'] / tr['M0']            # the fit's force scale (masses/damping known up to a common factor)
    rec['scale_M0'] = sc
    fits['tsway'] = with_values(base, {'M1': sc * tr['M1'], 'th1_v': -sc * tr['lin'][1],
                                       'th1_v|v|': -sc * tr['quad'][1]})
    fits['tsway_m'] = with_values(base, {'M1': sc * tr['M1']})
    fits['tsway_d'] = with_values(base, {'th1_v': -sc * tr['lin'][1], 'th1_v|v|': -sc * tr['quad'][1]})
    fits['nocross'] = with_values(base, {'th1_r': 0.0, 'th2_v': 0.0, 'th1_|v|r': 0.0, 'th2_|r|v': 0.0})
    fits['noYcross'] = with_values(base, {'th1_r': 0.0, 'th1_|v|r': 0.0})
    fits['nobias'] = with_values(base, {'b1': 0.0})
    fits['nocur'] = copy.copy(base)
    fits['nocur'].current = np.zeros(2)
    md = F.assemble(base, ds)
    rec['prior'] = {k: [round(float(v[0]), 4), round(float(v[1]), 4)] for k, v in {**md.params, **md.masses}.items()
                    if k in ('M0', 'M1', 'M2', 'M26', 'th1_v', 'th1_v|v|', 'th0_u', 'th0_u|u|', 'th2_r', 'th2_r|r|',
                             'b1', 'cgx', 'cgy')}
    for k, f in fits.items():
        if k in variants:
            rec['fits'][k] = summary(f)
    rec['data'] = EX.data_measures(ds, spec)
    models = [S.Zero(), G.CardRun(__import__('hydroid.model.six', fromlist=['x']).Card.prior(spec), spec, 'nominal')]
    models += [AD.Named(SEL.EERun(f, n), k) for k, f in fits.items()]
    sc_, _, _ = G.score(models, tlog, ttr, cfg.sub)
    rec['score'] = {m: {str(h): {kk: (None if not np.isfinite(v) else round(v, 4)) for kk, v in d.items()}
                        for h, d in r.items()} for m, r in sc_.items()}
    (out / f'{name}.json').write_text(json.dumps(rec, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist')
                                                 else str(o)))
    return rec


def many(out, jobs, names, timeout=3600):
    env = dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
    Path(out).mkdir(parents=True, exist_ok=True)
    todo, run = list(names), []
    while todo or run:
        while todo and len(run) < jobs:
            nm = todo.pop(0)
            fh = open(Path(out) / f'{nm}.log', 'w')
            run.append((nm, time.time(), subprocess.Popen([sys.executable, '-m', 'bench.sway_diag', 'one', nm, '--out',
                                                           str(out)], cwd=ROOT, env=env, stdout=fh,
                                                          stderr=subprocess.STDOUT)))
        time.sleep(3)
        for r in list(run):
            nm, t0, p = r
            if p.poll() is not None or time.time() - t0 > timeout:
                if p.poll() is None:
                    p.kill()
                run.remove(r)
                print(f'{nm}: rc {p.returncode} {time.time() - t0:.0f} s', flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('one')
    p.add_argument('name')
    p.add_argument('--out', required=True)
    p = sp.add_parser('many')
    p.add_argument('--out', required=True)
    p.add_argument('--jobs', type=int, default=24)
    p.add_argument('--names', default='')
    a = ap.parse_args(argv)
    if a.cmd == 'one':
        try:
            run_one(a.name, a.out)
        except Exception:
            traceback.print_exc()
            sys.exit(1)
    else:
        from bench import adversary as AD
        names = [x for x in a.names.split(',') if x] or [k for k in AD.scenarios() if k.startswith(('rov', 'hover',
                                                                                                   'torpedo'))]
        many(a.out, a.jobs, names)


if __name__ == '__main__':
    main()
