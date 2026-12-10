"""G1: the learned, context-conditioned card prior (hydroid/est/prior_learned.py): training data, training and
evaluation (docs/SYSTEM.md §9).

Data. Generated vehicles (world/generate.py via bench.generality.Config), Fossen tier: the world truth mapped to the
card's coordinates (``card_truth``; the same mapping as bench.m1_model.oracle_model, used here as TRAINING LABELS and
as a SCORER, never inside a fit). The context is the team's description (cfg.spec, with the drawn description
errors), never the world vehicle. Seeds: training 20000-29999, held-out 30000-31999 (prior accuracy) and 30000+
(fits); the final harness reserves generality configs 5000-5059 and world seeds 100+, 300-319, 400-429.

    .venv/bin/python -m bench.prior_learned gen --seeds 20000-29999 --out DIR/train.npz --jobs 30
    .venv/bin/python -m bench.prior_learned train --data DIR/train.npz --out hydroid/est/data/prior_learned.npz
    .venv/bin/python -m bench.prior_learned lofo --data DIR/train.npz --test DIR/test.npz --out DIR/lofo
    .venv/bin/python -m bench.prior_learned budget --seeds 30000-30035 --budgets 60 120 300 --out DIR/budget
Outputs under ~/.cache/hydroid-runs/2026-12/prior/.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np

from hydroid.est import prior_learned as PL
from hydroid.model import six as SX

OUT = Path(os.environ.get('HYDROID_PRIOR_OUT', '~/.cache/hydroid-runs/2026-12/prior')).expanduser()
FAMILIES = ('cat_asv', 'mono_asv', 'rov_small', 'rov_work', 'torpedo_auv', 'hover_auv')
VT = PL.VEH_TARGETS
RESERVED = [(5000, 5059), (100, 10 ** 9)]      # generality final configs; world seeds 100+ are world-session seeds


def _seeds(s):
    out = []
    for part in str(s).split(','):
        if '-' in part:
            a, b = part.split('-')
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


# ============================================================================================ truth in card form
def card_truth(cfg, spec=None):
    """{card coordinate name: true value} for the generated vehicle of ``cfg`` (Fossen tier) in the layout of
    ``spec`` (default cfg.spec), plus 'thr_ok' (per-thruster label usable: not dead, no channel swap). Masses about the
    true CG (rigid + full added mass), diagonal damping (the strips are calibrated to the card's quadratic entries in
    world.plant, so pure sway/yaw match), Dx from the world's u*v / u*r cross terms (force -= Dx u nu), restoring from
    the true W, B, r_g, r_b, gains from the true thrust law at 16 V (installed factor, spread, derate, |sign|), delay =
    ESC dead time, lag = rotor lag, rg = true CG - described CG."""
    from world import plant as PT, thrusters as TH
    spec = spec or cfg.spec
    veh = cfg.veh
    f = cfg.faults(None, 300.0)
    P = PT.Plant(veh, cfg.pool, faults=f, seed=0)
    L = SX.layout(spec)
    m, I = float(P.mass), np.asarray(P.inertia, float)
    MA = 0.5 * (np.asarray(veh.added_mass, float) + np.asarray(veh.added_mass, float).T)
    Md = np.array([m, m, m, I[0, 0], I[1, 1], I[2, 2]]) + np.diag(MA)
    lin = np.asarray(veh.lin_damp, float)
    D1 = np.diag(lin).copy() if lin.ndim == 2 else lin.copy()
    D2 = np.asarray(veh.quad_damp, float).copy()
    D1e = np.maximum(D1, np.maximum(0.01 * D2, 1e-5))
    D2e = np.maximum(D2, np.maximum(0.01 * D1, 1e-5))
    out = {}
    for i in range(6):
        out[f'logM_{PL.AX[i]}'] = np.log(Md[i])
        out[f'logD1_{PL.AX[i]}'] = np.log(D1e[i])
        out[f'logD2_{PL.AX[i]}'] = np.log(D2e[i])
    for i, j in SX.COUPLINGS:
        out[f'M_{PL.AX[i]}{PL.AX[j]}'] = MA[i, j]
    dx = dict(Dx_Yuv=0.0, Dx_Yur=0.0, Dx_Nuv=0.0, Dx_Nur=0.0)
    key = {(1, 1): 'Dx_Yuv', (1, 5): 'Dx_Yur', (5, 1): 'Dx_Nuv', (5, 5): 'Dx_Nur'}
    for e in veh.cross_terms:
        r, a, b = int(e['row']), int(e['a']), int(e['b'])
        if e['type'] != 'ab':
            continue
        if a == 0 and (r, b) in key:
            dx[key[(r, b)]] -= float(e['value'])
        elif b == 0 and (r, a) in key:
            dx[key[(r, a)]] -= float(e['value'])
    out.update(dx)
    if not veh.surface:
        g = float(veh.gravity)
        W, B = m * g, 1000.0 * float(veh.volume) * float(f.buoyancy_scale) * g
        rb, rg = np.asarray(veh.r_b, float), np.asarray(P.r_g, float)
        out['W-B'] = W - B
        out['xgW-xbB'] = rg[0] * W - rb[0] * B
        out['ygW-ybB'] = rg[1] * W - rb[1] * B
        out['zgW-zbB'] = rg[2] * W - rb[2] * B
    de = cfg.gen['description']
    cg = np.round(np.asarray(veh.r_g, float) + np.asarray(de['cg_err']), 2)
    out['rg_x'], out['rg_y'] = float(P.r_g[0] - cg[0]), float(P.r_g[1] - cg[1])
    tp, c = P.tp[:veh.n_thr], {k: i for i, k in enumerate(TH.TP)}
    kf, kr = [], []
    for r in tp:
        pwm = 1500.0 + 400.0 * np.array([-1.0, 1.0])
        duty = TH.duty_of_pwm(pwm, r[c['db_lo']], r[c['db_hi']], r[c['pwm_min']], r[c['pwm_max']])
        w = TH.rotor_ss(duty, 16.0, r[c['ke']], r[c['a']])
        T = r[c['gain']] * np.where(w >= 0, r[c['kTf']], r[c['kTr']]) * w * np.abs(w)
        kf.append(abs(float(T[1])))
        kr.append(abs(float(T[0])))
    ok = np.ones(veh.n_thr, bool)
    for i in f.dead:
        ok[int(i)] = False
    if f.perm is not None:
        ok[:] = False
    out['logkf'] = np.log(np.maximum(kf, 1e-6))
    out['logkr'] = np.log(np.maximum(kr, 1e-6))
    out['thr_ok'] = ok
    out['logdelay'] = float(np.log(np.mean(tp[:, c['dead_time']])))
    out['loglag'] = float(np.log(np.mean(tp[:, c['tau']])))
    return out, L


def targets(spec, tru, L):
    """Residual targets (VEH_TARGETS order, NaN where the layout lacks the coordinate) and per-thruster residuals."""
    idx = {n: k for k, n in enumerate(L.names)}
    y = np.full(len(VT), np.nan)
    for t, name in enumerate(VT):
        if name in idx and name in tru:
            k = idx[name]
            kd = PL.kind_of(name)
            v = float(tru[name])
            y[t] = (v - L.mu[k]) if kd == 'log' else ((v - L.mu[k]) / L.sd[k] if kd == 'white' else v)
    s_f, s_r = L.sl['logkf'], L.sl['logkr']
    yt = np.column_stack([tru['logkf'] - L.mu[s_f], tru['logkr'] - L.mu[s_r]])
    yt[~tru['thr_ok']] = np.nan
    return y, yt


def default_sd(L):
    """The default prior's sd per VEH_TARGETS in the target units (1 for whitened), NaN where absent."""
    idx = {n: k for k, n in enumerate(L.names)}
    out = np.full(len(VT), np.nan)
    for t, name in enumerate(VT):
        if name in idx:
            kd = PL.kind_of(name)
            out[t] = L.sd[idx[name]] if kd in ('log', 'raw') else 1.0
    return out


def one(seed, truth=None):
    from bench.generality import Config
    cfg = Config(seed, truth=truth)
    tru, L = card_truth(cfg)
    vn, vx = PL.context(cfg.spec)
    y, yt = targets(cfg.spec, tru, L)
    rows = [PL.thruster_context(cfg.spec, j, (vn, vx)) for j in range(cfg.spec.n)]
    return dict(seed=seed, family=cfg.gen['family'], layout=cfg.gen.get('layout', ''), vn=vn, vx=vx, y=y,
                dsd=default_sd(L), tn=rows[0][0], tx=np.array([r[1] for r in rows]), yt=yt,
                tsd=np.column_stack([L.sd[L.sl['logkf']], L.sd[L.sl['logkr']]]))


def _one_safe(seed):
    try:
        return one(seed)
    except Exception:                                  # noqa: BLE001
        return dict(seed=seed, error=traceback.format_exc()[-800:])


def gen(seeds, out, jobs=4):
    from multiprocessing import Pool
    t = time.time()
    with Pool(jobs) as p:
        recs = p.map(_one_safe, seeds, chunksize=8)
    bad = [r for r in recs if 'error' in r]
    recs = [r for r in recs if 'error' not in r]
    print(f'{len(recs)} ok, {len(bad)} failed in {time.time() - t:.0f} s', flush=True)
    for r in bad[:3]:
        print(r['seed'], r['error'], flush=True)
    vn, tn = recs[0]['vn'], recs[0]['tn']
    th = [(i, j) for i, r in enumerate(recs) for j in range(len(r['tx']))]
    np.savez_compressed(out, seed=np.array([r['seed'] for r in recs]), family=np.array([r['family'] for r in recs]),
                        layout=np.array([r['layout'] for r in recs]), vn=np.array(vn), tn=np.array(tn),
                        X=np.array([r['vx'] for r in recs]), Y=np.array([r['y'] for r in recs]),
                        DSD=np.array([r['dsd'] for r in recs]),
                        TX=np.array([recs[i]['tx'][j] for i, j in th]), TY=np.array([recs[i]['yt'][j] for i, j in th]),
                        TSD=np.array([recs[i]['tsd'][j] for i, j in th]), TV=np.array([i for i, _ in th]),
                        vt=np.array(VT), failed=np.array([r['seed'] for r in bad]))
    return out


def load(path):
    return dict(np.load(path, allow_pickle=False))


# ============================================================================================ training (jax)
def train_ensemble(X, Y, in_names, out_names, members=5, hidden=(128, 128), steps=4000, lr=3e-3, batch=1024,
                   wd=1e-4, seed=0, verbose=False):
    """Heteroscedastic MLP deep ensemble on masked targets (NaN = missing). Returns PL.Ensemble."""
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64', False)
    X = np.asarray(X, np.float64)
    Y = np.asarray(Y, np.float64)
    x_mu, x_sd = X.mean(0), X.std(0)
    x_sd = np.where(x_sd > 1e-9, x_sd, 1.0)
    M = np.isfinite(Y)
    y_mu = np.array([Y[M[:, k], k].mean() if M[:, k].any() else 0.0 for k in range(Y.shape[1])])
    y_sd = np.array([Y[M[:, k], k].std() if M[:, k].sum() > 1 else 1.0 for k in range(Y.shape[1])])
    y_sd = np.where(y_sd > 1e-9, y_sd, 1.0)
    Z = ((X - x_mu) / x_sd).astype(np.float32)
    T = np.where(M, (np.nan_to_num(Y) - y_mu) / y_sd, 0.0).astype(np.float32)
    Mf = M.astype(np.float32)
    n_in, n_out = Z.shape[1], T.shape[1]
    sizes = (n_in,) + tuple(hidden) + (2 * n_out,)

    def init(key):
        ps = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            key, k1 = jax.random.split(key)
            ps.append((jax.random.normal(k1, (a, b)) * np.sqrt(1.0 / a), jnp.zeros(b)))
        W, b = ps[-1]
        ps[-1] = (W * 0.1, b)
        return ps

    def fwd(ps, z):
        h = z
        for W, b in ps[:-1]:
            h = jnp.tanh(h @ W + b)
        W, b = ps[-1]
        o = h @ W + b
        return o[:, :n_out], jnp.clip(o[:, n_out:], -7.0, 3.0)

    def loss(ps, z, t, m):
        mu, ls = fwd(ps, z)
        nll = m * (0.5 * ((t - mu) / jnp.exp(ls)) ** 2 + ls)
        reg = sum(jnp.sum(W ** 2) for W, _ in ps)
        return jnp.sum(nll) / jnp.maximum(jnp.sum(m), 1.0) + wd * reg

    @jax.jit
    def step(ps, mo, vo, i, z, t, m, lr_i):
        g = jax.grad(loss)(ps, z, t, m)
        b1, b2 = 0.9, 0.999
        mo = jax.tree_util.tree_map(lambda a, b: b1 * a + (1 - b1) * b, mo, g)
        vo = jax.tree_util.tree_map(lambda a, b: b2 * a + (1 - b2) * b * b, vo, g)
        mh = jax.tree_util.tree_map(lambda a: a / (1 - b1 ** i), mo)
        vh = jax.tree_util.tree_map(lambda a: a / (1 - b2 ** i), vo)
        ps = jax.tree_util.tree_map(lambda p, a, b: p - lr_i * a / (jnp.sqrt(b) + 1e-8), ps, mh, vh)
        return ps, mo, vo

    params = []
    N = len(Z)
    for e in range(members):
        rng = np.random.default_rng(seed * 1000 + e)
        ps = init(jax.random.PRNGKey(seed * 1000 + e))
        mo = jax.tree_util.tree_map(jnp.zeros_like, ps)
        vo = jax.tree_util.tree_map(jnp.zeros_like, ps)
        for i in range(1, steps + 1):
            ix = rng.integers(0, N, min(batch, N))
            lr_i = lr * 0.5 * (1 + np.cos(np.pi * i / steps)) + 1e-5
            ps, mo, vo = step(ps, mo, vo, i, Z[ix], T[ix], Mf[ix], lr_i)
            if verbose and i % 1000 == 0:
                print(f'  member {e} step {i} loss {float(loss(ps, Z[:4096], T[:4096], Mf[:4096])):.3f}', flush=True)
        params.append([(np.asarray(W, float), np.asarray(b, float)) for W, b in ps])
    return PL.Ensemble(params, x_mu, x_sd, y_mu, y_sd, in_names, out_names)


Z90 = 1.6448536


def calibrate(ens, X, Y, q=0.9, lo=0.7, hi=3.0):
    """Per-output sd scale so that the central q interval covers q of the calibration rows (clipped to [lo, hi])."""
    mu, sd = ens.predict(X)
    sc = np.ones(Y.shape[1])
    for k in range(Y.shape[1]):
        ok = np.isfinite(Y[:, k])
        if ok.sum() < 20:
            continue
        z = np.abs(Y[ok, k] - mu[ok, k]) / np.maximum(sd[ok, k], 1e-12)
        sc[k] = np.clip(np.quantile(z, q) / Z90, lo, hi)
    ens.scale = ens.scale * sc
    return sc


def fit_prior(D, rows=None, members=5, steps=4000, cal_frac=0.1, seed=0, verbose=False):
    """Train vehicle + thruster ensembles on the rows ``rows`` of dataset D (default all), calibrate on a held-back
    fraction of those rows (by vehicle), return PL.LearnedPrior."""
    n = len(D['seed'])
    rows = np.arange(n) if rows is None else np.asarray(rows)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(rows)
    ncal = int(cal_frac * len(perm))
    cal, tr = np.sort(perm[:ncal]), np.sort(perm[ncal:])
    vn, tn = [str(x) for x in D['vn']], [str(x) for x in D['tn']]
    veh = train_ensemble(D['X'][tr], D['Y'][tr], vn, list(VT), members=members, steps=steps, seed=seed,
                         verbose=verbose)
    tmask_tr, tmask_cal = np.isin(D['TV'], tr), np.isin(D['TV'], cal)
    thr = train_ensemble(D['TX'][tmask_tr], D['TY'][tmask_tr], tn, list(PL.THR_TARGETS), members=members,
                         steps=steps, seed=seed + 7, verbose=verbose)
    sv = calibrate(veh, D['X'][cal], D['Y'][cal]) if ncal else None
    st = calibrate(thr, D['TX'][tmask_cal], D['TY'][tmask_cal]) if ncal else None
    meta = dict(version='g1-v1', n_train=int(len(tr)), n_cal=int(ncal),
                seeds=f'{int(D["seed"][rows].min())}-{int(D["seed"][rows].max())}',
                families=sorted({str(x) for x in D['family'][rows]}), members=members, steps=steps,
                cal_scale_veh=None if sv is None else [round(float(x), 3) for x in sv],
                cal_scale_thr=None if st is None else [round(float(x), 3) for x in st])
    return PL.LearnedPrior(veh, thr, meta)


# ============================================================================================ novelty gate (nested LOFO)
def excl_name(excl):
    return 'prior_excl_' + ('-'.join(sorted(excl)) if excl else 'none') + '.npz'


def train_excl(D, excl, out_dir, members=5, steps=4000, seed=0):
    """Model trained on every training row whose family is not in ``excl``; its contexts are the gate reference."""
    rows = np.flatnonzero(~np.isin(D['family'], list(excl)))
    lp = fit_prior(D, rows, members=members, steps=steps, seed=seed)
    vn = [str(x) for x in D['vn']]
    lp.set_reference(np.array([PL._align(vn, x, lp.veh.in_names) for x in D['X'][rows]]))
    lp.meta['excluded'] = sorted(excl)
    path = Path(out_dir) / excl_name(excl)
    lp.save(path)
    return path


def _gate_rows(lp, D, rows):
    """Per group: arrays (d, mu_l, sd_l, y, sd_d) of the learned residuals of ``lp`` on dataset rows ``rows``."""
    vn, tn = [str(x) for x in D['vn']], [str(x) for x in D['tn']]
    Xa = np.array([PL._align(vn, x, lp.veh.in_names) for x in D['X'][rows]])
    mu, sd = lp.veh.predict(Xa)
    d = lp.novelty(Xa)
    out = {}
    for k, name in enumerate(VT):
        if PL.kind_of(name) == 'raw':
            continue
        y = D['Y'][rows, k]
        ok = np.isfinite(y)
        g = PL.group_of(name)
        out.setdefault(g, []).append(np.column_stack([d[ok], mu[ok, k], PL.bounded_sd(name, sd[ok, k]), y[ok],
                                                      D['DSD'][rows, k][ok]]))
    tm = np.isin(D['TV'], rows)
    if tm.any():
        dv = dict(zip(rows, d))
        TXa = np.array([PL._align(tn, x, lp.thr.in_names) for x in D['TX'][tm]])
        tmu, tsd = lp.thr.predict(TXa)
        dt = np.array([dv[v] for v in D['TV'][tm]])
        for c in range(2):
            y = D['TY'][tm, c]
            ok = np.isfinite(y)
            out.setdefault('gains', []).append(np.column_stack([dt[ok], tmu[ok, c],
                                                                PL.bounded_sd(PL.THR_TARGETS[c], tsd[ok, c]), y[ok],
                                                                D['TSD'][tm, c][ok]]))
    return {g: np.concatenate(v) for g, v in out.items()}


def fit_gate(R):
    """(a, b) maximising the moment-matched mixture's Gaussian likelihood of the held-out-family rows R (per group)."""
    from scipy.optimize import minimize
    d, ml, sl, y, sdd = R.T

    def nll(p):
        pi = 1.0 / (1.0 + np.exp(-(p[0] - p[1] * np.log(np.maximum(d, 1e-6)))))
        m, s = PL.mix_moments(pi, ml, sl, sdd)
        return float(np.mean(0.5 * ((y - m) / s) ** 2 + np.log(s)))
    best = None
    for a0 in (-2.0, 0.0, 2.0, 4.0):
        r = minimize(nll, [a0, 1.0], method='Nelder-Mead', options=dict(xatol=1e-3, fatol=1e-6, maxiter=400))
        if best is None or r.fun < best.fun:
            best = r
    return (float(best.x[0]), float(best.x[1])), float(best.fun), float(nll([50.0, 0.0])), float(nll([-50.0, 0.0]))


def gate(train_path, models_dir, families=FAMILIES, per_family=800, outers=None):
    """Nested LOFO gate: for each outer (a held-out family, or ALL) fit (a, b) per group on the inner families' rows
    predicted by models that never saw them (and never saw the outer family), then write prior_<outer>.npz =
    the model without the outer family + its gate."""
    D = load(train_path)
    models_dir = Path(models_dir)
    rng = np.random.default_rng(0)
    rep = {}
    for outer in (outers or list(families) + ['ALL']):
        inner = [g for g in families if g != outer]
        R = {}
        for g in inner:
            excl = sorted({g} | ({outer} if outer != 'ALL' else set()))
            lp = PL.LearnedPrior.load(models_dir / excl_name(excl))
            rows = np.flatnonzero(D['family'] == g)
            rows = np.sort(rng.choice(rows, min(per_family, len(rows)), replace=False))
            for grp, arr in _gate_rows(lp, D, rows).items():
                R.setdefault(grp, []).append(arr)
        mix, info = {}, {}
        for grp, arrs in R.items():
            (ab, f, f_learn, f_def) = fit_gate(np.concatenate(arrs))
            mix[grp] = ab
            info[grp] = dict(a=ab[0], b=ab[1], nll_gate=f, nll_learned=f_learn, nll_default=f_def)
        lp = PL.LearnedPrior.load(models_dir / excl_name([outer] if outer != 'ALL' else []))
        lp.mix = mix
        lp.meta['gate'] = {g: [round(v['a'], 3), round(v['b'], 3)] for g, v in info.items()}
        lp.save(models_dir / f'prior_{outer}.npz')
        rep[outer] = info
        print(outer, {g: f"a={v['a']:.2f} b={v['b']:.2f} nll gate {v['nll_gate']:.3f} learned "
                         f"{v['nll_learned']:.3f} default {v['nll_default']:.3f}" for g, v in info.items()}, flush=True)
    (models_dir / 'gate.json').write_text(json.dumps(rep, indent=1))
    return rep


def lofo_eval(test_path, models_dir, out, families=FAMILIES):
    """Accuracy of prior_<family>.npz on that family's test rows (and prior_ALL on every family), gated and ungated."""
    T = load(test_path)
    models_dir = Path(models_dir)
    res = {}
    for fam in list(families) + ['ALL']:
        lp = PL.LearnedPrior.load(models_dir / f'prior_{fam}.npz')
        for f2 in (families if fam == 'ALL' else [fam]):
            rows = np.flatnonzero(T['family'] == f2)
            key = f2 if fam != 'ALL' else f'ALL@{f2}'
            r_g = accuracy(lp, T, rows, gated=True)
            r_u = accuracy(lp, T, rows, gated=False)
            res[key] = dict(gated=group_table(r_g), ungated=group_table(r_u), per_target_gated=r_g,
                            novelty=[float(np.median(lp.novelty(np.array([PL._align([str(x) for x in T['vn']], x,
                                     lp.veh.in_names) for x in T['X'][rows]]))))])
    Path(out).write_text(json.dumps(res, indent=1))
    return res


# ============================================================================================ prior accuracy
GROUPS = {'logM': [n for n in VT if n.startswith('logM_')], 'logD1': [n for n in VT if n.startswith('logD1_')],
          'logD2': [n for n in VT if n.startswith('logD2_')], 'Mc': [n for n in VT if n.startswith('M_')],
          'Dx': [n for n in VT if n.startswith('Dx_')], 'rest': ['W-B', 'xgW-xbB', 'ygW-ybB', 'zgW-zbB'],
          'rg': ['rg_x', 'rg_y'], 'delay/lag': ['logdelay', 'loglag']}


def accuracy(lp, T, rows=None, gated=True):
    """Per target: n, RMSE of the learned and of the default mean (target units), 90 % coverage of each, mean sd.
    ``gated``: the prior as the product uses it (novelty-gated mixture with the default), else the ensemble alone."""
    rows = np.arange(len(T['seed'])) if rows is None else np.asarray(rows)
    vn = [str(x) for x in T['vn']]
    Xa = np.array([PL._align(vn, x, lp.veh.in_names) for x in T['X'][rows]])
    mu, sd = lp.veh.predict(Xa)
    dn = lp.novelty(Xa)
    Y, DSD = T['Y'][rows], T['DSD'][rows]
    res = {}
    for k, name in enumerate(VT):
        ok = np.isfinite(Y[:, k])
        if ok.sum() == 0:
            continue
        y, m, s, ds = Y[ok, k], mu[ok, k], PL.bounded_sd(name, sd[ok, k]), DSD[ok, k]
        if gated and PL.kind_of(name) != 'raw':
            m, s = PL.mix_moments(lp.pi(PL.group_of(name), dn[ok]), m, s, ds)
        d0 = 0.0 if PL.kind_of(name) != 'raw' else 0.0
        res[name] = dict(n=int(ok.sum()), rmse_learned=float(np.sqrt(np.mean((y - m) ** 2))),
                         rmse_default=float(np.sqrt(np.mean((y - d0) ** 2))),
                         mae_learned=float(np.median(np.abs(y - m))), mae_default=float(np.median(np.abs(y - d0))),
                         cov90_learned=float(np.mean(np.abs(y - m) <= Z90 * s)),
                         cov90_default=float(np.mean(np.abs(y - d0) <= Z90 * ds)),
                         sd_learned=float(np.median(s)), sd_default=float(np.median(ds)))
    # thrusters
    tn = [str(x) for x in T['tn']]
    tm = np.isin(T['TV'], rows)
    if tm.any():
        TXa = np.array([PL._align(tn, x, lp.thr.in_names) for x in T['TX'][tm]])
        tmu, tsd = lp.thr.predict(TXa)
        dv = dict(zip(rows, dn))
        dt = np.array([dv[v] for v in T['TV'][tm]])
        for c, name in enumerate(PL.THR_TARGETS):
            y = T['TY'][tm, c]
            ok = np.isfinite(y)
            s = PL.bounded_sd(name, tsd[ok, c])
            if gated:
                mm, s = PL.mix_moments(lp.pi('gains', dt[ok]), tmu[ok, c], s, T['TSD'][tm, c][ok])
                tmu = tmu.copy()
                tmu[np.flatnonzero(ok), c] = mm
            res[name] = dict(n=int(ok.sum()), rmse_learned=float(np.sqrt(np.mean((y[ok] - tmu[ok, c]) ** 2))),
                             rmse_default=float(np.sqrt(np.mean(y[ok] ** 2))),
                             mae_learned=float(np.median(np.abs(y[ok] - tmu[ok, c]))),
                             mae_default=float(np.median(np.abs(y[ok]))),
                             cov90_learned=float(np.mean(np.abs(y[ok] - tmu[ok, c]) <= Z90 * s)),
                             cov90_default=float(np.mean(np.abs(y[ok]) <= Z90 * T['TSD'][tm, c][ok])),
                             sd_learned=float(np.median(s)), sd_default=float(np.median(T['TSD'][tm, c][ok])))
    return res


def group_table(res):
    out = {}
    for g, names in list(GROUPS.items()) + [('gains', list(PL.THR_TARGETS))]:
        rr = [res[n] for n in names if n in res]
        if not rr:
            continue
        w = np.array([r['n'] for r in rr], float)

        def avg(k):
            return float(np.sum(w * np.array([r[k] for r in rr])) / w.sum())
        out[g] = dict(n=int(w.sum()), **{k: avg(k) for k in ('rmse_learned', 'rmse_default', 'cov90_learned',
                                                              'cov90_default', 'sd_learned', 'sd_default')})
    return out


def lofo(train_path, test_path, out, members=5, steps=4000, families=FAMILIES, all_too=True):
    """Leave-one-family-out: train on the other five families' training seeds, score on the held-out family's test
    seeds; plus the all-family model on every test seed (in-distribution reference)."""
    D, T = load(train_path), load(test_path)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    allres = {}
    for fam in list(families) + (['ALL'] if all_too else []):
        tr = np.flatnonzero(D['family'] != fam) if fam != 'ALL' else np.arange(len(D['seed']))
        te = np.flatnonzero(T['family'] == fam) if fam != 'ALL' else np.arange(len(T['seed']))
        t = time.time()
        lp = fit_prior(D, tr, members=members, steps=steps)
        lp.save(out / f'prior_{fam}.npz')
        res = accuracy(lp, T, te)
        allres[fam] = dict(per_target=res, groups=group_table(res), seconds=time.time() - t, n_train=len(tr),
                           n_test=len(te))
        if fam == 'ALL':
            for f2 in FAMILIES:
                r2 = accuracy(lp, T, np.flatnonzero(T['family'] == f2))
                allres[f'ALL@{f2}'] = dict(per_target=r2, groups=group_table(r2))
        print(f'{fam}: {time.time() - t:.0f} s', flush=True)
        for g, v in allres[fam]['groups'].items():
            print(f'  {g:10s} n={v["n"]:6d} rmse L {v["rmse_learned"]:.3f} D {v["rmse_default"]:.3f} | cov90 L '
                  f'{v["cov90_learned"]:.2f} D {v["cov90_default"]:.2f} | sd L {v["sd_learned"]:.2f} D '
                  f'{v["sd_default"]:.2f}', flush=True)
        (out / f'lofo_{"_".join(families)}.json').write_text(json.dumps(allres, indent=1))
    return allres


# ============================================================================================ published vehicles
PUBLISHED = ('bluerov2_heavy', 'remus_torpedo', 'owner_cat', 'epsilon_auv')


def published(models_dir=None, out=None):
    """Reality check on the hand-built world vehicles from published / measured coefficient sets (world/vehicles:
    BlueROV2 Heavy = von Benzon 2022, REMUS 100 = Prestero 2001, owner catamaran and Epsilon = owner measurements +
    rules): the learned vs default prior's error and 90 % coverage of the card-form coefficients, the description
    from world.describe (no description errors, no faults). CAVEAT: the generator's families were calibrated on these
    very vehicles (SOURCES §9), so this is a consistency check, not an independent test."""
    from types import SimpleNamespace
    from world import describe as WD, faults as WF, pool as WPO, vehicles as WV
    lp = PL.LearnedPrior.load(Path(models_dir) / 'prior_ALL.npz') if models_dir else PL.get()
    res = {}
    for name in PUBLISHED:
        veh = WV.load(name)
        pool = WPO.preset('pool18')
        spec = WD.describe(veh, pool)
        cfg = SimpleNamespace(veh=veh, pool=pool, spec=spec, gen={'description': {'cg_err': [0.0, 0.0, 0.0]}},
                              faults=lambda *a, **k: WF.Faults())
        tru, L = card_truth(cfg, spec)
        y, yt = targets(spec, tru, L)
        info = {}
        mu, sd = lp.predict(L, spec, info=info)
        rows = {}
        for k, n in enumerate(L.names):
            if n in tru and n not in ('logkf', 'logkr') and np.ndim(tru[n]) == 0:
                t = float(tru[n])
                rows[n] = dict(truth=t, default=float(L.mu[k]), default_sd=float(L.sd[k]), learned=float(mu[k]),
                               learned_sd=float(sd[k]),
                               z_default=float((t - L.mu[k]) / L.sd[k]), z_learned=float((t - mu[k]) / sd[k]))
        for key in ('logkf', 'logkr'):
            s_ = L.sl[key]
            t = np.asarray(tru[key])
            rows[key] = dict(truth=t.tolist(), default=L.mu[s_].tolist(), learned=mu[s_].tolist(),
                             z_default=((t - L.mu[s_]) / L.sd[s_]).tolist(), z_learned=((t - mu[s_]) / sd[s_]).tolist())
        logs = [n for n in rows if n.startswith(('logM', 'logD1', 'logD2'))]
        summ = dict(novelty=info.get('novelty'), pi=info.get('pi'),
                    mae_default=float(np.mean([abs(rows[n]['truth'] - rows[n]['default']) for n in logs])),
                    mae_learned=float(np.mean([abs(rows[n]['truth'] - rows[n]['learned']) for n in logs])),
                    cov90_default=float(np.mean([abs(rows[n]['z_default']) <= Z90 for n in logs])),
                    cov90_learned=float(np.mean([abs(rows[n]['z_learned']) <= Z90 for n in logs])))
        for grp in ('logM', 'logD1', 'logD2'):
            nn = [n for n in logs if n.startswith(grp + '_')]
            summ[f'{grp}_mae'] = (float(np.mean([abs(rows[n]['truth'] - rows[n]['default']) for n in nn])),
                                  float(np.mean([abs(rows[n]['truth'] - rows[n]['learned']) for n in nn])))
        res[name] = dict(summary=summ, rows=rows)
        print(name, {k: (np.round(v, 3).tolist() if isinstance(v, (tuple, list)) else v) for k, v in summ.items()},
              flush=True)
    if out:
        Path(out).write_text(json.dumps(res, indent=1, default=float))
    return res


# ============================================================================================ short data budgets
def cut(log, t0, t1):
    """The log restricted to [t0, t1] (every stream)."""
    from hydroid.log import Log, Stream
    st = {}
    for k, v in log.streams.items():
        m = (v.t >= t0) & (v.t <= t1)
        st[k] = Stream(v.t[m], {f: np.asarray(x)[m] for f, x in v.data.items()})
    return Log(dict(log.meta), st)


def sessions(cfg, sess_dir):
    """(fit log, test log, test truth) of generality's sessions for this config (fit 300 s per-thruster holds, test
    180 s body-axis pilot holds), cached."""
    from bench import generality as GE
    from hydroid.log import Log
    sess_dir = Path(sess_dir)
    sess_dir.mkdir(parents=True, exist_ok=True)
    fp, tp, trp = (sess_dir / f'{cfg.seed}_{k}.npz' for k in ('fit', 'test', 'truth'))
    if not (fp.exists() and tp.exists() and trp.exists()):
        flog, _, _ = GE.session(cfg, GE.FIT_S, cfg.fit_seed, 'holds')
        tlog, ttr, _ = GE.session(cfg, GE.TEST_S, cfg.test_seed, 'pilot')
        flog.save(fp)
        tlog.save(tp)
        np.savez_compressed(trp, **{k: np.asarray(v) for k, v in ttr.items() if np.asarray(v).dtype != object})
    flog, tlog = Log.load(fp), Log.load(tp)
    ttr = dict(np.load(trp, allow_pickle=False))
    return flog, tlog, ttr


def sess_fingerprint(seed, sess_dir):
    """sha1 over the arrays of a config's cached sessions (not the zip bytes, which carry timestamps). The world is
    deterministic per machine but not bit-identical across machines (closed-loop chaos amplifies libm/BLAS ulps), so
    paired cells must come from the same session files; budget_report pairs only matching fingerprints."""
    import hashlib
    h = hashlib.sha1()
    for k in ('fit', 'test', 'truth'):
        with np.load(Path(sess_dir) / f'{seed}_{k}.npz', allow_pickle=False) as z:
            for n in sorted(z.files):
                a = np.ascontiguousarray(z[n])
                h.update(n.encode() + str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
    return h.hexdigest()[:16]


_CODE = []


def code_fingerprint():
    """sha1 over the method and world code (hydroid/, world/, bench/generality.py; .py and data files) of this
    checkout: paired cells must also come from the same code (a box's tree is re-synced by other workers mid-run)."""
    if not _CODE:
        import hashlib
        root = Path(__file__).resolve().parents[1]
        h = hashlib.sha1()
        files = [root / 'bench' / 'generality.py']
        for d in ('hydroid', 'world'):
            files += [f for f in (root / d).rglob('*') if f.is_file() and f.suffix in ('.py', '.json', '.npz', '.yaml')
                      and '__pycache__' not in f.parts]
        for f in sorted(files):
            h.update(str(f.relative_to(root)).encode() + f.read_bytes())
        _CODE.append(h.hexdigest()[:12])
    return _CODE[0]


def _sess_job(args):
    seed, sess_dir, truth = args
    from bench.generality import Config
    try:
        sessions(Config(seed, truth=truth), Path(sess_dir) / (truth or 'fossen'))
        return seed, None
    except Exception:                                  # noqa: BLE001
        return seed, traceback.format_exc()[-800:]


def param_errors(card, tru):
    """|fitted - true| per card coordinate group (log units; whitened groups not scored)."""
    L, th = card.layout, card.theta
    out = {}
    for key in ('logM', 'logD1', 'logD2'):
        e = []
        for k, d in enumerate(L.dofs):
            n = f'{key}_{PL.AX[d]}'
            if n in tru:
                e.append(abs(float(th[L.sl[key]][k]) - float(tru[n])))
        out[key] = float(np.mean(e)) if e else None
    ok = tru['thr_ok']
    for key in ('logkf', 'logkr'):
        v = np.abs(th[L.sl[key]] - tru[key])[ok]
        out[key] = float(np.mean(v)) if len(v) else None
    return out


def prior_arg(variant, family, models_dir):
    if variant == 'default':
        return 'default'
    if variant == 'learned':                          # explicit '#-': every learned group, whatever DEFAULT_EXCLUDE
        return str(Path(models_dir) / 'prior_ALL.npz') + '#-'
    if variant == 'lofo':
        return str(Path(models_dir) / f'prior_{family}.npz') + '#-'
    if variant == 'learned_nomass':
        return str(Path(models_dir) / 'prior_ALL.npz') + '#-logM,Mc'
    if variant == 'lofo_nomass':
        return str(Path(models_dir) / f'prior_{family}.npz') + '#-logM,Mc'
    raise ValueError(variant)


def budget_one(seed, T, variant, out, models_dir, sess_dir, truth=None, pem=True):
    """One (config, budget, prior) cell: the check, EE and PEM (warm from that EE) on the first T s of the fit
    session with the given prior; scored on the held-out test session (free runs every 5 s, 1/3/10 s)."""
    from bench import generality as GE
    from hydroid import check as CK
    from hydroid.est import dataset as D, fit as F, pem as PEM
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'{truth or "fossen"}_{seed}_{int(T)}_{variant}.json'
    if path.exists():
        return json.loads(path.read_text())
    T0 = time.time()
    cfg = GE.Config(seed, truth=truth)
    rec = dict(seed=seed, T=T, variant=variant, truth=truth or 'fossen', family=cfg.gen['family'],
               layout=cfg.gen.get('layout', ''), status={}, seconds={}, errors={})
    flog, tlog, ttr = sessions(cfg, Path(sess_dir) / (truth or 'fossen'))
    rec['sess'] = sess_fingerprint(seed, Path(sess_dir) / (truth or 'fossen'))
    rec['code'] = code_fingerprint()
    a, b = flog.span()
    t1 = min(a + 3.0 + float(T), b - 0.5)
    fl = cut(flog, a, t1 + 0.5)
    prior = prior_arg(variant, cfg.gen['family'], models_dir)
    spec_c = cfg.spec
    try:
        res = CK.thrusters(fl, cfg.spec)
        spec_c, acts = GE.corrected_spec(cfg.spec, res)
        rec['check_actions'] = acts
    except Exception:                                  # noqa: BLE001
        rec['errors']['check'] = traceback.format_exc()[-1500:]
    tru = None
    if (truth or 'fossen') == 'fossen':
        try:
            tru, _ = card_truth(cfg, spec_c)
        except Exception:                              # noqa: BLE001
            rec['errors']['truth'] = traceback.format_exc()[-1500:]
    models = []
    pc = SX.Card.prior(spec_c)
    if prior != 'default':
        PL.apply(pc, spec_c, prior)
    models.append(GE.CardRun(pc, spec_c, 'prior'))
    if tru is not None:
        rec['err_prior'] = param_errors(pc, tru)
    t = time.time()
    ee = None
    try:
        ee = F.fit(D.build(fl), spec_c, actuator='thrusters', prior=prior)
        models.append(GE.EE6(ee.physical(), ee.current, 'ee', cfg.veh.n_thr))
        rec['status']['ee'] = 'ok'
    except Exception:                                  # noqa: BLE001
        rec['status']['ee'] = 'crash'
        rec['errors']['ee'] = traceback.format_exc()[-1500:]
    rec['seconds']['ee'] = time.time() - t
    if pem and ee is not None and not cfg.veh.n_srv:
        t = time.time()
        r_imu = np.asarray(GE.suite_for(cfg.prof).spec('imu').sensor.mount.lever, float) - np.asarray(
            cfg.veh.r_g, float).round(2)
        try:
            fp = PEM.fit(fl, spec_c, [(a + 3.0, t1)], pose_stream='odom', r_imu=r_imu, theta0=ee.physical(),
                         prior=prior, **GE.PEM_KW)
            models.append(GE.CardRun(fp.card, spec_c, 'pem'))
            rec['status']['pem'] = 'ok'
            rec['pem_info'] = dict(iters=fp.iters, ok=fp.card.info.get('ok'), warnings=fp.card.info.get('warnings'))
            if tru is not None:
                rec['err_pem'] = param_errors(fp.card, tru)
        except Exception:                              # noqa: BLE001
            rec['status']['pem'] = 'crash'
            rec['errors']['pem'] = traceback.format_exc()[-2000:]
        rec['seconds']['pem'] = time.time() - t
    else:
        rec['status']['pem'] = 'skipped' if not cfg.veh.n_srv else 'unsupported'
    sc, _, _ = GE.score(models, tlog, ttr, cfg.sub)
    rec['score'] = {m: {str(h): v for h, v in d.items()} for m, d in sc.items()}
    rec['seconds']['total'] = time.time() - T0
    path.write_text(json.dumps(rec, indent=1, default=float))
    return rec


def budget_report(out, truth='fossen', variants=('default', 'learned', 'lofo'), md=None):
    """Table: per budget x model (prior/ee/pem) x variant: mean and median 10 s position / yaw error over configs that
    have every variant, paired wins vs default, per family medians, and parameter errors vs truth."""
    recs = [json.loads(f.read_text()) for f in Path(out).glob(f'{truth}_*.json')]
    by = {}
    for r in recs:
        by.setdefault((r['seed'], r['T']), {})[r['variant']] = r
    unpaired = 0
    for k, v in by.items():                            # pair only cells scored on the same session data and code
        if 'default' not in v:
            continue
        ref = v['default']
        for var in [x for x in v if x != 'default']:
            if (v[var].get('sess'), v[var].get('code')) != (ref.get('sess'), ref.get('code')):
                del v[var]
                unpaired += 1
    L = [f'# G1 budget results ({truth} truth), {out}', '',
         f'({unpaired} cells dropped: session or code fingerprint differs from the default cell; cells without one pair '
         f'only with unstamped defaults, i.e. same-box runs)', '']
    for T in sorted({k[1] for k in by}):
        cells = {k: v for k, v in by.items() if k[1] == T and all(x in v for x in variants)}
        L.append(f'## T = {T:g} s ({len(cells)} configs with all of {variants})')
        L.append('| model | variant | 10 s pos mean | median | yaw mean | wins vs default (pos) | n |')
        L.append('|---|---|---|---|---|---|---|')
        for m in ('prior', 'ee', 'pem'):
            base = {k: v['default']['score'].get(m, {}).get('10.0', {}).get('pos', np.nan) for k, v in cells.items()}
            for var in variants:
                pos = np.array([v[var]['score'].get(m, {}).get('10.0', {}).get('pos', np.nan) for v in cells.values()])
                yaw = np.array([v[var]['score'].get(m, {}).get('10.0', {}).get('yaw', np.nan) for v in cells.values()])
                b0 = np.array([base[k] for k in cells])
                ok = np.isfinite(pos) & np.isfinite(b0)
                if not np.isfinite(pos).any():
                    continue
                w = int(np.sum(pos[ok] < 0.95 * b0[ok])), int(np.sum(pos[ok] > 1.05 * b0[ok]))
                L.append(f'| {m} | {var} | {np.nanmean(pos):.3f} | {np.nanmedian(pos):.3f} | {np.nanmean(yaw):.3f} | '
                         f'{w[0]} better / {w[1]} worse (5 %) | {int(np.isfinite(pos).sum())} |')
        L.append('')
        L.append('per family, PEM (EE where PEM is unsupported) median 10 s pos: ' + ', '.join(variants))
        fams = sorted({v['default']['family'] for v in cells.values()})
        for fam in fams:
            row = []
            for var in variants:
                xs = []
                for v in cells.values():
                    if v['default']['family'] != fam:
                        continue
                    sc = v[var]['score']
                    xs.append(sc.get('pem', sc.get('ee', {})).get('10.0', {}).get('pos', np.nan))
                row.append(f'{np.nanmedian(xs):.3f}' if np.isfinite(xs).any() else 'nan')
            L.append(f'- {fam}: ' + ' / '.join(row))
        for key in ('err_prior', 'err_pem'):
            row = []
            for var in variants:
                e = [v[var].get(key) for v in cells.values() if v[var].get(key)]
                if e:
                    row.append(var + ' ' + ' '.join(f'{g} {np.nanmean([x[g] for x in e if x[g] is not None]):.2f}'
                                                    for g in ('logM', 'logD1', 'logD2', 'logkf')))
            if row:
                L.append(f'- {key} (mean |log error| vs truth): ' + '; '.join(row))
        L.append('')
    txt = '\n'.join(L)
    if md:
        Path(md).write_text(txt)
    print(txt)
    return txt


def _budget_job(args):
    try:
        return budget_one(*args)
    except Exception:                                  # noqa: BLE001
        return dict(args=[str(x) for x in args], error=traceback.format_exc()[-1500:])


def budget(seeds, budgets, variants, out, models_dir, jobs=4, truth=None, pem=True, reverse=False):
    from multiprocessing import Pool
    out = Path(out)
    sess_dir = out / 'sess'
    with Pool(jobs, maxtasksperchild=1) as p:
        for seed, err in p.imap_unordered(_sess_job, [(s, str(sess_dir), truth) for s in seeds]):
            if err:
                print(f'session {seed} failed: {err}', flush=True)
    sub = {s: (s % 6) >= 2 for s in seeds}             # generate.family_of: submerged families are slower: first
    cells = [(s, T, v, str(out), str(models_dir), str(sess_dir), truth, pem) for T in sorted(budgets, reverse=True)
             for s in seeds for v in variants]
    cells.sort(key=lambda c: (not sub[c[0]], -c[1]))
    if reverse:                                        # a second box working the same list from the other end
        cells = cells[::-1]
    t = time.time()
    with Pool(jobs, maxtasksperchild=1) as p:
        for i, r in enumerate(p.imap_unordered(_budget_job, cells)):
            if 'error' in r:
                print(f'[{time.time() - t:6.0f}s] FAIL {r["args"][:3]}: {r["error"][-300:]}', flush=True)
            else:
                s10 = {m: round(v['10.0']['pos'], 3) for m, v in r['score'].items()}
                print(f'[{time.time() - t:6.0f}s] {i + 1}/{len(cells)} {r["seed"]} {r["family"]} T={r["T"]} '
                      f'{r["variant"]}: 10 s pos {s10} ({r["seconds"]["total"]:.0f} s)', flush=True)


# ============================================================================================ real platforms
def _with_prior(prior):
    """Context manager: hydroid.est.pem.fit with ``prior`` injected (for harnesses that call it internally)."""
    import contextlib
    from hydroid.est import pem as PEM

    @contextlib.contextmanager
    def cm():
        orig = PEM.fit

        def f(*a, **k):
            k.setdefault('prior', prior)
            return orig(*a, **k)
        PEM.fit = f
        try:
            yield
        finally:
            PEM.fit = orig
    return cm()


def real_prior(variant, model_path=None):
    if variant == 'default':
        return 'default'
    base = str(model_path or PL.DEFAULT_PATH)
    return base + ('#-logM,Mc' if variant == 'learned_nomass' else '#-')


def d2_cell(ds, variant, minutes, out, model_path=None, maxiter=300):
    """D2 (KTH Marinarium BlueROV2 Heavy, public): bench.hydroid_d2's split (train 80 %, test 20 %), EE on the first
    ``minutes`` of the train part (all of it if minutes is None) and the product PEM (multistep h = 2 s, the D2 harness
    setting) on ``minutes`` of evenly spread 20 s windows; prior 'default' or 'learned'. Scored by the harness's 1/10/100
    step endpoint RMSE (x0 causal) on the test part."""
    from bench import d2_protocol as D2P, hydroid_d2 as HD, hydroid_rov as HR
    from hydroid.est import dataset as DS, fit as F
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f'{ds}_{variant}_{minutes if minutes else "all"}'
    path = out / f'd2_{tag}.json'
    if path.exists():
        return json.loads(path.read_text())
    prior = real_prior(variant, model_path)
    sp = HR.d2_spec()
    t, X, U, s = HD.load(ds)
    Xtr, Xte, Ute = X[:s], X[s:], U[s:]
    log = HD.train_log(t, X, U, None, s)
    a_, b_ = log.span()
    rec = dict(dataset=ds, variant=variant, minutes=minutes, seconds={}, errors={})
    ee_log = cut(log, a_, a_ + 60.0 * minutes) if minutes else log
    tic = time.time()
    models = []
    pc = SX.Card.prior(sp, dofs=SX.SUBMERGED)
    if prior != 'default':
        PL.apply(pc, sp, prior)
        rec['prior_info'] = pc.info.get('prior')
    models.append(HR.D2Model(HR.CardSim(pc, sp), 'prior'))
    try:
        f = F.fit(DS.build(ee_log, dt=0.05), sp, actuator='thrusters', prior=prior)
        models.append(HR.D2Model(HR.ProductSim(f), 'ee'))
    except Exception:                                  # noqa: BLE001
        rec['errors']['ee'] = traceback.format_exc()[-1500:]
    rec['seconds']['ee'] = time.time() - tic
    tic = time.time()
    try:
        with _with_prior(prior):
            card, info = HR.pem_fit(log, sp, HD.windows(a_, b_, minutes or 3.0), dt=0.02, chunk_s=20.0,
                                    use_imu=False, maxiter=maxiter, multistep=dict(h=2.0), verbose=False)
        models.append(HR.D2Model(HR.CardSim(card, sp), 'pem'))
        rec['pem'] = dict(iters=info['iters'], message=str(info['message']), used=info['used'],
                          prior=card.info.get('prior'), summary={k: [float(x) for x in v]
                                                                 for k, v in card.summary().items()})
    except Exception:                                  # noqa: BLE001
        rec['errors']['pem'] = traceback.format_exc()[-2000:]
    rec['seconds']['pem'] = time.time() - tic
    rows = HD.score(ds, models, Xtr, Xte, Ute)
    rec['rows'] = [r for r in rows if r['metric'] in ('rmse12_raw_x0causal', 'rmse6_pose_raw_x0causal',
                                                       'rmse12_unitnorm_x0causal', 'n_diverged_x0causal',
                                                       'rmse12_raw_x0causal_holdfill')]
    path.write_text(json.dumps(rec, indent=1, default=float))
    return rec


def _d2_job(args):
    try:
        return d2_cell(*args)
    except Exception:                                  # noqa: BLE001
        return dict(args=[str(x) for x in args], error=traceback.format_exc()[-1500:])


# ============================================================================================ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('gen')
    p.add_argument('--seeds', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--jobs', type=int, default=4)
    p = sub.add_parser('train')
    p.add_argument('--data', required=True)
    p.add_argument('--out', default=str(PL.DEFAULT_PATH))
    p.add_argument('--members', type=int, default=5)
    p.add_argument('--steps', type=int, default=4000)
    p.add_argument('--test')
    p = sub.add_parser('lofo')
    p.add_argument('--data', required=True)
    p.add_argument('--test', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--members', type=int, default=5)
    p.add_argument('--steps', type=int, default=4000)
    p.add_argument('--families', nargs='+', default=list(FAMILIES))
    p.add_argument('--no-all', action='store_true')
    p = sub.add_parser('budget')
    p.add_argument('--seeds', required=True)
    p.add_argument('--budgets', nargs='+', type=float, default=[60, 120, 300])
    p.add_argument('--variants', nargs='+', default=['default', 'learned', 'lofo'])
    p.add_argument('--out', required=True)
    p.add_argument('--models', required=True, help='dir with prior_ALL.npz and prior_<family>.npz (lofo)')
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--truth', default=None, choices=(None, 'fossen', 'indep'))
    p.add_argument('--no-pem', action='store_true')
    p.add_argument('--reverse', action='store_true')
    p = sub.add_parser('train-excl')
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--excl', nargs='*', default=[])
    p.add_argument('--members', type=int, default=5)
    p.add_argument('--steps', type=int, default=4000)
    p = sub.add_parser('gate')
    p.add_argument('--data', required=True)
    p.add_argument('--models', required=True)
    p.add_argument('--test')
    p = sub.add_parser('d2')
    p.add_argument('--datasets', nargs='+', default=['2025_10_30', '2025_11_06_manual', '2025_11_06_stabilized'])
    p.add_argument('--variants', nargs='+', default=['default', 'learned'])
    p.add_argument('--minutes', nargs='+', type=float, default=[3.0, 1.0])
    p.add_argument('--model', default=None)
    p.add_argument('--out', required=True)
    p.add_argument('--jobs', type=int, default=4)
    p = sub.add_parser('published')
    p.add_argument('--models', default=None)
    p.add_argument('--out', default=None)
    p = sub.add_parser('stamp', help='write the session fingerprint of this box\'s cache into cells lacking one')
    p.add_argument('--out', required=True)
    p.add_argument('--truth', default='fossen')
    p = sub.add_parser('report')
    p.add_argument('--out', required=True)
    p.add_argument('--truth', default='fossen')
    p.add_argument('--variants', nargs='+', default=['default', 'learned', 'lofo'])
    p.add_argument('--md', default=None)
    a = ap.parse_args(argv)
    if a.cmd == 'stamp':
        fp = {}
        for f in sorted(Path(a.out).glob(f'{a.truth}_*.json')):
            r = json.loads(f.read_text())
            if 'sess' not in r:
                if r['seed'] not in fp:
                    fp[r['seed']] = sess_fingerprint(r['seed'], Path(a.out) / 'sess' / a.truth)
                r['sess'] = fp[r['seed']]
                f.write_text(json.dumps(r, indent=1, default=float))
        print('stamped', len(fp), 'configs')
    elif a.cmd == 'report':
        budget_report(a.out, a.truth, tuple(a.variants), a.md)
    elif a.cmd == 'published':
        published(a.models, a.out)
    elif a.cmd == 'd2':
        from multiprocessing import Pool
        cells = [(ds, v, m, a.out, a.model) for m in a.minutes for ds in a.datasets for v in a.variants]
        with Pool(a.jobs, maxtasksperchild=1) as pool:
            for r in pool.imap_unordered(_d2_job, cells):
                if 'error' in r:
                    print('FAIL', r['args'][:3], r['error'][-400:], flush=True)
                else:
                    print(r['dataset'], r['variant'], r['minutes'], {(x['model'], x['horizon']): x['value'] for x in
                          r['rows'] if x['metric'] == 'rmse12_raw_x0causal'}, r['errors'].keys(), flush=True)
    elif a.cmd == 'train-excl':
        print(train_excl(load(a.data), a.excl, a.out, a.members, a.steps))
    elif a.cmd == 'gate':
        gate(a.data, a.models)
        if a.test:
            r = lofo_eval(a.test, a.models, Path(a.models) / 'lofo_eval.json')
            for k, v in r.items():
                for g, x in v['gated'].items():
                    u = v['ungated'][g]
                    print(f"{k:16s} {g:9s} rmse gated {x['rmse_learned']:.3f} ungated {u['rmse_learned']:.3f} "
                          f"default {x['rmse_default']:.3f} | cov90 gated {x['cov90_learned']:.2f} ungated "
                          f"{u['cov90_learned']:.2f} default {x['cov90_default']:.2f}", flush=True)
    elif a.cmd == 'budget':
        sd = _seeds(a.seeds)
        assert not any(5000 <= s <= 5059 for s in sd), 'reserved final configs'
        budget(sd, a.budgets, a.variants, a.out, a.models, a.jobs, a.truth, not a.no_pem, a.reverse)
    elif a.cmd == 'gen':
        sd = _seeds(a.seeds)
        assert not any(5000 <= s <= 5059 for s in sd), 'reserved final configs'
        gen(sd, a.out, a.jobs)
    elif a.cmd == 'train':
        D = load(a.data)
        lp = fit_prior(D, members=a.members, steps=a.steps, verbose=True)
        lp.save(a.out)
        print(lp.meta)
        if a.test:
            for g, v in group_table(accuracy(lp, load(a.test))).items():
                print(g, {k: round(x, 3) for k, x in v.items()})
    elif a.cmd == 'lofo':
        lofo(a.data, a.test, a.out, a.members, a.steps, a.families, not a.no_all)


if __name__ == '__main__':
    main()
