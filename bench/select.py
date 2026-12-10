"""G2 bench: fit-structure selection (hydroid.est.select) on generated vehicles, the independent-truth tier and real
data. SYSTEM §9.

Per generated configuration (bench.generality.Config: family x layout x faults x description errors; dev configs
40000+): the fit session (300 s per-thruster holds) and the held-out test session (180 s pilot), the setup check's
corrected description, quality labels, the product EE fit, then hydroid.est.select.verify over every candidate with
refit='all' (every candidate refitted on the whole fit session). Recorded:
  - context features (hydroid.est.select.context, no truth),
  - per candidate: the in-session held-back score (split fit vs measured pose), the held-back end points (for
    offline stacks over subsets), fit wall times (split and refit),
  - per candidate: the TEST-session error vs world truth (bench.generality.score: 10 s displacement in the start
    heading frame, yaw) and the per-window displacements (for offline stacks), plus verify's own choice.
Then ``analyze`` compares (a) the hand rules (surface: pem6; submerged: ee), (b) verification over all candidates,
(c) the learned proposal's top-k + verification (leave-one-family-out), (d) the best-on-average fixed candidate
(chosen on the training families), and the oracle-best candidate (truth).

    python -m bench.select one --seed 40000 [--truth indep]
    python -m bench.select run --seeds 40000-40099 --jobs 20 --cores-per-job 1
    python -m bench.select analyze --dirs DIR [DIR ...]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get('HYDROID_SELECT_OUT', '~/.cache/hydroid-runs/2026-12/select')).expanduser()
H = 10.0


class Named:
    def __init__(self, run, name):
        self._run, self.name = run, name

    def run(self, a_hist, dt, P, eta0, nu0):
        return self._run.run(a_hist, dt, P, eta0, nu0)


def _local_disp(eta0, eta, tr, od_t, k, dt=0.02, h=H):
    """Per window: predicted displacement in the model's start-heading frame (dx, dy, dz, dyaw) and truth's in
    truth's start-heading frame (as bench.generality.score)."""
    tt = tr['t']
    tpos = tr['pos']
    tyaw = np.unwrap(tr['rpy'][:, 2])
    i = int(round(h / dt))
    B = len(eta0)
    pm, pt = np.full((B, 4), np.nan), np.full((B, 4), np.nan)
    for b in range(B):
        j0 = int(np.searchsorted(tt, od_t[k[b]]))
        j = int(np.searchsorted(tt, od_t[k[b]] + h))
        if j >= len(tt) or i >= eta.shape[1]:
            continue
        psi_m, psi_t = eta0[b, 5], tyaw[j0]
        dm = eta[b, i, :2] - eta0[b, :2]
        dtr = tpos[j, :2] - tpos[j0, :2]
        cm, sm, ct, st = math.cos(-psi_m), math.sin(-psi_m), math.cos(-psi_t), math.sin(-psi_t)
        pm[b] = [cm * dm[0] - sm * dm[1], sm * dm[0] + cm * dm[1], eta[b, i, 2] - eta0[b, 2], eta[b, i, 5] - eta0[b, 5]]
        pt[b] = [ct * dtr[0] - st * dtr[1], st * dtr[0] + ct * dtr[1], tpos[j, 2] - tpos[j0, 2], tyaw[j] - tyaw[j0]]
    return pm, pt


def _r(x, n=4):
    x = np.asarray(x, float)
    return np.where(np.isfinite(x), np.round(x, n), np.nan).tolist()


def one(seed, truth='fossen', out=OUT, sub6=False, maxiter=200, verbose=True, knobs='all', strong=False, fit_s=None,
        priors=False, envelope=False, only=None):
    from bench import generality as G
    from bench import epsilon_scoring as ES
    from hydroid import check as CK, quality as Q
    from hydroid.est import dataset as D, fit as F, select as SEL
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'sel_{seed}.json'
    T0 = time.time()
    SEL.PRIOR_CANDIDATES, SEL.ENVELOPE_HOLD = bool(priors), bool(envelope)
    SEL.STATICS_CANDIDATE = bool(priors)
    rec = dict(seed=int(seed), truth=truth, status='start', priors=bool(priors), envelope=bool(envelope))

    def say(m):
        if verbose:
            print(f'[{seed} {time.time() - T0:7.1f}s] {m}', flush=True)

    def save():
        path.write_text(json.dumps(rec, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))
    overrides = G.STRONG if strong else None
    cfg = G.Config(seed, truth=truth, knobs=knobs, overrides=overrides)
    rec.update(cfg.summary, family=cfg.gen['family'], layout=cfg.gen['layout'], sub=cfg.sub, pool=cfg.pool.name)
    say(cfg.summary)
    t = time.time()
    rec['fit_s'] = float(fit_s or G.FIT_S)
    flog, ftr, famp = G.session(cfg, float(fit_s or G.FIT_S), cfg.fit_seed, 'holds')
    tlog, ttr, tamp = G.session(cfg, G.TEST_S, cfg.test_seed, 'pilot')
    rec['sim_s'] = round(time.time() - t, 1)
    spec = cfg.spec
    try:
        res = CK.thrusters(flog, cfg.spec)
        spec, acts = G.corrected_spec(cfg.spec, res)
        rec['check_actions'] = acts
    except Exception as e:
        rec['check_error'] = f'{type(e).__name__}: {e}'
    try:
        labels = Q.label(flog, spec)
    except Exception as e:
        labels = None
        rec['labels_error'] = f'{type(e).__name__}: {e}'
    t = time.time()
    ee = None
    try:
        ee = F.fit(D.build(flog, labels=labels), spec, actuator='auto')
    except Exception as e:
        rec['ee_error'] = f'{type(e).__name__}: {e}'
    rec['ee_s'] = round(time.time() - t, 2)
    rec['context'] = SEL.context(flog, spec, labels, ee)
    cands = [c for c in SEL.available(spec, flog, allow_6dof=sub6) if not only or c.name in only]
    rec['candidates'] = [c.name for c in cands]
    say(f'candidates {rec["candidates"]}')
    save()
    t = time.time()
    sel = SEL.verify(flog, spec, labels, ee=ee, cands=cands, refit='all', maxiter=maxiter, say=say)
    rec['verify_s'] = round(time.time() - t, 1)
    rec['selection'] = sel.info
    if sel.held is not None and sel.held_pred:
        w = sel.held
        rec['held'] = dict(block=w.block.tolist(), r0=_r(w.r0), y=_r(w.y[H]), eta0=_r(w.eta0[:, [0, 1, 2, 5]]),
                           pred={k: _r(v) for k, v in sel.held_pred.items()})
    say(f'verify {sel.mode} {sel.winner} {sel.weights} ({rec["verify_s"]:.0f} s)')
    save()
    # ---- truth scoring on the test session
    models = [ES.Zero(), ES.ConstVel()]
    for c in cands:
        f = sel.fits.get(c.name)
        if f is not None:
            models.append(Named(SEL.runner(c, f, spec), c.name))
    if sel.mode != 'none':
        p = sel.predictor(spec)
        if p is not None:
            models.append(Named(p, 'verify'))
    keep = {}
    t = time.time()
    sc, per, t0s = G.score(models, tlog, ttr, cfg.sub, keep=keep)
    rec['score_s'] = round(time.time() - t, 1)
    rec['test'] = {m: {str(h): v for h, v in d.items()} for m, d in sc.items()}
    od = tlog['odom']
    k = np.clip(np.searchsorted(od.t, t0s), 0, len(od.t) - 1)
    disp, truth_d = {}, None
    for m, (eta0, eta) in keep.items():
        pm, pt = _local_disp(eta0, eta, ttr, od.t, k)
        disp[m] = _r(pm)
        truth_d = pt
    rec['test_disp'] = disp
    rec['test_truth'] = _r(truth_d) if truth_d is not None else None
    rec['test_r0'] = _r(np.abs(np.asarray(od['ang'], float)[k, 2]))
    rec['status'] = 'ok'
    rec['total_s'] = round(time.time() - T0, 1)
    for m, d in sc.items():
        say(f'  {m:14s} pos10 {d[10.0]["pos"]:.3f} yaw10 {d[10.0]["yaw"]:.3f}')
    save()
    return rec


# ============================================================================================ batch
def _seeds(s):
    out = []
    for part in str(s).split(','):
        if '-' in part:
            a, b = part.split('-')
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def run_many(seeds, jobs, out, cores_per_job=1, first_core=0, timeout=7200, extra=()):
    """One process per seed, ``jobs`` at a time, each pinned to ``cores_per_job`` cores (taskset) with single-thread
    XLA/BLAS."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(cores_per_job), OPENBLAS_NUM_THREADS=str(cores_per_job),
               MKL_NUM_THREADS=str(cores_per_job), JAX_PLATFORMS='cpu',
               XLA_FLAGS=f'--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads={cores_per_job}')
    todo = [s for s in seeds if not (out / f'sel_{s}.json').exists()
            or json.loads((out / f'sel_{s}.json').read_text()).get('status') != 'ok']
    running = {}
    free = list(range(jobs))
    while todo or running:
        while todo and free:
            s = todo.pop(0)
            slot = free.pop(0)
            c0 = first_core + slot * cores_per_job
            cores = f'{c0}-{c0 + cores_per_job - 1}'
            cmd = ['taskset', '-c', cores, sys.executable, '-m', 'bench.select', 'one', '--seed', str(s),
                   '--out', str(out)] + list(extra)
            fh = open(out / f'sel_{s}.log', 'w')
            running[s] = (subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=ROOT), slot,
                          time.time(), fh)
        time.sleep(2)
        for s in list(running):
            p, slot, t0, fh = running[s]
            if p.poll() is not None or time.time() - t0 > timeout:
                if p.poll() is None:
                    p.kill()
                fh.close()
                free.append(slot)
                del running[s]

# ============================================================================================ analysis
RULES_SURFACE, RULES_SUB = 'pem6', 'ee'


def load(dirs):
    recs = []
    for d in dirs:
        for f in sorted(Path(d).glob('sel_*.json')):
            try:
                r = json.loads(f.read_text())
            except json.JSONDecodeError:
                continue
            if r.get('status') == 'ok' and r.get('test_truth') is not None:
                r['_dir'] = str(d)
                recs.append(r)
    return recs


def _test_err(r, weights, regime=None):
    """Mean test 10 s position error of a weighted combination of candidates' free runs (offline, from the stored
    per-window displacements; 3-D for submerged, horizontal for surface: as bench.generality.score)."""
    T = np.asarray(r['test_truth'], float)
    D = {n: np.asarray(r['test_disp'][n], float) for n in weights if n in r['test_disp']}
    if len(D) != len(weights):
        return np.nan
    names = list(D)
    if regime is None:
        W = np.array([[weights[n] for n in names]] * len(T))
    else:
        hi = np.asarray(r['test_r0'], float) > regime['threshold']
        wl = np.array([regime['low'].get(n, 0.0) for n in names])
        wh = np.array([regime['high'].get(n, 0.0) for n in names])
        W = np.where(hi[:, None], wh[None], wl[None])
    W = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
    P = np.einsum('bc,cbd->bd', W, np.stack([D[n] for n in names]))
    e = (P[:, :2] - T[:, :2]) ** 2
    e = e.sum(axis=1) + ((P[:, 2] - T[:, 2]) ** 2 if r.get('sub') else 0.0)
    e = np.sqrt(e)
    return float(np.nanmean(e)) if np.isfinite(e).any() else np.nan


def cand_errs(r):
    """{candidate: offline test error} for candidates with a full set of finite test windows."""
    out = {}
    T = np.asarray(r['test_truth'], float)
    ok_t = np.all(np.isfinite(T[:, :2]), axis=1)
    for n in r.get('candidates', []):
        d = r['test_disp'].get(n)
        if d is None:
            continue
        d = np.asarray(d, float)
        if not np.all(np.isfinite(d[ok_t, :2])):
            continue
        out[n] = _test_err(r, {n: 1.0})
    return out


def held(r, names):
    """The in-session held-back data restricted to ``names``: (E (B, C), Pend (B, C, d), y, block, r0)."""
    h = r.get('held')
    if not h:
        return None
    y = np.asarray(h['y'], float)
    sub = bool(r.get('sub'))
    d = 3 if sub else 2
    Pend = np.stack([np.asarray(h['pred'][n], float)[:, :d] for n in names], axis=1)
    E = np.linalg.norm(Pend - y[:, None, :d], axis=2)
    rows = np.all(np.isfinite(y[:, :d]), axis=1)
    return E[rows], Pend[rows], y[rows, :d], np.asarray(h['block'])[rows], np.asarray(h['r0'], float)[rows]


def verify_offline(r, names, stack=True, regime=True, shrink=None, default=None):
    """hydroid.est.select.choose on the stored held-back predictions of ``names`` -> (test error, choice)."""
    from hydroid.est import select as SEL
    names = [n for n in names if n in (r.get('held') or {}).get('pred', {})]
    if not names:
        return np.nan, None
    hh = held(r, names)
    if hh is None or len(hh[0]) < SEL.MIN_ANCHORS:
        return np.nan, None
    E, Pend, y, blk, r0 = hh
    thr = (r['selection'].get('regime') or {}).get('threshold') if r['selection'].get('regime') else None
    if thr is None:
        thr = r['selection'].get('regime_threshold')
    if thr is None and len(r0):                    # older records: REGIME_R x p90 of the held-back |r0|
        thr = max(0.1, SEL.REGIME_R * float(np.percentile(r0, 90)))
    ch = SEL.choose(names, E, Pend, y, blk, r0, bool(r.get('sub')), r_thr=thr, stack=stack,
                    regime=regime and thr is not None, default=default or rules_of(r, cand_errs(r)), shrink=shrink)
    if ch['winner'] is None:
        return np.nan, ch
    if ch['mode'] == 'regime':
        return _test_err(r, {n: 1.0 for n in set(ch['regime']['low']) | set(ch['regime']['high'])}, ch['regime']), ch
    return _test_err(r, ch['weights']), ch


def rules_of(r, errs):
    want = RULES_SUB if r.get('sub') else RULES_SURFACE
    sc = r['selection'].get('scores', {}).get(want, {})
    if want in errs and 'error' not in sc and not (r['selection'].get('refit_errors') or {}).get(want):
        return want
    return 'ee'


def ctx_of(r):
    """Context + the first stage's EE held-back scores (as the product's learned mode computes them)."""
    from hydroid.est import select as SEL
    cx = dict(r['context'])
    sc = {n: v for n, v in r['selection'].get('scores', {}).items() if n in SEL.EE_FIRST}
    cx.update(SEL.holdout_features(sc))
    h = r.get('held')
    if h and 'ee' in sc and 'pos10' in sc['ee']:
        y, e0 = np.asarray(h['y'], float), np.asarray(h['eta0'], float)
        d = np.linalg.norm(y[:, :2] - e0[:, :2], axis=1)
        cx['ho_ee_over_motion'] = float(sc['ee']['pos10']) / max(float(np.nanmean(d)), 1e-3)
    return cx


def _gbr():
    from sklearn.ensemble import GradientBoostingRegressor
    return GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8,
                                     min_samples_leaf=5, random_state=0)


def train_proposal(recs, features=None):
    """Per candidate: a boosted ensemble from context to log(test error / EE test error). Returns the exported
    model dict (hydroid.est.select.Proposal format) and the fitted sklearn models."""
    from hydroid.est import select as SEL
    feats = list(features or SEL.FEATURES)
    X, Y = [], []
    for r in recs:
        e = cand_errs(r)
        if 'ee' not in e or not np.isfinite(e['ee']) or e['ee'] <= 0:
            continue
        cx = ctx_of(r)
        X.append([float(cx.get(k, np.nan)) if cx.get(k) is not None else np.nan for k in feats])
        Y.append({n: math.log(max(v, 1e-6) / e['ee']) for n, v in e.items() if np.isfinite(v)})
    X = np.array(X, float)
    fill = np.nanmedian(X, axis=0) if len(X) else np.zeros(len(feats))
    fill = np.where(np.isfinite(fill), fill, 0.0)
    Xf = np.where(np.isfinite(X), X, fill)
    models, skl = {}, {}
    names = sorted({n for y in Y for n in y})
    for n in names:
        idx = [i for i, y in enumerate(Y) if n in y]
        if len(idx) < 20:
            continue
        yy = np.array([Y[i][n] for i in idx])
        g = _gbr().fit(Xf[idx], yy)
        skl[n] = g
        trees = []
        for est in g.estimators_[:, 0]:
            t = est.tree_
            trees.append(dict(l=t.children_left.tolist(), r=t.children_right.tolist(), f=t.feature.tolist(),
                              t=[round(float(x), 8) for x in t.threshold], v=[round(float(x), 8) for x in
                                                                               t.value[:, 0, 0]]))
        init = float(g.init_.constant_[0][0]) if hasattr(g.init_, 'constant_') else float(np.mean(yy))
        models[n] = dict(init=init, lr=float(g.learning_rate), trees=trees, n=len(idx))
    return dict(features=feats, fill=fill.tolist(), models=models, target='log(test err / ee test err)'), skl


def evaluate(recs, k=2, fam_key='family', train_recs=None):
    """Leave-one-family-out comparison. Per session: rules, verify (as run), verify offline over all, learned top-k +
    verify, fixed best-on-average, oracle. Returns rows (one per session) with errors and wall-time estimates."""
    from hydroid.est import select as SEL
    fams = sorted({r[fam_key] for r in recs}) if train_recs is None else ['(external train set)']
    rows = []
    for fam in fams:
        if train_recs is None:                 # leave one family out
            train = [r for r in recs if r[fam_key] != fam]
            test = [r for r in recs if r[fam_key] == fam]
        else:                                  # proposal and fixed choice from another set (zero-shot transfer)
            train, test = train_recs, recs
        model, _ = train_proposal(train)
        prop = SEL.Proposal(model)
        # fixed best-on-average on the training families: mean log(err / rules err), unavailable -> rules
        def fixed_for(sub):
            tr = [r for r in train if bool(r.get('sub')) == sub]
            cn = sorted({n for r in tr for n in cand_errs(r)})
            score = {}
            for n in cn:
                v = []
                for r in tr:
                    e = cand_errs(r)
                    ru = e.get(rules_of(r, e))
                    if ru is None or not np.isfinite(ru):
                        continue
                    v.append(math.log(max(e.get(n, ru), 1e-6) / max(ru, 1e-6)))
                score[n] = float(np.mean(v)) if v else np.inf
            return min(cn, key=lambda n: score[n], default=RULES_SUB if sub else RULES_SURFACE)
        fixed_sub, fixed_surf = fixed_for(True), fixed_for(False)
        for r in test:
            e = cand_errs(r)
            if not e:
                continue
            ru = rules_of(r, e)
            row = dict(seed=r['seed'], family=r['family'], sub=bool(r.get('sub')), truth=r.get('truth'),
                       n_cands=len(e), rules_name=ru, rules=e.get(ru, np.nan))
            orc = min(e, key=e.get)
            row.update(oracle=e[orc], oracle_name=orc)
            vt = r['test'].get('verify', {}).get('10.0', {}).get('pos', np.nan)
            row['verify_run'] = vt
            row['verify_mode'] = r['selection'].get('mode')
            row['verify_name'] = r['selection'].get('winner')
            ev, ch = verify_offline(r, list(e))
            row['verify'] = ev if np.isfinite(ev) else row['rules']
            vc = [n for n in SEL.VERIFY_SET if n in e] + ([ru] if ru not in SEL.VERIFY_SET else [])
            ec, chc = verify_offline(r, vc)
            row['verify_cheap'] = ec if np.isfinite(ec) else row['rules']
            eu, _ = verify_offline(r, list(e), shrink=0.0)
            row['verify_unshrunk'] = eu if np.isfinite(eu) else row['rules']
            hs = {n: r['selection']['scores'][n].get('pos10', np.inf) for n in e
                  if 'pos10' in r['selection']['scores'].get(n, {})}
            row['insession_best'] = min(hs, key=hs.get) if hs else None
            sel_only = row['insession_best']
            row['verify_select'] = e.get(sel_only, row['rules']) if sel_only else row['rules']
            fx = fixed_sub if r.get('sub') else fixed_surf
            row['fixed_name'] = fx if fx in e else ru
            row['fixed'] = e.get(fx, row['rules'])
            cands = [SEL.BY_NAME[n] for n in e if n in SEL.BY_NAME]
            top, info = SEL.propose(ctx_of(r), cands, k=k, proposal=prop, always=SEL.EE_FIRST + (ru,))
            kept = [c.name for c in top]
            row['kept'] = kept
            el, chl = verify_offline(r, kept)
            row['learned'] = el if np.isfinite(el) else row['rules']
            pred = info.get('predicted', {})
            allp = prop.predict(ctx_of(r), list(e))
            row['learned_top1'] = e.get(min(allp, key=allp.get), np.nan) if allp else row['rules']
            # shrink target alternatives (design review): the proposal's predicted best; the fixed best-on-average
            tp = min(allp, key=allp.get) if allp else None
            et, _ = verify_offline(r, list(e), default=tp if tp in e else None)
            row['verify_tgt_prop'] = et if np.isfinite(et) else row['rules']
            ef, _ = verify_offline(r, list(e), default=fx if fx in e else None)
            row['verify_tgt_fixed'] = ef if np.isfinite(ef) else row['rules']
            # without the unfitted priors (when the run had them)
            nop = [n for n in e if SEL.BY_NAME.get(n) is None or SEL.BY_NAME[n].kind != 'prior']
            en, _ = verify_offline(r, nop) if len(nop) < len(e) else (row['verify'], None)
            row['verify_nopriors'] = en if np.isfinite(en) else row['rules']
            row['topk_has_insession_best'] = sel_only in kept if sel_only else None
            row['topk_has_oracle'] = orc in kept
            # wall time: split fits of all candidates + score + refit of the winner (as the product would run)
            secs = r['selection'].get('seconds', {})
            per = secs.get('per_candidate', {})
            refit = r['selection'].get('refit_s', {})
            win = r['selection'].get('winner')
            members = list((r['selection'].get('weights') or {}).keys()) or ([win] if win else [])
            row['wall_verify'] = float(sum(per.values()) + secs.get('score', 0) + sum(refit.get(m, 0) for m in members))
            # learned top-k: kept split fits (a PEM candidate whose warm parent is not kept pays pem6's cold time
            # once) + score share + refit of its winner
            pem_k = [n for n in kept if SEL.BY_NAME[n].kind == 'pem']
            tk = sum(per.get(n, 0) for n in kept)
            if pem_k and 'pem6' not in kept:
                tk += per.get('pem6', 0) - min(per.get(n, 0) for n in pem_k)
            lw = (chl or {}).get('weights') or {}
            row['wall_learned'] = float(tk + secs.get('score', 0) * len(kept) / max(len(per), 1)
                                        + sum(refit.get(m, 0) for m in lw))
            # rules: the EE fit + (surface) one cold PEM fit; the split round's cold pem6 time (70 % of the data)
            # stands in for it
            cw = (chc or {}).get('weights') or {}
            row['wall_verify_cheap'] = float(sum(per.get(n, 0) for n in vc) + secs.get('score', 0) * len(vc)
                                             / max(len(per), 1) + sum(refit.get(m, 0) for m in cw))
            row['wall_rules'] = float(per.get('ee', 0) + (per.get('pem6', 0) if ru == 'pem6' else 0))
            rows.append(row)
    return rows


def summarize(rows, md_path, title='G2 selection'):
    import csv
    meths = ('rules', 'fixed', 'verify', 'verify_cheap', 'verify_nopriors', 'verify_tgt_prop', 'verify_tgt_fixed',
             'verify_unshrunk', 'verify_select', 'learned', 'learned_top1', 'oracle')
    lines = [f'# {title}', '', f'{len(rows)} sessions. 10 s held-out position error (m) on the TEST session vs truth '
             '(mean over windows per session); per group: median over sessions, mean of log ratio to rules '
             '(negative = better), win/loss vs rules (> 2 % either way).', '']
    groups = {}
    for r in rows:
        for key in ('all', r['family'], 'surface' if not r['sub'] else 'submerged'):
            groups.setdefault(key, []).append(r)
    lines.append('| group | n | ' + ' | '.join(meths) + ' | ' + ' | '.join(f'{m} W/L' for m in meths[1:-1]) + ' |')
    lines.append('|---|---|' + '---|' * (len(meths) + len(meths) - 2))
    for g in ['all', 'surface', 'submerged'] + sorted(k for k in groups if k not in ('all', 'surface', 'submerged')):
        if g not in groups:
            continue
        rs = groups[g]
        cells = []
        for m in meths:
            v = np.array([x[m] for x in rs], float)
            lr = np.array([math.log(max(x[m], 1e-6) / max(x['rules'], 1e-6)) for x in rs
                           if np.isfinite(x[m]) and np.isfinite(x['rules'])])
            cells.append(f'{np.nanmedian(v):.3f} ({np.mean(lr):+.3f})')
        wl = []
        for m in meths[1:-1]:
            w = sum(1 for x in rs if x[m] < 0.98 * x['rules'])
            l_ = sum(1 for x in rs if x[m] > 1.02 * x['rules'])
            wl.append(f'{w}/{l_}')
        lines.append(f'| {g} | {len(rs)} | ' + ' | '.join(cells) + ' | ' + ' | '.join(wl) + ' |')
    th = [r['topk_has_insession_best'] for r in rows if r['topk_has_insession_best'] is not None]
    to = [r['topk_has_oracle'] for r in rows]
    lines += ['', f'Learned proposal: top-k contains the in-session best in {np.mean(th):.0%} of sessions, the '
              f'oracle-best in {np.mean(to):.0%}. Regret vs oracle (mean ratio - 1): ' + ', '.join(
                  f'{m} {np.nanmean([x[m] / x["oracle"] - 1 for x in rows]):.3f}' for m in meths[:-1]), '']
    wt = {m: np.array([x[f'wall_{m}'] for x in rows]) for m in ('rules', 'verify', 'verify_cheap', 'learned')}
    lines.append('Wall time per session (s, single core on the rented box; split fits + scoring + refit of the '
                 'chosen): ' + ', '.join(f'{m} median {np.median(v):.0f} / p90 {np.percentile(v, 90):.0f}'
                                         for m, v in wt.items()))
    for sub in (False, True):
        rs = [x for x in rows if x['sub'] == sub]
        if rs:
            lines.append(f'  {"submerged" if sub else "surface"}: ' + ', '.join(
                f'{m} median {np.median([x[f"wall_{m}"] for x in rs]):.0f}'
                for m in ('rules', 'verify', 'verify_cheap', 'learned')))
    from collections import Counter
    lines += ['', 'Oracle-best candidate counts: ' + ', '.join(f'{k} {v}' for k, v in
                                                            Counter(x['oracle_name'] for x in rows).most_common()),
              'In-session best counts: ' + ', '.join(f'{k} {v}' for k, v in
                                                    Counter(x['insession_best'] for x in rows).most_common()),
              'Verify modes (as run): ' + ', '.join(f'{k} {v}' for k, v in
                                                   Counter(x['verify_mode'] for x in rows).most_common())]
    Path(md_path).write_text('\n'.join(lines) + '\n')
    with open(str(md_path).replace('.md', '.csv'), 'w', newline='') as fh:
        keys = [k for k in rows[0] if k != 'kept']
        w = csv.DictWriter(fh, keys + ['kept'])
        w.writeheader()
        for r in rows:
            w.writerow({**{k: r[k] for k in keys}, 'kept': ' '.join(r['kept'])})
    print('\n'.join(lines))


def analyze(dirs, md, k=2, export=None, seeds=None, title='G2 selection', train_dirs=None, sub_only=False,
            train_seeds='40000-40999'):
    recs = load(dirs)
    if sub_only:
        recs = [r for r in recs if r.get('sub')]
    if seeds:
        lo, hi = (int(x) for x in seeds.split('-'))
        recs = [r for r in recs if str(r['seed']).isdigit() and lo <= int(r['seed']) <= hi]
    print(f'{len(recs)} sessions from {dirs}')
    tr = None
    if train_dirs:                                  # zero-shot: proposal / fixed choice from dev configs only
        tlo, thi = (int(x) for x in train_seeds.split('-'))
        tr = [r for r in load(train_dirs) if str(r['seed']).isdigit() and tlo <= int(r['seed']) <= thi]
        print(f'trained on {len(tr)} sessions (configs {train_seeds})')
    rows = evaluate(recs, k=k, train_recs=tr)
    summarize(rows, md, title=title)
    if export:
        model, _ = train_proposal(recs)
        Path(export).write_text(json.dumps(model))
        print(f'proposal -> {export} ({len(model["models"])} candidates)')
    return rows

# ============================================================================================ real data (local)
class BoatStack:
    """Weighted combination of boat_scoring-interface models (run(cmd_t, cmd_a, t0, pose0, nu0, t_end))."""

    def __init__(self, models, weights, regime=None, name='verify'):
        self.models, self.weights, self.regime, self.name = models, weights, regime, name

    def run(self, cmd_t, cmd_a, t0, pose0, nu0, t_end, dt=0.02):
        if self.regime is not None:
            hi = abs(float(nu0[2])) > self.regime['threshold']
            w = self.regime['high' if hi else 'low']
        else:
            w = self.weights
        outs = {n: self.models[n].run(cmd_t, cmd_a, t0, pose0, nu0, t_end, dt) for n in w}
        m = min(len(o[0]) for o in outs.values())
        names = list(outs)
        W = np.array([w[n] for n in names], float)
        W = W / W.sum()
        P = np.stack([outs[n][1][:m] for n in names])
        U = np.stack([outs[n][2][:m] for n in names])
        pose = np.einsum('c,ctd->td', W, P)
        yaw = np.arctan2(np.einsum('c,ct->t', W, np.sin(P[:, :, 2])), np.einsum('c,ct->t', W, np.cos(P[:, :, 2])))
        pose[:, 2] = P[0, :, 2] + ((yaw - P[0, :, 2] + np.pi) % (2 * np.pi) - np.pi)
        return outs[names[0]][0][:m], pose, np.einsum('c,ctd->td', W, U)


def boat(name='bb_28h', out=OUT / 'boat', maxiter=200, cands=None):
    """Owner boat November bags, same-plant split (bench.boat_bags_heldout cache ``name``): verify on the fit log
    (labels from the product), every candidate refitted, all scored on the held-out bags against /odom/global."""
    import csv
    import pickle
    from bench import boat_bags_heldout as BH, boat_scoring as BS
    from bench.card_model import CardModel
    from hydroid import quality as Q
    from hydroid.est import dataset as D, fit as F, select as SEL
    from hydroid.log import Log
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cache = BH.CACHE.parent / name
    log = Log.load(cache / 'fit.npz')
    sp = BH.spec()
    T0 = time.time()
    labels = Q.label(log, sp)
    ee = F.fit(D.build(log, labels=labels), sp, actuator='auto')
    ctx = SEL.context(log, sp, labels, ee)
    cl = SEL.available(sp, log) if cands is None else [SEL.BY_NAME[c] for c in cands]
    sel = SEL.verify(log, sp, labels, ee=ee, cands=cl, refit='all', maxiter=maxiter,
                     say=lambda m: print(m, flush=True))
    print(f'verify {sel.mode} {sel.winner} {sel.weights} {sel.info.get("why")} ({time.time() - T0:.0f} s)', flush=True)
    models = {}
    for c in cl:
        f = sel.fits.get(c.name)
        if f is None:
            continue
        models[c.name] = (CardModel(f.card, sp, c.name) if c.kind == 'pem'
                          else BS.Physical(f.physical(), f.current, c.name))
    ml = list(models.values()) + [BS.Zero(), BS.ConstVel()]
    if sel.mode != 'none':
        mem = sel.members()
        if all(m in models for m in mem):
            ml.append(BoatStack(models, sel.weights, sel.regime if sel.mode == 'regime' else None))
    rows = []
    for f in sorted(cache.glob('test_*.npz')):
        g = Log.load(f)
        g.meta['windows'] = [tuple(w) for w in g.meta['windows']]
        rows += BH.score_bag(ml, g)
    agg = BH.aggregate(rows)
    rec = dict(name=name, context=ctx, selection=sel.info, agg=agg, total_s=round(time.time() - T0, 1))
    if sel.held is not None and sel.held_pred:
        w = sel.held
        rec['held'] = dict(block=w.block.tolist(), r0=_r(w.r0), y=_r(w.y[H]), eta0=_r(w.eta0[:, [0, 1, 2, 5]]),
                           pred={k: _r(v) for k, v in sel.held_pred.items()})
    (out / f'{name}.json').write_text(json.dumps(rec, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))
    with open(out / f'per_anchor_{name}.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out / f'fits_{name}.pkl', 'wb') as fh:
        pickle.dump(dict(fits={k: (getattr(v, 'card', None) or v) for k, v in sel.fits.items()}), fh)
    for a in agg:
        if a['horizon'] == H:
            print(a, flush=True)
    return rec


class D2Stack:
    """bench.d2_protocol.endpoint_errors interface for a Selection: every member's D2Model rolled out, end states
    combined with the selection's weights (per start, by its |r| regime when it chose one); Euler angles circular."""

    def __init__(self, members, weights, regime=None, name='verify'):
        self.members, self.weights, self.regime, self.name = members, weights, regime, name

    def prepare(self, U, H):
        for m in self.members.values():
            m.prepare(U, H)

    def lift(self, X0):
        X0 = np.asarray(X0, float)
        names = list(self.members)
        if self.regime is None:
            W = np.tile([self.weights.get(n, 0.0) for n in names], (len(X0), 1))
        else:
            hi = np.abs(X0[:, 11]) > self.regime['threshold']
            W = np.where(hi[:, None], [self.regime['high'].get(n, 0.0) for n in names],
                         [self.regime['low'].get(n, 0.0) for n in names])
        self.W = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
        return [self.members[n].lift(X0) for n in names]

    def step(self, Z, Ut, t):
        return [m.step(z, Ut, t) for m, z in zip(self.members.values(), Z)]

    def out(self, Z):
        O = np.stack([m.out(z) for m, z in zip(self.members.values(), Z)], axis=1)     # (n, C, 12)
        w = self.W[:, :, None]
        X = np.sum(w * O, axis=1)
        for j in (3, 4, 5):
            a = np.arctan2(np.sum(self.W * np.sin(O[:, :, j]), axis=1), np.sum(self.W * np.cos(O[:, :, j]), axis=1))
            X[:, j] = O[:, 0, j] + ((a - O[:, 0, j] + np.pi) % (2 * np.pi) - np.pi)
        return X


class OslStack:
    """bench.osl_protocol replay interface (replay(log, i0, n) -> body twist (n, 6)) for a Selection: the members'
    OslModel replays combined with its weights (by the |r| regime at i0 when it chose one)."""

    def __init__(self, members, weights, regime=None, name='verify'):
        self.members, self.weights, self.regime, self.name = members, weights, regime, name

    def fit(self, logs):
        return self

    def replay(self, log, i0, n):
        w = self.weights
        if self.regime is not None:
            w = self.regime['high' if abs(float(log['odom']['ang'][i0][2])) > self.regime['threshold'] else 'low']
        names = [k for k in w if k in self.members]
        W = np.array([w[k] for k in names], float)
        return np.einsum('c,cnd->nd', W / W.sum(), np.stack([self.members[k].replay(log, i0, n) for k in names]))


def _protocol_members(res, spec, wrap):
    """{member: wrap(sim, name)} of an identify Result's selection (CardSim / ProductSim per member), or None."""
    from bench import hydroid_rov as HR
    from hydroid.est import select as SEL
    sel = getattr(res, 'selection', None)
    if sel is None or sel.mode == 'none' or not sel.members() or any(sel.fits.get(n) is None for n in sel.members()):
        return None, sel
    return {n: wrap(HR.CardSim(sel.fits[n].card, spec) if SEL.BY_NAME[n].kind == 'pem' else HR.ProductSim(sel.fits[n]),
                    n) for n in sel.members()}, sel


def _primary_sim(res, spec):
    from bench import hydroid_rov as HR
    if res.card.get('fit', {}).get('primary') == 'pem' and res.pem is not None:
        return HR.CardSim(res.pem.card, spec)
    return HR.ProductSim(res.fit)


def d2_model(res, spec, name='hydroid'):
    """An api.identify Result on the bench.d2_protocol interface: the selection's stack when there is one, else the
    primary model (the same rule as api.free_run_model)."""
    from bench import hydroid_rov as HR
    mem, sel = _protocol_members(res, spec, HR.D2Model)
    if mem is not None:
        return D2Stack(mem, sel.weights, sel.regime if sel.mode == 'regime' else None, name=name)
    return HR.D2Model(_primary_sim(res, spec), name)


def osl_model(res, spec, name='hydroid', feed_orientation=True):
    """An api.identify Result on the bench.osl_protocol replay interface (stack when selected, else the primary)."""
    from bench import hydroid_rov as HR
    mem, sel = _protocol_members(res, spec, lambda s, n: HR.OslModel(s, n, feed_orientation))
    if mem is not None:
        return OslStack(mem, sel.weights, sel.regime if sel.mode == 'regime' else None, name=name)
    return HR.OslModel(_primary_sim(res, spec), name, feed_orientation)


def d2(datasets=None, out=OUT / 'd2', maxiter=200, sub6=False):
    """D2 (KTH BlueROV2 Heavy, public): verify on the train 80 %, every candidate refitted; scored by the D2
    protocol (endpoint RMSE, 12 raw states, 1/10/100 steps at 50 Hz, causal start velocity) per candidate and for
    the selection itself (D2Stack: the stack's weighted end states)."""
    from bench import d2_protocol as D2P, hydroid_d2 as HD, hydroid_rov as HR
    from hydroid import quality as Q
    from hydroid.est import dataset as D, fit as F, select as SEL
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sp = HR.d2_spec()
    res = {}
    for ds in datasets or list(D2P.DATASETS):
        T0 = time.time()
        t, X, U, s = HD.load(ds)
        Xtr, Xte, Ute = X[:s], X[s:], U[s:]
        log = HD.train_log(t, X, U, None, s)
        try:
            labels = Q.label(log, sp)
        except Exception as e:
            print(f'{ds}: labels failed {e}', flush=True)
            labels = None
        ee = F.fit(D.build(log, labels=labels), sp, actuator='auto')
        ctx = SEL.context(log, sp, labels, ee)
        cl = SEL.available(sp, log, allow_6dof=sub6)
        sel = SEL.verify(log, sp, labels, ee=ee, cands=cl, refit='all', maxiter=maxiter,
                         say=lambda m: print(m, flush=True), allow_6dof=sub6)
        print(f'{ds}: verify {sel.mode} {sel.winner} {sel.weights} ({time.time() - T0:.0f} s)', flush=True)
        x0c = D2P.causal_x0(Xte)
        scale = Xtr.std(0)
        r, d2m = {}, {}
        for c in cl:
            f = sel.fits.get(c.name)
            if f is not None:
                d2m[c.name] = HR.D2Model(HR.CardSim(f.card, sp) if c.kind == 'pem' else HR.ProductSim(f), c.name)
        if sel.mode != 'none' and all(n in d2m for n in sel.members()):    # the selection itself, stack and all
            mem = {n: HR.D2Model(d2m[n].sim, n) for n in sel.members()}
            d2m['verify'] = D2Stack(mem, sel.weights, sel.regime if sel.mode == 'regime' else None)
        for name, m in d2m.items():
            r[name] = {}
            for Hs in D2P.HOME_HORIZONS:
                e = D2P.endpoint_errors(m, Xte, Ute, Hs, x0=x0c)
                ok = np.all(np.isfinite(e), axis=1)
                hold = Xte[:len(Xte) - Hs] - Xte[Hs:]
                ef = np.where(ok[:, None], e, hold)
                r[name][Hs] = dict(raw=D2P.rmse(ef), unit=D2P.rmse(ef, scale), pose=D2P.rmse(ef, cols=slice(0, 6)),
                                   diverged=int((~ok).sum()))
            print(f'  {ds} {name:14s} ' + ' '.join(f'H{h} {v["raw"]:.4f}' for h, v in r[name].items()), flush=True)
        # the selection's own metric on the test 20 %: 10 s 3-D position error of free runs from the mocap state
        full = HD.train_log(t, X, U, None, len(X))
        w = SEL.windows(full, SEL._labels_or_flat(full, None), [(float(t[s]) + 3.0, float(t[-1]) - 1.0)], sub=True)
        m10 = {}
        runs = {c.name: SEL.runner(c, sel.fits.get(c.name), sp) for c in cl if sel.fits.get(c.name) is not None}
        if sel.mode != 'none' and sel.predictor(sp) is not None:
            runs['verify'] = sel.predictor(sp)
        for n, run in runs.items():
            er = SEL.errors(run.run(w.a, w.dt, w.P, w.eta0, w.nu0), w)
            m10[n] = {f'pos{h:g}': float(np.nanmean(er[h]['pos'])) for h in SEL.HORIZONS}
            print(f'  {ds} {n:14s} test 10 s pos {m10[n]["pos10"]:.3f}', flush=True)
        res[ds] = dict(context=ctx, selection=sel.info, d2=r, pos10=m10, rules='ee', anchors=len(w),
                       total_s=round(time.time() - T0, 1))
        (out / f'{ds}.json').write_text(json.dumps(res[ds], default=lambda o: o.tolist() if hasattr(o, 'tolist')
                                                   else str(o)))
    return res


def real_summary(out=OUT):
    """Real-data table: D2 (10 s 3-D position on the test 20 %, and the D2 protocol at 100 steps) and the boat
    (10 s median position on the held-out bags per regime), rules vs verify vs every candidate."""
    lines = ['## Real data', '', '| platform | rules | verify (choice) | best candidate | candidates |', '|---|---|---|---|---|']
    for f in sorted((Path(out) / 'd2').glob('*.json')):
        r = json.loads(f.read_text())
        p = r.get('pos10') or {}
        if not p:
            continue
        c = {k: v['pos10'] for k, v in p.items() if k != 'verify'}
        best = min(c, key=c.get)
        sel = r['selection']
        lines.append(f'| D2 {f.stem} (10 s pos, m) | {c.get("ee", np.nan):.3f} | {p.get("verify", {}).get("pos10", np.nan):.3f} '
                     f'({sel.get("mode")}: {sel.get("weights")}) | {best} {c[best]:.3f} | '
                     + ', '.join(f'{k} {v:.3f}' for k, v in c.items()) + ' |')
        d = {k: v['100']['raw'] if '100' in v else v[100]['raw'] for k, v in r['d2'].items()} if r.get('d2') else {}
        if d:
            v, tag = (d['verify'], 'stack') if 'verify' in d else (d.get(sel.get('winner'), np.nan),
                                                                  f'top member {sel.get("winner")} only')
            c = {k: x for k, x in d.items() if k != 'verify'}
            lines.append(f'| D2 {f.stem} (D2 protocol H100 raw) | {d.get("ee", np.nan):.3f} | {v:.3f} ({tag}) | '
                         f'{min(c, key=c.get)} {min(c.values()):.3f} | '
                         + ', '.join(f'{k} {x:.3f}' for k, x in c.items()) + ' |')
    for f in sorted((Path(out) / 'boat').glob('*.json')):
        r = json.loads(f.read_text())
        sel = r['selection']
        for reg in ('all', 'straight', 'turn', 'spin'):
            a = {x['model']: x for x in r['agg'] if x['regime'] == reg and x['horizon'] == H}
            if not a:
                continue
            c = {k: v['pos_med_m'] for k, v in a.items() if k not in ('verify', 'zero', 'const_vel')}
            best = min(c, key=c.get)
            n = a.get('pem6', {}).get('n', 0)
            lines.append(f'| boat {f.stem} {reg} (n={n}, 10 s median pos, m) | {c.get("pem6", np.nan):.3f} | '
                         f'{a.get("verify", {}).get("pos_med_m", np.nan):.3f} ({sel.get("mode")}: {sel.get("weights")}) | '
                         f'{best} {c[best]:.3f} | ' + ', '.join(f'{k} {v:.2f}' for k, v in c.items()) + ' |')
    return '\n'.join(lines)


# ============================================================================================ PX4 public (real, no truth)
def clip(log, a, b):
    """The log restricted to [a, b] (every stream)."""
    from hydroid.log import Log, Stream
    st = {}
    for n, v in log.streams.items():
        m = (v.t >= a) & (v.t <= b)
        if m.sum() < 2:
            continue
        st[n] = Stream(v.t[m], {k: np.asarray(x)[m] for k, x in v.data.items()})
    return Log(dict(log.meta), st)


def px4_one(log_id, out=OUT / 'px4', frac=0.75, maxiter=200, verbose=True, dataset='px4_public', sub6=False,
            priors=False, envelope=False, only=None):
    """One PX4 public session (catalog role 'prior'): verification on the first ``frac`` of the session (every
    candidate refitted on it), then 10 s free runs on the last part scored against the onboard EKF pose (no external
    truth: a field reference, not an accuracy claim)."""
    from hydroid import quality as Q
    from hydroid.est import dataset as D, fit as F, select as SEL
    from lab.data import catalog as C
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    safe = str(log_id).replace('/', '_')
    path = out / f'sel_{safe}.json'
    T0 = time.time()
    SEL.PRIOR_CANDIDATES, SEL.ENVELOPE_HOLD = bool(priors), bool(envelope)
    SEL.STATICS_CANDIDATE = bool(priors)
    rec = dict(seed=log_id, status='start', priors=bool(priors), envelope=bool(envelope))
    say = (lambda m: print(f'[{log_id[:8]} {time.time() - T0:6.0f}s] {m}', flush=True)) if verbose else None
    log = C.load(dataset, log_id)
    sp = C.spec(dataset, log)
    plat = C.get(dataset).platform(log_id, log)
    sub = bool(sp.submerged)
    fam = ('px4_uuv' if sub else 'px4_boat') if dataset == 'px4_public' else dataset
    rec.update(dataset=dataset, platform=plat, family=fam, sub=sub, truth='ekf', n_thr=len(sp.thrusters),
               assumed=list((sp.prior or {}).get('assumed', [])) if isinstance(sp.prior, dict) else [])
    a, b = log.span()
    tc = a + frac * (b - a)
    flog = clip(log, a, tc)
    try:
        labels = Q.label(flog, sp)
    except Exception as e:
        labels = None
        rec['labels_error'] = str(e)[:200]
    try:
        ee = F.fit(D.build(flog, labels=labels), sp, actuator='auto')
    except Exception as e:
        ee = None
        rec['ee_error'] = str(e)[:200]
    rec['context'] = SEL.context(flog, sp, labels, ee)
    cands = [c for c in SEL.available(sp, flog, allow_6dof=sub6) if not only or c.name in only]
    rec['candidates'] = [c.name for c in cands]
    sel = SEL.verify(flog, sp, labels, ee=ee, cands=cands, refit='all', maxiter=maxiter, say=say, allow_6dof=sub6)
    rec['selection'] = sel.info
    if sel.held is not None and sel.held_pred:
        w = sel.held
        rec['held'] = dict(block=w.block.tolist(), r0=_r(w.r0), y=_r(w.y[H]), eta0=_r(w.eta0[:, [0, 1, 2, 5]]),
                           pred={k: _r(v) for k, v in sel.held_pred.items()})
    try:
        labf = Q.label(log, sp)
    except Exception:
        labf = None
    labf = SEL._labels_or_flat(log, labf)
    wt = SEL.windows(log, labf, [(tc + 0.5, b - 0.5)], sub)
    if wt is None or len(wt) < 3:
        rec['status'] = 'no_test'
        path.write_text(json.dumps(rec, default=str))
        return rec
    runs = {c.name: SEL.runner(c, sel.fits.get(c.name), sp) for c in cands if sel.fits.get(c.name) is not None}
    if sel.mode != 'none' and sel.predictor(sp) is not None:
        runs['verify'] = sel.predictor(sp)
    y = wt.y[H][:, :3] - wt.eta0[:, :3]
    yaw = wt.y[H][:, 3] - wt.eta0[:, 5]
    rec['test_truth'] = _r(np.column_stack([y, yaw]))
    rec['test_r0'] = _r(wt.r0)
    rec['test'], rec['test_disp'] = {}, {}
    for n, run in runs.items():
        try:
            eta = run.run(wt.a, wt.dt, wt.P, wt.eta0, wt.nu0)
        except Exception as e:
            rec.setdefault('test_errors', {})[n] = str(e)[:200]
            continue
        ep = SEL.end_points(eta, wt)
        rec['test_disp'][n] = _r(np.column_stack([ep[:, :3] - wt.eta0[:, :3], ep[:, 3] - wt.eta0[:, 5]]))
        er = SEL.errors(eta, wt)
        rec['test'][n] = {str(h): dict(pos=float(np.nanmean(er[h]['pos'])), yaw=float(np.nanmean(er[h]['yaw'])))
                          for h in SEL.HORIZONS}
    rec['test_anchors'] = int(len(wt))
    rec['status'] = 'ok'
    rec['total_s'] = round(time.time() - T0, 1)
    path.write_text(json.dumps(rec, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))
    if verbose:
        for n, d in rec['test'].items():
            print(f'  {n:14s} pos10 {d["10.0"]["pos"]:.3f}', flush=True)
    return rec


def poolside(seed, out=OUT / 'poolside', k=2, budget_s=None, mode='learned', cands=None, tag=''):
    """Watch-mode wall time: a previous session's rules card (cold PEM) is the warm start; on a NEW session of the
    same vehicle, verification runs over the EE candidates + the default + the proposal's top-k PEM candidates
    (warm from the previous card, <= api.PEM_WARM_MAX_S of data per fit), the chosen stack refitted. Reported: wall
    time per stage on this machine's cores; test error vs truth for rules-warm-refit and the selection."""
    from bench import generality as G, epsilon_scoring as ES
    from hydroid import api as A, check as CK, quality as Q
    from hydroid.est import dataset as D, fit as F, select as SEL
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = G.Config(seed)
    T0 = time.time()
    prev, _, _ = G.session(cfg, G.FIT_S, cfg.fit_seed + 3, 'holds')
    new, _, _ = G.session(cfg, 180.0, cfg.fit_seed, 'holds')
    tlog, ttr, _ = G.session(cfg, G.TEST_S, cfg.test_seed, 'pilot')
    spec = cfg.spec
    try:
        spec, _ = G.corrected_spec(cfg.spec, CK.thrusters(prev, cfg.spec))
    except Exception:
        pass
    lp = Q.label(prev, spec)
    eep = F.fit(D.build(prev, labels=lp), spec, actuator='auto')
    t = time.time()
    fp, _ = A.fit_pem(prev, spec, lp, eep, mode=True)
    cold = time.time() - t
    rec = dict(seed=seed, family=cfg.gen['family'], sim_s=round(t - T0, 1), cold_prev_s=round(cold, 1))
    if fp is None:                       # no PEM for this vehicle (submerged / no thrusters): nothing to warm-start
        rec['skipped'] = 'no PEM card from the previous session'
        print(json.dumps(rec), flush=True)
        return rec
    ln = Q.label(new, spec)
    t = time.time()
    een = F.fit(D.build(new, labels=ln), spec, actuator='auto')
    rec['ee_s'] = round(time.time() - t, 2)
    t = time.time()
    fr, _ = A.fit_pem(new, spec, ln, een, mode=True, theta0=fp.card)
    rec['rules_warm_s'] = round(time.time() - t, 1)
    t = time.time()
    sel = SEL.identify_select(new, spec, ln, een, mode=mode, k=k, theta0=fp.card, budget_s=budget_s, cands=cands)
    rec['select_s'] = round(time.time() - t, 1)
    rec['selection'] = {kk: sel.info.get(kk) for kk in ('mode', 'weights', 'kept', 'seconds', 'why', 'anchors')}
    models = [Named(SEL.runner(SEL.BY_NAME['pem6'], fr, spec), 'rules_warm')]
    p = sel.predictor(spec)
    models.append(Named(p if p is not None else models[0]._run, 'select'))    # no verification: the rules card
    sc, _, _ = G.score(models, tlog, ttr, cfg.sub)
    rec['test'] = {m: d[10.0]['pos'] for m, d in sc.items()}
    rec.update(mode=mode, cands=cands)
    (out / f'pool{tag}_{seed}.json').write_text(json.dumps(rec, default=str))
    print(json.dumps(rec, default=str)[:1500], flush=True)
    return rec


def boat_model(res, spec, name='verify'):
    """An api.identify Result as a bench.boat_scoring model (run(cmd_t, cmd_a, t0, pose0, nu0, t_end)): the
    selection's stack (BoatStack over its refitted members) when there is one, else the primary model."""
    from bench import boat_scoring as BS
    from bench.card_model import CardModel
    from hydroid.est import select as SEL
    sel = getattr(res, 'selection', None)
    if sel is not None and sel.mode != 'none' and sel.members():
        models = {}
        for n in sel.members():
            f = sel.fits.get(n)
            if f is None:
                break
            models[n] = CardModel(f.card, spec, n) if SEL.BY_NAME[n].kind == 'pem' else BS.Physical(
                f.physical(), f.current, n)
        else:
            return BoatStack(models, sel.weights, sel.regime if sel.mode == 'regime' else None, name=name)
    if res.card.get('fit', {}).get('primary') == 'pem' and res.pem is not None:
        return CardModel(res.pem.card, spec, name)
    return BS.Physical(res.fit.physical(), res.fit.current, name)


class GenModel:
    """An api.identify Result on bench.generality.score's batched interface: ``which`` 'stack' (api.free_run_model:
    what verification chose) or 'primary' (api.primary_model: the exported card alone)."""

    def __init__(self, res, spec, name='verify', which='stack'):
        from hydroid import api as A
        self._run = (A.free_run_model if which == 'stack' else A.primary_model)(res, spec)
        self.name = name

    def run(self, a_hist, dt, P, eta0, nu0):
        return self._run.run(a_hist, dt, P, eta0, nu0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    a = sp.add_parser('one')
    a.add_argument('--seed', type=int, required=True)
    a.add_argument('--truth', default='fossen')
    a.add_argument('--knobs', default='all')
    a.add_argument('--strong', action='store_true')
    a.add_argument('--out', default=str(OUT / 'gen'))
    a.add_argument('--sub6', action='store_true')
    a.add_argument('--maxiter', type=int, default=200)
    a.add_argument('--fit-s', type=float, default=None)
    a.add_argument('--priors', action='store_true')
    a.add_argument('--envelope', action='store_true')
    a.add_argument('--only', nargs='*', default=None, help='fit only these candidates (merged offline)')
    b = sp.add_parser('run')
    b.add_argument('--seeds', required=True)
    b.add_argument('--jobs', type=int, default=8)
    b.add_argument('--cores-per-job', type=int, default=1)
    b.add_argument('--first-core', type=int, default=0)
    b.add_argument('--out', default=str(OUT / 'gen'))
    b.add_argument('--timeout', type=float, default=7200)
    b.add_argument('--extra', default='')
    c = sp.add_parser('analyze')
    c.add_argument('--dirs', nargs='+', required=True)
    c.add_argument('--md', default=str(ROOT / 'results/select.md'))
    c.add_argument('--k', type=int, default=2)
    c.add_argument('--export', default=None, help='write the proposal trained on all sessions here')
    c.add_argument('--seeds', default=None, help='lo-hi config range')
    c.add_argument('--train-dirs', nargs='*', default=None, help='train the proposal/fixed choice here (zero-shot)')
    c.add_argument('--sub-only', action='store_true')
    c.add_argument('--train-seeds', default='40000-40999')
    c.add_argument('--title', default='G2 selection')
    e = sp.add_parser('boat')
    e.add_argument('--name', default='bb_28h')
    e.add_argument('--cands', nargs='*', default=None)
    f = sp.add_parser('d2')
    f.add_argument('--datasets', nargs='*', default=None)
    f.add_argument('--sub6', action='store_true')
    f.add_argument('--out', default=str(OUT / 'd2'))
    sp.add_parser('real')
    h = sp.add_parser('poolside')
    h.add_argument('--seeds', required=True)
    h.add_argument('--mode', default='learned')
    h.add_argument('--cands', nargs='*', default=None)
    h.add_argument('--tag', default='')
    g = sp.add_parser('px4')
    g.add_argument('--id', required=True)
    g.add_argument('--out', default=str(OUT / 'px4'))
    g.add_argument('--dataset', default='px4_public')
    g.add_argument('--sub6', action='store_true')
    g.add_argument('--priors', action='store_true')
    g.add_argument('--envelope', action='store_true')
    g.add_argument('--only', nargs='*', default=None)
    args = ap.parse_args(argv)
    if args.cmd == 'one':
        try:
            one(args.seed, truth=args.truth, out=args.out, sub6=args.sub6, maxiter=args.maxiter, knobs=args.knobs,
                strong=args.strong, fit_s=args.fit_s, priors=args.priors, envelope=args.envelope, only=args.only)
        except Exception:
            traceback.print_exc()
            p = Path(args.out) / f'sel_{args.seed}.json'
            rec = json.loads(p.read_text()) if p.exists() else dict(seed=args.seed)
            rec['status'] = 'crash'
            rec['error'] = traceback.format_exc()[-3000:]
            p.write_text(json.dumps(rec, default=str))
    elif args.cmd == 'run':
        run_many(_seeds(args.seeds), args.jobs, args.out, args.cores_per_job, args.first_core, args.timeout,
                 args.extra.split() if args.extra else ())
    elif args.cmd == 'boat':
        boat(args.name, cands=args.cands)
    elif args.cmd == 'd2':
        d2(args.datasets, sub6=args.sub6, out=args.out)
    elif args.cmd == 'analyze':
        analyze(args.dirs, args.md, k=args.k, export=args.export, seeds=args.seeds, title=args.title,
                train_dirs=args.train_dirs, sub_only=args.sub_only, train_seeds=args.train_seeds)
    elif args.cmd == 'px4':
        try:
            px4_one(args.id, out=args.out, dataset=args.dataset, sub6=args.sub6, priors=args.priors,
                    envelope=args.envelope, only=args.only)
        except Exception:
            traceback.print_exc()
            p = Path(args.out) / f'sel_{str(args.id).replace("/", "_")}.json'
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(dict(seed=args.id, status='crash', error=traceback.format_exc()[-3000:])))
    elif args.cmd == 'poolside':
        for sd in _seeds(args.seeds):
            try:
                poolside(sd, mode=args.mode, cands=args.cands, tag=args.tag)
            except Exception:
                traceback.print_exc()
    elif args.cmd == 'real':
        print(real_summary())


if __name__ == '__main__':
    main()
