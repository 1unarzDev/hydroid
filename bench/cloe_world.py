"""Stage 3 (CLOE) vs open-loop PEM multi-step on closed-loop world sessions (independent truth: CRANE marine6 plant,
realistic thrusters/sensors, team EKF), with the team's controller card and the logged setpoint stream.

Per scenario (world.scenarios: the catamaran dock, the BlueROV2 figure-8) the tool gets one closed-loop session
(team gains, fit seed s) and fits:
  ee     equation-error MAP (warm start)            pem    open-loop PEM multi-step (h 6 s), warm from ee
  cloe   CLOE warm from pem                          cloe+ol CLOE jointly with the open-loop multi-step term (w_ol 1)
Scores (bench only reads truth here):
  (a) held-out closed-loop prediction on another session (seed HELD): the card in the loop with the replica from the
      logged setpoint, windows of 10 s every 2 s from the odometry state; pose error vs odometry at 2/5/10 s, block-
      mean command error; and the open-loop free run from the TRUE state on the logged commands (bench.m1).
  (b) the team's controller re-tuned on each model by bench.m1.tune (+ m1's feed-forward) and flown on the TRUE world
      plant on m1's task (cat_dock / rov_fig8_fast, same vehicle, pool, faults): tracking RMS / max, capture, success.
  (c) parameter recovery vs the world plant (masses, damping; scale-free ratios too, since the force scale is a flat
      direction of motion data).
Controller-mismatch case: the replica's gains x1.3 -> the check must refuse; forced, the fit shows the bias.

    python -m bench.cloe_world --scen dock --seeds 0 1 --stages fit score
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from bench import m1 as M1
from bench import m1_model as MM
from hydroid.est import cloe as CL
from hydroid.est import pem as PEM
from hydroid.model import six as SX

RUNS = Path('~/.cache/hydroid-runs/2026-12/cloe').expanduser()
ROOT = Path(__file__).resolve().parents[1]
SCEN = {'dock': ('cat_backyard_dock', 'cat_dock'), 'fig8': ('rov_18x12_figure8_lqr', 'rov_fig8_fast')}
HELD = 2
PEM_CFG = dict(h=6.0, maxiter=120, rounds=2, maxiter_noise=30)
CLOE_CFG = dict(h=10.0, stride=2.0, every=0.5, maxiter=120)


def session(world_name, seed):
    """(log, hidden, task) of a world scenario session (cached)."""
    f = RUNS / f'{world_name}_s{seed}.pkl'
    if f.exists():
        d = pickle.loads(f.read_bytes())
        return d['log'], d['hidden'], d['task']
    from world import scenarios as WS
    log, hidden, task = WS.run(world_name, seed=seed)
    tr = hidden['truth']
    h = dict(truth={k: tr[k] for k in ('t', 'pos', 'rpy', 'nu', 'contact')}, plant=hidden['plant'],
             domains=hidden['domains'], card=hidden['card'])
    RUNS.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(dict(log=log, hidden=h, task=task)))
    return log, h, task


def fit_all(scen, seed, methods=('ee', 'pem', 'cloe', 'cloe+ol'), verbose=True):
    wname, mname = SCEN[scen]
    log, hidden, task = session(wname, seed)
    pub = task['public']
    spec, card, pmap = pub['description'], pub['controller'], pub['pwm_map']
    public = M1.public_info(M1.SCENARIOS[mname](seed))
    out = {}
    f_out = RUNS / f'fits_{scen}_s{seed}.pkl'
    if f_out.exists():
        out = pickle.loads(f_out.read_bytes())
    a, b = log.span()
    t0 = time.time()
    if 'ee' not in out:
        try:
            ph = M1._ee_fit(log, spec).physical()
        except Exception as ex:                                       # noqa: BLE001
            print('EE failed:', ex)
            ph = None
        out['ee'] = dict(physical=ph, seconds=time.time() - t0)
        f_out.write_bytes(pickle.dumps(out))
    ph = out['ee']['physical']
    if 'pem' in methods and 'pem' not in out:
        t0 = time.time()
        fp = PEM.fit(log, spec, [(a + 3.0, b - 0.5)], pose_stream='odom', r_imu=public['imu_lever'], theta0=ph,
                     maxiter=PEM_CFG['maxiter'], dt=0.02, chunk_s=20.0, multistep=dict(h=PEM_CFG['h']),
                     rounds=PEM_CFG['rounds'], maxiter_noise=PEM_CFG['maxiter_noise'], verbose=verbose)
        out['pem'] = dict(card=fp.card, seconds=time.time() - t0, iters=fp.iters)
        out['_pem_fit'] = None
        f_out.write_bytes(pickle.dumps(out))
        print(f'[{scen} s{seed}] pem {time.time() - t0:.0f} s', flush=True)
    if 'cloe' in methods and 'cloe' not in out:
        t0 = time.time()
        f = CL.fit(log, spec, card, pmap, warm=out['pem']['card'], verbose=verbose, **CLOE_CFG)
        out['cloe'] = dict(card=f.card, seconds=time.time() - t0, iters=f.iters, status=f.status, info=f.info,
                           check=f.check.summary() if f.check else None)
        f_out.write_bytes(pickle.dumps(out))
        print(f'[{scen} s{seed}] cloe {time.time() - t0:.0f} s  {f.status}  {f.info.get("parts")}', flush=True)
    if 'cloe+ol' in methods and 'cloe+ol' not in out:
        # the PEM Model is rebuilt on the same grid/layout (its card's layout carries the noise coordinates)
        t0 = time.time()
        pc = out['pem']['card']
        grid = PEM.build_grid(log, spec, [(a + 3.0, b - 0.5)], dt=0.02, chunk_s=20.0, pose_stream='odom')
        model = PEM.Model(pc.layout, spec, grid, r_imu=public['imu_lever'], multistep=dict(h=PEM_CFG['h']))
        f = CL.fit(log, spec, card, pmap, warm=pc, ol=model, w_ol=1.0, verbose=verbose, **CLOE_CFG)
        out['cloe+ol'] = dict(card=f.card, seconds=time.time() - t0, iters=f.iters, status=f.status, info=f.info)
        f_out.write_bytes(pickle.dumps(out))
        print(f'[{scen} s{seed}] cloe+ol {time.time() - t0:.0f} s  {f.info.get("parts")}', flush=True)
    if 'mismatch' in methods and 'mismatch' not in out:
        bad = _mismatched(card)
        t0 = time.time()
        r = CL.fit(log, spec, bad, pmap, warm=out['pem']['card'], **CLOE_CFG)
        g = CL.fit(log, spec, bad, pmap, warm=out['pem']['card'], force=True, verbose=verbose, **CLOE_CFG)
        out['mismatch'] = dict(card=g.card, refused=r.status, check=r.check.summary(), seconds=time.time() - t0,
                               status=g.status)
        f_out.write_bytes(pickle.dumps(out))
        print(f'[{scen} s{seed}] mismatch: {r.status}; {r.check.summary()}', flush=True)
    return out


def _mismatched(card):
    """The team's card with every gain 30 % high (what the team believes vs what runs)."""
    if card.type == 'lqr':
        return replace(card, K=(np.asarray(card.K) * 1.3).tolist(), ki={a: 1.3 * v for a, v in card.ki.items()})
    return replace(card, kp={a: 1.3 * v for a, v in card.kp.items()}, kd={a: 1.3 * v for a, v in card.kd.items()},
                   ki={a: 1.3 * v for a, v in card.ki.items()})


def models_of(scen, seed, fits):
    wname, _ = SCEN[scen]
    _, _, task = session(wname, seed)
    spec = task['public']['description']
    out = {'nominal': MM.nominal_model(spec)}
    if fits.get('ee', {}).get('physical') is not None:
        out['ee'] = MM.from_physical(fits['ee']['physical'], spec, name='ee')
    for k in ('pem', 'cloe', 'cloe+ol', 'mismatch'):
        if k in fits:
            out[k] = MM.from_card(fits[k]['card'], spec, name=k)
    return out


def cards_of(scen, seed, fits):
    wname, _ = SCEN[scen]
    _, _, task = session(wname, seed)
    spec = task['public']['description']
    out = {'prior': SX.Card.prior(spec)}
    if fits.get('ee', {}).get('physical') is not None:
        c = SX.Card.prior(spec)
        c.theta = PEM.warm_from_physical(c.layout, fits['ee']['physical'])
        out['ee'] = c
    for k in ('pem', 'cloe', 'cloe+ol', 'mismatch'):
        if k in fits:
            out[k] = fits[k]['card']
    return out


def truth_params(hidden, dofs):
    """World plant: total mass per active DOF (rigid + added), linear and quadratic damping."""
    p = hidden['plant']
    I = np.asarray(p['inertia'])
    MA = np.asarray(p['added_mass'])
    rig = np.array([p['mass']] * 3 + list(np.diag(I)))
    M = rig + np.diag(MA)
    D1 = np.diag(np.asarray(p['lin_damp']))
    D2 = np.asarray(p['quad_damp'])
    return {f'M_{"XYZKMN"[i]}': float(M[i]) for i in dofs} | {f'D1_{"XYZKMN"[i]}': float(D1[i]) for i in dofs} | \
        {f'D2_{"XYZKMN"[i]}': float(D2[i]) for i in dofs}


def card_params(card):
    L, th = card.layout, np.asarray(card.theta, float)
    out = {}
    for k, nm in enumerate(L.dofs):
        a = 'XYZKMN'[nm]
        out[f'M_{a}'] = float(np.exp(th[L.sl['logM']][k]))
        out[f'D1_{a}'] = float(np.exp(th[L.sl['logD1']][k]))
        out[f'D2_{a}'] = float(np.exp(th[L.sl['logD2']][k]))
    out['kf_mean'] = float(np.mean(np.exp(th[L.sl['logkf']])))
    out['delay'] = float(np.exp(th[L.sl['logdelay']][0]))
    out['lag'] = float(np.exp(th[L.sl['loglag']][0]))
    return out


def recovery(card, truth, dofs):
    """Log-ratio errors fitted/true: raw masses and damping, and scale-free ratios (M_i / M_X, D_i / M_i)."""
    c = card_params(card)
    ax = ['XYZKMN'[i] for i in dofs]
    raw = {k: float(np.log(c[k] / truth[k])) for k in truth if k in c and truth[k] > 0}
    sf = {}
    for a in ax:
        if a != 'X':
            sf[f'M_{a}/M_X'] = float(np.log((c[f'M_{a}'] / c['M_X']) / (truth[f'M_{a}'] / truth['M_X'])))
        for d in ('D1', 'D2'):
            if truth[f'{d}_{a}'] > 0:
                sf[f'{d}_{a}/M_{a}'] = float(np.log((c[f'{d}_{a}'] / c[f'M_{a}']) / (truth[f'{d}_{a}'] / truth[f'M_{a}'])))
    return dict(raw=raw, scale_free=sf, mean_abs_raw=float(np.mean(np.abs(list(raw.values())))),
                mean_abs_scale_free=float(np.mean(np.abs(list(sf.values())))), params=c)


def score(scen, seed, task_runs=True):
    wname, mname = SCEN[scen]
    fits = pickle.loads((RUNS / f'fits_{scen}_s{seed}.pkl').read_bytes())
    log_h, hid_h, task_h = session(wname, HELD)
    pub = task_h['public']
    spec, card, pmap = pub['description'], pub['controller'], pub['pwm_map']
    cards = cards_of(scen, seed, fits)
    models = models_of(scen, seed, fits)
    rep = CL.replay(log_h, spec, card, pmap)
    rows = []
    _, hid_f, _ = session(wname, seed)
    for name, c in cards.items():
        r = dict(scenario=scen, seed=seed, method=name)
        t0 = time.time()
        r.update(CL.closed_loop_errors(c, log_h, spec, card, pmap, horizons=(2.0, 5.0, 10.0), rep=rep))
        m = models.get(name if name != 'prior' else 'nominal')
        if m is not None:
            r.update(M1.prediction_error(m, log_h, hid_h, horizons=(2.0, 5.0)))
        tp = truth_params(hid_f, c.layout.dofs)
        rec = recovery(c, tp, c.layout.dofs)
        r['rec_raw'] = rec['mean_abs_raw']
        r['rec_sf'] = rec['mean_abs_scale_free']
        r['params'] = json.dumps({k: round(v, 3) for k, v in rec['params'].items()})
        r['truth'] = json.dumps({k: round(v, 3) for k, v in tp.items()})
        r['fit_s'] = round(float(fits.get(name, {}).get('seconds', 0.0)), 1)
        print(f'[{scen} s{seed}] {name:8s} cl pos 2/5/10 s {r.get("cl_pos_2s", np.nan):.3f} '
              f'{r.get("cl_pos_5s", np.nan):.3f} {r.get("cl_pos_10s", np.nan):.3f} yaw10 {r.get("cl_yaw_10s", np.nan):.3f} '
              f'cmd {r.get("cl_cmd_rms", np.nan):.3f} | ol pos 2/5 {r.get("pred_pos_2s", np.nan):.3f} '
              f'{r.get("pred_pos_5s", np.nan):.3f} | rec raw {rec["mean_abs_raw"]:.2f} sf {rec["mean_abs_scale_free"]:.2f}'
              f' ({time.time() - t0:.0f} s)', flush=True)
        rows.append(r)
    if task_runs:
        scn = M1.SCENARIOS[mname](seed)
        public = M1.public_info(scn)
        nominal = MM.nominal_model(public['spec'])
        for name in ['team'] + [k for k in ('nominal', 'ee', 'pem', 'cloe', 'cloe+ol', 'mismatch') if k in models]:
            m = None if name == 'team' else models[name]
            t0 = time.time()
            cd, plants = M1.tune(m, scn, public, nominal)
            lg, hd = M1.run_task(scn, seed, cd, m, public)
            met = M1.task_metrics(scn.task, hd['truth'], lg)
            row = next((x for x in rows if x['method'] == (name if name != 'nominal' else 'prior')), None)
            if row is None:
                row = dict(scenario=scen, seed=seed, method=name)
                rows.append(row)
            row.update({f'task_{k}': v for k, v in met.items() if k != 'goals'})
            row['gains'] = json.dumps({a: dict(w=round(p['w'], 3), m=round(p['m'], 2), d=round(p['d'], 2))
                                       for a, p in plants.items()})
            print(f'[{scen} s{seed}] task {name:8s} rms {met["rms_pos"]:.3f} max {met["max_pos"]:.3f} '
                  f'yaw {met["rms_yaw"]:.3f} success {met["success"]} contact {met["contact_s"]:.1f} '
                  f'capt {met.get("captured_ctrl", "")} ({time.time() - t0:.0f} s)', flush=True)
    out = RUNS / f'score_{scen}_s{seed}.json'
    out.write_text(json.dumps(rows, indent=1, default=float))
    return rows


COLS = ['scenario', 'seed', 'method', 'cl_pos_2s', 'cl_pos_5s', 'cl_pos_10s', 'cl_yaw_10s', 'cl_cmd_rms',
        'pred_pos_2s', 'pred_pos_5s', 'rec_raw', 'rec_sf', 'task_rms_pos', 'task_max_pos', 'task_rms_yaw',
        'task_rms_ctrl', 'task_t_capture_ctrl', 'task_success', 'task_contact_s', 'task_energy_kJ', 'fit_s', 'params']


def summarize(out=ROOT / 'results' / 'cloe_world.csv'):
    """All score_*.json -> one CSV (numbers only; no telemetry)."""
    import csv
    rows = []
    for f in sorted(p for p in RUNS.glob('score_*.json') if p.stem.count('.') == 0):
        rows += json.loads(f.read_text())
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, COLS, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--scen', nargs='+', default=['dock', 'fig8'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1])
    ap.add_argument('--stages', nargs='+', default=['fit', 'score'])
    ap.add_argument('--methods', nargs='+', default=['ee', 'pem', 'cloe', 'cloe+ol'])
    ap.add_argument('--no-task', action='store_true')
    ap.add_argument('--summary', action='store_true', help='write results/cloe_world.csv and exit')
    a = ap.parse_args(argv)
    if a.summary:
        summarize()
        return
    for sc in a.scen:
        for s in a.seeds:
            if 'fit' in a.stages:
                fit_all(sc, s, tuple(a.methods))
            if 'score' in a.stages:
                score(sc, s, task_runs=not a.no_task)


if __name__ == '__main__':
    main()
