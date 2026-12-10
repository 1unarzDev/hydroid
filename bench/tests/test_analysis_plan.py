"""The paper's analysis (bench/final_tables.py, bench/stats.py) matches the measurement plan: failures are scored as
losses, inf survives the bootstrap, D2 horizons are 1/3/10 s, false ready never earns a ready time, every planned table
exists, and the headline cells are fixed."""
import json

import numpy as np

from bench import d2_protocol as D2
from bench import final_tables as FT
from bench import stats as S
import pytest


@pytest.fixture(autouse=True)
def _few_resamples():
    nb = FT.NB
    FT.NB = 300                     # the paper's 10k only changes interval precision; tests check the rules
    yield
    FT.NB = nb


# ------------------------------------------------------------------------------------------------ stats
def test_paired_failure_is_a_loss_never_dropped():
    a = np.array([1.0, 2.0, np.nan, np.inf, 1.0])
    b = np.array([2.0, 2.0, 1.0, 1.0, np.inf])
    p = S.paired(a, b, n_boot=500)
    assert p['n'] == 5 and p['n_fail_a'] == 2 and p['n_fail_b'] == 1
    assert (p['wins_a'], p['wins_b'], p['ties']) == (2, 2, 1)       # NaN (missing) and inf both lose for a
    q = S.paired([np.nan, 1.0], [np.nan, 2.0], n_boot=200)
    assert q['n'] == 2 and q['ties'] == 1                           # both failed = tie, still counted
    r = S.paired([1.0, 5.0], [2.0, 1.0], exclude=[False, True], n_boot=200)
    assert r['n'] == 1 and r['n_excluded'] == 1


def test_log_ratio_failure_rules():
    lr = S.log_ratio([1.0, np.inf, 1.0, np.inf, np.nan], [2.0, 1.0, np.inf, np.inf, 1.0])
    assert np.isclose(lr[0], np.log(0.5)) and lr[1] == np.inf and lr[2] == -np.inf and lr[3] == 0.0
    assert lr[4] == np.inf


def test_bootstrap_handles_inf():
    # 3 of 10 failures: the median log-ratio stays finite, its CI is finite on the lower side, upper can be inf
    a = np.array([0.5] * 7 + [np.inf] * 3)
    b = np.ones(10)
    p = S.paired_lr(a, b, n_boot=2000, seed=1)
    assert p['n_fail_a'] == 3 and p['wins'] == 7 and p['losses'] == 3
    assert np.isclose(p['med_lr'], np.log(0.5)) and np.isfinite(p['med_lr_lo'])
    assert p['med_lr_lo'] <= p['med_lr'] <= p['med_lr_hi']
    assert np.isfinite(p['mean_lr']) and p['mean_lr'] > np.log(0.5)      # capped failures pull the mean up
    assert p['mean_lr_strict'] == np.inf
    # majority failed -> the median is inf (a loss), never a finite number from the successes
    q = S.paired_lr([np.inf] * 6 + [0.1] * 4, np.ones(10), n_boot=500)
    assert q['med_lr'] == np.inf
    # deterministic: fixed seed -> identical interval
    assert S.paired_lr(a, b, n_boot=2000, seed=1) == p
    assert S.rmedian([-np.inf, np.inf]) == 0.0 and S.rmedian([1.0, np.inf]) == np.inf
    c = S.ci([1.0, 2.0, np.inf, 3.0], np.median, n_boot=500, dropna=False)
    assert c.n_rows == 4 and np.isclose(c.est, 2.5) and c.hi == np.inf


def test_clopper_pearson():
    lo, hi = S.clopper_pearson(0, 20)
    assert lo == 0.0 and abs(hi - 0.1684) < 1e-3
    lo, hi = S.clopper_pearson(20, 20)
    assert hi == 1.0 and abs(lo - 0.8316) < 1e-3


# ------------------------------------------------------------------------------------------------ D2 horizons
def test_d2_horizons_are_seconds():
    assert D2.DT == 0.02 and D2.HORIZONS_S == (1.0, 3.0, 10.0)
    assert D2.HORIZONS == (50, 150, 500)
    assert D2.HOME_H == 10 and D2.D2_HORIZONS == (10, 50, 150, 500) and D2.HOME_HORIZONS == (1, 10, 100)
    e = np.zeros((3, 12))
    e[0, :3] = [3.0, 4.0, 0.0]
    e[0, 6] = 10.0                                   # velocity error does not enter the displacement
    e[2, 5] = np.nan
    k = D2.sq_errors(e, np.ones(12))
    assert np.isclose(np.sqrt(k['pos'][0]), 5.0) and np.isnan(k['pos'][2]) and np.isnan(k['raw'][2])


# ------------------------------------------------------------------------------------------------ TTR
def test_false_ready_counts_as_budget():
    budget = 1200.0
    good = dict(ready=True, ready_s=300.0, pool_s=300.0, success=True, never_ready_feasible=False)
    false = dict(ready=True, ready_s=100.0, pool_s=100.0, success=False, never_ready_feasible=False)
    stop = dict(ready=False, ready_s='', pool_s=250.0, success=False, correct_stop=True, never_ready_feasible=False)
    crash = dict(error='boom', ready=True, ready_s=50.0)
    assert FT.ttr_seconds(good, budget) == 300.0
    assert FT.ttr_seconds(false, budget) == budget and FT.ttr_false_ready(false)
    assert FT.ttr_seconds(stop, budget) == 250.0
    assert FT.ttr_seconds(crash, budget) == budget and not FT.ttr_success(crash)


def test_h4_table_counts_reachable_and_missing(tmp_path):
    run, res = tmp_path / 'run', tmp_path / 'res'
    d = run / 'out' / 'ttr' / 'final'
    d.mkdir(parents=True)
    res.mkdir()
    base = dict(scenario='sc', ready_s='', false_stop=False, task_err=0.1, never_ready_feasible=False,
                correct_stop=False, pool_s=1200.0)
    rows = [dict(base, seed=0, method='adaptive', ready=True, ready_s=300.0, success=True, reachable=True),
            dict(base, seed=1, method='adaptive', ready=True, ready_s=100.0, success=False, reachable=True),
            dict(base, seed=0, method='standard', ready=True, ready_s=900.0, success=True, reachable=True),
            dict(base, seed=1, method='standard', ready=False, success=False, reachable=True),
            dict(base, seed=0, method='team', ready=False, success=False, reachable=True),
            dict(base, seed=1, method='team', ready=False, success=False, reachable=True)]
    (d / 'a.rows.json').write_text(json.dumps(rows))
    (run / 'manifest.json').write_text(json.dumps({'planned': {'ttr': ['sc|0', 'sc|1', 'sc|2']}}))
    FT.HEADLINES.clear()
    FT.ttr(run, res)
    h = {r['method']: r for r in FT._read(res / 'h4_ttr.csv') if r['scenario'] == 'ALL'}
    assert set(h) == {'adaptive', 'standard', 'team'}
    a = h['adaptive']
    assert int(a['n_units']) == 3 and int(a['n_error']) == 1          # planned sc|2 has no row: a failure
    assert int(a['false_ready_k']) == 1 and int(a['false_ready_n']) == 3
    assert float(a['false_ready_cp_lo']) > 0 and float(a['false_ready_cp_hi']) < 1
    assert int(a['n_reachable']) == 2
    assert np.isclose(float(a['ttr_reach_mean_s']), (300.0 + 1200.0) / 2)   # false ready = budget
    assert 'trivial floor' in h['team']['role']
    assert any(x['claim'] == 'H4' for x in FT.HEADLINES)


# ------------------------------------------------------------------------------------------------ H1
def test_h1_missing_and_crashed_are_losses():
    rows = []
    for s in range(6):
        r = dict(seed=str(s), family='rov', steering='thruster_steered', st_pem='ok')
        for h in ('1', '3', '10'):
            for m, v in (('zero', 2.0), ('const_vel', 1.5), ('ee', 1.0), ('pem', 0.5), ('truth', 0.1)):
                r[f'{m}_pos_{h}'] = v
                r[f'{m}_yaw_{h}'] = v
        rows.append(r)
    rows[0]['pem_pos_10'] = 'inf'
    rows[0]['st_pem'] = 'crash'
    plan = [str(s) for s in range(8)]                 # 6, 7 planned, never produced a record
    FT.HEADLINES.clear()
    pr, ab = FT.h1_tier('strong', rows, plan, None)
    r = [x for x in pr if x['steering'] == 'thruster_steered' and x['group'] == 'ALL' and x['horizon'] == 10.0
         and x['comparison'] == 'pem vs ee'][0]
    assert r['n'] == 8 and r['n_fail_a'] == 3 and r['n_fail_b'] == 2
    assert (r['wins'], r['losses'], r['ties']) == (5, 1, 2)
    assert r['headline'] == 'HEADLINE' and FT.HEADLINES[0]['claim'] == 'H1'
    pa = [x for x in ab if x['model'] == 'pem' and x['group'] == 'ALL' and x['horizon'] == 10.0
          and x['quantity'] == 'pos' and x['steering'] == 'thruster_steered'][0]
    assert pa['n'] == 8 and pa['n_fail'] == 3
    fin = [x for x in pr if x['steering'] == 'fin_steered']
    assert fin and all(x.get('note') == 'no data' for x in fin)      # the cell exists, empty


# ------------------------------------------------------------------------------------------------ D1 / D2
def _npz(path, models, n, rng, runs=None, scale=None, H=(50, 150, 500, 10)):
    e = {}
    for h in H:
        if runs is not None:
            e[f'run|{h}'] = np.array(runs[:n]).astype(str)
        for m in models:
            for tag in ('', '_x0causal'):
                for kind in ('raw', 'unit', 'pose', 'pos'):
                    v = rng.random(n) * (scale or {}).get(m, 1.0)
                    e[f'{m}|{h}|{tag}|{kind}'] = v
    np.savez(path, **e)


def test_d1_failed_fit_is_a_loss_and_two_stage(tmp_path):
    run, res = tmp_path / 'run', tmp_path / 'res'
    d = run / 'out' / 'd1'
    d.mkdir(parents=True)
    res.mkdir()
    rng = np.random.default_rng(0)
    runsA = ['r1'] * 1000 + ['r2'] * 1000
    runsB = ['r3'] * 1000 + ['r4'] * 1000
    _npz(d / 'fitA_errs.npz', ['hydroid_pem', 'hydroid_ee', 'hold_x0'], 2000, rng, runsA,
         {'hydroid_pem': 0.25, 'hydroid_ee': 1.0})
    _npz(d / 'fitB_errs.npz', ['hydroid_ee', 'hold_x0'], 2000, rng, runsB)           # PEM fit failed on fold B
    for f in ('A', 'B'):
        (d / f'fit{f}.csv').write_text('dataset,model,horizon,metric,value,fold_fit\n' +
                                       ('D1,hydroid_pem,0,fit_failed,1,B\n' if f == 'B' else ''))
    FT.HEADLINES.clear()
    note = FT.d1(run, res)
    assert 'failed fits 1' in note
    pr = [r for r in FT._read(res / 'h2_d1_paired.csv') if r['comparison'] == 'hydroid_pem vs hydroid_ee'
          and r['start'] == 'x0causal']
    assert {float(r['horizon_s']) for r in pr} == {0.2, 1.0, 3.0, 10.0}
    r10 = [r for r in pr if float(r['horizon_s']) == 10.0][0]
    assert int(r10['n']) == 8 and int(r10['n_fail_a']) == 4 and int(r10['losses']) >= 4
    assert r10['ci_scope'] == 'two-stage' and r10['headline'] == 'HEADLINE'
    assert FT.HEADLINES[0]['claim'] == 'H2'


def test_d2_within_recording_and_home_metric(tmp_path):
    run, res = tmp_path / 'run', tmp_path / 'res'
    d = run / 'out' / 'd2'
    d.mkdir(parents=True)
    res.mkdir()
    rng = np.random.default_rng(1)
    for k in range(5):
        stem = f'2025_11_06_manual_chrono{k}'
        _npz(d / f'{stem}_errs.npz', ['hydroid_pem', 'hydroid_ee', 'koopman_edmdc_rbf'], 1000, rng)
        (d / f'{stem}.csv').write_text('dataset,model,horizon,metric,value\n')
    FT.d2(run, res)
    hp = FT._read(res / 'h2_d2_paired.csv')
    pooled = [r for r in hp if r['dataset'] == '2025_11_06_manual/chrono5 pooled']
    assert pooled and all(r['ci_scope'] == 'within-recording' for r in hp)
    assert {float(r['horizon_s']) for r in pooled} >= {1.0, 3.0, 10.0}
    home = [r for r in FT._read(res / 'd2_ci.csv') if r.get('role', '').startswith('D2 home metric')]
    assert home and all(r['horizon'] == '10' and r['start'] == 'mocap_x0' for r in home)


# ------------------------------------------------------------------------------------------------ H7 / tables
def test_h7_per_label_and_floor():
    ses = [dict(seed=1, rows=[dict(label='trusted', truth=[]), dict(label='invalid', truth=['reset']),
                              dict(label='degraded', truth=['wall']), dict(label='trusted', truth=['near_wall'])]),
           dict(seed=2, error='crash', rows=[])]
    out = FT.h7_rows(ses, 'pool', 'primary')
    g = {(r['method'], r['label']): r for r in out}
    assert set(r['label'] for r in out) == set(FT.H7_LABELS)
    assert g[('hydroid', 'invalid')]['tp'] == 1 and g[('hydroid', 'suspect')]['n_true'] == 1
    assert g[('floor: all trusted', 'trusted')]['n_pred'] == 4 and g[('floor: all trusted', 'trusted')]['tp'] == 1
    assert g[('hydroid', 'trusted')]['n_failed_sessions'] == 1


def test_every_planned_table_and_headline_row_exist(tmp_path):
    run, res = tmp_path / 'run', tmp_path / 'res'
    (run / 'out').mkdir(parents=True)
    FT.all_tables(run, res, n_boot=200)
    FT.NB = 300
    for t in FT.PLANNED_TABLES:
        assert (res / t).exists() and (res / t).read_text().startswith('note\nno data')
    hl = FT._read(res / 'HEADLINES.csv')
    assert [h['claim'] for h in hl] == list(FT.CLAIMS) and all('no data' in h['what'] for h in hl)
