"""bench/final.py orchestration pieces: seed sets, job building, host assignment, shard executor, blocks."""
import json
import re
import sys
from dataclasses import asdict

import numpy as np

from bench import final as FN
from bench import final_tables as FT


def test_final_sets_are_fresh_and_disjoint_from_dev():
    """SETS['final'] = the blocks declared in BENCHMARKS.md §Final evaluation (data loop D0, 12-07)."""
    F, D = FN.SETS['final'], FN.SETS['dev']
    assert F['detection']['seeds'] == (8_000_000, 8_000_400)
    assert F['ttr']['seeds'] == list(range(8_100_000, 8_100_020))
    assert F['quality']['labels'] == list(range(8_200_000, 8_200_020))
    assert F['quality']['test'] == list(range(8_200_100, 8_200_120))
    assert set(F['quality']['fit']) <= set(F['quality']['labels'])        # training sessions only, inside the block
    assert F['pem_world']['seeds'] == list(range(8_300_000, 8_300_020))
    assert F['generality']['configs'] == [] and F['m1'] is None             # world/generate seeds spent; no M1 block
    assert F['labgen']['select'] == 'labgen_final_seeds' and F['labgen']['n'] == 32
    assert FN.FRESH['labgen'] == ((6_000_000, 6_000_999), (7_000_000, 7_000_999))
    lg = FN.labgen_cells(n=32)
    assert len(lg['core']) == 128 and len(lg['unseen']) == 96
    for blk, vals in (('detection', range(*F['detection']['seeds'])), ('ttr', F['ttr']['seeds']),
                      ('quality_labels', F['quality']['labels']), ('quality_test', F['quality']['test']),
                      ('pem_world', F['pem_world']['seeds']),
                      ('labgen', lg['core'] + lg['unseen'] + lg['fins'])):
        assert all(any(a <= v <= b for a, b in FN.FRESH[blk]) for v in vals), blk
    every_dev = set(range(0, 41_100))
    assert set(range(*F['detection']['seeds'])).isdisjoint(every_dev)
    assert {s + FN.PW_TEST_OFFSET for s in F['pem_world']['seeds']}.isdisjoint(every_dev | set(F['pem_world']['seeds']))
    assert D['osl']['heldout'] is False and D['d1']['synthetic'] is True        # dry runs never touch them
    dev = FN.build_jobs('dev', True, ['osl', 'd1'], {})
    assert all('--real-final' not in j.argv for j in dev) and any('--pseudo' in j.argv for j in dev)
    fin = FN.build_jobs('final', False, ['osl', 'd1'], {})
    assert all('--real-final' in j.argv for j in fin if j.name.startswith('d1_'))
    assert all('--pseudo' not in j.argv for j in fin)


def test_detection_shards_keep_healthy_on_first_seeds():
    jobs = FN.build_jobs('final', False, ['detection'], {'det_shard': 3})
    healthy, seeds, ns = 0, [], 0
    for j in jobs:
        a, b = map(int, j.argv[j.argv.index('--seeds') + 1].split(':'))
        h = int(j.argv[j.argv.index('--healthy') + 1])
        seeds += list(range(a, b))
        healthy += h
        assert h <= b - a and (h == 0 or a < 8_000_000 + FN.SETS['final']['detection']['healthy'])
        ns += int(j.argv[j.argv.index('--sensor-seeds') + 1]) if '--sensors' in j.argv else 0
    assert seeds == list(range(8_000_000, 8_000_400)) and healthy == FN.SETS['final']['detection']['healthy']
    assert ns == FN.SETS['final']['detection']['sensor_seeds']      # sensor cases may span shards


def test_owner_data_jobs_stay_local():
    jobs = FN.build_jobs('dev', True, ['bags', 'owner_boat', 'epsilon', 'bands', 'pem_world', 'd2'],
                         {'old_corpus': True, 'repro': False})
    hosts = [FN.Host('local', 2, 4.0), FN.Host('box2', 64, 500.0, 'x@y', 1)]
    asg = FN.assign(jobs, hosts)
    local = {j.name for j in asg['local']}
    # old field corpus (owner boat, Epsilon) never leaves this machine
    assert {'owner_boat', 'owner_boat_pem_10101', 'epsilon', 'bands_owner_boat', 'bands_epsilon'} <= local
    assert all(j.where in ('any', 'box2') for j in asg['box2'])
    # November bags may go to a rented box (Liam 12-06): all splits and their bands on one host, data copied there
    bag = [j for j in jobs if j.group == 'boat_bags']
    assert {j.name for j in bag} == {'bags_bb_28', 'bags_bb_27', 'bags_bb_x28', 'bands'}
    assert {j.name for j in bag} <= {j.name for j in asg['box2']} and all('boat_bags' in j.needs for j in bag)
    three = hosts + [FN.Host('box3', 64, 500.0, 'x@z', 2)]
    a3 = FN.assign(jobs, three)
    assert len({hn for hn, js in a3.items() for j in js if j.group == 'boat_bags'}) == 1
    loc = FN.build_jobs('dev', True, ['bags', 'bands'], {'bags_where': 'local'})
    assert all(j.name in {x.name for x in FN.assign(loc, hosts)['local']} for j in loc)
    assert FN.makespan(asg['local'], 2) > 0
    assert FN.makespan(asg['local'], 2, slow=3.0) == 3.0 * FN.makespan(asg['local'], 2)
    a, b = FN.Job('a', 'x', [], units=1), FN.Job('b', 'x', [], units=1, after=['a'])
    t = {'x': 100.0}
    assert FN.makespan([a, b], 4, t) == 200.0                   # dependency serialises
    c, d = FN.Job('c', 'x', [], mem_gb=3.0), FN.Job('d', 'x', [], mem_gb=3.0)
    assert FN.makespan([c, d], 4, t, mem_gb=4.0) == 200.0 and FN.makespan([c, d], 4, t, mem_gb=8.0) == 100.0


def test_parse_remote_script(tmp_path):
    p = tmp_path / 'r.sh'
    p.write_text('#!/bin/bash\nH=root@ssh9.vast.ai\nR="ssh -p 12345 -o LogLevel=ERROR"\n')
    assert FN.parse_remote_script(p) == ('root@ssh9.vast.ai', 12345)


def test_shard_runs_deps_and_resumes(tmp_path, monkeypatch):
    run = tmp_path / 'run'
    src = tmp_path / 'src'
    src.mkdir()
    (src / 'okmod.py').write_text('import sys, pathlib; pathlib.Path(sys.argv[1]).write_text("x")\n')
    (src / 'badmod.py').write_text('raise SystemExit(3)\n')
    jobs = [FN.Job('a', 'k', ['okmod', '{run}/a.txt']), FN.Job('b', 'k', ['okmod', '{run}/b.txt'], after=['a']),
            FN.Job('c', 'k', ['badmod']), FN.Job('d', 'k', ['okmod', '{run}/d.txt'], after=['c'])]
    spec = tmp_path / 'local.json'
    spec.write_text(json.dumps([asdict(j) for j in jobs]))
    monkeypatch.chdir(src)
    FN.shard(spec, run, 2, 10.0, sys.executable)
    st = {f.stem: json.loads(f.read_text()) for f in (run / 'status').glob('*.json')}
    assert st['a']['rc'] == 0 and st['b']['rc'] == 0 and st['c']['rc'] == 3 and st['d']['rc'] == -2
    assert (run / 'a.txt').exists() and (run / 'b.txt').exists() and not (run / 'd.txt').exists()
    (run / 'a.txt').unlink()
    FN.shard(spec, run, 2, 10.0, sys.executable)                 # a and b done: not rerun
    assert not (run / 'a.txt').exists()
    state = json.loads((run / 'shard_local.state.json').read_text())
    assert state['complete']


def test_chunk_blocks_split_at_stops_and_length():
    t = np.r_[np.arange(0, 40, 4.0), np.arange(100, 300, 4.0)]
    lab = FT.chunk_blocks(['b'] * len(t), t, gap=4.5, max_s=60.0)
    assert lab[0] == lab[9] != lab[10]                         # stop between 36 and 100 s
    assert len(set(lab)) == 1 + 4                               # 200 s window -> 4 blocks of <= 60 s
    assert len(set(FT.chunk_blocks(['b'] * len(t), t))) == 2 + 7     # default 30 s blocks
    lab2 = FT.chunk_blocks(['b1', 'b2'], [0.0, 0.0])
    assert lab2[0] != lab2[1]


def test_m1_tuning_from_results(tmp_path):
    (tmp_path / 'results').mkdir()
    (tmp_path / 'results' / 'm1.csv').write_text(
        'scenario,seed,method,cfg\ncat_dock,0,ee_quick,"{""smooth_s"": 1.0}"\ncat_dock,0,team,{}\n')
    best = FN.m1_tuning_from_results(tmp_path, tmp_path / 'out.json')
    assert best == {'cat_dock': {'ee_quick': {'smooth_s': 1.0}}}
    assert json.loads((tmp_path / 'out.json').read_text())['cat_dock']['best'] == {'ee_quick': {'smooth_s': 1.0}}


def test_g1_g2_rows_off_by_default_and_one_switch_each():
    import pytest
    base = {j.name for j in FN.build_jobs('final', False, ['generality', 'pem_world'], {'prior': None, 'select': None})}
    assert not any(n.startswith(('gen_prior', 'gen_select', 'pw_prior', 'pw_select')) for n in base)
    fz = {j.name for j in FN.build_jobs('final', False, ['generality', 'pem_world'], {})}     # frozen: G1 + G2 on
    assert all(any(n.startswith(p) for n in fz) for p in ('gen_prior', 'gen_select', 'pw_select', 'gen_b120',
                                                          'gen_prior_b120'))
    assert not any(n.startswith('pw_prior') for n in fz)                      # G1: H1 primary-cell vehicles only
    assert not any(n.startswith(('gen_prior', 'gen_select')) and not n.endswith('_strong') for n in fz)
    J = FN.build_jobs('final', False, ['generality', 'pem_world'], {'prior': 'learned', 'select': 'verify',
                                                                     'prior_pw': True,
                                                                     'prior_cells': ['primary', 'fins', 'named']})
    gen = {tuple(j.argv[j.argv.index('--seeds') + 1].split(',')) for j in J if j.kind == 'generality/config'
           and j.name.endswith('_strong')}
    for kind, flag, val in (('generality_prior/config', '--prior', 'learned'),
                            ('generality_select/arm', '--select', 'verify')):
        js = [j for j in J if j.kind == kind and not j.name.startswith('repro_') and j.name.endswith('_strong')]
        assert {tuple(j.argv[j.argv.index('--seeds') + 1].split(',')) for j in js} == gen   # same configs
        assert all(j.argv[j.argv.index(flag) + 1] == val for j in js)
    pw = {j.argv[-1] for j in J if j.kind == 'pem_world/seed'}
    assert {j.argv[j.argv.index('--seed') + 1] for j in J if j.kind == 'pem_world_prior/seed'} == pw
    assert {j.argv[j.argv.index('--seed') + 1] for j in J if j.name.startswith('pw_select_')} == pw
    with pytest.raises(SystemExit):
        FN.build_jobs('dev', True, ['generality'], {'prior': 'nope'})


def test_g1_g2_tables_pair_units(tmp_path):
    run, res = tmp_path / 'run', tmp_path / 'res'
    res.mkdir()
    sc = lambda v: {m: {str(h): dict(pos=v * h, yaw=v) for h in (1.0, 3.0, 10.0)} for m in ('ee', 'pem')}  # noqa
    for d, v in (('generality', 1.0), ('generality_prior', 0.8)):
        (run / 'out' / d).mkdir(parents=True)
        for s in (0, 1, 2):
            (run / 'out' / d / f'cfg_{s}.json').write_text(json.dumps(dict(
                seed=s, status=dict(ee='ok', pem='crash' if (d, s) == ('generality_prior', 2) else 'ok'),
                score=sc(v), session_sha1=f'sha{s}')))
    (run / 'out' / 'generality_prior' / 'variant.json').write_text(json.dumps(dict(base='default',
                                                                                   variant='learned')))
    assert FT.g1_prior(run, res).startswith('g1_prior: 3 units')
    pr = FT._read(res / 'g1_prior_paired.csv')
    r = [x for x in pr if x['model'] == 'ee' and float(x['horizon']) == 10.0 and x['quantity'] == 'pos'][0]
    assert int(r['wins_a']) == 3
    r = [x for x in pr if x['model'] == 'pem' and float(x['horizon']) == 10.0 and x['quantity'] == 'pos'][0]
    assert (int(r['wins_a']), int(r['wins_b'])) == (2, 1)                        # crashed PEM = a loss
    d = run / 'out' / 'pem_world_select'
    d.mkdir(parents=True)
    (d / 'variant.json').write_text(json.dumps(dict(base='rules', variant='verify')))
    for s in (300, 301):
        pos = {m: {str(h): v for h in (1.0, 3.0, 10.0)} for m, v in (('rules', 1.0), ('verify', 0.5),
                                                                      ('rules_ee', 1.0), ('verify_ee', 1.0))}
        (d / f'pw_select_{s}.json').write_text(json.dumps(dict(
            seed=s, status=dict(rules='ok', verify='ok'), arms={}, pos=pos, yaw=pos)))
    assert 'pem_world: 2 units' in FT.g2_select(run, res)
    pr = FT._read(res / 'g2_select_paired.csv')
    r = [x for x in pr if x['comparison'] == 'verify vs rules' and float(x['horizon']) == 10.0
         and x['quantity'] == 'pos'][0]
    assert int(r['wins_a']) == 2


def test_g2_select_list_one_job_three_arms(tmp_path):
    J = FN.build_jobs('final', False, ['generality', 'pem_world'], {'select': ['verify', 'verify_all'],
                                                                     'verify_all_tiers': ['strong']})
    gs = [j for j in J if j.name.startswith('gen_select')]
    ps = [j for j in J if j.name.startswith('pw_select')]
    assert gs and ps and all(j.argv[j.argv.index('--select') + 1] == 'verify,verify_all' for j in gs + ps)
    assert abs(ps[0].units - (1 + 1.6 + 5.0 * FN.WIDE_REFIT)) < 1e-9
    assert abs(gs[0].units - 6 * (1 + 1.6 + 5.0 * FN.WIDE_REFIT)) < 1e-9
    assert FN.g_arms({'select': 'verify'})['select'] == 'verify'
    run, res = tmp_path / 'run', tmp_path / 'res'
    res.mkdir()
    d = run / 'out' / 'generality_select_strong'
    d.mkdir(parents=True)
    (d / 'variant.json').write_text(json.dumps(dict(base='rules', variant=['verify', 'verify_all'])))
    # 4 configs in 2 families; candidates a (good on family F1), b (good on F2); unit 3: verify deferred
    errs = {0: ('F1', dict(a=0.5, b=2.0)), 1: ('F1', dict(a=0.6, b=2.0)), 2: ('F2', dict(a=2.0, b=0.4)),
            3: ('F2', dict(a=2.0, b=0.5))}
    for u, (fam, ce) in errs.items():
        base = {'rules': 1.0, 'verify': 0.8, 'verify_card': 0.9, 'verify_all': 0.7, 'verify_all_card': 0.75,
                'rules_ee': 1.0, 'verify_ee': 1.0, 'verify_all_ee': 1.0, **{f'cand:{k}': v for k, v in ce.items()}}
        sc = {m: {str(h): dict(pos=v, yaw=v) for h in (1.0, 3.0, 10.0)} for m, v in base.items()}
        arms = dict(rules=dict(mode=None), verify=dict(mode='none' if u == 3 else 'select'),
                    verify_all=dict(mode='select'))
        (d / f'sel_{u}.json').write_text(json.dumps(dict(seed=u, family=fam, submerged=False, arms=arms, score=sc,
                                                         status=dict(rules='ok', verify='ok', verify_all='ok'))))
    note = FT.g2_select(run, res)
    assert 'generality/strong: 4 units' in note and 'deferred verify 1' in note
    ci = {(x['arm'], float(x['horizon']), x['quantity']): x for x in FT._read(res / 'g2_select_ci.csv')}
    assert {'rules', 'verify', 'verify_card', 'verify_all', 'verify_all_card', 'fixed', 'oracle'} <= \
        {a for a, _, _ in ci}
    assert ci[('oracle', 10.0, 'pos')]['role'].startswith('context only')
    assert abs(float(ci[('rules', 10.0, 'pos')]['value']) - 1.0) < 1e-9           # absolute error (m)
    long = FT._read(res / 'g2_select.csv')
    fx = {int(x['unit']): x['fixed_name'] for x in long if x['arm'] == 'fixed' and float(x['horizon']) == 10.0
          and x['quantity'] == 'pos'}
    assert fx == {0: 'b', 1: 'b', 2: 'a', 3: 'a'}               # leave-one-family-out: chosen on the OTHER family
    pr = {(x['comparison'], float(x['horizon']), x['quantity']): x for x in FT._read(res / 'g2_select_paired.csv')}
    r = pr[('verify vs rules', 10.0, 'pos')]
    assert (int(r['n']), int(r['wins_a']), int(r['ties'])) == (4, 3, 1)          # deferral = tie, not excluded
    assert ('verify vs verify_card', 10.0, 'pos') in pr and ('verify_all vs verify', 10.0, 'pos') in pr


def test_ttr_correct_stop_is_terminal_and_oracle_is_context_only(tmp_path):
    run, res = tmp_path / 'run', tmp_path / 'res'
    res.mkdir()
    d = run / 'out' / 'ttr' / 'final'
    d.mkdir(parents=True)
    base = dict(scenario='sc', method='adaptive', ready_s='', false_stop=False, task_err=0.1, success_vs_oracle=True,
                never_ready_feasible=False, false_ready=False)
    rows = [dict(base, seed=0, ready=True, ready_s=300.0, pool_s=300.0, success=True, correct_stop=False),
            dict(base, seed=1, ready=False, pool_s=200.0, success=False, correct_stop=True),     # 'fix thruster X'
            dict(base, seed=2, ready=False, pool_s=1200.0, success=True, correct_stop=False, never_ready_feasible=True)]
    (d / 'a.rows.json').write_text(json.dumps(rows))
    FT.ttr(run, res)
    r = [x for x in FT._read(res / 'ttr_ci.csv') if x['scenario'] == 'ALL'][0]
    from bench import time_to_ready as TT
    assert abs(float(r['ttr_s_mean']) - (300.0 + 200.0 + TT.BUDGET_S) / 3) < 1e-3      # correct stop: its pool time
    assert (int(r['n_correct_stop']), int(r['n_never_ready_feasible'])) == (1, 1)
    for f in ('ttr_ci.csv', 'ttr_paired.csv'):
        if (res / f).exists():
            assert 'oracle' not in (res / f).read_text()
    ctx = FT._read(res / 'ttr_context.csv')
    assert ctx and 'context only' in ctx[0]['label']


def test_g1_pairs_only_matching_session_fingerprints(tmp_path):
    run, res = tmp_path / 'run', tmp_path / 'res'
    res.mkdir()
    sc = lambda v: {m: {str(h): dict(pos=v, yaw=v) for h in (1.0, 3.0, 10.0)} for m in ('ee', 'pem')}  # noqa
    for d, v in (('generality', 1.0), ('generality_prior', 0.5)):
        (run / 'out' / d).mkdir(parents=True)
        for s in (0, 1, 2, 3):
            sha = {('generality_prior', 1): 'other', ('generality_prior', 2): None}.get((d, s), f'sha{s}')
            rec = dict(seed=s, status=dict(ee='ok', pem='ok'), score=sc(v))
            if sha:
                rec['session_sha1'] = sha
            (run / 'out' / d / f'cfg_{s}.json').write_text(json.dumps(rec))
    note = FT.g1_prior(run, res)
    assert 'ERROR' in note and 'mismatch' in note
    r = [x for x in FT._read(res / 'g1_prior_paired.csv') if x['model'] == 'ee' and float(x['horizon']) == 10.0
         and x['quantity'] == 'pos'][0]
    assert r['bench'] == 'generality/fossen'
    assert (int(r['n_fp_match']), int(r['n_fp_mismatch']), int(r['n_fp_missing'])) == (2, 1, 1)
    assert r['fp_mismatch_units'] == '1' and r['fp_missing_units'] == '2'
    assert int(r['n']) == 2 and int(r['wins_a']) == 2                      # never paired across differing sessions


def test_paired_arms_share_a_host_and_split_is_reported(tmp_path):
    opts = {'prior': 'learned', 'select': 'verify', 'prior_tiers': ['strong', 'indep', 'fossen'],
            '_hosts': ['box2', 'box5'], 'prior_pw': True}
    J = FN.build_jobs('final', False, ['generality', 'pem_world', 'ttr'], opts)
    hosts = [FN.Host('local', 4, 8.0), FN.Host('box2', 32, 256.0, 'r@x', 1), FN.Host('box5', 32, 256.0, 'r@y', 2)]
    out = FN.assign(J, hosts)
    where = {j.name: h for h, js in out.items() for j in js}
    groups = {}
    for j in J:
        if j.group:
            groups.setdefault(j.group, set()).add(where[j.name])
    assert groups and all(len(v) == 1 for v in groups.values())
    for t in ('', '_indep', '_strong'):
        assert where[f'gen_6000000_6000005{t}'] == where[f'gen_prior_6000000_6000005{t}']
    assert where['pw_8300000'] == where['pw_prior_8300000']
    assert where['repro_gen_box2'] == 'box2' and where['repro_gen_box5'] == 'box5'      # two-host repeat pinned
    man = dict(set='final', quick=False, benches=['pem_world'], opts=dict(opts, repro=False))
    (tmp_path / 'status').mkdir()
    for n, h in (('pw_8300000', 'a'), ('pw_prior_8300000', 'b'), ('pw_8300001', 'a'), ('pw_prior_8300001', 'a')):
        (tmp_path / 'status' / f'{n}.json').write_text(json.dumps(dict(rc=0, host=h)))
    gh = FN.group_hosts(tmp_path, man)
    assert not gh['ok'] and list(gh['split']) == ['pw_8300000']


def test_session_fingerprint_is_deterministic_and_sensitive():
    from bench import final_jobs as FJ
    from hydroid.log import Log, Stream
    mk = lambda e=0.0: (Log(streams={'odom': Stream(np.arange(5.0), {'pos': np.ones((5, 3)) + e})}),   # noqa
                        dict(t=np.arange(5.0), pos=np.zeros((5, 3))), 1.5)
    assert FJ.session_sha1(mk()) == FJ.session_sha1(mk())
    assert FJ.session_sha1(mk()) != FJ.session_sha1(mk(1e-14))


def test_old_corpus_off_by_default_tiers_and_priority_order():
    J = FN.build_jobs('final', False, FN.BENCHES, {'prior': 'learned', 'select': ['verify', 'verify_all'],
                                                  '_hosts': ['box2', 'box5']})
    names = {j.name for j in J}
    assert not any(n.startswith(('owner_boat', 'epsilon', 'bands_owner', 'bands_eps')) for n in names)
    J2 = FN.build_jobs('final', False, FN.BENCHES, {'old_corpus': True})
    assert 'epsilon' in {j.name for j in J2} and 'owner_boat' in {j.name for j in J2}
    tiers = {j.argv[j.argv.index('--truth') + 1] for j in J if j.kind == 'generality/config'}
    assert tiers == {'strong', 'indep', 'fossen'}
    pri = {j.name: j.priority for j in J}
    g = 'gen_6000000_6000005'
    # headline first: H1 base, H2 (D1, D2 folds), H3, H6 (G2 then G1), H5, H4, H7, the rest
    assert pri[f'{g}_strong'] < pri[f'{g}_indep'] < pri[g] < pri['pw_8300000'] < pri['d2_2025_11_06_manual_chrono0'] \
        < pri['det_8000000_8000002'] < pri[f'gen_select_{g[4:]}_strong'] < pri[f'gen_prior_{g[4:]}_strong'] \
        < pri['bands'] < min(p for n, p in pri.items() if n.startswith('ttr_')) \
        < min(p for n, p in pri.items() if n.startswith('quality_')) < pri['repro_gen_box2']
    assert pri['d1_foldA'] < pri[f'{g}_strong'] and pri['osl'] > pri['quality_fit_8200000']   # long H1-H3 first
    assert not any(n.startswith('m1_') for n in names)                # no declared fresh block for M1
    # plan B knobs: select only on strong, first n configs; verify_all dropped
    J3 = FN.build_jobs('final', False, ['generality'], {'select': 'verify', 'select_tiers': ['strong'],
                                                       'select_configs': 12, 'gen_tiers': ['strong', 'fossen'],
                                                       'repro': False})
    sel = [j for j in J3 if j.name.startswith('gen_select')]
    assert all(j.name.endswith('_strong') for j in sel)
    n_sel = 12 + 12 + min(12, len(FN.labgen_named()))           # first n per list: core, UNSEEN, named
    assert abs(sum(j.units for j in sel) - n_sel * (1 + 1.6 * FN.WIDE_REFIT)) < 1e-9
    J4 = FN.build_jobs('final', False, ['generality'], {'select': ['verify', 'verify_all'],
                                                       'verify_all_tiers': ['fossen'], 'repro': False,
                                                       'select_tiers': ['strong', 'indep', 'fossen']})
    md = {j.name: j.argv[j.argv.index('--select') + 1] for j in J4 if j.name.startswith('gen_select')}
    assert md['gen_select_6000000_6000005'] == 'verify,verify_all' and md['gen_select_6000000_6000005_strong'] == 'verify'
    assert {j.argv[j.argv.index('--truth') + 1] for j in J3} == {'strong', 'fossen'}


def test_repro_table_reports_spread_and_session_match(tmp_path):
    run, res = tmp_path / 'run', tmp_path / 'res'
    res.mkdir()
    for h, v, sha in (('box2', 1.00, 'x'), ('box5', 1.10, 'y')):
        d = run / 'out' / f'repro_{h}' / 'generality'
        d.mkdir(parents=True)
        sc = {'rules': {str(hh): dict(pos=v, yaw=v) for hh in (3.0, 10.0)}}
        (d / 'sel_5000.json').write_text(json.dumps(dict(seed=5000, host=h + '-m', session_sha1=sha, score=sc,
                                                         status=dict(rules='ok'), arms={})))
    note = FT.repro(run, res)
    r = [x for x in FT._read(res / 'repro.csv') if x['quantity'] == 'pos' and float(x['horizon']) == 10.0][0]
    assert r['session_match'] == 'False' and abs(float(r['abs_diff']) - 0.1) < 1e-9 and 'identical 0/1' in note


def test_final_guard_raises_outside_fresh_blocks():
    import copy
    import pytest
    J = FN.build_jobs('final', False, ['detection', 'ttr', 'quality', 'pem_world', 'generality'],
                      {'select': 'verify', 'prior': 'learned', 'sizes': {'detection': 4, 'ttr': 1}})
    src = {j.argv[j.argv.index('--source') + 1] for j in J if '--source' in j.argv}
    assert src == {'labgen', 'labgen_named'}
    assert all(j.argv[j.argv.index('--source') + 1] != 'world' for j in J if j.name.startswith('gen'))
    for name, flag, val in (('det_8000000_8000002', '--seeds', '7999999:8000001'), ('pw_8300000', '--seed', '8300020'),
                            ('quality_fit_8200000', '--test-seeds', '8200099'), ('ttr_', '--seed', '100'),
                            ('gen_6000000_6000005', '--seeds', '41000')):
        bad = copy.deepcopy([j for j in J if j.name.startswith(name)][:1])
        assert bad, name
        a = bad[0].argv
        a[a.index(flag) + 1] = val
        with pytest.raises(SystemExit, match='fresh block|no fresh block'):
            FN.check_fresh(bad)
    w = copy.deepcopy([j for j in J if j.name.startswith('gen_6000000')][:1])
    w[0].argv = [x for x in w[0].argv if x not in ('--source', 'labgen')]       # world/generate: spent, refused
    with pytest.raises(SystemExit, match='no fresh block'):
        FN.check_fresh(w)
    FN.check_fresh(J)
    # M1 has no block: skipped from the final set, and a seeded job of a block-less bench raises
    assert not FN.build_jobs('final', False, ['m1'], {})
    m1 = FN.build_jobs('dev', False, ['m1'], {})[:1]
    with pytest.raises(SystemExit, match='no declared fresh block'):
        FN.check_fresh(m1)
    # dev: world configs, lab/gen opt-in
    dj = FN.build_jobs('dev', True, ['generality'], {'repro': False})
    assert dj and all('--source' not in j.argv for j in dj)
    dl = FN.build_jobs('dev', True, ['generality'], {'repro': False, 'labgen': True})
    assert any('1010000000' in j.argv[j.argv.index('--seeds') + 1] for j in dl)   # lab/gen configuration ids
    assert len({j.name for j in dl}) == len(dl)


def test_d2_chronological_folds_and_tables(tmp_path):
    from bench import final_jobs as FJ
    spans = [FJ.d2_fold_span(1000, k) for k in range(5)]
    assert spans == [(500, 600), (600, 700), (700, 800), (800, 900), (900, 1000)]
    J = FN.build_jobs('final', False, ['d2'], {})
    names = {j.name for j in J}
    for ds in FN.D2_SETS:
        assert f'd2_{ds}' in names and all(f'd2_{ds}_chrono{k}' in names for k in range(5))
    # (the D2 tables are the analysis worker's bench/final_tables.py; its own tests cover them)
    rng = np.random.default_rng(0)
    from bench import d2_protocol as D2
    e = rng.normal(size=(50, 12))
    e[3, 4] = np.nan
    sq = FJ.d2_sq_errors(D2, e, np.ones(12))
    assert set(sq) >= {'raw', 'unit', 'pose', 'pos'} and np.isnan(sq['pos'][3])
    assert abs(sq['pos'][0] - np.sum(e[0, :3] ** 2)) < 1e-12
    assert FJ.d2_horizons(D2) == (10, 50, 150, 500)


def test_cpu_pin_masks_are_disjoint_until_full():
    pin = FN.CpuPin(cpus=range(8), busy=dict)
    a, b, c = pin.take('a', 1), pin.take('b', 3), pin.take('c', 3)
    assert len(a) == 2 and len(b) == 3 and len(c) == 3 and not (set(a) & set(b) | set(a) & set(c) | set(b) & set(c))
    d = pin.take('d', 2)                                     # oversubscribed: the least-used CPUs again
    assert len(d) == 2
    pin.give('b')
    assert sorted(pin.take('e', 3)) == b


def test_h5_unused_windows_and_jobs():
    from bench import bands_gen as BG
    w = BG.unused_windows([(0.0, 100.0), (105.0, 130.0)], [(20.0, 40.0), (60.0, 80.0), (110.0, 125.0)])
    assert w == [(2.5, 20.0), (40.0, 60.0), (80.0, 99.75)]                 # 125-129.75 and 107.5-110 too short
    J = FN.build_jobs('final', False, ['generality', 'pem_world'], {'repro': False})
    b = {j.name: j for j in J if 'bands' in j.name}
    gb = [j for n, j in b.items() if n.startswith('gen_bands_')]
    assert gb and all(n.endswith('_strong') for n in b if n.startswith('gen_bands_'))     # headline tier only
    base = {j.name: j for j in J}
    for j in gb:
        assert j.group == base[j.name.replace('gen_bands_', 'gen_')].group          # same host as its gen_arm shard
        assert j.argv[j.argv.index('--source') + 1] == 'labgen' or 'labgen_named' in j.argv
    assert b['pw_bands_8300000'].group == 'pw_8300000' and 5.0 <= b['pw_bands_8300000'].priority < 6.0
    FN.check_fresh(J)
    assert not [j for j in FN.build_jobs('final', False, ['pem_world'], {'repro': False, 'h5': False})
                if 'bands' in j.name]


def test_h5_table_per_group_scale_and_contrast(tmp_path):
    from bench import bands_gen as BG
    run, res = tmp_path / 'run', tmp_path / 'res'
    res.mkdir()
    rng = np.random.default_rng(1)
    for s in range(6):
        rows = []
        for frame, n in (('cal', 80), ('ref', 60), ('own', 60)):
            for i in range(n):
                for h in (1.0, 3.0, 10.0):
                    rows.append(dict(unit=s, family='rov' if s < 3 else 'mono', frame=frame, t0=float(i), horizon=h,
                                     dist=abs(rng.normal(0, 1.0)) * h, r_q=0.1 * h))   # posterior 10x too narrow
        BG.write_rows(run / 'out' / 'bands_gen_strong' / f'h5_{s}.csv', rows)
    BG.write_rows(run / 'out' / 'bands' / 'h5_pem_world_8300000.csv',
                  [dict(unit=1, family='owner_cat', frame='cal', t0=0.0, horizon=10.0, dist=1.0, r_q=1.0),
                   dict(unit=1, family='owner_cat', frame='ref', t0=1.0, horizon=10.0, dist=1.0, r_q=1.0)])
    note = FT.h5_bands(run, res)
    rows = FT._read(res / 'h5_bands.csv')
    r = [x for x in rows if x['set'] == 'generality/strong' and x['group'] == 'ALL' and x['frame'] == 'ref'
         and float(x['horizon']) == 10.0][0]
    assert 0.8 < float(r['conformal_coverage']) < 0.99 and float(r['posterior_coverage']) < 0.2
    assert int(r['n_groups']) == 6 and int(r['n_units']) == 6
    assert {x['group'] for x in rows if x['set'] == 'generality/strong'} == {'ALL', 'rov', 'mono'}
    pw = [x for x in rows if x['set'] == 'pem_world' and float(x['horizon']) == 10.0 and x['frame'] == 'ref'][0]
    assert int(pw['n_groups_uncalibrated']) == 1 and int(pw['n_test']) == 0     # 1 calibration anchor: no scale
    assert 'generality/strong' in note


def test_cpu_pin_avoids_busy_cpus():
    pin = FN.CpuPin(cpus=range(8), busy=lambda: {0: 1.0, 1: 1.0, 2: 0.9, 3: 0.0, 4: 0.0, 5: 0.1, 6: 1.0, 7: 0.0})
    assert pin.take('a', 3) == [3, 4, 5]                          # 0.1 busy counts as idle (quarter steps)
    assert FN._cpu_busy(0.05)                                     # this machine's /proc/stat parses


def _guard_file(run, **kw):
    g = dict(set='final', requested='paper-method-v1', commit='abc', dirty=False, tag='paper-method-v1', tag_ok=True,
             fresh={k: [list(b) for b in v] for k, v in FN.FRESH.items()}, pw_test_offset=FN.PW_TEST_OFFSET)
    g.update(kw)
    (run / 'inputs').mkdir(parents=True, exist_ok=True)
    (run / 'inputs' / 'final_guard.json').write_text(json.dumps(g))


def test_job_entry_guard_canary_per_bench(tmp_path):
    import pytest
    from bench import final_jobs as FJ
    run = tmp_path / 'run'
    _guard_file(run)
    ok = (('detection', [8_000_000], (), 'world'), ('ttr', [8_100_039], (), 'world'),
          ('quality', [8_200_000], [8_200_119], 'world'), ('pem_world', [8_300_019], (), 'world'),
          ('generality', [6_000_999, 7_000_000], (), 'labgen'), ('generality', ['bluerov2_heavy'], (), 'labgen_named'))
    for bench, seeds, tests, src in ok:
        assert FJ.guard(run, bench, seeds, tests, source=src)
    wrong = (('detection', [100], (), 'world'), ('ttr', [8_000_000], (), 'world'),
             ('quality', [8_200_100], (), 'world'), ('quality', [8_200_000], [8_200_000], 'world'),
             ('pem_world', [8_300_020], (), 'world'), ('pem_world', [300], (), 'world'),
             ('generality', [41_000], (), 'world'), ('generality', [5_000], (), 'labgen'),
             ('generality', ['not_a_vehicle'], (), 'labgen_named'), ('m1', [8_000_000], (), 'world'))
    for bench, seeds, tests, src in wrong:
        with pytest.raises(SystemExit):
            FJ.guard(run, bench, seeds, tests, source=src)
    for bad in (dict(dirty=True), dict(tag_ok=False), dict(fresh={'detection': [[0, 9]]})):
        _guard_file(run, **bad)
        with pytest.raises(SystemExit):
            FJ.guard(run, 'detection', [8_000_000])
    dev = tmp_path / 'dev'                       # not a final run: no seed of any fresh block
    _guard_file(dev, set='dev')
    assert FJ.guard(dev, 'detection', [0, 1]) is False
    with pytest.raises(SystemExit):
        FJ.guard(dev, 'pem_world', [8_300_000])
    with pytest.raises(SystemExit):
        FJ.guard(tmp_path / 'none', 'ttr', [8_100_000])        # no guard file at all = not final
    # the entry points run the guard before any work: detection (wrapper) and the x jobs
    _guard_file(run)
    with pytest.raises(SystemExit, match='outside the declared fresh block'):
        FJ.main(['detection', '--run-dir', str(run), '--seeds', '0:2', '--healthy', '1'])
    with pytest.raises(SystemExit, match='outside the declared fresh block'):
        FJ.main(['pem_world', '--run-dir', str(run), '--seed', '301'])
    with pytest.raises(SystemExit, match='outside the declared fresh block'):
        FJ.main(['ttr', '--run-dir', str(run), '--scenario', 'cat_dock', '--seed', '5', '--group', 'adaptive'])
    with pytest.raises(SystemExit, match='outside the declared fresh block'):
        FJ.main(['quality', '--run-dir', str(run), '--mode', 'labels', '--seeds', '400'])
    with pytest.raises(SystemExit, match='no fresh block'):
        FJ.main(['gen_one', '--run-dir', str(run), '--seed', '41001'])
    det = [j for j in FN.build_jobs('final', False, ['detection'], {})]
    assert all(j.argv[:3] == ['bench.final', 'x', 'detection'] for j in det)


def test_final_cli_frozen_and_slots(tmp_path):
    import argparse
    import pytest
    a = argparse.Namespace(only=None, skip=None, quick=False, force=False, batch='main')
    for k, v in (('only', 'ttr'), ('skip', 'osl'), ('quick', True), ('force', True)):
        b = argparse.Namespace(**{**vars(a), k: v})
        with pytest.raises(SystemExit, match='refused'):
            FN.check_final_cli(b, {})
    with pytest.raises(SystemExit, match='refused'):
        FN.check_final_cli(a, {'sizes': {'detection': 4}})
    with pytest.raises(SystemExit, match='--batch'):
        FN.check_final_cli(argparse.Namespace(**{**vars(a), 'batch': None}), {})
    old = FN.FINAL_TTR_SHIPPED
    try:
        FN.FINAL_TTR_SHIPPED = None
        with pytest.raises(SystemExit, match='slots not decided'):     # an open slot refuses the run
            FN.check_final_cli(a, {})
    finally:
        FN.FINAL_TTR_SHIPPED = old
    with pytest.raises(SystemExit, match='refused'):
        FN.check_final_allowed('paper-method-v1', force=True)
    man = dict(set='final', hosts=[dict(name='local', procs=1, mem_gb=1.0)], jobs={}, source={})
    (tmp_path / 'manifest.json').write_text(json.dumps(man))
    with pytest.raises(SystemExit, match='rebuild is refused'):
        FN.resume(tmp_path, rebuild=True)
    assert set(FN.SETS['final']['batches']) == {'main', 'ttr'} and 'ttr' not in FN.SETS['final']['batches']['main']


def test_planned_units_hosts_and_ttr_env(tmp_path, monkeypatch):
    import pytest
    J = FN.build_jobs('final', False, ['generality', 'pem_world', 'ttr', 'quality', 'detection', 'd2'],
                      {'_hosts': ['cpu2', 'cpu5']})
    pu = FN.planned_units(J, 'final')
    assert len(pu['pem_world']) == 20 and len(pu['detection']) == 400 and len(pu['ttr']) == 20 * 6
    assert set(pu) >= {'generality/strong', 'generality/indep', 'generality/fossen', 'quality', 'd2'}
    assert len(pu['generality/strong']) == 128 + 96 + len(FN.labgen_named())
    assert '2025_11_06_manual/chrono4of5' in pu['d2'] and 'test|8200119' in pu['quality']
    rep = {j.where for j in J if j.name.startswith('repro_')}
    assert rep == {'cpu2', 'cpu5'}
    assert not [j for j in FN.build_jobs('final', False, ['generality'], {'_hosts': ['cpu2']}) if 'repro' in j.name]
    hosts = [FN.Host('local', 4, 8.0), FN.Host('cpu5', 8, 64.0, 'r@y', 2, '/x/remote5.sh')]
    with pytest.raises(SystemExit, match='pinned to cpu2'):
        FN.assign([j for j in J if j.name.startswith('repro_')], hosts)
    bags = FN.build_jobs('final', False, ['bags'], {})
    with pytest.raises(SystemExit, match='@remote2.sh'):               # owner bags never on a box without them
        FN.assign(bags, hosts)
    ok = FN.assign(bags, hosts + [FN.Host('cpu2', 8, 64.0, 'r@x', 1, '/x/remote2.sh')])
    assert len(ok['cpu2']) == len(bags)
    t = [j for j in J if j.kind == 'ttr/job']
    assert {j.name.rsplit('_', 1)[1] for j in t} == {'adaptive', 'standard', 'manual', 'reference'}
    assert all(j.env == FN.FINAL_TTR_ENV for j in t)
    monkeypatch.setenv('TTR_ROTATE', '1')
    env = FN.job_env(tmp_path, extra=t[0].env)
    assert env['TTR_ROTATE'] == '0'                                    # the job's pinned value, not the shell's
    assert 'TTR_ROTATE' not in FN.job_env(tmp_path)                    # never inherited


def test_shard_reruns_a_failed_job_once_and_leaves_status(tmp_path):
    from dataclasses import asdict
    run = tmp_path / 'run'
    j = FN.Job('bad', 'x/y', ['json.tool', str(tmp_path / 'missing.json')])
    spec = tmp_path / 'local.json'
    spec.write_text(json.dumps([asdict(j)]))
    FN.shard(spec, run, 1, 1.0, sys.executable)
    st = json.loads((run / 'status' / 'bad.json').read_text())
    first = json.loads((run / 'status' / 'bad.attempt1.json').read_text())
    assert st['status'] == 'failed' and st['attempt'] == 2 and st['error'] and first['attempt'] == 1


def test_g1_budget_pair_and_truncation():
    from bench import final_jobs as FJ
    from hydroid.log import Log, Stream
    J = FN.build_jobs('final', False, ['generality'], {'repro': False})
    b = [j for j in J if j.kind == 'generality_budget/config']
    pr = [j for j in J if j.kind == 'generality_prior/config']
    base = {j.name: j for j in J}
    assert b and all(j.name.endswith('_strong') and j.argv[j.argv.index('--fit-s') + 1] == '120' for j in b)
    assert {j.argv[j.argv.index('--seeds') + 1] for j in b if '--prior' in j.argv} \
        == {j.argv[j.argv.index('--seeds') + 1] for j in b if '--prior' not in j.argv} \
        == {j.argv[j.argv.index('--seeds') + 1] for j in pr}
    for j in b + pr:
        assert j.group == base[re.sub(r'^gen_(prior_)?(b120_)?', 'gen_', j.name)].group
    cells = FN.labgen_cells(n=32)
    prim = set(cells['core'] + cells['unseen'])
    assert all(int(x) in prim for j in pr for x in j.argv[j.argv.index('--seeds') + 1].split(','))
    t = np.arange(0.0, 300.0, 0.1)
    log = Log({}, {'odom': Stream(t + 5, {'pos': np.zeros((t.size, 3))}), 'thrusters': Stream(t[::2] + 5, {'a': np.zeros((t[::2].size, 4))})})
    lg, tr, amp = FJ.truncate_session((log, dict(t=t + 5, pos=np.zeros((t.size, 3))), 0.3), 120)
    assert lg.span()[1] <= 125.0 + 1e-9 and lg['thrusters'].t.max() <= 125.0 and tr['pos'].shape[0] == lg['odom'].t.size
    assert amp == 0.3 and FJ.budget_suffix(120) == '_b120' and FJ.budget_suffix(None) == ''
