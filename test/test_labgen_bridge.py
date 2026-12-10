"""lab/gen -> world bridge (world/from_labgen.py) and the bench/generality.py lab/gen source switch: converter shape
and physical sanity, seed-block guards, world/generate sessions unchanged, one tiny end-to-end session. DEV lab/gen
seeds only (0-999); fresh seeds are only ever passed to the guards, which must raise before any vehicle is built."""
import importlib.util
import json
import subprocess
import sys

import numpy as np
import pytest

from conftest import ROOT

FAMILIES = ('rov', 'torpedo', 'mono', 'multi', 'sphere', 'glider', 'workclass')
NAMED = ('bluerov2_heavy', 'remus100', 'otter', 'cybership2', 'roboboat_cat')


def _M6(v):
    M = np.zeros((6, 6))
    M[:3, :3] = v.mass * np.eye(3)
    M[3:, 3:] = v.inertia_cg
    rg = np.asarray(v.r_g, float)
    S = np.array([[0, -rg[2], rg[1]], [rg[2], 0, -rg[0]], [-rg[1], rg[0], 0]])
    M[:3, 3:], M[3:, :3] = -v.mass * S, v.mass * S
    return M + v.added_mass


CASES = [(f, s, None) for f in FAMILIES for s in (0, 7)] + [('named', 0, n) for n in NAMED]


@pytest.mark.parametrize('family,seed,name', CASES)
def test_converter_shape_and_physics(family, seed, name):
    from world import from_labgen as FL, vehicles as WV
    prof = FL.profile(family, seed, name=name)
    v = WV.from_profile(prof)
    gen = prof['generator']
    assert gen['source'] == 'labgen' and gen['seed'] == seed
    assert v.mass > 0 and np.all(np.linalg.eigvalsh(v.inertia_cg) > 0)
    assert np.allclose(v.added_mass, v.added_mass.T)
    assert np.linalg.eigvalsh(_M6(v)).min() > 0                       # rigid + added mass positive definite
    assert np.all(np.diag(v.lin_damp) >= 0) and np.all(v.quad_damp >= 0)
    assert np.linalg.eigvalsh(0.5 * (v.lin_damp + v.lin_damp.T)).min() >= 0   # dissipative (the plant checks it)
    assert 1 <= v.n_thr <= 8 and v.n_srv <= 4
    for t in v.thrusters:
        assert t.thrust_scale > 0 and 0 < t.rev_ratio <= 1.5 and t.db_lo < 1500 < t.db_hi and t.tau > 0
        assert abs(np.linalg.norm(t.dir) - 1) < 1e-6
    assert v.surface == (gen['gtype'] == 'hull')
    # restoring: ASVs float near their columns' waterline, submerged craft are trimmed light, CB above CG
    if v.surface:
        cols = np.asarray(v.columns)
        under = np.clip(cols[:, 2] + cols[:, 4] / 2, 0, None)          # column depth below z = 0
        disp = float(np.sum(cols[:, 3] * np.minimum(under, cols[:, 4])))
        assert abs(997.0 * disp / v.mass - 1) < 0.08
    else:
        assert v.volume * 997.0 > v.mass                              # light in the pool water
        assert v.r_b[2] < v.r_g[2]


@pytest.mark.parametrize('family,seed,name', [('rov', 3, None), ('sphere', 2, None), ('named', 0, 'bluerov2_heavy'),
                                              ('multi', 1, None)])
def test_description_from_prior_chain_not_truth(family, seed, name):
    """The VehicleSpec's mass, inertia and thrust gains come from the PRIOR chain (+ team description errors), never
    from the truth chain (REALITY §2)."""
    from world import from_labgen as FL
    prof = FL.profile(family, seed, name=name)
    d, card = FL.design_of(prof)
    sp = FL.description(prof)
    pc, tc = card['prior_raw'], card['truth_raw']
    de = prof['generator']['description']
    assert sp.mass == pytest.approx(pc['m'] * de['mass_factor'], rel=0.06)
    Ip = np.diag(pc['I']) * np.asarray(de['inertia_factor'])
    assert np.allclose(np.diag(sp.inertia), Ip, rtol=0.06)
    kf = np.array([t.kf for t in sp.thrusters])
    assert np.allclose(kf, np.round(pc['fmax'], 1), atol=0.051)
    assert not np.allclose(kf, np.round(tc['fmax'], 1), rtol=0.02)       # truth thrust differs from the prior's
    assert not np.allclose(np.diag(sp.inertia), np.diag(tc['I']), rtol=0.01)


def test_seed_blocks_and_ids():
    from bench import generality as G
    assert G.labgen_family_of(6_000_000) == 'rov' and G.labgen_family_of(6_000_003) == 'multi'
    assert G.labgen_family_of(7_000_002) == 'sphere' and G.labgen_family_of(7_000_000) == 'glider'
    ids = G.labgen_fresh_ids()
    assert len(ids['core']) == 1000 and len(ids['unseen']) == 1000 and len(ids['named']) == len(NAMED)
    for cid in ids['core'] + ids['unseen'] + ids['named']:
        fam, seed, nm = G.parse_labgen(cid)
        assert G.labgen_block(fam, seed) == 'fresh'
        assert G.labgen_id(fam, seed, nm) == cid
    for fam in FAMILIES:
        assert sum(G.parse_labgen(c)[0] == fam for c in ids['core'] + ids['unseen']) >= 250
    assert G.labgen_block('rov', 999) == 'dev' and G.labgen_block('sphere', 0) == 'dev'
    for fam, seed in (('rov', 1000), ('rov', 6_000_001), ('rov', 6_001_000), ('sphere', 6_000_000),
                      ('sphere', 7_000_000), ('glider', 7_001_000), ('torpedo', 5_000_000), ('mono', 2_000_000)):
        assert G.labgen_block(fam, seed) is None


@pytest.fixture
def no_build(monkeypatch):
    """Any attempt to build a lab/gen vehicle fails the test (guards must raise first)."""
    from world import from_labgen as FL

    def boom(*a, **k):
        raise AssertionError('a guarded seed reached the vehicle builder')
    monkeypatch.setattr(FL, 'profile', boom)


def test_guards_raise_before_building(no_build, monkeypatch, tmp_path):
    from bench import generality as G
    monkeypatch.delenv('HYDROID_FINAL_RUN', raising=False)
    monkeypatch.delenv('HYDROID_LABGEN_SET', raising=False)
    # dev context: fresh seeds refused, undeclared seeds refused
    for args, kw in ((6_000_001, dict(source='labgen')), (7_000_002, dict(source='labgen')),
                     ('remus100:6000000', dict(source='labgen_named')), (G.labgen_id('workclass', 7_000_002), {}),
                     (1000, dict(source='labgen')), (G.labgen_id('sphere', 7_000_000), {})):
        with pytest.raises(G.SeedBlockError):
            G.Config(args, **kw)
    # final context without the method tag: fresh refused; final context with a dev seed: refused
    with pytest.raises(G.SeedBlockError, match='method tag'):
        G.check_labgen('rov', 6_000_000, context=('final', False))
    with pytest.raises(G.SeedBlockError, match='outside its fresh block'):
        G.check_labgen('rov', 4, context=('final', True))
    with pytest.raises(G.SeedBlockError, match='no declared block'):
        G.check_labgen('rov', 6_000_001, context=('final', True))          # wrong family for the residue
    assert G.check_labgen('rov', 6_000_000, context=('final', True)) == 'fresh'
    # a final run's manifest: set 'final' from a dirty (working-tree) snapshot does not count as tagged
    run = tmp_path / 'run'
    run.mkdir()
    (run / 'manifest.json').write_text('{"set": "final", "source": {"dirty": true}}')
    monkeypatch.setenv('HYDROID_FINAL_RUN', str(run))
    assert G.run_context() == ('final', False)
    with pytest.raises(G.SeedBlockError):
        G.Config(6_000_000, source='labgen')
    with pytest.raises(G.SeedBlockError):
        G.Config(5, source='labgen')                                       # dev seed inside a final run
    (run / 'manifest.json').write_text('{"set": "dev", "source": {"dirty": true}}')
    assert G.run_context() == ('dev', False)
    with pytest.raises(G.SeedBlockError):
        G.Config('otter:6000000', source='labgen_named')


def _head_generality():
    """bench/generality.py as committed (HEAD), importable next to the working tree's world/."""
    src = subprocess.run(['git', 'show', 'HEAD:bench/generality.py'], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout
    if 'labgen' in src:
        pytest.skip('HEAD already contains the lab/gen switch')
    spec = importlib.util.spec_from_loader('generality_head', loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__file__ = str(ROOT / 'bench' / 'generality.py')
    exec(compile(src, 'generality_head', 'exec'), mod.__dict__)
    return mod


@pytest.mark.parametrize('seed', [2003, 2010])
def test_world_generate_sessions_bit_identical(seed):
    """The switch is additive: a world/generate configuration gives the same description and bit-identical
    sessions under the committed bench/generality.py and the working tree's."""
    from bench import generality as G
    H = _head_generality()
    a, b = G.Config(seed, version=2), H.Config(seed, version=2)
    assert a.seed == b.seed and a.pool.name == b.pool.name and a.summary == b.summary
    assert a.spec.mass == b.spec.mass and [t.kf for t in a.spec.thrusters] == [t.kf for t in b.spec.thrusters]
    la, ta, _ = G.session(a, 12.0, a.fit_seed, 'holds')
    lb, tb, _ = H.session(b, 12.0, b.fit_seed, 'holds')
    for k in ('pos', 'nu', 'q', 'contact'):
        assert np.array_equal(np.asarray(ta[k]), np.asarray(tb[k])), k
    assert np.array_equal(la['odom']['pos'], lb['odom']['pos'])
    assert np.array_equal(la['thrusters']['a'], lb['thrusters']['a'])


def test_tiny_end_to_end():
    """One dev lab/gen vehicle: sessions simulate, the check runs, EE fits, and the scorer returns finite errors."""
    from bench import epsilon_scoring as S
    from bench import generality as G
    from hydroid import check as CK
    from hydroid.est import dataset as D, fit as F
    cfg = G.Config(0, source='labgen', family='rov')
    assert cfg.seed == G.labgen_id('rov', 0) and cfg.gen['source'] == 'labgen'
    flog, ftr, _ = G.session(cfg, 60.0, cfg.fit_seed, 'holds')
    tlog, ttr, _ = G.session(cfg, 30.0, cfg.test_seed, 'pilot')
    assert np.all(np.isfinite(ftr['nu'])) and np.all(np.isfinite(ttr['nu']))
    res = CK.thrusters(flog, cfg.spec)
    assert len(res.verdicts) == cfg.spec.n
    spec_c, _ = G.corrected_spec(cfg.spec, res)
    f = F.fit(D.build(flog), spec_c, actuator='thrusters')
    models = [S.Zero(), S.ConstVel(), G.EE6(f.physical(), f.current, 'ee', cfg.veh.n_thr)]
    sc, _, t0s = G.score(models, tlog, ttr, cfg.sub)
    assert len(t0s) >= 2
    for m in ('zero', 'const_vel', 'ee'):
        assert np.isfinite(sc[m][1.0]['pos'])


def test_cli_seed_parts():
    from bench import generality as G
    ids = G._seeds('lg:sphere:0-2,lg:named:otter:1,5')
    assert ids == [G.labgen_id('sphere', k) for k in range(3)] + [G.labgen_id('named', 1, 'otter'), 5]


def test_final_selection_rule_on_a_dev_block(no_build, monkeypatch):
    """labgen_final_seeds walks the family's seeds in order, keeps the first n thruster-steered ones and lists the
    fin-steered ones met on the way (classifier stubbed: no design is built); on the real fresh block it is guarded."""
    from bench import generality as G
    fin = {1, 9, 13}
    monkeypatch.setattr(G, 'labgen_steering', lambda f, s, n=None: 'fin_steered' if s in fin else 'thruster_steered')
    sel = G.labgen_final_seeds('torpedo', n=3, block=(0, 999))
    assert sel == dict(primary=[5, 17, 21], fin_steered=[1, 9, 13])
    monkeypatch.delenv('HYDROID_FINAL_RUN', raising=False)
    monkeypatch.delenv('HYDROID_LABGEN_SET', raising=False)
    with pytest.raises(G.SeedBlockError):
        G.labgen_final_seeds('sphere', n=2)


def test_steering_flag():
    from world import from_labgen as FL
    for fam, seed, name in (('torpedo', 0, None), ('named', 0, 'remus100'), ('rov', 0, None), ('glider', 0, None)):
        p = FL.profile(fam, seed, name=name)
        v = __import__('world.vehicles', fromlist=['x']).from_profile(p)
        assert p['generator']['steering'] == ('fin_steered' if v.n_srv else 'thruster_steered')
    assert FL.profile('named', 0, name='remus100')['generator']['steering'] == 'fin_steered'


def test_steering_column_every_config(tmp_path):
    """CSV 'steering' is 'fin' | 'thruster' for world/generate and lab/gen configs; truth_* columns exist."""
    from bench import generality as G
    assert G.steering_of(G.Config(2002)) == 'fin' and G.steering_of(G.Config(2001)) == 'thruster'
    assert G.steering_of(G.Config(G.labgen_id('named', 0, 'remus100'))) == 'fin'
    assert G.steering_of(G.Config(G.labgen_id('rov', 0))) == 'thruster'
    (tmp_path / 'cfg_2002.json').write_text(json.dumps(dict(seed=2002, layout='fins', status={}, score={})))
    (tmp_path / 'cfg_2001.json').write_text(json.dumps(dict(seed=2001, layout='vec8', steering='thruster',
                                                            status={}, score={})))
    rr = G.rows(tmp_path)
    assert [r['steering'] for r in rr] == ['thruster', 'fin']
    assert all(f'truth_{q}_{h:g}' in rr[0] for q in ('pos', 'yaw', 'depth') for h in G.HORIZONS)


def test_imu_lever_uses_described_cg_only():
    """Perturbing the TRUE CG with the description fixed changes no model input (IMU lever arm, spec)."""
    import copy
    from bench import generality as G
    cfg = G.Config(1, source='labgen', family='rov')
    r0 = G.imu_lever(cfg, cfg.spec)
    cfg2 = copy.copy(cfg)
    cfg2.veh = copy.deepcopy(cfg.veh)
    cfg2.veh.r_g = np.asarray(cfg.veh.r_g, float) + np.array([0.05, -0.03, 0.04])
    assert np.array_equal(G.imu_lever(cfg2, cfg.spec), r0)
    cg = np.asarray(cfg.spec.cg_urdf, float)
    lever = np.asarray(G.suite_for(cfg.prof).spec('imu').sensor.mount.lever, float)
    assert np.allclose(r0, lever - np.array([cg[0], -cg[1], -cg[2]]))
    src = (ROOT / 'bench' / 'generality.py').read_text()
    assert 'veh.r_g' not in src.split('def run_one')[1].split('def ')[0]   # run_one never reads the true CG


def test_diverged_windows_are_losses_and_truth_reference():
    """A model that returns NaN scores DIVERGED_FACTOR x the zero predictor per window (never dropped); the truth
    reference beats every fitted/reference model on a dev vehicle."""
    from bench import epsilon_scoring as S
    from bench import generality as G

    class Nan:
        name = 'nan'

        def run(self, a, dt, P, eta0, nu0):
            return np.full((a.shape[0], a.shape[1] - P + 1, 6), np.nan)
    cfg = G.Config(2, source='labgen', family='sphere')
    tlog, ttr, _ = G.session(cfg, 30.0, cfg.test_seed, 'pilot')
    sc, per, t0s = G.score([S.Zero(), S.ConstVel(), Nan(), G.TruthRun(cfg, cfg.test_seed)], tlog, ttr, cfg.sub)
    for h in (1.0, 3.0, 10.0):
        assert sc['nan'][h]['diverged'] == 1.0 and sc['zero'][h]['diverged'] == 0.0
        z = np.array(per['zero'][str(h)]['horiz'], float)
        nn = np.array(per['nan'][str(h)]['horiz'], float)
        ok = np.isfinite(z)
        assert ok.any() and np.allclose(nn[ok], G.DIVERGED_FACTOR * z[ok], rtol=2e-3, atol=1e-3)
        assert np.isfinite(sc['nan'][h]['pos'])
    assert sc['truth'][10.0]['pos'] < sc['zero'][10.0]['pos']
    assert sc['truth'][10.0]['pos'] < sc['const_vel'][10.0]['pos']


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
