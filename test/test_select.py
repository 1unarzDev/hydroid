"""hydroid.est.select: the split, the held-out windows, the predictors, stacking and the choice, the proposal."""
import numpy as np
import pytest


def _labels(t0, t1, bad=()):
    from hydroid.quality import Labels, Window
    ws = []
    for t in np.arange(t0, t1, 2.0):
        lab = 'invalid' if any(a <= t < b for a, b in bad) else 'trusted'
        ws.append(Window(float(t), float(t + 2.0), lab))
    return Labels(ws, meta=dict(win_s=2.0))


def _card_log(T=120.0, seed=0):
    """Card truth (planar prior + changes) on random per-thruster holds; odometry pose + body twist, exact."""
    from hydroid.est.pem import simulate
    from hydroid.log import Log, Stream
    from hydroid.model import six as SX
    from lab.data import owner_boat as OB
    sp = OB.spec(10101)
    truth = SX.Card.prior(sp)
    th = truth.theta.copy()
    th[truth.layout.sl['logD2']] += np.log(0.6)
    truth = SX.Card(truth.layout, th)
    rng = np.random.default_rng(seed)
    dt = 0.02
    n = int(T / dt)
    t = dt * np.arange(n)
    a = np.zeros((n, sp.n))
    cur = np.zeros(sp.n)
    for k in range(n):
        if rng.random() < dt / 2.0:
            cur = rng.uniform(-0.6, 0.6, sp.n) * (rng.random(sp.n) < 0.7)
        a[k] = cur
    E, U = simulate(truth, sp, a, dt, np.zeros(3), np.zeros(3))
    z = np.zeros(n)
    od = {'pos': np.column_stack([E[:, 0], E[:, 1], z]), 'rpy': np.column_stack([z, z, E[:, 2]]),
          'lin': np.column_stack([U[:, 0], U[:, 1], z]), 'ang': np.column_stack([z, z, U[:, 2]])}
    return Log({}, {'thrusters': Stream(t, {'a': a}), 'odom': Stream(t, od)}), sp, truth


def test_split_holds_every_third_block_and_masks_them():
    from hydroid.est import select as S
    lab = _labels(0.0, 300.0)
    hold = S.split(None, lab, hold_frac=0.3, block_s=30.0)
    assert len(hold) == 3 and hold[0] == (30.0, 60.0)
    assert all(b - a >= S.HORIZON + 2 for a, b in hold)
    m = S.mask_labels(lab, hold)
    assert np.all(m.label_at(np.array([35.0, 45.0, 59.0])) == 3)
    assert np.all(m.label_at(np.array([5.0, 75.0])) == 0)
    assert sum(b - a for a, b in m.segments()) == pytest.approx(210.0)


def test_weight_variants_do_not_touch_the_original():
    from hydroid.est import select as S
    from hydroid.quality import WEIGHT
    lab = _labels(0.0, 20.0)
    f = S.with_weights(lab, 'flat')
    assert f.weights['degraded'] == 1.0 and lab.weights == WEIGHT
    assert S.with_weights(lab, 'labels') is lab


def test_stack_weights_recover_a_mixture():
    from hydroid.est import select as S
    rng = np.random.default_rng(1)
    y = rng.normal(size=(60, 2))
    a = y + 0.5                                     # biased one way
    b = y - 0.5                                     # biased the other way
    c = rng.normal(size=(60, 2)) * 3                # noise
    w = S.stack_weights(np.stack([a, b, c], axis=1), y)
    assert w.sum() == pytest.approx(1.0) and np.all(w >= 0)
    assert w[0] == pytest.approx(0.5, abs=0.05) and w[1] == pytest.approx(0.5, abs=0.05) and w[2] < 0.05


def _choice_data(seed=0, B=64):
    rng = np.random.default_rng(seed)
    y = rng.normal(size=(B, 2)) * 2
    blocks = np.repeat(np.arange(4), B // 4)
    r0 = np.tile(np.r_[np.zeros(B // 8), np.ones(B // 8)], 4)
    return rng, y, blocks, r0


def test_choose_without_stacking_selects_the_best():
    from hydroid.est import select as S
    rng, y, blocks, r0 = _choice_data()
    P = np.stack([y + rng.normal(size=y.shape) * s for s in (0.2, 1.0, 2.0)], axis=1)
    E = np.linalg.norm(P - y[:, None], axis=2)
    ch = S.choose(['a', 'b', 'c'], E, P, y, blocks, r0, False, r_thr=0.5, stack=False)
    assert ch['winner'] == 'a' and ch['mode'] == 'select'


def test_choose_stack_puts_weight_on_the_best_and_reports_cv():
    from hydroid.est import select as S
    rng, y, blocks, r0 = _choice_data()
    P = np.stack([y + rng.normal(size=y.shape) * s for s in (0.2, 1.0, 2.0)], axis=1)
    E = np.linalg.norm(P - y[:, None], axis=2)
    ch = S.choose(['a', 'b', 'c'], E, P, y, blocks, r0, False, r_thr=None, shrink=0.0)
    assert ch['mode'] == 'stack' and ch['winner'] == 'a' and ch['weights']['a'] > 0.8
    assert {'select', 'stack'} <= set(ch['cv'])


def test_choose_stacks_opposite_biases():
    from hydroid.est import select as S
    rng, y, blocks, r0 = _choice_data()
    P = np.stack([y + 1.0 + rng.normal(size=y.shape) * 0.05, y - 1.0 + rng.normal(size=y.shape) * 0.05], axis=1)
    E = np.linalg.norm(P - y[:, None], axis=2)
    ch = S.choose(['a', 'b'], E, P, y, blocks, r0, False, r_thr=None)
    assert ch['mode'] == 'stack'
    assert ch['weights']['a'] == pytest.approx(0.5, abs=0.1)


def test_choose_shrinks_toward_the_default():
    from hydroid.est import select as S
    rng, y, blocks, r0 = _choice_data()
    P = np.stack([y + rng.normal(size=y.shape) * 0.2, y + rng.normal(size=y.shape) * 1.0], axis=1)
    E = np.linalg.norm(P - y[:, None], axis=2)
    ch = S.choose(['a', 'rules'], E, P, y, blocks, r0, False, default='rules', shrink=0.5)
    assert ch['weights']['rules'] >= 0.5 and ch['weights']['a'] > 0.3
    ch0 = S.choose(['a', 'rules'], E, P, y, blocks, r0, False, default='rules', shrink=0.0)
    assert ch0['weights'].get('rules', 0.0) < 0.2


def test_choose_per_regime_when_each_candidate_owns_one():
    from hydroid.est import select as S
    rng, y, blocks, r0 = _choice_data()
    hi = r0 > 0.5
    ea = np.where(hi, 2.0, 0.05)
    eb = np.where(hi, 0.05, 2.0)
    P = np.stack([y + ea[:, None] * [1, 0], y + eb[:, None] * [0, 1]], axis=1)
    E = np.linalg.norm(P - y[:, None], axis=2)
    ch = S.choose(['a', 'b'], E, P, y, blocks, r0, False, r_thr=0.5, shrink=0.0)
    assert ch['mode'] == 'regime'
    assert ch['regime']['low'].get('a', 0) > 0.9 and ch['regime']['high'].get('b', 0) > 0.9


def test_combine_is_circular_in_yaw():
    from hydroid.est import select as S
    e1 = np.zeros((1, 2, 6))
    e2 = np.zeros((1, 2, 6))
    e1[..., 5] = np.pi - 0.1
    e2[..., 5] = -np.pi + 0.1
    e1[..., 0], e2[..., 0] = 1.0, 3.0
    out = S.combine([e1, e2], np.array([[0.5, 0.5]]))
    assert out[0, 0, 0] == pytest.approx(2.0)
    assert abs(((out[0, 0, 5] - np.pi) + np.pi) % (2 * np.pi) - np.pi) < 1e-9


def test_card_runner_matches_pem_simulate_and_windows_read_the_log():
    from hydroid.est import pem, select as S
    log, sp, truth = _card_log(T=80.0)
    lab = _labels(0.0, 80.0)
    w = S.windows(log, lab, [(10.0, 40.0), (50.0, 79.0)], sub=False)
    assert w is not None and len(w) >= 10
    od = log['odom']
    k = np.searchsorted(od.t, w.t0[0] + 10.0)
    assert np.allclose(w.y[10.0][0, :2], od['pos'][k, :2], atol=1e-9)
    eta = S.CardRun(truth, sp).run(w.a, w.dt, w.P, w.eta0, w.nu0)
    E, _ = pem.simulate(truth, sp, w.a[0], w.dt, w.eta0[0, [0, 1, 5]], w.nu0[0, [0, 1, 5]], hold_until=w.P)
    K = eta.shape[1] - 1
    assert np.allclose(eta[0, 1:K, [0, 1, 5]].T, E[w.P + 1:w.P + K], atol=1e-6)
    # the truth card predicts its own data: tiny held-out errors
    er = S.errors(eta, w)
    assert np.nanmean(er[10.0]['pos']) < 0.02


def test_verify_ee_candidates_end_to_end():
    from hydroid.est import select as S
    log, sp, truth = _card_log(T=150.0)
    cands = [S.BY_NAME['ee'], S.BY_NAME['ee_speed']]
    sel = S.verify(log, sp, None, cands=cands, refit='winner')
    assert sel.mode in ('select', 'stack', 'regime')
    assert set(sel.scores) == {'ee', 'ee_speed'}
    assert all('pos10' in v for v in sel.scores.values())
    info = sel.info
    for k in ('candidates', 'scores', 'weights', 'why', 'held_back', 'anchors', 'seconds'):
        assert k in info
    assert sel.fits.get(sel.winner) is not None
    run = sel.predictor(sp)
    assert run is not None


def test_verify_says_why_when_the_session_is_too_short():
    from hydroid.est import select as S
    log, sp, truth = _card_log(T=30.0)
    sel = S.verify(log, sp, None, cands=[S.BY_NAME['ee']])
    assert sel.mode == 'none' and 'too short' in sel.info['why']


def test_proposal_trees_rank_and_keep_ee():
    from hydroid.est import select as S
    stump = lambda thr, lo, hi: dict(l=[1, -1, -1], r=[2, -1, -1], f=[0, 0, 0], t=[thr, 0, 0], v=[0, lo, hi])  # noqa
    model = dict(features=['submerged'], fill=[0.0], models={
        'ee': dict(init=0.0, lr=1.0, trees=[stump(0.5, 0.3, -0.3)]),
        'pem6': dict(init=0.0, lr=1.0, trees=[stump(0.5, -0.3, 0.3)]),
        'pem2': dict(init=0.1, lr=1.0, trees=[stump(0.5, -0.2, 0.2)])})
    prop = S.Proposal(model)
    cands = [S.BY_NAME[n] for n in ('ee', 'pem6', 'pem2')]
    ranked, pred = prop.rank({'submerged': 0.0}, cands)
    assert [c.name for c in ranked] == ['pem6', 'pem2', 'ee']
    top, info = S.propose({'submerged': 0.0}, cands, k=1, proposal=prop, always=('ee',))
    assert [c.name for c in top] == ['pem6', 'ee'] and info['kept'] == ['pem6', 'ee']
    ranked, _ = prop.rank({'submerged': 1.0}, cands)
    assert ranked[0].name == 'ee'


def test_identify_records_the_selection_in_the_card():
    from hydroid import api
    from hydroid.est import signs
    log, sp, truth = _card_log(T=150.0, seed=2)
    try:
        res = api.identify(log, sp, draws=5, quality=False, select='verify',
                                   select_kw=dict(cands=['ee', 'ee_speed', 'ee_nocur']))
    except signs.SignError:
        pytest.skip('synthetic log fails the sign check')
    sel = res.card.get('selection') or res.meta.get('selection')
    assert sel is not None and sel['select'] == 'verify'
    assert set(sel['scores']) == {'ee', 'ee_speed', 'ee_nocur'}
    assert res.card['fit']['primary'] == 'ee' and 'in-session verification' in res.card['fit']['primary_why']


def test_free_run_model_uses_the_selection():
    from hydroid import api
    from hydroid.est import select as S, signs
    log, sp, truth = _card_log(T=150.0, seed=3)
    try:
        res = api.identify(log, sp, draws=5, quality=False, select='verify',
                           select_kw=dict(cands=['ee', 'ee_speed', 'ee_nocur']))
    except signs.SignError:
        pytest.skip('synthetic log fails the sign check')
    run = api.free_run_model(res, sp)
    assert res.selection is not None
    if res.selection.mode == 'stack' and len(res.selection.members()) > 1:
        assert isinstance(run, S.Stack)
    w = S.windows(log, S._labels_or_flat(log, None), [(100.0, 140.0)], sub=False)
    eta = run.run(w.a, w.dt, w.P, w.eta0, w.nu0)
    assert eta.shape == (len(w), w.a.shape[1] - w.P + 1, 6) and np.isfinite(eta).all()


@pytest.fixture(scope='module')
def _two_results():
    """One identify Result with a selection (EE candidates refitted) and one without (rules), same log."""
    from hydroid import api
    from hydroid.est import signs
    log, sp, _ = _card_log(T=150.0, seed=3)
    try:
        sel = api.identify(log, sp, draws=5, quality=False, select='verify',
                           select_kw=dict(cands=['ee', 'ee_speed', 'ee_nocur'], refit='all'))
        rules = api.identify(log, sp, draws=5, quality=False)
    except signs.SignError:
        pytest.skip('synthetic log fails the sign check')
    return log, sp, sel, rules


def _force_stack(res, w):
    """A copy of res whose selection stacks the members in ``w`` (weights) on its refitted fits."""
    import copy
    r = copy.copy(res)
    r.selection = copy.copy(res.selection)
    r.selection.mode, r.selection.weights, r.selection.regime = 'stack', dict(w), None
    return r


def _d2_inputs(log):
    o = log.streams['odom']
    X = np.hstack([o['pos'], o['rpy'], o['lin'], o['ang']])[:2000:5]
    U = log.streams['thrusters']['a'][:2000:5]
    return X, U


def test_adapters_fall_back_to_the_primary_without_a_selection(_two_results):
    from bench import select as B, hydroid_rov as HR, boat_scoring as BS, d2_protocol as D2P
    from bench.card_model import CardModel
    from hydroid import api
    from hydroid.est import select as S
    log, sp, _, res = _two_results
    assert res.selection is None
    prim = res.card['fit']['primary']
    w = S.windows(log, S._labels_or_flat(log, None), [(100.0, 140.0)], sub=False)
    a = B.GenModel(res, sp).run(w.a, w.dt, w.P, w.eta0, w.nu0)
    ref = (S.CardRun(res.pem.card, sp) if prim == 'pem' else S.EERun(res.fit, len(sp.thrusters)))
    assert np.allclose(a, ref.run(w.a, w.dt, w.P, w.eta0, w.nu0), equal_nan=True)
    bm = B.boat_model(res, sp)
    assert isinstance(bm, CardModel if prim == 'pem' else BS.Physical)
    dm = B.d2_model(res, sp)
    assert isinstance(dm, HR.D2Model) and isinstance(dm.sim, HR.CardSim if prim == 'pem' else HR.ProductSim)
    om = B.osl_model(res, sp)
    assert isinstance(om, HR.OslModel)
    X, U = _d2_inputs(log)
    assert np.isfinite(D2P.endpoint_errors(dm, X, U, 10)).all()
    assert api.free_run_model(res, sp) is not None


def test_adapters_score_the_stack_with_a_selection(_two_results):
    from bench import select as B, hydroid_rov as HR, d2_protocol as D2P
    from hydroid.est import select as S
    log, sp, res, _ = _two_results
    assert res.selection is not None and all(res.selection.fits.get(n) is not None for n in ('ee', 'ee_speed'))
    one, half = _force_stack(res, {'ee': 1.0}), _force_stack(res, {'ee': 0.5, 'ee_speed': 0.5})
    w = S.windows(log, S._labels_or_flat(log, None), [(100.0, 140.0)], sub=False)
    run = lambda m: m.run(w.a, w.dt, w.P, w.eta0, w.nu0)
    e1, e2 = (run(S.runner(S.BY_NAME[n], res.selection.fits[n], sp)) for n in ('ee', 'ee_speed'))
    assert np.allclose(run(B.GenModel(one, sp)), e1, equal_nan=True)
    gh = run(B.GenModel(half, sp))
    assert np.allclose(gh[..., :3], 0.5 * (e1[..., :3] + e2[..., :3]), atol=1e-9)
    # D2 protocol: stack end states = weighted member end states (positions linear, Euler circular)
    X, U = _d2_inputs(log)
    d_half = B.d2_model(half, sp)
    assert isinstance(d_half, B.D2Stack)
    m1, m2 = (HR.D2Model(HR.ProductSim(res.selection.fits[n]), n) for n in ('ee', 'ee_speed'))
    E1, E2, Eh = (D2P.endpoint_errors(m, X, U, 10) for m in (m1, m2, d_half))
    assert np.allclose(Eh[:, :3], 0.5 * (E1[:, :3] + E2[:, :3]), atol=1e-9)
    assert np.allclose(D2P.endpoint_errors(B.d2_model(one, sp), X, U, 10), E1, atol=1e-12)
    # OSL replay: weighted twists
    olog = {'odom': log.streams['odom'], 'thrusters': log.streams['thrusters']}
    o1, o2 = (HR.OslModel(HR.ProductSim(res.selection.fits[n]), n) for n in ('ee', 'ee_speed'))
    oh = B.osl_model(half, sp)
    assert isinstance(oh, B.OslStack)
    assert np.allclose(oh.replay(olog, 500, 100), 0.5 * (o1.replay(olog, 500, 100) + o2.replay(olog, 500, 100)))
    # boat interface: BoatStack over the members
    bm = B.boat_model(half, sp)
    assert isinstance(bm, B.BoatStack) and set(bm.models) == {'ee', 'ee_speed'}
    th = log.streams['thrusters']
    args = (th.t, th['a'], 100.0, np.array([0.0, 0.0, 0.3]), np.array([0.5, 0.0, 0.05]), 110.0)
    _, P1, _ = bm.models['ee'].run(*args)
    _, P2, _ = bm.models['ee_speed'].run(*args)
    _, Ph, _ = bm.run(*args)
    assert np.allclose(Ph[:, :2], 0.5 * (P1[:, :2] + P2[:, :2]))


def test_evidence_guard_keeps_the_default_on_thin_evidence():
    from hydroid.est import select as S
    rng = np.random.default_rng(5)
    B = 8                                          # few anchors, two near-identical candidates
    y = rng.normal(size=(B, 2))
    P = np.stack([y + rng.normal(scale=0.3, size=(B, 2)), y + rng.normal(scale=0.31, size=(B, 2))], axis=1)
    E = np.linalg.norm(P - y[:, None], axis=2)
    blocks = np.repeat(np.arange(4), 2)
    ch = S.choose(['a', 'b'], E, P, y, blocks, np.zeros(B), False, default='a', evidence=True)
    assert ch['mode'] == 'select' and ch['winner'] == 'a' and 'too few' in ch['why']
    ch0 = S.choose(['a', 'b'], E, P, y, blocks, np.zeros(B), False, default='a', evidence=False)
    assert ch0['mode'] == 'stack'
    lo, hi = S._paired_ci([np.full(5, -1.0), np.full(5, -0.5), np.full(5, -0.8)])
    assert hi < 0 and lo >= -1.0


def test_select_auto_resolves_by_setting(monkeypatch):
    from hydroid import api
    monkeypatch.delenv('HYDROID_SELECT_AUTO_OFFLINE', raising=False)     # conftest sets 'rules' for the CLI tests
    m, rec = api.resolve_select('auto')                                  # offline log fit
    assert m == 'verify_all' and rec['setting'] == 'offline'
    m, rec = api.resolve_select('auto', theta0=object())                 # poolside warm refit
    assert m == 'rules' and rec['setting'] == 'poolside' and 'warm start' in rec['why']
    for plan in ('watch', 'drive', 'quick', 'optimized'):
        assert api.resolve_select('auto', plan=plan)[0] == 'rules'
    assert api.resolve_select('auto', theta0=object(), live=False)[0] == 'verify_all'   # hydroid fit with a prior card
    assert api.resolve_select('auto', live=True)[0] == 'rules'
    assert api.resolve_select('verify') == ('verify', dict(requested='verify', resolved='verify'))
    monkeypatch.setenv('HYDROID_SELECT_AUTO_OFFLINE', 'rules')
    assert api.resolve_select('auto')[0] == 'rules'


def test_identify_records_the_resolved_setting(_two_results):
    from hydroid import api
    from hydroid.est import signs
    log, sp, _, _ = _two_results
    try:
        res = api.identify(log, sp, draws=5, quality=False, select='auto', live=True, pem=False)
    except signs.SignError:
        pytest.skip('synthetic log fails the sign check')
    assert res.meta['select_setting']['resolved'] == 'rules' and res.selection is None
    with pytest.raises(ValueError):
        api.identify(log, sp, draws=5, quality=False, select='nonsense', pem=False)


def test_verify_all_allows_6dof_candidates_for_submerged(monkeypatch):
    from types import SimpleNamespace
    from hydroid.est import select as S
    from hydroid import api
    monkeypatch.setattr(api, 'pem_available', lambda: True)
    monkeypatch.setenv('HYDROID_PEM', '1')                               # conftest turns PEM off
    sp = SimpleNamespace(surfaces=None, submerged=True)
    names = lambda a: {c.name for c in S.available(sp, None, allow_6dof=a)}
    assert not any(S.BY_NAME[n].kind == 'pem' for n in names(False))
    assert {'pem6', 'pem2', 'pem6_nospeed'} <= names(True)
    seen = {}
    monkeypatch.setattr(S, 'verify', lambda *a, **k: seen.update(k) or SimpleNamespace(info={}))
    S.identify_select(None, sp, None, None, mode='verify_all')
    assert seen['allow_6dof'] is True and any(c.kind == 'pem' for c in seen['cands'])
    S.identify_select(None, sp, None, None, mode='verify')
    assert seen['allow_6dof'] is False


def test_primary_model_is_the_exported_card_alone(_two_results):
    from bench import select as B
    from hydroid.est import select as S
    log, sp, res, rules = _two_results
    half = _force_stack(res, {'ee': 0.5, 'ee_speed': 0.5})
    w = S.windows(log, S._labels_or_flat(log, None), [(100.0, 140.0)], sub=False)
    run = lambda m: m.run(w.a, w.dt, w.P, w.eta0, w.nu0)
    prim = run(B.GenModel(half, sp, which='primary'))
    ref = run(S.EERun(half.fit, len(sp.thrusters))) if half.card['fit']['primary'] == 'ee' else None
    if ref is not None:
        assert np.allclose(prim, ref, equal_nan=True)
    assert np.allclose(run(B.GenModel(rules, sp, which='primary')), run(B.GenModel(rules, sp)), equal_nan=True)


def test_prior_candidates_and_envelope_split(monkeypatch):
    from hydroid.est import select as S
    log, sp, _ = _card_log(T=200.0, seed=1)
    monkeypatch.setattr(S, 'PRIOR_CANDIDATES', True)
    names = {c.name for c in S.available(sp, log)}
    assert 'prior' in names
    f = S.fit_prior(S.BY_NAME['prior'], sp)
    w = S.windows(log, S._labels_or_flat(log, None), [(100.0, 140.0)], sub=False)
    eta = S.runner(S.BY_NAME['prior'], f, sp).run(w.a, w.dt, w.P, w.eta0, w.nu0)
    assert np.isfinite(eta).all()
    lab = S._labels_or_flat(log, None)
    plain = S.split(log, lab, envelope=False)
    env = S.split(log, lab, envelope=True)
    assert set(plain) <= set(env) and all(a > 0.0 for a, _ in env)
    od = log['odom']
    tu = float(od.t[int(np.argmax(np.abs(od['lin'][:, 0])))])
    blk = [(a, b) for a, b in S.split(log, lab, envelope=True, hold_frac=0.3)]
    assert any(a <= tu < b for a, b in blk) or tu < 30.0


def test_statics_candidate_pins_the_dynamics(monkeypatch):
    """'statics': an EE fit on all the data with every mass and dynamic parameter pinned at the prior; the bias
    and trim terms stay free. Offered only with STATICS_CANDIDATE."""
    from hydroid.est import select as S, fit as F
    log, sp, _ = _card_log(T=200.0, seed=1)
    monkeypatch.setattr(S, 'STATICS_CANDIDATE', False)
    assert 'statics' not in {c.name for c in S.available(sp, log)}
    monkeypatch.setattr(S, 'STATICS_CANDIDATE', True)
    assert 'statics' in {c.name for c in S.available(sp, log)}
    orig = F._assemble
    lab = S._labels_or_flat(log, None)
    pin = S.fit_ee(S.BY_NAME['statics'], log, sp, lab)
    assert F._assemble is orig
    free = S.fit_ee(S.BY_NAME['ee'], log, sp, lab)
    pp, pf = pin.physical(), free.physical()
    from hydroid.model.physical import nominal
    nom = nominal(sp)
    assert np.allclose(pp.M, nom.M, rtol=0.02)
    assert not np.allclose(pf.M, nom.M, rtol=0.02)
    w = S.windows(log, lab, [(100.0, 140.0)], sub=False)
    assert np.isfinite(S.runner(S.BY_NAME['statics'], pin, sp).run(w.a, w.dt, w.P, w.eta0, w.nu0)).all()
