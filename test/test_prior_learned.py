"""hydroid.est.prior_learned: the learned, context-conditioned card prior (G1) and its hooks in pem.fit / fit.fit."""
from pathlib import Path

import numpy as np
import pytest

from hydroid.describe import spec as S
from hydroid.est import prior_learned as PL
from hydroid.model import six as SX

DESC = Path(__file__).resolve().parents[1] / 'descriptions'


def _tiny_prior(spec, seed=0, gate=None):
    """A random 2-member ensemble with the right input/output names (no training needed for interface tests)."""
    g = np.random.default_rng(seed)
    vn, vx = PL.context(spec)
    tn, tx = PL.thruster_context(spec, 0)

    def ens(nin, names, nout):
        params = [[(g.normal(0, 0.1, (nin, 8)), np.zeros(8)), (g.normal(0, 0.1, (8, 2 * nout)), np.zeros(2 * nout))]
                  for _ in range(2)]
        return PL.Ensemble(params, np.zeros(nin), np.ones(nin), np.zeros(nout), np.full(nout, 0.2), names,
                           [f'o{i}' for i in range(nout)])
    v = ens(len(vn), vn, len(PL.VEH_TARGETS))
    v.out_names = list(PL.VEH_TARGETS)
    t = ens(len(tn), tn, 2)
    t.out_names = list(PL.THR_TARGETS)
    lp = PL.LearnedPrior(v, t, dict(version='test'), mix=gate or {})
    lp.set_reference(np.array([vx + g.normal(0, 0.1, len(vx)) for _ in range(50)]))
    return lp


@pytest.mark.parametrize('name', ['bluerov2_heavy', 'omni_boat'])
def test_context_is_finite_and_dimensionless(name):
    sp = S.load(DESC / name)
    n, x = PL.context(sp)
    assert len(n) == len(x) and np.all(np.isfinite(x))
    tn, tx = PL.thruster_context(sp, 0)
    assert np.all(np.isfinite(tx)) and len(tn) == len(tx)
    # scale invariance of the dimensionless part: doubling every length and mass * 8 keeps the ratios
    import copy
    sp2 = copy.deepcopy(sp)
    sp2.mass *= 8.0
    sp2.inertia = np.asarray(sp.inertia) * 32.0
    for t in sp2.thrusters:
        t.pos = np.asarray(t.pos) * 2.0
    if sp2.hull_box is not None:
        sp2.hull_box = tuple(2.0 * v for v in sp2.hull_box)
    _, x2 = PL.context(sp2)
    d = dict(zip(n, x - x2))
    for k in ('log_BL', 'log_HL', 'log_kx', 'log_ky', 'log_kz', 'spread_x', 'sub', 'log_rho'):
        assert abs(d[k]) < 1e-9, k


def test_save_load_roundtrip(tmp_path):
    sp = S.load(DESC / 'bluerov2_heavy')
    lp = _tiny_prior(sp, gate={'logM': (1.0, 2.0)})
    p = tmp_path / 'p.npz'
    lp.save(p)
    lq = PL.LearnedPrior.load(p)
    L = SX.layout(sp)
    a = lp.predict(L, sp)
    b = lq.predict(L, sp)
    assert np.allclose(a[0], b[0]) and np.allclose(a[1], b[1])
    assert lq.mix == {'logM': (1.0, 2.0)}


def test_predict_touches_only_covered_coordinates():
    sp = S.load(DESC / 'bluerov2_heavy')
    lp = _tiny_prior(sp)
    card = SX.Card.prior(sp)
    L = card.layout
    mu0, sd0 = L.mu.copy(), L.sd.copy()
    PL.apply(card, sp, lp)
    covered = set(PL.VEH_TARGETS) | {n for n in L.names if n.startswith(('logkf', 'logkr'))}
    for k, n in enumerate(L.names):
        if n not in covered:
            assert L.mu[k] == mu0[k] and L.sd[k] == sd0[k], n
    assert np.allclose(card.theta, L.mu) and np.allclose(np.diag(card.cov), L.sd ** 2)
    assert card.info['prior']['kind'] == 'learned'
    # Dx never tighter than the default (SD_FLOOR)
    s = L.sl['Dx']
    assert np.all(L.sd[s] >= sd0[s] - 1e-12)


def test_gate_falls_back_to_default_when_novel():
    sp = S.load(DESC / 'bluerov2_heavy')
    # a gate that is ~0 everywhere: the prior must be the default mean with at least the default sd
    lp = _tiny_prior(sp, gate={g: (-30.0, 0.0) for g in ('logM', 'logD1', 'logD2', 'Mc', 'rest', 'delay', 'gains')})
    L = SX.layout(sp)
    mu, sd = lp.predict(L, sp)
    for key in ('logM', 'logD1', 'logD2', 'logkf'):
        s = L.sl[key]
        assert np.allclose(mu[s], L.mu[s], atol=1e-9)
        assert np.all(sd[s] >= L.sd[s] - 1e-9)
    assert lp.pi('logM', np.array([1.0])) < 1e-9


def test_mix_moments():
    mu, sd = PL.mix_moments(np.array([1.0, 0.0, 0.5]), np.array([2.0, 2.0, 2.0]), np.array([0.1, 0.1, 0.1]),
                            np.array([1.0, 1.0, 1.0]))
    assert np.allclose(mu, [2.0, 0.0, 1.0])
    assert np.allclose(sd, [0.1, 1.0, np.sqrt(0.5 * 0.01 + 0.5 + 0.25 * 4)])


def test_ee_physical_mapping():
    sp = S.load(DESC / 'omni_boat')
    lp = _tiny_prior(sp)
    ph, ov = PL.physical(sp, lp)
    card = SX.Card.prior(sp)
    PL.apply(card, sp, lp)
    L = card.layout
    ix = {d: k for k, d in enumerate(L.dofs)}
    assert np.isclose(ph.M[0, 0], np.exp(L.mu[L.sl['logM']][ix[0]]))
    assert np.isclose(ph.quad[2], np.exp(L.mu[L.sl['logD2']][ix[5]]))
    assert ov['params']['th0_u'][0] < 0 and ov['masses']['M0'][1] > 0


@pytest.mark.skipif(not PL.DEFAULT_PATH.exists(), reason='no shipped learned prior')
@pytest.mark.parametrize('name', ['bluerov2_heavy', 'omni_boat'])
def test_shipped_prior_is_sane(name):
    sp = S.load(DESC / name)
    card = SX.Card.prior(sp)
    PL.apply(card, sp)
    L = card.layout
    assert np.all(np.isfinite(L.mu)) and np.all(L.sd > 0)
    m = np.exp(L.mu[L.sl['logM']][0])
    assert 0.8 * sp.mass < m < 4.0 * sp.mass          # total surge mass: rigid + added, never below rigid
    assert 'novelty' in card.info['prior']


@pytest.mark.skipif(not PL.DEFAULT_PATH.exists(), reason='no shipped learned prior')
def test_learned_default_form_keeps_masses_at_default():
    """prior='learned' (no '#' suffix) leaves the DEFAULT_EXCLUDE groups (masses) at the hand prior; '#-' uses all."""
    sp = S.load(DESC / 'bluerov2_heavy')
    c0, c1, c2 = SX.Card.prior(sp), SX.Card.prior(sp), SX.Card.prior(sp)
    PL.apply(c1, sp)
    PL.apply(c2, sp, str(PL.DEFAULT_PATH) + '#-')
    s = c0.layout.sl['logM']
    assert set(PL.DEFAULT_EXCLUDE) == {'logM', 'Mc'}
    assert np.allclose(c1.layout.mu[s], c0.layout.mu[s]) and np.allclose(c1.layout.sd[s], c0.layout.sd[s])
    assert not np.allclose(c2.layout.mu[s], c0.layout.mu[s])
    d = c0.layout.sl['logD2']
    assert np.allclose(c1.layout.mu[d], c2.layout.mu[d]) and not np.allclose(c1.layout.mu[d], c0.layout.mu[d])
    assert c1.info['prior']['exclude'] == ['Mc', 'logM'] and c2.info['prior']['exclude'] == []
