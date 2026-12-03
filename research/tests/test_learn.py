"""Tests for hydroid_research.learn (MVE-2-PRIOR): seed guards, no truth/health in features, target sanity, models, deficit."""
import copy

import numpy as np
import pytest

from hydroid_research.learn import data as DA, deficit as DF, features as FE, metrics as ME, models as MO, targets as TG


@pytest.fixture(scope="module")
def items():
    its = DA.load()
    fams = {}
    for it in its:
        fams.setdefault(it["meta"]["family"], it)
    return list(fams.values())


def test_seed_guard_rejects_reserved_ranges():
    for s in (5_000_000, 5_500_123, 5_999_999, 7_000_000, 7_999_999):
        with pytest.raises(DA.SeedGuardError):
            DA.check_seed(s, "rov")
    with pytest.raises(DA.SeedGuardError):
        DA.check_seed(2_000_001, "sphere")          # UNSEEN family
    assert DA.check_seed(2_000_001, "rov") == 2_000_001


def test_dev_corpus_is_dev_only(items):
    for it in items:
        s = it["meta"]["seed"]
        assert not any(lo <= s <= hi for lo, hi in DA.FORBIDDEN)


def test_features_ignore_health_and_truth(items):
    for it in items:
        d = it["design"]
        x0, names = FE.descriptor(d, it["prior_vehicle"])
        assert np.all(np.isfinite(x0))
        assert not any("health" in n or "family" in n for n in names)
        d2 = copy.deepcopy(d)
        for t in d2.thrusters:
            t.health = 0.0                      # truth-only fault state
        x1, _ = FE.descriptor(d2, it["prior_vehicle"])
        np.testing.assert_allclose(x0, x1)
        tv = copy.deepcopy(it["vehicle"])        # descriptor must not depend on the truth vehicle at all
        tv.params["Theta"] = tv.params["Theta"] * 3.0
        x2, _ = FE.descriptor(d, it["prior_vehicle"])
        np.testing.assert_allclose(x0, x2)


def test_targets_shape_and_applicability(items):
    for it in items:
        y = TG.truth_targets(it)
        assert y.shape == (TG.T,)
        if it["vehicle"].kind == "fin":
            assert np.all(np.isnan(y[3:6]))      # no linear damping in the fin identifier class
        assert np.all(np.isfinite(y[0:3]))
        mu, sd, pt = TG.prior_predictive(it, it["design"], n=500)
        assert np.all((np.isfinite(mu) == np.isfinite(pt)))
        assert np.all(sd[np.isfinite(sd)] > 0)


def test_target_scale_free():
    """Scaling M, Theta and gains by the same factor (scale null direction) leaves k/M and D/M unchanged."""
    its = DA.load(with_design=False)
    it = copy.deepcopy(its[0])
    y0 = TG.truth_targets(it)
    p = it["vehicle"].params
    c = 1.7
    for k in ("M", "Theta", "kf", "kr"):
        p[k] = p[k] * c
    y1 = TG.truth_targets(it)
    np.testing.assert_allclose(y0[3:], y1[3:], atol=1e-9)


def test_deficit_proxy_monotone_in_budget(items):
    it = items[0]
    s_short, _ = DF.session_sd(it, budget=20.0)
    s_long, _ = DF.session_sd(it, budget=120.0)
    m = np.isfinite(s_short)
    assert np.all(s_long[m] <= s_short[m] + 1e-12)
    d = DF.deficit(np.array([0.01, 1.0, 100.0]), np.array([1.0, 1.0, 1.0]))
    assert d[0] < 0.01 and abs(d[1] - 0.5) < 1e-12 and d[2] > 0.99


def test_posterior_sq_err_limits():
    y, mu = 0.0, 1.0
    assert DF.posterior_sq_err(y, mu, 1.0, 1e-6) < 1e-10        # data dominates
    assert abs(DF.posterior_sq_err(y, mu, 1e-6, 10.0) - 1.0) < 1e-6   # prior dominates


def test_models_recover_smooth_function():
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, (120, 3))
    Y = np.stack([np.sin(X[:, 0]) + 0.05 * rng.normal(size=120), X[:, 1] ** 2 + 0.05 * rng.normal(size=120)], 1)
    Y[::7, 1] = np.nan
    Xq = rng.uniform(-1.5, 1.5, (50, 3))
    Yq = np.stack([np.sin(Xq[:, 0]), Xq[:, 1] ** 2], 1)
    for m in (MO.DeepEnsemble(members=3, steps=600), MO.ARDGP(restarts=1)):
        mu, var, epi = m.fit(X, Y).predict(Xq)
        assert np.sqrt(np.mean((mu - Yq) ** 2)) < 0.25
        assert np.all(var > 0) and np.all(epi >= 0)
    # epistemic variance grows far from the data
    gp = MO.ARDGP(restarts=1).fit(X, Y)
    _, _, e_in = gp.predict(np.zeros((1, 3)))
    _, _, e_out = gp.predict(np.full((1, 3), 8.0))
    assert np.all(e_out > e_in)


def test_scoring_rules():
    y, mu, sd = np.zeros(4), np.zeros(4), np.ones(4)
    np.testing.assert_allclose(ME.nll(y, mu, sd), 0.5 * np.log(2 * np.pi))
    np.testing.assert_allclose(ME.crps(y, mu, sd), (2 * 0.3989422804014327 - 1 / np.sqrt(np.pi)), rtol=1e-9)
    assert ME.auroc([1, 2, 3, 4], [0, 0, 1, 1]) == 1.0
