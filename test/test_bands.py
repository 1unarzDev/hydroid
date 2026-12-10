"""Conformal band scale in the card (hydroid.est.bands): finite-sample quantile, held-back split, calibration from the
session's own log (no truth), calibrated prediction, and coverage on a fresh log of the same process."""


def _log(card, sp, T, seed, noise=0.01):
    import numpy as np
    from hydroid.est import pem
    from hydroid.log import Log, Stream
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
    E, U = pem.simulate(card, sp, a, dt, np.zeros(3), np.zeros(3))
    z = np.zeros(n)
    pos = np.column_stack([E[:, 0], E[:, 1], z]) + noise * rng.standard_normal((n, 3)) * [1, 1, 0]
    rpy = np.column_stack([z, z, E[:, 2] + 0.005 * rng.standard_normal(n)])
    lin = np.column_stack([U[:, 0], U[:, 1], z]) + 0.02 * rng.standard_normal((n, 3)) * [1, 1, 0]
    ang = np.column_stack([z, z, U[:, 2]])
    return Log({}, {'thrusters': Stream(t, {'a': a}), 'odom': Stream(t, {'pos': pos, 'rpy': rpy, 'lin': lin,
                                                                           'ang': ang})})


def _cards():
    """Truth and a WRONG card (damping and thrust off, small posterior): the raw band cannot cover."""
    import numpy as np
    from hydroid.model import six as SX
    from lab.data import owner_boat as OB
    sp = OB.spec(10101)
    truth = SX.Card.prior(sp)
    L = truth.layout
    th = truth.theta.copy()
    th[L.sl['logD2']] += np.log(1.6)
    th[L.sl['logkf']] += np.log(1.2)
    truth = SX.Card(L, th, None, truth.A0, truth.pos, truth.dirs, truth.deadband)
    card = SX.Card.prior(sp)
    card.cov = np.diag((0.02 * L.sd) ** 2)
    return sp, truth, card


def test_conformal_quantile_and_holdout():
    import numpy as np
    from hydroid.est import bands as B
    s = np.arange(1, 20)                          # n = 19: ceil(20 * 0.9) = 18th smallest
    assert B.conformal_quantile(s, 0.9) == 18
    assert B.conformal_quantile(s[:5], 0.9) == np.inf        # too few for q = 0.9: no finite band
    fit, cal = B.holdout([(0, 100), (120, 200)], frac=0.25)
    assert cal == [(155.0, 200.0)] and fit == [(0, 100), (120, 155.0)]
    assert sum(b - a for a, b in cal) == 45.0     # 25 % of 180 s, the latest stretch
    fit, cal = B.holdout([(0, 30), (40, 50)], frac=0.25)      # a short last segment stays in the fit
    assert (40.0, 50.0) in fit and cal == [(20.0, 30.0)]


def test_calibrate_from_own_log_covers_fresh_log():
    """Calibrate on one log of the process (its own odometry, no truth), score coverage on another: the raw posterior
    band covers almost nothing (wrong card, tiny covariance), the conformal band covers near q."""
    import numpy as np
    from hydroid.est import bands as B
    sp, truth, card = _cards()
    cal_log = _log(truth, sp, 320.0, seed=1)
    test_log = _log(truth, sp, 320.0, seed=2)
    win = [(3.0, 318.0)]
    b = B.calibrate(card, sp, cal_log, win, samples=24, every=4.0)
    assert card.info['bands'] is b and b['n'][0] >= 60 and 'warning' not in b and all(b['ready'])
    assert all(s > 2.0 for s in b['pos_scale'])              # raw radii far too small
    assert all(c < 0.5 for c in b['raw_coverage'])
    rows = B.scores(card, sp, test_log, win, samples=24, every=4.0, seed=7)
    raw = B.coverage(rows, {h: 1.0 for h in B.HORIZONS})
    cov = B.coverage(rows, dict(zip(B.HORIZONS, b['pos_scale'])))
    for h in B.HORIZONS:
        assert raw[h] < 0.5
        assert 0.75 <= cov[h] <= 1.0, (h, cov[h])
    # the card's prediction now reports the calibrated radius = scale x raw ensemble radius
    th = test_log['thrusters']
    eta0, nu0 = B.state_at(test_log, 50.0, card.layout.dofs)
    p = B.predict(card, sp, th.t, th['a'], 50.0, eta0, nu0)
    assert p['calibrated'] and all(p['ready']) and len(p['r']) == len(B.HORIZONS)
    assert np.allclose(np.array(p['r']), np.array(b['pos_scale']) * np.array(p['r_raw']))
    card.info.pop('bands')
    p0 = B.predict(card, sp, th.t, th['a'], 50.0, eta0, nu0)
    assert not p0['calibrated'] and np.allclose(p0['r'], p0['r_raw'])
