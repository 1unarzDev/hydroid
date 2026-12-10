"""The planar equation-error fit's speed-dependent sway-yaw terms, physical constraints, reduced solver and their
export: injected truths must come back, bounds must hold exactly and be reported, and the cards must carry the terms."""
from pathlib import Path

import numpy as np
import pytest

from hydroid import loopback as L
from hydroid.describe import spec as S
from hydroid.est import dataset as D, fit as F, linear as LIN
from hydroid.model import planar as P
from hydroid.model.physical import SPEED_CELLS, nominal

from helpers import drive

DESC = Path(__file__).resolve().parents[1] / 'descriptions'


def combos(levels=(0.5, 0.9), hold=6.0, rest=4.0):
    """Surge held together with sway and with yaw, both signs: u v and u r both move (single-axis holds leave the
    speed terms unseen)."""
    seq = []
    for su in levels:
        for other, lv in ((1, 0.6), (1, -0.6), (5, 0.4), (5, -0.4), (1, 0.3)):
            e = np.zeros(6)
            e[0], e[other] = su, lv
            seq += [(e, hold), (np.zeros(6), rest)]
        for ax, lv in ((0, -0.5), (1, 0.7), (5, 0.6)):
            e = np.zeros(6)
            e[ax] = lv
            seq += [(e, hold), (np.zeros(6), rest)]
    return seq


def _prior_sd(sp):
    M = np.diag(nominal(sp).M)
    hb = sp.hull_box
    Lh = float(hb[1] - hb[0]) if hb is not None else 1.0
    return dict(Dx_Yuv=2 * M[1] / Lh, Dx_Yur=2 * np.sqrt(M[1] * M[2]) / Lh, Dx_Nuv=2 * np.sqrt(M[1] * M[2]) / Lh,
                Dx_Nur=2 * M[2] / Lh)


@pytest.fixture(scope='module')
def speedy():
    sp = S.load(DESC / 'omni_boat')
    sd = _prior_sd(sp)
    true = dict(Dx_Yuv=0.8 * sd['Dx_Yuv'], Dx_Yur=0.0, Dx_Nuv=-0.5 * sd['Dx_Nuv'], Dx_Nur=0.0)
    tr = L.truth(sp, seed=2, speed=true)
    pl = L.Plant(sp, tr, current=(0.03, -0.02), seed=2)
    ds = D.build(drive(pl, combos()))
    return sp, tr, true, ds, F.fit(ds, sp, actuator='thrusters', speed_terms=True)


def test_speed_terms_recovered_from_injected_truth(speedy):
    sp, tr, true, ds, f = speedy
    ph = f.physical()
    got = ph.speed_terms
    assert f.speed and set(got) == set(SPEED_CELLS)
    # the force scale is set by priors, so compare per unit of the sway mass (what a prediction sees)
    for k in ('Dx_Yuv', 'Dx_Nuv'):
        r_got, r_true = got[k] / ph.M[1, 1], true[k] / tr.M[1, 1]
        assert np.sign(got[k]) == np.sign(true[k])
        assert abs(r_got - r_true) < 0.25 * abs(r_true), (k, got[k], true[k])
    th = {'Dx_Yuv': 'th1_uv', 'Dx_Yur': 'th1_ur', 'Dx_Nuv': 'th2_uv', 'Dx_Nur': 'th2_ur'}
    for k in ('Dx_Yur', 'Dx_Nur'):                    # absent in the truth: no invented term
        assert abs(got[k] - true[k]) < 3 * f.sol.sd(th[k]) + 0.05 * _prior_sd(sp)[k], (k, got[k])
    # and they matter: the fit without them explains the sway/yaw accelerations worse
    f0 = F.fit(ds, sp, actuator='thrusters', speed_terms=False)
    assert f.sol.sigma['yaw'] < 0.9 * f0.sol.sigma['yaw']
    assert all(v == 0.0 for v in f0.physical().speed_terms.values())


def test_speed_terms_property_round_trip():
    sp = S.load(DESC / 'omni_boat')
    ph = nominal(sp)
    ph.speed_terms = dict(Dx_Yuv=3.0, Dx_Nur=-1.5)
    assert ph.speed_terms == dict(Dx_Yuv=3.0, Dx_Yur=0.0, Dx_Nuv=0.0, Dx_Nur=-1.5)
    th = ph.theta()
    assert th[1, P.IDX['uv']] == -3.0 and th[2, P.IDX['ur']] == pytest.approx(1.5 - 0.0)   # m26 = 0 here
    with pytest.raises(KeyError):
        ph.speed_terms = dict(Y_uv=1.0)


def test_negative_damping_is_pinned_at_zero_and_reported():
    """A hull whose sway drag the quadratic law cannot carry (true quadratic sway coefficient < 0): an unconstrained
    fit returns negative damping; the product keeps it at 0 exactly and says so."""
    sp = S.load(DESC / 'omni_boat')
    tr = L.truth(sp, seed=3)
    tr.lin[1] = 6.0 * tr.lin[1]                       # stays stable: |v| < 0.9 m/s on these holds
    tr.quad[1] = -0.3 * tr.quad[1]
    pl = L.Plant(sp, tr, current=(0.0, 0.0), seed=3)
    ds = D.build(drive(pl, combos(levels=(0.6,))))
    f = F.fit(ds, sp, actuator='thrusters', current=(0.0, 0.0))
    ph = f.physical()
    assert np.all(ph.quad >= 0) and np.all(ph.lin >= 0) and np.all(np.diag(ph.M) > 0)
    assert ph.quad[1] == pytest.approx(0.0, abs=1e-6 * max(tr.lin[1], 1.0))
    notes = [c['note'] for c in f.diag['constraints']]
    assert any('quadratic damping pinned at 0 on sway' in n for n in notes), notes
    old = F.PHYSICAL_BOUNDS
    try:
        F.PHYSICAL_BOUNDS = False
        fu = F.fit(ds, sp, actuator='thrusters', current=(0.0, 0.0))
    finally:
        F.PHYSICAL_BOUNDS = old
    assert fu.physical().quad[1] < 0                   # the data really pull it negative
    assert not any('damping' in c['note'] for c in fu.diag['constraints'])


def test_bounded_linear_problem_matches_dense_bounded_least_squares():
    from scipy.optimize import lsq_linear
    rng = np.random.default_rng(0)
    n = 400
    X = rng.normal(size=(n, 4))
    y = X @ np.array([1.0, -2.0, 0.5, 3.0]) + 0.1 * rng.normal(size=n)
    pr = LIN.Problem()
    mu, sd = np.array([0.0, 0.0, 0.0, 0.0]), np.array([10.0, 10.0, 10.0, 10.0])
    for k in range(4):
        pr.param(f'p{k}', mu[k], sd[k])
    pr.block('b', y, {f'p{k}': X[:, k] for k in range(4)}, sigma=0.1)
    bounds = {'p1': (-1.0, np.inf), 'p3': (-np.inf, 2.0)}
    sol = pr.solve(iters=1, bounds=bounds)
    A = np.vstack([X / 0.1, np.diag(1 / sd)])
    b = np.r_[y / 0.1, mu / sd]
    ref = lsq_linear(A, b, bounds=([-np.inf, -1.0, -np.inf, -np.inf], [np.inf, np.inf, np.inf, 2.0])).x
    np.testing.assert_allclose(sol.mean, ref, atol=1e-6)
    assert {a[0] for a in sol.active} == {'p1', 'p3'}
    free = pr.solve(iters=1)                            # unbounded: the normal equations, nothing active
    np.testing.assert_allclose(free.mean, np.linalg.lstsq(A, b, rcond=None)[0], atol=1e-8)
    assert free.active == []


def test_actuator_state_matches_the_recursive_definition():
    rng = np.random.default_rng(1)
    c = rng.uniform(-1, 1, (300, 3))
    dt, delay, lag = 0.05, 0.1, 0.12
    got = F.actuator_state(c, dt, delay, lag)
    k = int(round(delay / dt))
    s = np.vstack([np.repeat(c[:1], k, 0), c[:len(c) - k]])
    al = 1 - np.exp(-dt / lag)
    want = np.empty_like(s)
    want[0] = s[0]
    for i in range(1, len(s)):
        want[i] = want[i - 1] + al * (s[i] - want[i - 1])
    np.testing.assert_allclose(got, want, atol=1e-12)
    np.testing.assert_allclose(F.actuator_state(c[:, 0], dt, 0.0, lag)[:5], F.actuator_state(c, dt, 0.0, lag)[:5, 0])


@pytest.mark.parametrize('vehicle', ['omni_boat', 'torpedo_fins'])
def test_reduced_solver_jacobian_matches_finite_differences(vehicle):
    """The nonlinear solve works on each equation's QR factor; its analytic Jacobian (diagonal equations and the
    slender sway-yaw pair through the 2x2 mass block) must match finite differences of the coefficient vectors."""
    sp = S.load(DESC / vehicle)
    pl = L.faulty(sp, 1)
    ds = D.build(drive(pl, combos(levels=(0.6,), hold=3.0, rest=2.0)))
    act = 'thrusters'
    cmd = ds.thr
    pr = nominal(sp)
    streams, msk, vs, _ = F._inputs(ds, sp, pr, act, (), cmd)
    md = F._build(ds, sp, pr, act, (), streams, 0.05, 0.06, np.zeros(2), 'linear', msk, 'coupled', vs, 'per', True,
                  None, True)
    pn, mn = list(md.params), list(md.masses)
    ip = {n: i for i, n in enumerate(pn)}
    im = {n: len(pn) + i for i, n in enumerate(mn)}
    rng = np.random.default_rng(0)
    x = np.r_[[md.params[n][0] + 0.3 * md.params[n][1] * rng.normal() for n in pn],
              [md.masses[n][0] * (1 + 0.1 * rng.normal()) for n in mn]]
    units = [F._Unit(md, md.pair, ip, im)] if md.pair else []
    units += [F._Unit(md, (i,), ip, im) for i in range(len(md.eqs)) if not (md.pair and i in md.pair)]
    assert (md.pair is not None) == (vehicle == 'torpedo_fins')
    for u in units:
        cs, ds_ = u.coef(x, len(x))
        for j in range(len(x)):
            h = 1e-6 * max(abs(x[j]), 1e-3)
            xp, xm = x.copy(), x.copy()
            xp[j] += h
            xm[j] -= h
            num = [(a - b) / (2 * h) for a, b in zip(u.coef(xp)[0], u.coef(xm)[0])]
            for d, nd in zip(ds_, num):
                np.testing.assert_allclose(d[:, j], nd, rtol=1e-5, atol=1e-7 * max(1.0, np.abs(nd).max()))
        # and the residual series it stands for: Z c is the old dense residual acc - prediction
        for c, i in zip(cs, u.idx):
            assert np.isclose(np.sum((u.Z @ c) ** 2), np.sum((u.R @ c) ** 2), rtol=1e-9)


def test_speed_terms_export_round_trip(speedy, tmp_path):
    from hydroid import verify as V
    from hydroid.export import card as XC, crane as XK, derive as X, ros as XR
    sp, tr, true, ds, f = speedy
    ph = f.physical()
    card = XC.build(f, X.derive(f, ds))
    path = XC.write(card, tmp_path / 'card.yaml')
    back = XC.load(path)
    st = back['model']['speed_terms']
    for k, v in ph.speed_terms.items():
        assert st[k] == pytest.approx(v, abs=1e-5)
    # ROS (FLU): the terms keep value and sign; intervals from the posterior
    params = XR.params(back)['hydroid']['model']['speed_terms']
    for k, v in ph.speed_terms.items():
        assert params[k] == pytest.approx(v, abs=1e-5)
        assert params[f'{k}_ci90_lo'] < params[k] < params[f'{k}_ci90_hi']
    # crane: cited, identified
    doc, prov = XK.build(back, sp, card_path=path)
    for k, v in ph.speed_terms.items():
        e = doc['damping']['speedTerms'][k[3:]]
        assert e['value'] == pytest.approx(v, abs=1e-5) and e['source'].startswith('hydroid-card')
    # the card's model (verify's inverse dynamics) carries them exactly where Physical.theta() does
    M, th, _ = V._model(back)
    full = ph.theta()
    for r, b in SPEED_CELLS.values():
        assert th[r, P.IDX[b]] == pytest.approx(full[r, P.IDX[b]], rel=1e-4, abs=1e-4)
