"""hydroid verify on the loopback plant: an exported correction is kept, a wrong one is reverted."""
from pathlib import Path

import numpy as np
import pytest

from hydroid import loopback as L, verify as V
from hydroid.describe import spec as S
from hydroid.est import dataset as D, fit as F
from hydroid.export import card as XC, derive as X
from hydroid.io import LoopbackVehicle
from hydroid.plans import plans as PL, runner as R

DESC = Path(__file__).resolve().parents[1] / 'descriptions'


def plant(sp, seed=4):
    asym = np.ones(sp.n)
    asym[0], asym[-1] = 0.82, 1.1
    tr = L.truth(sp, seed=seed, cg=[0.0, 0.05, 0], asym=asym, bias=[0.0, 0.0, 0.8])
    return L.Plant(sp, tr, current=(0.03, -0.02), seed=seed)


@pytest.fixture(scope='module')
def boat():
    sp = S.load(DESC / 'omni_boat')
    pl = plant(sp)
    log = R.run(LoopbackVehicle(pl), PL.quick(sp), axes=sp.axes())
    ds = D.build(log)
    f = F.fit(ds, sp, actuator='thrusters')
    der = X.with_uncertainty(f, ds, draws=40)
    card = XC.build(f, der)
    before = V.measure(R.run(LoopbackVehicle(plant(sp)), V.plan(sp), axes=sp.axes()), card)
    return sp, card, der, before


def _after(sp, card, C, Cn, trim):
    pl = plant(sp)
    pl.mixer.C, pl.mixer.Cn, pl.mixer.trim = C, Cn, trim
    return V.measure(R.run(LoopbackVehicle(pl), V.plan(sp), axes=sp.axes()), card)


def test_exported_correction_is_kept(boat):
    sp, card, der, before = boat
    assert len(before['cross']) >= 8
    after = _after(sp, card, der['decoupling'], der['decoupling_negative'], der['trim_effort'])
    v = V.verdict(before, after)
    assert v['verdict'] == 'keep', v
    assert 'keep the correction' in V.report(v, 0.6)


def test_wrong_correction_is_reverted(boat):
    sp, card, der, before = boat
    bad = np.eye(6)
    bad[5, 0] = bad[5, 1] = bad[1, 5] = 0.3
    v = V.verdict(before, _after(sp, card, bad, bad, np.zeros(6)))
    assert v['verdict'] == 'revert', v


def test_harmful_trim_is_reverted(boat):
    # a trim changes nothing pushed (the holds subtract the still drift) but pushes the vehicle at rest: verify judges
    # the push at rest against the card's water current
    sp, card, der, before = boat
    assert len(before.get('still_off', [])) >= 2
    trim = np.zeros(6)
    trim[0] = 0.15
    v = V.verdict(before, _after(sp, card, np.eye(6), np.eye(6), trim))
    assert v['verdict'] == 'revert', v
    assert v['still_after'] > v['still_before']
    assert 'Push with no command' in V.report(v, 0.6)


def test_hold_force_needs_no_steady_state():
    """A hold far from steady state (1.5 s from rest) still gives the force that drives it."""
    from hydroid.model import planar as P
    M = np.diag([30.0, 45.0, 6.0])
    th = P.theta_from_damping(np.array([20.0, 40.0, 5.0]), np.array([15.0, 30.0, 3.0])) + P.coriolis_theta(30.0, 45.0)
    tau = np.array([25.0, -3.0, 1.5])
    dt, nu, t, rows = 0.01, np.zeros(3), [], []
    for i in range(150):
        rows.append(nu.copy())
        t.append(i * dt)
        nu = nu + dt * np.linalg.solve(M, th @ P.phi(nu) + tau)
    got = V.hold_force(np.array(t), np.array(rows), M, th)
    assert np.allclose(got, tau, rtol=0.02, atol=0.05), got


def test_short_holds_count_on_a_small_arena():
    """diff_boat's surge holds cannot last long enough in its arena to settle; the wrong decoupling leaks through
    surge (yaw <- surge), so verify must measure those holds to revert it."""
    sp = S.load(DESC / 'diff_boat')
    prims = V.plan(sp)
    assert sum(p.axis == 'surge' for p in prims) >= 2
    log = R.run(LoopbackVehicle(plant(sp)), PL.quick(sp, thrusters=True), axes=sp.axes())
    ds = D.build(log)
    f = F.fit(ds, sp, actuator='thrusters')
    card = XC.build(f, X.derive(f, ds))
    before = V.measure(R.run(LoopbackVehicle(plant(sp)), prims, axes=sp.axes()), card)
    assert 0 in before['axis'], before['axis']
    bad = np.eye(6)
    bad[5, 0] = bad[5, 1] = bad[1, 5] = 0.3
    pl = plant(sp)
    pl.mixer.C = pl.mixer.Cn = bad
    v = V.verdict(before, V.measure(R.run(LoopbackVehicle(pl), prims, axes=sp.axes()), card))
    assert v['verdict'] == 'revert', v
