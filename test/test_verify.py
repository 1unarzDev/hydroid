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
    asym[0], asym[3] = 0.82, 1.1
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
