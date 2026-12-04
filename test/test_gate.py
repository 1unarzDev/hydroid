"""The export gate: real corrections pass, corrections that would not help are withheld with a reason."""
from pathlib import Path

import numpy as np
import pytest

from hydroid import loopback as L
from hydroid.describe import spec as S
from hydroid.est import dataset as D, fit as F
from hydroid.export import derive as X, gate as G

from helpers import drive, steps

DESC = Path(__file__).resolve().parents[1] / 'descriptions'


@pytest.fixture(scope='module', params=['effort', 'thrust'])
def omni(request):
    sp = S.load(DESC / 'omni_boat')
    asym = np.ones(sp.n)
    asym[1] = 0.8
    tr = L.truth(sp, seed=2, cg=[0.0, 0.04, 0], asym=asym, bias=[1.0, -0.8, 0.6])
    pl = L.Plant(sp, tr, current=(0.02, -0.01), seed=2)
    pl.mixer.space = request.param
    ds = D.build(drive(pl, steps(sp, reps=2)))
    f = F.fit(ds, sp, actuator='thrusters')
    return sp, tr, ds, f


def test_real_corrections_are_kept(omni):
    sp, tr, ds, f = omni
    d = G.gate(f, ds, X.derive(f, ds), draws=60)
    assert d['gate']['decoupling']['kept'], d['gate']
    assert d['gate']['trim']['kept'], d['gate']
    assert not np.allclose(d['decoupling'], np.eye(6))


def test_a_wrong_decoupling_is_withheld(omni):
    sp, tr, ds, f = omni
    d = X.derive(f, ds)
    bad = np.eye(6)
    bad[5, 0] = bad[1, 0] = 0.35                 # pure surge now also pushes yaw and sway hard
    d['decoupling'], d['decoupling_negative'] = bad, bad
    g = G.gate(f, ds, d, draws=60)
    assert not g['gate']['decoupling']['kept']
    assert np.allclose(g['decoupling'], np.eye(6))
    assert any('decoupling withheld' in n for n in g['notes'])


def test_decoupling_without_a_measured_mixer_is_withheld(omni):
    sp, tr, ds, f = omni
    d = X.derive(f, ds)
    d['mixer'] = None                            # as when the log has a readback but no body command
    g = G.gate(f, ds, d, draws=20)
    assert not g['gate']['decoupling']['kept']
    assert any('not measured' in n for n in g['notes'])


def test_withheld_trim_withholds_the_bias_velocity_too(omni):
    sp, tr, ds, f = omni
    d = X.derive(f, ds)
    d['trim_effort'] = -np.asarray(d['trim_effort'])          # a trim that pushes the wrong way: cannot help
    g = G.gate(f, ds, d, draws=30)
    assert not g['gate']['trim']['kept']
    assert np.allclose(g['bias_velocity'], 0)
