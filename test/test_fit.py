"""The estimator against the loopback plant: injected faults must come back."""
from pathlib import Path

import numpy as np
import pytest

from hydroid import loopback as L
from hydroid.describe import spec as S
from hydroid.est import dataset as D, fit as F

from helpers import drive, steps

DESC = Path(__file__).resolve().parents[1] / 'descriptions'


@pytest.fixture(scope='module')
def omni():
    sp = S.load(DESC / 'omni_boat')
    asym = np.ones(sp.n)
    asym[1] = 0.85
    tr = L.truth(sp, seed=1, cg=[0.0, 0.03, 0], asym=asym, bias=[0, 0, 0.3])
    pl = L.Plant(sp, tr, current=(0.05, -0.03), seed=1)
    return sp, tr, pl, D.build(drive(pl, steps(sp, reps=2)))


def test_thrusters_fit_recovers_faults(omni):
    sp, tr, pl, ds = omni
    f = F.fit(ds, sp, actuator='thrusters')
    ph = f.physical()
    assert np.allclose(f.current, pl.cur, atol=0.01)
    assert abs(f.sol['cgy'] - 0.03) < 3 * max(f.sol.sd('cgy'), 0.003)
    assert abs(ph.bias[2] - 0.3) < 0.1
    k = ph.thr.kf / tr.thr.kf
    assert np.all(np.abs(k - 1) < 0.15)                       # within the datasheet anchor
    assert ph.thr.kf[1] < min(ph.thr.kf[[0, 2, 3]])           # the weak thruster is found
    assert np.allclose(ph.quad / np.diag(ph.M), tr.quad / np.diag(tr.M), rtol=0.3)


def test_body_fit_runs_and_keeps_scale(omni):
    sp, tr, pl, ds = omni
    f = F.fit(ds, sp, actuator='body')
    ph = f.physical()
    assert np.allclose(f.current, pl.cur, atol=0.01)
    assert np.all(np.diag(ph.M) > 0.5 * np.array([sp.mass, sp.mass, sp.inertia[2, 2]]))
    G = f.body_gain()
    assert G.Gp[0, 0] > 0 and G.Gp[1, 1] > 0 and G.Gp[5, 5] > 0
