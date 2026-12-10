"""Golden fits: parameter names, their order and the MAP values on fixed loopback data.

The order sets the least-squares vector and the random-draw order in derive.with_uncertainty, so a refactor that
keeps the numbers must keep this file passing unchanged. A deliberate model change regenerates it:
HYDROID_GOLDEN=write python -m pytest test/test_golden_fit.py
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from hydroid import loopback as L
from hydroid.describe import spec as S
from hydroid.est import dataset as D, fit as F

from helpers import drive, steps

DESC = Path(__file__).resolve().parents[1] / 'descriptions'
GOLDEN = Path(__file__).resolve().parent / 'golden' / 'fits.json'
CASES = [('omni_boat', 'thrusters'), ('omni_boat', 'body'), ('pvc_sub', 'thrusters'), ('pvc_sub', 'body')]


def _fit(vehicle, actuator):
    sp = S.load(DESC / vehicle)
    pl = L.faulty(sp, 3)
    f = F.fit(D.build(drive(pl, steps(sp, reps=1))), sp, actuator=actuator)
    return dict(names=list(f.sol.names), mean=[float(x) for x in f.sol.mean], delay=float(f.delay),
                lag=float(f.lag), current=[float(x) for x in f.current])


@pytest.fixture(scope='module')
def golden():
    if os.environ.get('HYDROID_GOLDEN') == 'write':
        GOLDEN.parent.mkdir(exist_ok=True)
        GOLDEN.write_text(json.dumps({f'{v}/{a}': _fit(v, a) for v, a in CASES}, indent=1) + '\n')
    return json.loads(GOLDEN.read_text())


@pytest.mark.parametrize('vehicle,actuator', CASES)
def test_fit_matches_golden(golden, vehicle, actuator):
    want = golden[f'{vehicle}/{actuator}']
    got = _fit(vehicle, actuator)
    assert got['names'] == want['names']
    assert (got['delay'], got['lag']) == (want['delay'], want['lag'])
    np.testing.assert_allclose(got['current'], want['current'], rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(got['mean'], want['mean'], rtol=1e-6, atol=1e-9)
