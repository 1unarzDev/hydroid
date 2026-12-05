"""Reversed thrusters and flipped readbacks are caught before a fit (hydroid.est.signs)."""
from pathlib import Path

import numpy as np
import pytest

from hydroid import loopback as L
from hydroid.describe import spec as S
from hydroid.est import signs as SG
from hydroid.io import LoopbackVehicle
from hydroid.plans import plans as PL, runner as R

DESC = Path(__file__).resolve().parents[1] / 'descriptions'


def _spin_log(name, flip_prop=None, flip_readback=None, seed=3):
    sp = S.load(DESC / name)
    tr = L.truth(sp, seed=seed)
    if flip_prop is not None:                      # the propeller pushes the other way (handedness / wiring)
        tr.thr.A[:, flip_prop] *= -1
    pl = L.Plant(sp, tr, current=(0.02, -0.01), seed=seed)
    log = R.run(LoopbackVehicle(pl), PL.spin(sp), axes=sp.axes())
    if flip_readback is not None:                  # the stack's readback of one thruster has the other sign
        log['thrusters'].data['a'][:, flip_readback] *= -1
    return sp, log


@pytest.mark.parametrize('name', ['omni_boat', 'pvc_sub'])
def test_described_thrusters_pass(name):
    sp, log = _spin_log(name)
    res = SG.check_signs(log, sp)
    assert [r.thrust for r in res] == ['ok'] * sp.n, SG.words(res)
    assert all(r.readback == 'ok' for r in res)


@pytest.mark.parametrize('name,j', [('omni_boat', 1), ('pvc_sub', 4)])
def test_reversed_prop_is_caught_and_named(name, j):
    sp, log = _spin_log(name, flip_prop=j)
    res = SG.check_signs(log, sp)
    assert res[j].thrust == 'reversed' and res[j].bad
    assert sp.thrusters[j].name in res[j].fix and 'reversed[' in res[j].fix
    assert all(r.thrust == 'ok' for k, r in enumerate(res) if k != j), SG.words(res)


def test_flipped_readback_prints_the_vehicle_file_line():
    sp, log = _spin_log('omni_boat', flip_readback=2)
    res = SG.check_signs(log, sp)
    assert res[2].readback == 'flipped' and res[2].thrust == 'ok'
    assert 'io.thrusters.reversed: [false, false, true, false]' in res[2].fix
