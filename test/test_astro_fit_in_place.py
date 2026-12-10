"""hydroid's export goes through the real astro/mhseals path: astro's own ``apply`` (back up, write, check) with
mhseals_hardware's own ``config_check`` as the gate, then mhseals' velocity controller plant built from the result.
Skipped when no astro_dock checkout is around ($ASTRO_DOCK or ~/astro_dock)."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from hydroid import loopback as L
from hydroid.describe import spec as S
from hydroid.est import dataset as D, fit as F
from hydroid.export import astro as XA, derive as X

from helpers import drive, steps

DOCK = Path(os.path.expanduser(os.environ.get('ASTRO_DOCK', '~/astro_dock')))
MH = DOCK / 'src' / 'mhseals_hardware'
pytestmark = pytest.mark.skipif(not (DOCK / 'tools' / 'astro' / 'engine' / 'apply.py').exists()
                                or not MH.exists(), reason='no astro_dock checkout with mhseals_hardware')
DESC = Path(__file__).resolve().parents[1] / 'descriptions'


@pytest.fixture(scope='module')
def mh():
    for p in (str(DOCK / 'tools'), str(MH)):
        if p not in sys.path:
            sys.path.insert(0, p)
    from astro.engine import apply as A
    from mhseals_hardware import configuration, velocity_law
    return A, configuration, velocity_law


def _result(name, actuator):
    sp = S.load(DESC / name)
    asym = np.ones(sp.n)
    asym[1] = 0.85
    tr = L.truth(sp, seed=4, cg=[0, 0.03, 0], asym=asym, bias=[0, 0, 0.3])
    pl = L.Plant(sp, tr, current=(0.03, 0.0), seed=4)
    ds = D.build(drive(pl, steps(sp, reps=2)))
    f = F.fit(ds, sp, actuator=actuator)
    return sp, XA.result(X.derive(f, ds), sp, plan='quick')


@pytest.mark.parametrize('actuator', ['body', 'thrusters'])
def test_omni_boat_export_applies_and_controller_starts(mh, tmp_path, actuator):
    A, configuration, velocity_law = mh
    sp, res = _result('omni_boat', actuator)
    keys = {c['key'] for c in res['changes']}
    assert {'decoupling', 'decoupling_negative', 'characterization.mechanical_bias'} <= keys
    assert {f'characterization.speed_curves.{a}{s}' for a in ('surge', 'sway', 'yaw') for s in '+-'} <= keys
    state = tmp_path / 'hardware.yaml'
    check = [sys.executable, '-c', f'import sys; sys.path.insert(0, {str(MH)!r}); '
             'from mhseals_hardware.config_check import main; sys.exit(main())']
    backup, diffs = A.apply(state, res['changes'], defaults=configuration.load_defaults(), check=check,
                            test=res['test'])
    assert backup is not None and diffs
    config = configuration.load_layers(str(state))[0]
    plant = velocity_law.Plant(config)               # raises if the controller would refuse
    assert np.all(plant.limits > 0)
    C = np.array(config['decoupling'], float).reshape(3, 3)
    assert np.all(np.diag(C) > 0) and np.all(np.abs(C) <= 2)


def test_diff_boat_export_says_what_it_cannot_write(mh):
    sp, res = _result('diff_boat', 'thrusters')
    keys = {c['key'] for c in res['changes']}
    assert 'decoupling' not in keys
    assert any('cannot push sway' in n for n in res['notes'])
