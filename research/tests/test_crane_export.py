"""INTEGRATION (crane): hydroid's crane exporter checked by crane's own code. The boat profile must pass crane's
``validate_profile`` and build its ``ProfilePlant`` (Tools/Characterization/plant.py); the sub profile must load
through crane's ``marine6_profile`` (every number cited, known sources, valid evidence label) into its reference
model. crane is added to sys.path inside the tests only (the core package never imports it, test/test_layering.py);
skipped when no crane checkout is around ($CRANE_ML or ~/crane_ml)."""
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
CRANE = Path(os.path.expanduser(os.environ.get('CRANE_ML', '~/crane_ml')))
pytestmark = pytest.mark.skipif(not (CRANE / 'Tools' / 'Characterization' / 'plant.py').exists()
                                or not (CRANE / 'engine' / 'kernels' / 'marine6_profile.py').exists(),
                                reason='no crane checkout ($CRANE_ML or ~/crane_ml)')
for p in (str(ROOT), str(ROOT / 'test')):
    if p not in sys.path:
        sys.path.insert(0, p)

from helpers import loop_card                                       # noqa: E402
from hydroid.export import card as XC, crane as XK                  # noqa: E402


def _crane(module, *paths):
    for p in paths:
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    return importlib.import_module(module)


@pytest.fixture(scope='module')
def plant():
    return _crane('plant', CRANE / 'Tools' / 'Characterization')


@pytest.fixture(scope='module')
def marine6():
    return _crane('engine.kernels.marine6_profile', CRANE)


@pytest.fixture(scope='module')
def boat_cards(tmp_path_factory):
    sp, cards = loop_card('omni_boat', actuators=('thrusters', 'body'))
    d = tmp_path_factory.mktemp('boat')
    return sp, {k: (c, XC.write(c, d / f'{k}.yaml')) for k, c in cards.items()}, d


@pytest.mark.parametrize('actuator', ['thrusters', 'body'])
def test_boat_profile_passes_crane_validation_and_drives(plant, boat_cards, actuator):
    sp, cards, d = boat_cards
    card, path = cards[actuator]
    out, = XK.write(card, sp, str(d / actuator), card_path=str(path))
    prof = json.load(open(out))
    plant.validate_profile(prof)
    pl = plant.ProfilePlant(prof, prof['fixedDeltaTime'])
    for _ in range(int(round(5.0 / pl.dt))):   # 5 s of surge through the X mixer: FL, FR reverse; RR, RL forward
        pl.step_pwm([1100.0, 1100.0, 1900.0, 1900.0])
    u, v, r = pl.body_velocity()
    assert 0.5 < u < 3.0 and abs(v) < 0.5 * u
    assert max(plant.accuracy_ratio(prof, prof['fixedDeltaTime'])) <= 0.5 or prof['fixedDeltaTime'] == 0.005
    status = {p['name']: p['status'] for p in prof['provenance']['parameters']}
    assert status['addedMass.a26'] == 'prior'
    assert status['thrusters.front_left.kForward'] == ('identified' if actuator == 'thrusters' else 'prior')


def test_sub_profile_loads_through_crane(marine6, tmp_path):
    sp, cards = loop_card('pvc_sub', actuators=('thrusters',))
    card = cards['thrusters']
    cpath = XC.write(card, tmp_path / 'card.yaml')
    out, = XK.write(card, sp, str(tmp_path), card_path=str(cpath))
    assert out.endswith('pvc_sub.crane.vehicle_profile.json')
    data = marine6.load(out)                    # schema + evidence label
    vp = marine6.to_params(data)                # every coefficient cited with a known source and a location
    th = marine6.to_thrusters(data)
    assert np.isclose(vp.mass, sp.mass) and len(th) == sp.n
    assert vp.bg > 0                            # CG below CB: the identified roll/pitch restoring
    src = f'hydroid-card-{XK.card_hash(None, str(cpath))[:12]}'
    assert src in data['sources']
    assert data['hydrodynamics']['addedMass']['u']['source'] == src
    assert data['hydrodynamics']['addedMass']['u']['location'].startswith('model.mass[0]')
    assert data['rigidBody']['massKg']['source'] != src           # the description's, not identified
    prior = [p['name'] for p in data['provenance']['parameters'] if p['status'] == 'prior']
    assert 'quadraticDamping.p' in prior and 'massKg' in prior
