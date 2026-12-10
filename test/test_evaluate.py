"""A card predicts its own vehicle, and compare() tells two cards of one vehicle from two different vehicles."""
from pathlib import Path

import numpy as np

from helpers import loop_card
from hydroid import api, evaluate as PD, loopback as L
from hydroid.io import LoopbackVehicle
from hydroid.plans import plans as PL, runner as R

DESC = Path(__file__).resolve().parents[1] / 'descriptions'


def test_fit_of_round_trips_the_card_model():
    sp, cards = loop_card('omni_boat', actuators=('thrusters', 'body'))
    for act, card in cards.items():
        f = PD.fit_of(card, sp)
        assert f.actuator == act
        assert np.allclose(np.diag(f.physical().M), card['model']['mass'], rtol=1e-4)


def test_predict_a_fresh_log_through_the_card():
    sp, cards = loop_card('omni_boat', actuators=('thrusters', 'body'))
    tr = L.truth(sp, seed=4, cg=[0.0, 0.04, 0.0], asym=np.r_[0.85, np.ones(sp.n - 1)], bias=[0.0, 0.0, 0.5])
    pl = L.Plant(sp, tr, current=(0.03, -0.02), seed=9)
    log = R.run(LoopbackVehicle(pl), PL.standard(sp), axes=sp.axes())
    for act, card in cards.items():
        p = PD.predict(card, log, sp)
        assert p.windows > 10
        assert np.all(p.nrmse < (0.25 if act == 'thrusters' else 0.6)), (act, p.nrmse)


def test_compare_same_vehicle_overlaps_and_a_heavier_one_does_not():
    sp, a = loop_card('omni_boat', seed=4)
    _, b = loop_card('omni_boat', seed=5)
    c = PD.compare(a['thrusters'], b['thrusters'])
    assert c.rows and c.get('M0') is not None
    share = np.mean([r.overlap for r in c.rows])
    assert share > 0.8, c.table()
    heavy = {**a['thrusters'], 'posterior': dict(a['thrusters']['posterior'])}
    po = heavy['posterior']
    i = po['names'].index('M0')
    po['mean'] = list(po['mean'])
    po['mean'][i] *= 2.0
    assert not PD.compare(a['thrusters'], heavy).get('M0').overlap


def test_characterize_is_the_whole_tool_in_one_call():
    sp = api.load(DESC / 'diff_boat')
    pl = L.Plant(sp, L.truth(sp, seed=1), seed=1)
    res = api.characterize(LoopbackVehicle(pl), sp, plan='quick', draws=20)
    assert res.card['schema'] == 'hydroid.card/1' and res.fit.actuator in ('thrusters', 'body')


def test_describe_without_a_urdf_matches_the_description():
    sp = api.load(DESC / 'omni_boat')
    d = api.describe_vehicle(sp.name, sp.hull, sp.mass, np.diag(sp.inertia),
                     [dict(name=t.name, position=t.pos, direction=t.dir, kf=t.kf, kr=t.kr) for t in sp.thrusters])
    assert np.allclose(d.allocation(), sp.allocation()) and d.axes() == sp.axes()


def test_compare_handles_a_subs_vertical_correction():
    sp, a = loop_card('pvc_sub', seed=4)
    c = PD.compare(a['thrusters'], a['thrusters'])
    assert c.get('vertical[0]') is not None and all(r.overlap for r in c.rows)


def test_describe_vehicle_is_not_shadowed_by_the_describe_package():
    import hydroid
    import hydroid.describe.spec  # noqa: F401  (the subpackage named like the old function)
    assert callable(hydroid.describe_vehicle) and callable(hydroid.characterize)
