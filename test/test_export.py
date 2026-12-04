"""The exporter registry and the ros / crane exporters, on cards from one loopback quick run (no ROS, no crane here:
crane's own validators run in research/tests/test_crane_export.py when crane is around)."""
import copy
import math

import numpy as np
import pytest
import yaml

from hydroid import cli, commands, frames as F
from hydroid.describe.spec import Thruster, VehicleSpec
from hydroid.export import card as XC, crane as XK, registry as XR, ros as XR_ros

from helpers import loop_card


@pytest.fixture(scope='module')
def boat(tmp_path_factory):
    sp, cards = loop_card('omni_boat', actuators=('thrusters', 'body'))
    d = tmp_path_factory.mktemp('cards')
    paths = {k: XC.write(c, d / f'{k}.yaml') for k, c in cards.items()}
    return sp, cards, paths


# ---------------------------------------------------------------------------------------------- registry
def test_every_exporter_is_a_command_with_help():
    names = [c['name'] for c in commands.COMMANDS if c['name'].startswith('export ')]
    assert names == [f'export {m.NAME}' for m in XR.EXPORTERS] == ['export astro', 'export ros', 'export crane']
    for m in XR.EXPORTERS:
        assert callable(m.write) and m.PARAMS[0]['name'] == 'card'
        c, rest = commands.find(['export', m.NAME, 'x.yaml'])
        assert c['handler'] == 'hydroid.cli:cmd_export' and rest == ['x.yaml']


def test_cli_writes_each_export(boat, tmp_path, monkeypatch, capsys):
    sp, cards, paths = boat
    monkeypatch.setenv('ASTRO_DATA', str(tmp_path / 'astro'))
    assert cli.main(['export', 'ros', str(paths['thrusters']), '--out', str(tmp_path)]) == 0
    assert (tmp_path / 'omni_boat.hydroid.params.yaml').exists()
    assert cli.main(['export', 'crane', str(paths['body']), '--out', str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert (tmp_path / 'omni_boat.crane.json').exists() and 'crane sim up --card' in out
    prior = next(line for line in out.splitlines() if line.startswith('prior ('))
    assert 'thrusters.front_left.kForward' in prior and 'addedMass.a26' in prior       # said, not hidden
    assert cli.main(['export', 'astro', str(paths['thrusters'])]) == 0
    assert 'astro apply' in capsys.readouterr().out


# ---------------------------------------------------------------------------------------------- ros
def _leaves(d, pre=''):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from _leaves(v, f'{pre}{k}.')
        else:
            yield pre + k, v


def test_ros_params_round_trip_with_plain_yaml(boat, tmp_path):
    sp, cards, _ = boat
    card = cards['thrusters']
    path, = XR_ros.write(card, sp, str(tmp_path))
    assert path.endswith('omni_boat.hydroid.params.yaml')
    doc = yaml.safe_load(open(path))
    assert list(doc) == ['/**'] and list(doc['/**']) == ['ros__parameters']
    h = doc['/**']['ros__parameters']['hydroid']
    assert h['vehicle'] == 'omni_boat' and h['frame'] == 'FLU'
    for k, v in _leaves(h, 'hydroid.'):                       # only ROS parameter types, names ROS accepts
        assert all(c.isalnum() or c in '._' for c in k), k
        assert isinstance(v, (bool, int, float, str, list)), (k, v)
        if isinstance(v, list):
            assert v and len({type(x) for x in v}) == 1 and type(v[0]) in (float, int, str, bool), (k, v)
        if isinstance(v, float):
            assert math.isfinite(v), k
    m, c = h['model'], h['corrections']
    assert np.allclose(m['mass'], card['model']['mass'])
    for key in ('mass', 'damping_linear', 'thruster_kf', 'cg_offset_m', 'bias_force'):
        lo, hi = np.array(m[key + '_ci90_lo']), np.array(m[key + '_ci90_hi'])
        assert np.all(lo <= np.array(m[key]) + 1e-9) and np.all(np.array(m[key]) <= hi + 1e-9), key
    # FRD -> FLU: the CG is 4 cm to starboard in the truth, so FLU y is negative; yaw bias +0.5 N m (FRD) -> negative
    assert m['cg_offset_m'][1] < -0.02 and m['bias_force'][2] < 0
    assert np.allclose(c['trim_effort'], F.six(card['corrections']['trim_effort']))
    C = np.array(c['decoupling']).reshape(c['decoupling_shape'])
    Cp, _ = F.split_pair(np.array(card['corrections']['decoupling']),
                         np.array(card['corrections']['decoupling_negative']))
    assert np.allclose(C, Cp)
    assert set(c['speed']) == {f'{a}_{s}' for a in ('surge', 'sway', 'yaw') for s in ('pos', 'neg')}
    assert np.isclose(c['speed']['sway_pos']['vmax'], card['corrections']['speed']['sway-']['vmax'])
    assert h['gate']['decoupling']['kept'] is True


def test_ros_never_writes_a_withheld_correction(boat, tmp_path):
    sp, cards, _ = boat
    card = copy.deepcopy(cards['thrusters'])
    corr = card['corrections']
    corr['gate']['decoupling'] = dict(kept=False, reason='mixer not measured')
    corr['decoupling'] = corr['decoupling_negative'] = np.eye(6).tolist()     # what the gate does to the card
    corr['gate']['trim']['kept'] = False
    corr['trim_effort'] = [0.0] * 6
    h = yaml.safe_load(open(XR_ros.write(card, sp, str(tmp_path))[0]))['/**']['ros__parameters']['hydroid']
    c = h['corrections']
    assert 'decoupling' not in c and 'decoupling_negative' not in c and 'trim_effort' not in c
    assert c['withheld'] == ['decoupling', 'trim']
    assert h['gate']['decoupling'] == dict(kept=False, reason='mixer not measured')


def test_ros_params_parse_with_rclpy(boat, tmp_path):
    rclpy_param = pytest.importorskip('rclpy.parameter')
    sp, cards, _ = boat
    path = XR_ros.write(cards['thrusters'], sp, str(tmp_path))[0]
    got = rclpy_param.parameter_dict_from_yaml_file(path)          # rcl_interfaces Parameter messages by name
    val = {k: rclpy_param.parameter_value_to_python(p.value) for k, p in got.items()}
    assert all(p.value.type != 0 for p in got.values())             # 0 = PARAMETER_NOT_SET: a type ROS refused
    assert val['hydroid.vehicle'] == 'omni_boat'
    assert len(val['hydroid.corrections.decoupling']) == 36 and list(val['hydroid.corrections.decoupling_shape']) == [6, 6]
    assert val['hydroid.gate.decoupling.kept'] is True


# ---------------------------------------------------------------------------------------------- crane (pure)
def _spec(thrusters, io=None):
    return VehicleSpec('t', 'surface', 20.0, np.diag([1.0, 2.0, 3.0]), thrusters, io=io or {}, source='')


def _card(cg=None, kf=None):
    names = ['M0', 'M1', 'M2', 'th0_u', 'th0_u|u|', 'th1_v', 'th1_v|v|', 'th2_r', 'th2_r|r|']
    model = dict(mass=[24.0, 30.0, 4.0], damping_linear=[5.0, 8.0, 2.0], damping_quadratic=[20.0, 40.0, 6.0],
                 bias_force=[0.0, 0.0, 0.0])
    if cg is not None:
        model['cg_offset_m'], names = list(cg), names + ['cgx', 'cgy']
    if kf is not None:
        model['thrusters'] = {'a': dict(kf=kf, kr=0.8 * kf)}
        names += ['kf0', 'kr0']
    return dict(schema='hydroid.card/1', vehicle='t', plan='quick', hydroid='0', date='',
                fit=dict(actuator='thrusters' if kf else 'body', delay_s=0.04, lag_s=0.1),
                model=model, corrections=dict(speed={}), posterior=dict(names=names))


def test_crane_frames_cg_to_starboard_is_negative_port_and_alpha_is_ccw():
    sp = _spec([Thruster('a', np.array([-0.3, 0.2, 0.1]), np.array([0.6, 0.8, 0.0]), 40.0, 30.0)])
    prof, prov = XK.boat_profile(_card(cg=[0.01, 0.05], kf=36.0), sp)
    assert np.isclose(prof['comBow'], 0.01) and np.isclose(prof['comPort'], -0.05)      # 5 cm starboard
    t = prof['thrusters'][0]
    assert np.allclose([t['x'], t['y'], t['z']], [-0.3, -0.2, -0.1])                  # FRD (stbd, down) -> FLU
    assert np.isclose(t['alphaDeg'], math.degrees(math.atan2(-0.8, 0.6)))            # forward + starboard: -53.1
    assert np.isclose(t['kForward'], 36.0) and np.isclose(t['kReverse'], 28.8)
    assert {'comBow', 'comPort', 'thrusters.a.kForward'} <= set(prov.names('identified'))


def test_crane_splits_effective_mass_and_lists_priors():
    sp = _spec([Thruster('a', np.zeros(3), np.array([1.0, 0.0, 0.0]), 40.0, 30.0)])
    prof, prov = XK.boat_profile(_card(), sp)                       # body fit: no CG, no per-thruster gains
    assert np.allclose([prof['addedMass'][k] for k in ('a11', 'a22', 'a66')], [4.0, 10.0, 1.0])
    assert prof['addedMass']['a26'] == 0.0 and prof['comPort'] == 0.0
    assert prof['thrusters'][0]['kForward'] == 40.0 and prof['thrusters'][0]['tauT'] == 0.1
    assert prof['sway'] == dict(d1Pos=8.0, d1Neg=8.0, d2Pos=40.0, d2Neg=40.0)
    prior = set(prov.names('prior'))
    assert {'addedMass.a26', 'comBow', 'comPort', 'thrusters.a.kForward', 'heave', 'mass'} <= prior
    assert not prior & set(prov.names('identified'))
    assert prof['provenance']['parameters'] == prov.rows


def test_crane_reversed_esc_and_pwm_span():
    io = dict(thrusters=dict(topic='/pwm', type='pwm', neutral=1490, span=200, reversed=[True]))
    sp = _spec([Thruster('a', np.zeros(3), np.array([1.0, 0.0, 0.0]), 40.0, 30.0)], io)
    t = XK.boat_profile(_card(), sp)[0]['thrusters'][0]
    assert np.isclose(abs(t['alphaDeg']), 180.0)                    # above neutral it pushes backwards
    assert np.isclose(t['kForward'], 30.0 * 4) and np.isclose(t['kReverse'], 40.0 * 4)   # (400 / 200)^2
    assert t['offsetUs'] == -10.0


def test_crane_boat_from_a_real_card_writes_no_correction(boat, tmp_path):
    sp, cards, paths = boat
    path, = XK.write(cards['thrusters'], sp, str(tmp_path), card_path=str(paths['thrusters']))
    import json
    prof = json.load(open(path))
    assert 'pairing' not in prof and 'decoupling' not in json.dumps(prof)
    assert [t['name'] for t in prof['thrusters']] == [t.name for t in sp.thrusters]
    assert prof['comPort'] < -0.02                                  # the truth's CG is 4 cm to starboard
    assert prof['provenance']['inputs'][0]['sha256'] == XK.card_hash(None, str(paths['thrusters']))
