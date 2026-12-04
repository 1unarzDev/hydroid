"""The exporter registry and the ros exporter, on cards from one loopback quick run (no ROS needed)."""
import copy
import math

import numpy as np
import pytest
import yaml

from hydroid import cli, commands, frames as F
from hydroid.export import card as XC, registry as XR, ros as XR_ros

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
    assert names == [f'export {m.NAME}' for m in XR.EXPORTERS] == ['export astro', 'export ros']
    for m in XR.EXPORTERS:
        assert callable(m.write) and m.PARAMS[0]['name'] == 'card'
        c, rest = commands.find(['export', m.NAME, 'x.yaml'])
        assert c['handler'] == 'hydroid.cli:cmd_export' and rest == ['x.yaml']


def test_cli_writes_each_export(boat, tmp_path, monkeypatch, capsys):
    sp, cards, paths = boat
    monkeypatch.setenv('ASTRO_DATA', str(tmp_path / 'astro'))
    assert cli.main(['export', 'ros', str(paths['thrusters']), '--out', str(tmp_path)]) == 0
    assert (tmp_path / 'omni_boat.hydroid.params.yaml').exists()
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
