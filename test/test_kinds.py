"""Actuator kinds and model additions: injected faults come back on the loopback plant, and sidecar mistakes are
refused with file:line."""
from pathlib import Path

import numpy as np
import pytest

from hydroid import loopback as L
from hydroid import yamlio as Y
from hydroid.describe import spec as S
from hydroid.est import dataset as D, fit as F

from helpers import drive, steps

DESC = Path(__file__).resolve().parents[1] / 'descriptions'
URDF = ('<robot name="r"><link name="base_link"><inertial><mass value="20"/>'
        '<inertia ixx="1" iyy="2" izz="3" ixy="0" ixz="0" iyz="0"/></inertial></link>'
        '<link name="a_thruster_link"/><joint name="a_j" type="fixed"><parent link="base_link"/>'
        '<child link="a_thruster_link"/><origin xyz="-0.5 0.2 0" rpy="0 0 0"/></joint>'
        '<link name="b_thruster_link"/><joint name="b_j" type="fixed"><parent link="base_link"/>'
        '<child link="b_thruster_link"/><origin xyz="-0.5 -0.2 0" rpy="0 0 0"/></joint>{extra}</robot>')


def _vehicle(tmp_path, sidecar, extra='', files=None):
    (tmp_path / 'r.urdf').write_text(URDF.format(extra=extra))
    (tmp_path / 'hydroid.yaml').write_text('urdf: r.urdf\n' + sidecar)
    for k, v in (files or {}).items():
        (tmp_path / k).write_text(v)
    return tmp_path


# ------------------------------------------------------------------------------------------------ thrust tables
def test_table_shape_normalised_and_scaled():
    sp = S.load(DESC / 'table_boat')
    th = sp.actuators()
    assert sp.thrusters[0].kf == pytest.approx(51.5) and sp.thrusters[0].kr == pytest.approx(40.2)
    T = th.thrust(np.array([1.0, -1.0, 0.5, 0.05]))
    assert T == pytest.approx([51.5, -40.2, 18.1, 0.0])
    a = np.linspace(-1, 1, 81)
    s = th.shape(np.column_stack([a] * 4))[:, 0]
    assert np.all(np.diff(s) >= 0)                            # monotone


def test_table_fit_recovers_weak_thruster():
    sp = S.load(DESC / 'table_boat')
    asym = np.ones(sp.n)
    asym[2] = 0.8
    tr = L.truth(sp, seed=2, asym=asym, bias=[0, 0, 0.2])
    pl = L.Plant(sp, tr, current=(0.03, 0.0), seed=2)
    f = F.fit(D.build(drive(pl, steps(sp, reps=2))), sp, actuator='thrusters')
    ph = f.physical()
    assert ph.thr.table is not None
    k = ph.thr.kf / tr.thr.kf
    assert np.all(np.abs(k - 1) < 0.15)
    assert ph.thr.kf[2] < min(ph.thr.kf[[0, 1, 3]])           # the weak thruster is found
    assert abs(ph.bias[2] - 0.2) < 0.1


@pytest.mark.parametrize('csv,match', [
    ('command,N\n-1,-10\n0,0\n0.5,6\n0.4,8\n1,10\n', r't\.csv:5: table commands must increase'),
    ('-1,-10\n0,0\n0.5,6\n0.7,5\n1,10\n', r't\.csv:4: table thrust must not fall'),
    ('-0.5,-10\n0,0\n1,10\n', r't\.csv:1: the table must cover commands -1..1'),
    ('-1,-10\n0,0\n0.5,x\n1,10\n', r't\.csv:3: expected two numbers'),
    ('-1,-10\n0,1\n1,10\n', r't\.csv:2: thrust 1 N at zero command'),
])
def test_table_csv_errors_name_file_and_line(tmp_path, csv, match):
    p = _vehicle(tmp_path, "thrusters: {match: '*_thruster_link', curve: table, table: t.csv}\n", files={'t.csv': csv})
    with pytest.raises(Y.ConfigError, match=match):
        S.load(p)


def test_table_inline_errors_name_sidecar_line(tmp_path):
    p = _vehicle(tmp_path, "hull: surface\nthrusters:\n  match: '*_thruster_link'\n  curve: table\n"
                           "  table: [[-1, -5], [0, 0], [0.9, 5]]\n")
    with pytest.raises(Y.ConfigError, match=r'hydroid\.yaml:4: thrusters \(row 3\): the table must cover'):
        S.load(p)
    p = _vehicle(tmp_path, "thrusters: {match: '*_thruster_link', table: [[-1, -5], [1, 5]], curve: t200}\n")
    with pytest.raises(Y.ConfigError, match='table: needs curve: table'):
        S.load(p)
