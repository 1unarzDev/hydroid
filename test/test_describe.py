from pathlib import Path

import numpy as np
import pytest

from hydroid import yamlio as Y
from hydroid.describe import spec as S

DESC = Path(__file__).resolve().parents[1] / 'descriptions'


@pytest.mark.parametrize('name,axes', [
    ('diff_boat', ['surge', 'yaw']),
    ('omni_boat', ['surge', 'sway', 'yaw']),
    ('pvc_sub', ['surge', 'sway', 'yaw', 'heave', 'roll']),
    ('bluerov2_heavy', ['surge', 'sway', 'yaw', 'heave', 'roll', 'pitch']),
])
def test_reference_descriptions(name, axes):
    sp = S.load(DESC / name)
    assert sorted(sp.axes()) == sorted(axes)
    assert sp.mass > 0 and sp.inertia[2, 2] > 0
    A = sp.allocation()
    assert A.shape == (6, sp.n)
    assert np.allclose(np.linalg.norm(A[:3], axis=0), 1.0)


def test_strict_yaml_refuses_duplicates_and_unknown_keys(tmp_path):
    with pytest.raises(Y.ConfigError, match='duplicate key'):
        Y.loads('a: 1\na: 2\n', 'x.yaml')
    with pytest.raises(Y.ConfigError, match='anchors'):
        Y.loads('a: &x 1\nb: *x\n', 'x.yaml')
    (tmp_path / 'hydroid.yaml').write_text('urdf: none.urdf\nbogus: 1\n')
    with pytest.raises(Y.ConfigError, match="unknown key 'bogus'"):
        S.load(tmp_path)


def test_thruster_match_error_names_links(tmp_path):
    (tmp_path / 'r.urdf').write_text('<robot name="r"><link name="base_link"><inertial><mass value="5"/>'
                                     '<inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial></link>'
                                     '</robot>')
    (tmp_path / 'hydroid.yaml').write_text("urdf: r.urdf\nthrusters: {match: '*_thruster_link', kf: 10}\n")
    with pytest.raises(Y.ConfigError, match='base_link'):
        S.load(tmp_path)
