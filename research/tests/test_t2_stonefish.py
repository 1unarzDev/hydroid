"""T2 Stonefish adapter invariants (skipped when the hydroid-stonefish:1.6 image or the driver is missing)."""
import os
import shutil
import subprocess

import numpy as np
import pytest

from hydroid_research.adapters import t2_stonefish as S


def _have_image():
    if shutil.which("docker") is None or not os.path.exists(os.path.join(S.DRV_DIR, "sfdrive")):
        return False
    r = subprocess.run(["docker", "image", "inspect", S.IMAGE], capture_output=True)
    return r.returncode == 0


pytestmark = pytest.mark.skipif(not _have_image(), reason="Stonefish image/driver not built")


@pytest.fixture(scope="module")
def torp():
    T = S.factory("torpedo", "ittc")
    yield T
    T.close()


def test_rest_stays_at_rest(torp):
    r = torp.rollout(np.zeros(6), np.zeros((10, 2)))
    assert np.abs(r["x"]).max() < 1e-9


def test_thrust_probe_matches_gain_over_augmented_mass(torp):
    info = torp.info().split()
    m_aug = float(info[info.index("aug") + 1])
    nd = np.array(torp.proc_zo.cmd("P 0 0 0 0 0 0 3 1 0 0")[0].split(), float)
    assert abs(nd[0] - torp.v.params["kf"][0] / m_aug) < 1e-6
    assert abs(nd[1]) < 1e-9 and abs(nd[2]) < 1e-9


def test_rudder_sign_matches_hydroid_convention(torp):
    # hydroid torpedo: +delta -> +Y force and -N moment (Gd = [0, +, -]) at forward speed
    c = S._to_sf(torp.v, np.array([0.0, 0.2]))[0]
    nd = np.array(torp.proc_zo.cmd("P 0 0 0 1 0 0 3 " + " ".join(map(str, c)))[0].split(), float)
    nd0 = np.array(torp.proc_zo.cmd("P 0 0 0 1 0 0 3 0 0 0")[0].split(), float)
    assert nd[1] - nd0[1] > 0 and nd[2] - nd0[2] < 0


def test_symmetry_mirror_sway(torp):
    a = np.array(torp.proc_zo.cmd("P 0 0 0 1 0.2 0 3 0 0 0")[0].split(), float)
    b = np.array(torp.proc_zo.cmd("P 0 0 0 1 -0.2 0 3 0 0 0")[0].split(), float)
    assert np.allclose([a[0], a[1], a[2]], [b[0], -b[1], -b[2]], rtol=1e-3, atol=1e-6)
