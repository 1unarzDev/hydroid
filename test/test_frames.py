"""hydroid.frames: every FRD <-> FLU conversion, each its own inverse."""
import numpy as np

from hydroid import frames as F
from hydroid.export import astro as XA


def test_flips_are_their_own_inverse():
    rng = np.random.default_rng(0)
    v, w = rng.normal(size=3), rng.normal(size=6)
    assert np.allclose(F.vec(F.vec(v)), v) and np.allclose(F.six(F.six(w)), w)
    T = rng.normal(size=(3, 3))
    assert np.allclose(F.tensor(F.tensor(T)), T)
    Mp, Mn = rng.normal(size=(6, 6)), rng.normal(size=(6, 6))
    assert all(np.allclose(a, b) for a, b in zip(F.split_pair(*F.split_pair(Mp, Mn)), (Mp, Mn)))


def test_starboard_is_negative_port():
    assert np.allclose(F.vec([0.2, 0.05, 0.1]), [0.2, -0.05, -0.1])     # 5 cm starboard, 10 cm down
    assert np.allclose(F.planar([1.0, 0.5, 0.3]), [1.0, -0.5, -0.3])    # yaw right (FRD) = clockwise (FLU)
    assert F.signed_axis('sway+', -1) == 'sway-' and F.signed_axis('surge-', 1) == 'surge-'


def test_split_pair_takes_the_other_matrix_on_flipped_axes():
    """A positive FLU sway command is a negative FRD one: its column comes from the negative matrix."""
    Cp, Cn = np.eye(6), np.eye(6)
    Cp[5, 1], Cn[5, 1] = 0.1, 0.3          # FRD: sway+ leaks 0.1 into yaw, sway- 0.3
    Fp, Fn = F.split_pair(Cp, Cn)
    assert np.isclose(Fp[5, 1], 0.3) and np.isclose(Fn[5, 1], 0.1)     # signs: (-1)(-1) on yaw row, sway column


def test_heading_and_interval():
    assert np.isclose(F.heading_deg([1.0, 0.0, 0.0]), 0.0)
    assert np.isclose(F.heading_deg([0.0, 1.0, 0.0]), -90.0)            # pushes to starboard: clockwise in FLU
    assert np.isclose(F.heading_deg([-np.sqrt(0.5), -np.sqrt(0.5), 0.0]), 135.0)   # back and to port
    lo, hi = F.interval([1.0, 2.0], [3.0, 4.0], np.array([1.0, -1.0]))
    assert np.allclose(lo, [1.0, -4.0]) and np.allclose(hi, [3.0, -2.0])


def test_astro_matrices_use_the_same_rule():
    rng = np.random.default_rng(1)
    Cp, Cn = np.eye(6) + 0.1 * rng.normal(size=(6, 6)), np.eye(6) + 0.1 * rng.normal(size=(6, 6))
    a, b = XA._flu_matrices(Cp, Cn)
    i = [0, 1, 5]
    c, d = F.split_pair(Cp, Cn)
    assert np.allclose(a, c[np.ix_(i, i)]) and np.allclose(b, d[np.ix_(i, i)])
