"""The one mixer law (hydroid.model.mixing), the one leakage metric (hydroid.model.leakage), the one PWM map."""
import numpy as np
import pytest

from hydroid.io.pwm import PwmMap
from hydroid.model import leakage as LK, mixing as MX


def _mm(space, n=4, seed=0):
    rng = np.random.default_rng(seed)
    return dict(space=space, Mp=rng.normal(0, 0.5, (n, 6)), Mn=rng.normal(0, 0.5, (n, 6)))


def _old_through_mixer(mm, e, C, Cn, trim):
    """The law as export/gate.py wrote it before it moved to mixing (kept here as the reference)."""
    ap = lambda v: mm['Mp'] @ np.maximum(v, 0) + mm['Mn'] @ np.minimum(v, 0)
    if mm['space'] == 'effort':
        T = np.zeros(mm['Mp'].shape[0])
        for j in range(6):
            if e[j] != 0:
                p = ap((C if e[j] > 0 else Cn)[:, j] * e[j])
                T += p * np.abs(p)
        if np.any(trim):
            p = ap(trim)
            T += p * np.abs(p)
    else:
        T = ap(C @ np.maximum(e, 0) + Cn @ np.minimum(e, 0) + trim)
    a = np.sign(T) * np.sqrt(np.abs(T))
    peak = np.max(np.abs(a))
    return a / peak if peak > 1.0 else a


@pytest.mark.parametrize('space', ['effort', 'thrust'])
def test_measured_law_matches_the_reference_bit_for_bit(space):
    rng = np.random.default_rng(1)
    mm = _mm(space)
    for _ in range(50):
        e = rng.uniform(-1, 1, 6) * (rng.random(6) < 0.5)
        C, Cn = np.eye(6) + rng.normal(0, 0.1, (6, 6)), np.eye(6) + rng.normal(0, 0.1, (6, 6))
        trim = rng.normal(0, 0.05, 6) * (rng.random() < 0.5)
        a, ang = MX.mix(MX.measured(mm), e, C, Cn, trim)
        assert ang is None
        assert np.array_equal(a, _old_through_mixer(mm, e, C, Cn, trim))


def test_measured_part_takes_the_sign_per_component():
    mm = dict(space='thrust', Mp=np.eye(6)[:4] * 2.0, Mn=np.eye(6)[:4] * 3.0)
    v = np.array([0.1, -0.1, 0, 0, 0, 0])
    assert np.allclose(MX.measured(mm).part(v), [0.2, -0.3, 0, 0])


def test_commands_scale_down_together_when_one_saturates():
    law = MX.Law('thrust', lambda v: np.array([4.0 * v[0], 1.0 * v[0]]))
    a, _ = MX.mix(law, [1, 0, 0, 0, 0, 0])
    assert np.isclose(np.max(np.abs(a)), 1.0) and np.isclose(a[1] / a[0], 0.5)


def test_leakage_pushes_each_axis_both_signs_and_reads_still_with_bias():
    full = np.array([10.0, 10.0, 0, 0, 0, 5.0])
    push = lambda e: (np.array([10 * e[0], 0.5 * e[0], 0, 0, 0, 0.0]), np.abs(e[:2]))
    cross, still = LK.leakage(push, full, [0], bias6=np.array([0, 0, 0, 0, 0, 0.25]))
    assert np.isclose(cross, max(0.3 / 10, 0.25 / 5)) and np.isclose(still, 0.25 / 5)


def test_leakage_halves_while_saturated():
    seen = []

    def push(e):
        seen.append(abs(e[0]))
        return np.zeros(6), np.array([1.0 if abs(e[0]) > 0.2 else 0.1])
    LK.leakage(push, np.ones(6), [0], level=0.6)
    assert seen[:3] == [0.6, 0.3, 0.15]


def test_pwm_map_round_trip_and_reversal():
    m = PwmMap.of({'neutral': 1520, 'span': 380, 'reversed': [False, True]}, 2)
    e = np.array([0.5, 0.5])
    assert np.allclose(m.to_pwm(e), [1710, 1330])
    assert np.allclose(m.to_effort(m.to_pwm(e)), e)
    assert np.allclose(PwmMap().to_effort([1100, 1900, 2100]), [-1, 1, 1])
    assert np.allclose(PwmMap().to_pwm([np.nan]), [1500])
    with pytest.raises(ValueError):
        m.to_effort([1500, 1500, 1500])
