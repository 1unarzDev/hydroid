import numpy as np

from hydroid.ros import convert as CV


def test_effort_twist_round_trip_and_signs():
    e = np.array([0.5, 0.2, -0.1, 0.0, 0.3, -0.4])
    lin, ang = CV.effort_to_twist(e)
    assert lin == (0.5, -0.2, 0.1) and ang[2] == 0.4           # FRD starboard/yaw-right -> FLU negative
    assert np.allclose(CV.twist_to_effort(lin, ang), e)


def test_odom_flu_to_frd():
    import math
    q = (0.0, 0.0, math.sin(0.25), math.cos(0.25))              # yaw +0.5 rad (CCW, ENU/FLU)
    o = CV.odom_to_frd((1.0, 2.0, -0.5), q, (0.3, 0.1, 0.0), (0.0, 0.0, 0.2))
    assert np.allclose(o['pos'], [1.0, -2.0, 0.5]) and np.isclose(o['rpy'][2], -0.5)
    assert np.allclose(o['lin'], [0.3, -0.1, 0.0]) and np.isclose(o['ang'][2], -0.2)
    # consistency: world velocity from body velocity and heading agrees in both frames
    c, s = math.cos(0.5), math.sin(0.5)
    w_flu = np.array([c * 0.3 - s * 0.1, s * 0.3 + c * 0.1])
    psi = o['rpy'][2]
    w_frd = np.array([math.cos(psi) * o['lin'][0] - math.sin(psi) * o['lin'][1],
                      math.sin(psi) * o['lin'][0] + math.cos(psi) * o['lin'][1]])
    assert np.allclose(w_frd, [w_flu[0], -w_flu[1]])


def test_pwm_readback():
    from hydroid.io.pwm import PwmMap
    m = PwmMap(reversed=(False, False, False, True))
    assert np.allclose(m.readback([1500, 1900, 1100, 1700]), [0, 1, -1, -0.5])
    assert np.allclose(m.readback([0.0, 1.0, -1.0, 0.5], kind='float'), [0, 1, -1, -0.5])   # efforts: same sign
