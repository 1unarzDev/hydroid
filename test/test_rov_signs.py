"""The BlueROV2 Heavy description's thruster signs follow ArduSub's own mixer (VECTORED_6DOF factors, ArduPilot
master libraries/AP_Motors/AP_Motors6DOF.cpp, checked 2026-12-04): a positive motor output pushes each FRD axis the
way its factor says (throttle is up-positive in ArduSub, so heave is the opposite sign). Prop handedness on a real
vehicle (MOT_n_DIRECTION) still needs a motor test."""
from pathlib import Path

import numpy as np

from hydroid.describe import spec as S

# roll, pitch, yaw, throttle, forward, lateral (motor 1..8)
FACTORS = [(0, 0, 1, 0, -1, 1), (0, 0, -1, 0, -1, -1), (0, 0, -1, 0, 1, 1), (0, 0, 1, 0, 1, -1),
           (1, -1, 0, -1, 0, 0), (-1, -1, 0, -1, 0, 0), (1, 1, 0, -1, 0, 0), (-1, 1, 0, -1, 0, 0)]


def test_signs_match_ardusub_vectored_6dof():
    sp = S.load(Path(__file__).resolve().parents[1] / 'descriptions' / 'bluerov2_heavy')
    A = sp.allocation()
    for j, (ro, pi, ya, th, fw, la) in enumerate(FACTORS):
        want = {0: fw, 1: la, 5: ya, 2: -th, 3: ro, 4: pi}
        for k, s in want.items():
            if s:
                assert np.sign(A[k, j]) == np.sign(s), (sp.thrusters[j].name, k)
