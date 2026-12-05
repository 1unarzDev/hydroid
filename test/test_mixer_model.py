"""Mixer identification from the per-thruster readback (export.derive.mixer_model), with a person's stick crosstalk.

A person holding one axis also pushes the others a little, in a fixed ratio (the same hand, the same stick). Within a
hold the off-axis efforts are then proportional to the main one. The identified mixer must still be the vehicle's own
per-axis mixing, not the main column smeared into the crosstalk columns: a smeared mixer makes the derived
decoupling "correct" a coupling that does not exist (the dev-3 manual-plan regression).
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hydroid.describe import spec as S
from hydroid.export import derive as X
from hydroid.model.actuators import Mixer

DESC = Path(__file__).resolve().parents[1] / 'descriptions'
DT = 0.05


def operator_log(mixer, axes, rng, xtalk, levels=(0.3, 0.5, 0.7), hold=6.0):
    """Holds per axis and sign with a fixed crosstalk vector proportional to the main command (operator.py's model)."""
    body, thr = [], []
    for k in axes:
        for lvl in levels:
            for sgn in (1, -1):
                cmd = np.zeros(6)
                cmd[k] = sgn * lvl
                n = int(hold / DT)
                wob = 1 + 0.03 * np.sin(np.linspace(0, 2 * np.pi, n) + rng.uniform(0, 6))
                for w in wob:
                    e = cmd * w
                    e = e + xtalk * abs(e[k]) * (np.arange(6) != k) * np.isin(np.arange(6), axes)
                    body.append(e)
                    thr.append(mixer(e))
                for _ in range(int(3.0 / DT)):
                    body.append(np.zeros(6))
                    thr.append(mixer(np.zeros(6)))
    return SimpleNamespace(body=np.array(body), thr=np.array(thr), dt=DT)


@pytest.mark.parametrize('space', ['effort', 'thrust'])
@pytest.mark.parametrize('vehicle', ['omni_boat', 'bluerov2_heavy'])
def test_mixer_identified_despite_crosstalk(vehicle, space):
    sp = S.load(DESC / vehicle)
    nom = sp.actuators()
    axes = (0, 1, 5)
    mix = Mixer(nom.A, (nom.kf + nom.kr) / 2, axes=axes, space=space)
    rng = np.random.default_rng(0)
    xtalk = np.array([0.12, -0.09, 0.0, 0.0, 0.0, 0.11])
    ds = operator_log(mix, axes, rng, xtalk)
    mm = X.mixer_model(None, ds)
    assert mm is not None and mm['space'] == space
    # the vehicle's own single-axis mixing, column by column (thruster commands for a unit effort on axis k)
    for k in axes:
        for sgn, M in ((1, mm['Mp']), (-1, mm['Mn'])):
            e = np.zeros(6)
            e[k] = 0.5 * sgn
            want = mix(e)
            got = M @ e if space == 'effort' else np.sign(M @ e) * np.sqrt(np.abs(M @ e))
            assert np.allclose(got, want, atol=0.02 * np.abs(want).max()), (k, sgn, got, want)


def test_decoupling_from_crosstalk_data_is_near_identity_for_a_clean_vehicle():
    """A vehicle with nothing to correct (true thrusters = nominal): the derived decoupling must stay near identity."""
    sp = S.load(DESC / 'omni_boat')
    nom = sp.actuators()
    mix = Mixer(nom.A, (nom.kf + nom.kr) / 2, axes=(0, 1, 5), space='effort')
    ds = operator_log(mix, (0, 1, 5), np.random.default_rng(1), np.array([0.1, 0.12, 0, 0, 0, -0.08]))
    mm = X.mixer_model(None, ds)
    ph = SimpleNamespace(thr=nom)
    C, Cn = X.decoupling_numeric(ph, mm, ['surge', 'sway', 'yaw'])
    off = np.abs((C - np.eye(6))[np.ix_([0, 1, 5], [0, 1, 5])]).max()
    offn = np.abs((Cn - np.eye(6))[np.ix_([0, 1, 5], [0, 1, 5])]).max()
    assert max(off, offn) < 0.02, (C[np.ix_([0, 1, 5], [0, 1, 5])], Cn[np.ix_([0, 1, 5], [0, 1, 5])])


def test_a_wandering_command_is_not_held():
    """A closed-loop command that wanders and comes back within the settle window is not a held command, though it
    ends where it was 0.5 s before (on dev-4 noisy cells such samples from the return to start dominated the mixer
    fit's residual and flipped its family in the gate's bootstrap)."""
    e = np.zeros((40, 6))
    e[:, 5] = 0.25
    e[25:29, 5] = 0.15                          # a dip and back, inside the last 0.5 s of sample 32
    h = X.held(e, DT)
    assert h[20] and not h[32] and h[39]
