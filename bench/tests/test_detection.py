"""The detection benchmark's scorer on constructed fault sets (no simulation): truth labels per command channel,
don't-care bands, precision/recall arithmetic, dropout matching, and the MOTORDETECT factor table."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from bench import detection as BD  # noqa: E402
from bench.baselines import motordetect as MD  # noqa: E402
from world import describe as WD, faults as WF, vehicles as WV  # noqa: E402


def _veh():
    return WV.load('owner_cat')


def test_labels_follow_the_channel_not_the_physical_thruster():
    veh = _veh()
    # channel 0 drives physical 3 and vice versa; physical 3 is reversed -> channel 0 is permuted + reversed
    f = WF.Faults(perm=(3, 1, 2, 0), sign={3: -1})
    lab = BD.channel_labels(f, veh)
    assert lab[0][0] == {'permuted', 'reversed'}
    assert lab[3][0] == {'permuted'}
    assert lab[1][0] == lab[2][0] == set()


def test_derate_and_misorientation_bands():
    veh = _veh()
    f = WF.Faults(derate={0: 0.7, 1: 0.9, 2: 0.97}, rot={3: (0.0, 0.0, np.radians(10))})
    lab = BD.channel_labels(f, veh)
    assert 'derated' in lab[0][0]
    assert 'derated' in lab[1][1] and 'derated' not in lab[1][0]           # 0.85-0.95: don't care
    assert lab[2] == (set(), set())
    assert 'misoriented' in lab[3][0]
    f = WF.Faults(rot={3: (0.0, 0.0, np.radians(4))})
    assert 'misoriented' in BD.channel_labels(f, veh)[3][1]
    f = WF.Faults(rot={3: tuple(np.radians(10) * np.asarray(veh.thrusters[3].dir))})   # about its own axis
    assert BD.channel_labels(f, veh)[3] == (set(), set())


def test_dead_overrides_other_labels():
    veh = _veh()
    f = WF.Faults(dead=frozenset({2}), sign={2: -1})
    lab, dc = BD.channel_labels(f, veh)[2]
    assert 'dead' in lab and 'reversed' in dc


def test_score_channels_counts():
    labels = [({'reversed'}, set()), (set(), set()), ({'derated'}, set()), (set(), {'derated'})]
    sc = BD.score_channels(['reversed', 'misoriented', 'ok', 'derated'], labels)
    assert sc['reversed'] == [1, 0, 0]
    assert sc['misoriented'] == [0, 1, 0]
    assert sc['derated'] == [0, 0, 1]                    # the don't-care verdict on channel 3 counts neither way
    assert sc['any'] == [1, 1, 1]
    p, r = BD.pr(*sc['any'])
    assert p == 0.5 and r == 0.5


def test_score_dropouts_overlap():
    truth = [(10.0, 15.0), (40.0, 42.0)]
    assert BD.score_dropouts([(12.0, 14.0), (70.0, 72.0)], truth) == (1, 1, 1)
    assert BD.score_dropouts([], truth) == (0, 0, 2)


def test_dropout_truth_needs_commanded_thrust():
    t = np.arange(0, 20, BD.DT)
    a = np.zeros((len(t), 4))
    a[(t > 5) & (t < 8), 0] = 0.5
    f = WF.Faults(dropouts=[(4.0, 9.0, None), (12.0, 18.0, None)])
    assert BD.dropout_truth(f, t, a) == [(4.0, 9.0)]


def test_motordetect_factors_match_bluerov2_heavy_frame():
    spec = WD.describe(WV.load('bluerov2_heavy'))
    F = MD.factors(spec)
    assert (F[:4, :2] == 0).all() and (np.abs(F[:4, 2]) == 1).all()        # vectored horizontals: yaw only
    assert (F[4:, 2] == 0).all() and (np.abs(F[4:, 0]) == 1).all()          # verticals: roll (and pitch)


def test_summarize_false_alarm_runs():
    rows = [dict(vehicle='v', seed=0, healthy=1, source='pulses', suite='s', verdicts='["ok", "derated"]',
                 pool_s=10.0, **{f'{t}_{k}': 0 for t in BD.TYPES + ('any',) for k in ('tp', 'fp', 'fn')})]
    S = BD.summarize(rows)
    assert S['pulses/imu']['fa_runs'] == 1 and S['pulses/imu']['healthy_runs'] == 1
