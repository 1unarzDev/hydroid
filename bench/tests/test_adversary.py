"""Unit tests for the adversary's injections and scorers (bench/adversary.py): no simulation, no fitting."""
from types import SimpleNamespace as NS

import numpy as np

from bench import adversary as A
from hydroid.log import Log, Stream


def _log():
    t = np.arange(0.0, 10.0, 0.1)
    return Log({}, {'odom': Stream(t, {'pos': np.zeros((len(t), 3)), 't_rx': t + 0.05}),
                    'thrusters': Stream(t, {'a': np.zeros((len(t), 2)), 't_rx': t + 0.01})})


def test_drop_windows_removes_only_the_window():
    log = A.drop_windows('odom', [(2.0, 3.0), (5.0, 5.5)])(_log())
    t = log['odom'].t
    assert not np.any((t >= 2.0) & (t < 3.0)) and not np.any((t >= 5.0) & (t < 5.5))
    assert len(t) == 100 - 10 - 5
    assert log['odom']['pos'].shape[0] == len(t)
    assert len(log['thrusters'].t) == 100                       # other streams untouched


def test_shift_stream_moves_stamps_and_receipt():
    log = A.shift_stream(('thrusters', 'body'), 0.5)(_log())    # 'body' absent: ignored
    assert np.allclose(log['thrusters'].t[:3], [0.5, 0.6, 0.7])
    assert np.allclose(log['thrusters']['t_rx'] - log['thrusters'].t, 0.01)
    assert np.allclose(log['odom'].t[:2], [0.0, 0.1])


class _Lab:
    def __init__(self, bad):
        self.bad = bad

    def label_at(self, t):                                       # as hydroid.quality.Labels: label indices
        t = np.asarray(t, float)
        return np.where((t >= self.bad[0]) & (t < self.bad[1]), 3, 0)


def test_quality_vs_truth_dropout_recall_and_false_flags():
    t = np.arange(0.0, 100.0, 0.02)
    tr = {'t': t, 'contact': np.zeros(len(t))}
    fl = NS(dropouts=[(40.0, 50.0, None)])
    q = A.quality_vs_truth(_Lab((40.0, 50.0)), tr, fl, 'dropout')
    assert q['recall'] == 1.0 and q['false_flag'] == 0.0
    q = A.quality_vs_truth(_Lab((70.0, 80.0)), tr, fl, 'dropout')
    assert q['recall'] == 0.0 and 0.1 < q['false_flag'] < 0.13
    assert abs(q['bad_s'] - 10.0) < 0.3


def test_check_vs_truth_counts_detection_and_false_alarms():
    from world.faults import Faults
    veh = NS(n_thr=3, thrusters=[NS(dir=(1.0, 0, 0)), NS(dir=(1.0, 0, 0)), NS(dir=(0, 1.0, 0))])
    fl = Faults(sign={1: -1})
    V = lambda i, v: NS(index=i, verdict=v, gain=1.0, confidence=0.9)   # noqa: E731
    r = A.check_vs_truth(NS(verdicts=[V(0, 'ok'), V(1, 'reversed'), V(2, 'ok')]), fl, veh, None)
    assert r['detected'] is True and r['false_alarms'] == 0
    r = A.check_vs_truth(NS(verdicts=[V(0, 'dead'), V(1, 'inconclusive'), V(2, 'ok')]), fl, veh, None)
    assert r['detected'] is False and r['false_alarms'] == 1 and r['abstained'] == 1


def test_every_scenario_cites_a_source():
    for s in A.scenarios().values():
        assert s.src and all(k in A.SOURCES for k in s.src), s.name
    for name, (_, _, _, srcs) in A.loop_scenarios().items():
        assert srcs and all(k in A.SOURCES for k in srcs), name


def test_glitch_injections():
    log = A.nan_windows('odom', 'pos', [(2.0, 3.0)])(_log())
    p, t = log['odom']['pos'], log['odom'].t
    assert np.all(np.isnan(p[(t >= 2.0) & (t < 3.0)])) and not np.any(np.isnan(p[t < 2.0]))
    log = A.clock_jump('odom', 5.0, -2.0)(_log())
    t = log['odom'].t
    assert np.any(np.diff(t) < 0) and np.allclose(log['odom']['t_rx'] - t, 0.05)
    log = A.pose_jump('odom', 5.0, (1.0, 0.0, 0.0))(_log())
    assert np.allclose(log['odom']['pos'][log['odom'].t >= 5.0, 0], 1.0)
