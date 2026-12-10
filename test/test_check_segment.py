"""hydroid.check segment health: a derate present in part of a session is found in those windows only; pulses that
never reached the ESCs are found as an interval."""
import numpy as np

import check_synth as CS
from hydroid import check


def test_derate_in_second_half_only():
    sp = CS.boat_spec()
    t, a = CS.mixed(sp, T=160.0, seed=2)
    g = lambda tt: np.array([0.55 if tt > 80.0 else 1.0, 1.0, 1.0, 1.0])     # noqa: E731
    log, _ = CS.simulate(sp, t, a, gain_t=g, delay=0.3, seed=2)
    res = check.thrusters(log, sp)
    hl = check.health(log, sp, res=res, win_s=30.0, step_s=15.0)
    first = [w for w in hl.windows if w.t1 <= 80.0]
    second = [w for w in hl.windows if w.t0 >= 82.0]
    assert first and second
    assert all(w.verdict[0] == 'ok' for w in first), hl.words()
    assert all(w.verdict[0] == 'derated' for w in second), hl.words()
    assert np.median([w.gain[0] for w in second]) / np.median([w.gain[0] for w in first]) < 0.7
    assert all(v != 'derated' for w in hl.windows for v in w.verdict[1:]), hl.words()


def test_dropout_interval_is_found():
    sp = CS.boat_spec()
    t, a = CS.mixed(sp, T=90.0, seed=3)
    log, _ = CS.simulate(sp, t, a, drop=[(60.0, 66.0)], delay=0.3, seed=3)
    hl = check.health(log, sp)
    assert len(hl.dropouts) >= 1, hl.words()
    d = hl.dropouts[0]
    assert d.t0 < 66.5 and d.t1 > 59.5
    assert all(57.0 <= x.t0 and x.t1 <= 70.0 for x in hl.dropouts), hl.words()


def test_healthy_session_has_no_flags():
    sp = CS.boat_spec()
    t, a = CS.mixed(sp, T=90.0, seed=4)
    log, _ = CS.simulate(sp, t, a, delay=0.3, seed=4)
    hl = check.health(log, sp)
    assert not hl.flagged() and not hl.dropouts, hl.words()
