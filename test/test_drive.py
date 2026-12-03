"""Manual driving: the drive screen's state machine with scripted key sequences, end to end on the loopback plant
(keys -> efforts -> vehicle -> log -> fit -> correction), exactly the code path of the curses screen."""
from pathlib import Path

import numpy as np
import pytest

from hydroid import loopback as L
from hydroid.describe import spec as S
from hydroid.drive.session import Session
from hydroid.drive.state import DriveState
from hydroid.est import dataset as D, fit as F
from hydroid.export import derive as X
from hydroid.io import LoopbackVehicle
from hydroid.plans import plans as PL

DESC = Path(__file__).resolve().parents[1] / 'descriptions'


def test_level_keys_space_focus_and_unactuated_axis():
    st = DriveState(['surge', 'yaw'], 2, ('left', 'right'))
    for _ in range(3):
        st.key('w')
    assert st.command()[1][0] == pytest.approx(0.3)
    st.key('q')
    assert st.command()[1][5] == pytest.approx(-0.1)
    st.key('d')                                   # sway: a diff-thrust boat cannot
    assert 'cannot push' in st.message and st.command()[1][1] == 0
    st.key(' ')
    assert not np.any(st.command()[1])
    st.key('w')
    st.key('focus-out')
    assert not np.any(st.command()[1]) and 'focus' in st.message
    st.key('1')
    assert st.mode == 'body' and 'no per-thruster output' in st.message


def test_hold_input_drives_only_while_held():
    st = DriveState(['surge', 'sway', 'yaw'], 4, hold=True)
    st.key('w')
    assert st.command()[1][0] > 0
    st.key('w', 'release')
    assert st.command()[1][0] == 0


def test_thruster_mode_and_guided_macro_abort():
    sp = S.load(DESC / 'omni_boat')
    st = DriveState(sp.axes(), sp.n, tuple(t.name for t in sp.thrusters), can_thrusters=True)
    st.key('2')
    st.key('w')
    space, a = st.command()
    assert space == 'thrusters' and a[1] == pytest.approx(0.1) and a.sum() == pytest.approx(0.1)
    st.key('0')
    st.guided = PL.quick(sp, fit_check=False)[1:3]
    st.key('g', now=0.0)
    space, e = st.command(now=1.0)
    assert space == 'body' and np.any(e)
    st.key('x', now=1.5)                          # any key stops a running manoeuvre
    assert st.macro is None and not np.any(st.command(now=1.6)[1])


def _drive_script(sess, script):
    """script: list of (keys, seconds to hold after pressing them)."""
    for keys, secs in script:
        for k in keys:
            sess.state.key(k, now=sess.veh.now())
        for _ in range(int(secs / 0.05)):
            sess.tick()


@pytest.mark.parametrize('actuator', ['body', 'thrusters'])
def test_manual_session_on_omni_boat_fixes_its_drift(actuator):
    sp = S.load(DESC / 'omni_boat')
    asym = np.ones(sp.n)
    asym[2] = 0.85
    tr = L.truth(sp, seed=8, cg=[0, -0.03, 0], asym=asym, bias=[0, 0, 0.25])
    pl = L.Plant(sp, tr, current=(0.02, 0.01), seed=8)
    sess = Session(LoopbackVehicle(pl), sp)
    script = [(' ', 15)]
    for up, down in (('w', 's'), ('d', 'a'), ('e', 'q')):
        for n in (4, 7):
            script += [(up * n, 8), (' ', 6), (down * n, 8), (' ', 6)]
    _drive_script(sess, script)
    sess.stop()
    assert sess.cov.total() > 0.5
    log = sess.log()
    ds = D.build(log)
    f = F.fit(ds, sp, actuator=actuator)
    d = X.derive(f, ds)
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'research'))
    from hydroid_research.matrix.cell import leakage
    raw = leakage(sp, tr)
    fixed = leakage(sp, tr, (d['decoupling'], d['decoupling_negative'], d['trim_effort']))
    assert fixed[0] < max(0.6 * raw[0], 0.02) and fixed[1] < max(0.5 * raw[1], 0.005)


def test_guided_session_runs_the_quick_plan_by_itself():
    sp = S.load(DESC / 'diff_boat')
    tr = L.truth(sp, seed=9, cg=[0, 0.02, 0], bias=[0, 0, 0.2])
    pl = L.Plant(sp, tr, seed=9)
    st = DriveState(sp.axes(), sp.n, guided=PL.quick(sp))
    sess = Session(LoopbackVehicle(pl), sp, st)
    while st.guided or st.macro:
        if st.macro is None:
            st.key('g', now=sess.veh.now())
        sess.tick()
    f = F.fit(D.build(sess.log()), sp, actuator='body')
    assert abs(f.sol['b2'] - 0.2) < 0.15
