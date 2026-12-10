"""Closed-loop sessions (world.online): the live sensing/EKF path agrees with the post-hoc one, the controller only
ever sees the team's estimate, and the controller card / allocator / PWM map do what a team's stack does."""
import numpy as np
import pytest

from world import describe as D
from world import logs as L
from world import online as O
from world import pool as PL
from world import scenarios as S
from world.faults import Faults
from world.odometry import run_ekf
from world.sensors import Channel

BOAT_START = (2.5, 2.5, -0.17)


def _boat_session(T=20.0, seed=3, faults=None):
    prog = O.hold(dict(pos=(2.0, 1.0, 0.0), rpy=(0.0, 0.0, 0.8)), ('x', 'y', 'yaw'), T, 'dock')
    return O.SessionSpec('owner_cat', PL.preset('backyard'), L.owner_boat(), prog, seed=seed, start_pos=BOAT_START,
                         start_rpy=(0.0, 0.0, 0.3), card=S.boat_dock_card(1), faults=faults, odom_offset=BOAT_START)


@pytest.fixture(scope='module')
def boat():
    return O.simulate(_boat_session())


# ----------------------------------------------------------------------------- live vs post-hoc
def test_online_ekf_is_the_stacks_ekf_on_the_live_samples(boat):
    """Fed the samples the stack received live, the post-hoc estimator reproduces the live estimate exactly."""
    log, H = boat
    suite = L.owner_boat()
    res = run_ekf(H['live_internal'], suite.ekf, L._rng(3, 'odom'))
    live = H['live_ekf']
    n = min(len(res['t']), len(live['t']))
    assert n > 0.9 * len(live['t']) and n > 400
    assert np.allclose(res['t'][:n], live['t'][:n])
    assert np.allclose(res['pos'][:n], live['pos'][:n], atol=1e-9)
    assert np.allclose(res['rpy'][:n], live['rpy'][:n], atol=1e-9)


def test_online_and_offline_sensing_agree_statistically(boat):
    """Same clocks, same error models: identical schedules, matching noise levels and estimator accuracy."""
    log, H = boat
    off = L.make_log(H['truth'], None, L.owner_boat(), 3)
    for name in ('imu',):
        a, b = log[name], off[name]
        assert np.array_equal(a.t, b.t) and np.array_equal(a['t_rx'], b['t_rx'])
        for f in ('gyro', 'acc'):
            na = np.std(np.diff(a[f], axis=0), axis=0)
            nb = np.std(np.diff(b[f], axis=0), axis=0)
            assert np.all(np.abs(na / nb - 1) < 0.3), (f, na, nb)
            # offsets are per-session draws of the same distributions: same order of magnitude
            assert np.all(np.abs(np.mean(a[f] - b[f], axis=0)) < 0.2), f
    # estimator error vs truth (position after removing the launch offset, heading)
    tr = H['truth']

    def err(lg):
        od = lg['odom']
        k = od.t > 3.0
        px = np.interp(od.t[k], tr['t'], tr['pos'][:, 0]) - BOAT_START[0]
        py = np.interp(od.t[k], tr['t'], tr['pos'][:, 1]) - BOAT_START[1]
        ey = np.angle(np.exp(1j * (od['rpy'][k, 2] - np.interp(od.t[k], tr['t'], np.unwrap(tr['rpy'][:, 2])))))
        return np.sqrt(np.mean((od['pos'][k, 0] - px) ** 2 + (od['pos'][k, 1] - py) ** 2)), np.sqrt(np.mean(ey ** 2))
    (pa, ya), (pb, yb) = err(log), err(off)
    assert pa < 3 * pb + 0.1 and pb < 3 * pa + 0.1, (pa, pb)
    assert ya < 3 * yb + 0.05 and yb < 3 * ya + 0.05, (ya, yb)
    # odometry topic: same rate and age
    ra, rb = len(log['odom'].t), len(off['odom'].t)
    assert abs(ra / rb - 1) < 0.05
    aa = np.median(log['odom']['t_rx'] - log['odom'].t)
    ab = np.median(off['odom']['t_rx'] - off['odom'].t)
    assert abs(aa - ab) < 0.01


def test_stream_channel_matches_batch_statistics():
    ch = Channel(sigma=0.01, bias_sd=0.05, rw=0.002, gm_sd=0.02, gm_tau=2.0)
    t = np.arange(0.0, 400.0, 0.01)
    x = np.zeros(len(t))
    b_bias, s_bias, b_hf, s_hf, b_end, s_end = [], [], [], [], [], []
    for seed in range(40):
        yb = ch.apply(x, t, np.random.default_rng(seed))
        sc = O.StreamChannel.wrap(ch, np.random.default_rng(1000 + seed))
        ys = np.concatenate([sc.apply(x[i:i + 2], t[i:i + 2], None) for i in range(0, len(t), 2)])
        for y, bias, hf, end in ((yb, b_bias, b_hf, b_end), (ys, s_bias, s_hf, s_end)):
            bias.append(y[:100].mean())
            hf.append(np.std(np.diff(y)))
            end.append(y[-100:].mean() - y[:100].mean())
    assert abs(np.std(s_bias) / np.std(b_bias) - 1) < 0.45            # turn-on bias spread
    assert abs(np.mean(s_hf) / np.mean(b_hf) - 1) < 0.03              # white + GM increments
    assert abs(np.std(s_end) / np.std(b_end) - 1) < 0.45              # random walk + GM wander over 400 s


# ----------------------------------------------------------------------------- the controller sees the estimate only
def test_controller_reads_only_the_logged_odometry(monkeypatch):
    seen = []
    orig = O.Controller.effort

    def spy(self, sp, od, axes, dt):
        if od is not None:
            seen.append((od['t'], np.array(od['pos'])))
        return orig(self, sp, od, axes, dt)
    monkeypatch.setattr(O.Controller, 'effort', spy)
    log, H = O.simulate(_boat_session(T=8.0))
    od = log['odom']
    assert len(seen) > 200
    for t, p in seen[::25]:
        i = np.searchsorted(od.t, t)
        assert od.t[i] == t and np.array_equal(od['pos'][i], p)      # an odometry message, never truth
    tr = H['truth']
    t, p = seen[-1]
    assert np.linalg.norm(p[:2] + BOAT_START[:2] - np.interp(t, tr['t'], tr['pos'][:, 0])) > 1e-4


def test_closed_loop_converges_in_the_estimate_and_logs_the_setpoint(boat):
    log, H = boat
    sp, od = log['setpoint'], log['odom']
    assert np.all(np.isnan(sp['pos'][:, 2])) and np.all(np.isfinite(sp['pos'][:, :2]))
    assert np.all(np.isnan(sp['rpy'][:, :2])) and np.all(np.isfinite(sp['rpy'][:, 2]))
    assert 45 < len(sp.t) / (sp.t[-1] - sp.t[0]) < 55                 # logged like the CMD stream (50 Hz)
    k = od.t > 15.0
    e = od['pos'][k, :2] - np.array([2.0, 1.0])
    # 0.18 m with the bag-matched odometry (velocity ~0.2 s late; the ASSUMED team PID oscillates more), 0.04 m with
    # the earlier accelerometer-driven EKF (owner_boat(odom_matched=False))
    assert np.sqrt(np.mean(np.sum(e ** 2, axis=1))) < 0.25
    assert np.sqrt(np.mean(np.angle(np.exp(1j * (od["rpy"][k, 2] - 0.8))) ** 2)) < 0.1     # slow integral (ki 0.08)


# ----------------------------------------------------------------------------- stack pieces
def test_description_is_rough_and_fault_free():
    spec = D.describe('owner_cat')
    assert spec.mass == 30.0 and spec.hull == 'surface'
    assert np.allclose([t.kf for t in spec.thrusters], 5.25 * 9.80665, atol=0.1)    # datasheet 16 V, not installed
    assert all(t.deadband == 0.04 for t in spec.thrusters)
    rov = D.describe('bluerov2_heavy')
    assert rov.mass == 14.0 and np.allclose(np.diag(rov.inertia), [0.26, 0.23, 0.37])
    assert np.allclose(rov.inertia, np.diag(np.diag(rov.inertia)))                  # products dropped
    torp = D.describe('remus_torpedo')
    assert torp.slender and len(torp.surfaces) == 2


def test_pwm_map_deadband_compensation_and_roundtrip():
    pm = D.nominal_pwm_map('owner_cat')
    assert pm.deadband_comp
    assert list(pm.pwm(np.array([0.0, 1e-3, -1e-3, 1.0]))) == [1500, 1516, 1484, 1900]
    a = np.array([0.3, -0.5, 0.9, -1.0])
    assert np.allclose(pm.a(pm.pwm(a)), a, atol=3e-3)
    rov = D.nominal_pwm_map('bluerov2_heavy')
    assert not rov.deadband_comp and list(rov.pwm(np.full(8, 0.05)))[:1] == [1520]
    torp = D.nominal_pwm_map('remus_torpedo')
    assert torp.n == 3 and abs(torp.a(torp.pwm(np.array([0.2, 0.1, -0.1])))[1] - 0.1) < 1e-3


def test_allocator_reproduces_the_wrench_and_reduces_the_peak():
    spec = D.describe('owner_cat')
    card = S.boat_dock_card(1)
    al = O.Allocator(spec, D.nominal_pwm_map('owner_cat'), card)
    w = np.array([20.0, -10.0, 0.0, 0.0, 0.0, 5.0])
    T = al.thrusts(w)
    assert np.allclose((spec.allocation() @ T)[[0, 1, 5]], w[[0, 1, 5]], atol=1e-9)
    T0 = al.Ap @ w[[0, 1, 5]]
    assert al._util(T).max() <= al._util(T0).max() + 1e-12
    big = al.thrusts(np.array([400.0, 0, 0, 0, 0, 0]))
    assert abs(al._util(big).max() - 1.0) < 1e-9                      # common-peak reduction


def test_dropout_fault_is_in_truth_not_in_the_log():
    ss = _boat_session(T=6.0, faults=Faults(dropouts=[(2.0, 3.0, None)]))
    log, H = O.simulate(ss)
    tr = H['truth']
    k = (tr['t'] > 2.3) & (tr['t'] < 2.9)
    assert np.all(tr['pwm_esc'][k] == 1500.0)                         # the ESCs saw no pulse
    th = log['thrusters']
    kk = (th.t > 2.3) & (th.t < 2.9)
    assert np.any(np.abs(th['a'][kk]) > 0.03)                         # the stack logged what it sent
