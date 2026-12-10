"""Closed-loop output error (hydroid.est.cloe) on synthetic closed-loop logs: the product's own loop simulator with a
known card, a PID card on aged odometry and a quadratic-law stack with deadband compensation (the shape of a small
4-thruster X-configured surface craft)."""
import numpy as np
import pytest


def _spec():
    from hydroid.describe.spec import Thruster, VehicleSpec
    thr = []
    for name, x, y, yaw in (('FL', 0.27, -0.34, 0.785), ('FR', 0.27, 0.34, -0.785), ('RR', -0.27, 0.34, -2.356),
                            ('RL', -0.27, -0.34, 2.356)):
        thr.append(Thruster(name, np.array([x, y, 0.2]), np.array([np.cos(yaw), np.sin(yaw), 0.0]), 51.5, 40.2,
                            0.04))
    return VehicleSpec('synthetic_x4', 'surface', 30.0, np.diag([3.0, 2.6, 4.4]), thr, hull_box=(-0.55, 0.55, 0.8))


def _controller(kp=0.7, kd=1.6, ki=0.08):
    from hydroid.est.cloe import ControllerSpec
    g = lambda v: {a: v for a in ('x', 'y', 'yaw')}           # noqa: E731
    return ControllerSpec('pid', 'pid', ('x', 'y', 'yaw'), kp=g(kp), ki=g(ki), kd=g(kd), rate=50.0,
                          conv=dict(x=0.13, y=0.13, yaw=0.055), wrench_scale=(129.7, 129.7, 129.7, 79.0, 79.0, 79.0),
                          effort_limit=0.65, i_limit=1.0, alloc_rows=(0, 1, 5))


def _stack(n=4):
    from hydroid.est.cloe import StackSpec
    return StackSpec('quadratic', True, np.full(n, 1484.0), np.full(n, 1516.0), np.full(n, 1100.0), np.full(n, 1900.0))


def _truth(sp):
    from hydroid.model import six as SX
    c = SX.Card.prior(sp)
    th, L = c.theta.copy(), c.layout
    th[L.sl['logM']] += np.log(1.5)
    th[L.sl['logD2']] += np.log(0.6)
    th[L.sl['Dx']] = [20.0, -5.0, 6.0, 2.0]
    return SX.Card(L, th)


def _log(card, sp, ctrl, stack, T=40.0, seed=0, dt=0.02, age=0.04):
    """Closed-loop session: holds at random goals every 8 s; the controller sees the state ``age`` s late (odometry
    at every tick, received after ``age``)."""
    from hydroid.est.cloe import simulate_loop
    from hydroid.log import Log, Stream
    rng = np.random.default_rng(seed)
    N = int(round(T / dt))
    t = dt * np.arange(N)
    sp_arr = np.zeros((N, 12))
    for k0 in range(0, N, int(8.0 / dt)):
        sp_arr[k0:, 0:2] = rng.uniform(-1.5, 1.5, 2)
        sp_arr[k0:, 5] = rng.uniform(-1.0, 1.0)
    spm = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 1.0])
    out = simulate_loop(card, sp, ctrl, stack, sp_arr, spm, dt, np.zeros(6), age=age)
    nh = int(round(age / dt))                     # the loop starts from rest: the controller's first views are x0
    eta = np.vstack([np.repeat(out['eta'][:1], nh, 0), out['eta'][:N]])
    nu = np.vstack([np.zeros((nh, 3)), out['nu'][:N]])
    to = dt * np.arange(-nh, N)
    z = np.zeros(N + nh)
    nan = np.full(N, np.nan)
    odom = Stream(to, dict(pos=np.column_stack([eta[:, 0], eta[:, 1], z]), rpy=np.column_stack([z, z, eta[:, 2]]),
                          lin=np.column_stack([nu[:, 0], nu[:, 1], z]), ang=np.column_stack([z, z, nu[:, 2]]),
                          t_rx=to + age - 1e-9))
    setp = Stream(t, dict(pos=np.column_stack([sp_arr[:, 0], sp_arr[:, 1], nan]),
                          rpy=np.column_stack([nan, nan, sp_arr[:, 5]]), lin=np.zeros((N, 3)), ang=np.zeros((N, 3))))
    return Log({}, {'odom': odom, 'setpoint': setp, 'body': Stream(t, dict(e=out['e'])),
                    'thrusters': Stream(t, dict(a=out['a']))})


def test_allocation_realises_the_request():
    """Unsaturated efforts: the stack's per-thruster commands, decoded through its own law, give back the requested
    wrench on the allocated rows (jax and numpy agree)."""
    from hydroid.est import cloe
    sp = _spec()
    C, S = _controller(), _stack()
    al = cloe.make_alloc(sp, C, S)
    A = sp.allocation()
    kf = np.array([t.kf for t in sp.thrusters])
    kr = np.array([t.kr for t in sp.thrusters])
    rng = np.random.default_rng(1)
    for _ in range(20):
        e = np.zeros(6)
        e[[0, 1, 5]] = rng.uniform(-0.2, 0.2, 3)
        a = cloe.allocate(np, al, e)
        x = np.where(a > 0, (a - 0.04) / 0.96, np.where(a < 0, (a + 0.04) / 0.96, 0.0))   # undo the deadband map
        T = np.where(x >= 0, kf, kr) * x * np.abs(x)
        assert np.allclose((A @ T)[[0, 1, 5]], (e * np.asarray(C.wrench_scale))[[0, 1, 5]], atol=1e-6)
    pytest.importorskip('jax')
    import jax.numpy as jnp
    e = np.array([0.1, -0.05, 0.0, 0.0, 0.0, 0.08])
    assert np.allclose(np.asarray(cloe.allocate(jnp, al, jnp.asarray(e))), cloe.allocate(np, al, e), atol=1e-12)


def test_replica_check_exact_and_catches_a_gain_error():
    from dataclasses import replace
    from hydroid.est import cloe
    sp = _spec()
    C, S = _controller(), _stack()
    log = _log(_truth(sp), sp, C, S, T=24.0)
    ok = cloe.replica_check(log, sp, C, S)
    assert ok.verdict == 'ok', ok.summary()
    assert max(v['nrmse'] for v in ok.axes.values()) < 1e-6
    assert abs(ok.age_s - 0.04) < 1e-6
    bad = cloe.replica_check(log, sp, replace(C, kp={a: 1.3 * v for a, v in C.kp.items()}), S)
    assert bad.verdict == 'wrong', bad.summary()
    assert all(v['slope'] < 0.9 for v in bad.axes.values())


def test_truth_card_reproduces_the_closed_loop_and_fit_moves_toward_it():
    """The window machinery is exact (truth card: zero closed-loop error on noise-free odometry); CLOE from the
    prior lowers the held-out closed-loop error and moves the masses toward the truth."""
    pytest.importorskip('jax')
    from hydroid.est import cloe
    from hydroid.model import six as SX
    sp = _spec()
    C, S = _controller(), _stack()
    truth = _truth(sp)
    log = _log(truth, sp, C, S, T=40.0, seed=0)
    held = _log(truth, sp, C, S, T=40.0, seed=1)
    e_true = cloe.closed_loop_errors(truth, held, sp, C, S, horizons=(2.0, 4.0), stride=4.0)
    assert e_true['cl_pos_4s'] < 1e-6 and e_true['cl_cmd_rms'] < 1e-6, e_true
    prior = SX.Card.prior(sp)
    e0 = cloe.closed_loop_errors(prior, held, sp, C, S, horizons=(2.0, 4.0), stride=4.0)
    f = cloe.fit(log, sp, C, S, warm=prior, h=4.0, stride=2.0, maxiter=40)
    assert f.status == 'fitted' and np.all(np.isfinite(f.card.theta))
    e1 = cloe.closed_loop_errors(f.card, held, sp, C, S, horizons=(2.0, 4.0), stride=4.0)
    assert e1['cl_pos_4s'] < 0.6 * e0['cl_pos_4s'], (e0, e1)
    L = prior.layout
    # scale symmetry: compare accelerations per thrust, M / kf, not the masses themselves
    r = lambda c: c.theta[L.sl['logM']] - np.mean(c.theta[L.sl['logkf']])     # noqa: E731
    assert np.mean(np.abs(r(f.card) - r(truth))) < np.mean(np.abs(r(prior) - r(truth)))


def test_refuses_a_wrong_replica_unless_forced():
    pytest.importorskip('jax')
    from dataclasses import replace
    from hydroid.est import cloe
    sp = _spec()
    C, S = _controller(), _stack()
    log = _log(_truth(sp), sp, C, S, T=20.0)
    bad = replace(C, kp={a: 1.3 * v for a, v in C.kp.items()})
    f = cloe.fit(log, sp, bad, S, h=4.0, stride=4.0, maxiter=2)
    assert f.status == 'refused' and f.check.verdict == 'wrong'
    g = cloe.fit(log, sp, bad, S, h=4.0, stride=4.0, maxiter=2, force=True)
    assert g.status == 'flagged'
