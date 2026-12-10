"""bench/m1.py scorers, tuning rule, model conversions and the baselines' estimators on synthetic inputs (no world
sessions run here; the world-in-the-loop path is exercised by ``python -m bench.m1``)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from bench import m1 as M1  # noqa: E402
from bench import m1_model as MM  # noqa: E402
from hydroid.model import planar as PL  # noqa: E402
from hydroid.model import six as SX  # noqa: E402
from hydroid.model.physical import nominal  # noqa: E402


@pytest.fixture(scope='module')
def boat():
    sc = M1.cat_dock(0)
    return sc, M1.public_info(sc)


@pytest.fixture(scope='module')
def rov():
    sc = M1.rov_fig8_fast(0)
    return sc, M1.public_info(sc)


# ------------------------------------------------------------------------------------------- tuning rule
def test_pid_gains_place_the_poles():
    m, d, k, w = 30.0, 12.0, 4.0, 1.1
    kp, ki, kd = M1.pid_gains(m, d, k, w)
    got = np.sort_complex(np.roots([m, d + kd, k + kp, ki]))
    z, a = M1.ZETA, M1.ALPHA
    want = np.sort_complex(np.roots(np.polymul([1, 2 * z * w, w * w], [1, a * w])))
    assert np.allclose(got, want, atol=1e-9)


def test_pid_gains_never_negative_derivative():
    kp, ki, kd = M1.pid_gains(1.0, 1e3, 0.0, 0.5)
    assert kd == 0.0 and kp > 0 and ki > 0


def test_lqr_gain_reduces_to_the_team_formula_without_damping():
    M, wn, c = 21.0, 2.0, M1.LQR_C
    K = M1.lqr_gain(M, 0.0, wn)
    assert np.allclose(K, [M * wn * wn, np.sqrt(2 * M * M * wn * wn + c * c * M * M * wn * wn)], rtol=1e-6)


def test_actuator_gain_is_one_when_the_model_believes_the_stack(boat, rov):
    from world import online as O
    for sc, pub in (boat, rov):
        spec = pub['spec']
        m = MM.nominal_model(spec)
        m.thr = MM.stack_thrusters(spec, pub['pmap'])
        alloc = O.Allocator(spec, pub['pmap'], sc.card)
        scale = np.asarray(sc.card.wrench_scale, float)
        for a in sc.card.axes[:3]:
            i = O.AXI[a]
            g = M1.actuator_gain(m, alloc, scale, i, spec.n, levels=(0.1, 0.2))
            assert abs(g - 1.0) < 0.06, (sc.name, a, g)       # integer-us PWM rounding only


def test_tune_scales_gains_with_the_model_mass(boat):
    sc, pub = boat
    m1 = MM.nominal_model(pub['spec'])
    m2 = m1.copy()
    m2.M = m1.M * 2.0
    m2.D1, m2.D2 = m1.D1 * 2.0, m1.D2 * 2.0
    m2.thr.kf, m2.thr.kr = m1.thr.kf * 2.0, m1.thr.kr * 2.0      # same force scale symmetry: same plant
    c1, _ = M1.tune(m1, sc, pub)
    c2, _ = M1.tune(m2, sc, pub)
    for a in sc.card.axes:
        assert np.isclose(c1.kp[a], c2.kp[a], rtol=1e-6) and np.isclose(c1.kd[a], c2.kd[a], rtol=1e-6)
    m3 = m1.copy()
    m3.M = m1.M * 2.0                                            # heavier only: larger gains
    c3, _ = M1.tune(m3, sc, pub)
    assert all(c3.kp[a] > c1.kp[a] for a in sc.card.axes)
    assert M1.tune(None, sc, pub)[0] is sc.card


def test_wrench_request_inverts_the_model_thrusters(boat):
    from world import online as O
    sc, pub = boat
    spec = pub['spec']
    m = MM.nominal_model(spec)
    m.thr.kf = m.thr.kf * np.array([0.65, 1.0, 1.0, 1.0])       # a derated thruster the stack does not know of
    alloc = O.Allocator(spec, pub['pmap'], sc.card)
    scale = np.asarray(sc.card.wrench_scale, float)
    tau = np.array([25.0, -10.0, 0.0, 0.0, 0.0, 6.0])
    w = M1.wrench_request(m, alloc, tau, [0, 1, 5], scale, spec.n, iters=30)
    real = m.wrench(M1._a_log(alloc, w / scale, spec.n))
    assert np.allclose(real[[0, 1, 5]], tau[[0, 1, 5]], atol=0.6)


# ---------------------------------------------------------------------------------------------- models
def test_from_card_matches_six_dynamics(rov):
    _, pub = rov
    spec = pub['spec']
    card = SX.Card.prior(spec)
    rng = np.random.default_rng(1)
    card.theta = card.theta + 0.1 * rng.standard_normal(len(card.theta))
    mm = MM.from_card(card, spec)
    L, th = card.layout, card.theta
    for _ in range(5):
        rpy = rng.normal(0, 0.2, 3)
        nu = rng.normal(0, 0.3, 6)
        a = rng.uniform(-0.8, 0.8, spec.n)
        tau6 = np.asarray(SX.thrust(np, L, th, a, mm.thr.deadband), float) @ np.asarray(
            SX.allocation(np, (np.array([t.pos for t in spec.thrusters]), np.array([t.dir for t in spec.thrusters])),
                          th, L), float).T
        want = np.asarray(SX.accel(np, L, th, rpy, nu, tau6, np.zeros(6)), float)
        assert np.allclose(mm.wrench(a), tau6)
        assert np.allclose(mm.accel(rpy, nu, tau6), want, atol=1e-9)


def test_from_physical_matches_planar_accel(boat):
    _, pub = boat
    spec = pub['spec']
    ph = nominal(spec)
    ph.bias = np.array([1.0, -2.0, 0.5])
    ph.extra = {(1, 'r'): -3.0, (2, 'v'): 1.5}
    cur = np.array([0.05, -0.1])
    mm = MM.from_physical(ph, spec, cur)
    rng = np.random.default_rng(2)
    for _ in range(5):
        nu3 = rng.normal(0, 0.4, 3)
        psi = rng.uniform(-3, 3)
        tau3 = rng.normal(0, 20, 3)
        want = PL.accel(ph.M, ph.theta(), nu3, psi, tau3, ph.bias, cur)      # theta() holds damping, extra, C
        nu6 = np.zeros(6)
        nu6[[0, 1, 5]] = nu3
        t6 = np.zeros(6)
        t6[[0, 1, 5]] = tau3
        got = mm.accel(np.array([0.0, 0.0, psi]), nu6, t6)[[0, 1, 5]]
        assert np.allclose(got, want, atol=1e-9)


def test_force_needed_inverts_accel(rov):
    _, pub = rov
    mm = MM.nominal_model(pub['spec'])
    rng = np.random.default_rng(3)
    rpy, nu, tau = rng.normal(0, 0.2, 3), rng.normal(0, 0.3, 6), rng.normal(0, 10, 6)
    nud = mm.accel(rpy, nu, tau)
    assert np.allclose(mm.force_needed(rpy, nu, nud), tau, atol=1e-9)


# ---------------------------------------------------------------------------------------------- scorers
def _track_task(ref, T=20.0, pos_axes=(0, 1)):
    return M1.Task('track', ('x', 'y', 'yaw'), [M1.TaskSeg('h', 2.0, 'hold', sp=dict(pos=np.zeros(3), rpy=(0, 0, 0))),
                                                M1.TaskSeg('tr', T, 'track', ref=ref)],
                   np.array([1.0, 2.0, 0.0]), pos_axes=pos_axes, tol_rms=0.2)


def test_track_metrics_rms_max_contact_energy():
    ref = lambda t: (np.array([0.1 * t, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), np.array([0.1, 0, 0]), np.zeros(3))  # noqa
    task = _track_task(ref)
    t = np.arange(0.0, 22.0, 0.01)
    pos = np.zeros((len(t), 3))
    tt = np.clip(t - 2.0, 0, None)
    pos[:, 0] = 1.0 + 0.1 * tt
    pos[:, 1] = 2.0 + 0.1                 # 0.1 m off the reference everywhere
    pos[t > 21.0, 1] = 2.5                # one bad second: 0.5 m off
    rpy = np.zeros((len(t), 3))
    contact = (np.abs(t - 10.0) < 0.25).astype(float)
    tr = dict(t=t, pos=pos, rpy=rpy, contact=contact, volt=np.full(len(t), 16.0), current=np.full(len(t), -10.0))
    out = M1.task_metrics(task, tr)
    m = (t >= 2.0) & (t < 22.0)
    e = np.where(t[m] > 21.0, 0.5, 0.1)
    assert np.isclose(out['rms_pos'], np.sqrt(np.mean(e ** 2)), rtol=1e-6)
    assert np.isclose(out['max_pos'], 0.5)
    assert np.isclose(out['contact_s'], 0.5, atol=0.02)
    assert np.isclose(out['energy_kJ'], 16 * 10 * 22.0 / 1000, rtol=1e-3)
    assert out['success'] is False        # contact
    tr['contact'] = np.zeros(len(t))
    tr['pos'][t > 21.0, 1] = 2.1
    out = M1.task_metrics(task, tr)
    assert np.isclose(out['rms_pos'], 0.1) and out['success'] is True


def test_dock_capture_time_and_steady_error():
    task = M1.Task('dock', ('x', 'y', 'yaw'),
                   [M1.TaskSeg('g0', 30.0, 'hold', sp=dict(pos=np.array([1.0, 0.0, 0.0]), rpy=(0, 0, 0.5))),
                    M1.TaskSeg('g1', 30.0, 'hold', sp=dict(pos=np.array([1.0, 1.0, 0.0]), rpy=(0, 0, 0.0)))],
                   np.array([2.0, 2.0, 0.0]), settle_s=15.0)
    t = np.arange(0.0, 60.0, 0.05)
    pos = np.zeros((len(t), 3))
    yaw = np.zeros(len(t))
    a = t < 30
    s = np.clip(t / 5.0, 0, 1)                         # reaches goal 0 at t = 5 s and stays
    pos[a, 0] = 2.0 + 1.0 * s[a]
    pos[a, 1] = 2.0
    yaw[a] = 0.5 * s[a]
    pos[~a, 0], pos[~a, 1] = 3.0, 3.2                  # goal 1 missed by 0.2 m
    g = M1.dock_metrics(task, t, pos, yaw)
    assert np.isclose(g[0]['t_capture'], 4.45, atol=0.06)    # enters the 0.12 m / 0.08 rad box just before 5 s
    assert g[0]['rms_pos'] < 1e-9 and g[0]['final'] < 1e-9
    assert np.isnan(g[1]['t_capture']) and np.isclose(g[1]['rms_pos'], 0.2) and np.isclose(g[1]['max_pos'], 0.2)
    tr = dict(t=t, pos=pos, rpy=np.column_stack([0 * t, 0 * t, yaw]), contact=0 * t, volt=0 * t + 16, current=0 * t)
    out = M1.task_metrics(task, tr)
    assert out['captured'] == 1 and out['success'] is False


def test_prediction_error_is_zero_for_the_true_model(boat):
    from hydroid.log import Log, Stream
    _, pub = boat
    mm = MM.nominal_model(pub['spec'])
    mm.delay, mm.lag = 0.1, 0.06
    mm.thr.lag[:] = 0.06
    rng = np.random.default_rng(4)
    dt = 0.02
    t = np.arange(0.0, 40.0, dt)
    A = np.repeat(rng.uniform(-0.6, 0.6, (len(t) // 100 + 1, mm.n_thr)), 100, 0)[:len(t)]
    E, U = mm.simulate(A, dt, np.array([4.0, 4.0, 0.0, 0.0, 0.0, 0.3]), np.zeros(6))
    truth = dict(t=t, pos=E[:, :3], rpy=E[:, 3:], nu=U)
    log = Log({}, {'thrusters': Stream(t, {'a': A, 't_rx': t})})
    hidden = dict(truth=truth, domains={'vehicle': {'offset': 0.0, 'drift': 0.0}})
    out = M1.prediction_error(mm, log, hidden, horizons=(2.0, 5.0), every=4.0)
    assert out['pred_pos_5s'] < 1e-6 and out['pred_yaw_5s'] < 1e-6 and out['pred_blowups_5s'] == 0
    other = mm.copy()
    other.M = mm.M * 1.5
    assert M1.prediction_error(other, log, hidden, horizons=(5.0,), every=4.0)['pred_pos_5s'] > 0.01


# ---------------------------------------------------------------------------------------------- pool side
def test_poolside_truncates_and_charges_the_budget(boat, monkeypatch):
    sc, _ = boat
    calls = []

    def fake(ss):
        T = sum(s.duration for s in ss.program)
        calls.append(T)
        return SimpleNamespace(), {'truth': {'t': np.array([0.0, T])}}
    monkeypatch.setattr(M1.O, 'simulate', fake)
    pool = M1.PoolSide(sc, 0, budget_s=100.0)
    seg = lambda T: M1.O.Segment('s', T, lambda t, ctx: M1.O.Request())  # noqa: E731
    pool.run([seg(60.0)], 'a')
    pool.run([seg(30.0), seg(30.0)], 'b')
    assert calls == [60.0, 40.0] and np.isclose(pool.used, 100.0)
    with pytest.raises(M1.BudgetExceeded):
        pool.run([seg(10.0)], 'c')
    assert 'spec' in pool.public and 'truth' not in pool.public


# ---------------------------------------------------------------------------------------------- baselines
def test_karras_rls_recovers_a_diagonal_model(rov):
    from bench.baselines import karras as K
    _, pub = rov
    k = K.Karras(pub, K.Config(r_tau=0.02), 600.0)
    k.mode_k = k.modes.index('total')
    true = np.array([20.0, 25.0, 30.0, 1.2, -10.0, -120.0, -5.0, -200.0, -30.0, -180.0, -1.0, -2.0, -1.5])
    rng = np.random.default_rng(5)
    for _ in range(3000):
        nu = rng.normal(0, 0.3, 6)
        nu[3:5] = rng.normal(0, 0.05, 2)
        nud = rng.normal(0, 0.5, 6)
        rpy = rng.normal(0, 0.05, 3)
        Y = k._regressor(nu, nud, rpy)
        tau = np.zeros(6)
        tau[k.dof] = Y @ true + rng.normal(0, 0.5, len(k.dof))
        k.rls(nu, nud, rpy, tau)
    assert np.allclose(k.pi, true, rtol=0.05, atol=0.3)
    m = k.model()
    assert np.isclose(m.M[0, 0], 20.0, rtol=0.05) and np.isclose(m.D2[2], 180.0, rtol=0.05)
    assert np.isclose(m.rest[0], 1.5, atol=0.3)                  # W - B = -pi_g


def test_karras_projection_keeps_signs(boat):
    from bench.baselines import karras as K
    _, pub = boat
    k = K.Karras(pub, K.Config(), 600.0)
    k.pi[:] = np.array([-1.0, 2.0, 3.0, 4.0, -5.0, 6.0, 7.0, 8.0, 9.0])
    k._project()
    assert np.all(k.pi[:3] > 0) and np.all(k.pi[3:] <= 0)


def test_field_rise_mass_recovers_the_mass():
    from bench.baselines.field_protocol import _rise_mass
    m, f, d1, d2 = 37.0, 40.0, 8.0, 30.0
    t = np.arange(0.0, 3.0, 1 / 30)
    v = np.zeros(len(t))
    for i in range(1, len(t)):
        v[i] = v[i - 1] + (t[i] - t[i - 1]) * (f - d1 * v[i - 1] - d2 * v[i - 1] * abs(v[i - 1])) / m
    assert abs(_rise_mass(t, v, f, d1, d2) - m) / m < 0.05


# ------------------------------------------------------------------------------------------- tuning rule v2
def test_loop_margins_of_an_integrator_with_delay():
    # L = k e^{-s tau} / s: crossover at k, PM = 90 deg - k tau, GM = pi / (2 k tau)
    k, tau = 2.0, 0.2
    pm, gm = M1.loop_margins(1e-12, 1.0, 0.0, k, 0.0, 0.0, tau, 0.0)
    assert abs(pm - (90.0 - np.degrees(k * tau))) < 0.5
    assert abs(gm - np.pi / (2 * k * tau)) < 0.05


def test_rule_bandwidth_comes_from_the_model_delay_and_inflation_costs_true_margin(boat):
    sc, pub = boat
    m1 = MM.nominal_model(pub['spec'])
    m1.delay, m1.lag = 0.2, 0.09
    p1 = M1.axis_plants(m1, sc, pub)
    fast = m1.copy()
    fast.delay = 0.0
    assert all(M1.axis_plants(fast, sc, pub)[a].w > p1[a].w for a in sc.card.axes)   # a delay-free model is bolder
    heavy = m1.copy()
    heavy.M = m1.M * 2.8
    ph = M1.axis_plants(heavy, sc, pub)
    drop = []
    for a in sc.card.axes:                            # the heavy model's gains flown on m1 (its "truth"): less margin
        g = M1.axis_gains('pid', ph[a], ph[a].w)
        pm_true, _ = M1.loop_margins(p1[a].m, p1[a].d, p1[a].k, *g, p1[a].tau_loop, p1[a].lag)
        drop.append(p1[a].pm - pm_true)
    assert min(drop) > 1.0 and max(drop) > 10.0, drop


def test_oracle_model_is_the_world_plant(boat):
    sc, pub = boat
    from world import vehicles as V
    o = MM.oracle_model(sc.vehicle, sc.pool, sc.faults, 900, pub['spec'])
    veh = V.load(sc.vehicle)
    assert np.isclose(o.M[0, 0], veh.mass + veh.added_mass[0, 0])
    assert o.thr.kf[0] < 0.8 * o.thr.kf[1]                          # the derated FL (0.65) is in the truth
    assert o.info['oracle'] and o.dofs == (0, 1, 5)


def test_damping_slope_is_the_operating_point_linearisation(rov):
    m = MM.nominal_model(rov[1]['spec'])
    m.xterms, m.wterms = (), ()                                  # diagonal only
    nus = np.array([[0.5, 0.2, 0, 0, 0, 0.1], [-0.3, 0.0, 0, 0, 0, -0.2]])
    for i in range(6):
        want = np.mean([m.D1[i] + 2 * m.D2[i] * abs(nu[i]) for nu in nus])
        assert M1.damping_slope(m, nus, i) == pytest.approx(want, rel=1e-4, abs=1e-6)
    m.strips = [('lateral', np.array([2.0, 2.0]), np.array([-0.3, 0.3]))]
    m.D2 = m.D2.copy()
    m.D2[[1, 5]] = 0.0
    m.D1 = m.D1.copy()
    m.D1[[1, 5]] = 0.0
    assert M1.damping_slope(m, np.zeros((1, 6)), 5) == pytest.approx(0.0, abs=1e-6)   # strips: nothing at rest
    sway = np.array([[0, 0.4, 0, 0, 0, 0]])
    assert M1.damping_slope(m, sway, 5) == pytest.approx(2 * 2.0 * 0.4 * 2 * 0.09, rel=1e-3)   # yaw while swaying
