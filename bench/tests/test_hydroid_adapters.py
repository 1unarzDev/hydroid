"""Synthetic tests for the hydroid adapters on the public BlueROV2 harnesses (bench/hydroid_rov.py, hydroid_d2.py,
hydroid_osl.py): frames, pose -> twist, simulators against the product equations, rollout indexing. No data needed."""
import numpy as np
import pytest

from bench import d2_protocol as D2
from bench import hydroid_rov as HR
from bench import osl_protocol as OP
from hydroid.log import Log, Stream
from hydroid.model import six as SX
from hydroid.model.physical import nominal


@pytest.fixture(scope='module')
def d2sp():
    return HR.d2_spec()


@pytest.fixture(scope='module')
def oslsp():
    return HR.osl_spec()


def _card(sp, seed=0):
    """A 6-DOF card away from its prior centre (couplings, restoring, CG offset, delay/lag all non-trivial)."""
    c = SX.Card.prior(sp, dofs=SX.SUBMERGED)
    rng = np.random.default_rng(seed)
    c.theta = c.theta + 0.2 * rng.standard_normal(c.theta.shape) * np.minimum(c.layout.sd, 1.0)
    return c


def _random_cmds(T, n=8, seed=0, hold=10):
    rng = np.random.default_rng(seed)
    return np.repeat(rng.uniform(-0.6, 0.6, (T // hold + 1, n)), hold, axis=0)[:T]


# ------------------------------------------------------------------------------------------------ descriptions
def test_d2_spec_geometry(d2sp):
    from lab.data.d2_marinarium import THRUSTERS_D2
    assert d2sp.n == 8 and d2sp.submerged
    A = d2sp.allocation()
    P, D = np.array(THRUSTERS_D2['pos']), np.array(THRUSTERS_D2['dir'])
    assert np.allclose(A[:3], D.T) and np.allclose(A[3:], np.cross(P, D).T)
    # datasheet thrust, untouched: same as the description's T200 at 16 V
    assert all(abs(t.kf - 51.48) < 0.1 and abs(t.kr - 40.21) < 0.1 for t in d2sp.thrusters)


def test_osl_spec_reproduces_dataset_allocation_and_motor_map(oslsp):
    """Wrench for a raw command must equal the dataset's own allocation applied to its thrust of pwm_virtual."""
    from lab.data import osl
    A = oslsp.allocation()
    # the dataset's allocation (FRD) per newton of POSITIVE dataset thrust
    Bd = np.vstack([(osl._DIR_FLU * osl.FLIP3).T, (osl._MOM_FLU * osl.FLIP3).T])
    sgn = np.array([-1.0 if j in osl.REVERSED else 1.0 for j in range(8)])
    assert np.allclose(A, Bd * sgn, atol=1e-3)
    # a positive raw command on a reversed motor = low pwm_virtual = negative dataset thrust, on the weak prop side
    a = np.full(8, 0.5)
    T = oslsp.actuators().thrust(a)
    for j, t in enumerate(oslsp.thrusters):
        weak = j in osl.REVERSED
        assert (t.kf < t.kr) == weak
        assert T[j] > 0
    # equal raw commands on all four verticals: 6, 7 push down on the prop's forward side, 5, 8 up on its reverse
    # side -> net heave = the forward/reverse asymmetry only, and no roll/pitch moment
    a = np.zeros(8)
    a[4:] = 0.5
    W = oslsp.actuators().thrust(a) @ A.T
    kf0, kr0 = oslsp.thrusters[2].kf, oslsp.thrusters[2].kr
    assert W[2] == pytest.approx(2 * 0.25 * (kf0 - kr0))
    assert np.allclose(W[[0, 1, 3, 4, 5]], 0, atol=1e-6)


# ------------------------------------------------------------------------------------------------ pose -> twist
def test_pose_twist_recovers_body_twist():
    """Integrate a tilted, turning, translating body exactly; pose_twist must give back its body twist."""
    dt, T = 0.02, 1500
    nu = np.array([0.3, -0.1, 0.05, 0.2, -0.15, 0.4])
    Z = np.zeros((1, 12))
    Z[0, 3:6] = [0.1, -0.2, 3.0]
    Z[0, 6:] = nu
    out = [Z[0]]
    for _ in range(T - 1):            # RK4 of the kinematics with constant body twist
        k1 = HR.kinematics(Z)
        k2 = HR.kinematics(Z + 0.5 * dt * np.hstack([k1, 0 * k1]))
        k3 = HR.kinematics(Z + 0.5 * dt * np.hstack([k2, 0 * k2]))
        k4 = HR.kinematics(Z + dt * np.hstack([k3, 0 * k3]))
        Z = Z + dt / 6 * np.hstack([k1 + 2 * k2 + 2 * k3 + k4, 0 * k1])
        out.append(Z[0])
    X = np.array(out)
    wrapped = (X[:, 3:6] + np.pi) % (2 * np.pi) - np.pi          # loaders hand out wrapped angles
    lin, ang = HR.pose_twist(np.arange(T) * dt, X[:, :3], wrapped)
    assert np.abs(X[:, 4]).max() < 1.4                             # stays away from the Euler singularity
    assert np.allclose(lin[1:-1], nu[:3], atol=2e-3)
    assert np.allclose(ang[1:-1], nu[3:], atol=2e-3)


# ------------------------------------------------------------------------------------------------ simulators
def test_cardsim_accel_matches_model_six(d2sp):
    card = _card(d2sp)
    sim = HR.CardSim(card, d2sp)
    rng = np.random.default_rng(1)
    Z = np.hstack([rng.normal(0, 1, (20, 3)), rng.normal(0, 0.4, (20, 3)), rng.normal(0, 0.5, (20, 6))])
    tau = rng.normal(0, 20, (20, 6))
    got = sim.accel(Z, tau)
    L, th = card.layout, card.theta
    for i in range(20):
        want = SX.accel(np, L, th, Z[i, 3:6], Z[i, 6:], tau[i], np.zeros(6))
        assert np.allclose(got[i], want, rtol=1e-9, atol=1e-9)
        assert np.allclose(HR.kinematics(Z[i:i + 1])[0], SX.eta_dot(np, L, Z[i, :6], Z[i, 6:]), atol=1e-12)
    # wrench: thrust law and allocation of the card (CG offset included)
    A = np.random.default_rng(2).uniform(-1, 1, (5, 8))
    want = np.array([SX.allocation(np, (sim.pos, sim.dirs), th, L) @ SX.thrust(np, L, th, a, sim.db) for a in A])
    assert np.allclose(sim.tau(A), want)


class _StubFit:
    """What ProductSim reads from a hydroid.est.fit.Fit: physical(), current, delay."""
    def __init__(self, sp):
        self.ph = nominal(sp)
        self.ph.bias = np.array([0.5, -0.3, 0.1])
        self.ph.vertical.F_net, self.ph.vertical.L_0, self.ph.vertical.M_0 = 1.5, 0.05, -0.08
        self.current, self.delay = np.array([0.05, -0.02]), 0.04

    def physical(self):
        return self.ph


def test_productsim_is_planar_plus_vertical(d2sp):
    from bench.boat_scoring import Physical as BoatPhysical
    f = _StubFit(d2sp)
    sim = HR.ProductSim(f)
    boat = BoatPhysical(f.ph, f.current)
    rng = np.random.default_rng(3)
    Z = np.hstack([rng.normal(0, 1, (10, 3)), rng.normal(0, 0.3, (10, 3)), rng.normal(0, 0.4, (10, 6))])
    tau = rng.normal(0, 20, (10, 6))
    acc = sim.accel(Z, tau)
    v = f.ph.vertical
    for i in range(10):
        nu3 = Z[i, [6, 7, 11]]
        assert np.allclose(acc[i, [0, 1, 5]], boat._acc(nu3, Z[i, 5], tau[i, [0, 1, 5]]))
        assert np.allclose(acc[i, [2, 3, 4]], v.accel(Z[i, 8], Z[i, 3], Z[i, 4], Z[i, 9], Z[i, 10], *tau[i, 2:5]))
    a = rng.uniform(-1, 1, (4, 8))
    assert np.allclose(sim.tau(a), np.array([f.ph.thr.wrench(x) for x in a]))


def _generate(sim, U, Z0):
    """Data from the simulator itself, with the same causal actuator pipeline over the whole command record."""
    tau = sim.tau(sim.effective(U))
    X = [np.asarray(Z0, float)]
    for k in range(len(U) - 1):
        X.append(sim.step(X[-1][None], tau[k][None])[0])
    return np.array(X)


@pytest.mark.parametrize('kind', ['card', 'product'])
def test_d2_rollout_indexing_exact_on_own_data(d2sp, kind):
    """endpoint_errors with the data generator as the model: zero error at every start and horizon. Catches an
    off-by-one between X[k], U[k..k+H-1] and X[k+H], and an actuator state not carried over from before k."""
    sim = HR.CardSim(_card(d2sp), d2sp) if kind == 'card' else HR.ProductSim(_StubFit(d2sp))
    U = _random_cmds(400, seed=4)
    Z0 = np.zeros(12)
    Z0[2] = 1.0
    X = _generate(sim, U, Z0)
    assert np.abs(X[:, 6:]).max() > 0.05                   # it moves
    m = HR.D2Model(sim, kind)
    for H in (1, 10, 100):
        e = D2.endpoint_errors(m, X, U, H)
        assert e.shape == (len(X) - H, 12)
        assert np.abs(e).max() < 1e-9
    # and a wrong pipeline (commands one sample late) is visibly not exact
    m2 = HR.D2Model(sim, kind)
    m2.prepare = lambda U_, H: (HR.D2Model.prepare(m2, np.vstack([U_[:1], U_[:-1]]), H))
    assert np.abs(D2.endpoint_errors(m2, X, U, 10)).max() > 1e-6


def test_osl_replay_and_drift_exact_on_own_data(oslsp):
    """OslModel.replay through bench.osl_protocol (skill, drift) on data from the same simulator (0.1 s samples, two
    substeps): skill 1 and drift 0. Feeding the logged orientation is then a no-op."""
    sim = HR.CardSim(_card(oslsp, seed=5), oslsp, dt=0.1, nsub=2)
    U = _random_cmds(260, seed=6, hold=3)
    Z0 = np.zeros(12)
    Z0[2], Z0[6] = 1.0, 0.1
    X = _generate(sim, U, Z0)
    t = np.arange(len(X)) * 0.1
    log = Log({'run': 'synthetic'}, {'odom': Stream(t, {'pos': X[:, :3], 'rpy': X[:, 3:6], 'lin': X[:, 6:9],
                                                         'ang': X[:, 9:12]}),
                                      'thrusters': Stream(t, {'a': U})})
    m = HR.OslModel(sim, 'card')
    v = m.replay(log, 0, len(X))
    assert np.allclose(v, X[:, 6:], atol=1e-9)
    v2 = m.replay(log, 37, 50)                               # mid-run start: actuator state from the full record
    assert np.allclose(v2, X[37:87, 6:], atol=1e-9)
    # drift windows are replayed as one batch: identical to the one-at-a-time replay
    assert np.allclose(m.replay(log, 100, 100)[:99], HR.OslModel(sim, 'seq').replay(log, 100, 99), atol=1e-12)
    sk = OP.skill([m], [log])['card']
    assert np.allclose(sk[0], 1.0)
    # drift integrates the replayed body velocity with the logged orientation (rectangle rule): only the
    # discretisation of that integral remains
    d = OP.drift(m, [log])
    zero = OP.drift(OP.ZeroMotion(), [log])
    assert len(d) == 2 and np.all(d < 0.1 * zero)


# ------------------------------------------------------------------------------------------------ data plumbing
def test_osl_train_log_and_windows():
    from bench import hydroid_osl as HO
    runs = []
    for k, n in enumerate((300, 450)):
        t = np.arange(n) * 0.1
        pos = np.column_stack([0.1 * t, np.zeros(n), np.full(n, 1.0)])
        rpy = np.column_stack([np.zeros(n), np.zeros(n), (3.0 + 0.2 * t + np.pi) % (2 * np.pi) - np.pi])
        runs.append(Log({'run': f'r{k}'}, {'odom': Stream(t, {'pos': pos, 'rpy': rpy, 'lin': np.zeros((n, 3)),
                                                               'ang': np.zeros((n, 3))}),
                                            'thrusters': Stream(t, {'a': np.zeros((n, 8))})}))
    log, spans = HO.train_log(runs)
    t = log['odom'].t
    assert np.all(np.diff(t) > 0) and len(t) == 750
    assert spans[1][0] - spans[0][1] == pytest.approx(HO.GAP_S)
    o = log['odom']
    assert np.allclose(o['lin'][:, 0], 0.1 * np.cos(o['rpy'][:, 2]), atol=1e-6)    # world x-motion in body frame
    assert np.allclose(o['ang'][:, 2], 0.2, atol=1e-6)                             # across the wrap
    w = HO.windows(spans, minutes=1.0)
    assert len(w) == 3 and all(b - a == pytest.approx(HO.WIN_S) for a, b in w)
    assert all(any(s0 <= a and b <= s1 for s0, s1 in spans) for a, b in w)


def test_d2_windows_and_train_log():
    from bench import hydroid_d2 as HD
    w = HD.windows(0.0, 600.0, 2.0)
    assert len(w) == 6 and w[0][0] == 0.0 and w[-1][1] == pytest.approx(600.0)
    assert HD.windows(0.0, 100.0, 5.0) == [(0.0, 100.0)]
    n = 500
    t = np.arange(n) * D2.DT
    X = np.zeros((n, 12))
    X[:, 0] = 0.2 * t
    U = np.zeros((n, 8))
    log = HD.train_log(t, X, U, None, s=400)
    assert len(log['odom'].t) == 400 and 'imu' not in log
    assert np.allclose(log['odom']['lin'][:, 0], 0.2) and np.allclose(log['odom']['ang'], 0)
    ti = np.arange(0, 10, 0.01)
    log = HD.train_log(t, X, U, (ti, np.zeros((len(ti), 3)), np.zeros((len(ti), 3))), s=400)
    assert log['imu'].t.max() <= t[399]


def test_osl_shift_commands_moves_earlier_and_keeps_length():
    from bench import hydroid_osl as HO
    n = 10
    t = np.arange(n) * 0.1
    a = np.arange(n * 8, dtype=float).reshape(n, 8)
    g = Log({'run': 'r'}, {'odom': Stream(t, {'pos': np.zeros((n, 3))}), 'thrusters': Stream(t, {'a': a})})
    g2 = HO.shift_commands(g, 3)
    assert np.array_equal(g2['thrusters']['a'][:7], a[3:])
    assert np.array_equal(g2['thrusters']['a'][7:], np.repeat(a[-1:], 3, axis=0))
    assert np.array_equal(g['thrusters']['a'], a)                      # the original is untouched
    assert g2.meta['cmd_shift_samples'] == 3 and HO.shift_commands(g, 0)['thrusters']['a'] is not None
