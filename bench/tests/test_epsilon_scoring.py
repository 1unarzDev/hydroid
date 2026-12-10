"""bench.epsilon_scoring on synthetic data: the error definitions, the constant-twist baseline, the batched card
rollout against the product's own hydroid.est.pem.simulate, and the planar+vertical rollout against the boat
scorer's planar one."""
import numpy as np
import pytest

from bench import epsilon_scoring as S
from hydroid.log import Log, Stream
from lab.data import epsilon as E

S2 = np.sqrt(0.5)
CFG = dict(mass_kg=7.5, cg_x_m=0.0, cg_y_m=0.0, cg_z_m=0.0, pwm_db_lo_us=1460, pwm_db_hi_us=1540,
           inertia_xx_kgm2=0.09, inertia_yy_kgm2=0.13, inertia_zz_kgm2=0.15, thrust_forward_n=5.0,
           thrust_reverse_n=4.0, actuator_tau_s=0.15)
for j, (p, d) in enumerate([((0.2, 0.11, 0.0), (S2, -S2, 0)), ((0.2, -0.11, 0.0), (S2, S2, 0)),
                            ((-0.2, 0.11, 0.0), (-S2, -S2, 0)), ((-0.2, -0.11, 0.0), (-S2, S2, 0)),
                            ((0.0, 0.16, 0.03), (0, 0, 1)), ((0.0, -0.16, 0.03), (0, 0, 1))], start=1):
    CFG.update({f'thr_{j}_x_m': p[0], f'thr_{j}_y_m': p[1], f'thr_{j}_z_m': p[2], f'thr_{j}_dir_x': d[0],
                f'thr_{j}_dir_y': d[1], f'thr_{j}_dir_z': d[2]})


def _spec():
    return E.spec(1, configs_={1: CFG})


def _truth_from(t, eta, valid=None):
    return Stream(t, dict(pos=eta[:, :3], rpy=eta[:, 3:], valid=np.ones(len(t), bool) if valid is None else valid))


def test_errors_zero_model_equals_displacement():
    t = np.arange(0, 20, 0.1)
    eta = np.zeros((len(t), 6))
    eta[:, 0] = 0.1 * t                        # 0.1 m/s north
    eta[:, 2] = 1.0 + 0.02 * t                 # sinking
    eta[:, 5] = 3.1 + 0.1 * t                  # yaw crosses pi: wrapped error
    tr = _truth_from(t, eta)
    pred = S.Zero().run(np.zeros((1, 600, 6)), 0.02, 0, eta[:1], np.zeros((1, 6)))
    e = S.errors(pred, np.array([0.0]), 0.02, tr)[0]
    assert e[10.0]['pos_err_m'] == pytest.approx(np.hypot(1.0, 0.2), rel=1e-9)
    assert e[10.0]['horiz_err_m'] == pytest.approx(1.0) and e[10.0]['depth_err_m'] == pytest.approx(0.2)
    assert e[1.0]['yaw_err_rad'] == pytest.approx(0.1, abs=1e-9)
    # no valid truth near t0 + h -> NaN
    tr2 = _truth_from(t, eta, valid=np.abs(t - 3.0) > 0.2)
    assert np.isnan(S.errors(pred, np.array([0.0]), 0.02, tr2)[0][3.0]['pos_err_m'])


def test_const_vel_exact_on_constant_twist():
    nu = np.array([[0.2, 0.05, 0.03, 0.0, 0.0, 0.15]])
    eta0 = np.array([[1.0, 2.0, 1.5, 0.05, -0.02, 0.3]])
    dt = 0.001                                 # reference: fine RK4 of the same kinematics
    e = eta0.copy()
    ref = [e[0].copy()]
    for _ in range(10000):
        k1 = S._eta_dot(e, nu)
        k2 = S._eta_dot(e + 0.5 * dt * k1, nu)
        k3 = S._eta_dot(e + 0.5 * dt * k2, nu)
        k4 = S._eta_dot(e + dt * k3, nu)
        e = e + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        ref.append(e[0].copy())
    ref = np.array(ref)
    t = dt * np.arange(len(ref))
    tr = _truth_from(t[::100], ref[::100])
    pred = S.ConstVel().run(np.zeros((1, 520, 6)), 0.02, 0, eta0, nu)
    for h, v in S.errors(pred, np.array([0.0]), 0.02, tr)[0].items():
        assert v['pos_err_m'] < 1e-6 and v['yaw_err_rad'] < 1e-6, h
    # a level constant-twist arc: radius u / r
    r = np.pi / 10                             # half a turn in 10 s: 2 u / r to starboard
    nu2 = np.array([[0.3, 0.0, 0.0, 0.0, 0.0, r]])
    p = S.ConstVel().run(np.zeros((1, 1000, 6)), 0.02, 0, np.zeros((1, 6)), nu2)
    np.testing.assert_allclose(p[0, 500, :2], [0.0, 0.6 / r], atol=1e-6)


def test_card_rollout_matches_product_simulate():
    from hydroid.est import pem as PEM
    from hydroid.model import six as SX
    sp = _spec()
    card = SX.Card.prior(sp)
    rng = np.random.default_rng(0)
    dt, P, K = 0.02, 50, 300
    a = np.repeat(rng.uniform(-0.8, 0.8, (1, (P + K) // 25 + 1, 6)), 25, axis=1)[:, :P + K]
    eta0 = np.array([[0.5, -0.2, 1.2, 0.05, -0.03, 0.4]])
    nu0 = np.array([[0.1, -0.05, 0.02, 0.01, 0.0, 0.05]])
    got = S.Card(card, sp, 'nominal').run(a, dt, P, eta0, nu0)
    E_, _ = PEM.simulate(card, sp, a[0], dt, eta0[0], nu0[0], hold_until=P)
    np.testing.assert_allclose(got[0, :K], E_[P:P + K], atol=1e-8)


def test_physical6_planar_matches_boat_scorer():
    from bench import boat_scoring as BS
    from hydroid.model.physical import nominal
    sp = _spec()
    ph = nominal(sp)
    ph.vertical = None                         # planar only: compare with the boat scorer's planar rollout
    ph.thr.lag = np.full(6, 0.1)
    ph.delay = 0.0
    dt, P, K = 0.02, 50, 400
    a = np.zeros((1, P + K, 6))
    a[:, P + 20:, :4] = [0.6, 0.4, -0.3, -0.5]
    eta0 = np.array([[1.0, 2.0, 1.0, 0.0, 0.0, 0.2]])
    nu0 = np.array([[0.05, 0.0, 0.0, 0.0, 0.0, 0.02]])
    got = S.Physical6(ph, (0.0, 0.0), 'ee').run(a, dt, P, eta0, nu0)
    t_cmd = dt * np.arange(-P, K)
    _, pose, _ = BS.Physical(ph, (0.0, 0.0), 'p').run(t_cmd, a[0], 0.0, eta0[0, [0, 1, 5]], nu0[0, [0, 1, 5]],
                                                      K * dt)
    n = min(len(pose), got.shape[1])
    np.testing.assert_allclose(got[0, :n][:, [0, 1, 5]], pose[:n], atol=2e-2)


def test_score_trial_runs_on_a_synthetic_log():
    t = np.arange(0, 30, 0.1)
    eta = np.zeros((len(t), 6))
    eta[:, 0] = 0.1 * t
    eta[:, 2] = 1.0
    lin = np.tile([0.1, 0, 0], (len(t), 1))
    log = Log({}, dict(odom=Stream(t, dict(pos=eta[:, :3], rpy=eta[:, 3:], lin=lin, ang=np.zeros((len(t), 3)),
                                           lin_causal=lin)),
                       imu=Stream(np.arange(0, 30, 0.01), dict(gyro=np.zeros((3000, 3)), acc=np.zeros((3000, 3)))),
                       thrusters=Stream(np.arange(0, 30, 0.02), dict(a=np.zeros((1500, 6))))))
    rows = S.score_trial([S.Zero(), S.ConstVel()], log, _truth_from(t, eta), every=5.0)
    cv = [r for r in rows if r['model'] == 'const_vel']
    zr = [r for r in rows if r['model'] == 'zero' and r['horizon'] == 10.0]
    assert len(cv) == 3 * len(S.anchors(log, None)) and max(r['pos_err_m'] for r in cv) < 1e-9
    assert all(abs(r['pos_err_m'] - 1.0) < 1e-9 for r in zr)
