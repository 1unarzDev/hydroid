"""The boat held-out scorer on synthetic inputs (no corpus needed): horizon indexing, ENU<->NED frame round trips,
valid-row filtering, baselines. A corpus smoke test runs only where the owner's corpus is present."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from bench import boat_scoring as S  # noqa: E402
from hydroid.log import Log, Stream  # noqa: E402
from hydroid.model.physical import nominal  # noqa: E402
from lab.data import owner_boat as B  # noqa: E402


# ------------------------------------------------------------------------------------------------ frames
def test_enu_ned_round_trip_and_meaning():
    rng = np.random.default_rng(0)
    xy = rng.normal(size=(50, 2))
    yaw = rng.uniform(-10, 10, 50)
    assert np.allclose(B.enu_to_ned_pos(B.enu_to_ned_pos(xy)), xy)
    assert np.allclose(B.enu_to_ned_yaw(B.enu_to_ned_yaw(yaw)), yaw)
    v = rng.normal(size=(50, 3))
    assert np.allclose(B.flu_to_frd_planar(B.flu_to_frd_planar(v)), v)
    # east (ENU x) is NED y; facing north in ENU (yaw pi/2) is NED yaw 0; facing east is NED yaw pi/2
    assert np.allclose(B.enu_to_ned_pos([3.0, 4.0]), [4.0, 3.0])
    assert np.isclose(B.enu_to_ned_yaw(np.pi / 2), 0.0)
    assert np.isclose(B.enu_to_ned_yaw(0.0), np.pi / 2)
    # a CCW turn in ENU/FLU (positive wz) is a negative r in FRD and a decreasing NED yaw
    assert B.flu_to_frd_planar([0, 0, 0.3])[2] < 0
    assert np.diff(B.enu_to_ned_yaw([0.0, 0.1]))[0] < 0


def test_body_velocity_is_frame_consistent():
    """A world velocity rotated to body in ENU/FLU, then converted to FRD, equals rotating the NED world velocity by
    the NED yaw: one conversion path, no hidden sign error."""
    rng = np.random.default_rng(1)
    v_enu = rng.normal(size=(40, 2))
    yaw = rng.uniform(-np.pi, np.pi, 40)
    flu = B.world_to_body(v_enu, yaw)
    frd = B.flu_to_frd_planar(np.column_stack([flu, np.zeros(40)]))[:, :2]
    frd2 = B.world_to_body(B.enu_to_ned_pos(v_enu), B.enu_to_ned_yaw(yaw))
    assert np.allclose(frd, frd2)


def test_pwm_normalisation():
    assert np.allclose(B.pwm_to_a([1100, 1500, 1900, 1516]), [-1, 0, 1, 0.04])


def test_spec_from_configs_is_a_symmetric_x():
    cfg = {10101: {k: 0.0 for k in ('cg_x_m', 'cg_y_m', 'cg_z_m', 'inertia_xy_kgm2', 'inertia_xz_kgm2',
                                    'inertia_yz_kgm2')}}
    c = cfg[10101]
    c.update(mass_kg=30.0, inertia_xx_kgm2=3.0, inertia_yy_kgm2=2.5, inertia_zz_kgm2=4.4, pwm_db_lo_us=1484,
             pwm_db_hi_us=1516)
    for j, (x, y, yaw) in enumerate(((0.27, 0.34, 2.356194), (0.27, -0.34, -2.356194), (-0.27, -0.34, -0.785398),
                                     (-0.27, 0.34, 0.785398)), start=1):
        c.update({f'thr_{j}_x_m': x, f'thr_{j}_y_m': y, f'thr_{j}_z_m': -0.36, f'thr_{j}_yaw_rad': yaw})
    sp = B.spec(10101, configs_=cfg)
    A = sp.allocation()
    assert np.allclose(A[[0, 1, 5]] @ np.ones(4), 0, atol=1e-6)          # all forward = null space of the X
    assert A[5] @ np.array([-1, 1, -1, 1]) > 1.6                         # corpus yaw pattern 1100/1900/1100/1900
    assert A[0] @ np.array([-1, -1, 1, 1]) > 2.8                         # FL, FR reverse + RR, RL forward = surge+
    assert A[1] @ np.array([1, -1, -1, 1]) < -2.8                        # FRD y: FL fwd pushes to port (y < 0)
    assert np.isclose(sp.thrusters[0].deadband, 0.04)


# ------------------------------------------------------------------------------------------------ indexing
def test_nearest_valid_skips_invalid_and_respects_tol():
    t = np.arange(0, 2.0001, 0.05)
    valid = np.ones(len(t), bool)
    valid[20] = False                                                     # t = 1.0 interpolated row
    assert S.nearest_valid(t, valid, 0.51, 0.1) == 10
    k = S.nearest_valid(t, valid, 1.0, 0.1)
    assert k in (19, 21) and valid[k]
    assert S.nearest_valid(t, valid, 1.0, 0.01) == -1                     # the only sample in reach is invalid
    assert S.nearest_valid(t, valid, 5.0, 0.1) == -1                      # past the end
    assert S.nearest_valid(t, np.zeros(len(t), bool), 0.5, 1.0) == -1


def _trial(valid=None, speed=0.5, psi=0.3, T=12.0):
    """Straight run at constant body surge ``speed`` and heading ``psi`` (NED), truth at 20 Hz, odom at 30 Hz."""
    tt = np.arange(0, T, 0.05)
    to = np.arange(0.01, T, 1 / 30)
    path = lambda t: np.column_stack([np.cos(psi) * speed * t, np.sin(psi) * speed * t])
    truth = Stream(tt, dict(pos=path(tt), yaw=np.full(len(tt), psi),
                            valid=np.ones(len(tt), bool) if valid is None else valid(tt)))
    n = len(to)
    z = np.zeros(n)
    odom = Stream(to, dict(pos=np.column_stack([path(to), z]), rpy=np.column_stack([z, z, np.full(n, psi)]),
                           lin=np.column_stack([np.full(n, speed), z, z]), ang=np.column_stack([z, z, z])))
    tc = np.arange(0, T, 0.02)
    a = np.zeros((len(tc), 4))
    a[tc >= 2.0] = 0.5
    return Log({}, dict(odom=odom, thrusters=Stream(tc, dict(a=a)))), truth


def test_horizon_errors_of_exact_and_zero_models():
    log, truth = _trial()
    off = 1234.5678                       # a logger-monotonic clock: float round-off must not lose the last horizon
    for s in (log['odom'], log['thrusters'], truth):
        s.t = s.t + off
    rows = S.score_trial([S.ConstVel(), S.Zero()], log, truth, anchors=('start',))
    cv = {r['horizon']: r for r in rows if r['model'] == 'const_vel'}
    zr = {r['horizon']: r for r in rows if r['model'] == 'zero'}
    t0 = S.anchor_times(log, truth, 'start')
    assert np.isclose(t0, off + 0.05)                                     # first truth inside the odometry span
    for h in S.HORIZONS:
        assert cv[h]['pos_err_m'] < 1e-6 and cv[h]['yaw_err_rad'] < 1e-9 and cv[h]['u_err_mps'] < 1e-9
        assert np.isclose(zr[h]['pos_err_m'], 0.5 * h, atol=1e-6)         # horizon h -> error at t0 + h exactly
        assert np.isclose(zr[h]['u_err_mps'], 0.5)


def test_cmd_anchor_is_first_valid_truth_after_first_command():
    log, truth = _trial(valid=lambda t: ~((t > 1.97) & (t < 2.12)))
    t0 = S.anchor_times(log, truth, 'cmd')
    assert np.isclose(t0, 2.15)


def test_invalid_truth_rows_are_never_scored():
    # truth invalid around t0 + 3 s: no pos/yaw error there (NaN), but the odometry-based velocity error remains
    log, truth = _trial(valid=lambda t: ~((t > 2.85) & (t < 3.25)))
    # corrupt the invalid rows: if they were used the error would be huge
    truth.data['pos'][~truth['valid']] += 100.0
    rows = S.score_trial([S.ConstVel()], log, truth, anchors=('start',))
    r3 = next(r for r in rows if r['horizon'] == 3.0)
    assert np.isnan(r3['pos_err_m']) and np.isnan(r3['yaw_err_rad'])
    assert r3['u_err_mps'] < 1e-9
    r1 = next(r for r in rows if r['horizon'] == 1.0)
    assert r1['pos_err_m'] < 1e-6


def test_const_vel_arc_matches_numeric_integration():
    m = S.ConstVel()
    t, pose, nu = m.run(None, None, 0.0, [1.0, 2.0, 0.4], [0.6, -0.2, 0.35], 10.0, dt=0.001)
    x = np.array([1.0, 2.0, 0.4])
    for _ in range(10000):
        c, s = np.cos(x[2]), np.sin(x[2])
        x = x + 0.001 * np.array([c * 0.6 + s * 0.2, s * 0.6 - c * 0.2, 0.35])
    assert np.allclose(pose[-1], x, atol=2e-3)


def test_physical_model_steady_surge_and_delay():
    """Nominal model of an X-boat: a forward surge command after the delay moves it forward along its heading; before
    the delay it does not move."""
    cfg = {10101: {k: 0.0 for k in ('cg_x_m', 'cg_y_m', 'cg_z_m', 'inertia_xy_kgm2', 'inertia_xz_kgm2',
                                    'inertia_yz_kgm2')}}
    c = cfg[10101]
    c.update(mass_kg=30.0, inertia_xx_kgm2=3.0, inertia_yy_kgm2=2.5, inertia_zz_kgm2=4.4, pwm_db_lo_us=1484,
             pwm_db_hi_us=1516)
    for j, (x, y, yaw) in enumerate(((0.27, 0.34, 2.356194), (0.27, -0.34, -2.356194), (-0.27, -0.34, -0.785398),
                                     (-0.27, 0.34, 0.785398)), start=1):
        c.update({f'thr_{j}_x_m': x, f'thr_{j}_y_m': y, f'thr_{j}_z_m': -0.36, f'thr_{j}_yaw_rad': yaw})
    sp = B.spec(10101, configs_=cfg)
    m = S.Physical(nominal(sp), name='nominal', delay=0.5)
    tc = np.arange(0, 20, 0.02)
    a = np.tile([-0.6, -0.6, 0.6, 0.6], (len(tc), 1))
    a[tc < 1.0] = 0.0
    t, pose, nu = m.run(tc, a, 0.0, [0, 0, np.pi / 2], [0, 0, 0], 15.0)
    assert np.abs(nu[t < 1.49]).max() < 1e-9 and nu[t > 1.6, 0].min() > 0
    assert nu[-1, 0] > 0.3 and abs(nu[-1, 1]) < 1e-3 and abs(nu[-1, 2]) < 1e-3
    assert pose[-1, 1] > 2.0 and abs(pose[-1, 0]) < 1e-2                  # heading east (NED yaw pi/2) -> +y


# ------------------------------------------------------------------------------------------------ corpus smoke
@pytest.mark.skipif(not B.available(), reason='owner boat corpus not present')
def test_corpus_trial_loads_and_scores():
    s = 'boat_20261110'
    row = next(r for r in B.trials(s, ('surgesway',)) if r['amp'] >= 0.6)
    tr = B.load_trial(s, row)
    lg = tr.log
    assert set(lg.streams) >= {'thrusters', 'odom', 'imu', 'gnss', 'marks'}
    assert 'truth' not in lg.streams and 'derate_fl_1' not in str(lg.meta)
    assert np.all(np.diff(lg['thrusters'].t) > 0) and np.all(lg['thrusters']['t_rx'] >= lg['thrusters'].t)
    rows = S.score_trial([S.Zero(), S.ConstVel()], lg, tr.truth)
    assert rows and all(np.isfinite(r['u_err_mps']) for r in rows)
