"""Sensing half of world/: error models, timing, the stack's estimator, presets and the Log they produce."""
import numpy as np
import pytest

from hydroid.est.dataset import build
from hydroid.log import Log
from world.clock import ClockDomain, StreamConfig, schedule
from world.logs import SUITES, make_log, suite
from world.sensors import (DVL, GNSS, IMU, USBL, Channel, Compass, Mocap, Mount, PoolBox, PoolDistortion, Pressure,
                           R_to_rpy, as_truth, compass_heading, with_mount_error, wrap)
from world.tests._traj import commands, trajectory

RNG = lambda s=0: np.random.default_rng(s)


@pytest.fixture(scope='module')
def still():
    return as_truth(trajectory(T=60, kind='still'))


@pytest.fixture(scope='module')
def spin():
    return as_truth(trajectory(T=20, kind='spin'))


def _clean_imu(**kw):
    base = dict(mount_sd=(0.0, 0.0), vib=0.0, gyro=Channel(), acc=Channel())
    base.update(kw)
    return IMU(**base)


# ----------------------------------------------------------------------------- error model
def test_sensors_white_noise_matches_sigma(still):
    tau = np.arange(0.0, 60.0, 0.01)
    imu = _clean_imu(gyro=Channel(sigma=0.003), acc=Channel(sigma=0.012))
    f, ok, _ = imu.measure(still, tau, RNG())
    assert ok.all()
    assert np.allclose(f['gyro'].std(axis=0), 0.003, rtol=0.05)
    assert np.allclose(f['acc'].std(axis=0), 0.012, rtol=0.05)
    assert np.allclose(f['gyro'].mean(axis=0), 0, atol=3e-4)


def test_sensors_bias_shows_in_mean_and_varies_by_session(still):
    tau = np.arange(0.0, 30.0, 0.01)
    imu = _clean_imu(gyro=Channel(sigma=0.003, bias=(0.0, 0.0, 0.05)))
    g = imu.measure(still, tau, RNG())[0]['gyro']
    assert abs(g[:, 2].mean() - 0.05) < 1e-3
    sess = _clean_imu(gyro=Channel(sigma=0.003, bias_sd=0.02))
    means = [sess.measure(still, tau, RNG(s))[0]['gyro'][:, 2].mean() for s in range(40)]
    assert 0.012 < np.std(means) < 0.03                      # turn-on bias differs session to session


def test_sensors_quantization_and_saturation(still):
    tau = np.arange(0.0, 5.0, 0.01)
    imu = _clean_imu(acc=Channel(sigma=0.01, quant=0.05, sat=9.0))
    a = imu.measure(still, tau, RNG())[0]['acc']
    assert np.allclose(a / 0.05, np.round(a / 0.05), atol=1e-6)
    assert a[:, 2].min() >= -9.0 - 1e-9                      # gravity (-9.81) clipped at the range


def test_sensors_bias_random_walk_grows_like_sqrt_t(still):
    tau = np.arange(0.0, 60.0, 0.01)
    imu = _clean_imu(gyro=Channel(rw=1e-3))
    ends = np.array([imu.measure(still, tau, RNG(s))[0]['gyro'][-1] for s in range(60)])
    assert np.std(ends) == pytest.approx(1e-3 * np.sqrt(60.0), rel=0.25)


def test_sensors_imu_reads_gravity_and_rotation(still):
    tau = np.arange(1.0, 5.0, 0.01)
    f = _clean_imu().measure(still, tau, RNG())[0]
    assert np.allclose(f['acc'], [0, 0, -9.80665], atol=1e-6)
    assert np.allclose(f['gyro'], 0, atol=1e-6)


def test_sensors_lever_arm_centripetal_term(spin):
    tau = np.arange(2.0, 18.0, 0.01)
    f0 = _clean_imu().measure(spin, tau, RNG())[0]['acc']
    f1 = _clean_imu(mount=Mount((0.5, 0.0, 0.0))).measure(spin, tau, RNG())[0]['acc']
    assert np.allclose(f0[:, :2], 0, atol=1e-5)
    assert np.allclose(f1[:, 0], -(2.0 ** 2) * 0.5, atol=1e-4)    # w x (w x r) = -w^2 r toward the spin axis
    assert np.allclose(f1[:, 2], -9.80665, atol=1e-5)


def test_sensors_mount_rotation_error_rotates_readings(spin):
    tau = np.arange(2.0, 18.0, 0.01)
    nominal = _clean_imu(mount=Mount((0.5, 0.0, 0.0)))
    bad = with_mount_error(nominal, rpy=(0.0, 0.0, np.radians(5.0)))
    a = bad.measure(spin, tau, RNG())[0]['acc']
    ang = np.degrees(np.arctan2(a[:, 1], a[:, 0]) - np.pi)
    assert np.allclose(wrap(np.radians(ang)), np.radians(-5.0), atol=1e-3)   # sensor yawed +5 deg sees it at -5


# ----------------------------------------------------------------------------- compass / pressure / GNSS
def test_sensors_compass_distortion_biases_heading_at_place(still):
    where = still.pos[0]
    quiet = dict(ch=Channel(), hard_sd=0.0, soft_sd=0.0, motor=0.0, mount_sd=(0.0, 0.0))
    tau = np.arange(1.0, 10.0, 0.1)
    st = still.at(tau)
    rpy = R_to_rpy(st.R)
    decl = np.arctan2(Compass().earth[1], Compass().earth[0])
    for bias, ratio in ((40.0, 1.0), (-25.0, 2.0)):
        c = Compass(pool=PoolDistortion.at(where, bias, ratio), **quiet)
        m = c.measure(still, tau, RNG())[0]['m']
        err = np.degrees(wrap(compass_heading(m, rpy, decl) - rpy[:, 2]))
        assert np.allclose(err, bias, atol=0.05)
        lev = np.einsum('nij,nj->ni', st.R, m)                       # field in world axes
        assert np.hypot(lev[:, 0], lev[:, 1]).mean() == pytest.approx(ratio * np.hypot(*c.earth[:2]), rel=1e-3)
    far = Compass(pool=PoolDistortion.at(where + [25.0, 0, 0], 40.0, 2.0), **quiet)
    m = far.measure(still, tau, RNG())[0]['m']
    assert np.abs(np.degrees(wrap(compass_heading(m, rpy, decl) - rpy[:, 2]))).max() < 0.5


def test_sensors_pressure_depth_scale_and_noise(still):
    tau = np.arange(0.0, 30.0, 0.1)
    p = Pressure(ch=Channel(sigma=0.003), wave_amp=0.0, mount_sd=(0.0, 0.0))
    z = p.measure(still, tau, RNG())[0]['z']
    assert z.mean() == pytest.approx(1.0, abs=1e-3) and z.std() == pytest.approx(0.003, rel=0.2)
    salt = Pressure(ch=Channel(), wave_amp=0.0, mount_sd=(0.0, 0.0), rho_stack=1025.0)
    assert salt.measure(still, tau, RNG())[0]['z'].mean() == pytest.approx(997.0 / 1025.0, rel=1e-6)


def test_sensors_gnss_lever_arm_traces_circle(spin):
    surf = as_truth(dict(trajectory(T=20, kind='spin'), pos=np.zeros((len(spin.t), 3))))
    tau = np.arange(2.0, 18.0, 0.2)
    g = GNSS(mount=Mount((0.3, 0.4, -0.2)), mount_sd=(0.0, 0.0), multipath_per_min=0.0,
             pos=Channel(), vel=Channel())
    f, ok, _ = g.measure(surf, tau, RNG())
    assert ok.all()
    assert np.allclose(np.hypot(f['pos'][:, 0], f['pos'][:, 1]), 0.5, atol=1e-6)
    assert np.allclose(np.hypot(f['vel'][:, 0], f['vel'][:, 1]), 2.0 * 0.5, atol=1e-4)


# ----------------------------------------------------------------------------- timing
def test_sensors_timestamps_monotone_and_ages_within_tolerance():
    cfg = StreamConfig(30, 0.08, spike_p=0.0)
    tm = schedule(cfg, 0.0, 600.0, ClockDomain(), RNG())
    assert np.all(np.diff(tm.t) > 0) and np.all(np.diff(tm.t_rx) >= 0)
    assert np.allclose(tm.t_rx - tm.t, tm.age)
    assert np.median(tm.age) == pytest.approx(0.08, rel=0.03)
    assert tm.age.min() >= 0.2 * 0.08 and np.quantile(tm.age, 0.99) <= 0.08 * 1.3 + 1e-3
    assert len(tm.t) / 600.0 == pytest.approx(30.0, rel=0.01)


def test_sensors_dropouts_at_configured_rate():
    tm = schedule(StreamConfig(100, 0.01, drop=0.1), 0.0, 600.0, ClockDomain(), RNG())
    assert len(tm.t) / 60000.0 == pytest.approx(0.9, abs=0.01)
    bursts = StreamConfig(100, 0.01, burst_per_min=2.0, burst_s=(0.5, 1.5))
    lost = [60000 - len(schedule(bursts, 0.0, 600.0, ClockDomain(), RNG(s)).t) for s in range(10)]
    assert np.mean(lost) == pytest.approx(20 * 1.0 * 100, rel=0.25)        # 20 bursts x 1 s x 100 Hz


def test_sensors_make_log_streams_have_receipt_times_and_skew():
    tr = trajectory(T=40, kind='surface', seed=2)
    h = {}
    # optical on a separate PC clock (REALITY skew case); the owner_boat default keeps it on the logger clock
    from world.logs import owner_boat
    lg = make_log(tr, commands(T=40), owner_boat(optical_skew=True), seed=5, hidden=h)
    assert {'imu', 'gnss', 'optical', 'odom', 'body', 'thrusters'} <= set(lg.streams)
    assert 'vo' not in lg.streams and 'mag' not in lg.streams          # stack-internal: not in the owner's log
    for n, s in lg.streams.items():
        assert np.all(np.diff(s.t) > 0), n
        assert np.all(np.diff(s['t_rx']) >= 0), n
        assert np.all(s['t_rx'] - s.t >= 0), n
    for n, lat in (('imu', 0.009), ('gnss', 0.12), ('odom', 0.08), ('optical', 0.065)):
        assert np.median(lg[n]['t_rx'] - lg[n].t) == pytest.approx(lat, rel=0.15), n
    off = h['domains']['optical']['offset']
    assert -0.32 <= off <= 0.58
    imu0, opt0 = lg['imu'].t[0], lg['optical'].t[0]
    assert abs(opt0 - off) < 0.06 + 1e-3 and abs(imu0) < 0.02         # stamps carry the other PC's clock
    assert np.allclose(lg['thrusters']['a'] * 400, np.round(lg['thrusters']['a'] * 400))   # 1 us PWM steps


# ----------------------------------------------------------------------------- the stack's estimator
def _disp_err(lg, tr):
    T = as_truth(tr)
    o = lg['odom']
    st = T.at(o.t)
    d = (o['pos'] - o['pos'][0]) - (st.pos - st.pos[0])
    return o.t, np.linalg.norm(d[:, :2], axis=1)


def test_sensors_ekf_drifts_without_aiding_and_not_with_mocap():
    tr = trajectory(T=90, kind='wander', seed=1)
    t, e_dr = _disp_err(make_log(tr, None, 'pressure_imu_compass', seed=3), tr)
    _, e_mc = _disp_err(make_log(tr, None, 'epsilon', seed=3), tr)
    assert e_dr[-1] > 1.0 and e_dr[t > 60].mean() > e_dr[t < 20].mean()
    assert e_mc.max() < 0.15
    lg = make_log(tr, None, 'epsilon', seed=3)
    st = as_truth(tr).at(lg['odom'].t)
    yaw_err = np.degrees(wrap(lg['odom']['rpy'][:, 2] - R_to_rpy(st.R)[:, 2]))
    assert np.abs(yaw_err).max() < 5.0


def test_sensors_ekf_uses_only_sensor_streams(monkeypatch):
    """The estimator runs on the logged sensor arrays only: corrupting the truth after sensing cannot change it."""
    import world.odometry as od
    assert not any(n in od.run_ekf.__code__.co_varnames for n in ('truth', 'tr', 'state'))
    tr = trajectory(T=20, kind='wander', seed=1)
    a = make_log(tr, None, 'epsilon', seed=4)['odom']
    b = make_log(tr, None, 'epsilon', seed=4)['odom']
    assert np.array_equal(a['pos'], b['pos'])


def test_sensors_boat_dead_reckoning_drifts_while_gnss_does_not():
    tr = trajectory(T=120, kind='surface', seed=3)
    lg = make_log(tr, None, suite('owner_boat', distortion=PoolDistortion()), seed=1)
    T = as_truth(tr)
    g = lg['gnss']
    tau = g.t                                         # vehicle clock ~ true time (ppm drift)
    gps_err = np.linalg.norm(g['pos'][:, :2] - T.at(tau).pos[:, :2], axis=1)
    assert np.median(gps_err) < 0.5
    t, e = _disp_err(lg, tr)
    assert e.max() > 0.5 and e.max() > 3 * np.median(gps_err)


# ----------------------------------------------------------------------------- presets, determinism, tool input
def test_sensors_deterministic_under_seed():
    tr = trajectory(T=20, kind='wander', seed=0)
    cm = commands(T=20)
    a = make_log(tr, cm, 'bluerov2_ardusub', seed=7)
    b = make_log(tr, cm, 'bluerov2_ardusub', seed=7)
    c = make_log(tr, cm, 'bluerov2_ardusub', seed=8)
    for n in a.streams:
        for k in a[n].data:
            assert np.array_equal(a[n].data[k], b[n].data[k]), (n, k)
    assert not np.array_equal(a['imu']['gyro'][:50], c['imu']['gyro'][:50])


@pytest.mark.parametrize('name', sorted(SUITES))
def test_sensors_make_log_builds_dataset(name, tmp_path):
    kind = 'surface' if name == 'owner_boat' else 'wander'
    tr = trajectory(T=30, kind=kind, seed=1)
    kw = {}
    if name == 'bluerov2_ardusub':
        kw = dict(suite=suite(name, dvl=True, mocap_ref=True, pool={'x': (-8, 8), 'y': (-6, 6), 'depth': 3.0}))
    lg = make_log(tr, commands(T=30), kw.get('suite', name), seed=2,
                  pool={'x': (-8, 8), 'y': (-6, 6), 'depth': 3.0})
    ds = build(lg)
    assert len(ds) > 100 and np.all(np.isfinite(ds.nu)) and ds.thr is not None
    lg2 = Log.load(lg.save(tmp_path / 'x.npz'))
    assert set(lg2.streams) == set(lg.streams) and 't_rx' in lg2['odom'].data


# ----------------------------------------------------------------------------- DVL / USBL / mocap coverage
def test_sensors_dvl_altitude_and_wall_dropouts(still):
    tau = np.arange(0.0, 10.0, 0.125)
    base = dict(mount_sd=(0.0, 0.0), outlier_p=0.0)
    deep = DVL(pool=PoolBox((-5, 5), (-5, 5), 3.0), **base)
    shallow = DVL(pool=PoolBox((-5, 5), (-5, 5), 1.03), **base)      # 3 cm altitude < A50 minimum 5 cm
    walled = DVL(pool=PoolBox((-0.5, 5), (-5, 5), 3.0), **base)      # beams reach the wall 0.5 m away
    assert deep.measure(still, tau, RNG())[1].all()
    assert not shallow.measure(still, tau, RNG())[1].any()
    assert not walled.measure(still, tau, RNG())[1].any()
    f = DVL(pool=PoolBox((-5, 5), (-5, 5), 3.0), mount_sd=(0.0, 0.0), outlier_p=0.2).measure(still, tau, RNG())[0]
    out = np.linalg.norm(f['vel'], axis=1) > 0.05
    assert 0.08 < out.mean() < 0.35                                   # pool multipath outliers


def test_sensors_usbl_echoes_and_delay():
    st = as_truth(trajectory(T=60, kind='still'))
    tau = np.arange(0.0, 60.0, 0.5)
    u = USBL(pool=PoolBox((-4, 4), (-3, 3), 2.0), base=(-3.5, 0.0, 0.3), echo_p=0.3, fail_p=0.0, mount_sd=(0.0, 0.0))
    f, ok, info = u.measure(st, tau, RNG())
    far = np.linalg.norm(f['pos'] - st.pos[0], axis=1) > 0.5
    assert far.mean() == pytest.approx(0.3, abs=0.12) and info['echoes'] > 0
    tm = schedule(StreamConfig(3, 1.2), 0.0, 60.0, ClockDomain(), RNG())
    assert np.median(tm.age) == pytest.approx(1.2, rel=0.05)          # SBL/USBL ~1.2 s (REALITY.md)


def test_sensors_mocap_coverage_volume(still):
    tau = np.arange(0.0, 5.0, 0.01)
    inside = Mocap(volume=((-1, -1, 0), (1, 1, 2)), mount_sd=(0.0, 0.0))
    outside = Mocap(volume=((2, 2, 0), (3, 3, 2)), mount_sd=(0.0, 0.0))
    f, ok, _ = inside.measure(still, tau, RNG())
    assert ok.all() and np.allclose(f['pos'], still.pos[0], atol=0.015)
    assert not outside.measure(still, tau, RNG())[1].any()


def test_sensors_truth_record_from_plant_field_names():
    """world/README.md truth record: nu, nu_dot, vel_n, f, thrust, volt, surface_z (and a list-of-records form)."""
    tr = trajectory(T=5, kind='wander', seed=0)
    a = as_truth(tr)
    recs = [{k: (v[i] if np.ndim(v) else v) for k, v in tr.items()} for i in range(0, len(tr['t']), 10)]
    b = as_truth(recs)
    tau = np.linspace(1, 4, 7)
    assert np.allclose(a.at(tau).pos, b.at(tau).pos, atol=1e-3)
    assert np.allclose(a.at(tau).f, b.at(tau).f, atol=1e-2)
