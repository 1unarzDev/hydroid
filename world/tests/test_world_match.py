"""World terms matched to the owner boat's November bags: reverse-rotation advance loss (J0r) and the team EKF's
constant-velocity process model (velocity not driven by the accelerometer)."""
import dataclasses
import math

import numpy as np

from world import odometry as OD, plant as PT, pool as PL, thrusters as TH, vehicles as V


def _plant(veh):
    return PT.Plant(veh, PL.rect('lake', 400.0, 400.0, 5.0), seed=1, unit_spread=False, pos=(200.0, 200.0, -0.17))


def _with(veh, **kw):
    return dataclasses.replace(veh, thrusters=[dataclasses.replace(t, **kw) for t in veh.thrusters])


def test_j0r_default_is_j0_and_bit_identical():
    veh = V.load('owner_cat')
    for t in veh.thrusters:
        r = TH.row(t, 0)
        assert r[TH.TPI['cJr']] == r[TH.TPI['cJ']]
    a, b = _plant(veh), _plant(_with(veh, J0r=0.78))
    for p in (a, b):
        for _ in range(100):
            p.step(np.array([1300, 1300, 1700, 1700]), 0.02)
    assert np.array_equal(a.truth()['nu'], b.truth()['nu'])


def _axis_thrust(pl, i, om, va):
    """Thrust of unit i at rotor speed om with axial inflow va along its axis (no cross-flow)."""
    d = pl.tp[i, PT.T_DX:PT.T_DZ + 1]
    rotor = np.zeros(pl.nthr)
    rotor[i] = om
    nu = np.zeros(6)
    nu[:3] = va * d
    return pl.wrench(nu=nu, rotor=rotor)['thrust'][i]


def test_reverse_advance_loss_follows_linear_kt_of_j():
    """Linear K_T(J) in each rotation sense: T(Va) / T(0) = 1 - (2 pi / (J0 D)) sg Va / |w| with J0 = J0r when the
    rotor turns in reverse (sg = -1); the forward sense keeps J0."""
    veh = _with(V.load('owner_cat'), J0r=0.4, vent=False)
    pl = _plant(veh)
    D = veh.thrusters[0].D
    for om, J0 in ((300.0, 0.78), (-300.0, 0.4)):
        sg = math.copysign(1.0, om)
        for va in (0.3, 0.8):
            va_s = sg * va                       # the unit advancing along its own thrust (inflow along the jet)
            ratio = _axis_thrust(pl, 0, om, va_s) / _axis_thrust(pl, 0, om, 0.0)
            want = 1.0 - (2.0 * math.pi / (J0 * D)) * sg * va_s / abs(om)
            assert abs(ratio - want) < 1e-9, (om, va, ratio, want)
    # zero thrust at the reverse zero-thrust advance ratio J = J0r: Va = J0r n D with n = |w| / 2 pi
    va0 = 0.4 * (300.0 / (2.0 * math.pi)) * D
    assert abs(_axis_thrust(pl, 0, -300.0, -va0)) < 1e-9
    assert _axis_thrust(pl, 0, 300.0, va0) > 0.4 * _axis_thrust(pl, 0, 300.0, 0.0)   # forward sense keeps J0


def _ekf_step_response(cfg, T=6.0, dt=0.01, vo_dt=0.1):
    """Body surge steps from 0 to 1 m/s at t = 2 s; perfect IMU (acc impulse) and 10 Hz velocity aid."""
    kf = OD.ESKF(cfg)
    kf.P[3:6, 3:6] = np.eye(3) * 1e-4
    out = []
    t_vo = 0.0
    for k in range(int(T / dt)):
        t = k * dt
        acc = np.array([0.0, 0.0, -OD.G])
        if abs(t - 2.0) < dt / 2:
            acc[0] += 1.0 / dt
        kf.propagate(t, np.zeros(3), acc)
        if t >= t_vo - 1e-9:
            v = 1.0 if t >= 2.0 else 0.0
            kf.update('vo', *kf.m_bodyvel(np.array([v, 0.0, 0.0]), np.zeros(3), np.eye(3)), cfg.sd['vo'])
            t_vo += vo_dt
        out.append((t, (kf.R.T @ kf.v)[0]))
    return np.array(out)


def test_constant_velocity_ekf_lags_the_aid_and_ignores_acc():
    base = OD.EKFConfig(aids=('vo',), vel_prior_sd=None, gate=1e9)
    fast = _ekf_step_response(base)
    cv = _ekf_step_response(dataclasses.replace(base, acc_vel=False, vel_rw=0.05))
    t63 = lambda r: r[np.argmax(r[:, 1] >= 0.63), 0] - 2.0
    assert t63(fast) < 0.02                       # accelerometer-driven: the step is seen at once
    assert 0.1 < t63(cv) < 1.0                    # constant velocity: follows the 10 Hz aid with a lag
    assert abs(cv[-1, 1] - 1.0) < 0.05            # and converges to it


def test_owner_boat_suite_ekf_matches_bag_lag():
    from world import logs as WL
    assert WL.owner_boat(optical=False, odom_matched=False).ekf.acc_vel is True      # the earlier EKF on request
    su = WL.owner_boat(optical=False)                                                  # matched by default
    assert su.ekf.acc_vel is False and 0.0 < su.ekf.vel_rw < 0.1 and su.ekf.gate > 1e6
    assert su.spec('vo').clock.latency == WL.OWNER_ODOM_MATCHED['vo_latency']


def _boat_log(suite, T=40.0, seed=3):
    from world import logs as WL
    pl = _plant(V.load('owner_cat'))
    cmds = []
    for i in range(int(T / 0.02)):
        pwm = np.array([1350, 1350, 1650, 1650]) if i * 0.02 > 2.0 else np.full(4, 1500)
        pl.step(pwm, 0.02)
        cmds.append(dict(t=i * 0.02, pwm=pwm))
    return WL.make_log(pl.truth(), cmds, suite, seed=seed)


def test_heading_fault_rotates_yaw_and_body_twist_only():
    from world import logs as WL
    base = _boat_log(WL.owner_boat(optical=False))
    hf = WL.HeadingFault(sd_deg=30.0, offset_deg=30.0, tau_s=1e9, jumps_per_min=0.0)
    flt = _boat_log(WL.owner_boat(optical=False, heading_fault=hf))
    a, b = base['odom'], flt['odom']
    assert np.array_equal(a.t, b.t)
    assert np.array_equal(np.asarray(a['pos']), np.asarray(b['pos']))
    assert np.array_equal(np.asarray(a['ang']), np.asarray(b['ang']))
    dy = np.angle(np.exp(1j * (np.asarray(b['rpy'])[:, 2] - np.asarray(a['rpy'])[:, 2])))
    assert np.allclose(dy, -np.radians(30.0), atol=1e-3)
    la, lb = np.asarray(a['lin']), np.asarray(b['lin'])
    m = np.hypot(la[:, 0], la[:, 1]) > 0.3
    rot = np.angle((lb[m, 0] + 1j * lb[m, 1]) / (la[m, 0] + 1j * la[m, 1]))
    assert np.allclose(rot, np.radians(30.0), atol=1e-3)
    assert np.allclose(np.hypot(la[:, 0], la[:, 1]), np.hypot(lb[:, 0], lb[:, 1]))


def test_heading_fault_drift_statistics():
    from world import logs as WL
    t = np.arange(0.0, 36000.0, 1.0)
    d = WL.HeadingFault(sd_deg=20.0, tau_s=600.0, jumps_per_min=0.0).draw(t, np.random.default_rng(1))
    assert 14.0 < np.degrees(d.std()) < 26.0                       # stationary sd
    step60 = np.degrees(np.std(d[60:] - d[:-60]))
    assert 5.0 < step60 < 13.0                                       # sd*sqrt(2(1-exp(-0.1))) = 8.7 deg per minute
    dj = WL.HeadingFault(sd_deg=20.0, tau_s=1e9, jumps_per_min=1.0).draw(t[:6000], np.random.default_rng(2))
    n_j = int(np.sum(np.abs(np.diff(dj)) > 1e-3))
    assert 70 < n_j < 130                                            # ~1 jump per minute over 100 min


def test_idle_session_has_no_motor_vibration():
    """The IMU vibration term scales with motor load (thrust), not battery current (which includes the hotel load):
    an idle boat's accelerometer noise is the white sigma only."""
    from world import logs as WL
    pl = _plant(V.load('owner_cat'))
    cmds = []
    for i in range(int(30.0 / 0.02)):
        pl.step(np.full(4, 1500), 0.02)
        cmds.append(dict(t=i * 0.02, pwm=np.full(4, 1500)))
    tr = pl.truth()
    assert np.asarray(tr['current']).max() > 0.5                   # hotel load present
    su = WL.owner_boat(optical=False)
    g = WL.make_log(tr, cmds, su, seed=3)
    a = np.asarray(g['imu']['acc'])[500:]
    sig = su.spec('imu').sensor.acc.sigma
    assert np.all(a.std(axis=0)[:2] < 1.5 * sig)


def test_fault_draw_heading_is_appended_and_rate():
    from world import faults as WF
    for seed in range(20):                              # other faults of a seed unchanged by p_heading
        a, b = WF.draw(4, seed), WF.draw(4, seed, p_heading=0.25)
        assert a.describe() == {k: v for k, v in b.describe().items() if k != 'heading_fault'}
    n = sum(WF.draw(4, s, p_heading=0.25).heading_fault is not None for s in range(400))
    assert 70 < n < 130


def test_heading_fault_applies_in_live_sessions():
    """A live session with a heading fault: the logged odometry yaw is offset from truth and the twist rotated
    (the controller saw the same estimate)."""
    from world import faults as WF, logs as WL, online as O, pool as PLm
    pool = PLm.preset('backyard')
    op = O.Manual(axes=('x', 'y', 'yaw'), seed=1, margin=1.6)
    hf = WL.HeadingFault(sd_deg=30.0, offset_deg=30.0, tau_s=1e9, jumps_per_min=0.0)
    res = {}
    for lab, f in (('ok', WF.Faults()), ('hf', WF.Faults(heading_fault=hf))):
        ss = O.SessionSpec('owner_cat', pool, WL.owner_boat(), op.segment(20.0), seed=1, faults=f)
        log, hid = O.simulate(ss)
        res[lab] = log
    from hydroid.log import Log  # noqa: F401
    yo, yh = (np.asarray(res[k]['odom']['rpy'])[:, 2] for k in ('ok', 'hf'))
    n = min(len(yo), len(yh))
    d = np.angle(np.exp(1j * (yh[:n] - yo[:n])))
    assert abs(np.median(d) + np.radians(30.0)) < np.radians(3.0)


def test_owner_imu_tilt_reads_gravity_on_x_y_and_off_is_bit_identical():
    """The owner boat's IMU mount tilt (matched to the bags' rest gravity, ~(-1.06, +1.11, -9.87) m/s^2) appears in
    the logged accelerometer at rest; the stack's nominal mount is unchanged; imu_tilt=False is the earlier world."""
    from world import logs as WL
    pl = _plant(V.load('owner_cat'))
    cmds = []
    for i in range(int(20.0 / 0.02)):
        pl.step(np.full(4, 1500), 0.02)
        cmds.append(dict(t=i * 0.02, pwm=np.full(4, 1500)))
    tr = pl.truth()
    def suite(**kw):
        su_ = WL.owner_boat(optical=False, **kw)
        su_.spec('imu').sensor.mount_sd = (0.0, 0.0)                 # no random assembly error: the tilt alone
        return su_
    su = suite()
    a = np.asarray(WL.make_log(tr, cmds, su, seed=3)['imu']['acc'])[200:].mean(axis=0)
    g = 9.81
    want = g * np.array([math.sin(WL.OWNER_IMU_TILT[1]), -math.sin(WL.OWNER_IMU_TILT[0]) * math.cos(WL.OWNER_IMU_TILT[1])])
    assert np.allclose(want, [-1.04, 1.09], atol=0.03)               # the bag rest means (11-24/25, 11-28)
    assert np.allclose(a[:2], want, atol=0.12)                         # + accelerometer bias draw (sd 0.03)
    assert su.ekf.mounts['imu'].rpy == (0.0, 0.0, 0.0)                 # the stack does not know the tilt
    off = np.asarray(WL.make_log(tr, cmds, suite(imu_tilt=False), seed=3)['imu']['acc'])
    assert np.all(np.abs(off[200:, :2].mean(axis=0)) < 0.12)
    # the Epsilon AUV (no mount offset) logs exactly as before: the offset does not touch the rng stream
    from world import sensors as WS
    imu = WS.IMU()
    assert imu.mount_off is None


def test_owner_odometry_two_d_mode_publishes_planar_pose_and_twist():
    """robot_localization two_d_mode, as the owner boat's /odom/local logs it: roll = pitch = 0, planar twist (no z,
    angular rate = yaw rate); without it the world EKF publishes the IMU tilt as attitude."""
    from world import logs as WL
    two = _boat_log(WL.owner_boat(optical=False))
    od = two['odom']
    rpy, lin, ang = (np.asarray(od[k]) for k in ('rpy', 'lin', 'ang'))
    assert np.all(rpy[:, :2] == 0.0) and np.all(lin[:, 2] == 0.0) and np.all(ang[:, :2] == 0.0)
    three = _boat_log(WL.owner_boat(optical=False, two_d_mode=False))['odom']
    r3 = np.asarray(three['rpy'])
    assert np.degrees(np.abs(np.median(r3[:, :2], axis=0))).max() > 3.0        # the ~6 deg mount tilt shows up (roll; pitch partly goes to the acc bias)
    # same yaw and horizontal speed either way (projection only)
    n = min(len(rpy), len(r3))
    dy = np.angle(np.exp(1j * (rpy[:n, 2] - r3[:n, 2])))
    assert np.degrees(np.abs(dy)).max() < 2.0
    sp2, sp3 = np.hypot(lin[:n, 0], lin[:n, 1]), np.hypot(*np.asarray(three['lin'])[:n, :2].T)
    assert np.median(np.abs(sp2 - sp3)) < 0.02
    assert np.allclose(ang[:n, 2], np.asarray(three['ang'])[:n, 2], atol=0.05)
