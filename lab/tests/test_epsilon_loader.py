"""lab.data.epsilon on a tiny synthetic corpus (no telemetry in git): frames ENU/FLU -> NED/FRD, PWM -> a, the depth
lever-arm correction, the optical velocity alignment, the spec's allocation signs, and fault labels kept out of the
product log. One real-corpus smoke test runs only where the owner's corpus is present."""
import csv

import numpy as np
import pytest

from lab.data import epsilon as E

CFG = dict(config_id=1, vehicle_code=401, mass_kg=7.5, cg_x_m=0.0, cg_y_m=0.0, cg_z_m=0.0, pwm_db_lo_us=1460,
           pwm_db_hi_us=1540, inertia_xx_kgm2=0.09, inertia_yy_kgm2=0.13, inertia_zz_kgm2=0.15, thrust_forward_n=5.0,
           thrust_reverse_n=4.0, actuator_tau_s=0.15, imu_x_m=-0.06, imu_y_m=0.0, imu_z_m=-0.006,
           pressure_x_m=-0.18, pressure_y_m=0.0, pressure_z_m=-0.036)
S2 = np.sqrt(0.5)
GEOM = [((0.2, 0.11, 0.0), (S2, -S2, 0)), ((0.2, -0.11, 0.0), (S2, S2, 0)), ((-0.2, 0.11, 0.0), (-S2, -S2, 0)),
        ((-0.2, -0.11, 0.0), (-S2, S2, 0)), ((0.0, 0.16, 0.03), (0, 0, 1)), ((0.0, -0.16, 0.03), (0, 0, 1))]
for j, (p, d) in enumerate(GEOM, start=1):
    CFG.update({f'thr_{j}_x_m': p[0], f'thr_{j}_y_m': p[1], f'thr_{j}_z_m': p[2], f'thr_{j}_dir_x': d[0],
                f'thr_{j}_dir_y': d[1], f'thr_{j}_dir_z': d[2]})

ID = dict(session_id='eps_1', trial_id='eps_1_001', portion_code=405, nn=1, vehicle_code=401, config_id=1,
          site_code=401)


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    """5 s of a vehicle moving north (ENU +y) at 0.2 m/s, heading north (ENU yaw pi/2), rolled 0.1 rad and pitched
    0.05 rad (FLU, nose down), at 1 m depth; FL commanded 1700 us, VL 1300 us; the FL driver 'fails' at 3 s."""
    ns = 10 ** 9
    roll, pitch, yaw = 0.1, 0.05, np.pi / 2
    _write(tmp_path / 'configs.csv', [CFG])
    _write(tmp_path / 'sessions.csv', [dict(session_id='eps_1', date_yyyymmdd=20261026, config_id=1)])
    _write(tmp_path / 'data/eps_1/epsilon_axis.csv', [dict(ID, axis_code=1, amp=0.3, duration_s=5.0, outcome_code=1,
                                                          fail_code=402)])
    rc, im, pr, po = [], [], [], []
    for k in range(250):                                       # 50 Hz
        t = 100 * ns + k * 20_000_000
        rc.append(dict(t_mono_ns=t + 15_000_000, t_src_ns=t, pwm1_us=1700, pwm2_us=1500, pwm3_us=1500, pwm4_us=1500,
                       pwm5_us=1300, pwm6_us=1500, cmd_seq=k, driver_failed_channel=int(k >= 150), force1_n=9.9,
                       force2_n=0, force3_n=0, force4_n=0, force5_n=0, force6_n=0))
    g = 9.80665
    f_flu = g * np.array([-np.sin(pitch), np.sin(roll) * np.cos(pitch), np.cos(roll) * np.cos(pitch)])
    for k in range(500):                                       # 100 Hz
        t = 100 * ns + k * 10_000_000
        im.append(dict(t_mono_ns=t + 10_000_000, t_src_ns=t, wx_radps=0.01, wy_radps=0.02, wz_radps=0.03,
                       ax_mps2=f_flu[0], ay_mps2=f_flu[1], az_mps2=f_flu[2], roll_rad=roll, pitch_rad=pitch,
                       yaw_rad=yaw))
    lever = np.array([CFG['pressure_x_m'], CFG['pressure_y_m'], CFG['pressure_z_m']])
    up = (E.rot_zyx([[roll, pitch, yaw]])[0] @ lever)[2]
    for k in range(50):                                        # 10 Hz
        t = 100 * ns + k * 100_000_000
        pr.append(dict(t_mono_ns=t + 25_000_000, t_src_ns=t, pressure_pa=0.0, depth_m=1.0 - up))
        y = 2.0 + 0.2 * k * 0.1
        vok = int(k >= 4)
        po.append(dict(t_mono_ns=t + 55_000_000, t_src_ns=t, x_m=5.0, y_m=y, z_m=-1.0, roll_rad=roll,
                       pitch_rad=pitch, yaw_rad=yaw, vx_mps=0.0, vy_mps=0.2 * vok, vz_mps=0.0,
                       fix_valid=int(k != 20), bench_state_code=0, velocity_valid=vok,
                       velocity_reference_t_src_ns=(t - 200_000_000) * vok))
    for kind, rows in (('RCOUT', rc), ('IMU', im), ('PRESS', pr), ('POSE', po)):
        _write(tmp_path / f'data/eps_1/{kind}/epsilon_axis_01.csv', [dict(r, **ID) for r in rows])
    monkeypatch.setattr(E, 'CORPUS', tmp_path)
    for fn in (E.configs, E.sessions, E._summary):
        fn.cache_clear()
    yield tmp_path
    for fn in (E.configs, E.sessions, E._summary):
        fn.cache_clear()


def test_frames_and_streams(corpus):
    rows = E.trials('eps_1')
    assert [r['trial_id'] for r in rows] == ['eps_1_001']
    tr = E.load_trial('eps_1', rows[0])
    lg = tr.log
    # PWM -> a, order FL FR RL RR VL VR
    np.testing.assert_allclose(lg['thrusters']['a'][0], [0.5, 0, 0, 0, -0.5, 0])
    assert abs(lg['thrusters'].t[0] - 100.0) < 1e-12 and abs(lg['thrusters']['t_rx'][0] - 100.015) < 1e-9
    # optical pose: ENU (5, y, -1) heading north -> NED (y, 5, 1), yaw 0; FLU pitch nose-down -> FRD pitch negative
    o = lg['odom']
    np.testing.assert_allclose(o['pos'][0], [2.0, 5.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(o['rpy'][0], [0.1, -0.05, 0.0], atol=1e-12)
    assert len(o.t) == 49                                      # the fix_valid=0 row is dropped
    # world north 0.2 m/s with yaw 0 -> body surge ~0.2 (rotated through the roll/pitch), aligned and causal
    R = E.rot_zyx(o['rpy'])
    vw = np.einsum('nij,nj->ni', R, o['lin'])
    np.testing.assert_allclose(vw[10:], np.tile([0.2, 0, 0], (len(vw) - 10, 1)), atol=1e-9)
    assert np.isnan(o['lin_causal'][:4, 0]).all() and np.isfinite(o['lin_causal'][5:, 0]).all()
    # IMU: rates and specific force flip y, z; at rest the FRD specific force is -R^T g (z ~ -g)
    np.testing.assert_allclose(lg['imu']['gyro'][0], [0.01, -0.02, -0.03])
    Rb = E.rot_zyx(lg['imu']['rpy'][:1])[0]
    np.testing.assert_allclose(lg['imu']['acc'][0], -Rb.T @ [0, 0, 9.80665], atol=1e-9)
    np.testing.assert_allclose(o['ang'][0], [0.01, -0.02, -0.03])
    # depth corrected to the CG with the IMU attitude
    np.testing.assert_allclose(lg['depth']['z'], 1.0, atol=1e-9)
    assert np.all(lg['depth']['z_sensor'] != lg['depth']['z'])
    # truth: all rows, with validity
    assert tr.truth['valid'].sum() == 49 and len(tr.truth.t) == 50
    # fault labels and derived forces stay out of the product log
    for s in lg.streams.values():
        assert not any(k.startswith(('driver_failed', 'force')) for k in s.data)
    assert 'fail_code' not in lg.meta['segments'][0] and 'outcome_code' not in lg.meta['segments'][0]
    assert abs(tr.info['first_driver_failure_t'] - 103.0) < 1e-9 and tr.info['fail_code'] == 402
    # optical=False: the product sees no pose
    assert 'odom' not in E.load_trial('eps_1', rows[0], optical=False).log


def test_spec_allocation(corpus):
    sp = E.spec(1)
    assert sp.submerged and sp.n == 6 and abs(sp.mass - 7.5) < 1e-12
    A = sp.allocation()
    # FL forward command: FRD (S2, +S2) (FLU (S2, -S2) is forward-right), yaw moment N = x*dy - y*dx < 0 in FLU ->
    # FRD N flips sign; the FL thruster sits at FLU y=+0.11 (port) -> FRD y=-0.11
    np.testing.assert_allclose(A[:3, 0], [S2, S2, 0], atol=1e-12)
    np.testing.assert_allclose(sp.thrusters[0].pos, [0.2, -0.11, 0.0])
    assert A[5, 0] > 0 and A[5, 1] < 0
    # vertical thrusters: up (FLU +z) for a forward command -> FRD z negative; VL at port gives a positive FRD roll
    # moment? K = y*dz - z*dy with y=-0.16 (FRD port), dz=-1 -> +0.16
    np.testing.assert_allclose(A[2, 4:], [-1, -1])
    assert A[3, 4] > 0 > A[3, 5]
    assert sp.thrusters[0].deadband == pytest.approx(0.1) and sp.thrusters[0].lag == pytest.approx(0.15)


def test_concat_places_trials(corpus):
    rows = E.trials('eps_1')
    lg = E.concat([E.load_trial('eps_1', rows[0]).log, E.load_trial('eps_1', rows[0]).log], gap=5.0)
    seg = lg.meta['segments']
    assert len(seg) == 2 and seg[0]['t0'] == 0.0 and seg[1]['t0'] == pytest.approx(seg[0]['t1'] + 5.0)


@pytest.mark.skipif(not E.available(), reason='owner Epsilon corpus not on this machine')
def test_real_corpus_smoke():
    s = sorted(E.sessions())[0]
    r = next(x for x in E.trials(s, ('axis',)))
    lg = E.load_trial(s, r).log
    assert lg['thrusters']['a'].shape[1] == 6 and np.abs(lg['thrusters']['a']).max() <= 1.0
    assert abs(np.median(np.diff(lg['imu'].t)) - 0.01) < 1e-3
    assert np.median(lg['imu']['acc'][:, 2]) < -8.5                 # FRD: specific force ~ -g on z
