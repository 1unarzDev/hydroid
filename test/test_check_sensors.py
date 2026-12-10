"""hydroid.check sensor checks by kinematic compatibility: clock offset, IMU mount rotation, IMU lever arm, heading
distortion; and no flags on a clean log."""
import numpy as np
import pytest

import check_synth as CS
from hydroid import check
from hydroid.check import kinematic as K


@pytest.fixture(scope='module')
def sub_drive():
    sp = CS.sub_spec()
    t, a = CS.mixed(sp, T=90.0, seed=5, level=0.5)
    return sp, t, a


def test_clean_log_has_no_flags(sub_drive):
    sp, t, a = sub_drive
    log, _ = CS.simulate(sp, t, a, seed=5, mocap=True)
    rep = check.sensors(log, sp)
    assert not any(i.flag for i in rep.items), rep.words()
    assert rep.get('clock mocap vs imu') is not None


def test_clock_offset_is_recovered(sub_drive):
    sp, t, a = sub_drive
    log, _ = CS.simulate(sp, t, a, seed=5, pose_shift=0.2, mocap=True)
    off = K.clock_offsets(log)
    assert abs(off['mocap'][0] - 0.2) < 0.02, off
    rep = check.sensors(log, sp)
    assert rep.get('clock mocap vs imu').flag


def test_mount_rotation_is_recovered(sub_drive):
    sp, t, a = sub_drive
    R = CS.rotvec(np.radians([2.0, -3.0, 6.0]))
    log, _ = CS.simulate(sp, t, a, seed=5, mount_R=R, mocap=True)
    rpy, sd, ang, err, src, _ = K.mount_rotation(log)
    assert src == 'mocap'
    true = K.R_to_rpy(R)
    assert np.allclose(rpy, true, atol=np.radians(0.7)), (np.degrees(rpy), np.degrees(true))
    assert ang > 5.0
    assert check.sensors(log, sp).get('imu mount error').flag


def test_lever_arm_is_recovered(sub_drive):
    sp, t, a = sub_drive
    log, _ = CS.simulate(sp, t, a, seed=5, lever=(0.15, -0.1, 0.05), mocap=True)
    r, sd, rd, src = K.lever_arm(log, sp)
    assert np.allclose(r, [0.15, -0.1, 0.05], atol=0.03), r
    assert check.sensors(log, sp).get('imu lever arm').flag


def test_position_dependent_heading_error_is_flagged():
    sp = CS.boat_spec()
    t, a = CS.mixed(sp, T=150.0, seed=6, level=0.6)
    bump = lambda x, y: np.radians(15.0) * np.exp(-((x - 6.0) ** 2 + (y - 5.0) ** 2) / 2.0)   # noqa: E731
    log, _ = CS.simulate(sp, t, a, seed=6, heading_bump=bump)
    hd = K.heading(log, sp)
    assert hd is not None and hd['distortion_pp_deg'] > 5.0, hd
    log0, _ = CS.simulate(sp, t, a, seed=6)
    hd0 = K.heading(log0, sp)
    assert hd0['distortion_pp_deg'] < 2.0, hd0
