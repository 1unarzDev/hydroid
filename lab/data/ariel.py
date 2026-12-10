"""NTNU-ARL "Ariel" (BlueROV2 Heavy-based ROV with an Alphasense multi-camera/IMU payload), MC-Lab 2023 dataset,
subset 3 (motion-capture ground truth): Hugging Face ntnu-arl/underwater-datasets, BSD-3-Clause (dataset card, checked
2026-12-07). Singh, Dharmadhikari, Alexis, arXiv 2310.16658 (ICRA 2024). 6 trajectories (rectangle, figure-8,
dumbbell; two light levels), 303-406 s each, Qualisys MC-Lab basin (40 x 6.45 x 1.5 m, NTNU).

The bags are 12-16 GB because of five camera streams; ``extract`` reads a bag as a byte stream (curl | python on the
rented box, nothing stored) and keeps only:
  /mavros/rc/out                 RCOut PWM ch 1-8 thrusters (ArduSub VECTORED_6DOF numbering), ch 9-10 lights; 50 Hz
  /mavros/imu/data               Pixhawk IMU (ROS FLU/ENU; converted to FRD here); 50 Hz
  /mavros/imu/static_pressure    Pa; 50 Hz
  /alphasense_driver_ros/imu     Alphasense IMU 200 Hz (payload frame, kept raw: its mount is not the body frame)
  /qualisys/ariel/pose           raw mocap pose as recorded (piecewise)
  /mavros/local_position/pose    autopilot pose 20 Hz
  /rovio/odometry                online ROVIO visual-inertial estimate (not truth; the only pose in subset 1)
Odometry for the Log comes from the cleaned mocap ``traj_NN_mocap.tum`` (t x y z qx qy qz qw; mocap world z up),
converted to NED-like (x, -y, -z) with heading from the quaternion; the body twist is differentiated from the pose
(no velocity truth). The rigid-body-to-vehicle alignment is checked against the Pixhawk gyro (``check_frames``).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from hydroid.log import Log, Stream

from . import extspec as X

ROOT = Path(os.environ.get('HYDROID_EXT', '/data/hydroid/ext')) / 'ntnu_ariel'
HF = 'https://huggingface.co/datasets/ntnu-arl/underwater-datasets/resolve/main/mclab-2023-multicam/subset-3-mocap-gt'
TRAJ = [f'traj_{i:02d}' for i in range(1, 7)]
TOPICS = {'/mavros/rc/out', '/mavros/imu/data', '/mavros/imu/static_pressure', '/alphasense_driver_ros/imu',
          '/qualisys/ariel/pose', '/mavros/local_position/pose', '/rovio/odometry'}
G0 = 9.80665
RHO = 1000.0                      # MC-Lab basin: fresh water (ASSUMED)


def extract(stream, out):
    """Stream a bag (binary file object) -> npz of the selected topics (receive time and header stamp per sample)."""
    from . import rosbag1 as RB
    acc = {k: [] for k in TOPICS}
    stats = {}
    for topic, trx, raw, _ in RB.messages(stream, TOPICS, stats):
        try:
            if topic == '/mavros/rc/out':
                t, ch = RB.rcout(raw)
                ch = (list(ch) + [0] * 16)[:16]
                acc[topic].append([trx, t] + ch)
            elif topic in ('/mavros/imu/data', '/alphasense_driver_ros/imu'):
                t, q, w, a = RB.imu(raw)
                acc[topic].append([trx, t, *q, *w, *a])
            elif topic == '/mavros/imu/static_pressure':
                t, p = RB.fluid_pressure(raw)
                acc[topic].append([trx, t, p])
            elif topic == '/rovio/odometry':
                t, p, q, lin, ang = RB.odometry(raw)
                acc[topic].append([trx, t, *p, *q, *lin, *ang])
            else:
                t, p, q = RB.pose_stamped(raw)
                acc[topic].append([trx, t, *p, *q])
        except Exception:                                   # malformed message: skip
            continue
    arrs = {k.strip('/').replace('/', '__'): np.asarray(v, float) for k, v in acc.items()}
    arrs['__stats__'] = np.array(str(stats))
    np.savez_compressed(out, **arrs)
    return {k: v.shape for k, v in arrs.items()}


def _tum(path):
    a = np.loadtxt(path, comments='#')
    return a[np.argsort(a[:, 0])]


def _q_xyzw_to_rpy_flu(q):
    """quaternion (x y z w), body FLU -> world ENU-like (z up) => FRD/NED ZYX Euler (roll, -pitch, -yaw)."""
    rpy = X.quat_wxyz_to_rpy(np.column_stack([q[:, 3], q[:, 0], q[:, 1], q[:, 2]]))
    return rpy * np.array([1.0, -1.0, -1.0])


def sessions(root=None):
    d = Path(root or ROOT) / 'derived'
    return [t for t in TRAJ if (d / f'{t}.npz').exists() and (Path(root or ROOT) / 'raw' / f'{t}_mocap.tum').exists()]


def load(traj, root=None):
    root = Path(root or ROOT)
    z = np.load(root / 'derived' / f'{traj}.npz', allow_pickle=False)
    tum = _tum(root / 'raw' / f'{traj}_mocap.tum')
    S = {}
    # mocap: piecewise-continuous; keep as is (gaps visible to quality labels)
    t = tum[:, 0]
    keep = np.r_[True, np.diff(t) > 0]
    t, tum = t[keep], tum[keep]
    pos = tum[:, 1:4] * np.array([1.0, -1.0, -1.0])
    rpy = _q_xyzw_to_rpy_flu(tum[:, 4:8])
    lin, ang = X.pose_twist(t, pos, rpy)
    S['odom'] = Stream(t, {'pos': pos, 'rpy': rpy, 'lin': lin, 'ang': ang})
    rc = z['mavros__rc__out']
    if rc.size:
        S['thrusters'] = Stream(rc[:, 0], {'a': (rc[:, 2:10] - 1500.0) / 400.0})
        S['pwm'] = Stream(rc[:, 0], {'us': rc[:, 2:12]})
    im = z['mavros__imu__data']
    if im.size:                                             # FLU -> FRD
        f = np.array([1.0, -1.0, -1.0])
        S['imu'] = Stream(im[:, 0], {'gyro': im[:, 6:9] * f, 'acc': im[:, 9:12] * f})
    ia = z['alphasense_driver_ros__imu']
    if ia.size:
        S['imu_payload'] = Stream(ia[:, 0], {'gyro': ia[:, 6:9], 'acc': ia[:, 9:12]})
    pr = z['mavros__imu__static_pressure']
    if pr.size:
        p0 = float(np.percentile(pr[:, 2], 1))
        S['depth'] = Stream(pr[:, 0], {'z': (pr[:, 2] - p0) / (RHO * G0), 'p': pr[:, 2]})
    lp = z['mavros__local_position__pose']
    if lp.size:
        S['ap_pose'] = Stream(lp[:, 0], {'pos': lp[:, 2:5], 'q_xyzw': lp[:, 5:9]})
    meta = dict(dataset='ntnu_ariel', run=traj, source=f'{HF}/{traj}', licence='BSD-3-Clause',
                vehicle_key='ntnu_ariel', truth='Qualisys mocap (cleaned .tum, piecewise)',
                frames=dict(body='FRD', world='mocap world converted to (x, -y, -z)'),
                clock='bag receive time (rc/imu/pressure) and mocap .tum stamps (ROS time; same host clock)',
                notes=['depth is relative to the 1st percentile pressure of the run (ASSUMED surface reference)'])
    return Log(meta, S)


def check_frames(log):
    """Correlation of the mocap-derived yaw rate with the Pixhawk gyro z (FRD); ~ +1 when frames agree."""
    od, im = log['odom'], log['imu']
    g = np.interp(od.t, im.t, im['gyro'][:, 2])
    ok = np.isfinite(od['ang'][:, 2]) & (np.abs(od['ang'][:, 2]) < 3)
    return float(np.corrcoef(od['ang'][ok, 2], g[ok])[0, 1])


def spec(log=None):
    """bluerov2_heavy description (ArduSub VECTORED_6DOF numbering = rc/out ch 1-8) with Ariel's payload."""
    from hydroid.describe import spec as S
    base = S.load(Path(__file__).resolve().parents[2] / 'descriptions' / 'bluerov2_heavy')
    sp = X.make_spec('ntnu_ariel', 'submerged', base.mass + 1.5, base.inertia * (base.mass + 1.5) / base.mass,
                     base.thrusters, source=f'{base.source} + Ariel payload',
                     assumed={'mass': f'ASSUMED: bluerov2_heavy description {base.mass:.1f} kg + 1.5 kg payload '
                                      '(Alphasense Core + compute enclosure; arXiv 2310.16658 gives no mass)',
                              'thruster_signs': 'ASSUMED: ArduSub VECTORED_6DOF factors with MOT_n_DIRECTION = +1 '
                                                '(not logged; check with hydroid.check.thrusters)'},
                     arena=dict(x=40.0, y=6.45, depth=1.5), slender=False)
    return sp


if __name__ == '__main__':
    if sys.argv[1] == 'extract':
        src = sys.stdin.buffer if sys.argv[2] == '-' else open(sys.argv[2], 'rb')
        print(extract(src, sys.argv[3]))
