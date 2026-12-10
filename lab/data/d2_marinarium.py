"""Loader for D2: KTH Marinarium BlueROV2 Heavy data, github.com/ViktorNfa/bluerov2_dynamics (MIT), Torroba et al.
2026 (arXiv:2602.23053). PX4 (UUV) autopilot, mocap in a basin; three rosbag2 sqlite bags (Git LFS):
  rosbag2_2025_10_30-16_31_20  (manual mode, ~20 min)
  rosbag2_2025_11_06-manual    (manual mode, ~15 min)
  rosbag2_2025_11_06-stabilized (attitude+rate closed loop, ~15 min)
The repo's 50 Hz CSVs are derived (resampled; NaN motor commands set to 0, forward/back filled, clipped); this loader
reads the bags natively instead (sqlite3 + a minimal little-endian CDR decoder for the few message types needed), so
rates, gaps, NaN-coded motor stops, battery, IMU and mode flags are visible. The bag file is only read, never executed.

Clock: PX4 topics carry PX4 sample timestamps (us since boot); they are mapped to the bag clock with the 5th
percentile of (bag receive time - PX4 time). Mocap uses its header stamp. Both then share t0 = first command.
Frames: PX4 body FRD; mocap odom twist is in child frame itrl_rov_1/base_link, whose angular rates match the PX4
FRD gyro with + sign on all axes (corr 0.9-0.98), so lin_body / ang_body are taken as FRD.
Mode flag layout assumes px4_msgs VehicleControlMode (v1.15/1.16 field order); checked: "stabilized" bag has
attitude+rates on, "manual" bags have them off.
"""
from __future__ import annotations

import os
import sqlite3
import struct
from pathlib import Path

import numpy as np

from .schema import Stream, VehicleLog

S2 = np.sqrt(0.5)
# PX4 geometry used by the D2 authors (rosbags/create_thrust_torque_csv.py, "non-sim" rotors), FRD, unit axes.
THRUSTERS_D2 = {
    "pos": [[0.14, 0.10, 0.06], [0.14, -0.10, 0.06], [-0.14, 0.10, 0.06], [-0.14, -0.10, 0.06],
            [0.12, 0.22, 0.0], [0.12, -0.22, 0.0], [-0.12, 0.22, 0.0], [-0.12, -0.22, 0.0]],
    "dir": [[S2, -S2, 0], [S2, S2, 0], [S2, S2, 0], [S2, -S2, 0], [0, 0, -1], [0, 0, 1], [0, 0, 1], [0, 0, -1]],
    "note": "from D2 repo create_thrust_torque_csv.py; normalized command -> PWM assumed linear 1100..1900 us",
}
MODE_FLAGS = ["armed", "multicopter_position", "manual", "auto", "offboard", "position", "velocity", "altitude",
              "climb_rate", "acceleration", "attitude", "rates", "allocation", "termination"]
PX4 = "/itrl_rov_1/fmu/out/"
MOCAP = "/mocap/itrl_rov_1/odom"


def data_root() -> Path:
    """Public-data cache root: $HYDROID_DATASETS (default ~/.cache/hydroid-data)."""
    return Path(os.path.expanduser(os.environ.get("HYDROID_DATASETS", "~/.cache/hydroid-data")))


def default_root() -> Path:
    """Git LFS clone of github.com/ViktorNfa/bluerov2_dynamics (bags under rosbags/)."""
    return data_root() / "d2_marinarium/raw/repo"


def list_bags(root=None):
    return sorted(Path(root if root is not None else default_root()).rglob("*.db3"))


class _Bag:
    def __init__(self, path):
        self.con = sqlite3.connect(f"file:{Path(path)}?mode=ro", uri=True)
        self.tops = {r[1]: r[0] for r in self.con.execute("select id, name from topics")}

    def rows(self, name):
        if name not in self.tops:
            return []
        return self.con.execute("select timestamp, data from messages where topic_id=? order by timestamp",
                                (self.tops[name],)).fetchall()


def _px4(rows, fmt, off):
    """Decode PX4 messages: payload starts at byte 4 (CDR header); timestamp u64 at 0, fields at `off`."""
    tb = np.array([ts for ts, _ in rows], float) * 1e-9
    tp = np.array([struct.unpack_from("<Q", d, 4)[0] for _, d in rows], float) * 1e-6
    vals = np.array([struct.unpack_from(fmt, d, 4 + off) for _, d in rows], float)
    return tb, tp, vals


def _quat_to_rpy(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.column_stack([roll, pitch, yaw])


def load_bag(path) -> VehicleLog:
    path = Path(path)
    bag = _Bag(path)
    rows = bag.rows(PX4 + "actuator_motors")
    tb, tp, u = _px4(rows, "<12f", 20)
    offset = float(np.percentile(tb - tp, 5))                  # PX4 clock -> bag clock
    t0 = tp[0] + offset
    px = lambda t: t + offset - t0
    S = {}
    S["cmd"] = Stream(px(tp), {"u": u[:, :8], "t_bag": tb - t0}, {"u": "1 (normalized, NaN = motor stopped)", "t_bag": "s"})

    tb2, tp2, ms = _px4(bag.rows(PX4 + "manual_control_setpoint"), "<4f", 20)
    S["pilot"] = Stream(px(tp2), {"axes": ms}, {"axes": "1"})
    r = bag.rows(PX4 + "vehicle_control_mode")
    tb3, tp3, _ = _px4(r, "<B", 8)
    flags = np.array([list(d[12:12 + len(MODE_FLAGS)]) for _, d in r], dtype=np.int8)
    S["mode"] = Stream(px(tp3), {"flags": flags}, {"flags": "bool"})
    _, tp4, vb = _px4(bag.rows(PX4 + "battery_status_v1"), "<f", 12)
    S["battery"] = Stream(px(tp4), {"voltage": vb[:, 0]}, {"voltage": "V"})
    _, tp5, sc = _px4(bag.rows(PX4 + "sensor_combined"), "<3fIi3f", 8)
    S["imu"] = Stream(px(tp5), {"gyro": sc[:, 0:3], "acc": sc[:, 5:8]}, {"gyro": "rad/s FRD", "acc": "m/s^2 FRD"})
    _, tp6, qa = _px4(bag.rows(PX4 + "vehicle_attitude"), "<4f", 16)
    S["attitude"] = Stream(px(tp6), {"rpy": _quat_to_rpy(qa)}, {"rpy": "rad (PX4 EKF, NED)"})

    od = bag.rows(MOCAP)
    hdr = np.array([struct.unpack_from("<iI", d, 4) for _, d in od], float)
    th = hdr[:, 0] + hdr[:, 1] * 1e-9 - t0
    # nav_msgs/Odometry with frame_id "mocap" and child "itrl_rov_1/base_link": pose at payload 48, twist at 392
    fid_len = struct.unpack_from("<I", od[0][1], 12)[0]
    off_child = 4 + 8 + 4 + fid_len
    off_child += (-off_child + 4) % 4 if (off_child - 4) % 4 else 0
    cid_len = struct.unpack_from("<I", od[0][1], off_child)[0]
    p0 = off_child + 4 + cid_len - 4
    p0 += (8 - p0 % 8) % 8
    o = np.array([struct.unpack_from("<7d", d, 4 + p0) + struct.unpack_from("<6d", d, 4 + p0 + 56 + 288) for _, d in od])
    order = np.argsort(th, kind="stable")
    th, o = th[order], o[order]
    qm = o[:, [6, 3, 4, 5]]                       # (w, x, y, z)
    S["gt_pose"] = Stream(th, {"pos": o[:, 0:3], "quat_wxyz": qm, "yaw": np.unwrap(_quat_to_rpy(qm)[:, 2]),
                               "rpy": _quat_to_rpy(qm)},
                          {"pos": "m (mocap frame)", "quat_wxyz": "1", "yaw": "rad (mocap frame)", "rpy": "rad"})
    S["gt_vel"] = Stream(th, {"lin_body": o[:, 7:10], "ang_body": o[:, 10:13]}, {"lin_body": "m/s FRD", "ang_body": "rad/s FRD"})
    rel = path.parent.name
    meta = {
        "dataset": "D2_marinarium", "run": rel,
        "vehicle": "BlueROV2 Heavy (8 thr), PX4 UUV; KTH Marinarium",
        "n_thrusters": 8, "cmd_kind": "normalized", "thrusters": THRUSTERS_D2,
        "pilot_axes": ["roll", "pitch", "yaw", "throttle"], "mode_flags": MODE_FLAGS,
        "frames": {"body": "FRD", "world": "mocap frame (see quality report for z direction)", "attitude": "PX4 NED"},
        "clock": {"px4_to_bag_offset_s": offset, "t0_epoch_s": t0},
        "has_dvl": False, "tether_attached": True,
        "licence": "MIT (repo)", "source": "https://github.com/ViktorNfa/bluerov2_dynamics",
        "citation": "Torroba et al. 2026, arXiv:2602.23053 (data repo by V. Nan Fernandez-Ayala)",
    }
    log = VehicleLog(meta, S)
    log.validate()
    return log
