"""Loader for D1: Khanmeh, Wehbe, Simetti, Indiveri, Sci. Data 13:35 (2026), doi:10.1038/s41597-025-06347-0;
Zenodo doi:10.5281/zenodo.17360027 (v3, CC BY 4.0). BlueROV2 (standard 6-thruster vectored frame, Newton gripper,
4 ballast weights) piloted in the DFKI basin (23 x 19 x 8 m), Qualisys mocap (250 Hz), MAVLink telemetry (10 Hz),
tether pulley load cell (2 kHz). All files are already on one synchronised clock (s) by the authors.

Frames found by inspection (tests/test_data.py re-checks them):
  * mocap world: z up (body x x y from the markers points to world -z); velocity.csv linear = world frame
    (matches d(pose)/dt, corr > 0.99); velocity.csv angular is noisy and its frame is unverified (kept raw).
  * heading: the marker x-axis (back-right -> front-right) gives psi_m (CCW in mocap xy). We store positions also in
    "mocap-NED" (x, -y, -z), where yaw_ned = -psi_m. attitude.csv yaw ~= yaw_ned + pi with ~0.1 rad residual (yaw
    drift; the authors say they shifted IMU yaw to mocap, the residual shows the shift is not exact).
  * rc-out ch1-6 = thrusters (PWM us); ch1-4 horizontal 45 deg vectored, ch5-6 vertical. Signs below were identified
    from the ArduSub mixer (regressing rc-out on rc-in): positive deviation from 1500 = the listed force direction.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .schema import Stream, VehicleLog

G0 = 9.80665
C45 = np.sqrt(0.5)
# FRD positions (von Benzon et al. 2022 Table/positions for the horizontal thrusters; vertical approximate) and the
# body force direction produced by a positive PWM deviation (identified from the logged ArduSub mixer).
THRUSTERS_D1 = {
    "pos": [[0.156, 0.111, 0.085], [0.156, -0.111, 0.085], [-0.156, 0.111, 0.085], [-0.156, -0.111, 0.085],
            [0.0, -0.218, 0.0], [0.0, 0.218, 0.0]],
    "dir": [[C45, -C45, 0], [C45, C45, 0], [C45, C45, 0], [C45, -C45, 0], [0, 0, -1], [0, 0, 1]],
    "note": "dirs from mixer regression (fwd ++++, yaw -+-+, lat -++-; throttle M5 up, M6 down); vertical y-positions "
            "(which side) not identified; horizontal positions from von Benzon 2022 (Heavy frame, same horizontal "
            "layout as the standard frame)",
}
PILOT_AXES = ["pitch", "roll", "throttle", "yaw", "forward", "lateral"]   # ArduSub RC channels 1-6


def _csv(p):
    with open(p) as f:
        hdr = f.readline().strip().split(",")
    a = np.genfromtxt(p, delimiter=",", skip_header=1, dtype=float)
    return hdr, np.atleast_2d(a)


def data_root() -> Path:
    """Public-data cache root: $HYDROID_DATASETS (default ~/.cache/hydroid-data)."""
    return Path(os.path.expanduser(os.environ.get("HYDROID_DATASETS", "~/.cache/hydroid-data")))


def default_root() -> Path:
    """Extracted D1 archive (Zenodo 17360027 v3 zip; top folder rov_tether_dataset_v1.2)."""
    return data_root() / "d1_dfki_genoa/raw/extracted/rov_tether_dataset_v1.2"


def list_runs(root=None):
    root = Path(root) if root is not None else default_root()
    return sorted(p.parent for p in root.rglob("rc-out.csv"))


def _rpy_to_R(rpy):
    """R_nb (body FRD -> NED), ZYX Euler; rpy (N, 3)."""
    ph, th, ps = rpy[:, 0], rpy[:, 1], rpy[:, 2]
    cph, sph, cth, sth, cps, sps = np.cos(ph), np.sin(ph), np.cos(th), np.sin(th), np.cos(ps), np.sin(ps)
    R = np.empty((len(ph), 3, 3))
    R[:, 0, 0] = cps * cth
    R[:, 0, 1] = -sps * cph + cps * sth * sph
    R[:, 0, 2] = sps * sph + cps * cph * sth
    R[:, 1, 0] = sps * cth
    R[:, 1, 1] = cps * cph + sph * sth * sps
    R[:, 1, 2] = -cps * sph + sth * sps * cph
    R[:, 2, 0] = -sth
    R[:, 2, 1] = cth * sph
    R[:, 2, 2] = cth * cph
    return R


def load_run(run_dir, root=None) -> VehicleLog:
    d = Path(run_dir)
    rel = str(d.relative_to(root)) if root else d.name
    S = {}
    _, ro = _csv(d / "rc-out.csv")
    S["cmd"] = Stream(ro[:, 0], {"u": ro[:, 1:7]}, {"u": "us"})
    _, ri = _csv(d / "rc-in.csv")
    S["pilot"] = Stream(ri[:, 0], {"axes": (ri[:, 2:8] - 1500.0) / 400.0, "pwm": ri[:, 2:8]}, {"axes": "1", "pwm": "us"})
    _, b = _csv(d / "battery.csv")
    S["battery"] = Stream(b[:, 0], {"voltage": b[:, 2]}, {"voltage": "V"})
    _, im = _csv(d / "imu_scaled.csv")
    S["imu"] = Stream(im[:, 0], {"acc": im[:, 2:5] * G0, "gyro": im[:, 5:8]}, {"acc": "m/s^2", "gyro": "rad/s"})
    _, at = _csv(d / "attitude.csv")
    S["attitude"] = Stream(at[:, 0], {"rpy": at[:, 1:4], "rates": at[:, 4:7]}, {"rpy": "rad", "rates": "rad/s"})
    _, pr = _csv(d / "pressure2.csv")
    S["depth"] = Stream(pr[:, 0], {"depth": (pr[:, 2] - 101325.0) / (1000.0 * G0), "press_abs": pr[:, 2]},
                        {"depth": "m (p_atm=101325 assumed, fresh water)", "press_abs": "Pa"})

    # ground truth: mocap
    _, po = _csv(d / "pose.csv")
    _, q = _csv(d / "qtm_rov.csv")
    xa = q[:, 4:7] - q[:, 10:13]                     # back-right -> front-right = body x
    ok = np.isfinite(xa).all(1)
    psi_m = np.unwrap(np.arctan2(xa[ok, 1], xa[ok, 0]))
    yaw_ned = -np.interp(po[:, 0], q[ok, 0], psi_m)
    # longest marker gap mapped onto pose samples (> 0.1 s gaps are flagged in quality)
    pos_ned = po[:, 1:4] * np.array([1.0, -1.0, -1.0])
    S["gt_pose"] = Stream(po[:, 0], {"pos": po[:, 1:4], "pos_ned": pos_ned, "yaw": yaw_ned},
                          {"pos": "m (mocap world, z up)", "pos_ned": "m (mocap-NED: x,-y,-z)", "yaw": "rad (mocap-NED, unwrapped)"})
    S["gt_heading_markers"] = Stream(q[ok, 0], {"yaw": -psi_m}, {"yaw": "rad (mocap-NED, 250 Hz, marker gaps removed)"})
    _, ve = _csv(d / "velocity.csv")
    v_ned = ve[:, 1:4] * np.array([1.0, -1.0, -1.0])
    rp = np.column_stack([np.interp(ve[:, 0], at[:, 0], at[:, 1]), np.interp(ve[:, 0], at[:, 0], at[:, 2]),
                          np.interp(ve[:, 0], po[:, 0], yaw_ned)])
    R = _rpy_to_R(rp)
    lin_body = np.einsum("nji,nj->ni", R, v_ned)
    S["gt_vel"] = Stream(ve[:, 0], {"lin_world": ve[:, 1:4], "lin_body": lin_body, "ang_raw": ve[:, 4:7]},
                         {"lin_world": "m/s (mocap world z up)", "lin_body": "m/s FRD (IMU roll/pitch + marker yaw)",
                          "ang_raw": "rad/s (frame unverified, noisy)"})
    _, te = _csv(d / "tension.csv")
    S["tether"] = Stream(te[:, 0], {"f_h": te[:, 1], "f_v": te[:, 2], "f_r": np.hypot(te[:, 1], te[:, 2])},
                         {"f_h": "N (pulley horizontal)", "f_v": "N (pulley vertical)",
                          "f_r": "N (resultant on pulley, not tether tension; see paper eq. 6-7)"})
    meta = {
        "dataset": "D1_dfki_genoa", "run": rel,
        "vehicle": "BlueROV2 standard (6 thr, vectored) + Newton gripper + ballast; ArduSub/Navigator",
        "n_thrusters": 6, "cmd_kind": "pwm_us", "thrusters": THRUSTERS_D1, "pilot_axes": PILOT_AXES,
        "frames": {"body": "FRD", "world": "mocap world (z up); mocap-NED = (x,-y,-z)",
                   "attitude": "NED (magnetic; yaw residual vs mocap ~0.1 rad)"},
        "rates_nominal_hz": {"cmd": 10, "pilot": 10, "battery": 10, "imu": 10, "attitude": 10, "depth": 10,
                             "gt_pose": 250, "gt_vel": 250, "tether": 2000},
        "flight_mode": "not logged (no HEARTBEAT); infer from mixer residuals",
        "has_dvl": False, "tether_attached": True,
        "licence": "CC BY 4.0", "source": "https://zenodo.org/records/17360027",
        "citation": "Khanmeh et al., Sci. Data 13:35 (2026), doi:10.1038/s41597-025-06347-0",
    }
    log = VehicleLog(meta, S)
    log.validate()
    return log
