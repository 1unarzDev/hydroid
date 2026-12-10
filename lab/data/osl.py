"""Loader for the Ocean Systems Lab (Heriot-Watt) BlueROV2 trajectory dataset,
github.com/oceansystemslab/Bluerov2_trajectory_dataset (@5104d15, 2024-07-18). The repo has NO licence file: local
research use only, never commit the data. 40 CSV runs, 183,555 rows, 4 collection dates (12-01, 14-02, 16-02,
19-02-2024); strathe (github.com/AbdoulayeSeydi/strathe) holds out 16-02 and 19-02 (14 runs).

Cache: $HYDROID_DATASETS/osl/repo/dataset/odom-DD-MM-YYYY-runN.csv (default ~/.cache/hydroid-data).

What the files hold (README + checks in bench/osl_protocol.py / lab/tests):
  * no time column: one row per sample at 10 Hz (README of strathe: "10 Hz"; d(pos)/sample regressed on R(q) v_body
    gives 0.096-0.102 s). Rows are taken as t = k * 0.1 s.
  * x, y, z world; qx..qw body->world; Bu..Br body velocities (source system not stated in the README; consistent
    with d(pos)/dt, corr ~0.95). Frames are REP-103-like: world z up (z in -3.9..-0.3 m, body z ~ world +z when
    level) and body FLU (the dataset's own allocation puts the horizontal thrusters at z = -0.085 m, i.e. below the
    origin with z up, matching von Benzon's +0.085 m FRD). Converted here like hydroid.ros.convert: half turn about
    x for both frames (vectors and rpy * (1, -1, -1); wrenches * (1, -1, -1, 1, -1, -1)).
  * pwm1..8 (us) are the per-thruster commands -> thrusters.a = (pwm - 1500) / 400 (u_pwm columns are identical).
    pwm_virtual1..8 = 3000 - pwm on thrusters 1, 2, 5, 8 and = pwm on 3, 4, 6, 7 (all rows; checked 12-06): the
    motor-direction map (reversed motors). Kept as thrusters.a_virtual.
  * thrust1..8 (N), Fx..Tz (N, N m) and Ux..Vz (= F scaled) are DERIVED by the dataset authors from pwm_virtual
    through one increasing static curve (1900 -> +47.9 N, 1100 -> -37.2 N, zero within 1480..1520; T200-like) and
    a fixed allocation (F = B thrust exactly, residual 2e-13). In raw PWM: thrusters 1, 2, 5, 8 give positive
    dataset thrust at LOW pwm, thrusters 3, 4, 6, 7 at HIGH pwm. Kept as the extra stream ``wrench_est`` (estimate from command, not a
    measurement). Bdu..Bdr (derived accelerations) are ignored.
  * no IMU, depth sensor, battery or mode channels.
"""
from __future__ import annotations

import csv
import os
import re
from pathlib import Path

import numpy as np

from hydroid.log import Log, Stream

DT = 0.1
FLIP3 = np.array([1.0, -1.0, -1.0])
FLIP6 = np.array([1.0, -1.0, -1.0, 1.0, -1.0, -1.0])
HELDOUT_DATES = ("16-02-2024", "19-02-2024")     # strathe README: 14 runs held out by collection date
# Dataset allocation (FLU, from regressing Fx..Tz on thrust1..8; exact): unit thrust direction of each thruster for
# POSITIVE dataset thrust, and a point on its line of action (min-norm; the true mount differs along the axis).
_C = np.sqrt(0.5)
_DIR_FLU = np.array([[-_C, -_C, 0], [-_C, _C, 0], [_C, -_C, 0], [_C, _C, 0],
                     [0, 0, -1], [0, 0, -1], [0, 0, -1], [0, 0, -1]], float)
_MOM_FLU = np.array([[-0.0601, 0.0601, -0.1888], [0.0601, 0.0601, 0.1888], [-0.0601, -0.0601, 0.1888],
                     [0.0601, -0.0601, -0.1888], [0.218, 0.12, 0], [-0.218, 0.12, 0], [0.218, -0.12, 0],
                     [-0.218, -0.12, 0]], float)


def data_root() -> Path:
    return Path(os.path.expanduser(os.environ.get("HYDROID_DATASETS", "~/.cache/hydroid-data")))


def default_root() -> Path:
    return data_root() / "osl/repo/dataset"


def list_runs(root=None):
    """Run files sorted by (date, run number)."""
    files = Path(root if root is not None else default_root()).glob("odom-*-run*.csv")
    return sorted(files, key=lambda p: (_date_key(run_date(p)), _run_no(p)))


def run_date(path) -> str:
    return re.match(r"odom-(\d\d-\d\d-\d{4})-run\d+", Path(path).stem).group(1)


def _run_no(path) -> int:
    return int(re.search(r"run(\d+)", Path(path).stem).group(1))


def _date_key(d):
    dd, mm, yy = d.split("-")
    return (yy, mm, dd)


REVERSED = (0, 1, 4, 7)       # thrusters 1, 2, 5, 8: pwm_virtual = 3000 - pwm


def thrusters_frd():
    """Thruster geometry in FRD for a POSITIVE raw command a (PWM > 1500): along the dataset's positive-thrust
    direction for a direct motor, against it for a reversed one (module doc)."""
    sgn = np.array([-1.0 if j in REVERSED else 1.0 for j in range(len(_DIR_FLU))])
    d = _DIR_FLU * sgn[:, None]
    pos = np.cross(_DIR_FLU, _MOM_FLU)              # r = d x m (|d| = 1): min-norm point with r x d = m
    return {"pos": (pos * FLIP3).round(4).tolist(), "dir": (d * FLIP3).round(4).tolist(),
            "note": "from the dataset's own (derived) thrust->wrench allocation; pos is a point on the line of "
                    "action, not the mount; thrust magnitude curve is the dataset's static PWM curve"}


def _read(path):
    with open(path) as f:
        hdr = next(csv.reader(f))
    a = np.atleast_2d(np.genfromtxt(path, delimiter=",", skip_header=1, dtype=float))
    return {h: a[:, i] for i, h in enumerate(hdr) if h}


def _quat_rpy(qx, qy, qz, qw):
    roll = np.arctan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))
    pitch = np.arcsin(np.clip(2 * (qw * qy - qz * qx), -1, 1))
    yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    return np.column_stack([roll, pitch, yaw])


def load_run(path) -> Log:
    path = Path(path)
    c = _read(path)
    n = len(c["x"])
    t = np.arange(n) * DT
    col = lambda *names: np.column_stack([c[k] for k in names])
    S = {}
    S["odom"] = Stream(t, {
        "pos": col("x", "y", "z") * FLIP3,
        "rpy": _quat_rpy(c["qx"], c["qy"], c["qz"], c["qw"]) * FLIP3,
        "lin": col("Bu", "Bv", "Bw") * FLIP3,
        "ang": col("Bp", "Bq", "Br") * FLIP3,
    })
    pwm = col(*[f"pwm{i}" for i in range(1, 9)])
    pwv = col(*[f"pwm_virtual{i}" for i in range(1, 9)])
    S["thrusters"] = Stream(t, {"a": (pwm - 1500.0) / 400.0, "pwm_us": pwm, "a_virtual": (pwv - 1500.0) / 400.0})
    S["wrench_est"] = Stream(t, {
        "F": col("Fx", "Fy", "Fz", "Tx", "Ty", "Tz") * FLIP6,
        "thrust": col(*[f"thrust{i}" for i in range(1, 9)]),
        "e": col("Ux", "Uy", "Uz", "Vx", "Vy", "Vz") * FLIP6,
    })
    meta = {
        "dataset": "osl_bluerov2_trajectories", "run": path.stem, "date": run_date(path),
        "heldout_strathe": run_date(path) in HELDOUT_DATES,
        "vehicle": "BlueROV2 Heavy (8 thrusters), Heriot-Watt OSL tank", "n_thrusters": 8,
        "thrusters": thrusters_frd(), "rate_hz": 1.0 / DT,
        "clock": "no timestamps in the files; t = row index * 0.1 s (10 Hz)",
        "frames": {"body": "FRD (from dataset FLU)", "world": "NED-like (dataset z-up world, half turn about x)"},
        "derived_streams": {"wrench_est": "dataset authors' thrust/wrench from PWM (static curve + allocation)"},
        "has_imu": False, "has_dvl": False,
        "licence": "none in repo (local research use only; do not redistribute)",
        "source": "https://github.com/oceansystemslab/Bluerov2_trajectory_dataset",
    }
    return Log(meta, S)
