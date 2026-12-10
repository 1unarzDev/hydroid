"""Tests for lab.data: schema round trip, quality helpers on synthetic logs (known lag, closed loop, NaN coding),
and, when the public-data cache ($HYDROID_DATASETS, default ~/.cache/hydroid-data) is present, the real D1/D2 loaders and frame checks."""
import os
from pathlib import Path

import numpy as np
import pytest

from lab.data import quality
from lab.data.schema import Stream, VehicleLog
from lab.data.t200 import T200Map, allocation_matrix, normalized_to_pwm

CACHE = Path(os.path.expanduser(os.environ.get("HYDROID_DATASETS", "~/.cache/hydroid-data")))
XLSX = CACHE / "d2_marinarium/raw/repo/rosbags/T200/T200-Public-Performance-Data-10-20V-September-2019.xlsx"
D1_RUN = CACHE / "d1_dfki_genoa/raw/extracted/rov_tether_dataset_v1.2/unlimited cable/serpentine"
D2_BAG = next(iter(sorted((CACHE / "d2_marinarium/raw/repo/rosbags").rglob("*manual*/*.db3"))), None) \
    if (CACHE / "d2_marinarium/raw/repo/rosbags").exists() else None

SQ = np.sqrt(0.5)
THR = {"pos": [[0.15, 0.11, 0], [0.15, -0.11, 0], [-0.15, 0.11, 0], [-0.15, -0.11, 0]],
       "dir": [[SQ, -SQ, 0], [SQ, SQ, 0], [SQ, SQ, 0], [SQ, -SQ, 0]]}


class LinearMap:
    """Stand-in thrust map: thrust = 0.1 N/us * (PWM - 1500)."""
    def thrust_n(self, pwm, volt):
        return 0.1 * (np.asarray(pwm, float) - 1500.0) + 0 * np.asarray(volt, float)


def synth_log(lag=0.2, closed=False, T=200.0, seed=0, nan_frac=0.0):
    """Surge-only vehicle: M u' + D u = X(t - lag), driven by a pilot signal; optional yaw-rate feedback in cmd."""
    rng = np.random.default_rng(seed)
    dt = 0.01
    t = np.arange(0, T, dt)
    pilot = np.repeat(rng.uniform(-1, 1, int(T / 2) + 1), int(2 / dt))[: len(t)]
    pwm_fwd = 1500 + 300 * pilot
    yawrate = np.sin(0.3 * t) * 0.3 + 0.05 * rng.standard_normal(len(t))
    fb = 150 * yawrate if closed else 0.0
    U = np.column_stack([pwm_fwd - fb, pwm_fwd + fb, pwm_fwd - fb, pwm_fwd + fb])
    X = (0.1 * (U - 1500)).sum(1) * SQ
    k = int(lag / dt)
    Xd = np.r_[np.zeros(k), X[: len(X) - k]]
    M, D = 20.0, 15.0
    u = np.zeros(len(t))
    for i in range(1, len(t)):
        u[i] = u[i - 1] + dt * (Xd[i - 1] - D * u[i - 1]) / M
    if nan_frac:
        U = U.copy()
        U[rng.random(U.shape) < nan_frac] = np.nan
    S = {"cmd": Stream(t, {"u": U}), "pilot": Stream(t, {"axes": pilot[:, None]}),
         "imu": Stream(t, {"gyro": np.column_stack([0 * t, 0 * t, yawrate]), "acc": np.zeros((len(t), 3))}),
         "attitude": Stream(t, {"rpy": np.column_stack([0 * t, 0 * t, np.cumsum(yawrate) * dt])}),
         "gt_vel": Stream(t, {"lin_body": np.column_stack([u, 0 * t, 0 * t]),
                              "ang_body": np.column_stack([0 * t, 0 * t, yawrate])})}
    meta = {"dataset": "synthetic", "run": "s", "vehicle": "test", "n_thrusters": 4, "cmd_kind": "pwm_us",
            "frames": {"body": "FRD"}, "licence": "-", "source": "-", "thrusters": THR, "has_dvl": False}
    return VehicleLog(meta, S)


def test_schema_roundtrip(tmp_path):
    log = synth_log(T=20)
    log.validate()
    p = log.save(tmp_path / "x.npz")
    back = VehicleLog.load(p)
    assert back.meta == log.meta
    assert set(back.streams) == set(log.streams)
    np.testing.assert_allclose(back["cmd"]["u"], log["cmd"]["u"])
    np.testing.assert_allclose(back.interp("gt_vel", "lin_body", np.array([1.005]))[0, 0],
                               log.interp("gt_vel", "lin_body", np.array([1.005]))[0, 0])


def test_schema_rejects_bad_shapes():
    with pytest.raises(ValueError):
        Stream(np.arange(3), {"x": np.zeros(4)})
    log = synth_log(T=5)
    log.meta["n_thrusters"] = 6
    with pytest.raises(ValueError):
        log.validate()


def test_allocation_matrix_surge_yaw_signs():
    B = allocation_matrix(THR)
    np.testing.assert_allclose(B[0], [SQ] * 4)                      # all four push forward
    assert np.all(np.sign(B[5]) == [-1, 1, -1, 1])                 # yaw pattern (FRD, + = starboard turn)


def test_lag_scan_recovers_known_delay():
    log = synth_log(lag=0.3)
    rows = {r["check"]: r for r in quality.latency(log, LinearMap())}
    assert abs(rows["latency_surge"]["value"] - 0.3) <= 0.06


def test_closed_loop_detection():
    open_rows = {r["check"]: r for r in quality.closed_loop(synth_log(closed=False))}
    cl_rows = {r["check"]: r for r in quality.closed_loop(synth_log(closed=True))}
    assert open_rows["closed_loop_window_frac"]["value"] == 0.0
    assert cl_rows["closed_loop_window_frac"]["value"] > 0.5
    t = np.arange(5, 150, 0.1)
    assert quality.open_loop_mask(synth_log(closed=False), t).mean() == 1.0
    assert quality.open_loop_mask(synth_log(closed=True), t).mean() < 0.5


def test_nan_coded_commands_flagged():
    rows = quality.command_coding(synth_log(T=20, nan_frac=0.1))
    assert any(r["flag"] == "NAN_CODED" for r in rows)
    assert normalized_to_pwm(np.array([np.nan, 1.0, -1.0])).tolist() == [1500.0, 1900.0, 1100.0]


def test_sg_derivative_exact_on_quadratic():
    dt = 0.02
    t = np.arange(0, 5, dt)
    d = quality.sg_filter(3 * t ** 2, 25, 2, 1, dt)
    np.testing.assert_allclose(d[20:-20], 6 * t[20:-20], atol=1e-8)


@pytest.mark.skipif(not XLSX.exists(), reason="T200 xlsx not in cache")
def test_t200_map_values():
    m = T200Map.from_xlsx(XLSX)
    assert 45 < m.thrust_n(1900.0, 16.0) < 56          # ~5.25 kgf forward at 16 V
    assert -45 < m.thrust_n(1100.0, 16.0) < -36        # ~4.1 kgf reverse
    assert abs(m.thrust_n(1500.0, 16.0)) < 0.05
    assert m.thrust_n(1900.0, 12.0) < m.thrust_n(1900.0, 16.0)


@pytest.mark.skipif(not D1_RUN.exists(), reason="D1 not in cache")
def test_d1_loader_frames():
    from lab.data import d1_dfki
    log = d1_dfki.load_run(D1_RUN)
    assert log["cmd"]["u"].shape[1] == 6 and abs(log["cmd"].rate_hz - 10) < 0.5
    assert abs(log["gt_vel"].rate_hz - 250) < 5
    t = np.arange(10, 300, 0.1)
    vw = log.interp("gt_vel", "lin_world", t)
    dp = np.gradient(log.interp("gt_pose", "pos", t), t, axis=0)
    assert np.corrcoef(vw[:, 0], dp[:, 0])[0, 1] > 0.95    # velocity.csv is world-frame
    # IMU at rest-ish reads ~ -g on FRD z
    assert np.median(log["imu"]["acc"][:, 2]) < -8.5


@pytest.mark.skipif(D2_BAG is None, reason="D2 bags not in cache")
def test_d2_loader_frames():
    from lab.data import d2_marinarium
    log = d2_marinarium.load_bag(D2_BAG)
    assert log["cmd"]["u"].shape[1] == 8 and abs(log["cmd"].rate_hz - 100) < 2
    t = np.arange(20, 800, 0.05)
    g = log.interp("imu", "gyro", t)[:, 2]
    r = log.interp("gt_vel", "ang_body", t)[:, 2]
    assert np.corrcoef(g, r)[0, 1] > 0.9                    # mocap base_link twist is FRD
    assert 12 < np.median(log["battery"]["voltage"]) < 17
    names = log.meta["mode_flags"]
    fl = log["mode"]["flags"]
    assert fl[:, names.index("manual")].mean() > 0.9 and fl[:, names.index("attitude")].mean() < 0.1


OSL_ROOT = CACHE / "osl/repo/dataset"


@pytest.mark.skipif(not OSL_ROOT.exists(), reason="OSL dataset not in cache")
def test_osl_loader_frames():
    from lab.data import osl
    runs = osl.list_runs(OSL_ROOT)
    assert len(runs) == 39
    assert sum(osl.run_date(r) in osl.HELDOUT_DATES for r in runs) == 14
    log = osl.load_run(runs[0])
    o = log["odom"]
    from bench.osl_protocol import _R_b2n
    vw = np.einsum("nij,nj->ni", _R_b2n(o["rpy"]), o["lin"])
    dp = np.gradient(o["pos"], osl.DT, axis=0)
    assert all(np.corrcoef(vw[:, k], dp[:, k])[0, 1] > 0.85 for k in range(3))    # 10 Hz, FRD body / NED-like world
    # meta geometry is per POSITIVE RAW command a; the dataset's thrust is along its own positive direction, which a
    # positive raw command gives on the direct motors (3, 4, 6, 7) and the reversed ones (1, 2, 5, 8: pwm_virtual =
    # 3000 - pwm) give for a NEGATIVE raw command. (Until 12-06 meta had -dir on all eight, wrong for 3, 4, 6, 7.)
    sgn = np.array([-1.0 if j in osl.REVERSED else 1.0 for j in range(8)])
    th = log["wrench_est"]["thrust"]
    F = (th * sgn) @ allocation_matrix(log.meta["thrusters"]).T
    np.testing.assert_allclose(F, log["wrench_est"]["F"], atol=1e-9)              # geometry in meta reproduces it
    a = log["thrusters"]["a"]
    on = np.abs(a) > 0.1
    assert all(np.all(np.sign(th[on[:, j], j] * sgn[j]) == np.sign(a[on[:, j], j])) for j in range(8))
    assert np.all(np.abs(log["thrusters"]["a"]) <= 1.0)
