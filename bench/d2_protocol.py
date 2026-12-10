"""D2 (KTH Marinarium BlueROV2 Heavy) evaluation protocol, reproduced from Torroba et al. 2026 (arXiv 2602.23053 v2
§4, Eq. 13, Table 2) and the authors' code (github.com/ViktorNfa/bluerov2_dynamics @5843178, MIT).

Protocol (what their code does, which is what Table 2 reports):
  data     one rosbag2 per dataset, whole bag (no trimming). State from /mocap/itrl_rov_1/odom on the bag *receive*
           clock (t0 = first mocap message): position (mocap frame), ZYX Euler from the mocap quaternion (unwrapped
           before resampling), twist taken as-is (child frame base_link, i.e. already body frame). Mocap is averaged in
           20 ms bins and time-interpolated (50 Hz). Inputs: PX4 actuator_motors control[0:8] on the bag clock, NaN
           (motor stopped) -> 0, clipped to [-1, 1], nearest-merged within 10 ms, then ffill/bfill.
           (rosbags/bag2csv.py; the repo ships the result as koopman_dataset_50Hz.csv.)
  states   x = [x, y, z, phi, theta, psi, u, v, w, p, q, r] (raw units: m, rad, m/s, rad/s); inputs 8 normalized
           thruster commands. psi is unwrapped (spans tens of rad), errors are not angle-wrapped.
  split    chronological: first int(0.8 N) samples train, rest test. Only the train part is used for fitting.
  metric   for every test start k = 0 .. T-H-1: start from the recorded 12-state X[k] (incl. mocap velocities),
           roll the model open loop for H steps on the recorded inputs U[k..k+H-1], compare the endpoint with X[k+H];
           RMSE = sqrt(mean over starts and the 12 states of squared error). H in {1, 10, 100} (HOME_HORIZONS; ``run``
           reproduces Table 2 with them). The paper's own scoring (H2) uses HORIZONS = 1 / 3 / 10 s = 50 / 150 / 500
           steps, the causal start and the 3-D position displacement (``sq_errors`` kind 'pos'); D2 jobs add the home
           H = 10 (D2_HORIZONS). Physics models use
           explicit Euler at dt = 0.02 s; Koopman propagates its lifted linear model.
  quirk    their Fossen evaluator builds ONE BlueROV2 object per H and its 3rd-order thruster-lag filters keep their
           state from one rollout to the next (rollout k starts with the lag state left by rollout k-1). That is
           reproduced here as lag="carry"; lag="warm" (lag state = true input history up to k) is the causal variant.

Extra (not in the paper): "unit-normalised" RMSE (each state divided by its train-split std before averaging), per-
state RMSE, a 6-state pose-only RMSE, and "x0=causal": the start velocities replaced by estimates from the previous
0.2 s of mocap pose only (no velocity truth), which is how a pose/IMU method like hydroid can be scored fairly.

Usage (paths are arguments; the data and the authors' code are read from the cache, never from cwd):
  python bench/d2_protocol.py --repo ~/.cache/hydroid-data/d2_marinarium/raw/repo [--ref] [--datasets ...]
"""
from __future__ import annotations

import argparse
import ast
import csv
import importlib.util
import math
import os
import struct
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import numpy as np

STATES = ["x", "y", "z", "phi", "theta", "psi", "u", "v", "w", "p", "q", "r"]
INPUTS = [f"u{i}" for i in range(1, 9)]
DT = 0.02
SPLIT = 0.80
HORIZONS_S = (1.0, 3.0, 10.0)                                  # the paper's horizons (s), as every other benchmark
HORIZONS = tuple(int(round(h / DT)) for h in HORIZONS_S)         # (50, 150, 500) steps at 50 Hz: the H2 primary
HOME_H = 10                                                      # D2's home metric: H = 10 steps (Table 2 protocol)
HOME_HORIZONS = (1, 10, 100)                                     # the authors' Table 2 horizons (reproduction only)
D2_HORIZONS = tuple(sorted({HOME_H, *HORIZONS}))                 # D2 jobs score the home H next to the primary ones
DATASETS = {   # name -> bag directory relative to the repo root
    "2025_10_30": "rosbags/rosbag2_2025_10_30/rosbag2_2025_10_30-16_31_20",
    "2025_11_06_manual": "rosbags/rosbag2_2025_11_06/rosbag2_2025_11_06-manual",
    "2025_11_06_stabilized": "rosbags/rosbag2_2025_11_06/rosbag2_2025_11_06-stabilized",
}
PUBLISHED = {  # Table 2, arXiv 2602.23053 v2 (test endpoint RMSE, 12 raw-unit states)
    ("koopman_edmdc_rbf", 1): 0.0629, ("koopman_edmdc_rbf", 10): 0.0831, ("koopman_edmdc_rbf", 100): 0.1859,
    ("di_like_ls", 1): 0.0784, ("di_like_ls", 10): 0.1088, ("di_like_ls", 100): 0.4683,
    ("fossen_vonbenzon_untuned", 1): 0.0765, ("fossen_vonbenzon_untuned", 10): 0.2122,
    ("fossen_vonbenzon_untuned", 100): 0.5788,
}


# ----------------------------------------------------------------------------------------------------------------
# Data: rebuild the 50 Hz table from the bag (bag2csv.py semantics), or read the repo's CSV
# ----------------------------------------------------------------------------------------------------------------
def _quat_to_euler(q):
    """(N,4) x,y,z,w -> ZYX roll, pitch, yaw exactly as bag2csv.quat_to_euler_xyz (no normalisation)."""
    x, y, z, w = q.T
    phi = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    sp = 2 * (w * y - z * x)
    theta = np.where(np.abs(sp) >= 1, np.copysign(np.pi / 2, sp), np.arcsin(np.clip(sp, -1, 1)))
    psi = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.column_stack([phi, theta, psi])


def _odom_offsets(blob):
    """Byte offsets (in the CDR payload incl. its 4-byte header) of pose (7d) and twist (6d) in nav_msgs/Odometry."""
    fid_len = struct.unpack_from("<I", blob, 12)[0]
    off = 16 + fid_len
    off += (-off) % 4
    cid_len = struct.unpack_from("<I", blob, off)[0]
    p0 = off + 4 + cid_len - 4          # relative to payload start (after the 4-byte encapsulation header)
    p0 += (8 - p0 % 8) % 8
    return 4 + p0, 4 + p0 + 56 + 288


def build_from_bag(bag_dir, nan_mode="zero"):
    """Return (t, X (N,12), U (N,8)) at 50 Hz, following rosbags/bag2csv.py of the D2 repo.
    nan_mode="zero": current bag2csv (NaN motor command -> 0 before the merge; the shipped CSV).
    nan_mode="hold": bag2csv before commit 9484132 (NaN kept, then ffill/bfill = last command held while the motor
    is stopped). The paper's Table 2 numbers were produced on that older table."""
    import pandas as pd
    import sqlite3

    db = sorted(Path(bag_dir).glob("*.db3"))[0]
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    tops = {r[1]: r[0] for r in con.execute("select id, name from topics")}

    def rows(name):
        return con.execute("select timestamp, data from messages where topic_id=? order by timestamp",
                           (tops[name],)).fetchall()

    od = rows("/mocap/itrl_rov_1/odom")
    t0 = od[0][0]
    po, tw = _odom_offsets(od[0][1])
    t = np.array([(ts - t0) * 1e-9 for ts, _ in od])
    pose = np.array([struct.unpack_from("<7d", d, po) for _, d in od])
    twist = np.array([struct.unpack_from("<6d", d, tw) for _, d in od])
    eul = _quat_to_euler(pose[:, 3:7])
    odom = pd.DataFrame(np.column_stack([t, pose[:, :3], eul, twist]), columns=["t"] + STATES)
    odom = odom.sort_values("t", kind="stable").reset_index(drop=True)
    for a in ("phi", "theta", "psi"):
        odom[a] = np.unwrap(odom[a].to_numpy())
    idx = pd.to_timedelta(odom["t"], unit="s")
    idx.name = "time"
    odom = (odom.set_index(idx).drop(columns=["t"]).resample(pd.Timedelta(seconds=DT)).mean()
            .interpolate(method="time").reset_index(names="time"))
    odom["t"] = odom["time"].dt.total_seconds()
    odom = odom.drop(columns=["time"])

    am = rows("/itrl_rov_1/fmu/out/actuator_motors")
    ta = np.array([(ts - t0) * 1e-9 for ts, _ in am])
    ua = np.array([struct.unpack_from("<8f", d, 4 + 20) for _, d in am], float)
    if nan_mode == "zero":
        ua = np.nan_to_num(ua, nan=0.0)
    elif nan_mode != "hold":
        raise ValueError(nan_mode)
    ua = np.clip(ua, -1.0, 1.0)
    act = pd.DataFrame(np.column_stack([ta, ua]), columns=["t"] + INPUTS).sort_values("t", kind="stable")
    merged = pd.merge_asof(odom[["t"]].sort_values("t"), act, on="t", direction="nearest", tolerance=0.5 * DT)
    df = pd.concat([odom, merged.drop(columns=["t"])], axis=1)
    df[INPUTS] = df[INPUTS].ffill().bfill().fillna(0.0).clip(-1.0, 1.0)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=STATES).reset_index(drop=True)
    return df["t"].to_numpy(), df[STATES].to_numpy(float), df[INPUTS].to_numpy(float)


def load_csv(path):
    """The repo's koopman_dataset_50Hz.csv, loaded as their training scripts do (sort, dedupe t, drop NaN states)."""
    import pandas as pd
    df = pd.read_csv(path).sort_values("t").drop_duplicates(subset="t")
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=STATES)
    return df["t"].to_numpy(float), df[STATES].to_numpy(float), df[INPUTS].to_numpy(float)


def split(X, U, frac=SPLIT):
    s = int(frac * len(X))
    return (X[:s], U[:s]), (X[s:], U[s:])


# ----------------------------------------------------------------------------------------------------------------
# Metric
# ----------------------------------------------------------------------------------------------------------------
def endpoint_errors(model, X, U, H, x0=None):
    """Open-loop H-step rollouts from every start k = 0..T-H-1. Returns (T-H, 12) endpoint errors (pred - true).
    model: object with lift(X0)->Z, step(Z, U_t, t)->Z, out(Z)->X and optional prepare(U, H)."""
    n = len(X) - H
    if n <= 0:
        raise ValueError("test set shorter than horizon")
    if hasattr(model, "prepare"):
        model.prepare(U, H)
    Z = model.lift(X[:n] if x0 is None else x0[:n])
    for t in range(H):
        Z = model.step(Z, U[t:t + n], t)
    return model.out(Z) - X[H:H + n]


def sq_errors(e, scale):
    """Per-start squared endpoint errors of an (n, 12) error array, the kinds every errors file stores:
    raw (12 raw states), unit (each state / its train std), pose (6 pose states), pos (3-D position: displacement^2,
    the H2 primary error, m^2). A start with any non-finite state (diverged) is NaN in every kind."""
    e = np.asarray(e, float)
    ok = np.all(np.isfinite(e), axis=1)
    z = np.where(np.isfinite(e), e, 0.0)
    return {k: np.where(ok, v, np.nan) for k, v in (('raw', np.sum(z ** 2, 1)), ('unit', np.sum((z / scale) ** 2, 1)),
                                                     ('pose', np.sum(z[:, :6] ** 2, 1)), ('pos', np.sum(z[:, :3] ** 2, 1)))}


def rmse(err, scale=None, cols=None):
    """sqrt(mean over starts and states of err^2); scale (12,) divides each state first (unit-normalised)."""
    e = err if scale is None else err / scale
    if cols is not None:
        e = e[:, cols]
    return float(np.sqrt(np.mean(e ** 2)))


# ----------------------------------------------------------------------------------------------------------------
# Causal (pose-only) start-velocity estimate: what a method without velocity truth would have at time k
# ----------------------------------------------------------------------------------------------------------------
def _R_b2n(eul):
    phi, th, ps = eul[:, 0], eul[:, 1], eul[:, 2]
    cph, sph, cth, sth, cps, sps = np.cos(phi), np.sin(phi), np.cos(th), np.sin(th), np.cos(ps), np.sin(ps)
    R = np.empty((len(phi), 3, 3))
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


def _J2(eul, eps=1e-7):
    phi, th = eul[:, 0], eul[:, 1]
    cth = np.cos(th)
    cth = np.where(np.abs(cth) < eps, eps * np.sign(cth), cth)
    sph, cph, tth = np.sin(phi), np.cos(phi), np.sin(th) / cth
    J = np.zeros((len(phi), 3, 3))
    J[:, 0, 0] = 1.0
    J[:, 0, 1] = sph * tth
    J[:, 0, 2] = cph * tth
    J[:, 1, 1] = cph
    J[:, 1, 2] = -sph
    J[:, 2, 1] = sph / cth
    J[:, 2, 2] = cph / cth
    return J


def causal_x0(X, win=10):
    """Replace the 6 velocity states by least-squares slopes of the previous `win` pose samples (incl. k), rotated
    into the body frame with the pose at k. Only X[:, :6] (mocap pose) at times <= k is used. First win-1 rows use
    the shorter available window (velocity 0 at k=0)."""
    P = X[:, :6]
    n = len(X)
    slope = np.zeros((n, 6))
    for k in range(1, n):
        a = max(0, k - win + 1)
        tt = np.arange(a, k + 1) * DT
        tt = tt - tt.mean()
        slope[k] = tt @ (P[a:k + 1] - P[a:k + 1].mean(0)) / (tt @ tt)
    out = X.copy()
    R = _R_b2n(P[:, 3:6])
    out[:, 6:9] = np.einsum("nji,nj->ni", R, slope[:, :3])
    out[:, 9:12] = np.linalg.solve(_J2(P[:, 3:6]), slope[:, 3:6][..., None])[..., 0]
    return out


# ----------------------------------------------------------------------------------------------------------------
# Baselines (authors' code where it runs as-is; vectorised re-implementations verified against it with --ref)
# ----------------------------------------------------------------------------------------------------------------
def _import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_repo(repo):
    repo = Path(repo)
    return {"koopman": _import_file("d2_koopman", repo / "Koopman/koopmanEDMDc.py"),
            "fossen": _import_file("d2_fossen", repo / "fossen/BlueROV2.py")}


class Koopman:
    """Authors' KoopmanEDMDc (K=500 RBFs from k-means, gamma=3, ridge=0.1), propagated in the lifted space."""
    name = "koopman_edmdc_rbf"
    velocity_truth = "state (6 mocap twist states lifted; x0 includes mocap velocity)"

    def __init__(self, mods, n_rbfs=500, gamma=3.0, ridge=1e-1):
        self.m = mods["koopman"].KoopmanEDMDc(state_dim=12, input_dim=8, n_rbfs=n_rbfs, gamma=gamma, ridge=ridge)

    def fit(self, X, U):
        self.m.fit(X, U)
        return self

    def lift(self, X0):
        return self.m._lift(X0)

    def step(self, Z, Ut, t):
        return Z @ self.m.A_.T + Ut @ self.m.B_.T

    def out(self, Z):
        return Z[:, :12]


class DoubleIntegrator:
    """DI-like LS model of their full_comparison script: body accelerations = U @ K (ridge 1e-3 on forward
    differences of the mocap body velocities); positions/angles by Euler with small-angle Euler rates."""
    name = "di_like_ls"
    velocity_truth = "fit target (finite differences of mocap twist) and x0"

    def fit(self, X, U, ridge=1e-3):
        dV = (X[1:, 6:9] - X[:-1, 6:9]) / DT
        dW = (X[1:, 9:12] - X[:-1, 9:12]) / DT
        G = U[:-1]
        A = G.T @ G + ridge * np.eye(8)
        self.K_lin = np.linalg.solve(A, G.T @ dV)
        self.K_ang = np.linalg.solve(A, G.T @ dW)
        return self

    def lift(self, X0):
        return X0.copy()

    def out(self, Z):
        return Z

    def step(self, Z, Ut, t):
        R = _R_b2n(Z[:, 3:6])
        nxt = np.empty_like(Z)
        nxt[:, 0:3] = Z[:, 0:3] + DT * np.einsum("nij,nj->ni", R, Z[:, 6:9])
        nxt[:, 3:6] = Z[:, 3:6] + DT * Z[:, 9:12]
        nxt[:, 6:9] = Z[:, 6:9] + DT * Ut @ self.K_lin
        nxt[:, 9:12] = Z[:, 9:12] + DT * Ut @ self.K_ang
        return nxt


class Fossen:
    """Their fossen/BlueROV2.py (von Benzon 2022 parameters, untuned), vectorised over starts: all numbers are read
    from an instance of their class. Thruster force = their T200 polynomial -> 3rd-order lag (ZOH at dt)."""
    name = "fossen_vonbenzon_untuned"
    velocity_truth = "x0 only (no fitting)"

    def __init__(self, mods, lag="carry"):
        from scipy.signal import ss2tf
        r = mods["fossen"].BlueROV2(dt=DT)
        self.r, self.lag = r, lag
        self.Bthr = np.array([np.r_[th["dir"], np.cross(th["r"], th["dir"])] for th in r.thrusters_r]).T  # (6, 8)
        L = r.thruster_lags[0]
        L._prepare(DT)
        Ad, Bd, C = L._Ad, L._Bd, L._Cc
        # their step(): x <- Ad x + Bd u ; y = C x  ==  y_k = (C Ad) s_k + (C Bd) u_k with s_k the pre-step state
        b, a = ss2tf(Ad, Bd, C @ Ad, C @ Bd)
        self.b, self.a = b[0], a
        self.mass = np.diag(r.M)
        self.Minv = r.Minv

    def fit(self, X, U):
        return self

    def _static(self, U):
        V = U
        return -140.3 * V ** 9 + 389.9 * V ** 7 - 404.1 * V ** 5 + 176.0 * V ** 3 + 8.9 * V

    def prepare(self, U, H):
        from scipy.signal import lfilter
        n = len(U) - H
        if self.lag == "carry":     # their evaluator: one lag-filter chain through all rollouts, in order
            chain = np.lib.stride_tricks.sliding_window_view(U, H, axis=0)[:n]        # (n, 8, H)
            chain = np.moveaxis(chain, 2, 1).reshape(n * H, 8)
            F = lfilter(self.b, self.a, self._static(chain), axis=0).reshape(n, H, 8)
        elif self.lag == "warm":    # causal: lag state follows the true input history
            Ft = lfilter(self.b, self.a, self._static(U), axis=0)
            F = np.lib.stride_tricks.sliding_window_view(Ft, H, axis=0)[:n]
            F = np.moveaxis(F, 2, 1)
        else:
            raise ValueError(self.lag)
        self.tau = F @ self.Bthr.T                    # (n, H, 6)

    def lift(self, X0):
        return X0.copy()

    def out(self, Z):
        return Z

    def _coriolis_times_nu(self, nu):
        r = self.r
        u, v, w, p, q, rr = nu.T
        m = r.m
        z = np.zeros_like(u)
        CRB = np.stack([
            np.stack([z, z, z, z, m * w, -m * v], 1),
            np.stack([z, z, z, -m * w, z, m * u], 1),
            np.stack([z, z, z, m * v, -m * u, z], 1),
            np.stack([z, m * w, -m * v, z, r.Iz * rr, -r.Iy * q], 1),
            np.stack([-m * w, z, m * u, -r.Iz * rr, z, r.Ix * p], 1),
            np.stack([m * v, -m * u, z, r.Iy * q, -r.Ix * p, z], 1)], 1)
        Xd, Yd, Zd, Kd, Md, Nd = r.Xu_dot, r.Yv_dot, r.Zw_dot, r.Kp_dot, r.Mq_dot, r.Nr_dot
        CA = np.stack([
            np.stack([z, z, z, z, -Zd * w, Yd * v], 1),
            np.stack([z, z, z, Zd * w, z, -Xd * u], 1),
            np.stack([z, z, z, -Yd * v, Xd * u, z], 1),
            np.stack([z, -Zd * w, Yd * v, z, -Nd * rr, Md * q], 1),
            np.stack([Zd * w, z, -Xd * u, Nd * rr, z, -Kd * p], 1),
            np.stack([-Yd * v, Xd * u, z, -Md * q, Kd * p, z], 1)], 1)
        return np.einsum("nij,nj->ni", CRB + CA, nu)

    def xdot(self, Z, tau):
        r = self.r
        eta, nu = Z[:, :6], Z[:, 6:]
        R = _R_b2n(eta[:, 3:6])
        J2 = _J2(eta[:, 3:6])
        lin = np.array([r.Xu, r.Yv, r.Zw, r.Kp, r.Mq, r.Nr])
        quad = np.array([r.Xu_abs, r.Yv_abs, r.Zw_abs, r.Kp_abs, r.Mq_abs, r.Nr_abs])
        Dnu = (-lin - quad * np.abs(nu)) * nu                   # current_speed = 0 in their evaluator
        phi, th = eta[:, 3], eta[:, 4]
        WB = r.W - r.B
        g = np.column_stack([WB * np.sin(th), -WB * np.cos(th) * np.sin(phi), -WB * np.cos(th) * np.cos(phi),
                             r.yb * r.B * np.cos(th) * np.cos(phi) - r.zb * r.B * np.cos(th) * np.sin(phi),
                             -r.zb * r.B * np.sin(th) - r.xb * r.B * np.cos(th) * np.cos(phi),
                             r.xb * r.B * np.cos(th) * np.sin(phi) + r.yb * r.B * np.sin(th)])
        rhs = tau - self._coriolis_times_nu(nu) - Dnu - g
        nu_dot = rhs @ self.Minv.T
        return np.hstack([np.einsum("nij,nj->ni", R, nu[:, :3]), np.einsum("nij,nj->ni", J2, nu[:, 3:]), nu_dot])

    def step(self, Z, Ut, t):
        return Z + DT * self.xdot(Z, self.tau[:, t])


# ----------------------------------------------------------------------------------------------------------------
# Reference: the authors' own evaluators (functions copied out of their training script with ast, run unchanged)
# ----------------------------------------------------------------------------------------------------------------
REF_FUNCS = ["simulate_physics", "multistep_rmse_endpoint_physics", "_euler_to_R_b2n", "estimate_di_gains",
             "simulate_double_integrator", "multistep_rmse_endpoint_di"]


def load_ref_funcs(repo, mods):
    src = (Path(repo) / "training/train_tank_brov2_full_comparison.py").read_text()
    tree = ast.parse(src)
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in REF_FUNCS]
    # numpy >= 2.5 refuses float() of a 1-element array (their ThrusterLag.step does that); same math via .item()
    def _lag_step(self, u, dt):
        self._prepare(dt)
        self._x = self._Ad @ self._x + (self._Bd[:, 0] * u)
        return (self._Cc @ self._x).item()
    mods["fossen"].ThrusterLag.step = _lag_step
    ns = {"np": np, "math": math, "BlueROV2": mods["fossen"].BlueROV2}
    exec(compile(ast.Module(body=body, type_ignores=[]), "d2_ref_funcs", "exec"), ns)
    return ns


# ----------------------------------------------------------------------------------------------------------------
PROTOCOLS = {
    # Table 2 as actually produced: authors' logs (training/results.txt at 2091c2d) print "Train: 45823 | Test: 45823",
    # i.e. fit and score on the whole manual bag (in-sample), on the pre-9484132 table (NaN commands held).
    "paper_insample": {"nan_mode": "hold", "insample": True},
    # The protocol the paper describes and the shipped code implements: chronological 80/20 on the shipped CSV.
    "split8020": {"nan_mode": "zero", "insample": False},
}


def run(repo, datasets, out_csv, protocols=("split8020", "paper_insample"), ref=False, ref_h100_starts=None,
        old_csv=None):
    repo = Path(repo)
    mods = load_repo(repo)
    ns = load_ref_funcs(repo, mods) if ref else None
    rows, notes = [], []

    def add(ds, proto, model, H, metric, val):
        rows.append({"dataset": f"{ds}/{proto}", "model": model, "horizon": H, "metric": metric,
                     "value": f"{val:.6g}"})

    for ds in datasets:
        bag = repo / DATASETS[ds]
        for proto in protocols:
            cfg = PROTOCOLS[proto]
            if cfg["insample"] and ds != "2025_11_06_manual":
                continue
            _, X, U = build_from_bag(bag, cfg["nan_mode"])
            chk = bag / "koopman_dataset_50Hz.csv" if cfg["nan_mode"] == "zero" else old_csv
            if chk is not None and Path(chk).exists():
                _, Xc, Uc = load_csv(chk)
                n = min(len(X), len(Xc))
                notes.append(f"{ds}/{proto}: N rebuilt={len(X)} reference csv={len(Xc)}; max|diff| states="
                             f"{np.abs(X[:n] - Xc[:n]).max():.1e} inputs={np.abs(U[:n] - Uc[:n]).max():.1e}")
                print(notes[-1], flush=True)
            if cfg["insample"]:
                Xtr, Utr, Xte, Ute = X, U, X, U
            else:
                (Xtr, Utr), (Xte, Ute) = split(X, U)
            scale = Xtr.std(0)
            add(ds, proto, "-", 0, "n_train", len(Xtr))
            add(ds, proto, "-", 0, "n_test", len(Xte))
            tic = time.perf_counter()
            models = [Koopman(mods).fit(Xtr, Utr), DoubleIntegrator().fit(Xtr, Utr), Fossen(mods, "carry")]
            if not cfg["insample"]:
                models.append(Fossen(mods, "warm"))
                models[3].name = "fossen_vonbenzon_untuned_lagwarm"
            print(f"  {ds}/{proto} fit {time.perf_counter() - tic:.1f}s", flush=True)
            x0c = None if cfg["insample"] else causal_x0(Xte)
            for mdl in models:
                for H in HOME_HORIZONS:
                    e = endpoint_errors(mdl, Xte, Ute, H)
                    add(ds, proto, mdl.name, H, "rmse12_raw", rmse(e))
                    add(ds, proto, mdl.name, H, "rmse12_unitnorm", rmse(e, scale))
                    add(ds, proto, mdl.name, H, "rmse6_pose_raw", rmse(e, cols=slice(0, 6)))
                    for j, st in enumerate(STATES):
                        add(ds, proto, mdl.name, H, f"rmse_{st}", rmse(e, cols=[j]))
                    msg = f"  {ds}/{proto} {mdl.name:34s} H={H:3d} rmse12={rmse(e):.4f} unit={rmse(e, scale):.4f}"
                    if x0c is not None:
                        ec = endpoint_errors(mdl, Xte, Ute, H, x0=x0c)
                        add(ds, proto, mdl.name, H, "rmse12_raw_x0causal", rmse(ec))
                        add(ds, proto, mdl.name, H, "rmse12_unitnorm_x0causal", rmse(ec, scale))
                        add(ds, proto, mdl.name, H, "rmse6_pose_raw_x0causal", rmse(ec, cols=slice(0, 6)))
                        msg += f" x0causal={rmse(ec):.4f}"
                    pub = PUBLISHED.get((mdl.name, H)) if ds == "2025_11_06_manual" else None
                    print(msg + (f"  (paper {pub})" if pub else ""), flush=True)
            for H in HOME_HORIZONS:          # zero-motion reference: hold the start state
                e = Xte[:len(Xte) - H] - Xte[H:]
                add(ds, proto, "hold_x0", H, "rmse12_raw", rmse(e))
                add(ds, proto, "hold_x0", H, "rmse12_unitnorm", rmse(e, scale))
                add(ds, proto, "hold_x0", H, "rmse6_pose_raw", rmse(e, cols=slice(0, 6)))
            if ref:
                Kl, Ka = ns["estimate_di_gains"](Xtr, Utr, DT, ridge=1e-3)
                assert np.allclose(Kl, models[1].K_lin) and np.allclose(Ka, models[1].K_ang)
                for H in HOME_HORIZONS:
                    add(ds, proto, "ref_" + models[0].name, H, "rmse12_raw", models[0].m.multistep_rmse(Xte, Ute, H=H))
                    m = len(Xte) if (H < 100 or ref_h100_starts is None) else ref_h100_starts + H
                    tag = "" if m == len(Xte) else f"_first{m - H}"
                    tic = time.perf_counter()
                    add(ds, proto, "ref_di_like_ls", H, "rmse12_raw" + tag,
                        ns["multistep_rmse_endpoint_di"](Xte[:m], Ute[:m], H, DT, Kl, Ka))
                    add(ds, proto, "ref_fossen_vonbenzon_untuned", H, "rmse12_raw" + tag,
                        ns["multistep_rmse_endpoint_physics"](Xte[:m], Ute[:m], H, DT))
                    if tag:
                        for mdl in models[1:3]:
                            add(ds, proto, mdl.name, H, "rmse12_raw" + tag,
                                rmse(endpoint_errors(mdl, Xte[:m], Ute[:m], H)))
                    print(f"  ref {ds}/{proto} H={H} done {time.perf_counter() - tic:.0f}s", flush=True)
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "model", "horizon", "metric", "value"])
        w.writeheader()
        w.writerows(rows)
    return rows, notes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", required=True, help="clone of github.com/ViktorNfa/bluerov2_dynamics (with LFS)")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results/d2_baselines.csv"))
    ap.add_argument("--ref", action="store_true", help="also run the authors' own (slow, per-sample) evaluators")
    ap.add_argument("--ref-h100-starts", type=int, default=None, help="limit the slow H=100 reference to N starts")
    ap.add_argument("--protocols", nargs="+", default=list(PROTOCOLS), choices=list(PROTOCOLS))
    ap.add_argument("--old-csv", default=None, help="manual-bag koopman_dataset_50Hz.csv from repo commit 44817d4 "
                    "(git show), to check the nan_mode='hold' rebuild")
    a = ap.parse_args(argv)
    _, notes = run(a.repo, a.datasets, a.out, a.protocols, a.ref, a.ref_h100_starts, a.old_csv)
    print("\n".join(notes))


if __name__ == "__main__":
    sys.exit(main())
