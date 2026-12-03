"""Readiness tasks (control suite) for the planar MVEs. In-envelope tasks fit inside the vehicle's pool at pool speed;
extrapolation tasks run at deployment speed in open water.

A task returns arrays at the control rate DT_C:
  thr vehicles: ref (T, 9) = [x, y, psi, xd, yd, psid, xdd, ydd, psidd] in the world frame
  fin vehicles: ref (T, 9) = [psi_d, psid_dot, psid_ddot, u_d, u_d_dot, y_line, los(0/1), 0, 0]
  cur (T, 2) current in the world frame; x0 (6,) initial state; weights for the cost.
"""
from __future__ import annotations

import numpy as np

DT_C = 0.1        # control period (s)
SUB = 5           # truth substeps per control period (dt = 0.02 s)
EIGHT_FRAC = 0.6  # fraction of the lemniscate period run by "eight" (1.05 in the draft; 0.6 = one lobe + the
                  # crossing, both turn directions; MVE-Q1 proposal, keeps MPC evaluation affordable)
ENVELOPE_INFEASIBLE = {"rov": ["line_fast"]}   # ~77 N surge thrust vs ~155 N drag at 1.0 m/s (INFRA-F1-3DOF)


def _minjerk(t, t0, T):
    s = np.clip((t - t0) / T, 0, 1)
    pos = 10 * s**3 - 15 * s**4 + 6 * s**5
    vel = (30 * s**2 - 60 * s**3 + 30 * s**4) / T
    acc = (60 * s - 180 * s**2 + 120 * s**3) / T**2
    return pos, vel, acc


def _current(t, mag, ang=np.pi / 6, gust=0.3, period=20.0, phase=0.0):
    m = mag * (1 + gust * np.sin(2 * np.pi * t / period + phase))
    return np.stack([m * np.cos(ang), m * np.sin(ang)], 1)


# sensor noise std of the state the controller sees: x, y (m), psi (rad), u, v (m/s), r (rad/s); DVL/USBL + AHRS class
SENSOR_STD = np.array([0.02, 0.02, 0.01, 0.01, 0.01, 0.005])


def variant(task, seed, noise_scale=1.0):
    """A disturbance/noise realisation of a task: current magnitude x U(0.7, 1.3), direction U(0, 2 pi), gust phase
    U(0, 2 pi), and white sensor noise on the controller's state (SENSOR_STD * noise_scale). Returns a new dict with
    'cur' replaced and 'noise' (T, 6) added. Seed 0.. are evaluation seeds by convention; tuning uses 1000+."""
    rng = np.random.default_rng(seed)
    T = len(task["ref"])
    t = np.arange(T) * DT_C
    cur = _current(t, task["cur_mag"] * rng.uniform(0.7, 1.3), rng.uniform(0, 2 * np.pi), phase=rng.uniform(0, 2 * np.pi))
    if "cur_shape" in task:          # GENX-TASKS gx_station: current step (time profile x the drawn current)
        cur = cur * np.asarray(task["cur_shape"])[:, None]
    out = dict(task)
    out["cur"] = cur
    out["noise"] = rng.normal(size=(T, 6)) * SENSOR_STD * noise_scale
    out["seed"] = seed
    return out


def thr_tasks(v):
    L, W = v.arena
    U, Ud = v.speeds["pool"], v.speeds["deploy"]
    out = {}
    # station keeping under current
    t = np.arange(0, 40, DT_C)
    ref = np.zeros((len(t), 9))
    out["station"] = dict(ref=ref, cur=_current(t, 0.5 * U), x0=np.zeros(6), env="in", cur_mag=0.5 * U)
    # pose step (min-jerk) to (0.2L, 0.15W, 90 deg)
    tgt = np.array([0.2 * L, 0.15 * W, np.pi / 2])
    # min-jerk peak speed is 1.875 D / T: size the move so it does not exceed pool speed (the draft's 6 s move asked
    # the ROV for 1.26 m/s, ~2x its top speed; MVE-Q1)
    T_mv = max(6.0, 1.875 * np.hypot(tgt[0], tgt[1]) / U)
    t = np.arange(0, T_mv + 12.0, DT_C)
    pos, vel, acc = _minjerk(t, 1.0, T_mv)
    ref = np.concatenate([pos[:, None] * tgt, vel[:, None] * tgt, acc[:, None] * tgt], 1)
    out["step"] = dict(ref=ref, cur=_current(t, 0.15 * U), x0=np.zeros(6), env="in", cur_mag=0.15 * U)
    # figure eight (lemniscate of Gerono) at about pool speed, heading along the path
    A = 0.3 * L
    w = U / (1.2 * A)
    t = np.arange(0, 2 * np.pi / w * EIGHT_FRAC, DT_C)
    x, y = A * np.sin(w * t), 0.5 * A * np.sin(2 * w * t)
    xd, yd = A * w * np.cos(w * t), A * w * np.cos(2 * w * t)
    xdd, ydd = -A * w * w * np.sin(w * t), -2 * A * w * w * np.sin(2 * w * t)
    psi = np.unwrap(np.arctan2(yd, xd))
    psid = (xd * ydd - yd * xdd) / (xd**2 + yd**2)
    psidd = np.gradient(psid, DT_C)
    ref = np.stack([x, y, psi, xd, yd, psid, xdd, ydd, psidd], 1)
    x0 = np.array([0, 0, psi[0], np.hypot(xd[0], yd[0]), 0, psid[0]])
    out["eight"] = dict(ref=ref, cur=_current(t, 0.3 * U), x0=x0, env="in", cur_mag=0.3 * U)
    # extrapolation: line at deployment speed, quarter turn of radius 6 Ud s, then line
    Rt = 6.0 * Ud
    t = np.arange(0, 40, DT_C)
    t1, t2 = 12.0, 12.0 + (np.pi / 2 * Rt) / Ud
    ref = np.zeros((len(t), 9))
    for i, ti in enumerate(t):
        if ti < t1:
            ref[i] = [Ud * ti, 0, 0, Ud, 0, 0, 0, 0, 0]
        elif ti < t2:
            th = (ti - t1) * Ud / Rt
            ref[i] = [Ud * t1 + Rt * np.sin(th), Rt * (1 - np.cos(th)), th,
                      Ud * np.cos(th), Ud * np.sin(th), Ud / Rt,
                      -Ud**2 / Rt * np.sin(th), Ud**2 / Rt * np.cos(th), 0]
        else:
            s = (ti - t2) * Ud
            ref[i] = [Ud * t1 + Rt, Rt + s, np.pi / 2, 0, Ud, 0, 0, 0, 0]
    out["line_fast"] = dict(ref=ref, cur=_current(t, 0.3 * U), x0=np.array([0, 0, 0, Ud, 0, 0]), env="ex", cur_mag=0.3 * U)
    for k in out:
        out[k]["sp"], out[k]["spsi"] = 0.1 * max(U, 0.3), 0.1
    return out


def fin_tasks(v):
    U, Ud = v.speeds["pool"], v.speeds["deploy"]
    out = {}
    t = np.arange(0, 24, DT_C)
    p1, v1, a1 = _minjerk(t, 2.0, 3.0)
    p2, v2, a2 = _minjerk(t, 12.0, 3.0)
    amp = np.deg2rad(30)
    ref = np.zeros((len(t), 9))
    ref[:, 0], ref[:, 1], ref[:, 2] = amp * (p1 - 2 * p2), amp * (v1 - 2 * v2), amp * (a1 - 2 * a2)
    ref[:, 3] = U
    out["heading"] = dict(ref=ref, cur=_current(t, 0.1 * U), x0=np.array([0, 0, 0, U, 0, 0]), env="in", cur_mag=0.1 * U)
    t = np.arange(0, 20, DT_C)
    pp, vv, aa = _minjerk(t, 2.0, 4.0)
    ref = np.zeros((len(t), 9))
    ref[:, 3], ref[:, 4] = U + 0.4 * U * pp, 0.4 * U * vv
    out["speed"] = dict(ref=ref, cur=_current(t, 0.1 * U), x0=np.array([0, 0, 0, U, 0, 0]), env="in", cur_mag=0.1 * U)
    t = np.arange(0, 25, DT_C)
    ref = np.zeros((len(t), 9))
    ref[:, 3], ref[:, 5], ref[:, 6] = U, 2.0, 1.0
    out["line"] = dict(ref=ref, cur=_current(t, 0.15 * U), x0=np.array([0, 0, 0, U, 0, 0]), env="in", cur_mag=0.15 * U)
    t = np.arange(0, 30, DT_C)
    ref = np.zeros((len(t), 9))
    ref[:, 3], ref[:, 5], ref[:, 6] = Ud, 4.0, 1.0
    out["line_fast"] = dict(ref=ref, cur=_current(t, 0.15 * U), x0=np.array([0, 0, 0, Ud, 0, 0]), env="ex", cur_mag=0.15 * U)
    for k in out:
        out[k]["sp"], out[k]["spsi"], out[k]["su"] = 0.2, np.deg2rad(5), 0.05 * U
    return out


def tasks_for(v):
    return thr_tasks(v) if v.kind == "thr" else fin_tasks(v)


def get_task(v, tname):
    """Task by name: the legacy suite of tasks_for(v), else a GEN-X generic task (hydroid_research.tasks_generic, gx_*)."""
    legacy = tasks_for(v)
    if tname in legacy:
        return legacy[tname]
    from .tasks_generic import generic_tasks, is_generic
    if is_generic(tname):
        return generic_tasks(v)[tname]
    raise KeyError(f"unknown task {tname!r} for {v.name}")
