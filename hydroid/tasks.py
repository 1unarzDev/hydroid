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


def _minjerk(t, t0, T):
    s = np.clip((t - t0) / T, 0, 1)
    pos = 10 * s**3 - 15 * s**4 + 6 * s**5
    vel = (30 * s**2 - 60 * s**3 + 30 * s**4) / T
    acc = (60 * s - 180 * s**2 + 120 * s**3) / T**2
    return pos, vel, acc


def _current(t, mag, ang=np.pi / 6, gust=0.3, period=20.0):
    m = mag * (1 + gust * np.sin(2 * np.pi * t / period))
    return np.stack([m * np.cos(ang), m * np.sin(ang)], 1)


def thr_tasks(v):
    L, W = v.arena
    U, Ud = v.speeds["pool"], v.speeds["deploy"]
    out = {}
    # station keeping under current
    t = np.arange(0, 40, DT_C)
    ref = np.zeros((len(t), 9))
    out["station"] = dict(ref=ref, cur=_current(t, 0.5 * U), x0=np.zeros(6), env="in")
    # pose step (min-jerk) to (0.2L, 0.15W, 90 deg)
    t = np.arange(0, 25, DT_C)
    tgt = np.array([0.2 * L, 0.15 * W, np.pi / 2])
    pos, vel, acc = _minjerk(t, 1.0, 6.0)
    ref = np.concatenate([pos[:, None] * tgt, vel[:, None] * tgt, acc[:, None] * tgt], 1)
    out["step"] = dict(ref=ref, cur=_current(t, 0.15 * U), x0=np.zeros(6), env="in")
    # figure eight (lemniscate of Gerono) at about pool speed, heading along the path
    A = 0.3 * L
    w = U / (1.2 * A)
    t = np.arange(0, 2 * np.pi / w * 1.05, DT_C)
    x, y = A * np.sin(w * t), 0.5 * A * np.sin(2 * w * t)
    xd, yd = A * w * np.cos(w * t), A * w * np.cos(2 * w * t)
    xdd, ydd = -A * w * w * np.sin(w * t), -2 * A * w * w * np.sin(2 * w * t)
    psi = np.unwrap(np.arctan2(yd, xd))
    psid = (xd * ydd - yd * xdd) / (xd**2 + yd**2)
    psidd = np.gradient(psid, DT_C)
    ref = np.stack([x, y, psi, xd, yd, psid, xdd, ydd, psidd], 1)
    x0 = np.array([0, 0, psi[0], np.hypot(xd[0], yd[0]), 0, psid[0]])
    out["eight"] = dict(ref=ref, cur=_current(t, 0.3 * U), x0=x0, env="in")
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
    out["line_fast"] = dict(ref=ref, cur=_current(t, 0.3 * U), x0=np.array([0, 0, 0, Ud, 0, 0]), env="ex")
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
    out["heading"] = dict(ref=ref, cur=_current(t, 0.1 * U), x0=np.array([0, 0, 0, U, 0, 0]), env="in")
    t = np.arange(0, 20, DT_C)
    pp, vv, aa = _minjerk(t, 2.0, 4.0)
    ref = np.zeros((len(t), 9))
    ref[:, 3], ref[:, 4] = U + 0.4 * U * pp, 0.4 * U * vv
    out["speed"] = dict(ref=ref, cur=_current(t, 0.1 * U), x0=np.array([0, 0, 0, U, 0, 0]), env="in")
    t = np.arange(0, 25, DT_C)
    ref = np.zeros((len(t), 9))
    ref[:, 3], ref[:, 5], ref[:, 6] = U, 2.0, 1.0
    out["line"] = dict(ref=ref, cur=_current(t, 0.15 * U), x0=np.array([0, 0, 0, U, 0, 0]), env="in")
    t = np.arange(0, 30, DT_C)
    ref = np.zeros((len(t), 9))
    ref[:, 3], ref[:, 5], ref[:, 6] = Ud, 4.0, 1.0
    out["line_fast"] = dict(ref=ref, cur=_current(t, 0.15 * U), x0=np.array([0, 0, 0, Ud, 0, 0]), env="ex")
    for k in out:
        out[k]["sp"], out[k]["spsi"], out[k]["su"] = 0.2, np.deg2rad(5), 0.05 * U
    return out


def tasks_for(v):
    return thr_tasks(v) if v.kind == "thr" else fin_tasks(v)
