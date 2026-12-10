"""Synthetic, kinematically exact 6-DOF truth records for sensor tests (stand-in for the plant's truth record).

Position and Euler angles are analytic functions of time; velocities and accelerations come from central differences
of those functions with a tiny step (error ~1e-8), so specific force, body rates and lever-arm terms are consistent.
"""
from __future__ import annotations

import numpy as np

from world.sensors import G, R_to_quat, rpy_to_R

H = 1e-4


def _motion(kind, seed, z0):
    rng = np.random.default_rng(seed)
    if kind == 'still':
        return (lambda t: np.column_stack([0 * t, 0 * t, z0 + 0 * t]),
                lambda t: np.column_stack([0 * t, 0 * t, 0.3 + 0 * t]))
    if kind == 'spin':
        return (lambda t: np.column_stack([0 * t, 0 * t, z0 + 0 * t]),
                lambda t: np.column_stack([0 * t, 0 * t, 2.0 * t]))
    if kind in ('wander', 'surface'):
        A = rng.uniform(1.0, 2.5, (2, 3))
        Tp = rng.uniform(15, 40, (2, 3))
        ph = rng.uniform(0, 2 * np.pi, (2, 3))
        zA = 0.0 if kind == 'surface' else 0.3
        att = 0.0 if kind == 'surface' else 0.06

        def pos(t):
            x = sum(A[0, k] * np.sin(2 * np.pi * t / Tp[0, k] + ph[0, k]) for k in range(3))
            y = sum(A[1, k] * np.sin(2 * np.pi * t / Tp[1, k] + ph[1, k]) for k in range(3))
            z = z0 + zA * np.sin(2 * np.pi * t / 17.0)
            return np.column_stack([x, y, z])

        def eul(t):
            return np.column_stack([att * np.sin(2 * np.pi * t / 5.0), att * np.sin(2 * np.pi * t / 7.0 + 1),
                                    1.2 * np.sin(2 * np.pi * t / 30.0) + 0.4 * np.sin(2 * np.pi * t / 11.0)])
        return pos, eul
    raise ValueError(kind)


def _body(pos, eul, t):
    pd = (pos(t + H) - pos(t - H)) / (2 * H)
    e = eul(t)
    ed = (eul(t + H) - eul(t - H)) / (2 * H)
    R = rpy_to_R(e)
    v = np.einsum('nji,nj->ni', R, pd)
    r_, p_ = e[:, 0], e[:, 1]
    w = np.column_stack([ed[:, 0] - np.sin(p_) * ed[:, 2],
                         np.cos(r_) * ed[:, 1] + np.sin(r_) * np.cos(p_) * ed[:, 2],
                         -np.sin(r_) * ed[:, 1] + np.cos(r_) * np.cos(p_) * ed[:, 2]])
    return R, v, w


def trajectory(T=60.0, dt=0.005, kind='wander', seed=0, z0=1.0, volt=16.0):
    """Truth record dict with world/README.md 'Truth record' field names (a subset): t, pos, q (w,x,y,z), nu (6),
    nu_dot (6), vel_n, f, thrust, volt, contact, depth, surface_z.
    kinds: still, spin (2 rad/s yaw in place), wander (6-DOF), surface (planar, z = 0)."""
    if kind == 'surface':
        z0 = 0.0
    pos, eul = _motion(kind, seed, z0)
    t = np.arange(0.0, T + dt / 2, dt)
    p = pos(t)
    R, v, w = _body(pos, eul, t)
    _, v1, w1 = _body(pos, eul, t + H)
    _, v0, w0 = _body(pos, eul, t - H)
    vd = (v1 - v0) / (2 * H)
    wd = (w1 - w0) / (2 * H)
    pdd = (pos(t + H) - 2 * p + pos(t - H)) / H ** 2
    f = np.einsum('nji,nj->ni', R, pdd - np.array([0.0, 0.0, G]))
    thrust = np.column_stack([np.abs(vd).sum(axis=1)] * 4) * 5.0
    n = len(t)
    return {'t': t, 'pos': p, 'q': R_to_quat(R), 'nu': np.column_stack([v, w]), 'nu_dot': np.column_stack([vd, wd]),
            'vel_n': np.einsum('nij,nj->ni', R, v), 'f': f, 'thrust': thrust, 'volt': volt - 0.01 * t,
            'contact': np.zeros(n), 'depth': p[:, 2], 'surface_z': np.zeros(n)}


def commands(T=60.0, rate=20.0, n=4, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, T, 1.0 / rate)
    a = np.clip(np.repeat(rng.uniform(-0.6, 0.6, (int(T / 2) + 1, n)), int(2 * rate), axis=0)[:len(t)], -1, 1)
    return {'t': t, 'thrusters': a, 'body': np.column_stack([a[:, 0], a[:, 1], 0 * t, 0 * t, 0 * t, a[:, 2]]),
            'marks': np.where(t > 5, 0, -1), 'segments': [{'id': 0, 'kind': 'random'}]}
