"""Shared helpers for the external-dataset loaders (lab.data.catalog): VehicleSpec construction with every assumed
value recorded, vectorised attitude conversions, and Log clipping/saving.

A spec built here carries ``spec.prior['assumed']``: {field: 'ASSUMED: <value> (<source or reasoning>)'} for every
value not given by the dataset's documentation or paper. A learned prior must treat those fields as unknown, not as
labels (G1/G2: read ``assumed`` before using a spec as context).
"""
from __future__ import annotations

import numpy as np

from hydroid.describe.spec import Thruster, VehicleSpec
from hydroid.log import Log, Stream


def box_inertia(mass, L, B, H):
    """Solid-box inertia (kg m^2, diag FRD) as an ASSUMED stand-in when the dataset gives none."""
    return np.diag([mass * (B * B + H * H) / 12, mass * (L * L + H * H) / 12, mass * (L * L + B * B) / 12])


def cylinder_inertia(mass, L, D):
    r2 = (D / 2) ** 2
    return np.diag([mass * r2 / 2, mass * (3 * r2 + L * L) / 12, mass * (3 * r2 + L * L) / 12])


def thruster(name, pos, d, kf, kr=None, deadband=0.0, lag=0.05, steer=None, table=None):
    d = np.asarray(d, float)
    return Thruster(name, np.asarray(pos, float), d / np.linalg.norm(d), float(kf), float(kf if kr is None else kr),
                    float(deadband), float(lag), table, steer)


def make_spec(name, hull, mass, inertia, thrusters, *, source, assumed=None, surfaces=None, slender=False,
              hull_box=None, arena=None, top_speed=None, extra=None):
    prior = {'assumed': dict(assumed or {})}
    if top_speed is not None:
        prior['top_speed'] = float(top_speed)
    prior.update(extra or {})
    return VehicleSpec(name=name, hull=hull, mass=float(mass), inertia=np.asarray(inertia, float),
                       thrusters=list(thrusters), arena=dict(arena or {}), prior=prior, source=source,
                       surfaces=list(surfaces or []), slender=bool(slender), hull_box=hull_box)


def quat_wxyz_to_rpy(q):
    """(N, 4) Hamilton w x y z (body FRD -> NED) -> (N, 3) ZYX roll, pitch, yaw."""
    q = np.asarray(q, float)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    r = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    p = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    yw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.column_stack([r, p, yw])


def rpy_to_R(rpy):
    """(N, 3) ZYX Euler -> (N, 3, 3) R_nb (body -> world)."""
    ph, th, ps = rpy[:, 0], rpy[:, 1], rpy[:, 2]
    c1, s1, c2, s2, c3, s3 = np.cos(ph), np.sin(ph), np.cos(th), np.sin(th), np.cos(ps), np.sin(ps)
    R = np.empty((len(ph), 3, 3))
    R[:, 0, 0] = c3 * c2
    R[:, 0, 1] = -s3 * c1 + c3 * s2 * s1
    R[:, 0, 2] = s3 * s1 + c3 * c1 * s2
    R[:, 1, 0] = s3 * c2
    R[:, 1, 1] = c3 * c1 + s1 * s2 * s3
    R[:, 1, 2] = -c3 * s1 + s2 * s3 * c1
    R[:, 2, 0] = -s2
    R[:, 2, 1] = c2 * s1
    R[:, 2, 2] = c2 * c1
    return R


def world_to_body(rpy, v_world):
    return np.einsum('nji,nj->ni', rpy_to_R(rpy), v_world)


def interp_angles(t_new, t, a):
    a = np.unwrap(np.asarray(a, float), axis=0)
    out = np.column_stack([np.interp(t_new, t, a[:, j]) for j in range(a.shape[1])])
    return (out + np.pi) % (2 * np.pi) - np.pi


def pose_twist(t, pos, rpy, smooth_s=0.2):
    """Body twist from pose by central differences over +-smooth_s/2 (no velocity truth: the log has pose only)."""
    t = np.asarray(t, float)
    dt = np.median(np.diff(t)) if len(t) > 1 else 1.0
    k = max(1, int(round(smooth_s / 2 / dt)))
    n = len(t)
    i0, i1 = np.clip(np.arange(n) - k, 0, n - 1), np.clip(np.arange(n) + k, 0, n - 1)
    span = np.maximum(t[i1] - t[i0], 1e-9)[:, None]
    vw = (pos[i1] - pos[i0]) / span
    eu = np.unwrap(rpy, axis=0)
    deu = (eu[i1] - eu[i0]) / span
    lin = world_to_body(rpy, vw)
    ph, th = rpy[:, 0], rpy[:, 1]
    p = deu[:, 0] - np.sin(th) * deu[:, 2]
    q = np.cos(ph) * deu[:, 1] + np.sin(ph) * np.cos(th) * deu[:, 2]
    r = -np.sin(ph) * deu[:, 1] + np.cos(ph) * np.cos(th) * deu[:, 2]
    return lin, np.column_stack([p, q, r])


def clip(log, t0, t1):
    out = Log(dict(log.meta), {})
    for n, s in log.streams.items():
        k = (s.t >= t0) & (s.t <= t1)
        if k.sum() >= 1:
            out.streams[n] = Stream(s.t[k], {f: v[k] for f, v in s.data.items()})
    return out


def rates(log):
    """{stream: median rate Hz}."""
    out = {}
    for n, s in log.streams.items():
        d = np.diff(s.t)
        d = d[d > 0]
        out[n] = float(1.0 / np.median(d)) if d.size else float('nan')
    return out


def sort_streams(log):
    """Sort every stream of a Log by time (stable) and drop repeated stamps, in place; notes what changed."""
    from hydroid.log import Stream
    for n, st in list(log.streams.items()):
        if st.t.size > 1 and np.any(np.diff(st.t) <= 0):
            o = np.argsort(st.t, kind='stable')
            t = st.t[o]
            k = np.r_[True, np.diff(t) > 0]
            log.streams[n] = Stream(t[k], {f: np.asarray(v)[o][k] for f, v in st.data.items()})
            log.meta.setdefault('notes', []).append(f'{n}: sorted by time, {int((~k).sum())} repeated stamps dropped')
    return log
