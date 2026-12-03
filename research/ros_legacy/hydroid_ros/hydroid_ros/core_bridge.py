"""Pure-Python bridge between hydroid_research.core.ModelCard and ROS 2 (no rclpy import; unit-testable without ROS).

- ``load_card(path)``: JSON or YAML card.
- ``flatten_params(card)``: [(dotted name, value)] from ModelCard.ros_params (scalars / homogeneous 1-D arrays).
- ``predict_request(card, x0, u_flat, dt, volt)``: the /hydroid/predict service body as plain data.
"""
from __future__ import annotations

import numpy as np


def load_card(path):
    from hydroid_research.core.card import ModelCard
    return ModelCard.load(path)


def flatten_params(card, prefix="", level=0.95):
    out = []

    def walk(d, pre):
        for k, v in d.items():
            name = f"{pre}.{k}" if pre else k
            if isinstance(v, dict):
                walk(v, name)
            else:
                out.append((name, v))
    walk(card.ros_params(level), prefix)
    return out


def predict_request(card, x0, u_flat, dt, volt=None):
    """x0: 6 planar states (or 6 + n_act with actuator lag); u_flat: T * n_in inputs row-major. Returns dict(x (flat,
    row-major (T+1) x nx), in_envelope (T,), flags, ok, message). Never raises on bad input: ok=False + message."""
    try:
        x0 = np.asarray(x0, float)
        u = np.asarray(u_flat, float)
        n_in = card.n_in
        if u.size % n_in:
            return dict(x=[], in_envelope=[], flags=[], ok=False, message=f"len(u)={u.size} not a multiple of {n_in}")
        if dt <= 0:
            return dict(x=[], in_envelope=[], flags=[], ok=False, message="dt must be > 0")
        aug = x0.size == 6 + card.vehicle.n_act and x0.size != 6
        if x0.size != 6 and not aug:
            return dict(x=[], in_envelope=[], flags=[], ok=False, message=f"x0 has {x0.size} entries, expected 6")
        U = u.reshape(-1, n_in)
        r = card.predict(x0, U, dt, volt=None if (volt is None or volt <= 0) else float(volt), include_actuator=aug)
        return dict(x=r["x"].ravel().tolist(), in_envelope=[bool(b) for b in r["in_envelope"]],
                    flags=list(r["flags"]), ok=True,
                    message="ok" if all(r["in_envelope"]) else "EXTRAPOLATION: prediction leaves the validity envelope")
    except Exception as e:                                   # noqa: BLE001 - service must answer
        return dict(x=[], in_envelope=[], flags=[], ok=False, message=f"{type(e).__name__}: {e}")
