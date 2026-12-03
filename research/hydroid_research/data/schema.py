"""One common log schema for every data pathway (autonomous runs, manual driving, existing logs).

A ``VehicleLog`` is a set of independently timed ``Stream``s on one shared clock (seconds). Streams are kept at their
native rates: resampling hides jitter, gaps and latency, and qualification (hydroid_research.data.quality) needs to see them.

Conventions (every loader must convert to these, and say in ``meta`` what it converted from):
  body frame  FRD (x forward, y starboard, z down); body rates p, q, r about FRD axes (rad/s).
  attitude    roll, pitch, yaw (ZYX Euler, rad) of FRD body relative to a local NED-like level frame.
  world frame whatever the ground-truth system uses; ``meta["frames"]["world"]`` says which (axes, z up/down).
  thrust      never stored as force: commands are stored as given (PWM in us or normalised [-1, 1]); thrust needs a
              thruster map (hydroid_research.data.t200) and ``meta["thrusters"]`` geometry.

Standard stream names and fields (all optional except ``cmd``):
  cmd       u (N, n_thr)                       per-thruster command; meta["cmd_kind"] in {"pwm_us", "normalized"}
  pilot     axes (N, k)                        pilot/joystick inputs, names in meta["pilot_axes"]
  mode      flags (N, k)                       autopilot mode flags, names in meta["mode_flags"]
  battery   voltage (N,)                       V
  imu       acc (N, 3), gyro (N, 3)            m/s^2, rad/s, body FRD
  attitude  rpy (N, 3) [, rates (N, 3)]        rad, rad/s (onboard estimate: may drift in yaw)
  depth     depth (N,)                         m, positive down (onboard pressure)
  gt_pose   pos (N, 3), yaw (N,)               m (world), rad (heading consistent with attitude yaw)
  gt_vel    lin_body (N, 3) [, lin_world, ang_body]   m/s, rad/s (ground truth, e.g. motion capture)
  tether    tension (N,) [, f_h, f_v]          N
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

STANDARD_STREAMS = ("cmd", "pilot", "mode", "battery", "imu", "attitude", "depth", "gt_pose", "gt_vel", "tether")
REQUIRED_META = ("dataset", "run", "vehicle", "n_thrusters", "cmd_kind", "frames", "licence", "source")


@dataclass
class Stream:
    t: np.ndarray
    data: dict = field(default_factory=dict)
    units: dict = field(default_factory=dict)

    def __post_init__(self):
        self.t = np.asarray(self.t, dtype=float)
        for k, v in self.data.items():
            v = np.asarray(v)
            if v.shape[0] != self.t.shape[0]:
                raise ValueError(f"field {k}: {v.shape[0]} rows, t has {self.t.shape[0]}")
            self.data[k] = v

    def __getitem__(self, k):
        return self.data[k]

    @property
    def rate_hz(self) -> float:
        d = np.diff(self.t)
        return float(1.0 / np.median(d)) if d.size else float("nan")


@dataclass
class VehicleLog:
    meta: dict
    streams: dict

    def __contains__(self, name):
        return name in self.streams

    def __getitem__(self, name) -> Stream:
        return self.streams[name]

    @property
    def t_span(self):
        t0 = max(s.t[0] for s in self.streams.values() if s.t.size)
        t1 = min(s.t[-1] for s in self.streams.values() if s.t.size)
        return t0, t1

    def interp(self, name, fld, t, hold=False, angle=False):
        """Value of stream field at times t (linear, or zero-order hold for commands; angles unwrapped)."""
        s = self.streams[name]
        y = np.asarray(s.data[fld], dtype=float)
        y2 = y.reshape(len(s.t), -1)
        if angle:
            y2 = np.unwrap(y2, axis=0)
        if hold:
            idx = np.clip(np.searchsorted(s.t, t, side="right") - 1, 0, len(s.t) - 1)
            out = y2[idx]
        else:
            out = np.column_stack([np.interp(t, s.t, y2[:, j]) for j in range(y2.shape[1])])
        return out.reshape((len(t),) + y.shape[1:])

    def validate(self):
        miss = [k for k in REQUIRED_META if k not in self.meta]
        if miss:
            raise ValueError(f"meta missing {miss}")
        if "cmd" not in self.streams:
            raise ValueError("log has no cmd stream")
        u = self.streams["cmd"]["u"]
        if u.ndim != 2 or u.shape[1] != self.meta["n_thrusters"]:
            raise ValueError(f"cmd.u shape {u.shape} vs n_thrusters {self.meta['n_thrusters']}")
        if self.meta["cmd_kind"] not in ("pwm_us", "normalized"):
            raise ValueError("cmd_kind")
        for n, s in self.streams.items():
            if s.t.size > 1 and np.any(np.diff(s.t) < 0):
                raise ValueError(f"stream {n}: time not sorted")
        return True

    # ---------------------------------------------------------------- persistence (compressed npz)
    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrs = {"__meta__": np.array(json.dumps(self.meta)),
                "__units__": np.array(json.dumps({n: s.units for n, s in self.streams.items()}))}
        for n, s in self.streams.items():
            arrs[f"{n}/t"] = s.t
            for k, v in s.data.items():
                arrs[f"{n}/{k}"] = v
        np.savez_compressed(path, **arrs)
        return path

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["__meta__"]))
            units = json.loads(str(z["__units__"]))
            streams = {}
            for key in z.files:
                if key.startswith("__") or not key.endswith("/t"):
                    continue
                n = key[:-2]
                data = {k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(n + "/") and k != key}
                streams[n] = Stream(z[key], data, units.get(n, {}))
        return cls(meta, streams)
