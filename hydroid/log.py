"""One log format for every pathway (hydroid driving, a person driving, an existing bag): named streams, each with
its own timestamps on one clock (s). Streams stay at their native rates; resampling happens in hydroid.est.dataset.

Frames: body FRD, world NED-like (x north, y east, yaw clockwise from above), as in hydroid.model. Loaders from ROS
(REP-103 FLU/ENU) convert once at the boundary (hydroid.ros.convert).

Streams (all optional except odom):
  odom      pos (N,3) world m; rpy (N,3) rad; lin (N,3) body m/s; ang (N,3) body rad/s
  thrusters a (N,n)   per-thruster command in [-1, 1] as the thrusters were told (after the vehicle's mixer)
  body      e (N,6)   body effort in [-1, 1], axes X Y Z K M N (what was asked of the vehicle's mixer)
  pilot     axes (N,k) raw stick/joystick input (meta: pilot map)
  depth     z (N,)    m, positive down
  imu       acc (N,3), gyro (N,3)
  battery   v (N,)    V
  marks     id (N,)   segment id of the manoeuvre running at that time (-1 = none); meta['segments'] describes them
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Stream:
    t: np.ndarray
    data: dict = field(default_factory=dict)

    def __post_init__(self):
        self.t = np.asarray(self.t, dtype=float)
        for k, v in list(self.data.items()):
            v = np.asarray(v)
            if v.shape[0] != self.t.shape[0]:
                raise ValueError(f'field {k}: {v.shape[0]} rows, t has {self.t.shape[0]}')
            self.data[k] = v

    def __getitem__(self, k):
        return self.data[k]


@dataclass
class Log:
    meta: dict = field(default_factory=dict)
    streams: dict = field(default_factory=dict)

    def __contains__(self, name):
        return name in self.streams and self.streams[name].t.size > 0

    def __getitem__(self, name) -> Stream:
        return self.streams[name]

    def span(self):
        """The odometry's time range (sparse streams, e.g. commands that exist only during some manoeuvres, must
        not narrow it); without odometry, the intersection of all streams."""
        if 'odom' in self:
            t = self.streams['odom'].t
            return float(t[0]), float(t[-1])
        ts = [s.t for s in self.streams.values() if s.t.size]
        return (max(t[0] for t in ts), min(t[-1] for t in ts)) if ts else (0.0, 0.0)

    def interp(self, name, fld, t, hold=False, angle=False):
        """Field at times t: linear, or zero-order hold (commands); angles unwrapped first."""
        s = self.streams[name]
        y = np.asarray(s.data[fld], dtype=float)
        y2 = y.reshape(len(s.t), -1)
        if angle:
            y2 = np.unwrap(y2, axis=0)
        if hold:
            idx = np.clip(np.searchsorted(s.t, t, side='right') - 1, 0, len(s.t) - 1)
            out = y2[idx]
        else:
            out = np.column_stack([np.interp(t, s.t, y2[:, j]) for j in range(y2.shape[1])])
        return out.reshape((len(t),) + y.shape[1:])

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrs = {'__meta__': np.array(json.dumps(self.meta, default=_json))}
        for n, s in self.streams.items():
            arrs[f'{n}/t'] = s.t
            for k, v in s.data.items():
                arrs[f'{n}/{k}'] = v
        np.savez_compressed(path, **arrs)
        return path

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z['__meta__']))
            streams = {}
            for key in z.files:
                if key.startswith('__') or not key.endswith('/t'):
                    continue
                n = key[:-2]
                streams[n] = Stream(z[key], {k.split('/', 1)[1]: z[k] for k in z.files
                                             if k.startswith(n + '/') and k != key})
        return cls(meta, streams)


class Recorder:
    """Appends samples per stream; ``log()`` freezes them into a Log."""

    def __init__(self, meta=None):
        self.meta = dict(meta or {})
        self._t, self._d = {}, {}

    def add(self, name, t, **fields):
        self._t.setdefault(name, []).append(float(t))
        d = self._d.setdefault(name, {})
        for k, v in fields.items():
            d.setdefault(k, []).append(np.asarray(v, dtype=float))

    def log(self):
        return Log(dict(self.meta), {n: Stream(np.array(t), {k: np.array(v) for k, v in self._d[n].items()})
                                     for n, t in self._t.items()})


def _json(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))
