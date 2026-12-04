"""The vehicle description: a URDF plus a short sidecar (``hydroid.yaml``) for what URDF cannot say.

    name: my_boat
    urdf: my_boat.urdf               # or .xacro (needs the xacro tool); relative to this file
    root: base_link                  # optional: the body link when the tree starts at a footprint/world link
    hull: surface                    # surface | submerged (submerged adds the vertical channel)
    thrusters:
      match: '*_thruster_link'       # or links: [FL_thruster_link, ...] (the order of per-thruster arrays)
      axis: [1, 0, 0]                # thrust direction in the thruster link frame for a forward command
      kf: 51.5                       # N at full forward; or curve: t200 (with voltage: 16)
      kr: 40.2                       # N at full reverse
      deadband: 0.0                  # command fraction with no thrust
      per: {RL_thruster_link: {axis: [-1, 0, 0]}}   # optional per-link overrides
    io:                              # the two-topic contract; see hydroid.ros.vehicle (checked strictly)
      command: /cmd_vel_effort
      odom: /odom/local
      sink: twist                    # where commands go: twist | thrusters | tether | mavros_rc (hydroid.io.sinks)
    arena: {x: 20, y: 10, depth: 3}  # m of clear water around the start (bounds every manoeuvre's footprint)
    mass: 31.0                       # optional: overrides the URDF composite (a weighed mass is better)

Everything returned is FRD about the vehicle's CG (from the URDF inertials or ``cg:`` in the sidecar).
"""
from __future__ import annotations

import fnmatch
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import yamlio as Y
from ..io.sinks import check_io as io_check
from ..model.actuators import AXES, PLANAR, VERTICAL, Thrusters
from . import urdf as U

FLU_TO_FRD = np.diag([1.0, -1.0, -1.0])
KGF = 9.80665
# Blue Robotics T200 datasheet maxima (kgf) by supply voltage: forward, reverse.
T200 = {10: (2.92, 2.24), 12: (3.71, 2.92), 14: (4.52, 3.52), 16: (5.25, 4.10), 18: (6.70, 5.05), 20: (6.70, 5.05)}

TOP_KEYS = ('name', 'urdf', 'root', 'hull', 'thrusters', 'io', 'arena', 'mass', 'cg', 'inertia', 'limits', 'prior',
            'notes')
THR_KEYS = ('match', 'links', 'axis', 'kf', 'kr', 'curve', 'voltage', 'deadband', 'lag', 'per')
PER_KEYS = ('axis', 'kf', 'kr', 'deadband', 'lag')


@dataclass
class Thruster:
    name: str
    pos: np.ndarray                # FRD, relative to the CG
    dir: np.ndarray                # FRD unit vector of thrust for a forward command
    kf: float
    kr: float
    deadband: float = 0.0
    lag: float = 0.05


@dataclass
class VehicleSpec:
    name: str
    hull: str
    mass: float
    inertia: np.ndarray            # 3x3 about the CG, FRD
    thrusters: list
    io: dict = field(default_factory=dict)
    arena: dict = field(default_factory=dict)
    limits: dict = field(default_factory=dict)
    prior: dict = field(default_factory=dict)
    cg_urdf: np.ndarray = None     # CG in the URDF root frame (FLU), for reports
    source: str = ''

    @property
    def submerged(self):
        return self.hull == 'submerged'

    @property
    def n(self):
        return len(self.thrusters)

    def allocation(self):
        """A (6, n): FRD wrench (X Y Z K M N) about the CG per newton of each thruster."""
        A = np.zeros((6, self.n))
        for j, t in enumerate(self.thrusters):
            A[:3, j] = t.dir
            A[3:, j] = np.cross(t.pos, t.dir)
        return A

    def actuators(self):
        return Thrusters(self.allocation(), [t.kf for t in self.thrusters], [t.kr for t in self.thrusters],
                         [t.deadband for t in self.thrusters], [t.lag for t in self.thrusters],
                         tuple(t.name for t in self.thrusters))

    def axes(self, tol=1e-6):
        """Which body axes the thrusters can push on their own (planar always; vertical only when submerged).
        An axis is actuated if some thruster combination makes force on it alone (e.g. a twin-hull diff-thrust boat
        has surge and yaw but not sway)."""
        A = self.allocation()
        rows = list(PLANAR) + (list(VERTICAL) if self.submerged else [])
        A = A[rows]
        out = []
        for k, i in enumerate(rows):
            e = np.zeros(len(rows))
            e[k] = 1.0
            x, *_ = np.linalg.lstsq(A, e, rcond=None)
            if np.linalg.norm(A @ x - e) < 1e-6 * max(1.0, np.linalg.norm(e)) and np.linalg.norm(A[k]) > tol:
                out.append(AXES[i])
        return out

    def coupled(self, tol=0.05):
        """Thrusters that also push axes the vehicle cannot push on their own (e.g. a torpedo's bow tunnel thruster:
        sway and yaw together, never one alone). Plans give each its own step ladder; returns [(index, [axes])]."""
        A = self.allocation()
        rows = list(PLANAR) + (list(VERTICAL) if self.submerged else [])
        free = set(self.axes())
        out = []
        for j in range(self.n):
            col = A[rows, j]
            big = np.abs(col) > tol * max(np.abs(col).max(), 1e-9)
            touched = [AXES[r] for r, b in zip(rows, big) if b]
            if any(a not in free for a in touched):
                out.append((j, touched))
        return out

    def max_wrench(self):
        """Per axis: the largest pure wrench the thrusters can make with every thruster at full (both signs averaged),
        a bound used to normalise efforts and size priors."""
        A = self.allocation()
        k = np.array([(t.kf + t.kr) / 2 for t in self.thrusters])
        return np.abs(A) @ k


def _vec(v, what, n=3):
    a = np.asarray(v, dtype=float).reshape(-1)
    if a.shape != (n,):
        raise Y.ConfigError(f'{what}: expected {n} numbers, got {v!r}')
    return a


def _gains(d, what):
    if 'curve' in d:
        if d['curve'] != 't200':
            raise Y.ConfigError(f'{what}: curve must be t200 (or give kf and kr in N)')
        v = int(round(float(d.get('voltage', 16)) / 2) * 2)
        f, r = T200.get(min(max(v, 10), 20))
        return f * KGF, r * KGF
    if 'kf' not in d:
        raise Y.ConfigError(f'{what}: give kf and kr (N at full forward/reverse) or curve: t200')
    kf = float(d['kf'])
    return kf, float(d.get('kr', kf))


def load(path):
    """Read a sidecar (and its URDF) into a VehicleSpec."""
    path = Path(path).expanduser()
    if path.is_dir():
        path = path / 'hydroid.yaml'
    m = Y.load(path)
    Y.check_keys(m, TOP_KEYS, 'the vehicle file')
    if 'urdf' not in m:
        raise Y.ConfigError(f'{Y.where(m)}: urdf: is required (the robot description, relative to this file)')
    u = U.load((path.parent / m['urdf']).expanduser())
    if m.get('root'):
        u = U.reroot(u, m['root'])
    hull = m.get('hull', 'surface')
    if hull not in ('surface', 'submerged'):
        raise Y.ConfigError(f'{Y.where(m)}: hull must be surface or submerged')
    mass_u, cg_u, I_u = u.rigid_body(min_mass=0.01)
    mass = float(m.get('mass', mass_u))
    if mass <= 0:
        raise Y.ConfigError(f'{Y.where(m)}: the URDF has no inertials; give mass: (kg) in the vehicle file')
    cg_flu = _vec(m['cg'], f'{Y.where(m)}: cg') if 'cg' in m else cg_u
    if 'inertia' in m:
        I_frd = np.diag(_vec(m['inertia'], f'{Y.where(m)}: inertia'))
    elif np.trace(I_u) > 0:
        I_frd = FLU_TO_FRD @ I_u @ FLU_TO_FRD * (mass / mass_u if mass_u > 0 else 1.0)
    else:
        raise Y.ConfigError(f'{Y.where(m)}: the URDF has no inertia; give inertia: [Ixx, Iyy, Izz] (kg m^2)')
    td = m.get('thrusters')
    if td is None:
        raise Y.ConfigError(f'{Y.where(m)}: thrusters: is required (match: or links:)')
    Y.check_keys(td, THR_KEYS, 'thrusters')
    if 'links' in td:
        links = list(td['links'])
    elif 'match' in td:
        links = sorted(l for l in u.poses if fnmatch.fnmatch(l, td['match']))
    else:
        raise Y.ConfigError(f'{Y.where(td)}: thrusters needs match: (a link pattern) or links: (a list)')
    if not links:
        raise Y.ConfigError(f'{Y.where(td)}: no URDF link matches {td.get("match")!r}; '
                            f'links: {", ".join(u.poses)}')
    per = td.get('per', {}) or {}
    for k, v in per.items():
        if k not in links:
            raise Y.ConfigError(f'{Y.where(per)}: per: names {k!r}, which is not one of the thrusters')
        Y.check_keys(v, PER_KEYS, f'thrusters.per.{k}')
    thrusters = []
    for link in links:
        if link not in u.poses:
            raise Y.ConfigError(f'{Y.where(td)}: no URDF link {link!r}')
        d = dict(td)
        d.update(per.get(link, {}))
        T = u.poses[link]
        axis = _vec(d.get('axis', [1, 0, 0]), f'{Y.where(td)}: axis')
        dir_flu = T[:3, :3] @ (axis / np.linalg.norm(axis))
        kf, kr = _gains(d, f'{Y.where(td)}: thrusters')
        thrusters.append(Thruster(link.replace('_thruster_link', '').replace('_link', ''),
                                  FLU_TO_FRD @ (T[:3, 3] - cg_flu), FLU_TO_FRD @ dir_flu, kf, kr,
                                  float(d.get('deadband', 0.0)), float(d.get('lag', 0.05))))
    io_check(m.get('io'), 'io')
    io = dict(m.get('io', {}) or {})
    return VehicleSpec(m.get('name', u.name or path.parent.name), hull, mass, I_frd, thrusters, io,
                       dict(m.get('arena', {}) or {}), dict(m.get('limits', {}) or {}), dict(m.get('prior', {}) or {}),
                       cg_flu, str(path))
