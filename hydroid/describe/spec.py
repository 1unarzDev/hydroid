"""The vehicle description: a URDF plus a short sidecar (``hydroid.yaml``) for what URDF cannot say.

    name: my_boat
    urdf: my_boat.urdf               # or .xacro (needs the xacro tool); relative to this file
    root: base_link                  # optional: the body link when the tree starts at a footprint/world link
    hull: surface                    # surface | submerged (submerged adds the vertical channel); or
                                     # {type: submerged, slender: true} for the sway-yaw added-mass coupling (auto
                                     # when the URDF collision shapes are > 4 times longer than wide)
    thrusters:
      match: '*_thruster_link'       # or links: [FL_thruster_link, ...] (the order of per-thruster arrays)
      axis: [1, 0, 0]                # thrust direction in the thruster link frame for a forward command
      kf: 51.5                       # N at full forward; or curve: t200 (with voltage: 16); or curve: table with
                                     # table: [[cmd, N], ...] or table: thrust.csv (monotone, covering -1..1)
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

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import yamlio as Y
from ..actuate import surface as KS, thruster as KT
from ..actuate.thruster import KGF, T200, _vec  # noqa: F401  (stable names)
from ..frames import FLU_TO_FRD
from ..io.sinks import check_io as io_check
from ..model.actuators import AXES, PLANAR, VERTICAL, Mixer, Thrusters
from . import urdf as U

TOP_KEYS = ('name', 'urdf', 'root', 'hull', 'thrusters', 'surfaces', 'io', 'arena', 'mass', 'cg', 'inertia', 'limits',
            'prior', 'export', 'notes')
LIVE_KEYS = ('node', 'param', 'key', 'fallback')
TOP_SPEED = {'surface': 1.5, 'submerged': 0.9}     # m/s, as model.physical.SPEED (sizes surface authority)


@dataclass
class Thruster:
    name: str
    pos: np.ndarray                # FRD, relative to the CG
    dir: np.ndarray                # FRD unit vector of thrust for a forward command
    kf: float
    kr: float
    deadband: float = 0.0
    lag: float = 0.05
    table: tuple = None            # (cmd, shape) normalised thrust table, or None for the propeller law
    steer: tuple = None            # azimuth thruster: (axis FRD, lo, hi, joint); the angle is a measured stream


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
    surfaces: list = field(default_factory=list)   # control surfaces (hydroid.actuate.surface.Surface)
    slender: bool = False          # model the sway-yaw added mass m26 (a slender hull)
    hull_box: tuple = None         # (x_aft, x_fwd, beam) m of the collision shapes, x from the CG; None if unknown
    export: dict = field(default_factory=dict)     # per-exporter settings, e.g. astro.live (the stack's live params)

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

    def steer(self):
        """Per thruster None or (axis, pos, dir0, lo, hi) (hydroid.model.actuators.Thrusters.steer); None if none."""
        st = tuple(None if t.steer is None else (t.steer[0], t.pos, t.dir, t.steer[1], t.steer[2])
                   for t in self.thrusters)
        return st if any(x is not None for x in st) else None

    @property
    def steered(self):
        return [t for t in self.thrusters if t.steer is not None]

    def actuators(self):
        tables = tuple(t.table for t in self.thrusters)
        return Thrusters(self.allocation(), [t.kf for t in self.thrusters], [t.kr for t in self.thrusters],
                         [t.deadband for t in self.thrusters], [t.lag for t in self.thrusters],
                         tuple(t.name for t in self.thrusters), tables if any(x is not None for x in tables) else None,
                         self.steer())

    def mixer(self, C=None):
        """hydroid's stand-in mixer for this vehicle (thrust space, nominal geometry; steered thrusters allocated with
        their angles): the loopback plant's, and the one hydroid drives through when it owns the thrusters."""
        nom = self.actuators()
        axes = PLANAR + (VERTICAL if self.submerged else ())
        return Mixer(nom.A, (nom.kf + nom.kr) / 2, C, axes=tuple(sorted(axes)), steer=nom.steer)

    def virtual(self):
        """(6, m) allocation with each steered thruster also as a second thruster at +90 deg (what it can reach)."""
        A = self.allocation()
        st = self.steer()
        if st is None:
            return A
        from ..model.actuators import steer_column
        return np.column_stack([A] + [steer_column(x, np.pi / 2) for x in st if x is not None])

    def axes(self, tol=1e-6):
        """Which body axes the thrusters can push on their own (planar always; vertical only when submerged).
        An axis is actuated if some thruster combination makes force on it alone (e.g. a twin-hull diff-thrust boat
        has surge and yaw but not sway; a steered thruster counts at every angle)."""
        A = self.virtual()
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
        A = self.actuators().columns()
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

    def top_speed(self):
        return float((self.prior or {}).get('top_speed', TOP_SPEED[self.hull]))

    def surface_model(self):
        """Nominal Surfaces (lift and drag priors from the areas), or None."""
        if not self.surfaces:
            return None
        from ..actuate.surface import CL_ALPHA, RHO
        from ..model.actuators import Surfaces
        sf = self.surfaces
        return Surfaces(np.array([x.pos for x in sf]), np.array([x.normal for x in sf]),
                        np.array([0.5 * RHO * x.area * CL_ALPHA for x in sf]),
                        np.array([0.5 * RHO * x.area for x in sf]), np.array([x.lo for x in sf]),
                        np.array([x.hi for x in sf]), tuple(x.name for x in sf))

    def surface_axes(self, tol=0.05):
        """Axes the surfaces push (at speed): planar, plus vertical when submerged."""
        if not self.surfaces:
            return []
        CL, _ = self.surface_model().columns()
        rows = list(PLANAR) + (list(VERTICAL) if self.submerged else [])
        big = np.abs(CL[:, rows]).max(axis=0)
        return [AXES[r] for r, b in zip(rows, big) if b > tol * max(big.max(), 1e-9)]

    def max_wrench(self):
        """Per axis: the largest pure wrench the thrusters can make with every thruster at full (both signs averaged),
        a bound used to normalise efforts and size priors."""
        A = self.actuators().columns()           # a steered thruster: its envelope over angles
        k = np.array([(t.kf + t.kr) / 2 for t in self.thrusters])
        W = np.abs(A) @ k
        if self.surfaces:                          # surfaces at full deflection at the prior top speed
            W = W + self.surface_model().reach(self.top_speed())
        return W


def _slender(u, cg_flu, given):
    """(slender, hull_box): as given, else auto when the collision shapes are more than 4 times longer than wide."""
    ext = u.extent()
    box = None
    if ext is not None:
        lo, hi = ext
        box = (float(lo[0] - cg_flu[0]), float(hi[0] - cg_flu[0]), float(hi[1] - lo[1]))
    if given is not None:
        return bool(given), box
    return bool(box is not None and box[2] > 0 and (box[1] - box[0]) / box[2] > 4.0), box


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
    hull, slender = m.get('hull', 'surface'), None
    if isinstance(hull, dict):
        Y.check_keys(hull, ('type', 'slender'), 'hull')
        slender = hull.get('slender')
        if slender is not None and not isinstance(slender, bool):
            raise Y.ConfigError(f'{Y.where(hull)}: slender must be true or false')
        hull = hull.get('type', 'surface')
    if hull not in ('surface', 'submerged'):
        raise Y.ConfigError(f'{Y.where(m)}: hull must be surface or submerged (or {{type: ..., slender: ...}})')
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
    thrusters = KT.parse(td, u, cg_flu, FLU_TO_FRD)
    surfaces = KS.parse(m['surfaces'], u, cg_flu, FLU_TO_FRD) if m.get('surfaces') is not None else []
    io_check(m.get('io'), 'io')
    io = dict(m.get('io', {}) or {})
    ex = m.get('export') or {}
    Y.check_keys(ex, ('astro',), 'export')
    for item in ((ex.get('astro') or {}).get('live') or []):
        Y.check_keys(item, LIVE_KEYS, 'export.astro.live[]')
        if not all(k in item for k in ('node', 'param', 'key')):
            raise Y.ConfigError(f'{Y.where(item)}: export.astro.live entries need node, param and key')
    if ex.get('astro'):
        Y.check_keys(ex['astro'], ('live',), 'export.astro')
    spec = VehicleSpec(m.get('name', u.name or path.parent.name), hull, mass, I_frd, thrusters, io,
                       dict(m.get('arena', {}) or {}), dict(m.get('limits', {}) or {}), dict(m.get('prior', {}) or {}),
                       cg_flu, str(path), surfaces, *_slender(u, cg_flu, slender))
    spec.export = dict(ex)
    return spec
