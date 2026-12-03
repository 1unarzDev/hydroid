"""HydroGen geometry layer: primitives, vehicle design record, mass properties, hull profiles, allocation.

Shared by both coefficient chains *only* for things an identifier is allowed to know or measure directly (the
design itself: dimensions, part list, weighed mass, thruster poses). Hydrodynamic coefficients are never computed
here; they live in ``truth.py`` (truth chain) and ``prior.py`` (prior chain), which share no physics code.

Frames: body FRD (x forward, y starboard, z down). Design coordinates have their origin at the geometric reference
(ROV: frame centre; torpedo: nose tip shifted to mid-length; ASV: midship on the waterline). ``mass_props`` returns
CG/CB in design coordinates; coefficient chains re-origin everything at the CG (rg = 0, as marine6 profiles do).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, asdict

import numpy as np

G = 9.81
# geometry type drives which physics the chains use; held-out families reuse a type, never their name
GEOM_TYPE = {"rov": "parts", "sphere": "parts", "workclass": "parts", "torpedo": "rev", "glider": "rev",
             "mono": "hull", "multi": "hull"}


def gtype(d):
    return GEOM_TYPE[d.family]
RHO_FRESH = 1000.0
RHO_SEA = 1025.0


@dataclass
class Prim:
    """A rigid component. kind: 'cyl' (dims = (radius, length), axis 0/1/2), 'box' (dims = (lx, ly, lz)),
    'sph' (dims = (radius,)). ``disp`` is displaced volume (outer volume for sealed parts, solid volume for
    flooded ones). ``porosity`` (plates only) is the open-area fraction. ``wet``: contributes to hydrodynamics."""
    name: str
    kind: str
    pos: tuple
    dims: tuple
    mass: float
    disp: float
    axis: int = 0
    porosity: float = 0.0
    role: str = "part"          # part | frame | plate | foam | tube | ballast | thruster | dome | skid | payload
    wet: bool = True
    end: str = "flat"           # cylinder end shape: flat | dome

    def extents(self):
        """Full extents (ex, ey, ez) of the axis-aligned bounding box."""
        if self.kind == "box":
            return np.array(self.dims, float)
        if self.kind == "sph":
            return np.full(3, 2 * self.dims[0])
        r, L = self.dims
        e = np.full(3, 2 * r)
        e[self.axis] = L
        return e

    def outer_volume(self):
        if self.kind == "box":
            return float(np.prod(self.dims))
        if self.kind == "sph":
            return 4.0 / 3.0 * np.pi * self.dims[0] ** 3
        r, L = self.dims
        return np.pi * r * r * L

    def inertia_local(self):
        """Inertia about own centre (diag, body axes), uniform-density solid of the outer shape."""
        m = self.mass
        if self.kind == "box":
            lx, ly, lz = self.dims
            return m / 12.0 * np.array([ly ** 2 + lz ** 2, lx ** 2 + lz ** 2, lx ** 2 + ly ** 2])
        if self.kind == "sph":
            return np.full(3, 0.4 * m * self.dims[0] ** 2)
        r, L = self.dims
        Iax = 0.5 * m * r * r
        Itr = m * (3 * r * r + L * L) / 12.0
        out = np.full(3, Itr)
        out[self.axis] = Iax
        return out


@dataclass
class Thruster:
    name: str
    model: str                  # catalog key
    pos: tuple                  # design coordinates
    dir: tuple                  # unit thrust direction (positive command)
    health: float = 1.0         # 1 healthy, (0,1) derated, 0 failed
    steer: tuple = (0.0, 0.0)   # azimuth range about body z (rad); (0,0) = fixed
    prop_d: float = 0.0         # propeller diameter (m); catalog default if 0
    depth: float = 0.0          # immersion of the prop axis below the waterline (ASV), m
    limit: float = 1.0          # software thrust cap as a fraction of full thrust (known configuration)


@dataclass
class Fin:
    name: str
    pos: tuple                  # quarter-chord root position
    span: float
    chord: float
    thickness: float            # t/c
    orient: str                 # 'v' (vertical: rudder/fixed vertical fin) or 'h' (horizontal)
    movable: bool = True


@dataclass
class Design:
    """A vehicle design as produced by the grammar. Everything downstream is derived from this record."""
    family: str                 # rov | torpedo | mono | multi (evaluation tag; chains do not branch on it for
    seed: int                   #   coefficients beyond choosing which geometry type is present)
    name: str
    rho: float
    voltage: float
    prims: list
    thrusters: list
    fins: list = field(default_factory=list)
    hull: dict = field(default_factory=dict)       # torpedo: Myring params; ASV: hull params
    sensors: list = field(default_factory=list)
    layout: str = ""
    intended_dofs: tuple = ()   # DOFs the actuation is meant to control (indices into 0..5)
    tags: dict = field(default_factory=dict)       # evaluation-only metadata (never read by the identifier)

    def card_hash(self, fidelity="L0L1"):
        blob = json.dumps(design_to_json(self), sort_keys=True, default=float) + fidelity
        return hashlib.sha1(blob.encode()).hexdigest()[:16]


def design_to_json(d: Design) -> dict:
    out = asdict(d)
    return json.loads(json.dumps(out, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))


# --------------------------------------------------------------------------------------------------------------- #
# Mass properties (shared: the "weighed + CAD" quantities)
# --------------------------------------------------------------------------------------------------------------- #
def mass_props(prims):
    """Total mass, CG, displaced volume, CB and inertia tensor about the CG (diagonal part plus products)."""
    m = sum(p.mass for p in prims)
    cg = sum(p.mass * np.asarray(p.pos, float) for p in prims) / m
    V = sum(p.disp for p in prims)
    cb = sum(p.disp * np.asarray(p.pos, float) for p in prims) / V if V > 0 else cg.copy()
    I = np.zeros((3, 3))
    for p in prims:
        r = np.asarray(p.pos, float) - cg
        I += np.diag(p.inertia_local()) + p.mass * (r @ r * np.eye(3) - np.outer(r, r))
    return dict(m=m, cg=cg, V=V, cb=cb, I=I)


def bounding_box(prims, wet_only=True):
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    for p in prims:
        if wet_only and not p.wet:
            continue
        e = p.extents() / 2
        c = np.asarray(p.pos, float)
        lo = np.minimum(lo, c - e)
        hi = np.maximum(hi, c + e)
    return lo, hi


# --------------------------------------------------------------------------------------------------------------- #
# Hull profiles
# --------------------------------------------------------------------------------------------------------------- #
def myring_radius(x, a, b, c, d, n, theta):
    """Myring (1976) body of revolution, x measured from the nose tip. Nose length a, parallel mid-body b, tail
    length c, max diameter d, nose exponent n, tail half-angle theta (rad)."""
    x = np.asarray(x, float)
    r = np.zeros_like(x)
    nose = x < a
    r[nose] = 0.5 * d * np.clip(1.0 - ((x[nose] - a) / a) ** 2, 0, None) ** (1.0 / n)
    mid = (x >= a) & (x <= a + b)
    r[mid] = 0.5 * d
    tail = (x > a + b) & (x <= a + b + c)
    s = x[tail] - a - b
    r[tail] = 0.5 * d - (1.5 * d / c ** 2 - np.tan(theta) / c) * s ** 2 + (d / c ** 3 - np.tan(theta) / c ** 2) * s ** 3
    return np.clip(r, 0.0, None)


def myring_table(h, nx=241):
    """Stations x (relative to mid-length, + forward) and radii of a Myring hull dict."""
    L = h["a"] + h["b"] + h["c"]
    s = np.linspace(0.0, L, nx)
    r = myring_radius(s, h["a"], h["b"], h["c"], h["d"], h["n"], h["theta"])
    x = L / 2 - s                                       # nose at +L/2
    return x, r


def wigley_section(h, x, nz=41):
    """Half-breadth y(x, z) of the parametric displacement hull used for ASVs:
    y = B/2 (1 - |2x/L|^p) (1 - (z/T)^q), z in [0, T] downward from the waterline. Block coefficient
    CB = p/(p+1) * q/(q+1) (exact for this family). Returns (z, y)."""
    z = np.linspace(0.0, h["T"], nz)
    fx = np.clip(1.0 - np.abs(2 * x / h["L"]) ** h["p"], 0.0, None)
    return z, 0.5 * h["B"] * fx * (1.0 - (z / h["T"]) ** h["q"])


def hull_block_coef(h):
    return h["p"] / (h["p"] + 1.0) * h["q"] / (h["q"] + 1.0)


def hull_displacement(h):
    """Displaced volume of one hull of the ASV family (exact)."""
    return hull_block_coef(h) * h["L"] * h["B"] * h["T"]


def hull_waterplane(h):
    """Waterplane area, transverse and longitudinal second moments of one hull about its own centreline/midship."""
    xs = np.linspace(-h["L"] / 2, h["L"] / 2, 401)
    b = 0.5 * h["B"] * np.clip(1 - np.abs(2 * xs / h["L"]) ** h["p"], 0, None)   # half-breadth at z = 0
    Aw = np.trapezoid(2 * b, xs)
    IT = np.trapezoid(2.0 / 3.0 * b ** 3, xs)
    IL = np.trapezoid(2 * b * xs ** 2, xs)
    return Aw, IT, IL


def hull_wetted_area(h, nx=121, nz=41):
    xs = np.linspace(-h["L"] / 2, h["L"] / 2, nx)
    girth = []
    for x in xs:
        z, y = wigley_section(h, x, nz)
        girth.append(2 * np.sum(np.hypot(np.diff(z), np.diff(y))) + 0.0)
    return float(np.trapezoid(girth, xs))


# --------------------------------------------------------------------------------------------------------------- #
# Allocation
# --------------------------------------------------------------------------------------------------------------- #
def allocation6(thrusters, cg, steer=None):
    """6 x n allocation (unit force per thruster) about the CG; ``steer`` optional azimuth angles (rad)."""
    T = np.zeros((6, len(thrusters)))
    for i, t in enumerate(thrusters):
        d = np.asarray(t.dir, float)
        if steer is not None and (t.steer[0] != 0 or t.steer[1] != 0):
            a = steer[i]
            c, s = np.cos(a), np.sin(a)
            d = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1], d[2]])
        r = np.asarray(t.pos, float) - cg
        T[:3, i] = d
        T[3:, i] = np.cross(r, d)
    return T


def planar_alloc(T6, min_horiz=0.1):
    """3 x n planar allocation (X, Y, N) from the 6-DOF one, keeping thrusters with a horizontal component."""
    keep = np.hypot(T6[0], T6[1]) > min_horiz
    return T6[[0, 1, 5]][:, keep], keep


# --------------------------------------------------------------------------------------------------------------- #
# Rigid-body matrix
# --------------------------------------------------------------------------------------------------------------- #
def mrb6(m, I):
    M = np.zeros((6, 6))
    M[:3, :3] = m * np.eye(3)
    M[3:, 3:] = I
    return M


def transfer(Mloc, r):
    """Generalised mass Mloc (6x6 about a point P, body axes) expressed about a point O with P = O + r."""
    S = np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
    H = np.eye(6)
    H[:3, 3:] = -S        # velocity of P = v_O + w x r = v_O - S(r) w ... (Fossen H(r) = [I, S(r)^T; 0, I])
    return H.T @ Mloc @ H
