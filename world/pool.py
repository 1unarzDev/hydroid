"""Pools and the environment: walls, floor, contact, wall/surface proximity, current, waterfall jet, tether, wind,
short waves.

Pool frame = world NED: origin at a pool corner on the still free surface, x north along one wall, y east, z down.
A pool is a convex polygon in (x, y) plus a flat floor at ``depth``. Venues (REALITY.md §1, owner corpus site
surveys): 3x2x2 m smallest team pool; owner 8x8 m backyard pool with a waterfall current; 18x12x4 m freshwater
optical-reference pool (Epsilon, [corpus] epsilon/reference/site_survey.csv site 401); 40x25x1.8 m freshwater basin
(boat, [corpus] boat/reference/site_survey.csv site 101).

Effects and sources (also in ``SOURCES``):
- contact: per contact point a stiff spring-damper normal force (unilateral) with regularised Coulomb friction.
- proximity: method of images, sphere-equivalent body of radius a = (3 V / 4 pi)^(1/3): added mass rises by
  3/8 (a/h)^3 normal to and 3/16 (a/h)^3 parallel to a wall at centre distance h (Milne-Thomson 1968 §16; Brennen
  1982 NCEL CR 82.010; docs/SOURCES.md). The free surface acts as a rigid lid at manoeuvring (low) frequency
  (linear free-surface condition -w^2 phi + g phi_z = 0 -> phi_z = 0 as w -> 0). The configuration-dependent
  added mass also yields the Lagrangian forces -(dM/dt) v + 1/2 v^T (dM/dq) v (bank suction / cushion), as in
  lab/truth/f1b.py (c). Drag rises near boundaries by (1 + k_d (a/h)^3) (ASSUMED k_d, sweep 0-3).
- waterfall jet: plane turbulent surface jet, centreline u_m = U0 min(1, K sqrt(b0/s)), Gaussian lateral profile
  with half-width 0.1 s, exponential decay with depth (Rajaratnam 1976 "Turbulent Jets" ch. 2 plane jet, K = 2.47
  [verify coefficient]; spreading rate 0.1 Albertson et al. 1950). U0, b0, depth scale ASSUMED.
- tether: f1b.py (e) cross-flow drag of a straight tether pivoting at the anchor, F = -1/2 rho C_D d (l/3)
  |V_perp| V_perp at the attachment (Hoerner 1965 C_D ~ 1.2), plus a taut spring-damper beyond its length
  (marine6_ref.Tether). BlueROV2 tether d 7.5 mm, C_n 1.2 (von Benzon 2022 Table A1).
- wind (ASV): Fossen 2011 §10.1 / Isherwood 1972 form, X = 1/2 rho_a V^2 c_x cos(g) A_F, Y = 1/2 rho_a V^2
  c_y sin(g) A_L, N = 1/2 rho_a V^2 c_n sin(2g) A_L L; gusts are an Ornstein-Uhlenbeck speed (ASSUMED sd, tau).
- short waves (ASV): sum of regular deep-water components (w^2 = g k) moving the free surface; they act through
  the buoyancy columns (Froude-Krylov pressure only; no diffraction, no orbital velocity in drag).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SOURCES = {
    'contact_k': 'ASSUMED numerical wall/floor stiffness 2e4 N/m per contact point (penetration < 1 cm at 100 N; '
                 'sweep 5e3-1e5)',
    'contact_c': 'ASSUMED contact damping 400 N s/m per point (sweep 100-1000)',
    'contact_mu': 'ASSUMED friction coefficient 0.4 (plastic on tile/vinyl/painted concrete 0.3-0.6; sweep 0.2-0.8)',
    'wall_mass': 'Brennen 1982 / Milne-Thomson 1968 sphere image coefficients 3/8 (normal), 3/16 (parallel); '
                 'gain 1 (f1b RANGES: slender bodies up to 2-3x)',
    'wall_drag': 'ASSUMED near-boundary drag increase k_d = 1.0 (sweep 0-3)',
    'jet': 'Rajaratnam 1976 plane jet u_m/U0 = 2.47 (x/b0)^-1/2 [verify]; half-width 0.1 x (Albertson et al. 1950); '
           'U0 ASSUMED 0.3 m/s at the lip after a short fall, b0 ASSUMED 0.05 m, depth scale ASSUMED 0.3 m '
           '(sweep U0 0-0.6, b0 0.02-0.1, depth 0.1-0.6). docs/SOURCES.md: waterfall jet sweep 0-0.3 m/s',
    'tether': 'lab/truth/f1b.py tether (Hoerner 1965 C_D 1.2); von Benzon 2022 Table A1 d 7.5 mm, C_n 1.2; taut '
              'stiffness from [D1] EA 4.3e4 N over ~20 m -> ~2e3 N/m',
    'wind': 'Fossen 2011 §10.1 wind model, Isherwood 1972 coefficient ranges c_x 0.5-0.9, c_y 0.7-0.95, '
            'c_n 0.05-0.2 (ASSUMED mid values 0.7/0.8/0.1); rho_air 1.2 kg/m^3; gusts OU sd 0.3 V, tau 5 s '
            '(ASSUMED)',
    'waves': 'ASSUMED pool chop: amplitudes 0-0.05 m, periods 0.5-2 s (wake from other boats, wind chop)',
    'rho': 'fresh pool water 997 kg/m^3 (25 C; docs/SOURCES.md)',
    'backyard_depth': 'ASSUMED 1.5 m (owner reports an 8x8 m backyard pool; depth not recorded; sweep 1.2-2.0)',
}


@dataclass
class Pool:
    name: str
    poly: np.ndarray                 # (m, 2) vertices (x, y), m, convex
    depth: float                     # floor z (NED, m)

    def __post_init__(self):
        self.poly = np.asarray(self.poly, float)
        if not self.is_convex():
            raise ValueError(f'pool {self.name}: polygon must be convex')

    def is_convex(self):
        p = self.poly
        m = len(p)
        def cr(a, b):
            return a[0] * b[1] - a[1] * b[0]
        s = [cr(p[(i + 1) % m] - p[i], p[(i + 2) % m] - p[(i + 1) % m]) for i in range(m)]
        return all(x > 0 for x in s) or all(x < 0 for x in s)

    def walls(self):
        """(m, 3) rows [nx, ny, c]: outward unit normal n and offset c, inside where n.p <= c."""
        p = self.poly
        cen = p.mean(axis=0)
        rows = []
        for i in range(len(p)):
            a, b = p[i], p[(i + 1) % len(p)]
            e = b - a
            n = np.array([e[1], -e[0]]) / np.linalg.norm(e)
            if np.dot(n, cen - a) > 0:
                n = -n
            rows.append([n[0], n[1], float(np.dot(n, a))])
        return np.array(rows)

    def wall_distance(self, xy):
        w = self.walls()
        xy = np.atleast_2d(xy)
        return np.min(w[:, 2][None] - xy @ w[:, :2].T, axis=1)

    @property
    def extent(self):
        return self.poly.min(axis=0), self.poly.max(axis=0)


def rect(name, lx, ly, depth):
    return Pool(name, np.array([[0, 0], [lx, 0], [lx, ly], [0, ly]], float), depth)


def preset(name):
    """Named venues: 'small' 3x2x2, 'backyard' 8x8x1.5 (with a waterfall: see Env.waterfall), 'pool18' 18x12x4,
    'basin' 40x25x1.8, 'tank' 10x5x2 (a mid-size team tank, ASSUMED)."""
    table = {'small': (3.0, 2.0, 2.0), 'backyard': (8.0, 8.0, 1.5), 'pool18': (18.0, 12.0, 4.0),
             'basin': (40.0, 25.0, 1.8), 'tank': (10.0, 5.0, 2.0)}
    lx, ly, d = table[name]
    return rect(name, lx, ly, d)


@dataclass
class Jet:
    """A plane surface jet (waterfall return). ``origin`` (x, y) on the wall, ``heading`` rad (NED) into the pool."""
    origin: tuple = (0.0, 4.0)
    heading: float = 0.0
    U0: float = 0.3
    b0: float = 0.05
    K: float = 2.47
    spread: float = 0.1
    depth_scale: float = 0.3


@dataclass
class Tether:
    anchor: tuple = (0.0, 0.0, 0.0)  # NED, m (pool deck at the surface)
    length: float = 25.0
    cd: float = 1.2
    d: float = 0.0075
    slack: float = 2.0
    k_taut: float = 2000.0
    c_taut: float = 50.0


@dataclass
class Wave:
    amp: float                       # m
    period: float                    # s
    heading: float = 0.0             # direction of travel, rad (NED)
    phase: float = 0.0


@dataclass
class Env:
    rho: float = 997.0
    rho_air: float = 1.2
    current: tuple = (0.0, 0.0, 0.0)     # uniform NED current, m/s (the marine6 kernel's current)
    jet: Jet | None = None
    tether: Tether | None = None
    waves: list = field(default_factory=list)
    wind_mean: float = 0.0               # m/s
    wind_dir: float = 0.0                # rad, direction the wind blows *towards* (NED)
    wind_gust_sd: float = 0.0            # m/s
    wind_gust_tau: float = 5.0           # s
    wind_cx: float = 0.7
    wind_cy: float = 0.8
    wind_cn: float = 0.1
    contact_k: float = 2.0e4
    contact_c: float = 400.0
    contact_mu: float = 0.4
    contact_veps: float = 0.01
    wall_mass_gain: float = 1.0
    wall_drag_k: float = 1.0
    proximity: bool = True

    @staticmethod
    def waterfall(pool: Pool, U0=0.3, wall='west'):
        """An Env with a waterfall jet entering mid-wall (backyard pool)."""
        lo, hi = pool.extent
        if wall == 'west':
            j = Jet(origin=(0.5 * (lo[0] + hi[0]), lo[1]), heading=np.pi / 2, U0=U0)
        else:
            j = Jet(origin=(lo[0], 0.5 * (lo[1] + hi[1])), heading=0.0, U0=U0)
        return Env(jet=j)


# ---- flat array for the numba side ---------------------------------------------------------------------------
EF = ('rho', 'g', 'rho_air', 'jet_on', 'jet_x', 'jet_y', 'jet_cx', 'jet_cy', 'jet_U0', 'jet_b0', 'jet_K',
      'jet_spread', 'jet_dz', 'teth_on', 'teth_ax', 'teth_ay', 'teth_az', 'teth_len', 'teth_c', 'teth_slack',
      'teth_k', 'teth_cd', 'wind_on', 'wind_mean', 'wind_dir', 'wind_sd', 'wind_tau', 'wind_cx', 'wind_cy',
      'wind_cn', 'ck', 'cc', 'cmu', 'cveps', 'wm_gain', 'wd_k', 'prox', 'floor', 'nwaves')
EI = {k: i for i, k in enumerate(EF)}


def env_array(env: Env, pool: Pool, g: float) -> tuple:
    """(env row, walls (m,3), waves (K,5) [amp, omega, kx, ky, phase])."""
    e = np.zeros(len(EF))
    v = e.__setitem__
    v(EI['rho'], env.rho)
    v(EI['g'], g)
    v(EI['rho_air'], env.rho_air)
    if env.jet is not None and env.jet.U0 > 0:
        j = env.jet
        for k, x in (('jet_on', 1.0), ('jet_x', j.origin[0]), ('jet_y', j.origin[1]), ('jet_cx', np.cos(j.heading)),
                     ('jet_cy', np.sin(j.heading)), ('jet_U0', j.U0), ('jet_b0', j.b0), ('jet_K', j.K),
                     ('jet_spread', j.spread), ('jet_dz', j.depth_scale)):
            v(EI[k], x)
    if env.tether is not None:
        t = env.tether
        for k, x in (('teth_on', 1.0), ('teth_ax', t.anchor[0]), ('teth_ay', t.anchor[1]), ('teth_az', t.anchor[2]),
                     ('teth_len', t.length), ('teth_c', 0.5 * env.rho * t.cd * t.d / 3.0), ('teth_slack', t.slack),
                     ('teth_k', t.k_taut), ('teth_cd', t.c_taut)):
            v(EI[k], x)
    if env.wind_mean > 0 or env.wind_gust_sd > 0:
        for k, x in (('wind_on', 1.0), ('wind_mean', env.wind_mean), ('wind_dir', env.wind_dir),
                     ('wind_sd', env.wind_gust_sd), ('wind_tau', env.wind_gust_tau), ('wind_cx', env.wind_cx),
                     ('wind_cy', env.wind_cy), ('wind_cn', env.wind_cn)):
            v(EI[k], x)
    for k, x in (('ck', env.contact_k), ('cc', env.contact_c), ('cmu', env.contact_mu), ('cveps', env.contact_veps),
                 ('wm_gain', env.wall_mass_gain), ('wd_k', env.wall_drag_k), ('prox', 1.0 if env.proximity else 0.0),
                 ('floor', pool.depth), ('nwaves', len(env.waves))):
        v(EI[k], x)
    W = np.zeros((max(len(env.waves), 1), 5))
    for i, w in enumerate(env.waves):
        om = 2 * np.pi / w.period
        k = om * om / g
        W[i] = [w.amp, om, k * np.cos(w.heading), k * np.sin(w.heading), w.phase]
    return e, pool.walls(), W


def surface_z(waves, x, y, t):
    """NED z of the free surface (negative = crest above still water)."""
    z = 0.0
    for w in np.atleast_2d(waves):
        z -= w[0] * np.cos(w[2] * x + w[3] * y - w[1] * t + w[4])
    return z
