"""What a team would write down about its vehicle: a ROUGH product description (hydroid.describe.spec.VehicleSpec)
and the stack's nominal command -> PWM map. This is what the tool gets; the plant's truth stays in world.vehicles.

The description is derived from the vehicle's *nominal* build (world.vehicles profile before faults and unit spread)
the way a team fills a URDF/sidecar: mass weighed and rounded, CG at the nominal point (from CAD), inertia diagonal
from CAD rounded (products of inertia dropped), thruster positions to the centimetre and axes as designed, thrust
from the datasheet (T200 at the team's nominal 16 V; a pump from its own bollard envelope) with no installed factor,
the ESC deadband as configured, a generic lag. It knows nothing of faults, unit spread, installation loss, battery
sag, added mass or damping.

    spec = describe('owner_cat', pool=pool.preset('backyard'))
    pm = nominal_pwm_map('owner_cat')
    pwm = pm.pwm(a)            # normalised per-thruster command (and servo angles, rad) -> integer us
    a = pm.a(pwm)              # inverse (a logged PWMA row -> normalised command)

Stack conventions (``STACKS``; sources in each entry): whether the stack jumps the ESC deadband (owner boat: "the
signed quadratic force law is inverted to integer PWM, with the stated deadband"), which thrust law the controller
inverts, and the PWM range.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from hydroid.actuate.surface import Surface
from hydroid.actuate.thruster import KGF, T200 as T200_DS
from hydroid.describe.spec import Thruster, VehicleSpec

from . import vehicles as V

NEUTRAL = 1500.0
HALF = 400.0                 # us per unit normalised command (T200/BESC30 1100-1900 us; world.logs.PWM_HALF_US)
TEAM_VOLTAGE = 16            # the team's nominal pack voltage for datasheet thrust (charged 4S; descriptions/*)

# how each team's stack turns a per-thruster thrust request into PWM
STACKS = {
    'owner_cat': dict(deadband_comp=True, thrust_law='quadratic',
                      src='[corpus] boat protocol.md: force-space allocation (geometry pinv, common-peak reduction, '
                          'common-mode offset), signed quadratic force law inverted to integer PWM with the stated '
                          'deadband 1484-1516 us (configs.csv)'),
    'epsilon_auv': dict(deadband_comp=True, thrust_law='quadratic',
                        src='ASSUMED as the boat (same team); deadband 1460-1540 us [corpus] epsilon/configs.csv'),
    'bluerov2_heavy': dict(deadband_comp=False, thrust_law='linear',
                           src='ASSUMED ArduSub-like: motor output linear in demand over 1100-1900 us around 1500, '
                               'no deadband compensation (MOT_PWM_MIN/MAX defaults)'),
    'remus_torpedo': dict(deadband_comp=False, thrust_law='linear',
                          src='ASSUMED hobby-scale stack: linear 1100-1900 us, servos 1500 us centre'),
}
DEFAULT_STACK = dict(deadband_comp=False, thrust_law='linear', src='ASSUMED linear 1100-1900 us')
# Prestero 2001 REMUS fins (secondary source, [UNVERIFIED] per docs/SOURCES.md): planform area per fin 6.65e-3 m^2,
# fin post at x = -0.638 m; a team would copy these from the vehicle's drawing
FIN_AREA, FIN_X = 6.65e-3, -0.638
LAG_GUESS = 0.05             # s: hydroid's default thruster lag (the team has no measurement)
# Blue Robotics T200 public performance data at 16 V (vendor bench, Sept 2019 xlsx, sha256 1399b76d...; every 25 us
# of the 4 us sheet, zero band 1472-1528 us): (PWM us, thrust N). What a team copies from the vendor when it gives
# hydroid a thrust table (``describe(..., tables=True)``); the world plant's own T200 law is a surrogate fitted to the
# same sheet (RMS 0.51 N), so the table carries the vendor's shape but none of the plant's installed factor, unit
# spread, battery sag or inflow loss.
T200_16V = ((1100, -39.91), (1125, -37.44), (1150, -34.18), (1175, -29.97), (1200, -26.56), (1225, -23.29),
            (1250, -20.13), (1275, -16.84), (1300, -14.10), (1325, -11.29), (1350, -9.05), (1375, -6.76),
            (1400, -4.72), (1425, -2.80), (1450, -1.13), (1472, 0.0), (1528, 0.0), (1550, 1.38), (1575, 3.43),
            (1600, 5.92), (1625, 8.63), (1650, 11.41), (1675, 14.43), (1700, 17.88), (1725, 21.45), (1750, 25.64),
            (1775, 29.75), (1800, 33.54), (1825, 38.29), (1850, 43.59), (1875, 48.12), (1900, 51.44))


def _sig(x, n=2):
    """Round to n significant digits (what a team writes from a scale or CAD)."""
    x = float(x)
    if x == 0 or not math.isfinite(x):
        return x
    return round(x, -int(math.floor(math.log10(abs(x)))) + (n - 1))


def _veh(v):
    return V.load(v) if isinstance(v, str) else v


def datasheet_thrust(spec, veh):
    """(kf, kr) N at full forward/reverse as on the datasheet: T200 table at TEAM_VOLTAGE, a pump from its
    profile's bollard envelope (maxForwardN / maxReverseN)."""
    if spec.kind == 'T200':
        f, r = T200_DS[TEAM_VOLTAGE]
        return f * KGF, r * KGF
    th = veh.data.get('thrusters', {})
    return float(th['maxForwardN']['value']), float(th['maxReverseN']['value'])


def describe(vehicle, pool=None, name=None, tables=False) -> VehicleSpec:
    """The team's rough VehicleSpec of a world vehicle (no faults, no installed factor, no spread). ``tables``: T200
    thrusters carry the vendor's 16 V thrust table (T200_16V, on the logged command a = (pwm - 1500) / 400) instead of
    the datasheet maxima with the a|a| law (a team that copied the vendor curve; bench.m1 uses it)."""
    veh = _veh(vehicle)
    rg = np.asarray(veh.r_g, float)                      # nominal CG (a CG fault is not in the team's CAD)
    cg = np.round(rg, 2)
    thr = []
    for t in veh.thrusters:
        d = np.round(np.asarray(t.dir, float), 3)
        d = d / np.linalg.norm(d)
        kf, kr = datasheet_thrust(t, veh)
        db = round((t.db_hi - t.db_lo) / 2.0 / HALF, 4)
        tab = None
        if tables and t.kind == 'T200':
            from hydroid.actuate.thruster import table as _table
            rows = []                                    # the vendor curve stretched onto this ESC's configured
            for pw, f in T200_16V:                       # deadband (duty is linear from the band edge to full)
                if f > 0:
                    pw = t.db_hi + (pw - 1528.0) * (t.pwm_max - t.db_hi) / (1900.0 - 1528.0)
                elif f < 0:
                    pw = t.db_lo - (1472.0 - pw) * (t.db_lo - t.pwm_min) / (1472.0 - 1100.0)
                else:
                    pw = t.db_hi if pw > NEUTRAL else t.db_lo
                rows.append(((pw - NEUTRAL) / HALF, f))
            tab = _table(rows, None, 'T200_16V')[0]       # shape only: kf/kr stay the datasheet maxima
            db = 0.0                                      # the deadband is inside the table
        thr.append(Thruster(t.name, np.round(np.asarray(t.pos, float) - cg, 2), d, round(kf, 1), round(kr, 1),
                            db, LAG_GUESS, tab))
    surfaces = []
    for s in veh.servos:                                  # fin pairs: rudder (Y force), elevator (Z force)
        if s['row_a'] == 1:
            hinge, normal = np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])
        else:
            hinge, normal = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, -1.0])
        lim = round(float(s['max_rad']), 2)
        surfaces.append(Surface(s['name'], np.array([FIN_X - cg[0], 0.0, -cg[2]]), hinge, normal,
                                round(2 * FIN_AREA, 4), -lim, lim))
    ext = np.asarray(veh.extent, float)
    hull_box = (round(-ext[0] / 2 - cg[0], 2), round(ext[0] / 2 - cg[0], 2), round(ext[1], 2))
    arena = {}
    if pool is not None:
        lo, hi = pool.extent
        arena = {'x': float(hi[0] - lo[0]), 'y': float(hi[1] - lo[1]), 'depth': float(pool.depth)}
    I = np.diag([_sig(x) for x in np.diag(veh.inertia_cg)])
    spec = VehicleSpec(name or veh.name, 'surface' if veh.surface else 'submerged', _sig(veh.mass), I, thr,
                       io={'command': '/hydroid/cmd', 'odom': '/odom'}, arena=arena,
                       cg_urdf=np.array([cg[0], -cg[1], -cg[2]]), source=f'world.describe({veh.name})',
                       surfaces=surfaces, slender=bool(ext[0] / max(ext[1], 1e-9) > 4.0), hull_box=hull_box)
    return spec


# ----------------------------------------------------------------------------- command -> PWM
@dataclass
class PwmMap:
    """Per channel (thrusters in profile order, then servos): normalised command / servo angle <-> integer us,
    as the team's stack does it. Thrusters: with ``deadband_comp`` a non-zero command starts at the configured
    deadband edge (1500 +- db) and reaches pwm_max/min at +-1; without, pwm = 1500 + 400 a. Servos: 1500 +
    angle / rad_per_us."""
    names: tuple
    n_thr: int
    db_lo: np.ndarray
    db_hi: np.ndarray
    pwm_min: np.ndarray
    pwm_max: np.ndarray
    deadband_comp: bool
    thrust_law: str
    servo_rad_per_us: np.ndarray = field(default_factory=lambda: np.zeros(0))
    servo_max: np.ndarray = field(default_factory=lambda: np.zeros(0))
    src: str = ''

    @property
    def n(self):
        return self.n_thr + len(self.servo_rad_per_us)

    def pwm(self, a):
        """(n,) or (N, n) commands -> integer us (thruster a clipped to [-1, 1], servo angles to their limits)."""
        a = np.asarray(a, float)
        one = a.ndim == 1
        a = np.atleast_2d(a)
        out = np.empty(a.shape)
        k = self.n_thr
        x = np.clip(a[:, :k], -1.0, 1.0)
        if self.deadband_comp:
            up = self.db_hi + x * (self.pwm_max - self.db_hi)
            dn = self.db_lo + x * (self.db_lo - self.pwm_min)
            out[:, :k] = np.where(x > 0, up, np.where(x < 0, dn, NEUTRAL))
        else:
            out[:, :k] = NEUTRAL + HALF * x
        if a.shape[1] > k:
            ang = np.clip(a[:, k:], -self.servo_max, self.servo_max)
            out[:, k:] = NEUTRAL + ang / self.servo_rad_per_us
        out = np.rint(out).astype(int)
        return out[0] if one else out

    def a(self, pwm):
        """Inverse of ``pwm`` (inside the compensated deadband -> 0)."""
        p = np.asarray(pwm, float)
        one = p.ndim == 1
        p = np.atleast_2d(p)
        out = np.empty(p.shape)
        k = self.n_thr
        q = p[:, :k]
        if self.deadband_comp:
            up = (q - self.db_hi) / (self.pwm_max - self.db_hi)
            dn = (q - self.db_lo) / (self.db_lo - self.pwm_min)
            out[:, :k] = np.where(q > self.db_hi, up, np.where(q < self.db_lo, dn, 0.0))
        else:
            out[:, :k] = (q - NEUTRAL) / HALF
        if p.shape[1] > k:
            out[:, k:] = (p[:, k:] - NEUTRAL) * self.servo_rad_per_us
        return out[0] if one else out


def nominal_pwm_map(vehicle) -> PwmMap:
    veh = _veh(vehicle)
    st = STACKS.get(veh.name, DEFAULT_STACK)
    th = veh.thrusters
    arr = lambda k: np.array([float(getattr(t, k)) for t in th])     # noqa: E731
    return PwmMap(tuple(t.name for t in th) + tuple(s['name'] for s in veh.servos), len(th), arr('db_lo'),
                  arr('db_hi'), arr('pwm_min'), arr('pwm_max'), bool(st['deadband_comp']), st['thrust_law'],
                  np.array([float(s['rad_per_us']) for s in veh.servos]),
                  np.array([float(s['max_rad']) for s in veh.servos]), st['src'])


def thrust_to_command(T, spec: VehicleSpec, law='quadratic'):
    """The stack's inversion of its own (datasheet) thrust law: per-thruster force request (N) -> normalised command
    a in [-1, 1]. 'quadratic': T = k a|a| (k = kf forward, kr reverse); 'linear': T = k a."""
    T = np.asarray(T, float)
    kf = np.array([t.kf for t in spec.thrusters])
    kr = np.array([t.kr for t in spec.thrusters])
    k = np.where(T >= 0, kf, kr)
    x = np.abs(T) / k
    a = np.sqrt(x) if law == 'quadratic' else x
    return np.clip(np.sign(T) * a, -1.0, 1.0)
