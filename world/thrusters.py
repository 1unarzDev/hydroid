"""Thrusters as they really are: integer PWM in, force out, through an ESC and a motor/propeller model.

Per thruster, at every internal step (ZOH inside the step) the pulse goes through

    command channel -> channel map (fault) -> pulses dropped in time windows (fault; ESC sees no pulse = neutral)
    -> stack dead time -> output quantization -> asymmetric ESC deadband -> linear duty map -> ESC ramp (slew)
    -> sign (reversed-motor fault) -> steady rotor speed from the motor model at the *battery* voltage
    -> first-order rotor lag (the CRANE marine6 thruster lag integrates the rotor speed)

and inside every RK4 stage the rotor speed becomes thrust:

    T = k_T(sign) [w|w| - |w| (2 pi / (J0 D)) V_a]           linear K_T(J) (Fossen 2011 eqs. 6.103-6.105)
        x (1 - k_x tanh(|V_perp| / V_jet))                    cross-flow loss (Saunders & Nahon 2002, via f1b)
        x ventilation(immersion)                              (Kozlowska, Steen & Koushan 2009)
        x installed x unit x derate                           (installed-vs-bench, unit spread, faults)

The motor model is a DC-motor surrogate fitted to the Blue Robotics T200 public performance data (10-20 V,
Sept 2019; 6 voltages x 201 PWM points of rpm, current and force; xlsx sha256 1399b76d...). Steady state:

    |d| V = k_e w + a w^2   (a lumps winding/ESC resistance x prop torque law),   T = k_T(sign) w^2,
    I_batt = c_b |d| w^2    (quasi-steady, on the actual rotor speed)

with d the linear duty outside the ESC deadband. (A duty-efficiency factor is not identifiable from these data: it
scales k_e and a together.) Fit (fit_t200, least squares on thrust and rpm of the 10-16.5 V sheets, the 4S range):
thrust RMS 0.51 N (max 1.66 N) of +-52 N, rpm RMS 57, battery current RMS 0.31 A. Above 16.5 V the T200 ESC delivers less part-throttle duty than the
model (thrust over-predicted by up to ~25 % at 18-20 V, 1600-1800 us): use with 4S packs (<= 16.8 V).

Every constant carries a source string or 'ASSUMED' with a suggested sweep range; the lead copies them into
docs/SOURCES.md.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

XLSX_URL = 'https://cad.bluerobotics.com/T200-Public-Performance-Data-10-20V-September-2019.xlsx'
XLSX_SHA256 = '1399b76df7a176cfbb08760c11731199053336e7d92182dece11824c73285085'
XLSX_LOCAL = Path(os.environ.get('HYDROID_T200_XLSX', Path.home() / '.cache/marine-runs/2026-12/hydroid/vendor/'
                                 'T200-Public-Performance-Data-10-20V-September-2019.xlsx'))
SRC_T200 = f'[DS] Blue Robotics T200 public performance data 10-20 V (Sept 2019), {XLSX_URL}; fit_t200() 10-16.5 V'

# ---- T200 motor/propeller surrogate (fit_t200 on the xlsx; reproduce with world.thrusters.fit_t200()) ----------
T200 = dict(
    ke=1.78927620e-2,      # rotor law |d| V = ke w + a w^2: effective back-EMF term, V s/rad   [SRC_T200]
    a=6.46248417e-5,       # ... effective resistive/prop-torque term, V s^2/rad^2              [SRC_T200]
    kTf=3.65167867e-4,     # forward thrust per rotor speed^2, N s^2/rad^2                      [SRC_T200]
    kTr=2.86752248e-4,     # reverse thrust per rotor speed^2 (reverse/forward 0.785)           [SRC_T200]
    cb=1.77404692e-4,      # battery current per |d| w^2, A s^2/rad^2                            [SRC_T200]
    db_lo=1475.0, db_hi=1525.0,   # bench zero-thrust band 1472-1528 us at 16 V; BESC spec 1500 +- 25 us
    pwm_min=1100.0, pwm_max=1900.0,   # [DS] BESC30-R3 command range
    D=0.076,               # propeller diameter, m                                             [DS] T200 drawing (76 mm prop)
)
FIT_REPORT = 'thrust RMS 0.51 N (max 1.66 N), rpm RMS 57, battery current RMS 0.31 A (max 1.5 A), 10-16.5 V'

SOURCES = {
    'ke/a/kTf/kTr/cb': SRC_T200,
    'db_lo/db_hi (bench)': '[DS] T200 xlsx zero-thrust band 1472-1528 us (16 V); BESC30-R3 spec 1500 +- 25 us',
    'pwm_min/pwm_max': '[DS] BESC30-R3 1100-1900 us',
    'D': '[DS] Blue Robotics T200 technical drawing, 76 mm propeller',
    'J0': 'ASSUMED 0.78 (zero-thrust advance ratio of a linear K_T(J); V0 = J0 n D = 3.5 m/s at full rpm as in '
          'lab/truth/f1b.py DEFAULTS[rov]; Carlton 2012 ch. 6 B-series K_T(J) for small props). Sweep 0.6-1.1',
    'J0r': 'zero-thrust advance ratio in reverse rotation (default = J0). Ducted propellers lose reverse thrust '
           'with advance much faster than forward: Oosterveld 1970 (Ka-series in nozzle 19A, four-quadrant data), '
           'Carlton 2012 ch. 6 (four-quadrant curves; astern K_T falls off faster in J). owner_cat value matched to '
           'owner boat Nov bags (docs/SOURCES.md). Sweep 0.3-0.78',
    'kx': 'Saunders & Nahon 2002 (tunnel/cross-flow thruster losses up to ~50 % at U/U_jet ~ 0.5), k_x = 0.2 '
          'as lab/truth/f1b.py DEFAULTS; sweep 0-0.5',
    'tau_rotor': '[paper] von Benzon et al. 2022 JMSE 10:1898 eq. 19, dominant pole 13.16 rad/s -> 0.076 s '
                 '(docs/SOURCES.md); sweep 0.05-0.15 s',
    'slew': 'ASSUMED ESC ramp: full scale in 0.2 s (5 /s); ArduSub/BLHeli ramp settings vary. Sweep 2-50 /s',
    'dead_time': '[corpus] boat command_motion_delay_s 0.2 s; REALITY.md stack dead time 0.1-0.6 s. Sweep 0.1-0.6',
    'quant_us': 'ASSUMED 1 us output resolution (PWM is integer us in both owner corpora). Sweep 1-8 us',
    'vent_onset_D': 'Kozlowska, Steen & Koushan 2009 (SMP09, propeller ventilation): ventilation inception when '
                    'shaft immersion h/R < ~1.5-2 under load -> onset h = 1.0 D. ASSUMED within sweep 0.5-1.5 D',
    'vent_floor': 'Kozlowska et al. 2009 / Koushan 2006: fully ventilated thrust loss 40-90 % -> 0.3 of thrust '
                  'left at h = 0 (ASSUMED), linear to 0 at h = -D/2. Sweep 0.1-0.5',
    'installed': '[forum/paper] installed/bench prior [0.5, 1.0]; BlueROV2 evidence 0.64 (docs/SOURCES.md). '
                 'Scenario parameter, sweep 0.5-1.0',
    'unit_sd': 'ASSUMED unit-to-unit thrust gain spread sd 0.05 (sweep 0.03-0.15); deadband edge sd 3 us '
               '(sweep 0-8 us); rotor lag sd 10 % (sweep 0-25 %)',
    'q_per_T': 'ASSUMED propeller reaction torque per thrust 0.01 m for T200 (Q/T = (K_Q/K_T) D; K_Q/K_T ~ 0.13 '
               'for small props, Carlton 2012) with alternating handedness. Sweep 0-0.02 m',
    'i_max': 'ASSUMED motor current clip 40 A (T200 full-throttle 31 A at 20 V, xlsx)',
}

# ---- per-thruster parameter row (numba side reads these columns) --------------------------------------------
TP = ('px', 'py', 'pz', 'dx', 'dy', 'dz', 'db_lo', 'db_hi', 'pwm_min', 'pwm_max', 'dead_time', 'slew', 'tau',
      'gain', 'sign', 'ke', 'a', 'kTf', 'kTr', 'cb', 'cJ', 'D', 'kx', 'qT', 'quant', 'vent', 'vent_onset',
      'vent_floor', 'i_max', 'chan', 'cJr')
TPI = {k: i for i, k in enumerate(TP)}
NTP = len(TP)


@dataclass
class ThrusterSpec:
    """One thruster as built (true geometry before faults; faults and unit spread are applied by the plant)."""
    name: str
    pos: tuple                       # body FRD, m
    dir: tuple                       # unit thrust direction for a positive command (body FRD)
    kind: str = 'T200'               # 'T200' or 'pump' (T200 law rescaled to the pump's own bollard maxima)
    db_lo: float = T200['db_lo']
    db_hi: float = T200['db_hi']
    pwm_min: float = T200['pwm_min']
    pwm_max: float = T200['pwm_max']
    dead_time: float = 0.2
    slew: float = 5.0                # 1/s duty ramp (0 = none)
    tau: float = 0.076               # rotor lag, s
    installed: float = 0.8
    thrust_scale: float = 1.0        # scale of the T200 thrust law (pump: from its own bollard maxima)
    rev_ratio: float | None = None   # reverse/forward thrust at equal rotor speed (None = T200's 0.785)
    current_scale: float = 1.0
    J0: float = 0.78
    J0r: float | None = None         # zero-thrust advance ratio in reverse rotation (None = J0)
    D: float = T200['D']
    kx: float = 0.2
    q_per_T: float = 0.0             # reaction torque per thrust (signed: handedness), m
    quant_us: float = 1.0
    vent: bool = True
    vent_onset_D: float = 1.0
    vent_floor: float = 0.3
    i_max: float = 40.0
    chan: int = -1                   # command channel (default = its index)


def row(spec: ThrusterSpec, index: int) -> np.ndarray:
    """The numba parameter row of one thruster (no faults, no unit spread)."""
    d = np.asarray(spec.dir, float)
    d = d / np.linalg.norm(d)
    s = spec.thrust_scale
    kTf = T200['kTf'] * s
    kTr = (kTf * spec.rev_ratio) if spec.rev_ratio is not None else T200['kTr'] * s
    v = dict(px=spec.pos[0], py=spec.pos[1], pz=spec.pos[2], dx=d[0], dy=d[1], dz=d[2], db_lo=spec.db_lo,
             db_hi=spec.db_hi, pwm_min=spec.pwm_min, pwm_max=spec.pwm_max, dead_time=spec.dead_time,
             slew=spec.slew, tau=spec.tau, gain=spec.installed, sign=1.0, ke=T200['ke'], a=T200['a'], kTf=kTf,
             kTr=kTr, cb=T200['cb'] * spec.current_scale, cJ=2.0 * math.pi / (spec.J0 * spec.D), D=spec.D,
             kx=spec.kx, qT=spec.q_per_T, quant=spec.quant_us, vent=1.0 if spec.vent else 0.0,
             vent_onset=spec.vent_onset_D * spec.D, vent_floor=spec.vent_floor, i_max=spec.i_max,
             chan=spec.chan if spec.chan >= 0 else index,
             cJr=2.0 * math.pi / ((spec.J0r if spec.J0r is not None else spec.J0) * spec.D))
    return np.array([float(v[k]) for k in TP])


def scale_for_max(fmax_n, volt):
    """thrust_scale that makes a full forward command give ``fmax_n`` (bench) at ``volt``."""
    return float(fmax_n / bench_thrust(T200['pwm_max'], volt))


# ---- the same equations as plain functions (tests, tools); the plant has numba twins in plant.py -------------
def duty_of_pwm(pwm, db_lo=T200['db_lo'], db_hi=T200['db_hi'], pwm_min=T200['pwm_min'], pwm_max=T200['pwm_max']):
    """Linear ESC duty in [-1, 1] of a pulse width (zero inside the asymmetric deadband)."""
    pwm = np.asarray(pwm, float)
    up = np.clip((pwm - db_hi) / (pwm_max - db_hi), 0.0, 1.0)
    dn = np.clip((db_lo - pwm) / (db_lo - pwm_min), 0.0, 1.0)
    return np.where(pwm > db_hi, up, np.where(pwm < db_lo, -dn, 0.0))


def rotor_ss(d, volt, ke=T200['ke'], a=T200['a']):
    """Steady rotor speed (rad/s, signed) at duty d and supply voltage: |d| V = ke w + a w^2."""
    d = np.asarray(d, float)
    rhs = np.abs(d) * np.asarray(volt, float)
    w = 2.0 * rhs / (ke + np.sqrt(ke * ke + 4.0 * a * rhs))       # stable form of the positive root
    return np.sign(d) * w


def bench_thrust(pwm, volt, scale=1.0):
    """Static bench thrust (N) of a T200 from the surrogate (no installation loss, no inflow)."""
    w = rotor_ss(duty_of_pwm(pwm), volt)
    return scale * np.where(w >= 0, T200['kTf'], T200['kTr']) * w * np.abs(w)


def bench_current(pwm, volt):
    """Battery current (A) of one T200 at steady state."""
    d = duty_of_pwm(pwm)
    w = rotor_ss(d, volt)
    return T200['cb'] * np.abs(d) * w * w


def load_t200_table(path=XLSX_LOCAL):
    """(V, pwm, rpm, current A, thrust N) rows of the vendor xlsx, or None when it is not on this machine."""
    p = Path(path)
    if not p.exists():
        return None
    from lab.data.t200 import _read_sheets
    out = []
    for name, rr in _read_sheets(p).items():
        nm = name.strip().upper()
        if nm.endswith('V') and nm[:-1].strip().isdigit():
            for r in rr[1:]:
                if r and r[0] is not None:
                    out.append([float(nm[:-1]), float(r[0]), float(r[1]), float(r[2]), float(r[5]) * 9.80665])
    return np.array(out)


def fit_t200(path=XLSX_LOCAL, vmax=16.5):
    """Refit the surrogate on the vendor xlsx (10..vmax V): (ke, a, kTf, kTr) by least squares on thrust (N) and
    rotor speed (/50 rad/s), then c_b by least squares on battery current. Returns (params, report)."""
    from scipy.optimize import least_squares
    D = load_t200_table(path)
    m = D[:, 0] <= vmax
    V, pwm, rpm, cur, F = D[m].T
    w_meas = np.sign(F) * rpm * np.pi / 30.0
    d = duty_of_pwm(pwm, 1475.0, 1525.0)

    def res(th):
        ke, a, kf, kr = th
        w = rotor_ss(d, V, ke, a)
        return np.concatenate([np.where(w >= 0, kf, kr) * w * np.abs(w) - F, (w - w_meas) / 50.0])
    r = least_squares(res, [0.0145, 7.8e-5, 3.7e-4, 2.9e-4], x_scale=[0.01, 1e-5, 1e-4, 1e-4])
    ke, a, kf, kr = r.x
    w = rotor_ss(d, V, ke, a)
    T = np.where(w >= 0, kf, kr) * w * np.abs(w)
    x = np.abs(d) * w * w
    cb = float(np.sum(cur * x) / np.sum(x * x))
    e = cb * x - cur
    rep = dict(thrust_rms=float(np.sqrt(np.mean((T - F) ** 2))), thrust_max=float(np.max(np.abs(T - F))),
               rpm_rms=float(np.sqrt(np.mean((w - w_meas) ** 2)) * 30 / np.pi),
               current_rms=float(np.sqrt(np.mean(e ** 2))), current_max=float(np.max(np.abs(e))))
    return dict(ke=float(ke), a=float(a), kTf=float(kf), kTr=float(kr), cb=cb), rep


def pwm_for_thrust(force_n, volt=16.0, spec: ThrusterSpec | None = None):
    """Integer PWM that gives ``force_n`` on the bench at ``volt`` for a thruster spec (inverse of bench_thrust,
    including its deadband and installed factor). A scripting helper: the plant's true thrust differs."""
    spec = spec or ThrusterSpec('t', (0, 0, 0), (1, 0, 0))
    F = np.asarray(force_n, float) / max(spec.installed, 1e-9)
    s = spec.thrust_scale
    kTf = T200['kTf'] * s
    kTr = (kTf * spec.rev_ratio) if spec.rev_ratio is not None else T200['kTr'] * s
    w = np.where(F >= 0, np.sqrt(np.abs(F) / kTf), -np.sqrt(np.abs(F) / kTr))
    d = (T200['ke'] * np.abs(w) + T200['a'] * w * w) / volt
    d = np.clip(d, 0.0, 1.0)
    pwm = np.where(F > 0, spec.db_hi + d * (spec.pwm_max - spec.db_hi),
                   np.where(F < 0, spec.db_lo - d * (spec.db_lo - spec.pwm_min), 1500.0))
    return np.rint(pwm).astype(int)


def allocation(specs):
    """Nominal 6 x n allocation matrix of thruster specs (body FRD; reaction torque ignored)."""
    cols = []
    for s in specs:
        d = np.asarray(s.dir, float)
        d = d / np.linalg.norm(d)
        cols.append(np.concatenate([d, np.cross(np.asarray(s.pos, float), d)]))
    return np.array(cols).T
