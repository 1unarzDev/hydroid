"""Sensor suites and ``make_log``: from hidden truth and issued commands to the hydroid.log.Log a team would have.

A suite lists the vehicle's sensors (each with its own native rate, phase, age, clock domain and losses), the
estimator the stack runs on them (its output is the ``odom`` stream), and the command streams the stack logs. Every
stream gets a ``t_rx`` field (logger receipt time) next to its stamps ``t``, so the tool can estimate source ages.
Streams a real log would not contain (sensors used only inside the stack) are simulated but not logged.

Presets (``SUITES``):
  owner_boat           IMU 100 Hz, ODL odometry 30 Hz aged 80 ms (EKF on IMU + lidar odometry + compass, 2-D),
                       GNSS 5 Hz aged 120 ms with lever arm, optional optical truth 20 Hz on a skewed clock,
                       CMD (body) and PWMA (thrusters) 50 Hz            -- owner boat rates.csv / sensor_resolution.csv
  epsilon              IMU 100 Hz, pressure 10 Hz, mocap pose 10 Hz aged 55 ms, CTL / RCOUT 50 Hz; odom from an EKF
                       on IMU + mocap + depth                           -- owner Epsilon rates.csv / configs.csv
  bluerov2_ardusub     onboard EKF on IMU + pressure + compass (+ optional DVL); MAVLink telemetry logged at 10 Hz
                       (DFKI D1 rates); optional mocap reference on a skewed clock
  mocap_only           mocap pose 100 Hz; odom = constant-velocity filter on mocap (no IMU)
  pressure_imu_compass IMU + pressure + compass, no position aid: odom dead-reckons and drifts
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass, field, replace

import numpy as np

from hydroid.log import Log, Stream

from .clock import StreamConfig, ages, burst_mask, draw_domains, receive, schedule
from .odometry import EKFConfig, run_ekf, run_pose_filter
from .sensors import (DVL, GNSS, IMU, BatterySensor, Channel, Compass, Mocap, Mount, PoolDistortion,
                      Pressure, VisualOdometry, as_pool, as_truth)

PWM_HALF_US = 400.0      # normalised command = (pwm - 1500) / 400; logged at 1 us resolution (T200/BESC30 PWM input)


@dataclass
class SensorSpec:
    name: str                               # stream name in the log (and EKF aid name)
    sensor: object
    clock: StreamConfig                     # acquisition as the stack receives it
    logged: bool = True
    log_clock: StreamConfig | None = None   # telemetry copy logged at a lower rate / later (e.g. MAVLink), or None


@dataclass
class HeadingFault:
    """A heading error in the team estimator that also rotates its body-frame twist, as when the stack's velocity
    comes from a world-frame aid (GNSS / map-frame lidar pose) and is expressed in the body with a biased compass
    heading. Reported yaw = true - d(t); reported body twist = Rz(+d(t)) x true twist; positions and angular rates
    unchanged. d(t): Ornstein-Uhlenbeck drift (sd ``sd_deg``, time constant ``tau_s``) with re-draws ~ N(0, sd) at
    Poisson ``jumps_per_min`` (stack restarts / re-initialisation).

    Matched to owner boat Nov bags: under pure-surge PWM the logged /odom/local twist shows a steady sideslip per
    segment of +37 +35 +4 -6 +29 +30 +29 -21 +12 -3 deg on 11-28 (sd 19 deg; within a ~1 min segment p10-p90 within
    +-2 deg) and up to -140 deg on 11-24/25; 11-28 GPS course 35-40 deg clockwise of heading. Sweep sd 5-45 deg,
    tau 60-1800 s, jumps 0-1 /min."""
    sd_deg: float = 20.0
    tau_s: float = 600.0
    jumps_per_min: float = 0.3
    offset_deg: float | None = None         # initial offset; None = drawn N(0, sd)

    def stream(self, rng):
        """A causal d(t) generator (rad) for increasing t: the live odometry applies it as messages are emitted."""
        sd = np.radians(self.sd_deg)
        lam = self.jumps_per_min / 60.0
        st = {'t': None, 'x': np.radians(self.offset_deg) if self.offset_deg is not None
              else sd * rng.standard_normal()}

        def d(t):
            if st['t'] is not None:
                dt = max(float(t) - st['t'], 0.0)
                z, u = rng.standard_normal(), rng.random()
                if lam > 0 and u < 1.0 - np.exp(-lam * dt):
                    st['x'] = sd * z
                else:
                    a = np.exp(-dt / self.tau_s)
                    st['x'] = a * st['x'] + sd * np.sqrt(max(1.0 - a * a, 0.0)) * z
            st['t'] = float(t)
            return st['x']
        return d

    def draw(self, t, rng):
        """d(t) in rad on the (increasing) times t."""
        f = self.stream(rng)
        return np.array([f(tk) for tk in np.asarray(t, float)])


def apply_heading_fault(rpy, lin, d):
    """Reported yaw = true - d; body twist rotated by +d (rows; d scalar or per row)."""
    rpy = np.array(rpy, float)
    lin = np.array(lin, float)
    rpy[..., 2] = np.arctan2(np.sin(rpy[..., 2] - d), np.cos(rpy[..., 2] - d))
    c, sn = np.cos(d), np.sin(d)
    x, y = lin[..., 0].copy(), lin[..., 1].copy()
    lin[..., 0] = c * x - sn * y
    lin[..., 1] = sn * x + c * y
    return rpy, lin


@dataclass
class Suite:
    name: str
    sensors: list
    odom: StreamConfig
    ekf: EKFConfig | None = None            # None: pose filter on 'mocap'
    commands: dict = field(default_factory=dict)   # 'thrusters' / 'body' -> StreamConfig
    battery: StreamConfig | None = None
    pose_src: str = 'mocap'
    heading_fault: HeadingFault | None = None   # estimator heading error carried into the body twist (None = off)

    def spec(self, name):
        return next(s for s in self.sensors if s.name == name)


def _with_declination(ekf, sensors):
    """The team configured the true local declination (WMM lookup); a wrong one is a fault set explicitly."""
    for s in sensors:
        if isinstance(s.sensor, Compass):
            ekf.declination = float(np.arctan2(s.sensor.earth[1], s.sensor.earth[0]))
    return ekf


def _rng(seed, name):
    return np.random.default_rng([int(seed), zlib.crc32(name.encode())])


# ----------------------------------------------------------------------------- presets
OWNER_ODOM_MATCHED = dict(acc_vel=False, vel_rw=0.03, gate=1e9, vo_latency=0.17)
# Matched to owner boat Nov bags. The owner stack's /odom/local yaw rate does not lag the gyro (0.01 s) but its
# surge velocity does: fitting d(u_odom)/dt = gain x first-order(tau)(IMU a_x delayed by d) on segments without a
# heading error gives d 0.18 / 0.24 s, tau 0.30 / 0.30 s, gain 0.54 / 0.55 (11-24/25 / 11-28). Velocity is driven
# by the lidar odometry, not the accelerometer (robot_localization without linear-acceleration fusion). The world
# reproduces it with a constant-velocity process model, vel_rw 0.03 m/s^2/sqrt(Hz) (0.01 over-smooths: tau 0.5 s),
# and the lidar velocity reaching the filter 0.17 s after the motion (default 0.05 s): same fit on the replays gives
# d 0.22 / 0.24 s, tau 0.30 / 0.20 s, gain 0.58 / 0.47. No innovation gate: robot_localization rejection thresholds
# default to numeric max (a gated constant-velocity filter freezes when the boat accelerates). Default from
# paper-world-v1 (owner_boat(odom_matched=False) gives the earlier accelerometer-driven EKF).


OWNER_NOISE_MATCHED = dict(acc=0.025, gyro=0.0041, vo_lin=0.032)
OWNER_NOISE_SRC = ('matched to owner boat Nov bags: median 2-10 Hz PSD over 53 rest spans (11-24/25) of acc x/y '
                   '1.45e-5/2.6e-5 (m/s^2)^2/Hz, gyro z 4.9e-7, odom u/v 8.6e-7/1.0e-6; the world at sensor_resolution '
                   'sigmas gave 0.28/0.17, 0.53, 0.10/0.08 of that. Upper bound: real rest includes lake motion')

# IMU mount tilt (sensor -> body roll, pitch), matched to owner boat Nov bags: at rest the IMU reads gravity
# f = (-1.05, +1.13, -9.88) m/s^2 (median of 53 rest spans, 11-24/25) and (-1.07, +1.09, -9.85) (29 spans, 11-28),
# i.e. roll -6.5 / -6.3 deg, pitch -6.0 / -6.1 deg (p10-p90 within +-0.4 deg), while the logged odometry reports roll
# and pitch 0 (two_d). Hull trim and sensor tilt are indistinguishable here; it is modelled as the sensor's mount.
OWNER_IMU_TILT = (-6.4 * np.pi / 180.0, -6.1 * np.pi / 180.0)


def owner_boat(optical=True, optical_skew=False, fuse_gnss=False, distortion=None, odom_matched=True,
               heading_fault=None, matched_noise=True, imu_tilt=True, two_d_mode=True):
    """Owner's catamaran ASV. Mount levers: owner boat configs.csv imu/gnss/lidar (FLU -> FRD, rounded).
    ``odom_matched`` (default, from paper-world-v1): the team odometry as matched to the owner boat bags
    (``OWNER_ODOM_MATCHED``: velocity from the lidar odometry through a constant body-velocity model, delayed ~0.2 s
    and smoothed ~0.3 s); False gives the earlier accelerometer-driven velocity.
    ``heading_fault``: a HeadingFault (or True for its defaults) applied to the odometry, as on the Nov bags.
    ``matched_noise`` (default, from paper-world-v1): IMU and lidar-velocity white noise matched to the bags at rest
    (``OWNER_NOISE_MATCHED``); False gives the earlier sensor_resolution / ASSUMED sigmas.
    ``imu_tilt`` (default, from paper-world-v1): the IMU's true mount is tilted by ``OWNER_IMU_TILT`` (unknown to the
    stack, which keeps the nominal mount), so the accelerometer reads ~1.1 m/s^2 of gravity on x and y as on the bags.
    ``two_d_mode`` (default, from paper-world-v1): the odometry is published as robot_localization two_d_mode (roll =
    pitch = 0, planar twist), as the owner boat's /odom/local logs it."""
    imu = IMU(mount=Mount((-0.06, 0.10, -0.10)),
              mount_off=Mount(rpy=(OWNER_IMU_TILT[0], OWNER_IMU_TILT[1], 0.0)) if imu_tilt else None)
    vo = VisualOdometry(mount=Mount((0.29, 0.0, -0.24)))
    if matched_noise:
        imu.acc = replace(imu.acc, sigma=OWNER_NOISE_MATCHED['acc'], src=OWNER_NOISE_SRC)
        imu.gyro = replace(imu.gyro, sigma=OWNER_NOISE_MATCHED['gyro'], src=OWNER_NOISE_SRC)
        vo.lin = replace(vo.lin, sigma=OWNER_NOISE_MATCHED['vo_lin'], src=OWNER_NOISE_SRC)
    # owner: the pool doubled the field magnitude; heading bias there ASSUMED 20 deg (sweep 0-45), place ASSUMED
    mag = Compass(mount=Mount((0.0, 0.0, -0.2)),
                  pool=distortion if distortion is not None
                  else PoolDistortion.at((2.0, 1.0, 0.0), 20.0, 2.0, below=2.5))
    gnss = GNSS(mount=Mount((0.07, 0.12, -0.10)))
    sensors = [
        SensorSpec('imu', imu, StreamConfig(100, 0.009, src='owner boat rates.csv IMU')),
        SensorSpec('vo', vo, StreamConfig(10, OWNER_ODOM_MATCHED['vo_latency'] if odom_matched else 0.05,
                                          burst_per_min=0.5, burst_s=(0.5, 3.0),
                                          src='ASSUMED lidar odometry 10 Hz / 50 ms (sweep 5-30 Hz, 0.02-0.15 s)'),
                   logged=False),
        SensorSpec('mag', mag, StreamConfig(50, 0.005, src='ASSUMED (sweep 10-100 Hz)'), logged=False),
        SensorSpec('gnss', gnss, StreamConfig(5, 0.12, drop=0.01, src='owner boat rates.csv GNSS')),
    ]
    if optical:
        opt = Mocap(planar=True, mount_sd=(0.0, 0.0),
                    pos=Channel(sigma=0.0013, quant=0.0005, src='owner boat sensor_resolution.csv TRUTH x/y'),
                    ang=Channel(sigma=0.002, quant=0.0002, src='owner boat sensor_resolution.csv TRUTH yaw'))
        sensors.append(SensorSpec('optical', opt, StreamConfig(
            20, 0.065, burst_per_min=0.3, burst_s=(0.5, 4.0), domain='optical' if optical_skew else 'vehicle',
            src='owner boat rates.csv TRUTH; occlusion bursts ASSUMED (protocol.md valid=0 rows)')))
    aids = ('vo', 'mag') + (('gnss',) if fuse_gnss else ())
    ekf = _with_declination(EKFConfig(aids=aids, two_d=True, two_d_mode=two_d_mode, rate=30,
                                      mounts={s.name: s.sensor.mount for s in sensors},
                                      **({k: v for k, v in OWNER_ODOM_MATCHED.items() if k != 'vo_latency'}
                                         if odom_matched else {})), sensors)
    return Suite('owner_boat', sensors, StreamConfig(30, 0.08, src='owner boat rates.csv ODL'), ekf,
                 {'body': StreamConfig(50, 0.002, src='owner boat rates.csv CMD'),
                  'thrusters': StreamConfig(50, 0.006, src='owner boat rates.csv PWMA')},
                 battery=StreamConfig(10, 0.01, src='ASSUMED (sweep 1-50 Hz)'),
                 heading_fault=HeadingFault() if heading_fault is True else (heading_fault or None))


def epsilon(mocap_volume=None):
    """Owner's Epsilon AUV. Mount levers: owner Epsilon configs.csv imu/pressure (rounded)."""
    imu = IMU(mount=Mount((-0.06, 0.0, -0.01)))
    prs = Pressure(mount=Mount((0.0, -0.18, -0.04)))
    moc = Mocap(volume=mocap_volume)
    sensors = [
        SensorSpec('imu', imu, StreamConfig(100, 0.010, src='owner Epsilon rates.csv IMU')),
        SensorSpec('depth', prs, StreamConfig(10, 0.025, src='owner Epsilon rates.csv PRESS')),
        SensorSpec('mocap', moc, StreamConfig(10, 0.055, burst_per_min=0.35, burst_s=(0.5, 6.0),
                                              src='owner Epsilon rates.csv POSE; gaps lab/est/logsim.py DEFECT_MODEL '
                                                  'gt_gaps (D1: 1-6 gaps of 0.5-6 s per 600 s)')),
    ]
    ekf = EKFConfig(aids=('mocap', 'depth'), rate=30, mounts={s.name: s.sensor.mount for s in sensors})
    return Suite('epsilon', sensors, StreamConfig(30, 0.06, src='ASSUMED Epsilon odom 30 Hz / 60 ms (sweep 10-50 Hz)'),
                 ekf, {'body': StreamConfig(50, 0.002, src='owner Epsilon rates.csv CTL'),
                       'thrusters': StreamConfig(50, 0.015, src='owner Epsilon rates.csv RCOUT')},
                 battery=StreamConfig(10, 0.01, src='ASSUMED'))


def bluerov2_ardusub(dvl=False, mocap_ref=False, pool=None, distortion=None):
    """BlueROV2 on ArduSub: the onboard EKF uses full-rate sensors; topside MAVLink telemetry is logged at 10 Hz
    (lab/data/d1_dfki.py rates_nominal_hz, DFKI D1)."""
    tel = lambda: StreamConfig(10, 0.05, src='rate: DFKI D1 MAVLink 10 Hz; age ASSUMED 50 ms (sweep 0.02-0.2 s)')
    imu = IMU(mount=Mount((0.0, 0.0, 0.0)),
              gyro=Channel(sigma=0.003, quant=0.0002, bias_sd=0.03, rw=1e-4, scale_sd=0.005, sat=8.7,
                           src='bias_sd: lab/est/logsim.py DEFECT_MODEL D1 gyro z bias 0.014-0.069 rad/s; '
                               'sigma ASSUMED as boat'))
    mag = Compass(mount=Mount((0.0, 0.0, -0.05)),
                  pool=distortion if distortion is not None else PoolDistortion.at((3.0, 2.0, 1.0), 43.0, 1.0))
    sensors = [
        SensorSpec('imu', imu, StreamConfig(100, 0.002, src='ASSUMED onboard (ArduSub runs 400 Hz; 100 Hz here)'),
                   log_clock=tel()),
        SensorSpec('depth', Pressure(mount=Mount((-0.2, 0.1, -0.05))),
                   StreamConfig(20, 0.01, src='ASSUMED onboard baro rate'), log_clock=tel()),
        SensorSpec('mag', mag, StreamConfig(50, 0.005, src='ASSUMED'), logged=False),
    ]
    aids = ['mag', 'depth']
    if dvl:
        sensors.append(SensorSpec('dvl', DVL(mount=Mount((-0.1, 0.0, 0.1)), pool=as_pool(pool)),
                                  StreamConfig(8, 0.1, src='ASSUMED Water Linked A50 class 4-15 Hz, ~0.1 s')))
        aids.append('dvl')
    if mocap_ref:
        sensors.append(SensorSpec('mocap', Mocap(mount_sd=(0.0, 0.5 * np.pi / 180)), StreamConfig(
            250, 0.01, burst_per_min=0.35, burst_s=(0.5, 6.0), domain='mocap',
            src='DFKI D1 Qualisys 250 Hz (lab/data/d1_dfki.py); offset per clock.EXTERNAL_OFFSET; age ASSUMED')))
    ekf = _with_declination(EKFConfig(aids=tuple(aids), rate=10, mounts={s.name: s.sensor.mount for s in sensors}),
                           sensors)
    return Suite('bluerov2_ardusub', sensors, tel(), ekf,
                 {'thrusters': tel(), 'body': tel()}, battery=tel())


def mocap_only(rate=100.0):
    moc = Mocap()
    sensors = [SensorSpec('mocap', moc, StreamConfig(rate, 0.01, burst_per_min=0.35, burst_s=(0.2, 3.0),
                                                     src='ASSUMED OptiTrack/Qualisys 100-250 Hz streamed, ~10 ms'))]
    return Suite('mocap_only', sensors, StreamConfig(50, 0.02, src='ASSUMED'), None,
                 {'thrusters': StreamConfig(50, 0.005, src='ASSUMED')})


def pressure_imu_compass(distortion=None):
    sensors = [
        SensorSpec('imu', IMU(), StreamConfig(100, 0.005, src='ASSUMED')),
        SensorSpec('depth', Pressure(mount=Mount((-0.1, 0.0, 0.0))), StreamConfig(10, 0.025, src='as Epsilon PRESS')),
        SensorSpec('mag', Compass(pool=distortion or PoolDistortion()), StreamConfig(25, 0.01, src='ASSUMED')),
    ]
    ekf = _with_declination(EKFConfig(aids=('mag', 'depth'), rate=30, mounts={s.name: s.sensor.mount for s in sensors}),
                            sensors)
    return Suite('pressure_imu_compass', sensors, StreamConfig(30, 0.05, src='ASSUMED'), ekf,
                 {'thrusters': StreamConfig(50, 0.01, src='ASSUMED'), 'body': StreamConfig(50, 0.002, src='ASSUMED')})


SUITES = {'owner_boat': owner_boat, 'epsilon': epsilon, 'bluerov2_ardusub': bluerov2_ardusub,
          'mocap_only': mocap_only, 'pressure_imu_compass': pressure_imu_compass}


def suite(name, **kw) -> Suite:
    return SUITES[name](**kw)


# ----------------------------------------------------------------------------- commands
# extra command-side streams a stack logs at issue time, each a dict of (N, k) fields: the controller reference
# (``setpoint``: pos/rpy world NED, lin/ang body; NaN = axis not regulated) and raw operator sticks (``pilot``: axes)
DICT_STREAMS = ('setpoint', 'pilot')


def as_commands(c):
    """dict(t, thrusters (N,n) in [-1,1] or pwm (N,n) us, body (N,6), marks (N,), setpoint {field: (N,k)},
    pilot {axes: (N,k)}) or a list of such records."""
    if c is None:
        return None
    if isinstance(c, (list, tuple)):
        keys = set().union(*[r.keys() for r in c])
        c = {k: np.array([r[k] for r in c]) for k in keys}
    out = {'t': np.asarray(c['t'], float)}
    if c.get('thrusters') is not None:
        out['thrusters'] = np.asarray(c['thrusters'], float).reshape(len(out['t']), -1)
    elif c.get('pwm') is not None:
        out['thrusters'] = (np.asarray(c['pwm'], float).reshape(len(out['t']), -1) - 1500.0) / PWM_HALF_US
    if c.get('body') is not None:
        out['body'] = np.asarray(c['body'], float).reshape(len(out['t']), -1)
    if c.get('marks') is not None:
        out['marks'] = np.asarray(c['marks'], float).reshape(-1)
    for name in DICT_STREAMS:
        if c.get(name) is not None:
            out[name] = {k: np.asarray(v, float).reshape(len(out['t']), -1) for k, v in c[name].items()}
    out['segments'] = c.get('segments')
    return out


def _command_timing(cfg, t_issue, dom, rng):
    """Issued commands logged at issue time (one record per command) unless issued faster than the logger's rate,
    in which case the logger samples the latest command at its own rate."""
    if len(t_issue) > 1 and np.median(np.diff(t_issue)) < 0.8 / cfg.rate:
        return schedule(cfg, t_issue[0], t_issue[-1] + 1e-9, dom, rng)
    tm = receive(t_issue, cfg, dom, rng)
    return tm.keep(burst_mask(t_issue, cfg, rng))


# ----------------------------------------------------------------------------- make_log
def session_domains(suite, seed, skew=True):
    """The log's clock domains (vehicle + any other computer), drawn once per (suite, seed)."""
    doms = {s.clock.domain for s in suite.sensors} | {'vehicle'}
    doms |= {s.log_clock.domain for s in suite.sensors if s.log_clock}
    return draw_domains(sorted(doms), _rng(seed, '__clock__'), skew=skew)


def sensor_timing(spec, seed, tau0, tau1, domains):
    """(Timing, rng) of one sensor over the session; the rng continues into its telemetry copy's schedule."""
    rng = _rng(seed, spec.name)
    return schedule(spec.clock, tau0, tau1, domains[spec.clock.domain], rng), rng


def sensor_for(spec, pool):
    """The sensor object with the pool attached where it takes one."""
    sen = spec.sensor
    if pool is not None and hasattr(sen, 'pool') and getattr(sen, 'pool') is None:
        sen = replace(sen, pool=pool)
    return sen


def telemetry_mask(t_emit, suite):
    """When the stack's estimator runs faster than the logged odometry (an onboard EKF whose telemetry copy is logged
    at a lower rate), the logger keeps the newest output at each telemetry tick; otherwise every output."""
    t_emit = np.asarray(t_emit, float)
    keep = np.ones(len(t_emit), bool)
    if suite.ekf is None or suite.ekf.rate <= 1.5 * suite.odom.rate or not len(t_emit):
        return keep
    T = 1.0 / suite.odom.rate
    nxt = t_emit[0]
    for i, te in enumerate(t_emit):
        keep[i] = te >= nxt - 1e-12
        if keep[i]:
            nxt += T * max(1, int((te - nxt) // T) + 1)
    return keep


def make_log(truth_records, commands, suite, seed, pool=None, hidden=None, skew=True, online=None,
             heading_fault=None) -> Log:
    """The Log a team would have recorded. ``suite`` is a Suite or a preset name. ``hidden`` (a dict, optional) is
    filled with what the tool must not see: clock offsets, realised biases and mount errors, EKF internals.

    ``online`` (from world.online, a closed-loop session): ``span`` (tau0, tau1) the schedules were drawn on,
    ``internal`` {sensor: (Timing kept, fields, info)} for the sensors the stack consumed live, and ``odom``
    (Stream, info) the estimate the controller actually used; those are logged as they happened instead of being
    re-simulated, every other stream is simulated here as usual. ``heading_fault`` (a HeadingFault, e.g. from
    ``Faults.heading_fault``) overrides the suite's for the post-hoc odometry (live sessions apply it online)."""
    if isinstance(suite, str):
        suite = SUITES[suite]()
    truth = as_truth(truth_records)
    tau0, tau1 = online['span'] if online is not None else truth.span
    domains = session_domains(suite, seed, skew)
    pool = as_pool(pool)
    H = {'domains': {k: {'offset': d.offset, 'drift': d.drift} for k, d in domains.items()}, 'sensors': {}}
    internal, streams = {}, {}
    for spec in suite.sensors:
        tm, rng = sensor_timing(spec, seed, tau0, tau1, domains)
        if online is not None and spec.name in online['internal']:
            tm, fields, info = online['internal'][spec.name]
        else:
            fields, ok, info = sensor_for(spec, pool).measure(truth, tm.tau, _rng(seed, spec.name + '/measure'))
            tm = tm.keep(ok)
            fields = {k: np.asarray(v)[ok] for k, v in fields.items()}
        H['sensors'][spec.name] = info
        internal[spec.name] = dict(fields, t=tm.t, t_rx=tm.t_rx)      # what the stack gets: no true time
        if not spec.logged:
            continue
        if spec.log_clock is not None:                # telemetry: latest internal sample at the log rate
            lc = schedule(spec.log_clock, tau0, tau1, domains[spec.log_clock.domain], rng)
            j = np.searchsorted(tm.tau, lc.tau, side='right') - 1
            m = j >= 0
            j = j[m]
            uniq = np.r_[True, np.diff(j) > 0]
            j = j[uniq]
            t_rx = np.maximum(lc.t_rx[m][uniq], tm.t_rx[j])
            streams[spec.name] = Stream(tm.t[j], dict({k: v[j] for k, v in fields.items()}, t_rx=t_rx))
        else:
            streams[spec.name] = Stream(tm.t, dict(fields, t_rx=tm.t_rx))
    # the stack's estimator -> odom
    if online is not None:
        streams['odom'], H['odom'] = online['odom']
    else:
        rng = _rng(seed, 'odom')
        if suite.ekf is not None:
            res = run_ekf(internal, suite.ekf, rng)
        else:
            src = suite.pose_src
            res = run_pose_filter(internal, suite.odom.rate, rng, src=src, mount=suite.spec(src).sensor.mount)
        H['odom'] = res['info']
        hf = heading_fault if heading_fault is not None else suite.heading_fault
        if hf is not None and len(res['t']):
            d = hf.draw(res['t'], _rng(seed, 'heading_fault'))
            rpy, l2 = apply_heading_fault(res['rpy'], res['lin'], d)
            res = dict(res, rpy=rpy, lin=l2)
            H['odom'] = dict(H['odom'], heading_fault_rad=d)
        t = res['t']
        keep = np.r_[True, np.diff(t) > 0] if len(t) else np.zeros(0, bool)
        keep &= telemetry_mask(res['t_emit'], suite)
        keep &= burst_mask(t, suite.odom, rng)
        a = ages(suite.odom, len(t), rng)
        t_rx = np.maximum.accumulate(np.maximum(t + a, res['t_emit'])) if len(t) else t
        streams['odom'] = Stream(t[keep], {k: res[k][keep] for k in ('pos', 'rpy', 'lin', 'ang')} |
                                 {'t_rx': t_rx[keep]})
    # commands
    cmd = as_commands(commands)
    meta_cmd = {}
    if cmd is not None:
        for name, cfg in suite.commands.items():
            if name not in cmd:
                continue
            rng = _rng(seed, 'cmd_' + name)
            tm = _command_timing(cfg, cmd['t'], domains[cfg.domain], rng)
            idx = np.clip(np.searchsorted(cmd['t'], tm.tau + 1e-12, side='right') - 1, 0, len(cmd['t']) - 1)
            vals = cmd[name][idx]
            if name == 'thrusters':
                vals = np.round(np.clip(vals, -1, 1) * PWM_HALF_US) / PWM_HALF_US
                key = 'a'
            else:
                key = 'e'
            streams[name] = Stream(tm.t, {key: vals, 't_rx': tm.t_rx})
        for name in DICT_STREAMS:                     # logged by the stack at issue time, like the body command
            if name not in cmd:
                continue
            cfg = suite.commands.get(name) or suite.commands.get('body') or StreamConfig(
                50, 0.002, src='ASSUMED as the body command')
            rng = _rng(seed, 'cmd_' + name)
            tm = _command_timing(cfg, cmd['t'], domains[cfg.domain], rng)
            idx = np.clip(np.searchsorted(cmd['t'], tm.tau + 1e-12, side='right') - 1, 0, len(cmd['t']) - 1)
            streams[name] = Stream(tm.t, {k: v[idx] for k, v in cmd[name].items()} | {'t_rx': tm.t_rx})
            meta_cmd.setdefault(name, {'rate_hz': cfg.rate, 'latency_s': cfg.latency,
                                                    'clock_domain': cfg.domain})
        if 'marks' in cmd:
            dv = domains['vehicle']
            streams['marks'] = Stream(dv(cmd['t']), {'id': np.round(cmd['marks']), 't_rx': dv(cmd['t'])})
    if suite.battery is not None and np.isfinite(truth.volt).any():
        rng = _rng(seed, 'battery')
        tm = schedule(suite.battery, tau0, tau1, domains[suite.battery.domain], rng)
        f, ok, info = BatterySensor().measure(truth, tm.tau, rng)
        tm = tm.keep(ok)
        streams['battery'] = Stream(tm.t, {'v': f['v'][ok], 't_rx': tm.t_rx})
    meta = {
        'source': 'world.logs.make_log', 'suite': suite.name, 'seed': int(seed),
        'frames': {'body': 'FRD', 'world': 'NED'},
        'clock': 't = source stamp, t_rx = logger receipt (per stream, same clock unless the stream says otherwise)',
        'streams': {s.name: {'rate_hz': (s.log_clock or s.clock).rate, 'latency_s': (s.log_clock or s.clock).latency,
                             'clock_domain': (s.log_clock or s.clock).domain}
                    for s in suite.sensors if s.logged},
        'sensors': {s.name: s.sensor.describe() for s in suite.sensors},
        'odom': {'rate_hz': suite.odom.rate, 'latency_s': suite.odom.latency,
                 'estimator': 'ekf' if suite.ekf else 'pose_filter',
                 'aids': list(suite.ekf.aids) if suite.ekf else [suite.pose_src]},
    }
    for name, cfg in suite.commands.items():
        meta['streams'][name] = {'rate_hz': cfg.rate, 'latency_s': cfg.latency, 'clock_domain': cfg.domain}
    meta['streams'].update(meta_cmd)
    if cmd is not None and cmd.get('segments') is not None:
        meta['segments'] = list(cmd['segments'])
    if hidden is not None:
        hidden.update(H)
    return Log(meta, streams)
