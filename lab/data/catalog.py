"""Catalog of real-platform data sets, each loadable as hydroid.log.Log sessions with a VehicleSpec and a ROLE.

SPLIT POLICY (read before using any of this to train or select anything)
  Roles are assigned per PLATFORM (one physical vehicle), never per log or per session, so no vehicle is in both
  training and validation:
    'prior'       may be used to TRAIN learned priors and method selectors (G1, G2) and for any development look.
    'validation'  held out: never trained on, never used to tune; fitted and scored only at milestones (one command
                  on a tagged commit, logged in LOG.md). Loading and schema checks are fine; label statistics,
                  envelopes and fits are not (outside milestones).
    'final'       the paper's final runs: same rules as 'validation', and looked at once per paper version.
  A data set normally has one role. Multi-vehicle corpora are split by vehicle inside the data set
  (``Dataset.role_of``): MBARI LRAUV holds whole vehicles out as 'validation'.
  Family overlap (stated, accepted): the BlueROV2 Heavy family is in 'prior' (D2 KTH, NTNU Ariel, PX4 public UUVs) and
  in 'validation' (D1 DFKI Genoa, OSL Heriot-Watt). Those validation sets therefore test a new unit, lab and payload
  of a known family, not a new family; new-family tests are wPCC (twin-screw ship model with rudders), the held-out
  MBARI vehicles and the owner's boat. DFKI built both D1's tank vehicle (validation) and DeepLeng (prior): different
  vehicles. The owner's boat has no logs on the PX4 public server that we know of (no PX4 in its stack).
  MBARI: whole vehicles triton and aku are 'validation' (rule: ranked 6th and 9th by 2023-26 logged hours, chosen
  from crawl metadata before any data look); the other eight LRAUVs are 'prior'.
  Not registered (owner decision 12-06): CNU Tug 1 catamaran and milliAmpere logs (no licence; permission pending);
  the old boat/Epsilon corpus (retired/uncertain status; local only).
  Guard: ``load(..., heldout_ok=False)`` refuses 'validation'/'final' sessions; ``iter_logs('prior')`` only ever
  yields 'prior' sessions; ``check_split()`` asserts the platform sets are disjoint.

Specs: unknowns are recorded in ``spec.prior['assumed']`` as 'ASSUMED: value (source/reason)'. A learned prior must not
treat assumed fields as labels.

Licences were checked against the scout's notes (docs/knowledge/lit/DATASETS_2026-12-07.md) and, where possible,
the source's own metadata on 2026-12-07. Data stay under /data/hydroid/ext/<name>/{raw,derived} (never committed).

    from lab.data import catalog as C
    for name, sess, log, spec in C.iter_logs('prior'): ...
    C.summary_rows()                     # one row per data set (static facts)
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass, field

ROLES = ('prior', 'validation', 'final')


@dataclass
class Dataset:
    name: str
    vehicle_type: str
    role: str
    licence: str
    url: str
    citation: str
    channels: str
    rates: str
    environment: str
    amount: str
    local: str
    module: str                       # lab.data.<module> with sessions(), load(session), spec(log), [platform()]
    truth: str = ''
    supports: str = ''                # what it can be used for
    cannot: str = ''                  # what it cannot support
    notes: str = ''
    loader_fns: tuple = ('sessions', 'load', 'spec')
    role_by_platform: dict = field(default_factory=dict)   # platform -> role (multi-vehicle sets)

    def _m(self):
        return importlib.import_module(f'lab.data.{self.module}')

    def _fn(self, i):
        return getattr(self._m(), self.loader_fns[i])

    def sessions(self):
        try:
            return list(self._fn(0)())
        except (FileNotFoundError, OSError, IndexError):
            return []

    def platform(self, session, log=None):
        m = self._m()
        if hasattr(m, 'platform_of'):
            return m.platform_of(session)
        if hasattr(m, 'platform') and log is not None:
            return m.platform(log)
        return f'{self.name}:{self.name}'

    def role_of(self, session, log=None):
        if not self.role_by_platform:
            return self.role
        return self.role_by_platform.get(self.platform(session, log), self.role)

    def load(self, session):
        return self._fn(1)(session)

    def spec(self, log=None):
        return self._fn(2)(log)


_DEV = ('devsets',)
DATASETS = {d.name: d for d in [
    # ------------------------------------------------------------------------------------------------ prior
    Dataset('px4_public', 'small boats (differential, Ackermann, mecanum) and PX4 UUVs (BlueROV2-class 6-DOF)',
            'prior', 'CC-BY (PX4 Flight Review public logs; flight_review PR #302, Jan 2025; version unstated)',
            'https://review.px4.io (dbinfo: https://cdn.logs.px4.io/dbinfo.json)',
            'PX4 Flight Review public log database; cite per-log URL review.px4.io/plot_app?log=<id>',
            'actuator_motors (normalised), actuator_servos, actuator_outputs PWM, thrust/torque setpoints, '
            'sensor_combined IMU, GPS, EKF2 local position + attitude, battery, nav/arming state',
            'IMU ~200 Hz, motors/outputs ~10 Hz, setpoints 50 Hz, EKF 10 Hz, GPS 1-5 Hz',
            'field (mostly unknown water bodies)',
            '156 logs, 45 vehicles, ~24 h (>= 60 s armed, deduplicated; 8 logs with an implausible thruster mapping '
            'dropped, listed in derived/_usable.json)',
            '/data/hydroid/ext/px4/{raw,derived}', 'px4',
            truth='onboard EKF only (GNSS/baro/IMU): no external truth',
            supports='learned prior context (many hulls), commands->IMU response, fit-some/predict-held-out per '
                     'vehicle, robustness to field data',
            cannot='accuracy claims (no truth); geometry and mass mostly ASSUMED; rudder/servo angles unmapped',
            notes='SITL removed (dbinfo sys_hw and file ver_hw); byte-identical and same (vehicle, UTC start) logs '
                  'deduplicated; platform = sys_uuid; px4.tidy: streams time-sorted, NaN motor = 0, idle trailing '
                  'motor columns dropped / padded to CA_ROTOR_COUNT',
            loader_fns=('sessions', 'load', 'spec')),
    Dataset('dfki_deepleng', 'torpedo AUV 3.0 x 0.28 m, ~130 kg, pan-tilt main thruster + 2 T200 sway',
            'prior', 'CC BY 4.0 (Zenodo API 2026-12-07)',
            'https://zenodo.org/records/7035132 , /7035119 , /7035064',
            'Wehbe, Hildebrandt, Creutz, Wirtz (DFKI), Zenodo 2022; Hildebrandt et al., OCEANS 2022, '
            'doi 10.1109/OCEANS47191.2022.9977094',
            'thruster speeds (main joint_out, sway status), main target/actual (1 Hz), vector angle command '
            '(pitch/tilt, yaw/pan; 7035132 only), KVH 1750 FOG IMU, Nortek DVL, USBL 2-D, CTD pressure/depth, '
            'pose estimator (7035064/7035119). IMU (180 deg) and DVL (45 deg) mounting rotations from each record\'s '
            'config.yml applied and checked against the pose estimator',
            'IMU ~130 Hz, DVL ~10 Hz, CTD ~10 Hz, USBL ~1 Hz, sway ~65 Hz, main ~10 Hz',
            'ice-covered lake (Torneträsk, Abisko), field', '3 runs, 30 + 37 + 20 min',
            '/data/hydroid/ext/dfki_deepleng_abisko/{raw,derived}', 'deepleng',
            truth='DFKI pose estimator (DVL/IMU/USBL fusion) or dead-reckoned stand-in: no external truth',
            supports='slender-AUV prior context, vectored-thrust response, DVL/pressure sensor suites (H4)',
            cannot='accuracy claims; thrust in N (RPM->N map not given); pan-tilt measured angle (commands only)'),
    Dataset('ntnu_ariel', 'BlueROV2 Heavy-based ROV with Alphasense payload', 'prior',
            'BSD-3-Clause (HF dataset card, checked 2026-12-07)',
            'https://huggingface.co/datasets/ntnu-arl/underwater-datasets (mclab-2023-multicam/subset-3-mocap-gt)',
            'Singh, Dharmadhikari, Alexis, arXiv 2310.16658 (ICRA 2024)',
            'RC out PWM ch1-8, Pixhawk IMU, static pressure, Alphasense IMU (payload frame), mocap .tum, autopilot '
            'pose, ROVIO odometry', 'mocap 50 Hz, PWM ~20 Hz, IMU ~40 Hz, pressure ~20 Hz',
            'NTNU MC-Lab basin (40 x 6.45 x 1.5 m)', '6 trajectories, 303-406 s (~36 min)',
            '/data/hydroid/ext/ntnu_ariel/{raw,derived} (bags streamed on box 3, never stored)', 'ariel',
            truth='Qualisys mocap (cleaned, piecewise)',
            supports='4th lab/payload of the BlueROV2 Heavy family with external truth; ArduSub PWM',
            cannot='new vehicle family; roll/pitch axis alignment of the mocap body unverified (yaw verified)'),
    Dataset('cnr_swamp', 'SWAMP catamaran 1.23 x 1.1 m, 4 azimuth pump-jets', 'prior',
            'CC BY 4.0 (Zenodo access_right open, 2026-12-07)', 'https://zenodo.org/records/7825000',
            'zig-zag: Ferretti, Motta, Bibuli (CNR-INM), Zenodo 7825000 (2023); BTS 2023: Aracri, Odetti, Bibuli, '
            'Zenodo 10209891 (CC BY 4.0, open); vehicle: Odetti et al., Ocean Eng. 216:108205 (2020)',
            'per thruster measured rpm and azimuth (+ thrust force in the zig-zag), currents, references; '
            'GNSS-INS pose/velocities/rates (zig-zag) or filter estimates (BTS)', '10-12 Hz',
            'Venice lagoon (zig-zag); sea off Montenegro (BTS 2023)',
            '3 runs: 58 s zig-zag + 2 closed-loop LOS runs (~3.4 min each)',
            '/data/hydroid/ext/cnr_swamp_zigzag, /data/hydroid/ext/cnr_swamp_bts2023', 'swamp',
            truth='GNSS-INS / filter estimates (onboard)',
            supports='azimuth-thruster/allocation check with measured per-thruster rpm, angle and force',
            cannot='fitting a vessel (~8 min, BTS closed loop at constant surge); external truth'),
    Dataset('otter_oslomet', 'Maritime Robotics Otter, 2 m twin hull, differential thrust', 'prior',
            'MIT (repo LICENSE, @96fb445)', 'https://github.com/LSJohnsen/Otter-USV',
            'L. S. Johnsen (OsloMet), Otter-USV repository 2024-2026; vehicle model: Fossen, PythonVehicleSimulator',
            'tau_X / tau_N force demands (and $PMARMAN X/N as sent), GNSS lat/lon, SOG/COG, AHRS attitude, body '
            'rates; derived surge/sway (2026)', '~9 Hz (2024), 3-9 Hz (2026)', 'Oslo harbour, field',
            '51 runs (~1.3 h): 2024 manual/controller, 2026 PID/MPC/NMPC/DRL experiments',
            '/data/hydroid/ext/oslomet_otter_lsjohnsen/raw', 'otter', truth='GNSS + AHRS (vendor)',
            supports='commercial twin-hull context; high-speed (to ~3.5 m/s) surge/yaw response',
            cannot='propeller-level commands (vendor allocator, mapping ASSUMED); external truth; mostly closed '
                   'loop', notes='simulator CSVs (simTime) and byte duplicates excluded'),
    Dataset('mbari_lrauv', 'Tethys-class LRAUVs (2.3 m torpedo; prop, rudder, elevator, mass shifter, buoyancy)',
            'prior', "MBARI terms; research/non-commercial use, owner's judgment 12-06",
            'https://dods.mbari.org/data/lrauv/<vehicle>/missionlogs/',
            'MBARI LRAUV mission logs; vehicle: Hobson et al., IEEE/OES AUV 2012',
            'propeller rate (measured + command), rudder/elevator angle (measured + command), mass position, '
            'buoyancy, AHRS attitude, depth, speed through water, dead-reckoned position, DVL (some), GPS (surface)',
            'AHRS ~2-3 Hz, depth ~2.5 Hz, actuators on change', 'Monterey Bay and other deployments, field',
            '160 logs, ~308 h selected (10 vehicles x ~30 h; 0.5-4 h logs round-robin over 2023-26 deployments)',
            '/data/hydroid/ext/mbari_lrauv/{meta,derived} (raw .nc4 on box 3 only)', 'mbari',
            truth='onboard dead reckoning + AHRS (GPS at surface): not external truth',
            supports='fin/torpedo AUV prior (control surfaces, H3), long missions, trim/buoyancy drift',
            cannot='fast dynamics (2-3 Hz attitude, no gyro); accuracy claims; mass per vehicle (ASSUMED)',
            notes='split by vehicle: triton and aku held out whole as validation',
            role_by_platform={'mbari:triton': 'validation', 'mbari:aku': 'validation'}),
    Dataset('d2_kth', 'BlueROV2 Heavy (PX4) in the KTH Marinarium', 'prior', 'MIT (repo)',
            'https://github.com/ViktorNfa/bluerov2_dynamics', 'Torroba et al. 2026, arXiv:2602.23053',
            'PX4 actuator_motors, IMU, attitude, battery, mode flags, mocap pose + twist',
            'motors ~20 Hz?, IMU ~200 Hz, mocap ~50-100 Hz', 'basin (mocap)', '3 bags, ~50 min',
            '~/.cache/hydroid-data/d2_marinarium', 'devsets', truth='mocap pose and twist',
            supports='dev platform (already used in development)', cannot='held-out claims (it is dev data)',
            loader_fns=('d2_sessions', 'd2_load', 'd2_spec')),
    # ------------------------------------------------------------------------------------------------ held out
    Dataset('d1_dfki', 'BlueROV2 standard frame + gripper + ballast, tethered', 'validation',
            'CC BY 4.0', 'https://zenodo.org/records/17360027',
            'Khanmeh, Wehbe, Simetti, Indiveri, Sci. Data 13:35 (2026), doi 10.1038/s41597-025-06347-0',
            'RC out PWM 6 ch, RC in, IMU, attitude, pressure, battery, mocap pose/velocity, tether load cell',
            'telemetry 10 Hz, mocap 250 Hz, tether 2 kHz', 'DFKI basin 23 x 19 x 8 m', '14 runs',
            '~/.cache/hydroid-data/d1_dfki_genoa', 'devsets', truth='Qualisys mocap 250 Hz',
            supports='V1 milestone check (real ROV, another lab)', cannot='training or tuning (held out)',
            loader_fns=('d1_sessions', 'd1_load', 'd1_spec')),
    Dataset('osl', 'BlueROV2 Heavy, Heriot-Watt OSL tank', 'validation',
            "no licence file; the owner holds the authors' permission (12-06); local use only",
            'https://github.com/oceansystemslab/Bluerov2_trajectory_dataset', 'Heriot-Watt OSL (no paper given)',
            'pwm 1-8, pose, body velocities (+ derived wrench, not used)', '10 Hz (row index)', 'tank',
            '39 CSV runs', '~/.cache/hydroid-data/osl', 'devsets', truth='tank tracking (source not stated)',
            supports='V1b milestone check', cannot='training or tuning (held out); IMU/depth absent',
            notes='one earlier dev look (PEM 2.09 vs prior 1.80 m) is recorded in BENCHMARKS',
            loader_fns=('osl_sessions', 'osl_load', 'osl_spec')),
    Dataset('wpcc', '5 m twin-screw twin-rudder ship model (wind-powered car carrier)', 'validation',
            'CC BY 4.0', 'https://doi.org/10.17632/j5zdrhr9bf.4',
            'Alexandersson (SSPA), Mendeley Data v4 2024; Alexandersson et al., Ocean Eng. 2024',
            'rudder angle, per-propeller rpm, thrust, torque; x0, y0, z0, roll, pitch, psi; 3 accelerometers',
            '100 Hz', 'SSPA Maritime Dynamics Laboratory basin', '7 runs (3 reference speed, 4 zig-zags), ~7 min',
            '/data/hydroid/ext/wpcc', 'wpcc', truth='basin tracking (external)',
            supports='V2 milestone: rudder/control-surface card, measured thrust', cannot='training (held out); '
            'speed changes (constant rpm per run)'),
    Dataset('owner_nov_bags', "the owner's omni-X boat (4 x T200), hydroid watch sessions", 'final',
            "owner's data (local only, never committed)", '~/boatdata (local)', 'owner, Nov 24-28 2026',
            'odom (team EKF 100 Hz), thruster PWM 20 Hz, IMU, battery, cmd_vel; /odom/global reference',
            'odom 100 Hz, PWM 20 Hz', 'field (lake/pool)', '16 bags', '~/boatdata', 'devsets',
            truth='team EKF; GNSS-fused odom as scorer-only reference',
            supports="the paper's final real-boat runs", cannot='training or tuning',
            loader_fns=('nov_sessions', 'nov_load', 'nov_spec')),
]}


def get(name):
    return DATASETS[name]


def by_role(role):
    return [d for d in DATASETS.values() if d.role == role or role in d.role_by_platform.values()]


def sessions(name, role=None):
    """[(session, role)] of a data set (role per platform for multi-vehicle sets; platform needs no log load when the
    module provides platform_of())."""
    d = DATASETS[name]
    out = [(s, d.role_of(s)) for s in d.sessions()]
    return [x for x in out if role is None or x[1] == role]


def load(name, session, heldout_ok=False):
    d = DATASETS[name]
    r = d.role_of(session)
    if r != 'prior' and not heldout_ok:
        raise PermissionError(f'{name}/{session} has role {r!r}: held out (pass heldout_ok=True only for loading/'
                              'schema checks or a milestone run)')
    log = d.load(session)
    log.meta.setdefault('dataset', name)
    log.meta['catalog_role'] = r
    log.meta['platform'] = d.platform(session, log)
    return log


def spec(name, log=None):
    return DATASETS[name].spec(log)


SKIPPED = []          # (dataset, session, error) of sessions iter_logs could not load


def iter_logs(role='prior', names=None):
    """Yield (dataset, session, Log, VehicleSpec) for every session with this role."""
    for name, d in DATASETS.items():
        if names and name not in names:
            continue
        for s, r in sessions(name):
            if r != role:
                continue
            try:
                log = load(name, s, heldout_ok=(role != 'prior'))
            except (ValueError, KeyError, IndexError, OSError) as e:      # a corrupt session: skip, say so
                SKIPPED.append((name, s, repr(e)[:200]))
                continue
            yield name, s, log, d.spec(log)


def platforms(role=None):
    """{platform: {roles}} over all data sets (sessions listed, platform from module helpers)."""
    out = {}
    for name, d in DATASETS.items():
        for s in d.sessions():
            p = d.platform(s)
            out.setdefault(p, set()).add(d.role_of(s))
    return out if role is None else {p: r for p, r in out.items() if role in r}


def check_split():
    bad = {p: r for p, r in platforms().items() if len(r) > 1}
    if bad:
        raise AssertionError(f'platforms in more than one role: {bad}')
    return True


# ------------------------------------------------------------------------------------------------ schema
REQUIRED_META = ('dataset', 'run', 'licence', 'source', 'vehicle_key', 'truth')


def check(log, spec):
    """List of schema problems of a catalog Log against its spec ([] = ok)."""
    import numpy as np
    errs = []
    for k in REQUIRED_META:
        if k not in log.meta:
            errs.append(f'meta.{k} missing')
    if 'odom' not in log:
        errs.append('no odom stream')
    else:
        od = log['odom']
        for f in ('pos', 'rpy', 'lin', 'ang'):
            if f not in od.data or od[f].shape != (len(od.t), 3):
                errs.append(f'odom.{f} missing or not (N, 3)')
        if 'rpy' in od.data and np.nanmax(np.abs(od['rpy'])) > np.pi + 1e-6:
            errs.append('odom.rpy outside +-pi')
    if 'thrusters' not in log:
        errs.append('no thrusters stream')
    else:
        a = log['thrusters']['a']
        if a.ndim != 2 or a.shape[1] != spec.n:
            errs.append(f'thrusters.a {a.shape} vs spec.n {spec.n}')
        fin = a[np.isfinite(a)]
        if fin.size and np.mean(np.abs(fin) > 1.05) > 0.01:
            errs.append(f'thrusters.a beyond +-1.05 in {np.mean(np.abs(fin) > 1.05):.1%} of samples')
    nst = len(spec.steered)
    if nst and 'steer' in log and log['steer']['a'].reshape(len(log['steer'].t), -1).shape[1] < nst:
        errs.append('steer.a has fewer columns than steered thrusters')
    if spec.surfaces and 'surfaces' in log and log['surfaces']['a'].shape[1] != len(spec.surfaces):
        errs.append('surfaces.a columns != len(spec.surfaces)')
    for n, s in log.streams.items():
        if s.t.size and not np.all(np.isfinite(s.t)):
            errs.append(f'{n}.t not finite')
        if s.t.size > 1 and np.any(np.diff(s.t) < 0):
            errs.append(f'{n}.t not sorted')
    if 'assumed' not in (spec.prior or {}):
        errs.append('spec.prior has no assumed record')
    return errs


def consistency(log, speed_min=0.2):
    """Frame/sign sanity numbers (no model, no fit): {'yawrate_vs_odom_r', 'yawrate_vs_gyro_r': correlations of the
    differentiated yaw (1 s) with odom.ang r and the IMU gyro z; 'course_minus_yaw_deg': median over moving samples
    (|v| > speed_min) of the course of the position track minus the yaw (about 0 for a forward-moving hull, and the
    crab angle otherwise); 'u_pose_vs_odom': correlation of the pose-differentiated surge with odom.lin u}.
    A wrong axis order or sign shows up as a correlation near 0 or negative, or a course offset near +-90/180."""
    import numpy as np
    from . import extspec as X
    od = log['odom']
    out = {}
    if len(od.t) < 20:
        return out
    t = np.arange(od.t[0], od.t[-1], 0.1)                  # uniform grid: irregular stamps do not bias the rates
    yaw = np.interp(t, od.t, np.unwrap(od['rpy'][:, 2]))
    p = np.column_stack([np.interp(t, od.t, od['pos'][:, j]) for j in range(2)])
    k = 5
    i0, i1 = np.arange(len(t) - 2 * k), np.arange(2 * k, len(t))
    span = t[i1] - t[i0]
    tm = 0.5 * (t[i0] + t[i1])
    dy = (yaw[i1] - yaw[i0]) / span
    c = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-9 and np.std(b) > 1e-9 else float('nan')
    t = od.t
    out['yawrate_vs_odom_r'] = c(dy, np.interp(tm, t, od['ang'][:, 2]))
    if 'imu' in log and log['imu'].t.size > 10:
        g = log['imu']['gyro'][:, 2]
        ok = np.isfinite(g)
        out['yawrate_vs_gyro_r'] = c(dy, np.interp(tm, log['imu'].t[ok], g[ok]))
    vn, ve = (p[i1, 0] - p[i0, 0]) / span, (p[i1, 1] - p[i0, 1]) / span
    m = np.hypot(vn, ve) > speed_min
    if m.sum() > 10:
        d = (np.arctan2(ve, vn) - np.interp(tm, t, np.unwrap(od['rpy'][:, 2])) + np.pi) % (2 * np.pi) - np.pi
        out['course_minus_yaw_deg'] = float(np.degrees(np.median(d[m])))
        rpy_m = X.interp_angles(tm, t, od['rpy'])
        u_p = X.world_to_body(rpy_m, np.column_stack([vn, ve, np.zeros_like(vn)]))[:, 0]
        out['u_pose_vs_odom'] = c(u_p, np.interp(tm, t, od['lin'][:, 0]))
    return {k: round(v, 3) for k, v in out.items()}


def summary_rows():
    return [dict(name=d.name, role=d.role, vehicle=d.vehicle_type, licence=d.licence, amount=d.amount,
                 truth=d.truth, supports=d.supports, cannot=d.cannot) for d in DATASETS.values()]
