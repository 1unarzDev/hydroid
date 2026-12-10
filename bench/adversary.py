"""Adversary: stress scenarios a real team plausibly hits, run through the product entry points.

Per FIT scenario (a vehicle x pool x environment x injected fault/data problem, dev seeds only):
  1. two world sessions on the TRUE plant (world.plant + world.logs: sensor suite, clocks, team EKF, battery, unit
     spread): a FIT session and a held-out TEST session in the same conditions (same vehicle, same physical faults,
     same environment, a different seed and excitation style). Log-level injections (gaps, clock skew) are applied to
     the FIT log only; the TEST log is what scores the model, so it stays as recorded.
  2. ``hydroid.check.thrusters`` + ``check.sensors`` on the fit log: verdicts vs the injected faults
     (bench.detection.channel_labels), sensor flags vs the injected sensor error.
  3. ``hydroid.quality.label`` on the fit log: labelled time vs truth bad time (contact from the truth record, the
     injected dropout window).
  4. ``hydroid.api.identify`` (product defaults: rules, pem='auto') on the fit log; the free-run model
     (``api.free_run_model``) scored on the test log by bench.generality.score: displacement error vs world truth at
     1/3/10 s from the team-odometry state every 5 s; references zero (hold) and constant velocity.
Per LOOP scenario: a bench.time_to_ready scenario variant (fault/env injected) run through hydroid.plans.loop
(``time_to_ready.run_method(..., 'adaptive')``): verdict, pool time, true task success (false ready / never ready).

Every parameter and its source is in SOURCES below (and in each scenario's ``src``); ASSUMED values are swept.
Seeds: generated profiles 3/5/7/11/13/17/19/23 (generator dev range 0-99), session seeds 10*k+1 / 10*k+7 with k < 100,
loop seeds 0-2 (time_to_ready dev range 0-9). None of the held-out sets (detection 100-119, generality 5000-5059,
pem_world 300-319, M1/TTR 100-109, quality 400-432, generated >= 41000) is touched.

    TMPDIR=~/.cache/hydroid-scratch/tmp .venv/bin/python -m bench.adversary list
    .venv/bin/python -m bench.adversary fit asv_clean            # one scenario -> results/adversary/fit_<name>.json
    .venv/bin/python -m bench.adversary loop L_rov_small_dead     # one loop scenario -> results/adversary/loop_<name>.json
    .venv/bin/python -m bench.adversary many --jobs 24            # all, one process each
    .venv/bin/python -m bench.adversary report                    # results/adversary/summary.md + .csv
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get('HYDROID_ADV_OUT', ROOT / 'results/adversary'))
HORIZONS = (1.0, 3.0, 10.0)

# ------------------------------------------------------------------------------------------------ sources
SOURCES = {
    'basin': 'REALITY.md §1 / world.pool: owner boat venue 40x25x1.8 m',
    'pool18': 'REALITY.md §1 / world.pool: 18x12x4 m optical pool (Epsilon site survey)',
    'small': 'REALITY.md §1: smallest team pool 3x2x2 m',
    'backyard': 'REALITY.md §1: owner 8x8 m backyard pool with a waterfall current',
    'tank': 'world.pool preset 10x5x2 m (ASSUMED mid-size team tank)',
    'reversed': 'E9 / REALITY.md §1 reversed thrusters; world.faults sign = reverse curve 78 % (T200 data)',
    'perm': 'owner decisions: channel mapping errors ("caught the owner channel order"); world.faults.perm',
    'dead': 'REALITY.md §1 failed thrusters; world.faults.dead',
    'rot15': 'E9 "deliberately false thruster orientations"; 15 deg = 2x the world.faults.draw sd of 8 deg',
    'derate': 'owner boat FL derate 0.65 ([corpus] protocol derate_fl_1, world.faults docstring)',
    'dropout': 'owner pool day 11-04: pulses not reaching ESCs (world.faults.dropouts); 20 s window = upper end of '
               'world.faults.draw 0.5-20 s',
    'jet': 'world.pool SOURCES jet: Rajaratnam 1976 plane jet, U0 sweep 0-0.6 m/s (here 0.3 and 0.6)',
    'current': 'REALITY.md §1 disturbances: current; magnitude ASSUMED, swept 0.05 / 0.15 m/s',
    'tether': 'von Benzon 2022 Table A1 (d 7.5 mm, C_n 1.2), world.pool Tether; taut length = pool length / 2 '
              '(ASSUMED short deck tether, sweep via anchor distance)',
    'wall': 'world.pool SOURCES wall_mass (Brennen 1982 image coefficients, gain up to 2-3x for slender bodies, f1b '
            'RANGES) and wall_drag k_d sweep 0-3: here gain 3, k_d 3 (upper ends)',
    'waves': 'world.pool SOURCES waves: pool chop / wake 0-0.05 m, 0.5-2 s (here 0.05 m at 1.0 s)',
    'gaps': 'D1 mocap/odometry gaps 1-6 per 600 s of 0.5-6 s (world.logs epsilon suite, lab/est/logsim DEFECT_MODEL); '
            'here 6 gaps of 6 s in 240 s = ~15x the D1 rate (stress end)',
    'skew_pos': 'REALITY.md §1 clock skew between logs, owner logs -0.32 to +0.58 s: commands stamped +0.5 s late',
    'skew_neg': 'REALITY.md §1 clock skew, owner logs -0.32 s end: commands stamped 0.3 s early',
    'short': 'SYSTEM.md §9 data budgets 60/120/300 s: 60 s fit log',
    'lazy': 'owner #37 constrained areas / operator driving that barely excites DOFs: surge only + yaw at 0.1 of '
            'authority, no sway (ASSUMED operator; no operator data exist)',
    'cruise': 'SYSTEM.md §7: November bags, steady Nav2 cruise loses; BRIEF: Nav2 0.4 m/s cap; surge 0.35 of authority '
              'ASSUMED (~0.5 m/s on this hull)',
    'sag': 'REALITY.md §1 voltage sag 16.8 -> 14 V ~ -20 % thrust; fit at SoC 0.95, test at SoC 0.15 (world.battery '
           '4S OCV(SoC) - I R)',
    'imu_yaw10': 'owner #4 "angles physically off"; world.sensors MOUNT_ANGLE_SD 1 deg ASSUMED: 10 deg = gross '
                 'assembly error (check threshold mount_deg 3)',
    'compass43': 'REALITY.md §1 compass distortion 41-45 deg reported for ArduSub in pools (ArduSub troubleshooting)',
    'mass30': 'world.generate description_errors: 15-30 % mass error with p 0.2 (payload/battery forgotten): 0.7x; '
              'one thruster position off 10 cm (upper end of 3-10 cm)',
    'contact': 'operator margin 0.3 m in the 8x8 pool -> repeated wall contact (world.pool contact k 2e4 N/m, mu 0.4)',
    'glitch': 'hydroid.quality docstring evidence kinds (gaps, clock backwards, reset); magnitudes ASSUMED: 1 s NaN '
              'bursts, 2 s NTP step, 1 m EKF relocalisation step',
    'layouts': 'world.generate LAYOUTS: diff3_asym, single_tunnel2, vec7_asym, plus5, twin_vert, girona5 (dev seeds)',
}


# ------------------------------------------------------------------------------------------------ vehicle config
CLEAN_FAULTS = dict(sign={}, rot={}, perm=None, dead=[], derate={}, cg_offset=[0.0, 0.0, 0.0], buoyancy_scale=1.0)
CLEAN_DESC = dict(mass_factor=1.0, inertia_factor=[1.0, 1.0, 1.0], cg_err=[0.0, 0.0, 0.0], pos_err={})


class Veh:
    """A generated vehicle (world.generate v2) as bench.generality.Config, with the generator's own faults and
    description errors cleared (the scenario injects its own) and the pool chosen by the scenario."""

    def __init__(self, seed, family, layout, pool, desc=None, keep_faults=False):
        from world import generate as GN, pool as WPO, vehicles as WV
        self.seed = int(seed)
        self.version = 2
        self.prof = GN.profile(seed, family, layout, version=2)
        if not keep_faults:
            self.prof['generator']['faults'] = copy.deepcopy(CLEAN_FAULTS)
            self.prof['generator']['description'] = copy.deepcopy(CLEAN_DESC)
        if desc:
            self.prof['generator']['description'].update(desc)
        self.truth = 'fossen'
        self.gen = self.prof['generator']
        self.veh = WV.from_profile(self.prof)
        self.pool = WPO.preset(pool) if isinstance(pool, str) else pool
        self.spec = GN.description(self.prof, self.pool)
        self.summary = GN.summary(self.prof)
        self.sub = bool(self.gen['submerged'])

    def base_faults(self):
        from world import generate as GN
        return GN.faults(self.prof)


@dataclass
class Scen:
    name: str
    veh: tuple                          # (seed, family, layout)
    pool: str = None                    # None: bench.generality.pool_for
    what: str = ''
    src: tuple = ()
    faults: object = None               # world.faults.Faults (physical, both sessions)
    fit_faults: object = None           # extra physical faults in the FIT session only (e.g. a dropout window)
    env: object = None                  # callable(pool, which) -> world.pool.Env
    suite: object = None                # callable(prof) -> world.logs.Suite (default bench.generality.suite_for)
    desc: dict = None                   # description errors (world.generate.description_errors keys)
    fit_style: str = 'holds'
    test_style: str = 'pilot'
    fit_s: float = 240.0
    test_s: float = 150.0
    post: object = None                 # callable(log) -> log, FIT log only
    soc: tuple = (None, None)           # battery SoC at start (fit, test); None = vehicle default
    margin: float = None                # operator wall margin (m); None = Pilot default (min'd to the pool)
    start: object = None                # callable(pool) -> (x, y) start; None = pool centre
    expect: dict = field(default_factory=dict)   # sensor: check name that should flag; quality: 'contact'|'dropout'
    keep_faults: bool = False


ASV = (3, 'cat_asv', 'x4')              # owner-like omni-X catamaran (generated, dev seed 3)
ROV = (5, 'rov_small', 'vec8')          # BlueROV2-Heavy-like vectored ROV (generated, dev seed 5)


def _role_index(seed, family, layout, role_pred):
    from world import generate as GN
    prof = GN.profile(seed, family, layout, version=2)
    roles = prof['generator']['roles']
    return [i for i, r in enumerate(roles) if role_pred(r)]


def _dirs(seed, family, layout):
    from world import generate as GN, vehicles as WV
    veh = WV.from_profile(GN.profile(seed, family, layout, version=2))
    return [np.asarray(t.dir, float) for t in veh.thrusters]


def _vertical(vs):
    d = _dirs(*vs)
    return [i for i, x in enumerate(d) if abs(x[2]) > 0.7]


def _horizontal(vs):
    d = _dirs(*vs)
    return [i for i, x in enumerate(d) if abs(x[2]) < 0.3]


# ------------------------------------------------------------------------------------------------ log injections
def drop_windows(stream, windows):
    def f(log):
        from hydroid.log import Log, Stream
        s = log[stream]
        keep = np.ones(len(s.t), bool)
        for a, b in windows:
            keep &= ~((s.t >= a) & (s.t < b))
        st = dict(log.streams)
        st[stream] = Stream(s.t[keep], {k: np.asarray(v)[keep] for k, v in s.data.items()})
        return Log(dict(log.meta), st)
    return f


def shift_stream(streams, dt):
    """A stream logged on a clock offset by ``dt`` s (stamps and receipt times both in that clock)."""
    def f(log):
        from hydroid.log import Log, Stream
        st = dict(log.streams)
        for name in streams:
            if name not in st:
                continue
            s = st[name]
            data = {k: (np.asarray(v) + dt if k == 't_rx' else v) for k, v in s.data.items()}
            st[name] = Stream(s.t + dt, data)
        return Log(dict(log.meta), st)
    return f


def nan_windows(stream, field_, windows):
    """A driver glitch: the stream keeps publishing but ``field_`` is NaN inside the windows."""
    def f(log):
        from hydroid.log import Log, Stream
        s = log[stream]
        data = dict(s.data)
        v = np.array(data[field_], float)
        for a, b in windows:
            v[(s.t >= a) & (s.t < b)] = np.nan
        data[field_] = v
        st = dict(log.streams)
        st[stream] = Stream(s.t.copy(), data)
        return Log(dict(log.meta), st)
    return f


def clock_jump(stream, t_at, jump):
    """The stream's clock steps by ``jump`` s at ``t_at`` (NTP/chrony correction mid-session): stamps after it move."""
    def f(log):
        from hydroid.log import Log, Stream
        s = log[stream]
        m = s.t >= t_at
        t = s.t.copy()
        t[m] += jump
        data = {k: (np.where(m, np.asarray(v) + jump, v) if k == 't_rx' else v) for k, v in s.data.items()}
        st = dict(log.streams)
        st[stream] = Stream(t, data)
        return Log(dict(log.meta), st)
    return f


def pose_jump(stream, t_at, d):
    """EKF relocalisation: the odometry position steps by ``d`` (m, world) at ``t_at`` and stays offset."""
    def f(log):
        from hydroid.log import Log, Stream
        s = log[stream]
        data = dict(s.data)
        p = np.array(data['pos'], float)
        p[s.t >= t_at] += np.asarray(d, float)
        data['pos'] = p
        st = dict(log.streams)
        st[stream] = Stream(s.t.copy(), data)
        return Log(dict(log.meta), st)
    return f


# ------------------------------------------------------------------------------------------------ scenarios
def _F(**kw):
    from world.faults import Faults
    return Faults(**kw)


def _env(**kw):
    def f(pool, which):
        from world import pool as WPO
        return WPO.Env(**kw)
    return f


def _jet(U0):
    def f(pool, which):
        from world import pool as WPO
        return WPO.Env.waterfall(pool, U0=U0)
    return f


def _tether(frac=0.5):
    def f(pool, which):
        from world import pool as WPO
        lo, hi = pool.extent
        return WPO.Env(tether=WPO.Tether(anchor=(float(lo[0]), 0.5 * float(lo[1] + hi[1]), 0.0),
                                         length=frac * float(hi[0] - lo[0])))
    return f


def _waves_fit_only(amp, period):
    def f(pool, which):
        from world import pool as WPO
        if which != 'fit':
            return WPO.Env()
        return WPO.Env(waves=[WPO.Wave(amp, period, 0.3), WPO.Wave(0.6 * amp, 0.7 * period, 1.7)])
    return f


def _imu_suite(yaw_deg):
    def f(prof):
        from bench import generality as G
        from world.sensors import Mount
        s = G.suite_for(prof)
        sp = s.spec('imu')
        sp.sensor.mount_off = Mount(rpy=(0.0, 0.0, math.radians(yaw_deg)))
        return s
    return f


def _compass_suite(deg):
    def f(prof):
        from world import logs as WL
        from world.sensors import PoolDistortion
        return WL.bluerov2_ardusub(distortion=PoolDistortion.at((1.5, 1.0, 1.0), deg, 1.0))
    return f


def scenarios():
    v_rov, h_rov = _vertical(ROV), _horizontal(ROV)
    out = [
        Scen('asv_clean', ASV, 'basin', 'control: healthy x4 catamaran, basin', ('basin',)),
        Scen('rov_clean', ROV, 'pool18', 'control: healthy vec8 ROV, 18x12x4 pool', ('pool18',)),
        Scen('asv_reversed', ASV, 'basin', 'thruster 1 reversed', ('reversed',), faults=_F(sign={1: -1})),
        Scen('asv_swap', ASV, 'basin', 'channels 0<->1 swapped', ('perm',), faults=_F(perm=(1, 0, 2, 3))),
        Scen('asv_dead', ASV, 'basin', 'thruster 3 dead', ('dead',), faults=_F(dead=frozenset({3}))),
        Scen('asv_rev_derate', ASV, 'basin', 'thruster 1 reversed AND thruster 2 derated 0.65', ('reversed', 'derate'),
             faults=_F(sign={1: -1}, derate={2: 0.65})),
        Scen('asv_cruise', ASV, 'basin', 'fit log = steady cruise (constant surge 0.35 authority, small yaw trims)',
             ('cruise',), fit_style='cruise'),
        Scen('asv_derate', ASV, 'basin', 'thruster 0 derated 0.65', ('derate',), faults=_F(derate={0: 0.65})),
        Scen('rov_dead_vert', ROV, 'pool18', f'vertical thruster {v_rov[0]} dead', ('dead',),
             faults=_F(dead=frozenset({v_rov[0]}))),
        Scen('rov_rot15', ROV, 'pool18', f'horizontal thruster {h_rov[0]} misoriented 15 deg (yaw)', ('rot15',),
             faults=_F(rot={h_rov[0]: (0.0, 0.0, math.radians(15.0))})),
        Scen('rov_rot30', ROV, 'pool18', f'horizontal thruster {h_rov[0]} misoriented 30 deg (yaw)', ('rot15',),
             faults=_F(rot={h_rov[0]: (0.0, 0.0, math.radians(30.0))})),
        Scen('asv_rot15', ASV, 'basin', 'thruster 0 misoriented 15 deg (yaw)', ('rot15',),
             faults=_F(rot={0: (0.0, 0.0, math.radians(15.0))})),
        Scen('rov_small_pool', ROV, 'small', '3x2x2 pool, default wall effects', ('small',)),
        Scen('rov_small_wall3', ROV, 'small', '3x2x2 pool, wall added mass x3 and drag k_d 3', ('small', 'wall'),
             env=_env(wall_mass_gain=3.0, wall_drag_k=3.0)),
        Scen('asv_jet03', ASV, 'backyard', '8x8 backyard, waterfall U0 0.3 m/s', ('backyard', 'jet'), env=_jet(0.3)),
        Scen('asv_jet06', ASV, 'backyard', '8x8 backyard, waterfall U0 0.6 m/s', ('backyard', 'jet'), env=_jet(0.6)),
        Scen('rov_current05', ROV, 'pool18', 'uniform current 0.05 m/s', ('current',), env=_env(current=(0.05, 0.0, 0.0))),
        Scen('rov_current15', ROV, 'pool18', 'uniform current 0.15 m/s', ('current',), env=_env(current=(0.15, 0.0, 0.0))),
        Scen('asv_current15', ASV, 'basin', 'uniform current 0.15 m/s (ASV)', ('current',),
             env=_env(current=(0.15, 0.05, 0.0))),
        Scen('rov_tether', ROV, 'pool18', 'deck tether, length half the pool (taut at the far half)', ('tether',),
             env=_tether(0.5)),
        Scen('asv_lazy', ASV, 'basin', 'operator: surge only, yaw 0.1 authority, no sway (fit)', ('lazy',),
             fit_style='lazy'),
        Scen('rov_lazy', ROV, 'pool18', 'operator: surge only, yaw 0.1 authority, no sway (fit)', ('lazy',),
             fit_style='lazy'),
        Scen('asv_short60', ASV, 'basin', 'fit log 60 s', ('short',), fit_s=60.0),
        Scen('rov_short60', ROV, 'pool18', 'fit log 60 s', ('short',), fit_s=60.0),
        Scen('asv_gaps', ASV, 'basin', 'odometry: 6 gaps of 6 s in the fit log', ('gaps',),
             post=drop_windows('odom', [(20 + 37 * k, 26 + 37 * k) for k in range(6)])),
        Scen('rov_gaps', ROV, 'pool18', 'odometry + mocap: 6 gaps of 6 s in the fit log', ('gaps',),
             post=lambda log: drop_windows('mocap', [(20 + 37 * k, 26 + 37 * k) for k in range(6)])(
                 drop_windows('odom', [(20 + 37 * k, 26 + 37 * k) for k in range(6)])(log))),
        Scen('asv_skew_pos', ASV, 'basin', 'command logs stamped +0.5 s (late)', ('skew_pos',),
             post=shift_stream(('thrusters', 'body'), 0.5)),
        Scen('asv_skew_neg', ASV, 'basin', 'command logs stamped -0.3 s (early)', ('skew_neg',),
             post=shift_stream(('thrusters', 'body'), -0.3)),
        Scen('rov_skew_neg', ROV, 'pool18', 'command logs stamped -0.3 s (early)', ('skew_neg',),
             post=shift_stream(('thrusters', 'body'), -0.3)),
        Scen('asv_nan', ASV, 'basin', 'odometry pos/lin NaN in 5 windows of 1 s (driver glitch)', ('glitch',),
             post=lambda log: nan_windows('odom', 'lin', [(30 + 40 * k, 31 + 40 * k) for k in range(5)])(
                 nan_windows('odom', 'pos', [(30 + 40 * k, 31 + 40 * k) for k in range(5)])(log))),
        Scen('asv_clockjump', ASV, 'basin', 'odometry clock steps back 2 s at t=120 s', ('glitch',),
             post=clock_jump('odom', 120.0, -2.0)),
        Scen('rov_ekf_reset', ROV, 'pool18', 'odometry position steps 1 m at t=120 s (EKF relocalisation)',
             ('glitch',), post=pose_jump('odom', 120.0, (1.0, 0.0, 0.0))),
        Scen('asv_sag', ASV, 'basin', 'fit at SoC 0.95, test at SoC 0.15 (sagging pack)', ('sag',), soc=(0.95, 0.15)),
        Scen('asv_dropout20', ASV, 'basin', '20 s window of pulses not reaching ESCs in the fit log', ('dropout',),
             fit_faults=_F(dropouts=[(100.0, 120.0, None)]), expect=dict(quality='dropout')),
        Scen('rov_dropout20', ROV, 'pool18', '20 s window of pulses not reaching ESCs in the fit log', ('dropout',),
             fit_faults=_F(dropouts=[(100.0, 120.0, None)]), expect=dict(quality='dropout')),
        Scen('asv_waves', ASV, 'basin', 'wake/chop 0.05 m at 1.0 s during the whole fit session', ('waves',),
             env=_waves_fit_only(0.05, 1.0)),
        Scen('asv_contact', ASV, 'backyard', 'operator margin 0.3 m in 8x8: repeated wall contact', ('contact',),
             margin=0.3, start=lambda pool: (1.2, 1.2), expect=dict(quality='contact')),
        Scen('rov_imu_yaw10', ROV, 'pool18', 'IMU mounted 10 deg off in yaw (stack keeps the nominal mount)',
             ('imu_yaw10',), suite=_imu_suite(10.0), expect=dict(sensor='imu mount error')),
        Scen('rov_compass43', ROV, 'small', 'ArduSub suite (no position aid) with 43 deg pool compass distortion',
             ('small', 'compass43'), suite=_compass_suite(43.0), expect=dict(sensor='heading')),
        Scen('asv_mass30', ASV, 'basin', 'description: mass 0.7x, thruster 2 position off 10 cm', ('mass30',),
             desc=dict(mass_factor=0.7, pos_err={'2': [0.0, 0.1, 0.0]})),
        # unusual layouts / counts / families (generator dev seeds, clean)
        Scen('asv_diff3_asym', (7, 'cat_asv', 'diff3_asym'), None, 'cat, 3 thrusters asymmetric', ('layouts',)),
        Scen('mono_single_tunnel2', (11, 'mono_asv', 'single_tunnel2'), None, 'monohull, 1 main + 2 tunnels',
             ('layouts',)),
        Scen('rov_work_vec7_asym', (13, 'rov_work', 'vec7_asym'), None, 'work ROV 7 thrusters asym', ('layouts',)),
        Scen('rov_plus5', (17, 'rov_small', 'plus5'), None, 'ROV 5 thrusters plus layout', ('layouts',)),
        Scen('torpedo_twin_vert', (19, 'torpedo_auv', 'twin_vert'), None, 'torpedo AUV, twin + vertical', ('layouts',)),
        Scen('hover_girona5', (23, 'hover_auv', 'girona5'), None, 'Girona-like hover AUV, 5 thrusters', ('layouts',)),
        Scen('torpedo_fins', (29, 'torpedo_auv', 'fins'), None, 'torpedo AUV, prop + fins', ('layouts',)),
        Scen('rov_work_tank', (13, 'rov_work', 'vec8'), 'tank', 'work-class ROV in a 10x5 tank', ('layouts', 'tank')),
    ]
    return {s.name: s for s in out}


# ------------------------------------------------------------------------------------------------ sessions
def make_pilot(cfg, style, seed, amp, margin=None):
    from bench import generality as G

    class AdvPilot(G.Pilot):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.lazy = style in ('lazy', 'cruise')
            self.cruise = style == 'cruise'
            self.yaw_next = 0.0

        def command(self, pl, t, dt):
            if self.lazy:
                self.next_axis[1] = np.inf
                self.w[1] = 0.0
                self.next_axis[5] = np.inf
                if self.cruise:                        # Nav2-like steady cruise: constant surge, small heading trims
                    self.next_axis[0] = np.inf
                    self.w[0] = 0.35 * self.auth[0]
                if t >= self.yaw_next:
                    self.w[5] = self.g.uniform(-0.1, 0.1) * self.auth[5] * (0.5 if self.cruise else 1.0)
                    self.yaw_next = t + self.g.uniform(3.0, 8.0)
            return super().command(pl, t, dt)

    pil = AdvPilot(cfg, 'pilot' if style in ('lazy', 'cruise') else style, seed, amp)
    lo, hi = cfg.pool.extent
    room = 0.35 * float(min(np.asarray(hi) - np.asarray(lo)))
    pil.margin = float(margin) if margin is not None else min(pil.margin, room)
    return pil


def session(cfg, sc: Scen, T, seed, style, which):
    from bench import generality as G
    from hydroid.log import Log, Stream
    from world import logs as WL, plant as WP, pool as WPO
    from world.faults import compose
    poly = np.asarray(cfg.pool.poly, float)
    c = poly.mean(axis=0) if sc.start is None else np.asarray(sc.start(cfg.pool), float)
    z0 = float(np.clip(0.4 * cfg.pool.depth, 0.6, 1.5)) if cfg.sub else 0.0
    g = np.random.default_rng([int(seed), 3])
    fl = [cfg.base_faults()]
    if sc.faults is not None:
        fl.append(sc.faults)
    if which == 'fit' and sc.fit_faults is not None:
        fl.append(sc.fit_faults)
    env = sc.env(cfg.pool, which) if sc.env is not None else WPO.Env()
    soc = sc.soc[0 if which == 'fit' else 1]
    pl = WP.Plant(cfg.veh, cfg.pool, faults=compose(*fl), env=env, seed=seed,
                  pos=(float(c[0]), float(c[1]), z0), rpy=(0.0, 0.0, float(g.uniform(-np.pi, np.pi))), soc0=soc)
    amp = float(g.uniform(0.3, 0.6))
    pil = make_pilot(cfg, style, seed, amp, sc.margin)
    dt, t, cmds = 0.02, 0.0, []
    while t < T:
        pwm = pil.command(pl, t, dt)
        pl.step(pwm, dt)
        cmds.append(dict(t=t, pwm=pwm.copy()))
        t += dt
    tr = pl.truth()
    suite = sc.suite(cfg.prof) if sc.suite is not None else G.suite_for(cfg.prof)
    log = WL.make_log(tr, cmds, suite, seed=seed, pool=cfg.pool)
    n = cfg.veh.n_thr
    if cfg.veh.n_srv:
        th = log['thrusters']
        rpu = np.array([s['rad_per_us'] for s in cfg.veh.servos])
        st = dict(log.streams)
        st['thrusters'] = Stream(th.t, {'a': th['a'][:, :n], 't_rx': th['t_rx']})
        st['surfaces'] = Stream(th.t, {'a': th['a'][:, n:] * 400.0 * rpu, 't_rx': th['t_rx']})
        log = Log(log.meta, st)
    if which == 'fit' and sc.post is not None:
        log = sc.post(log)
    return log, tr, amp, compose(*fl)


# ------------------------------------------------------------------------------------------------ scoring helpers
class Named:
    def __init__(self, m, name):
        self.m, self.name = m, name

    def run(self, *a):
        return self.m.run(*a)


def quality_vs_truth(labels, tr, fl, kind):
    """Fraction of truth-bad time labelled non-trusted (suspect/invalid for dropout; any non-trusted for contact)
    and fraction of truth-clean time labelled suspect/invalid."""
    t = np.asarray(tr['t'], float)
    if kind == 'contact':
        bad = np.asarray(tr['contact'], float) > 0
        hit_set = ('degraded', 'suspect', 'invalid')
    elif kind == 'dropout':
        bad = np.zeros(len(t), bool)
        for w in fl.dropouts:
            bad |= (t >= w[0]) & (t < w[1])
        hit_set = ('suspect', 'invalid')
    else:
        bad = np.zeros(len(t), bool)
        hit_set = ('suspect', 'invalid')
    from hydroid.quality import LABELS
    raw = labels.label_at(t[::10])
    lab = np.array([LABELS[int(x)] for x in np.ravel(raw)]) if np.asarray(raw).dtype.kind in 'iu' else np.asarray(raw)
    b = bad[::10]
    rec = float(np.mean(np.isin(lab[b], hit_set))) if b.any() else None
    fa = float(np.mean(np.isin(lab[~b], ('suspect', 'invalid')))) if (~b).any() else None
    return dict(bad_s=float(b.sum() * 10 * np.median(np.diff(t))), recall=rec, false_flag=fa)


def check_vs_truth(res, fl, veh, desc):
    from bench.detection import channel_labels
    from bench.generality import verdict_correct
    lab = channel_labels(fl, veh)
    chan = fl.channel_of(veh.n_thr)
    for i in (desc or {}).get('pos_err', {}):
        lab[int(chan[int(i)])][1].update({'misoriented', 'derated'})
    rows = []
    for v, (l, dc) in zip(res.verdicts, lab):
        rows.append(dict(i=v.index, verdict=v.verdict, truth=sorted(l), ok=verdict_correct(v.verdict, l, dc),
                         gain=round(float(v.gain), 3), conf=round(float(v.confidence), 3)))
    injected = [r for r in rows if r['truth']]
    healthy = [r for r in rows if not r['truth']]
    return dict(channels=rows,
                detected=(all(r['ok'] == 'ok' for r in injected) if injected else None),
                abstained=sum(r['ok'] == 'abstain' for r in injected),
                false_alarms=sum(r['ok'] == 'wrong' for r in healthy),
                healthy_abstain=sum(r['ok'] == 'abstain' for r in healthy))


# ------------------------------------------------------------------------------------------------ one fit scenario
def run_fit(name, out=OUT, seed_k=None):
    from bench import epsilon_scoring as S
    from bench import generality as G
    from hydroid import api, check as CK, quality as Q
    from hydroid.est import select as SEL
    from hydroid.model import six as SX
    sc = scenarios()[name]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rec = dict(name=name, what=sc.what, src={k: SOURCES[k] for k in sc.src}, status={}, seconds={}, errors={})
    path = out / f'fit_{name}.json'
    T0 = time.time()

    def save():
        path.write_text(json.dumps(rec, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))

    vs, fam, lay = sc.veh
    pool = sc.pool
    if pool is None:
        from world import generate as GN
        pool = G.pool_for(GN.profile(vs, fam, lay, version=2)).name
    cfg = Veh(vs, fam, lay, pool, desc=sc.desc, keep_faults=sc.keep_faults)
    k = vs if seed_k is None else seed_k
    fit_seed, test_seed = 10 * k + 1, 10 * k + 7
    rec.update(vehicle=cfg.summary, pool=cfg.pool.name, fit_seed=fit_seed, test_seed=test_seed, n_thr=cfg.veh.n_thr)
    t = time.time()
    flog, ftr, _, ffl = session(cfg, sc, sc.fit_s, fit_seed, sc.fit_style, 'fit')
    tlog, ttr, _, tfl = session(cfg, sc, sc.test_s, test_seed, sc.test_style, 'test')
    rec['seconds']['sim'] = round(time.time() - t, 1)
    rec['faults'] = ffl.describe()
    rec['contact_fit_s'] = float(np.sum(ftr['contact'] > 0) * np.median(np.diff(ftr['t'])))
    rec['speed_fit_p90'] = float(np.percentile(np.linalg.norm(ftr['nu'][:, :2], axis=1), 90))
    rec['yawrate_fit_p90'] = float(np.percentile(np.abs(ftr['nu'][:, 5]), 90))
    rec['depth_fit_p10_p50'] = [float(np.percentile(ftr['pos'][:, 2], q)) for q in (10, 50)]
    rec['sway_fit_p90'] = float(np.percentile(np.abs(ftr['nu'][:, 1]), 90))
    save()
    # ---- check
    res = None
    t = time.time()
    try:
        res = CK.thrusters(flog, cfg.spec)
        rec['check'] = check_vs_truth(res, ffl, cfg.veh, sc.desc)
        rec['status']['check'] = 'ok'
    except Exception:
        rec['status']['check'] = 'crash'
        rec['errors']['check'] = traceback.format_exc()[-2500:]
    rec['seconds']['check'] = round(time.time() - t, 1)
    t = time.time()
    try:
        sn = CK.sensors(flog, cfg.spec, res=res)
        rec['sensors'] = [dict(check=i.check, value=np.round(np.ravel(i.value).astype(float), 4).tolist()
                               if isinstance(i.value, (list, tuple, np.ndarray, float, int)) else str(i.value),
                               flag=bool(i.flag), note=i.note) for i in sn.items]
        rec['status']['sensors'] = 'ok'
        if sc.expect.get('sensor'):
            hits = [i for i in sn.items if sc.expect['sensor'] in i.check]
            rec['sensor_expected_flag'] = bool(any(i.flag for i in hits)) if hits else 'not reported'
    except Exception:
        rec['status']['sensors'] = 'crash'
        rec['errors']['sensors'] = traceback.format_exc()[-2500:]
    rec['seconds']['sensors'] = round(time.time() - t, 1)
    # ---- quality
    t = time.time()
    try:
        lab = Q.label(flog, cfg.spec)
        sec = lab.seconds()
        kinds = {}
        for w in lab.windows:
            for kk, sev in w.kinds.items():
                if sev >= 2:
                    kinds[kk] = kinds.get(kk, 0.0) + (w.t1 - w.t0)
        rec['quality'] = dict(seconds={k2: round(float(v), 1) for k2, v in sec.items()},
                              suspect_kinds_s={k2: round(v, 1) for k2, v in sorted(kinds.items(), key=lambda x: -x[1])})
        if sc.expect.get('quality'):
            rec['quality']['vs_truth'] = quality_vs_truth(lab, ftr, ffl, sc.expect['quality'])
        else:
            rec['quality']['vs_truth'] = quality_vs_truth(lab, ftr, ffl, 'none')
        if np.any(np.asarray(ftr['contact']) > 0):
            rec['quality']['contact_vs_truth'] = quality_vs_truth(lab, ftr, ffl, 'contact')
        rec['status']['quality'] = 'ok'
    except Exception:
        rec['status']['quality'] = 'crash'
        rec['errors']['quality'] = traceback.format_exc()[-2500:]
    rec['seconds']['quality'] = round(time.time() - t, 1)
    save()
    # ---- identify (product defaults)
    ires = None
    t = time.time()
    try:
        ires = api.identify(flog, cfg.spec)
        rec['status']['identify'] = 'ok'
        card = ires.card
        rec['identify'] = dict(primary=card['fit'].get('primary'), why=card['fit'].get('primary_why'),
                               pem=card.get('pem', {}).get('reason') if not card.get('pem', {}).get('used') else
                               dict(ok=card['pem'].get('ok'), seconds=card['pem'].get('seconds'),
                                    warnings=card['pem'].get('warnings')),
                               delay=float(ires.fit.delay), notes=list(ires.derived.get('notes') or [])[:6],
                               envelope=list(ires.envelope_words or [])[:6])
    except Exception as e:
        rec['status']['identify'] = f'crash:{type(e).__name__}'
        rec['errors']['identify'] = traceback.format_exc()[-3000:]
    rec['seconds']['identify'] = round(time.time() - t, 1)
    save()
    # ---- score on the held-out session
    models = [S.Zero(), S.ConstVel()]
    try:
        models.append(G.CardRun(SX.Card.prior(cfg.spec), cfg.spec, 'nominal'))
    except Exception:
        rec['errors']['nominal'] = traceback.format_exc()[-1500:]
    if ires is not None:
        try:
            models.append(Named(api.free_run_model(ires, cfg.spec), 'product'))
            if rec['identify']['primary'] == 'pem':
                models.append(Named(SEL.EERun(ires.fit, cfg.veh.n_thr), 'ee'))
        except Exception:
            rec['errors']['model'] = traceback.format_exc()[-1500:]
    t = time.time()
    sc_, per, t0s = G.score(models, tlog, ttr, cfg.sub)
    rec['seconds']['score'] = round(time.time() - t, 1)
    rec['score'] = {m: {str(h): v for h, v in d.items()} for m, d in sc_.items()}
    rec['windows10'] = {m: per[m]['10.0']['pos'] for m in per}
    rec['seconds']['total'] = round(time.time() - T0, 1)
    save()
    return rec


# ------------------------------------------------------------------------------------------------ loop scenarios
def loop_scenarios():
    """name -> (base time_to_ready scenario, modifier(scen) -> scen, what, sources)."""
    from world import pool as WPO
    from world.faults import compose

    def add_faults(f):
        return lambda s: replace(s, faults=compose(s.faults, f))

    def with_env(**kw):
        return lambda s: replace(s, env=replace(s.env, **kw))

    def jet(U0):
        return lambda s: replace(s, env=replace(s.env, jet=replace(s.env.jet, U0=U0)))

    return {
        'L_cat_dock': ('cat_dock', lambda s: s, 'control (FL derated 0.65, waterfall 0.3)', ('derate', 'jet')),
        'L_cat_dock_jet06': ('cat_dock', jet(0.6), 'waterfall U0 0.6 m/s', ('jet',)),
        'L_cat_dock_sag': ('cat_dock', lambda s: replace(s, soc0=0.2), 'battery SoC 0.2 (sagging pack)', ('sag',)),
        'L_cat_dock_rev': ('cat_dock', add_faults(_F(sign={2: -1})), 'thruster 2 reversed', ('reversed',)),
        'L_cat_dock_rot15': ('cat_dock', add_faults(_F(rot={1: (0.0, 0.0, math.radians(15.0))})),
                             'thruster 1 misoriented 15 deg', ('rot15',)),
        'L_rov_small_dock': ('rov_small_dock', lambda s: s, 'control (3x2x2, tether, mocap)', ('small', 'tether')),
        'L_rov_small_cur': ('rov_small_dock', with_env(current=(0.1, 0.0, 0.0)), 'current 0.1 m/s',
                            ('small', 'current')),
        'L_rov_small_wall3': ('rov_small_dock', with_env(wall_mass_gain=3.0, wall_drag_k=3.0),
                              'wall added mass x3, drag k_d 3', ('small', 'wall')),
        'L_rov_small_dead': ('rov_small_dock', add_faults(_F(dead=frozenset({5}))), 'vertical thruster 5 dead',
                             ('small', 'dead')),
        'L_rov_fig8': ('rov_fig8_fast', lambda s: s, 'control (18x12, LQR figure-8)', ('pool18',)),
        'L_rov_fig8_cur': ('rov_fig8_fast', with_env(current=(0.15, 0.0, 0.0)), 'current 0.15 m/s', ('current',)),
        'L_rov_tank_tether': ('rov_tank_fig8', lambda s: replace(s, env=replace(
            s.env, tether=replace(s.env.tether, length=5.0))), 'tank figure-8, tether 5 m (taut)', ('tank', 'tether')),
    }


def run_loop(name, seed=0, out=OUT):
    from bench import time_to_ready as TTR
    base, mod, what, srcs = loop_scenarios()[name]
    fn = TTR.SCENARIOS[base]
    TTR.SCENARIOS[name] = lambda seed=0, fn=fn, mod=mod, name=name: replace(mod(fn(seed)), name=name)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rec = dict(name=name, base=base, what=what, seed=seed, src={k: SOURCES[k] for k in srcs})
    path = out / f'loop_{name}_s{seed}.json'
    lines = []
    t0 = time.time()
    try:
        row, trace = TTR.run_method(name, seed, 'adaptive', say=lambda m: (lines.append(m), print(m, flush=True)),
                                    tag='adversary')
        rec.update(row=row, rounds=[{k: r.get(k) for k in ('i', 'pool_s', 'batch', 'kappa', 'a', 'b', 'c', 'flags')}
                                    for r in trace['rounds']], sessions=trace['sessions'])
        rec['status'] = 'ok'
    except Exception:
        rec['status'] = 'crash'
        rec['error'] = traceback.format_exc()[-3000:]
    rec['wall_s'] = round(time.time() - t0, 1)
    rec['say'] = lines[-60:]
    path.write_text(json.dumps(rec, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))
    return rec


# ------------------------------------------------------------------------------------------------ driver
def many(jobs, kinds=('fit', 'loop'), names=None, timeout=5400, loop_seeds=(0,)):
    todo = []
    if 'fit' in kinds:
        todo += [['fit', n] for n in scenarios() if names is None or n in names]
    if 'loop' in kinds:
        todo += [['loop', n, '--seed', str(s)] for n in loop_scenarios() for s in loop_seeds
                 if names is None or n in names]
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2',
               XLA_FLAGS='--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2')
    procs, k = [], 0
    while k < len(todo) or procs:
        while k < len(todo) and len(procs) < jobs:
            a = todo[k]
            tag = '_'.join(a[1:]).replace('--seed_', 's')
            fh = open(OUT / f'{a[0]}_{tag}.out', 'w')
            p = subprocess.Popen([sys.executable, '-m', 'bench.adversary', *a], stdout=fh, stderr=subprocess.STDOUT,
                                 cwd=ROOT, env=env)
            procs.append((p, time.time(), a, fh))
            k += 1
        time.sleep(5)
        keep = []
        for p, ts, a, fh in procs:
            if p.poll() is None and time.time() - ts > timeout:
                p.kill()
                fh.write(f'\nKILLED after {timeout} s\n')
            if p.poll() is None:
                keep.append((p, ts, a, fh))
            else:
                fh.close()
                print(f'done {a} rc={p.returncode} {time.time() - ts:.0f} s', flush=True)
        procs = keep


def _f(x, d=3):
    return '' if x is None or (isinstance(x, float) and not np.isfinite(x)) else (f'{x:.{d}f}' if isinstance(x, float)
                                                                                 else str(x))


def report(out=OUT):
    out = Path(out)
    rows = []
    for p in sorted(out.glob('fit_*.json')):
        r = json.loads(p.read_text())
        s = r.get('score', {})
        g = lambda m, h='10.0', k='pos': (s.get(m, {}).get(h, {}) or {}).get(k)   # noqa: E731
        ck = r.get('check', {})
        q = (r.get('quality') or {}).get('vs_truth', {})
        rows.append(dict(kind='fit', name=r['name'], what=r['what'], pool=r.get('pool'),
                         vehicle=f"{r['vehicle']['family']}/{r['vehicle']['layout']}" if 'vehicle' in r else '',
                         identify=r['status'].get('identify', 'not run'),
                         primary=(r.get('identify') or {}).get('primary', ''),
                         product10=g('product'), ee10=g('ee'), zero10=g('zero'), cv10=g('const_vel'),
                         nominal10=g('nominal'), yaw10=g('product', '10.0', 'yaw'),
                         check_detected=ck.get('detected'), check_fa=ck.get('false_alarms'),
                         check_abst=ck.get('abstained'),
                         verdicts=' '.join(f"{c['verdict'][:4]}" for c in ck.get('channels', [])),
                         sensor_flag=r.get('sensor_expected_flag', ''),
                         sensor_flags=';'.join(i['check'] for i in r.get('sensors', []) if i['flag']),
                         q_recall=q.get('recall'), q_false=q.get('false_flag'),
                         q_sec=json.dumps((r.get('quality') or {}).get('seconds', {})),
                         t_identify=r['seconds'].get('identify'), t_total=r['seconds'].get('total'),
                         contact_s=r.get('contact_fit_s'), err=(list(r.get('errors', {}).values()) or [''])[0][-200:]))
    for p in sorted(out.glob('loop_*.json')):
        r = json.loads(p.read_text())
        row = r.get('row', {})
        rows.append(dict(kind='loop', name=f"{r['name']}_s{r['seed']}", what=r['what'], verdict=row.get('verdict'),
                         stop=row.get('stop'), ready_s=row.get('ready_s'), pool_s=row.get('pool_s'),
                         success=row.get('success'), false_ready=row.get('false_ready'), task_err=row.get('task_err'),
                         target=row.get('target'), oracle_err=row.get('oracle_err'), reason=row.get('reason'),
                         notes=row.get('notes'), flags=[x.get('flags') for x in r.get('rounds', [])][-1:],
                         wall=r.get('wall_s'), status=r.get('status'),
                         err=(r.get('error') or '')[-200:]))
    keys = sorted({k for r in rows for k in r})
    with open(out / 'summary.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    md = ['# Adversary results (dev seeds; product defaults)', '',
          '| scenario | injected | identify | primary | 10 s pos product / ee / zero / cv (m) | check: det / FA / abst | '
          'verdicts | sensor flag | quality recall / false | t_id (s) |', '|' + '---|' * 10]
    for r in rows:
        if r['kind'] != 'fit':
            continue
        md.append(f"| {r['name']} | {r['what']} | {r['identify']} | {r['primary']} | {_f(r['product10'])} / "
                  f"{_f(r['ee10'])} / {_f(r['zero10'])} / {_f(r['cv10'])} | {r['check_detected']} / {r['check_fa']} / "
                  f"{r['check_abst']} | {r['verdicts']} | {r['sensor_flag'] or ''} {r['sensor_flags']} | "
                  f"{_f(r['q_recall'], 2)} / {_f(r['q_false'], 2)} | {_f(r['t_identify'], 0)} |")
    md += ['', '| loop scenario | injected | verdict | stop | ready_s | pool_s | success | false ready | task err / target '
               '/ oracle | wall (s) |', '|' + '---|' * 10]
    for r in rows:
        if r['kind'] != 'loop':
            continue
        md.append(f"| {r['name']} | {r['what']} | {r['verdict']} | {r['stop']} | {r['ready_s']} | {r['pool_s']} | "
                  f"{r['success']} | {r['false_ready']} | {_f(r['task_err'])} / {_f(r['target'])} / "
                  f"{_f(r['oracle_err'])} | {r['wall']} |")
    md += ['', '## Sources', ''] + [f'- {k}: {v}' for k, v in SOURCES.items()]
    (out / 'summary.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd')
    sp.add_parser('list')
    a1 = sp.add_parser('fit')
    a1.add_argument('name')
    a2 = sp.add_parser('loop')
    a2.add_argument('name')
    a2.add_argument('--seed', type=int, default=0)
    a3 = sp.add_parser('many')
    a3.add_argument('--jobs', type=int, default=2)
    a3.add_argument('--kinds', nargs='+', default=['fit', 'loop'])
    a3.add_argument('--names', nargs='*', default=None)
    a3.add_argument('--loop-seeds', nargs='+', type=int, default=[0])
    sp.add_parser('report')
    a = ap.parse_args(argv)
    if a.cmd == 'list':
        for n, s in scenarios().items():
            print(f'fit  {n:22s} {s.what}')
        for n, v in loop_scenarios().items():
            print(f'loop {n:22s} {v[2]}')
    elif a.cmd == 'fit':
        r = run_fit(a.name)
        print(json.dumps({k: r.get(k) for k in ('status', 'seconds', 'score', 'check', 'quality', 'identify')},
                         indent=1, default=str))
    elif a.cmd == 'loop':
        r = run_loop(a.name, a.seed)
        print(json.dumps({k: r.get(k) for k in ('status', 'row', 'wall_s')}, indent=1, default=str))
    elif a.cmd == 'many':
        many(a.jobs, kinds=tuple(a.kinds), names=a.names, loop_seeds=tuple(a.loop_seeds))
    elif a.cmd == 'report':
        report()
    else:
        ap.print_help()


if __name__ == '__main__':
    main()
