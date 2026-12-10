"""Catalog adapters for the data sets that already had loaders (lab.data.d1_dfki, d2_marinarium, osl, boat_bags):
each to a hydroid.log.Log (the product format) plus its VehicleSpec. The original loaders are unchanged.

  D1  DFKI Genoa BlueROV2 (tethered), mocap 250 Hz   -> odom from mocap pose (NED-like) + IMU roll/pitch
  D2  KTH Marinarium BlueROV2 Heavy, PX4, mocap      -> odom from mocap pose and twist
  OSL Heriot-Watt BlueROV2 Heavy tank                -> lab.data.osl already returns a Log
  NOV the owner's November 2026 boat bags (hydroid watch, local only) -> lab.data.boat_bags (product reader)
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from hydroid.log import Log, Stream

from . import extspec as X

DESC = Path(__file__).resolve().parents[2] / 'descriptions' / 'bluerov2_heavy'


def _with_thrusters(name, pos, dirs, kf=None, kr=None, extra_assumed=None):
    from hydroid.describe import spec as S
    base = S.load(DESC)
    t0 = base.thrusters[0]
    n = len(pos)
    kf = kf or [t0.kf] * n
    kr = kr or [t0.kr] * n
    th = [X.thruster(f'T{j + 1}', p, d, f, r, t0.deadband, t0.lag) for j, (p, d, f, r) in
          enumerate(zip(pos, dirs, kf, kr))]
    assumed = {'mass': f'bluerov2_heavy description ({base.mass:.1f} kg; profile + von Benzon 2022 13.5 kg)',
               'thrust': 'T200 datasheet at 16 V (description)'}
    assumed.update(extra_assumed or {})
    return X.make_spec(name, 'submerged', base.mass, base.inertia, th, source=f'{base.source} + {name} geometry',
                       assumed=assumed, arena=dict(base.arena))


# ------------------------------------------------------------------------------------------------ D1
def d1_sessions():
    from . import d1_dfki
    root = d1_dfki.default_root()
    return [str(p.relative_to(root)) for p in d1_dfki.list_runs()]


def d1_load(run):
    from . import d1_dfki
    root = d1_dfki.default_root()
    v = d1_dfki.load_run(root / run, root)
    gp, at = v['gt_pose'], v['attitude']
    t = gp.t
    rp = np.column_stack([np.interp(t, at.t, at['rpy'][:, 0]), np.interp(t, at.t, at['rpy'][:, 1])])
    rpy = np.column_stack([rp, (gp['yaw'] + np.pi) % (2 * np.pi) - np.pi])
    lin, ang = X.pose_twist(t, gp['pos_ned'], rpy, smooth_s=0.1)
    S = {'odom': Stream(t, {'pos': gp['pos_ned'], 'rpy': rpy, 'lin': lin, 'ang': ang}),
         'thrusters': Stream(v['cmd'].t, {'a': (v['cmd']['u'] - 1500.0) / 400.0}),
         'imu': Stream(v['imu'].t, {'acc': v['imu']['acc'], 'gyro': v['imu']['gyro']}),
         'depth': Stream(v['depth'].t, {'z': v['depth']['depth']}),
         'battery': Stream(v['battery'].t, {'v': v['battery']['voltage']}),
         'tether': Stream(v['tether'].t, {'f_h': v['tether']['f_h'], 'f_v': v['tether']['f_v']})}
    meta = dict(dataset='d1_dfki', run=run, licence=v.meta['licence'], source=v.meta['source'],
                vehicle_key='dfki_genoa_bluerov2', truth='Qualisys mocap 250 Hz (external)',
                frames=dict(body='FRD', world='mocap-NED (x, -y, -z)'), notes=['tether attached (load cell logged)'])
    return Log(meta, S)


def d1_spec(log=None):
    from .d1_dfki import THRUSTERS_D1
    return _with_thrusters('bluerov2_d1', THRUSTERS_D1['pos'], THRUSTERS_D1['dir'],
                           extra_assumed={'vertical_pos': THRUSTERS_D1['note'],
                                          'frame': 'standard 6-thruster frame on the Heavy description mass'})


# ------------------------------------------------------------------------------------------------ D2
def d2_sessions():
    from . import d2_marinarium
    return [p.parent.name for p in d2_marinarium.list_bags()]


def d2_load(name):
    from . import d2_marinarium
    p = [b for b in d2_marinarium.list_bags() if b.parent.name == name][0]
    v = d2_marinarium.load_bag(p)
    gp, gv = v['gt_pose'], v['gt_vel']
    S = {'odom': Stream(gp.t, {'pos': gp['pos'], 'rpy': gp['rpy'], 'lin': gv['lin_body'], 'ang': gv['ang_body']}),
         'thrusters': Stream(v['cmd'].t, {'a': np.nan_to_num(v['cmd']['u'], nan=0.0)}),
         'imu': Stream(v['imu'].t, {'acc': v['imu']['acc'], 'gyro': v['imu']['gyro']}),
         'battery': Stream(v['battery'].t, {'v': v['battery']['voltage']}),
         'mode': Stream(v['mode'].t, {'flags': v['mode']['flags'].astype(float)})}
    meta = dict(dataset='d2_kth', run=name, licence=v.meta['licence'], source=v.meta['source'],
                vehicle_key='kth_itrl_rov_1', truth='mocap pose and twist (external)',
                frames=dict(body='FRD', world='mocap frame (as bench/hydroid_d2)'),
                notes=['NaN motor command = stopped motor: set to 0 (as px4_public)', 'stabilized bag is closed loop'])
    return Log(meta, S)


def d2_spec(log=None):
    from .d2_marinarium import THRUSTERS_D2
    return _with_thrusters('bluerov2_heavy_d2', THRUSTERS_D2['pos'], THRUSTERS_D2['dir'],
                           extra_assumed={'command_map': THRUSTERS_D2['note']})


# ------------------------------------------------------------------------------------------------ OSL
def osl_sessions():
    from . import osl
    return [p.stem for p in osl.list_runs()]


def osl_load(stem):
    from . import osl
    p = [q for q in osl.list_runs() if q.stem == stem][0]
    g = osl.load_run(p)
    g.meta.update(dataset='osl', vehicle_key='hw_osl_bluerov2_heavy',
                  truth='tank tracking pose + body velocities (source not stated)')
    return g


def osl_spec(log=None):
    from . import osl
    from hydroid.describe import spec as S
    base = S.load(DESC)
    kf0, kr0 = base.thrusters[0].kf, base.thrusters[0].kr
    th = osl.thrusters_frd()
    n = len(th['dir'])
    kf = [kr0 if j in osl.REVERSED else kf0 for j in range(n)]
    kr = [kf0 if j in osl.REVERSED else kr0 for j in range(n)]
    return _with_thrusters('bluerov2_heavy_osl', th['pos'], th['dir'], kf, kr,
                           extra_assumed={'geometry': th['note']})


# ------------------------------------------------------------------------------------------------ owner's bags
def nov_sessions():
    from . import boat_bags
    return [f'{d}/{p.name}' for d, p, dur, tops in boat_bags.bags()]


def nov_load(key):
    from . import boat_bags
    day, name = key.split('/', 1)
    e = [x for x in boat_bags.bags(day) if x[1].name == name][0]
    g = boat_bags.load(e[1], tops=e[3])
    g.meta.update(dataset='owner_nov_bags', run=key, vehicle_key='owner_boat_omni_x',
                  licence="owner's data (local only, never committed)", source=str(e[1]),
                  truth='team EKF odometry (/odom/local); GNSS-fused /odom/global is the scorer-only reference')
    return X.sort_streams(g)


def nov_spec(log=None):
    from . import boat_bags
    sp = copy.deepcopy(boat_bags.spec())
    sp.prior = dict(sp.prior or {})
    sp.prior.setdefault('assumed', {})
    return sp
