"""SSPA wPCC free-running manoeuvring model tests (Alexandersson, SSPA Maritime Dynamics Laboratory): Mendeley Data
doi 10.17632/j5zdrhr9bf.4 (v4, 2024-06-11), CC BY 4.0. Used in Alexandersson et al., "System identification of a
physics informed ship model for better predictions in wind conditions" (Ocean Eng. 2024).

5.01 m (Lpp) model of a wind-powered pure car carrier, twin screw, twin rudder, m = 441 kg, Iz = 742 kg m^2 (no added
mass), all from ``ship_data.yml``. 7 runs at ~100 Hz: 3 reference-speed runs (8/10/12 kn full scale), 10/10 and 20/20
zig-zags. Channels (nomenclature.csv): time; Hull/Acc X1 Y1 Y2 Z1 Z2 Z3 (3 accelerometers, positions in
ship_data.yml); Prop/PS|SB Rpm (1/s), Thrust (N), Torque (Nm); delta (rudder, rad); roll, pitch, psi (rad);
x0, y0, z0 (m, position of [Lpp/2, 0, WL] in the basin frame).

Log streams:
  odom      position moved from [Lpp/2, 0, WL] to the CG (x_G = -0.24 m aft), rpy = (roll, pitch, psi); twist
            differentiated from the pose (no velocity channel): carriage/optical tracking is external truth
  thrusters a = rpm / RPM_REF (ASSUMED full scale: the largest |rpm| over all 7 runs, 1/s); per-propeller
  props     rpm (1/s), thrust (N), torque (Nm): measured propeller force, a thrust-model check
  surfaces  a (N, 2) rudder angle (rad) for the port and starboard rudder (one logged angle drives both)
  acc       the three hull accelerometers (m/s^2), positions in meta
Role: 'validation' (catalog): load and schema checks only; no fitting or scoring outside milestones.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import yaml

from hydroid.actuate.surface import Surface
from hydroid.log import Log, Stream

from . import extspec as X

ROOT = Path(os.environ.get('HYDROID_EXT', '/data/hydroid/ext')) / 'wpcc'
SUB = 'wPCC manoeuvring model tests'
RPM_REF = 12.0      # 1/s; ASSUMED full-scale propeller speed (> the largest logged |rpm|, checked in the schema test)


def _base(root=None):
    root = Path(root or ROOT)
    for d in (root / 'raw' / SUB, root / SUB):
        if d.exists():
            return d
    return root / 'raw' / SUB


def ship(root=None):
    return yaml.safe_load(open(_base(root) / 'ship_data.yml'))


def runs_meta(root=None):
    import csv
    with open(_base(root) / 'runs_meta_data.csv') as f:
        return {r['']: r for r in csv.DictReader(f)}


def sessions(root=None):
    return sorted(p.stem for p in (_base(root) / 'model tests').glob('*.csv'))


def load(run, root=None):
    b = _base(root)
    with open(b / 'model tests' / f'{run}.csv') as f:
        hdr = f.readline().strip().split(',')
    a = np.genfromtxt(b / 'model tests' / f'{run}.csv', delimiter=',', skip_header=1, dtype=float)
    c = {h: a[:, i] for i, h in enumerate(hdr)}
    sd = ship(root)
    t = c['time'] - c['time'][0]
    rpy = np.column_stack([c['roll'], c['pitch'], c['psi']])
    p0 = np.column_stack([c['x0'], c['y0'], c['z0']])
    R = X.rpy_to_R(rpy)
    pos = p0 + R @ np.array([sd['x_G'], 0.0, 0.0])
    lin, ang = X.pose_twist(t, pos, rpy, smooth_s=0.2)
    S = {'odom': Stream(t, {'pos': pos, 'rpy': rpy, 'lin': lin, 'ang': ang})}
    rpm = np.column_stack([c['Prop/PS/Rpm'], c['Prop/SB/Rpm']])
    S['thrusters'] = Stream(t, {'a': rpm / RPM_REF})
    S['props'] = Stream(t, {'rpm': rpm, 'thrust': np.column_stack([c['Prop/PS/Thrust'], c['Prop/SB/Thrust']]),
                            'torque': np.column_stack([c['Prop/PS/Torque'], c['Prop/SB/Torque']])})
    S['surfaces'] = Stream(t, {'a': np.column_stack([c['delta'], c['delta']])})
    S['acc'] = Stream(t, {'a': np.column_stack([c[k] for k in ('Hull/Acc/X1', 'Hull/Acc/Y1', 'Hull/Acc/Y2',
                                                               'Hull/Acc/Z1', 'Hull/Acc/Z2', 'Hull/Acc/Z3')])})
    rm = runs_meta(root).get(run, {})
    meta = dict(dataset='wpcc', run=run, licence='CC BY 4.0', source='https://doi.org/10.17632/j5zdrhr9bf.4',
                vehicle_key='sspa_wpcc', test_type=rm.get('test_type'), comment=rm.get('comment'),
                ship_speed=float(rm['ship_speed']) if rm.get('ship_speed') else None,
                truth='basin position tracking (x0, y0, z0, psi): external', frames=dict(
                    body='FRD (x fwd, y stbd, z down; positive into the water per ship_data.yml)',
                    world='basin frame of the tests (z down)'),
                acc_positions=[[sd[f'accelerometer{i}_{a}'] for a in 'xyz'] for i in (1, 2, 3)],
                notes=['twist differentiated from pose', 'thrusters.a = measured rpm / RPM_REF (ASSUMED)',
                       'rudder sign convention not stated in the dataset (ASSUMED: positive = hydroid surface '
                       'normal +y at forward speed)'])
    return Log(meta, S)


def spec(log=None, root=None):
    sd = ship(root)
    m, L, B, T = sd['m'], sd['L'], sd['B'], sd['T']
    xg = sd['x_G']
    I = np.diag([m * (B * B + T * T) / 12 * 1.0, m * L * L / 16, sd['I_z']])
    thr = [X.thruster('PS', [sd['x_p'] - xg, sd['y_p_port'], sd['z_p']], [1, 0, 0], 60.0, 40.0, lag=0.3),
           X.thruster('SB', [sd['x_p'] - xg, sd['y_p_stbd'], sd['z_p']], [1, 0, 0], 60.0, 40.0, lag=0.3)]
    area = sd['A_R']
    surf = [Surface('rudder_PS', np.array([sd['x_r'] - xg, sd['y_R_port'], sd['z_p']]), np.array([0, 0, 1.0]),
                    np.array([0, 1.0, 0]), area, -0.61, 0.61),
            Surface('rudder_SB', np.array([sd['x_r'] - xg, sd['y_R_stbd'], sd['z_p']]), np.array([0, 0, 1.0]),
                    np.array([0, 1.0, 0]), area, -0.61, 0.61)]
    return X.make_spec('sspa_wpcc', 'surface', m, I, thr, surfaces=surf, slender=True,
                       hull_box=(-L / 2 - xg, L / 2 - xg, B), top_speed=1.2,
                       source='wPCC ship_data.yml (Mendeley 10.17632/j5zdrhr9bf.4)',
                       assumed={'Ixx,Iyy': 'ASSUMED: box roll inertia and m L^2/16 pitch (only I_z is given)',
                                'thrust': 'ASSUMED: 60 N fwd / 40 N rev at RPM_REF (the logged thrust is ~5-15 N '
                                          'at 9-10 1/s; measured thrust is in the props stream)',
                                'rudder_range': 'ASSUMED: +-35 deg',
                                'rudder_z': 'ASSUMED: rudder centre at the propeller shaft depth z_p'})
