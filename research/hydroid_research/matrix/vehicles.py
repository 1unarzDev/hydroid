"""Extra vehicle configurations for the matrix, generated as URDF + hydroid.yaml (test-only; not shipped).

Vehicles for the actuator kinds and model additions are reference descriptions (descriptions/<name>, resolved by
``make``), since their sidecars are also the integration-cost check (<= 20 lines each):
"""
from __future__ import annotations

import math
import os
import tempfile

import numpy as np

TEMPLATE = '<robot name="{name}"><link name="base_link"><inertial><origin xyz="0 0 0"/><mass value="{m}"/>' \
           '<inertia ixx="{ixx}" iyy="{iyy}" izz="{izz}" ixy="0" ixz="0" iyz="0"/></inertial></link>{body}</robot>'


def _thr(name, xyz, yaw=0.0, pitch=0.0):
    return (f'<link name="{name}_thruster_link"/><joint name="{name}_j" type="fixed"><parent link="base_link"/>'
            f'<child link="{name}_thruster_link"/><origin xyz="{xyz[0]} {xyz[1]} {xyz[2]}" rpy="0 {pitch} {yaw}"/>'
            f'</joint>')


CONFIGS = {
    # slender AUV: stern thruster + bow tunnel thruster (coupled sway/yaw only) + one vertical
    'torpedo_bow': dict(m=30, ixx=0.2, iyy=3.4, izz=3.4, hull='submerged', kf=20, kr=15, arena='{x: 30, y: 15, depth: 4}',
                        thr=[('aft', (-0.8, 0, 0)), ('bow', (0.6, 0, 0), math.pi / 2), ('vert', (0.0, 0, 0), 0, -math.pi / 2)]),
    # surface boat: twin stern thrusters + bow tunnel thruster (sway authority only together with yaw)
    'twin_bow_boat': dict(m=45, ixx=3, iyy=8, izz=9, hull='surface', kf=40, kr=30, arena='{x: 30, y: 15}',
                          thr=[('left', (-0.7, 0.3, -0.1)), ('right', (-0.7, -0.3, -0.1)), ('bow', (0.8, 0, -0.1), math.pi / 2)]),
    # over-actuated boat: 4 vectored corners + 2 stern
    'vectored6_boat': dict(m=60, ixx=5, iyy=12, izz=14, hull='surface', kf=50, kr=40, arena='{x: 30, y: 15}',
                           thr=[('fl', (0.6, 0.4, -0.1), -math.pi / 4), ('fr', (0.6, -0.4, -0.1), math.pi / 4),
                                ('rl', (-0.6, 0.4, -0.1), math.pi / 4), ('rr', (-0.6, -0.4, -0.1), -math.pi / 4),
                                ('sl', (-0.8, 0.2, -0.1)), ('sr', (-0.8, -0.2, -0.1))]),
}

KINDS = {
    'table_boat': 'omni_boat hull, thrust law from a T200 16 V table (curve: table)',
    'azimuth_boat': 'twin stern azimuth thrusters (measured steer angles; sway only by steering)',
    'rudder_boat': 'one stern thruster + rudder (yaw only at speed, measured deflection)',
    'torpedo_fins': 'slender AUV: stern thruster + 4 cruciform fins',
}


def make(name, root=None):
    if name not in CONFIGS:      # a reference description: repo layout (research/...) or a flat cluster push
        here = os.path.dirname(os.path.abspath(__file__))
        for up in (('..', '..', '..'), ('..', '..')):
            ref = os.path.join(here, *up, 'descriptions', name)
            if os.path.isdir(ref):
                return os.path.abspath(ref)
        raise KeyError(f'no vehicle {name!r}: not a reference description and not one of {", ".join(CONFIGS)}')
    c = CONFIGS[name]
    root = root or os.path.join(tempfile.gettempdir(), 'hydroid-matrix-vehicles', name)
    os.makedirs(root, exist_ok=True)
    body = ''.join(_thr(t[0], t[1], *(t[2:] if len(t) > 2 else ())) for t in c['thr'])
    with open(os.path.join(root, f'{name}.urdf'), 'w') as f:
        f.write(TEMPLATE.format(name=name, body=body, **{k: c[k] for k in ('m', 'ixx', 'iyy', 'izz')}))
    links = ', '.join(f'{t[0]}_thruster_link' for t in c['thr'])
    with open(os.path.join(root, 'hydroid.yaml'), 'w') as f:
        f.write(f'urdf: {name}.urdf\nhull: {c["hull"]}\nthrusters: {{links: [{links}], kf: {c["kf"]}, kr: {c["kr"]}}}\n'
                f'arena: {c["arena"]}\n')
    return root
