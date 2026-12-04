"""URDF reading, stdlib only: link poses from the joint tree and the composite rigid body.

URDF is REP-103 (x forward, y left, z up). Everything returned here is still in that frame; ``hydroid.describe.spec``
converts to FRD once. Joint values are taken at zero (thrusters, sensors and the hull are rigidly mounted; a
steerable thruster is described by its zero pose plus ``steer`` in the sidecar).
"""
from __future__ import annotations

import fnmatch
import shutil
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def rpy_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _origin(el):
    o = None if el is None else el.find('origin')
    xyz = np.zeros(3) if o is None else np.array([float(v) for v in o.get('xyz', '0 0 0').split()])
    rpy = np.zeros(3) if o is None else np.array([float(v) for v in o.get('rpy', '0 0 0').split()])
    T = np.eye(4)
    T[:3, :3] = rpy_matrix(*rpy)
    T[:3, 3] = xyz
    return T


@dataclass
class Inertial:
    mass: float
    com: np.ndarray                # in the link frame
    I: np.ndarray                  # 3x3 about com, in the inertial frame rotated into the link frame


@dataclass
class Urdf:
    name: str
    root: str
    poses: dict                    # link -> 4x4 pose in the root frame
    inertials: dict = field(default_factory=dict)
    joints: dict = field(default_factory=dict)    # child link -> (joint name, type, axis in child frame)
    path: str = ''
    shapes: list = field(default_factory=list)    # (link, origin 4x4 in the link, half-extents (3,)) of collisions

    def extent(self):
        """(lo (3,), hi (3,)) bounding box of the collision shapes in the root frame, or None without any."""
        pts = []
        for link, T0, h in self.shapes:
            if link not in self.poses:
                continue
            T = self.poses[link] @ T0
            for c in np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T:
                pts.append(T[:3, :3] @ (c * h) + T[:3, 3])
        if not pts:
            return None
        pts = np.array(pts)
        return pts.min(axis=0), pts.max(axis=0)

    def links(self, pattern='*'):
        return [n for n in self.poses if fnmatch.fnmatch(n, pattern)]

    def rigid_body(self, min_mass=0.0):
        """Composite (mass, CG (3,), inertia about CG (3,3)) of every link with an inertial, in the root frame.
        Links lighter than ``min_mass`` are skipped (placeholder 1 g links on sensors and thrusters)."""
        m_tot, first = 0.0, np.zeros(3)
        parts = []
        for link, inl in self.inertials.items():
            if inl.mass <= min_mass:
                continue
            T = self.poses[link]
            c = T[:3, :3] @ inl.com + T[:3, 3]
            I = T[:3, :3] @ inl.I @ T[:3, :3].T
            parts.append((inl.mass, c, I))
            m_tot += inl.mass
            first += inl.mass * c
        if m_tot <= 0:
            return 0.0, np.zeros(3), np.zeros((3, 3))
        cg = first / m_tot
        I_tot = np.zeros((3, 3))
        for m, c, I in parts:
            d = c - cg
            I_tot += I + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
        return m_tot, cg, I_tot


def read_text(path):
    """URDF text; ``.xacro`` files are expanded with the xacro tool when it is installed."""
    path = Path(path)
    if path.suffix == '.xacro':
        exe = shutil.which('xacro')
        if not exe:
            raise RuntimeError(f'{path}: a .xacro needs the xacro tool (apt install ros-$ROS_DISTRO-xacro); '
                               f'or pass a URDF expanded with: xacro {path} > robot.urdf')
        return subprocess.run([exe, str(path)], check=True, capture_output=True, text=True).stdout
    return path.read_text()


def parse(text, path=''):
    root_el = ET.fromstring(text)
    if root_el.tag != 'robot':
        raise ValueError(f'{path or "urdf"}: root element is <{root_el.tag}>, expected <robot>')
    links = [l.get('name') for l in root_el.findall('link')]
    inertials = {}
    for l in root_el.findall('link'):
        inl = l.find('inertial')
        if inl is None or inl.find('mass') is None:
            continue
        T = _origin(inl)
        ii = inl.find('inertia')
        g = (lambda k: float(ii.get(k, 0.0))) if ii is not None else (lambda k: 0.0)
        I = np.array([[g('ixx'), g('ixy'), g('ixz')], [g('ixy'), g('iyy'), g('iyz')], [g('ixz'), g('iyz'), g('izz')]])
        inertials[l.get('name')] = Inertial(float(inl.find('mass').get('value')), T[:3, 3],
                                            T[:3, :3] @ I @ T[:3, :3].T)
    shapes = []
    for l in root_el.findall('link'):
        for col in l.findall('collision'):
            g = col.find('geometry')
            if g is None:
                continue
            if g.find('box') is not None:
                h = np.array([float(v) for v in g.find('box').get('size').split()]) / 2
            elif g.find('cylinder') is not None:
                c = g.find('cylinder')
                r, ln = float(c.get('radius')), float(c.get('length'))
                h = np.array([r, r, ln / 2])
            elif g.find('sphere') is not None:
                h = np.full(3, float(g.find('sphere').get('radius')))
            else:
                continue                            # meshes: no size without loading them
            shapes.append((l.get('name'), _origin(col), h))
    children, joints = {}, {}
    for j in root_el.findall('joint'):
        parent, child = j.find('parent').get('link'), j.find('child').get('link')
        children.setdefault(parent, []).append((child, _origin(j)))
        ax = j.find('axis')
        joints[child] = (j.get('name'), j.get('type'),
                         np.array([float(v) for v in ax.get('xyz').split()]) if ax is not None else None)
    roots = [l for l in links if l not in joints]
    if len(roots) != 1:
        raise ValueError(f'{path or "urdf"}: expected one root link, found {roots}')
    poses = {roots[0]: np.eye(4)}
    stack = [roots[0]]
    while stack:
        p = stack.pop()
        for c, T in children.get(p, []):
            poses[c] = poses[p] @ T
            stack.append(c)
    return Urdf(root_el.get('name', ''), roots[0], poses, inertials, joints, str(path), shapes)


def load(path):
    return parse(read_text(path), path)


def reroot(u: Urdf, link):
    """Express every pose relative to ``link`` (e.g. base_link when the tree starts at a world/footprint link)."""
    if link == u.root:
        return u
    if link not in u.poses:
        raise ValueError(f'{u.path}: no link {link!r}; links: {", ".join(u.poses)}')
    inv = np.linalg.inv(u.poses[link])
    return Urdf(u.name, link, {k: inv @ T for k, T in u.poses.items()}, u.inertials, u.joints, u.path, u.shapes)
