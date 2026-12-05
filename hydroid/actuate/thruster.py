"""Fixed thrusters: per-thruster forward/reverse gains on the per-thruster commands, plus a CG-offset term.

Sidecar section ``thrusters:`` (see hydroid.describe.spec). Thrust T = k s(a) per thruster, k = kf forward / kr reverse,
s the propeller law a|a| outside a dead zone (hydroid.model.actuators.prop_shape); the wrench is A @ T.

``curve: table`` replaces the propeller law by a measured thrust table (``table: [[cmd, N], ...]`` or a csv with two
columns, relative to the sidecar): piecewise linear, monotone, covering -1..1. Only its *shape* is kept (normalised to
1 at full command per sign); kf and kr default to the table's ends and are identified like any thruster's, so a
bench table from another voltage or prop still helps.
"""
from __future__ import annotations

import fnmatch
from pathlib import Path

import numpy as np

from .. import yamlio as Y
from ..model.actuators import Thrusters, shift_steer, steer_column
from . import Block, Kind

KGF = 9.80665
# Blue Robotics T200 datasheet maxima (kgf) by supply voltage: forward, reverse.
T200 = {10: (2.92, 2.24), 12: (3.71, 2.92), 14: (4.52, 3.52), 16: (5.25, 4.10), 18: (6.70, 5.05), 20: (6.70, 5.05)}
KEYS = ('match', 'links', 'axis', 'kf', 'kr', 'curve', 'table', 'voltage', 'deadband', 'lag', 'per')
PER_KEYS = ('axis', 'kf', 'kr', 'curve', 'table', 'voltage', 'deadband', 'lag', 'steer')
STEER_KEYS = ('joint', 'range')
DATASHEET_SD = 0.15                # relative prior sd of a datasheet thrust


def _vec(v, what, n=3):
    a = np.asarray(v, dtype=float).reshape(-1)
    if a.shape != (n,):
        raise Y.ConfigError(f'{what}: expected {n} numbers, got {v!r}')
    return a


def _read_csv(path):
    rows = []
    for i, line in enumerate(path.read_text().splitlines(), 1):
        f = [x.strip() for x in line.replace(';', ',').split(',') if x.strip()]
        if not f or f[0].startswith('#'):
            continue
        try:
            rows.append((float(f[0]), float(f[1]), i))
        except (ValueError, IndexError):
            if rows:
                raise Y.ConfigError(f'{path}:{i}: expected two numbers (command, N), got {line.strip()!r}')
    if not rows:
        raise Y.ConfigError(f'{path}:1: no (command, N) rows')
    return rows


def table(v, base, what):
    """A thrust table -> (cmd, shape): validated (monotone, covering -1..1, no thrust against the command) and
    normalised to +-1 at full command per sign. Errors name the file and line."""
    if isinstance(v, str):
        path = (base / v).expanduser()
        if not path.exists():
            raise Y.ConfigError(f'{what}: table file {v!r} not found (relative to the vehicle file)')
        rows = _read_csv(path)
        src = lambda k: f'{path}:{rows[k][2]}'
    else:
        try:
            rows = [(float(c), float(n), 0) for c, n in v]
        except (TypeError, ValueError):
            raise Y.ConfigError(f'{what}: table must be [[cmd, N], ...] or a csv file name, got {v!r}') from None
        src = lambda k: f'{what} (row {k + 1})'
    cmd = np.array([r[0] for r in rows])
    N = np.array([r[1] for r in rows])
    for k in range(1, len(rows)):
        if cmd[k] <= cmd[k - 1]:
            raise Y.ConfigError(f'{src(k)}: table commands must increase ({cmd[k - 1]:g} then {cmd[k]:g})')
        if N[k] < N[k - 1]:
            raise Y.ConfigError(f'{src(k)}: table thrust must not fall as the command rises '
                                f'({N[k - 1]:g} N then {N[k]:g} N)')
    if cmd[0] > -1 or cmd[-1] < 1:
        raise Y.ConfigError(f'{src(0 if cmd[0] > -1 else len(rows) - 1)}: the table must cover commands -1..1 '
                            f'(it spans {cmd[0]:g}..{cmd[-1]:g})')
    for k in range(len(rows)):
        if cmd[k] == 0 and N[k] != 0:
            raise Y.ConfigError(f'{src(k)}: thrust {N[k]:g} N at zero command (a constant push is a bias, which '
                                f'hydroid measures; the table is the thruster alone)')
        if cmd[k] * N[k] < 0:
            raise Y.ConfigError(f'{src(k)}: thrust {N[k]:g} N against the command {cmd[k]:g}')
    kf, kr = float(np.interp(1.0, cmd, N)), float(-np.interp(-1.0, cmd, N))
    if kf <= 0 or kr <= 0:
        raise Y.ConfigError(f'{src(0)}: the table needs thrust at full forward and full reverse')
    # zero thrust at zero command, then the shape per sign
    c = np.concatenate([cmd[cmd < 0], [0.0], cmd[cmd > 0]])
    n = np.concatenate([N[cmd < 0], [0.0], N[cmd > 0]])
    shape = np.where(n >= 0, n / kf, n / kr)
    keep = (c >= -1) & (c <= 1)
    c, shape = np.concatenate([[-1.0], c[keep], [1.0]]), np.concatenate([[-1.0], shape[keep], [1.0]])
    c, i = np.unique(c, return_index=True)
    return (c, shape[i]), kf, kr


def _gains(d, what):
    if 'curve' in d:
        if d['curve'] == 'table':
            raise Y.ConfigError(f'{what}: internal: table gains come from the table')
        if d['curve'] != 't200':
            raise Y.ConfigError(f'{what}: curve must be t200 or table (or give kf and kr in N)')
        v = int(round(float(d.get('voltage', 16)) / 2) * 2)
        f, r = T200.get(min(max(v, 10), 20))
        return f * KGF, r * KGF
    if 'kf' not in d:
        raise Y.ConfigError(f'{what}: give kf and kr (N at full forward/reverse) or curve: t200')
    kf = float(d['kf'])
    return kf, float(d.get('kr', kf))


def parse(td, u, cg_flu, frd):
    """``thrusters:`` -> [spec.Thruster] (FRD about the CG; ``frd`` the FLU->FRD rotation)."""
    from ..describe.spec import Thruster
    Y.check_keys(td, KEYS, 'thrusters')
    if 'links' in td:
        links = list(td['links'])
    elif 'match' in td:
        links = sorted(l for l in u.poses if fnmatch.fnmatch(l, td['match']))
    else:
        raise Y.ConfigError(f'{Y.where(td)}: thrusters needs match: (a link pattern) or links: (a list)')
    if not links:
        raise Y.ConfigError(f'{Y.where(td)}: no URDF link matches {td.get("match")!r}; '
                            f'links: {", ".join(u.poses)}')
    per = td.get('per', {}) or {}
    for k, v in per.items():
        if k not in links:
            raise Y.ConfigError(f'{Y.where(per)}: per: names {k!r}, which is not one of the thrusters')
        Y.check_keys(v, PER_KEYS, f'thrusters.per.{k}')
    out = []
    for link in links:
        if link not in u.poses:
            raise Y.ConfigError(f'{Y.where(td)}: no URDF link {link!r}')
        d = dict(td)
        d.update(per.get(link, {}))
        T = u.poses[link]
        axis = _vec(d.get('axis', [1, 0, 0]), f'{Y.where(td)}: axis')
        dir_flu = T[:3, :3] @ (axis / np.linalg.norm(axis))
        what = f'{Y.where(per[link] if link in per else td)}: thrusters'
        tab = None
        if d.get('curve') == 'table' or ('table' in d and 'curve' not in d):
            if 'table' not in d:
                raise Y.ConfigError(f'{what}: curve: table needs table: [[cmd, N], ...] or a csv file name')
            if d.get('deadband'):
                raise Y.ConfigError(f'{what}: give the deadband inside the table (zero-thrust rows), not deadband:')
            tab, kf, kr = table(d['table'], Path(getattr(td, 'path', '') or '.').parent, what)
            kf, kr = float(d.get('kf', kf)), float(d.get('kr', d.get('kf', kr)))
        else:
            if 'table' in d:
                raise Y.ConfigError(f'{what}: table: needs curve: table')
            kf, kr = _gains(d, what)
        steer = None
        if 'steer' in d:
            steer = _steer(d['steer'], u, frd, frd @ dir_flu, link)
        out.append(Thruster(link.replace('_thruster_link', '').replace('_link', ''),
                            frd @ (T[:3, 3] - cg_flu), frd @ dir_flu, kf, kr,
                            float(d.get('deadband', 0.0)), float(d.get('lag', 0.05)), tab, steer))
    return out


def _steer(sd, u, frd, dir_frd, link):
    """``per.X.steer: {joint: ..., range: [lo, hi]}`` -> (axis FRD, lo, hi, joint). The joint must be a revolute
    joint of the URDF; its axis (child frame) at zero pose is the steer axis, and it must turn the thrust."""
    Y.check_keys(sd, STEER_KEYS, f'thrusters.per.{link}.steer')
    w = Y.where(sd)
    if 'joint' not in sd:
        raise Y.ConfigError(f'{w}: steer needs joint: (the URDF revolute joint that turns {link})')
    hit = [(child, j) for child, j in u.joints.items() if j[0] == sd['joint']]
    if not hit:
        names = sorted(j[0] for j in u.joints.values() if j[1] in ('revolute', 'continuous'))
        raise Y.ConfigError(f'{w}: no URDF joint {sd["joint"]!r}; revolute joints: {", ".join(names) or "none"}')
    child, (name, typ, axis) = hit[0]
    if typ not in ('revolute', 'continuous') or axis is None:
        raise Y.ConfigError(f'{w}: joint {name!r} is {typ}; a steer joint must be revolute (with an <axis>)')
    k = frd @ (u.poses[child][:3, :3] @ (axis / np.linalg.norm(axis)))
    lo, hi = (float(x) for x in _vec(sd.get('range', [-np.pi / 2, np.pi / 2]), f'{w}: range', 2))
    if not lo < hi:
        raise Y.ConfigError(f'{w}: range must be [lo, hi] with lo < hi (rad), got [{lo:g}, {hi:g}]')
    if np.linalg.norm(np.cross(k, dir_frd)) < 0.5:
        raise Y.ConfigError(f'{w}: joint {name!r} turns about the thrust line of {link}; steering it changes nothing')
    return (k, lo, hi, name)


class ThrusterKind(Kind):
    """Per-thruster gains. A steered (azimuth) thruster reads its measured angle (stream ``steer``), so its
    regressor's direction moves sample by sample while the model stays linear in its gains."""
    key = 'thrusters'

    def __init__(self, spec, prior=None):
        self.spec = spec
        self.A = spec.allocation()
        self.shaper = spec.actuators()
        thr = prior.thr if prior is not None else self.shaper
        self.kf0, self.kr0 = thr.kf, thr.kr
        self.st = spec.steer()
        self.steered = self.shaper.steered
        self.fixed = [j for j in range(spec.n) if j not in self.steered]
        self.streams = {'thr': False, 'steer': True} if self.steered else {'thr': False}

    def _names(self, j, gains):
        return (f'kf{j}', f'kr{j}') if gains == 'per' else ('kf', 'kr')

    def params(self, rows, gains):
        out = []
        for j in range(self.spec.n):
            nf, nr = self._names(j, gains)
            out += [(nf, self.kf0[j], DATASHEET_SD * self.kf0[j]), (nr, self.kr0[j], DATASHEET_SD * self.kr0[j])]
        return out

    def _shape(self, st, vs):
        return self.shaper.shape(st['thr']) * vs[:, None]

    def blocks(self, st, nu_r, vs, gains, rows):
        spf = self._shape(st, vs)
        if not self.steered:
            n = self.spec.n
            return [Block(tuple(self._names(j, gains)[0] for j in range(n)), np.maximum(spf, 0), self.A.T),
                    Block(tuple(self._names(j, gains)[1] for j in range(n)), np.minimum(spf, 0), self.A.T)]
        fx = self.fixed
        out = []
        if fx:
            out += [Block(tuple(self._names(j, gains)[0] for j in fx), np.maximum(spf[:, fx], 0), self.A.T[fx]),
                    Block(tuple(self._names(j, gains)[1] for j in fx), np.minimum(spf[:, fx], 0), self.A.T[fx])]
        W = np.stack([steer_column(self.st[j], st['steer'][:, k]) for k, j in enumerate(self.steered)], axis=1)
        s = spf[:, self.steered][:, :, None]
        out += [Block(tuple(self._names(j, gains)[0] for j in self.steered), np.maximum(s, 0) * W),
                Block(tuple(self._names(j, gains)[1] for j in self.steered), np.minimum(s, 0) * W)]
        return out

    def reference_force(self, st, nu_r, vs, smooth):
        spf = self._shape(st, vs)
        sp = smooth(spf)
        Tn = np.where(sp >= 0, self.kf0, self.kr0) * sp
        F = np.column_stack([Tn @ self.A[0], Tn @ self.A[1], Tn @ self.A[2]])
        for k, j in enumerate(self.steered):
            raw = np.where(spf[:, j] >= 0, self.kf0[j], self.kr0[j]) * spf[:, j]
            col = steer_column(self.st[j], st['steer'][:, k])[:, :3] * raw[:, None]
            F = F - Tn[:, j:j + 1] * self.A[:3, j] + smooth(col)
        return F

    def bollard(self, gains):
        A = self.A
        if gains == 'per':
            return {f'kf{j}': abs(A[0, j]) for j in range(self.spec.n)}
        return {'kf': float(np.abs(A[0]).sum())}

    def apply(self, ph, s, lag, d):
        n = self.spec.n
        kf = np.array([s.get(f'kf{j}', s.get('kf')) for j in range(n)])
        kr = np.array([s.get(f'kr{j}', s.get('kr')) for j in range(n)])
        A = self.spec.allocation()
        for j in range(n):
            A[3:, j] = np.cross(np.array(self.spec.thrusters[j].pos) - d, A[:3, j])
        ph.thr = Thrusters(A, kf, kr, ph.thr.deadband, np.full(n, max(lag, 1e-3)), ph.thr.names, ph.thr.table,
                           shift_steer(self.spec.steer(), d))

    def describe(self, spec):
        from . import pushes
        cols = self.shaper.columns()
        out = []
        for j, t in enumerate(spec.thrusters):
            law = 'table' if t.table is not None else 'a|a|'
            kind = 'azimuth thruster' if t.steer is not None else 'thruster'
            cmd = f'io.thrusters[{j}]'
            if t.steer is not None:
                k = self.steered.index(j)
                cmd += f' + io.steer[{k}] (measured angle, {t.steer[1]:+.2f}..{t.steer[2]:+.2f} rad, joint {t.steer[3]})'
            out.append(f'{t.name:<10} {kind}, thrust {law}, kf {t.kf:.1f} N kr {t.kr:.1f} N, at '
                       f'{np.round(t.pos, 3).tolist()} m; reads {cmd}; pushes {", ".join(pushes(cols[:, j], spec))}')
        return out

    def excite(self, spec, tc, plan, levels=(), thrusters=False):
        """quick: a step ladder per thruster that pushes only coupled axes (no single body axis excites it alone),
        and roll/pitch doublets on a sub whose thrusters have a lever arm about that axis (otherwise only heave steps
        move it, and a symmetric heave step does not: restoring, inertia and damping are then poorly separated);
        standard: also one pulse per thruster each way (asymmetry, dead or reversed thrusters)."""
        from ..plans import primitives as PR
        out = []
        if plan == 'quick' and spec.submerged:
            arm = np.abs(self.shaper.columns())
            for a, row in (('roll', 3), ('pitch', 4)):
                if a in spec.axes() and arm[row].max() > 1e-6 and a in tc:
                    half = float(np.clip(tc[a + '_period'] / 4, 0.5, 3.0))
                    out += [PR.doublet(a, lvl, half=half, coast=tc[a]) for lvl in (0.5, -0.5, 0.8)]
        if plan == 'quick':
            for j, touched in spec.coupled():
                t = max(tc.get(a, 5.0) for a in touched)
                for lvl in levels:
                    for sgn in (1, -1):
                        if thrusters:
                            out.append(PR.pulse(spec.n, j, sgn * lvl, hold=t, coast=t, name=spec.thrusters[j].name,
                                                kind='step'))
                        else:   # body efforts on each touched axis; the vehicle's own mixer decides what it can do
                            out += [PR.step(a, sgn * lvl, hold=t, coast=t) for a in touched if a not in spec.axes()]
        elif plan == 'standard' and thrusters:
            for j, t in enumerate(spec.thrusters):
                for lvl in (0.5, -0.5):
                    out.append(PR.pulse(spec.n, j, lvl, hold=3.0, coast=4.0, name=t.name))
        elif plan == 'optimized' and thrusters:      # the adaptive step's candidates: stronger, two hold lengths
            for j, t in enumerate(spec.thrusters):
                for lvl in (0.7, -0.7):
                    for hold in (3.0, 6.0):
                        out.append(PR.pulse(spec.n, j, lvl, hold=hold, coast=4.0, name=t.name))
        return out
