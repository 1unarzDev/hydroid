"""The vehicle's own state estimator, as a team's stack would run it: what the tool reads as ``odom``.

``run_ekf`` is a 15-state error-state EKF (position, velocity in world NED, attitude, gyro bias, accelerometer bias)
propagated with the IMU and corrected by whichever aids the suite fuses: compass yaw, mocap pose, GNSS position and
velocity, pressure depth, DVL or visual-odometry velocity, USBL fixes, plus a gravity (accelerometer-levelling)
update and, for surface craft, a 2-D constraint (z = 0, vz = 0). With no velocity or position aid a weak zero
body-velocity prior keeps the velocity bounded, so position drifts as on real dead-reckoning stacks (owner boat:
up to 11 m while GNSS moved 0.1-1.7 m).

It sees only the simulated sensor streams, in the order the logger received them (by ``t_rx``), and uses the
*nominal* mounts and declination from the description: it does not compensate measurement delay (a GNSS fix 120 ms
old is fused as current, like robot_localization without history), ignores the IMU lever arm, and never sees truth.
The odometry frame starts at the first position fix, or at the origin when there is none.

``run_pose_filter`` is the IMU-less alternative (mocap-only teams): a constant-velocity Kalman filter on mocap pose.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .sensors import (G, Mount, R_to_rotvec, R_to_rpy, compass_heading, rotvec_to_R, rpy_to_R, skew, wrap)

GVEC = np.array([0.0, 0.0, G])
EYE15 = np.eye(15)
EYE3 = np.eye(3)
POS_AIDS = ('mocap', 'gnss', 'usbl')
VEL_AIDS = ('dvl', 'vo')
# variances an aid timeout re-opens: position 1 m, velocity 0.5 m/s, attitude 0.5 rad, biases at turn-on scale
RESET_VAR = np.array([1.0] * 3 + [0.25] * 3 + [0.25] * 3 + [1e-4] * 3 + [1e-2] * 3)


@dataclass
class EKFConfig:
    """How the team configured its estimator (what it believes, not what is true). Tuning values are ASSUMED,
    team-typical; sweep each x0.3-x3."""
    aids: tuple = ('mag',)
    mounts: dict = field(default_factory=dict)        # stream name -> nominal Mount (incl. 'imu')
    declination: float = 0.0                          # rad, configured magnetic declination
    two_d: bool = False                               # surface craft
    vel_prior_sd: float | None = 0.3                  # m/s, used only with no velocity/position aid; None = off
    vel_prior_dt: float = 0.2                         # s between prior updates
    gyro_nd: float = 0.003                            # rad/s/sqrt(Hz)
    acc_nd: float = 0.03                              # m/s^2/sqrt(Hz)
    bg_rw: float = 1e-4
    ba_rw: float = 1e-3
    grav_sd: float = 0.5                              # m/s^2 accelerometer-levelling update
    grav_dt: float = 0.1
    sd: dict = field(default_factory=lambda: {
        'mag': 0.05, 'mocap_pos': 0.01, 'mocap_ang': 0.02, 'gnss_pos': 0.3, 'gnss_vel': 0.1, 'depth': 0.02,
        'dvl': 0.02, 'vo': 0.05, 'usbl': 0.5})
    gate: float = 25.0                                # chi^2 per dof innovation gate (outliers rejected)
    reset_s: float = 5.0                              # s of continuous rejection before an aid is forced back in
    rate: float = 30.0                                # output Hz
    acc_vel: bool = True                              # velocity propagated with the accelerometer (False: a
    #   constant body-frame velocity process model, as robot_localization with linear acceleration not fused;
    #   velocity then follows the velocity/position aids only and lags them)
    vel_rw: float = 1.0                               # m/s^2/sqrt(Hz) velocity random walk when acc_vel is False
    two_d_mode: bool = False                          # published odometry as robot_localization two_d_mode: roll =
    #   pitch = 0, twist planar (horizontal velocity in the level heading frame, z 0; angular rate = yaw rate only).
    #   The internal filter keeps its 3-D attitude (gravity levelling); only the output is projected

    def mount(self, name):
        return self.mounts.get(name, Mount())


class ESKF:
    def __init__(self, cfg: EKFConfig):
        self.cfg = cfg
        self.p = np.zeros(3)
        self.v = np.zeros(3)
        self.R = np.eye(3)
        self.bg = np.zeros(3)
        self.ba = np.zeros(3)
        self.P = np.diag([1, 1, 1, 0.1, 0.1, 0.1, 0.01, 0.01, 0.3, 1e-4, 1e-4, 1e-4, 0.01, 0.01, 0.01])
        self.w = np.zeros(3)
        self.f = np.array([0, 0, -G])
        self.t = None
        self.Ri = cfg.mount('imu').R
        self.n_rej, self.n_reset = {}, {}
        self._rej_since = {}
        self._k = 0
        c = cfg
        self._qd = np.concatenate([np.zeros(3), np.full(3, (c.acc_nd if c.acc_vel else c.vel_rw) ** 2),
                                   np.full(3, c.gyro_nd ** 2),
                                   np.full(3, c.bg_rw ** 2), np.full(3, c.ba_rw ** 2)])

    def _inject(self, dx):
        self.p = self.p + dx[0:3]
        self.v = self.v + dx[3:6]
        self.R = self.R @ rotvec_to_R(dx[6:9])
        self.bg = self.bg + dx[9:12]
        self.ba = self.ba + dx[12:15]

    def propagate(self, t, gyro, acc):
        w_b = self.Ri @ gyro
        f_b = self.Ri @ acc
        if self.t is None:
            self.t = t
        dt = float(np.clip(t - self.t, 0.0, 0.1))
        self.t = t
        w = w_b - self.bg
        f = f_b - self.ba
        self.w, self.f = w, f_b
        if dt <= 0:
            return
        F = EYE15.copy()
        F[0:3, 3:6] = EYE3 * dt
        if self.cfg.acc_vel:
            a = self.R @ f + GVEC
            F[3:6, 6:9] = -self.R @ skew(f) * dt
            F[3:6, 12:15] = -self.R * dt
        else:
            a = np.zeros(3)
        dR = rotvec_to_R(w * dt)
        F[6:9, 6:9] = dR.T
        F[6:9, 9:12] = -EYE3 * dt
        self.p = self.p + self.v * dt + 0.5 * a * dt * dt
        self.v = self.v + a * dt
        if not self.cfg.acc_vel:                  # constant BODY-frame velocity (robot_localization's model):
            Rot = self.R @ dR @ self.R.T          # the world velocity turns with the vehicle
            self.v = Rot @ self.v
            F[3:6, 3:6] = Rot
        self.R = self.R @ dR
        self._k += 1
        if self._k % 100 == 0:
            U, _, Vt = np.linalg.svd(self.R)
            self.R = U @ Vt
        self.P = F @ self.P @ F.T
        self.P[np.diag_indices(15)] += self._qd * dt

    def update(self, name, y, H, sd):
        """EKF update with residual y and Jacobian H over the error state [dp dv dtheta dbg dba] (attitude error on
        the body side, R_true = R Exp(dtheta)). Innovations beyond the chi^2 gate are rejected; when one aid has been
        rejected for longer than ``reset_s`` the states it observes are re-opened (covariance inflated) and the
        update is forced, as EKF stacks reset on innovation timeouts."""
        y = np.atleast_1d(np.asarray(y, float))
        Rn = np.broadcast_to(np.asarray(sd, float) ** 2, (len(y),))
        S = H @ self.P @ H.T + np.diag(Rn)
        Si = np.linalg.inv(S)
        if float(y @ Si @ y) > self.cfg.gate * len(y):
            self.n_rej[name] = self.n_rej.get(name, 0) + 1
            t0 = self._rej_since.setdefault(name, self.t)
            if self.t - t0 < self.cfg.reset_s:
                return False
            obs = np.flatnonzero(np.abs(H).sum(axis=0) > 0)
            self.P[obs, obs] = np.maximum(self.P[obs, obs], RESET_VAR[obs])
            self.n_reset[name] = self.n_reset.get(name, 0) + 1
            S = H @ self.P @ H.T + np.diag(Rn)
            Si = np.linalg.inv(S)
        self._rej_since.pop(name, None)
        K = self.P @ H.T @ Si
        self._inject(K @ y)
        IKH = EYE15 - K @ H
        self.P = IKH @ self.P @ IKH.T + (K * Rn) @ K.T
        return True

    # --- measurement models (nominal mounts); each returns residual and Jacobian
    def m_pos(self, z, r):
        H = np.zeros((3, 15))
        H[:, 0:3] = np.eye(3)
        H[:, 6:9] = -self.R @ skew(r)
        return z - (self.p + self.R @ r), H

    def m_yaw(self, psi):
        R = self.R
        d = R[0, 0] ** 2 + R[1, 0] ** 2
        H = np.zeros((1, 15))
        H[0, 7] = -(R[0, 0] * R[1, 2] - R[1, 0] * R[0, 2]) / d
        H[0, 8] = (R[0, 0] * R[1, 1] - R[1, 0] * R[0, 1]) / d
        return wrap(np.array([psi - np.arctan2(R[1, 0], R[0, 0])])), H

    def m_bodyvel(self, z, r, Rs):
        """Velocity of body point r in sensor axes Rs (DVL, visual odometry)."""
        vb = self.R.T @ self.v
        H = np.zeros((3, 15))
        H[:, 3:6] = Rs.T @ self.R.T
        H[:, 6:9] = Rs.T @ skew(vb)
        H[:, 9:12] = Rs.T @ skew(r)
        return z - Rs.T @ (vb + np.cross(self.w, r)), H

    def m_gnss_vel(self, z, r):
        H = np.zeros((3, 15))
        H[:, 3:6] = np.eye(3)
        wr = np.cross(self.w, r)
        H[:, 6:9] = -self.R @ skew(wr)
        H[:, 9:12] = self.R @ skew(r)
        return z - (self.v + self.R @ wr), H

    def m_grav(self, f):
        gb = self.R.T @ GVEC
        H = np.zeros((3, 15))
        H[:, 6:9] = -skew(gb)
        H[:, 12:15] = np.eye(3)
        return f - (-gb + self.ba), H

    def m_vprior(self):
        vb = self.R.T @ self.v
        H = np.zeros((3, 15))
        H[:, 3:6] = self.R.T
        H[:, 6:9] = skew(vb)
        return -vb, H


def _heading_from_mag(m_s, Rmag, R_est, decl):
    rpy = R_to_rpy(R_est)
    return compass_heading(Rmag @ m_s, rpy, decl)[0]


def _init_attitude(streams, cfg):
    imu = streams['imu']
    k = min(10, len(imu['t']))
    f = cfg.mount('imu').R @ imu['acc'][:k].mean(axis=0)
    roll = np.arctan2(-f[1], -f[2])
    pitch = np.arctan2(f[0], np.hypot(f[1], f[2]))
    yaw = 0.0
    if 'mocap' in cfg.aids and 'mocap' in streams and len(streams['mocap']['t']):
        Rm = rpy_to_R(streams['mocap']['rpy'][0]) @ cfg.mount('mocap').R.T
        yaw = R_to_rpy(Rm)[2]
    elif 'mag' in cfg.aids and 'mag' in streams and len(streams['mag']['t']):
        yaw = _heading_from_mag(streams['mag']['m'][0], cfg.mount('mag').R, rpy_to_R([roll, pitch, 0]),
                                cfg.declination)
    return rpy_to_R([roll, pitch, yaw])


class EKFRunner:
    """The stack's estimator fed one received sample at a time (``run_ekf`` is this over a whole log; world.online
    runs it live, in the control loop). Order of use: ``start`` once with the first samples of each stream, then for
    every received sample in receipt order ``advance(t_rx)`` (emits the outputs due before it) and ``process``.
    Outputs accumulate in ``out`` (t = state stamp, t_emit = emission time on the vehicle clock)."""

    def __init__(self, cfg: EKFConfig, rng):
        self.cfg, self.rng = cfg, rng
        self.kf = ESKF(cfg)
        self.out = {k: [] for k in ('t', 't_emit', 'pos', 'rpy', 'lin', 'ang')}
        self.started = False

    def start(self, streams, t_first, aids):
        """``streams``: name -> dict(t, t_rx, fields) holding at least each stream's first samples; ``aids``: the
        configured aids that deliver data; ``t_first``: receipt time of the first sample."""
        cfg, kf = self.cfg, self.kf
        self.aids = list(aids)
        kf.R = _init_attitude(streams, cfg)
        has_pos = any(a in aids for a in POS_AIDS)
        has_vel = any(a in aids for a in VEL_AIDS)
        self.prior = cfg.vel_prior_sd is not None and not has_pos and not has_vel
        if has_pos:
            a = next(a for a in POS_AIDS if a in aids)
            kf.p = streams[a]['pos'][0] - kf.R @ np.asarray(cfg.mount(a).lever, float)
        else:
            kf.P[0:3, 0:3] = np.eye(3) * 1e-6
        if 'depth' in aids:
            kf.p[2] = streams['depth']['z'][0]
        self.T = 1.0 / cfg.rate
        self.tau_next = t_first + self.rng.uniform(0, self.T) + 0.5      # outputs start after a short initialisation
        self.last_grav = self.last_prior = -1e9
        self.n_imu = 0
        self.H2 = np.zeros((2, 15))
        self.H2[0, 2] = self.H2[1, 5] = 1.0
        self.Hang = np.zeros((3, 15))
        self.Hang[:, 6:9] = np.eye(3)
        self.M = {n: (np.asarray(cfg.mount(n).lever, float), cfg.mount(n).R) for n in set(aids) | {'imu'}}
        self.started = True

    def advance(self, t_rx):
        """Emit every output due before receipt time ``t_rx``; returns how many were emitted."""
        kf, out, k = self.kf, self.out, 0
        while t_rx > self.tau_next:
            if kf.t is not None and self.n_imu > 20:
                out['t'].append(kf.t)
                out['t_emit'].append(self.tau_next)
                out['pos'].append(kf.p.copy())
                if self.cfg.two_d_mode:
                    yaw = R_to_rpy(kf.R)[2]
                    c, s_ = np.cos(yaw), np.sin(yaw)
                    out['rpy'].append(np.array([0.0, 0.0, yaw]))
                    out['lin'].append(np.array([c * kf.v[0] + s_ * kf.v[1], -s_ * kf.v[0] + c * kf.v[1], 0.0]))
                    out['ang'].append(np.array([0.0, 0.0, (kf.R @ kf.w)[2]]))
                else:
                    out['rpy'].append(R_to_rpy(kf.R))
                    out['lin'].append(kf.R.T @ kf.v)
                    out['ang'].append(kf.w.copy())
                k += 1
            self.tau_next += self.T
        return k

    def process(self, name, s, i):
        """Fuse sample ``i`` of stream ``name`` (``s``: dict of arrays with t and the sensor's fields)."""
        cfg, kf, sd = self.cfg, self.kf, self.cfg.sd
        if name == 'imu':
            kf.propagate(s['t'][i], s['gyro'][i], s['acc'][i])
            self.n_imu += 1
            if kf.t - self.last_grav >= cfg.grav_dt and abs(np.linalg.norm(kf.f) - G) < 0.5:
                self.last_grav = kf.t
                kf.update('grav', *kf.m_grav(kf.f), cfg.grav_sd)
            if cfg.two_d and self.n_imu % 5 == 0:
                kf.update('2d', np.array([-kf.p[2], -kf.v[2]]), self.H2, 0.01)
            if self.prior and kf.t - self.last_prior >= cfg.vel_prior_dt:
                self.last_prior = kf.t
                kf.update('vprior', *kf.m_vprior(), cfg.vel_prior_sd)
            return
        r, Rs = self.M[name]
        if name == 'mag':
            kf.update('mag', *kf.m_yaw(_heading_from_mag(s['m'][i], Rs, kf.R, cfg.declination)), sd['mag'])
        elif name == 'mocap':
            kf.update('mocap_pos', *kf.m_pos(s['pos'][i], r), sd['mocap_pos'])
            y = R_to_rotvec(kf.R.T @ rpy_to_R(s['rpy'][i]) @ Rs.T)
            kf.update('mocap_ang', y, self.Hang, sd['mocap_ang'])
        elif name == 'gnss':
            kf.update('gnss_pos', *kf.m_pos(s['pos'][i], r), sd['gnss_pos'])
            if 'vel' in s:
                kf.update('gnss_vel', *kf.m_gnss_vel(s['vel'][i], r), sd['gnss_vel'])
        elif name == 'usbl':
            kf.update('usbl', *kf.m_pos(s['pos'][i], r), sd['usbl'])
        elif name == 'depth':
            y, H = kf.m_pos(np.zeros(3), r)
            kf.update('depth', s['z'][i:i + 1] + y[2:3], H[2:3], sd['depth'])
        elif name in ('dvl', 'vo'):
            kf.update(name, *kf.m_bodyvel(s['vel'][i] if name == 'dvl' else s['lin'][i], r, Rs), sd[name])

    def result(self):
        res = {k: np.array(v) for k, v in self.out.items()}
        kf = self.kf
        res['info'] = {'rejected': kf.n_rej, 'resets': kf.n_reset, 'final_bg': kf.bg.tolist(),
                       'final_ba': kf.ba.tolist()}
        return res


def run_ekf(streams, cfg: EKFConfig, rng):
    """``streams``: name -> dict(t=stamps, t_rx=receipt, fields...) on the vehicle clock (as logged). Returns
    dict(t=stamp, t_emit=emission time, pos, rpy, lin, ang, info)."""
    if 'imu' not in streams or len(streams['imu']['t']) < 2:
        raise ValueError('EKF needs an IMU stream')
    aids = [a for a in cfg.aids if a in streams and len(streams[a]['t'])]
    ev = [(t, 0, 'imu', i) for i, t in enumerate(streams['imu']['t_rx'])]
    for a in aids:
        ev += [(t, 1, a, i) for i, t in enumerate(streams[a]['t_rx'])]
    ev.sort()
    run = EKFRunner(cfg, rng)
    run.start(streams, ev[0][0], aids)
    for t_rx, _, name, i in ev:
        run.advance(t_rx)
        run.process(name, streams[name], i)
    return run.result()


def run_pose_filter(streams, rate, rng, src='mocap', mount=None, q_acc=0.5, q_alpha=1.0, sd_pos=0.003, sd_ang=0.004):
    """Constant-velocity Kalman filter per axis on mocap position (world) and Euler angles; outputs body twist.
    q_acc / q_alpha (team tuning) ASSUMED, sweep x0.3-x3."""
    s = streams[src]
    m = mount or Mount()
    t, trx = s['t'], s['t_rx']
    Rb = rpy_to_R(s['rpy']) @ m.R.T
    rpy = R_to_rpy(Rb)
    pos = s['pos'] - np.einsum('nij,j->ni', Rb, np.asarray(m.lever, float))
    ang = np.unwrap(rpy, axis=0)
    Y = np.column_stack([pos, ang])
    x = np.zeros((6, 2))
    x[:, 0] = Y[0]
    P = np.tile(np.diag([1e-4, 1.0]), (6, 1, 1))
    qs = np.array([q_acc] * 3 + [q_alpha] * 3)
    rs = np.array([sd_pos] * 3 + [sd_ang] * 3)
    T = 1.0 / rate
    tau = trx[0] + rng.uniform(0, T) + 0.3
    out = {k: [] for k in ('t', 't_emit', 'pos', 'rpy', 'lin', 'ang')}
    tk = t[0]
    for i in range(1, len(t)):
        while trx[i] > tau:
            xe = x[:, 0]                         # stamp = last measurement time (no extrapolation)
            r_, p_, y_ = xe[3], xe[4], xe[5]
            Rk = rpy_to_R([r_, p_, y_])
            E = np.array([[1, 0, -np.sin(p_)], [0, np.cos(r_), np.sin(r_) * np.cos(p_)],
                          [0, -np.sin(r_), np.cos(r_) * np.cos(p_)]])
            out['t'].append(tk)
            out['t_emit'].append(tau)
            out['pos'].append(xe[:3].copy())
            out['rpy'].append(np.array([r_, p_, wrap(y_)]))
            out['lin'].append(Rk.T @ x[:3, 1])
            out['ang'].append(E @ x[3:, 1])
            tau += T
        dt = t[i] - tk
        if dt <= 0:
            continue
        F = np.array([[1, dt], [0, 1]])
        Qb = np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
        for j in range(6):
            x[j] = F @ x[j]
            P[j] = F @ P[j] @ F.T + qs[j] ** 2 * Qb
            S = P[j][0, 0] + rs[j] ** 2
            K = P[j][:, 0] / S
            x[j] = x[j] + K * (Y[i, j] - x[j, 0])
            P[j] = P[j] - np.outer(K, P[j][0])
        tk = t[i]
    res = {k: np.array(v) for k, v in out.items()}
    res['info'] = {}
    return res
