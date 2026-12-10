"""Free-run prediction scoring for the boat held-out check (bench only: the one place that reads the optical truth).

From an anchor instant t0 (a valid TRUTH sample) a model gets the TRUTH pose there and a velocity estimate from the
vehicle's own odometry (ODL, never truth), then predicts on the logged per-thruster commands alone. Errors:
  pos_err_m   |p_pred - p_truth| at the valid TRUTH sample nearest t0 + h (prediction interpolated to that sample's
              own time, so no sample-spacing error); NaN if no valid sample within ``tol`` of t0 + h
  yaw_err_rad |wrap(psi_pred - psi_truth)| at the same sample
  u/v/r_err   |nu_pred - nu_odl| at the ODL sample nearest t0 + h (body FRD; m/s, m/s, rad/s)
Models share one interface: ``run(cmd_t, cmd_a, t0, pose0, nu0, t_end) -> (t, pose (N,3), nu (N,3))``.

Reference point: TRUTH and ODL are base_link; the planar model is about the CG, 4-9 mm away in this corpus (configs
cg_x/cg_y), so r x d (< 0.01 m/s at 1 rad/s) is ignored.
"""
from __future__ import annotations

import numpy as np

from hydroid.model import planar as P

HORIZONS = (1.0, 3.0, 10.0)
METRICS = ('pos_err_m', 'yaw_err_rad', 'u_err_mps', 'v_err_mps', 'r_err_radps')


def wrap(a):
    return (np.asarray(a, float) + np.pi) % (2 * np.pi) - np.pi


def nearest_valid(t, valid, tq, tol):
    """Index of the valid sample of times ``t`` nearest ``tq``, or -1 if none lies within ``tol``."""
    t = np.asarray(t, float)
    idx = np.flatnonzero(np.asarray(valid, bool))
    if idx.size == 0:
        return -1
    tv = t[idx]
    j = int(np.searchsorted(tv, tq))
    cand = [k for k in (j - 1, j) if 0 <= k < len(tv)]
    k = min(cand, key=lambda k: abs(tv[k] - tq))
    return int(idx[k]) if abs(tv[k] - tq) <= tol else -1


# ------------------------------------------------------------------------------------------------ models
class Zero:
    name = 'zero'

    def run(self, cmd_t, cmd_a, t0, pose0, nu0, t_end, dt=0.02):
        t = np.arange(t0, t_end + dt / 2, dt)
        return t, np.tile(np.asarray(pose0, float), (len(t), 1)), np.zeros((len(t), 3))


class ConstVel:
    """Constant body twist (u, v, r) from the initial estimate, integrated exactly (an arc)."""
    name = 'const_vel'

    def run(self, cmd_t, cmd_a, t0, pose0, nu0, t_end, dt=0.02):
        t = np.arange(t0, t_end + dt / 2, dt)
        u, v, r = (float(x) for x in nu0)
        x0, y0, p0 = (float(x) for x in pose0)
        s = t - t0
        psi = p0 + r * s
        if abs(r) < 1e-6:
            c, sn = np.cos(p0), np.sin(p0)
            x = x0 + (c * u - sn * v) * s
            y = y0 + (sn * u + c * v) * s
        else:
            # integral of R(p0 + r s) [u, v] ds
            x = x0 + (u * (np.sin(psi) - np.sin(p0)) + v * (np.cos(psi) - np.cos(p0))) / r
            y = y0 + (-u * (np.cos(psi) - np.cos(p0)) + v * (np.sin(psi) - np.sin(p0))) / r
        return t, np.column_stack([x, y, psi]), np.tile([u, v, r], (len(t), 1))


class Physical:
    """A hydroid.model.physical.Physical (planar part) driven by per-thruster commands: zero-order hold, command
    delay, per-thruster first-order lag, RK4 on (nu, pose) with the wrench held over each step; world current."""

    def __init__(self, ph, current=(0.0, 0.0), name='model', delay=None):
        self.ph, self.name = ph, name
        self.cur = np.asarray(current, float)
        self.delay = float(ph.delay if delay is None else delay)
        self.th = ph.theta()
        self.Minv = np.linalg.inv(ph.M)

    def _acc(self, nu, psi, tau):
        nu_c = P.body_current(psi, self.cur)
        nur = nu - nu_c
        f = self.th @ P.phi(nur) + tau + self.ph.bias
        return self.Minv @ f + np.array([nu[2] * nu_c[1], -nu[2] * nu_c[0], 0.0])

    def run(self, cmd_t, cmd_a, t0, pose0, nu0, t_end, dt=0.02):
        t = np.arange(t0, t_end + dt / 2, dt)
        idx = np.clip(np.searchsorted(cmd_t, t - self.delay, side='right') - 1, 0, len(cmd_t) - 1)
        a_cmd = np.asarray(cmd_a, float)[idx]
        al = 1.0 - np.exp(-dt / np.maximum(self.ph.thr.lag, 1e-6))
        a = a_cmd[0].copy()
        nu = np.asarray(nu0, float).copy()
        x = np.asarray(pose0, float).copy()
        pose = np.empty((len(t), 3))
        nus = np.empty((len(t), 3))

        def f(nu, x, tau):
            c, s = np.cos(x[2]), np.sin(x[2])
            return self._acc(nu, x[2], tau), np.array([c * nu[0] - s * nu[1], s * nu[0] + c * nu[1], nu[2]])

        for i in range(len(t)):
            pose[i], nus[i] = x, nu
            if i == len(t) - 1:
                break
            a = a + al * (a_cmd[i] - a)
            tau = self.ph.thr.wrench(a)[[0, 1, 5]]
            k1 = f(nu, x, tau)
            k2 = f(nu + 0.5 * dt * k1[0], x + 0.5 * dt * k1[1], tau)
            k3 = f(nu + 0.5 * dt * k2[0], x + 0.5 * dt * k2[1], tau)
            k4 = f(nu + dt * k3[0], x + dt * k3[1], tau)
            nu = nu + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            x = x + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            if not np.all(np.isfinite(nu)) or np.abs(nu).max() > 50:
                pose[i + 1:], nus[i + 1:] = np.nan, np.nan
                break
        return t, pose, nus


# ------------------------------------------------------------------------------------------------ anchors + score
def anchor_times(log, truth, kind='start'):
    """t0 for a trial: 'start' = the first valid TRUTH sample at which the odometry can give a velocity (inside the
    odometry's span); 'cmd' = the first valid TRUTH sample at or after the first non-neutral thruster command.
    None when there is no such sample."""
    od = log['odom'].t
    if od.size < 2:
        return None
    tv = truth.t[truth['valid'] & (truth.t >= od[0]) & (truth.t <= od[-1])]
    if kind == 'start':
        return float(tv[0]) if tv.size else None
    th = log['thrusters']
    on = np.flatnonzero(np.any(np.abs(th['a']) > 1e-9, axis=1))
    if on.size == 0:
        return None
    tv = tv[tv >= th.t[on[0]]]
    return float(tv[0]) if tv.size else None


def initial_state(log, truth, t0):
    """(pose0, nu0): TRUTH pose at the valid sample t0; body velocity from the odometry interpolated at t0."""
    k = nearest_valid(truth.t, truth['valid'], t0, 1e-6)
    pose0 = np.array([truth['pos'][k, 0], truth['pos'][k, 1], truth['yaw'][k]])
    od = log['odom']
    nu0 = np.array([np.interp(t0, od.t, od['lin'][:, 0]), np.interp(t0, od.t, od['lin'][:, 1]),
                    np.interp(t0, od.t, od['ang'][:, 2])])
    return pose0, nu0


def errors(t, pose, nu, t0, truth, odom_t, odom_nu, horizons=HORIZONS, tol=0.1):
    """{h: {metric: abs error}} of a predicted trajectory (t, pose, nu) against TRUTH (valid rows only) and ODL."""
    out = {}
    for h in horizons:
        e = dict.fromkeys(METRICS, np.nan)
        k = nearest_valid(truth.t, truth['valid'], t0 + h, tol)
        if k >= 0 and t[0] <= truth.t[k] <= t[-1]:
            pp = np.array([np.interp(truth.t[k], t, pose[:, j]) for j in range(3)])
            e['pos_err_m'] = float(np.hypot(*(pp[:2] - truth['pos'][k])))
            e['yaw_err_rad'] = float(abs(wrap(pp[2] - truth['yaw'][k])))
        j = nearest_valid(odom_t, np.ones(len(odom_t), bool), t0 + h, tol)
        if j >= 0 and t[0] <= odom_t[j] <= t[-1]:
            pn = np.array([np.interp(odom_t[j], t, nu[:, i]) for i in range(3)])
            d = np.abs(pn - odom_nu[j])
            e['u_err_mps'], e['v_err_mps'], e['r_err_radps'] = (float(x) for x in d)
        out[h] = e
    return out


def score_trial(models, log, truth, anchors=('start', 'cmd'), horizons=HORIZONS, keep=False):
    """Rows {anchor, model, horizon, metric: value} for one trial (and the trajectories when ``keep``)."""
    th, od = log['thrusters'], log['odom']
    odom_nu = np.column_stack([od['lin'][:, 0], od['lin'][:, 1], od['ang'][:, 2]])
    rows, traj = [], {}
    for an in anchors:
        t0 = anchor_times(log, truth, an)
        if t0 is None:
            continue
        pose0, nu0 = initial_state(log, truth, t0)
        for m in models:
            t, pose, nu = m.run(th.t, th['a'], t0, pose0, nu0, t0 + max(horizons) + 0.25)   # past the last sample used
            for h, e in errors(t, pose, nu, t0, truth, od.t, odom_nu, horizons).items():
                rows.append(dict(anchor=an, model=m.name, horizon=h, **e))
            if keep:
                traj[(an, m.name)] = (t, pose, nu)
    return (rows, traj) if keep else rows
