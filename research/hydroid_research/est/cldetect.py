"""Closed-loop detection with a known controller structure (C3; EST-OE item 4; theory §3 "closed loop").

The qualification test (hydroid_research.est.qualify) asks whether per-thruster commands are a static mix of the pilot axes
and, if not, whether the remainder is explained by generic state. It misses low-authority assisted feedback (heading
hold on top of manual surge/sway): each thruster command stays > 99 % explained by the pilot mix, so the test never
reaches the state stage (EST-MINE: 110/110 assisted rov/cat segments missed).

Here the test is aimed at the suspected loop. For a heading-hold autopilot of known form (PID on heading error, the
reference integrating the yaw stick as a heading-rate command, ArduSub/PX4 "stabilize"-like), per segment:
  y      = yaw-moment proxy from the commands (allocation row N of the known geometry, quadratic thrust law, forward /
           reverse gain ratio from the identifier; fin vehicles: the rudder command, with the usual 1 / max(|u|, u_min)^2
           gain schedule on the PID kernel), i.e. the controller's output in its own units; samples with any actuator
           at its limit are excluded (saturation hides the controller output);
  H0     : y = static pilot mix [1, P, P|P|, P^3] + e                        (open loop at command level)
  H1     : H0 + PID kernel of the heading error e_psi = psi_ref - psi with psi_ref = psi(t0) + c int P_yaw dt:
           regressors [int P_yaw, psi - psi(t0), r, t - t0, int (psi - psi(t0)), int int P_yaw]
  test   : LR = n_eff log(SSE0 / SSE1) ~ chi2(6) (n_eff from the lag-1 autocorrelation of the H1 residual), flag if
           p < alpha and the partial R^2 >= r2_min (effect-size gate against pilot-in-the-loop leakage).
The PID kernel is also compared with qualify's generic state model (2-s block intercepts + heading + yaw rate) by BIC.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def yaw_proxy(lc, spec, rho=1.0, sat=0.995):
    """Controller-output proxy at command samples and an unsaturated mask (any actuator at its limit hides the
    controller output). lc: offset-corrected log (NaN decoded). spec: mine.Spec. thr: allocation row N of
    a|a| (forward/reverse gain ratio rho); fin: the rudder command itself (the gain schedule enters H1)."""
    c = lc["cmd"]
    a = c["u"]
    a = (a - 1500.0) / 400.0 if lc.meta["cmd_kind"] == "pwm_us" else np.asarray(a, float)
    if spec.kind == "thr":
        s = a * np.abs(a) * np.where(a >= 0, 1.0, rho)
        unsat = np.all(np.abs(a) < sat, axis=1)
        return c.t, s @ spec.B[2], unsat
    lim = np.nanmax(np.abs(a[:, 1])) if np.isfinite(a[:, 1]).any() else 1.0
    unsat = (np.abs(a[:, 1]) < sat * lim) & (np.abs(a[:, 0]) < sat)
    return c.t, a[:, 1], unsat


def _cumint(x, t):
    dt = np.diff(t, prepend=t[0])
    return np.cumsum(x * dt)


def _sse(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    return float(e @ e), e


def segment_test(t, y, P, psi, r, yaw_axis, alpha=0.01, r2_min=0.5, block_s=2.0, sched=None):
    """One segment. t (n,), y (n,), P (n, k) pilot axes, psi (n,) heading (unwrapped), r (n,) yaw rate.
    sched (n,): gain schedule dividing the PID kernel (fin: max(|u|, u_min)^2), None = 1."""
    n = len(t)
    t0 = t[0]
    H0 = np.column_stack([np.ones(n), P, P * np.abs(P), P ** 3])
    vy = float(np.var(y))
    sse0, e0 = _sse(H0, y)
    out = dict(n=n, var_y=vy)
    if vy < 1e-10 or sse0 < 1e-9 * vy * n:
        out.update(flag=False, p=1.0, r2_partial=0.0, lr=0.0, reason="explained_by_pilot_mix")
        return out
    py = P[:, yaw_axis]
    ip = _cumint(py, t)
    dpsi = psi - psi[0]
    pid = np.column_stack([ip, dpsi, r, t - t0, _cumint(dpsi, t), _cumint(ip, t)])
    if sched is not None:
        pid = pid / sched[:, None]
    H1 = np.column_stack([H0, pid])
    sse1, e1 = _sse(H1, y)
    rho = float(np.clip(np.corrcoef(e1[:-1], e1[1:])[0, 1], 0, 0.99)) if n > 10 else 0.0
    neff = max(n * (1 - rho) / (1 + rho), 10.0)
    lr = neff * np.log(max(sse0, 1e-300) / max(sse1, 1e-300))
    p = float(stats.chi2.sf(lr, pid.shape[1]))
    r2p = 1 - sse1 / sse0
    # generic state model of the qualification test (block intercepts + heading + yaw rate)
    blk = np.floor((t - t0) / block_s).astype(int)
    Db = (blk[:, None] == np.unique(blk)[None, :]).astype(float)
    Hg = np.column_stack([H0, Db[:, 1:], dpsi, r]) if sched is None else \
        np.column_stack([H0, Db[:, 1:] / sched[:, None], dpsi / sched, r / sched])
    sseg, _ = _sse(Hg, y)
    bic = lambda sse, k: neff * np.log(max(sse, 1e-300) / n) + k * np.log(neff)
    out.update(flag=bool(p < alpha and r2p >= r2_min), p=p, r2_partial=float(r2p), lr=float(lr), neff=float(neff),
               bic_open=float(bic(sse0, H0.shape[1])), bic_pid=float(bic(sse1, H1.shape[1])),
               bic_generic=float(bic(sseg, Hg.shape[1])), r2_partial_generic=float(1 - sseg / sse0))
    return out


def detect(lc, spec, segments, rho=1.0, vel_fn=None, alpha=0.01, r2_min=0.5, u_min=0.3, min_n=30):
    """Run the heading-PID test on every qualification segment (dicts with t0, t1). lc: corrected log with cmd,
    pilot, imu (gyro) and attitude or gt_pose (heading). vel_fn(t) -> surge speed (fin gain schedule; no DVL:
    pose-derived). Saturated samples are excluded. Returns a list of per-segment result dicts."""
    tc, y, unsat = yaw_proxy(lc, spec, rho)
    ok = np.isfinite(y) & unsat
    names = lc.meta.get("pilot_axes", [])
    yaw_axis = names.index("yaw") if "yaw" in names else (names.index("psi_ref") if "psi_ref" in names else 0)
    P = lc.interp("pilot", "axes", tc, hold=True)
    if "attitude" in lc:
        psi = lc.interp("attitude", "rpy", tc, angle=True)[:, 2]
    else:
        psi = lc.interp("gt_pose", "yaw", tc, angle=True)
    r = lc.interp("imu", "gyro", tc)[:, 2]
    sched = None
    if spec.kind != "thr":
        u = vel_fn(tc) if vel_fn is not None else np.ones(len(tc))
        sched = np.maximum(np.abs(u), u_min) ** 2
    res = []
    for s in segments:
        m = (tc >= s["t0"]) & (tc < s["t1"]) & ok
        if m.sum() < min_n:
            res.append(dict(t0=s["t0"], t1=s["t1"], flag=False, p=np.nan, reason="too_few_unsaturated",
                            n=int(m.sum())))
            continue
        o = segment_test(tc[m], y[m], P[m], psi[m], r[m], yaw_axis, alpha, r2_min,
                         sched=None if sched is None else sched[m])
        o.update(t0=s["t0"], t1=s["t1"])
        res.append(o)
    return res
