"""Data-quality measurements for a VehicleLog: the evidence for which qualification checks the core needs (RQ3).

Every function takes a VehicleLog in the common schema and returns rows
  {"check", "stream", "value", "unit", "flag", "note"}
so the same report runs on any vehicle / pathway. Nothing here is BlueROV-specific except the thrust map it is given.
"""
from __future__ import annotations

import numpy as np

from .t200 import body_wrench, normalized_to_pwm


def _row(check, stream, value, unit="", flag="", note=""):
    return {"check": check, "stream": stream, "value": value, "unit": unit, "flag": flag, "note": note}


# ------------------------------------------------------------------ signal helpers
def sg_coeffs(window, order, deriv, dt):
    """Savitzky-Golay convolution weights (central point) for derivative `deriv` (numpy only)."""
    h = window // 2
    x = np.arange(-h, h + 1) * dt
    A = np.vander(x, order + 1, increasing=True)
    pinv = np.linalg.pinv(A)
    return pinv[deriv] * np.prod(np.arange(1, deriv + 1)) if deriv else pinv[0]


def sg_filter(y, window, order, deriv, dt):
    c = sg_coeffs(window, order, deriv, dt)
    y = np.asarray(y, float)
    if y.ndim == 1:
        return np.convolve(y, c[::-1], mode="same")
    return np.column_stack([np.convolve(y[:, j], c[::-1], mode="same") for j in range(y.shape[1])])


def gap_mask(t_stream, t_grid, max_gap):
    """True where t_grid lies inside a stream gap longer than max_gap (or outside the stream span)."""
    ts = np.asarray(t_stream)
    i = np.clip(np.searchsorted(ts, t_grid), 1, len(ts) - 1)
    gap = ts[i] - ts[i - 1]
    return (gap > max_gap) | (t_grid < ts[0]) | (t_grid > ts[-1])


def xcorr_lag(x, y, dt, max_lag_s):
    """Lag (s) maximising the normalised cross-correlation of y(t) with x(t - lag), lag in [0, max_lag_s]."""
    x = (x - x.mean()) / (x.std() + 1e-12)
    y = (y - y.mean()) / (y.std() + 1e-12)
    n = len(x)
    lags = np.arange(0, int(max_lag_s / dt) + 1)
    c = np.array([np.dot(x[: n - k], y[k:]) / (n - k) for k in lags])
    k = int(np.argmax(c))
    sub = 0.0
    if 0 < k < len(c) - 1:
        den = c[k - 1] - 2 * c[k] + c[k + 1]
        sub = 0.5 * (c[k - 1] - c[k + 1]) / den if den != 0 else 0.0
    return (k + sub) * dt, float(c[k]), float(c[0])


def body_rates_gt(log, t):
    """Ground-truth (u, v, r) at t: body velocity from gt_vel; yaw rate from gt angular rate if present, else from
    differentiated ground-truth heading (smoothed)."""
    uvw = log.interp("gt_vel", "lin_body", t)
    if "ang_body" in log["gt_vel"].data:
        r = log.interp("gt_vel", "ang_body", t)[:, 2]
    else:
        src = "gt_heading_markers" if "gt_heading_markers" in log else "gt_pose"
        yaw = log.interp(src, "yaw", t, angle=True)
        r = np.gradient(yaw, t)
    return uvw[:, 0], uvw[:, 1], r


# ------------------------------------------------------------------ checks
def timing(log):
    out = []
    for n, s in log.streams.items():
        if s.t.size < 3:
            continue
        d = np.diff(s.t)
        med = float(np.median(d))
        gaps = d > 3 * med
        out += [
            _row("rate", n, round(1 / med, 3), "Hz"),
            _row("jitter_std", n, round(float(np.std(d[~gaps])) * 1e3, 3) if (~gaps).any() else np.nan, "ms"),
            _row("dt_p99", n, round(float(np.percentile(d, 99)) * 1e3, 3), "ms"),
            _row("n_gaps_gt3dt", n, int(gaps.sum()), "count"),
            _row("longest_gap", n, round(float(d.max()), 3), "s", "GAP" if d.max() > max(0.5, 10 * med) else ""),
            _row("gap_time_frac", n, round(float(d[gaps].sum() / (s.t[-1] - s.t[0])), 4), "1"),
        ]
    if "t_bag" in log["cmd"].data:   # transport delay jitter (autopilot sample time -> logger receive time)
        dl = log["cmd"]["t_bag"] - log["cmd"].t
        out.append(_row("transport_delay_p50_p99", "cmd", f"{np.percentile(dl, 50)*1e3:.1f}/{np.percentile(dl, 99)*1e3:.1f}",
                        "ms", "", "bag receive minus autopilot timestamp (offset-corrected, min-referenced)"))
    return out


def command_coding(log):
    u = log["cmd"]["u"]
    out = []
    nan = np.isnan(u)
    if nan.any():
        out.append(_row("cmd_nan_frac", "cmd", round(float(nan.mean()), 4), "1", "NAN_CODED",
                        f"per-thruster {np.round(nan.mean(0), 3).tolist()}; all-NaN rows {nan.all(1).mean():.3f} "
                        "(PX4: NaN = motor stopped/disarmed; must be decoded, not interpolated)"))
    pwm = u if log.meta["cmd_kind"] == "pwm_us" else normalized_to_pwm(u)
    dev = np.abs(pwm - 1500.0)
    out.append(_row("cmd_in_deadband_frac", "cmd", round(float(((dev > 0) & (dev < 28)).mean()), 4), "1", "",
                    "0 < |PWM-1500| < 28 us: commanded but ~zero bench thrust (T200 deadband 1472-1528 us)"))
    out.append(_row("cmd_saturated_frac", "cmd", round(float((dev >= 395).mean()), 4), "1",
                    "SAT" if (dev >= 395).mean() > 0.01 else ""))
    out.append(_row("thrust_source", "cmd", "command_only", "", "THRUST_FROM_CMD",
                    "no thrust/RPM/current per thruster logged: thrust needs a thruster map (T200 bench curve)"))
    return out


def voltage(log, tmap):
    if "battery" not in log:
        return [_row("battery", "battery", "absent", "", "NO_VOLTAGE")]
    b = log["battery"]
    v, t = b["voltage"], b.t
    ok = v > 5
    v, t = v[ok], t[ok]
    out = [_row("voltage_start_end", "battery", f"{v[:10].mean():.2f}/{v[-10:].mean():.2f}", "V"),
           _row("voltage_min_max", "battery", f"{v.min():.2f}/{v.max():.2f}", "V")]
    F = np.abs(body_wrench(log, tmap, t, volt_override=16.0)[:, :3]).sum(1)   # load proxy at nominal voltage
    A = np.column_stack([np.ones_like(t), (t - t[0]) / 60.0, F / 100.0])
    c, *_ = np.linalg.lstsq(A, v, rcond=None)
    out.append(_row("voltage_drain", "battery", round(float(c[1]), 4), "V/min"))
    out.append(_row("voltage_sag_per_100N", "battery", round(float(c[2]), 4), "V/100N", "SAG" if c[2] < -0.05 else "",
                    "regression of V on time and |thrust| load proxy"))
    ratio = float(tmap.thrust_n(1900.0, v.min()) / tmap.thrust_n(1900.0, v.max()))
    out.append(_row("max_thrust_ratio_vmin_vmax", "battery", round(ratio, 3), "1",
                    "V_DEP" if ratio < 0.9 else "", "T200 bench thrust at 1900 us, V_min vs V_max"))
    return out


def lag_scan(f, a, vel, dt, lags_s):
    """Equation-error lag scan: for each lag L regress a(t) on [f(t-L), vel, vel|vel|, 1]; returns (lags, R2, coef_f).
    Unlike a raw cross-correlation this accounts for damping, so the peak sits at the input delay."""
    n = len(f)
    r2, cf = [], []
    for L in lags_s:
        k = int(round(L / dt))
        if k >= 0:
            fi, ai, vi = f[: n - k], a[k:], vel[k:]
        else:
            fi, ai, vi = f[-k:], a[: n + k], vel[: n + k]
        A = np.column_stack([fi, vi, vi * np.abs(vi), np.ones_like(fi)])
        c, *_ = np.linalg.lstsq(A, ai, rcond=None)
        r2.append(1 - np.sum((ai - A @ c) ** 2) / np.sum((ai - ai.mean()) ** 2))
        cf.append(c[0])
    return np.asarray(lags_s), np.asarray(r2), np.asarray(cf)


def latency(log, tmap, dt=0.02, lag_range=(-1.0, 1.0)):
    """Command -> response delay for surge and yaw by an equation-error lag scan between the estimated thrust
    force/moment and the measured ground-truth acceleration. Negative values mean the response is logged *before*
    the command that caused it: a clock/timestamp offset between the command log and the ground-truth log."""
    t0, t1 = log.t_span
    t = np.arange(t0 + 1, t1 - 1, dt)
    ok = ~gap_mask(log["gt_vel"].t, t, 0.1)
    u, v, r = body_rates_gt(log, t)
    us, rs = sg_filter(u, 25, 2, 0, dt), sg_filter(r, 25, 2, 0, dt)
    au, ar = sg_filter(u, 25, 2, 1, dt), sg_filter(r, 25, 2, 1, dt)
    tau = body_wrench(log, tmap, t)
    lags = np.arange(lag_range[0], lag_range[1] + 1e-9, dt)
    out = []
    for name, f, a, vel in (("surge", tau[:, 0], au, us), ("yaw", tau[:, 5], ar, rs)):
        # drop gap samples after shifting by keeping only the longest valid stretch logic: zero-weight bad samples
        w = ok.astype(float)
        L, r2, cf = lag_scan(f * w, a * w, vel * w, dt, lags)
        k = int(np.argmax(r2))
        flag = "CLOCK_OFFSET" if L[k] < -0.05 else ("LAG" if L[k] > 0.15 else "")
        out.append(_row(f"latency_{name}", "cmd->gt", round(float(L[k]), 3), "s", flag,
                        f"R2 {r2[k]:.2f} at peak vs {r2[np.argmin(np.abs(L))]:.2f} at 0; input coef sign "
                        f"{'+' if cf[k] > 0 else '-'}; cmd rate {log['cmd'].rate_hz:.0f} Hz"))
    return out


def clock_offset(log, dt=0.02, max_lag=1.0):
    """Model-free offset between the onboard telemetry clock and the ground-truth clock: lag of the peak
    cross-correlation of IMU yaw rate with ground-truth yaw rate (positive = onboard stamped late)."""
    if "imu" not in log:
        return []
    t0, t1 = log.t_span
    t = np.arange(t0 + 1, t1 - 1, dt)
    ok = ~gap_mask(log["gt_vel"].t, t, 0.1)
    g = log.interp("imu", "gyro", t)[:, 2]
    _, _, r = body_rates_gt(log, t)
    r = sg_filter(r, 11, 2, 0, dt)
    g, r = g * ok, r * ok
    best = (-2.0, 0.0)
    for k in range(-int(max_lag / dt), int(max_lag / dt) + 1):
        a, b = (g[k:], r[: len(r) - k]) if k >= 0 else (g[: len(g) + k], r[-k:])
        c = np.corrcoef(a, b)[0, 1]
        if c > best[0]:
            best = (c, k * dt)
    return [_row("onboard_vs_gt_clock_offset", "imu,gt", round(best[1], 3), "s",
                 "CLOCK_OFFSET" if abs(best[1]) > 0.05 else "", f"peak corr gyro_z vs gt r {best[0]:.2f}")]


R2_PILOT_OPEN = 0.99    # command explained by a static linear mixer of the pilot axes
R2_STATE_FB = 0.3       # share of the mixer residual explained by vehicle state (feedback signature)


def _cl_windows(log, window_s=20.0):
    """Per window: (t_start, R2 of commands on pilot axes, R2 of the residual on state, closed?)."""
    c = log["cmd"]
    tw = c.t
    U = np.nan_to_num(c["u"], nan=0.0)
    if log.meta["cmd_kind"] == "pwm_us":
        U = (U - 1500.0) / 400.0
    P = log.interp("pilot", "axes", tw, hold=True) if "pilot" in log else np.zeros((len(tw), 0))
    feats = []
    if "attitude" in log:
        feats.append(log.interp("attitude", "rpy", tw, angle=True))
    if "imu" in log:
        feats.append(log.interp("imu", "gyro", tw))
    if "depth" in log:
        feats.append(log.interp("depth", "depth", tw)[:, None])
    X = np.column_stack(feats) if feats else np.zeros((len(tw), 0))
    out = []
    k0 = tw[0]
    while k0 + window_s <= tw[-1] + 1e-9:
        m = (tw >= k0) & (tw < k0 + window_s)
        Uw = U[m]
        tot = ((Uw - Uw.mean(0)) ** 2).sum(0) if m.sum() else np.zeros(1)
        act = tot > 1e-6
        if m.sum() >= 30 and act.any():
            A = np.column_stack([np.ones(m.sum()), P[m]])
            cf, *_ = np.linalg.lstsq(A, Uw, rcond=None)
            res = Uw - A @ cf
            rp = float(np.median(1 - (res ** 2).sum(0)[act] / tot[act]))
            Xs = np.column_stack([X[m] - X[m].mean(0), np.linspace(-1, 1, m.sum())])     # + linear detrend
            cs, *_ = np.linalg.lstsq(Xs, res, rcond=None)
            rs = float(np.median(1 - ((res - Xs @ cs) ** 2).sum(0)[act] / np.maximum((res ** 2).sum(0)[act], 1e-12)))
            out.append((k0, rp, rs, (rp < R2_PILOT_OPEN) and (rs > R2_STATE_FB)))
        k0 += window_s
    return out


def closed_loop(log, window_s=20.0):
    """Windowed test for feedback in the commands. Per window: R2 of commands on pilot inputs (an open-loop mixer is
    linear in the pilot axes); then R2 of the residual on state features (attitude, rates, depth): feedback leaves a
    residual that the state explains. Mode flags, when logged, are reported alongside."""
    W = _cl_windows(log, window_s)
    if not W:
        return [_row("closed_loop", "cmd", "undetermined", "", "", "no active windows")]
    r2p = [w[1] for w in W]
    r2s = [w[2] for w in W]
    frac = float(np.mean([w[3] for w in W]))
    out = [_row("cmd_from_pilot_R2_median", "cmd,pilot", round(float(np.median(r2p)), 3), "1", "",
                f"{len(W)} windows of {window_s:.0f} s; min {np.min(r2p):.2f}"),
           _row("residual_from_state_R2_median", "cmd,state", round(float(np.median(r2s)), 3), "1"),
           _row("closed_loop_window_frac", "cmd", round(frac, 3), "1", "CLOSED_LOOP" if frac > 0.2 else "",
                f"window flagged if R2(pilot)<{R2_PILOT_OPEN} and R2(residual|state)>{R2_STATE_FB}")]
    if "mode" in log:
        fl = log["mode"]["flags"]
        names = log.meta.get("mode_flags", [])
        on = [names[i] for i in range(fl.shape[1]) if fl[:, i].mean() > 0.5]
        out.append(_row("mode_flags_on", "mode", "+".join(on), "",
                        "CLOSED_LOOP" if ("attitude" in on or "altitude" in on) else "",
                        "autopilot loops engaged per logged control mode"))
    return out


def open_loop_mask(log, t, window_s=20.0):
    """True at times inside windows judged open-loop: by logged mode flags when present (no attitude/altitude/
    position loop engaged), otherwise by the windowed feedback test of closed_loop()."""
    t = np.asarray(t)
    if "mode" in log:
        names = log.meta.get("mode_flags", [])
        fl = log.interp("mode", "flags", t, hold=True)
        loops = [i for i, n in enumerate(names) if n in ("attitude", "altitude", "position", "velocity", "climb_rate")]
        return ~(fl[:, loops] > 0.5).any(1)
    mask = np.zeros(len(t), bool)
    for k0, _, _, closed in _cl_windows(log, window_s):
        if not closed:
            mask |= (t >= k0) & (t < k0 + window_s)
    return mask


def _rest_mask(log, t):
    u, v, r = body_rates_gt(log, t)
    return (np.hypot(u, v) < 0.02) & (np.abs(r) < 0.02)


def bias_drift(log, dt=0.1):
    out = []
    t0, t1 = log.t_span
    t = np.arange(t0 + 1, t1 - 1, dt)
    ok = ~gap_mask(log["gt_vel"].t, t, 0.1)
    if "imu" in log:
        g = log.interp("imu", "gyro", t)
        a = log.interp("imu", "acc", t)
        _, _, r = body_rates_gt(log, t)
        e = (g[:, 2] - r)[ok]
        out.append(_row("gyro_z_minus_gt_r_mean", "imu,gt", round(float(np.mean(e)), 5), "rad/s",
                        "BIAS" if abs(np.mean(e)) > 0.005 else "", f"std {np.std(e):.4f}"))
        n3 = len(e) // 3
        if n3 > 10:
            out.append(_row("gyro_z_bias_drift_first_last_third", "imu,gt",
                            round(float(np.mean(e[-n3:]) - np.mean(e[:n3])), 5), "rad/s"))
        rest = _rest_mask(log, t) & ok
        out.append(_row("rest_time_frac", "gt", round(float(rest.mean()), 3), "1", "", "|v|<2 cm/s and |r|<0.02 rad/s"))
        if rest.sum() > 20:
            out.append(_row("acc_norm_at_rest", "imu", round(float(np.median(np.linalg.norm(a[rest], axis=1))), 3), "m/s^2"))
    if "attitude" in log and "gt_pose" in log:
        ya = log.interp("attitude", "rpy", t, angle=True)[:, 2]
        src = "gt_heading_markers" if "gt_heading_markers" in log else "gt_pose"
        yg = log.interp(src, "yaw", t, angle=True)
        d = np.unwrap(np.angle(np.exp(1j * (ya - yg))))[ok]
        if d.size > 10:
            tt = t[ok]
            cf = np.polyfit((tt - tt[0]) / 60, d, 1)
            out.append(_row("yaw_onboard_minus_gt_drift", "attitude,gt", round(float(cf[0]), 4), "rad/min",
                            "DRIFT" if abs(cf[0]) > 0.01 else "",
                            f"offset {np.angle(np.exp(1j*cf[1])):.2f} rad; resid std {np.std(d - np.polyval(cf, (tt-tt[0])/60)):.3f} rad"))
    return out


def ground_truth(log):
    out = [_row("dvl", "-", "absent" if not log.meta.get("has_dvl") else "present", "",
                "NO_DVL" if not log.meta.get("has_dvl") else "")]
    gv = log["gt_vel"]
    out.append(_row("velocity_ground_truth", "gt_vel", "mocap " + ",".join(gv.data.keys()), "", "",
                    "external mocap only; no onboard velocity sensor"))
    out.append(_row("gt_coverage", "gt_vel", round(float(1 - gap_mask(gv.t, np.arange(*log.t_span, 0.02), 0.1).mean()), 4),
                    "1", "", "fraction of log time with mocap (no gap > 0.1 s)"))
    if "gt_heading_markers" in log:
        h = log["gt_heading_markers"].t
        d = np.diff(h)
        out.append(_row("heading_marker_longest_gap", "gt_heading_markers", round(float(d.max()), 3), "s",
                        "GAP" if d.max() > 0.5 else "", f"marker-loss gaps > 0.1 s: {(d > 0.1).sum()}"))
    if "tether" in log:
        fr = log["tether"]["f_r"]
        out.append(_row("tether_force_p50_p99", "tether", f"{np.percentile(fr, 50):.2f}/{np.percentile(fr, 99):.2f}", "N",
                        "TETHER", "pulley resultant at surface; unmodelled external force on the vehicle"))
    elif log.meta.get("tether_attached"):
        out.append(_row("tether", "-", "attached, not measured", "", "TETHER_UNMEASURED"))
    return out


def excitation(log, dt=0.02):
    t = np.arange(*log.t_span, dt)
    ok = ~gap_mask(log["gt_vel"].t, t, 0.1)
    u, v, r = body_rates_gt(log, t)
    u, v, r = u[ok], v[ok], r[ok]
    return [_row("surge_speed_p5_p95", "gt", f"{np.percentile(u, 5):.3f}/{np.percentile(u, 95):.3f}", "m/s"),
            _row("sway_speed_std", "gt", round(float(v.std()), 3), "m/s"),
            _row("yaw_rate_p5_p95", "gt", f"{np.percentile(r, 5):.3f}/{np.percentile(r, 95):.3f}", "rad/s"),
            _row("duration", "-", round(float(log.t_span[1] - log.t_span[0]), 1), "s")]


def report(log, tmap):
    rows = []
    for fn in (timing, clock_offset, command_coding, lambda l: voltage(l, tmap), lambda l: latency(l, tmap), closed_loop,
               bias_drift, ground_truth, excitation):
        try:
            rows += fn(log)
        except Exception as e:   # a failing check is itself a finding; keep going
            rows.append(_row("error", getattr(fn, "__name__", "check"), repr(e)[:120], "", "ERROR"))
    for r in rows:
        r["dataset"], r["run"] = log.meta["dataset"], log.meta["run"]
    return rows
