"""Segment-level data qualification for any VehicleLog (C3, RQ3; theory.md §3 "closed loop", "thrust from
command", §5 nuisances). Works for autonomous runs, manual driving and existing logs; needs no mode log.

Log-level estimates (applied as corrections by ``corrected_log``):
  time offset   model-free onboard-vs-ground-truth offset (gyro z vs gt yaw rate; negative allowed) and the residual
                command->response delay (equation-error lag scan, negative allowed);
  gyro bias     mean and drift of gyro z minus ground-truth yaw rate;
  voltage       sag/drain regression; thrust is evaluated at the logged voltage (compensation), else flagged;
  thrust        "command only" -> estimation must use the scale-free parameterisation (hydroid_research.est.reparam).
Segment-level checks (each gives a reason; weight in [0, 1]; ``usable`` = weight > w_min and no hard reason):
  gt_coverage   fraction of the segment with ground truth (no gap > 0.1 s)                   soft (x weight), hard < 0.5
  closed_loop   mode flags if logged, else: command not a static mixer of pilot inputs AND the mixer residual is
                explained by vehicle state (Forssell & Ljung: direct LS biased under feedback)  hard
  untestable    no pilot/reference stream: feedback cannot be tested                          info
  deadband      share of thruster samples with 0 < |PWM-1500| < db (thrust ~0 but uncertain)    soft (x (1 - share))
  nan_as_stop   NaN commands decoded as motor stopped (PX4); all-NaN rows = disarmed           info
  idle          no command activity                                                           hard
  tether_force  measured tether force p99 above threshold                                     hard
  inconsistent  surge acceleration does not respond positively to estimated thrust although thrust is excited
                (unmeasured tether / contact / wrong sign)                                    hard
  voltage_comp  segment thrust scale at logged voltage differs > 3 % from the log median       info
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..data.quality import gap_mask, lag_scan, sg_filter
from ..data.schema import Stream, VehicleLog
from ..data.t200 import body_wrench, normalized_to_pwm

HARD = {"closed_loop", "idle", "tether_force", "inconsistent", "gt_missing"}
ONBOARD = ("cmd", "pilot", "mode", "battery", "imu", "attitude", "depth")


@dataclass
class QualConfig:
    seg_s: float = 10.0
    dt: float = 0.02
    max_gt_gap: float = 0.1
    deadband_us: float = 28.0
    r2_pilot_open: float = 0.99
    r2_state_fb: float = 0.3
    tether_force_n: float = 10.0
    offset_flag_s: float = 0.05
    bias_flag: float = 0.01
    w_min: float = 0.2
    max_lag_s: float = 1.0
    gain_collapse: float = 0.4
    ref_block_s: float = 2.0
    neg_lag_flag_s: float = 0.1     # below SG/sample resolution of a 10-20 Hz command log


@dataclass
class QualReport:
    segments: list
    summary: dict
    cfg: QualConfig = field(default_factory=QualConfig)

    def sample_weights(self, t):
        w = np.zeros(len(t))
        for s in self.segments:
            m = (t >= s["t0"]) & (t < s["t1"])
            w[m] = s["weight"] if s["usable"] else 0.0
        return w


# ----------------------------------------------------------------------------- helpers
def decode_cmd(log):
    """Command as PWM (us) with NaN decoded as stopped (1500 us)."""
    u = log["cmd"]["u"]
    if log.meta["cmd_kind"] == "pwm_us":
        return np.where(np.isnan(u), 1500.0, u)
    return normalized_to_pwm(u)


def _with_cmd(log, pwm):
    S = dict(log.streams)
    S["cmd"] = Stream(log["cmd"].t, {**log["cmd"].data, "u": pwm}, log["cmd"].units)
    return VehicleLog({**log.meta, "cmd_kind": "pwm_us"}, S)


def _has_gt(log):
    return "gt_vel" in log


def _yaw_rate_gt(log, t):
    g = log["gt_vel"]
    if "ang_body" in g.data:
        return log.interp("gt_vel", "ang_body", t)[:, 2]
    src = "gt_heading_markers" if "gt_heading_markers" in log else "gt_pose"
    if src not in log:
        return None
    yaw = log.interp(src, "yaw", t, angle=True)
    return sg_filter(yaw, 11, 2, 1, t[1] - t[0])


def _gt_ok(log, t, cfg):
    if not _has_gt(log):
        return np.zeros(len(t), bool)
    ok = ~gap_mask(log["gt_vel"].t, t, cfg.max_gt_gap)
    if "gt_heading_markers" in log and "ang_body" not in log["gt_vel"].data:
        ok &= ~gap_mask(log["gt_heading_markers"].t, t, cfg.max_gt_gap)
    return ok


def _xcorr_offset(a, b, ok, dt, max_lag):
    """Lag L (s) maximising corr(a(t), b(t - L)); positive = a lags b."""
    a, b = a * ok, b * ok
    best = (-2.0, 0.0)
    K = int(max_lag / dt)
    for k in range(-K, K + 1):
        x, y = (a[k:], b[: len(b) - k]) if k >= 0 else (a[: len(a) + k], b[-k:])
        if x.std() < 1e-9 or y.std() < 1e-9:
            continue
        c = np.corrcoef(x, y)[0, 1]
        if c > best[0]:
            best = (c, k * dt)
    return best[1], best[0]


def _shift(log, names, dt_shift):
    S = {}
    for n, s in log.streams.items():
        S[n] = Stream(s.t - dt_shift, dict(s.data), s.units) if n in names else s
    return VehicleLog(dict(log.meta), S)


# ----------------------------------------------------------------------------- log-level estimates
def _log_level(log, tmap, cfg, t, gtok):
    summ, flags = {}, []
    # thrust source and voltage
    summ["thrust_source"] = "command_only"
    flags.append("THRUST_FROM_CMD")
    if "battery" in log:
        b = log["battery"]
        v = b["voltage"]
        okv = v > 5
        v, tb = v[okv], b.t[okv]
        logp = _with_cmd(log, decode_cmd(log))
        F = np.abs(body_wrench(logp, tmap, tb, volt_override=16.0)[:, :3]).sum(1)
        A = np.column_stack([np.ones_like(tb), (tb - tb[0]) / 60.0, F / 100.0])
        c, *_ = np.linalg.lstsq(A, v, rcond=None)
        ratio = float(tmap.thrust_n(1900.0, v.min()) / tmap.thrust_n(1900.0, v.max()))
        summ.update(voltage_drain_V_per_min=float(c[1]), voltage_sag_V_per_100N=float(c[2]),
                    max_thrust_ratio_vmin_vmax=ratio, voltage_compensated=True)
        if ratio < 0.95 or c[2] < -0.3:
            flags.append("V_DEP_COMPENSATED")
    else:
        summ["voltage_compensated"] = False
        flags.append("VOLTAGE_UNLOGGED")
    u = log["cmd"]["u"]
    summ["cmd_nan_frac"] = float(np.isnan(u).mean())
    summ["cmd_disarmed_frac"] = float(np.isnan(u).all(1).mean())
    if summ["cmd_nan_frac"] > 0:
        flags.append("NAN_AS_STOP")
    # time offset: onboard clock vs ground truth (model-free) -----------------------------------------
    summ["offset_onboard_vs_gt_s"] = None
    if "imu" in log and _has_gt(log):
        r = _yaw_rate_gt(log, t)
        if r is not None:
            g = log.interp("imu", "gyro", t)[:, 2]
            off, corr = _xcorr_offset(g, sg_filter(r, 11, 2, 0, cfg.dt), gtok, cfg.dt, cfg.max_lag_s)
            summ["offset_onboard_vs_gt_s"] = float(off)
            summ["offset_corr"] = float(corr)
            if abs(off) > cfg.offset_flag_s and corr > 0.5:
                flags.append("TIME_OFFSET")
    # gyro bias / drift (after offset correction) --------------------------------------------------------
    summ["gyro_bias"] = None
    if "imu" in log and _has_gt(log):
        off = summ["offset_onboard_vs_gt_s"] or 0.0
        r = _yaw_rate_gt(log, t)
        if r is not None:
            g = log.interp("imu", "gyro", t + off)[:, 2]
            e = (g - sg_filter(r, 11, 2, 0, cfg.dt))[gtok]
            if e.size > 50:
                tt = t[gtok]
                cf = np.polyfit((tt - tt[0]) / 60.0, e, 1)
                summ["gyro_bias"] = float(np.median(e))
                summ["gyro_bias_drift_per_min"] = float(cf[0])
                if abs(summ["gyro_bias"]) > cfg.bias_flag:
                    flags.append("GYRO_BIAS")
    summ["flags"] = flags
    return summ


def _cmd_lag(log, tmap, cfg, t, gtok, weights):
    """Residual command->response delay (after offset correction) by the equation-error lag scan, on usable data.
    Response: ground truth if present, else IMU yaw rate (onboard only; surge then untested)."""
    logp = _with_cmd(log, decode_cmd(log))
    tau = body_wrench(logp, tmap, t)
    w = (weights > 0).astype(float)
    lags = np.arange(-cfg.max_lag_s, cfg.max_lag_s + 1e-9, cfg.dt)
    out = {}
    if _has_gt(log):
        u = log.interp("gt_vel", "lin_body", t)[:, 0]
        r = _yaw_rate_gt(log, t)
        sigs = [("surge", tau[:, 0], u)] + ([("yaw", tau[:, 5], r)] if r is not None else [])
    elif "imu" in log:
        sigs = [("yaw", tau[:, 5], log.interp("imu", "gyro", t)[:, 2])]
    else:
        return out
    for name, f, vel in sigs:
        vs = sg_filter(vel, 25, 2, 0, cfg.dt)
        a = sg_filter(vel, 25, 2, 1, cfg.dt)
        if w.sum() < 200:
            continue
        L, r2, _ = lag_scan(f * w, a * w, vs * w, cfg.dt, lags)
        k = int(np.argmax(r2))
        out[f"lag_{name}_s"] = float(L[k])
        out[f"lag_{name}_r2"] = float(r2[k])
    return out


# ----------------------------------------------------------------------------- segment checks
def _segments(log, tmap, cfg, t, gtok, summ, raw_u=None):
    t0, t1 = t[0], t[-1]
    edges = np.arange(t0, t1 - 0.5 * cfg.seg_s + 1e-9, cfg.seg_s)
    pwm_all = decode_cmd(log)
    c = log["cmd"]
    tc = c.t
    dev = np.abs(pwm_all - 1500.0)
    ru = c["u"] if raw_u is None else raw_u
    nanrow = np.isnan(ru).all(1)
    nanany = np.isnan(ru).any(1)
    logp = _with_cmd(log, pwm_all)
    tau = body_wrench(logp, tmap, t)
    F_scale = float(np.abs(tau[:, 0]).max()) or 1.0
    # pilot / state for the feedback test (on command samples)
    U = (pwm_all - 1500.0) / 400.0
    P = log.interp("pilot", "axes", tc, hold=True) if "pilot" in log else None
    feats = []
    if "attitude" in log:
        feats.append(log.interp("attitude", "rpy", tc, angle=True))
    if "imu" in log:
        feats.append(log.interp("imu", "gyro", tc))
    if "depth" in log:
        feats.append(log.interp("depth", "depth", tc)[:, None])
    X = np.column_stack(feats) if feats else np.zeros((len(tc), 0))
    loops = None
    if "mode" in log:
        names = log.meta.get("mode_flags", [])
        loops = [i for i, n in enumerate(names) if n in ("attitude", "altitude", "position", "velocity", "climb_rate")]
    # surge response for the consistency check
    if _has_gt(log):
        u = log.interp("gt_vel", "lin_body", t)[:, 0]
        us, au = sg_filter(u, 25, 2, 0, cfg.dt), sg_filter(u, 25, 2, 1, cfg.dt)
        lag = summ.get("lag_surge_s", 0.0) or 0.0
        Xs = body_wrench(logp, tmap, t - lag)[:, 0]
    vmed = None
    if "battery" in log:
        vmed = float(np.median(log["battery"]["voltage"][log["battery"]["voltage"] > 5]))
    segs = []
    for e0 in edges:
        e1 = e0 + cfg.seg_s
        mg = (t >= e0) & (t < e1)
        mc = (tc >= e0) & (tc < e1)
        reasons, metrics, w = [], {}, 1.0
        # ground truth coverage
        cov = float(gtok[mg].mean()) if mg.any() else 0.0
        metrics["gt_coverage"] = cov
        if _has_gt(log):
            if cov < 0.5:
                reasons.append("gt_missing")
            elif cov < 0.9:
                reasons.append("gt_coverage")
            w *= cov
        # command coding
        if mc.sum() == 0:
            reasons.append("idle")
            segs.append(dict(t0=float(e0), t1=float(e1), usable=False, weight=0.0, reasons=reasons, metrics=metrics))
            continue
        d = dev[mc]
        db = float(((d > 0) & (d < cfg.deadband_us)).mean())
        metrics["deadband_frac"] = db
        if db > 0.3:
            reasons.append("deadband")
        w *= (1.0 - db)
        metrics["nan_rows_frac"] = float(nanany[mc].mean())
        metrics["disarmed_frac"] = float(nanrow[mc].mean())
        if metrics["nan_rows_frac"] > 0:
            reasons.append("nan_as_stop")
        if (d >= cfg.deadband_us).mean() < 0.05 and metrics["disarmed_frac"] < 0.5:
            reasons.append("idle")
        # feedback
        if loops is not None:
            fl = log.interp("mode", "flags", tc[mc], hold=True)
            metrics["mode_loop_frac"] = float((fl[:, loops] > 0.5).any(1).mean())
            if metrics["mode_loop_frac"] > 0.5:
                reasons.append("closed_loop")
        elif P is None:
            reasons.append("untestable")
        else:
            mf = mc & ~nanany                     # stopped/disarmed rows are not commanded: exclude
            Uw = U[mf]
            tot = ((Uw - Uw.mean(0)) ** 2).sum(0) if mf.any() else np.zeros(1)
            act = tot > 1e-6
            if mf.sum() >= 30 and act.any():
                A = np.column_stack([np.ones(mf.sum()), P[mf]])
                cf, *_ = np.linalg.lstsq(A, Uw, rcond=None)
                res = Uw - A @ cf
                rp = float(np.median(1 - (res ** 2).sum(0)[act] / tot[act]))
                # partial R2 of state given piecewise-constant offsets (unknown, slowly varying references):
                # base = block intercepts (cfg.ref_block_s), full = intercepts + state
                blk = np.floor((tc[mf] - e0) / cfg.ref_block_s).astype(int)
                Db = (blk[:, None] == np.unique(blk)[None, :]).astype(float)
                cb, *_ = np.linalg.lstsq(Db, res, rcond=None)
                sse_b = ((res - Db @ cb) ** 2).sum(0)
                Xw = np.column_stack([Db, X[mf] - X[mf].mean(0)])
                cs, *_ = np.linalg.lstsq(Xw, res, rcond=None)
                sse_f = ((res - Xw @ cs) ** 2).sum(0)
                rs = float(np.median(1 - sse_f[act] / np.maximum(sse_b[act], 1e-12)))
                metrics["r2_cmd_pilot"], metrics["r2_resid_state"] = rp, rs
                if rp < cfg.r2_pilot_open and rs > cfg.r2_state_fb:
                    reasons.append("closed_loop")
        # tether
        if "tether" in log:
            tt = log["tether"]
            mt = (tt.t >= e0) & (tt.t < e1)
            if mt.any():
                fr = tt["f_r"] if "f_r" in tt.data else tt["tension"]
                metrics["tether_p99"] = float(np.percentile(fr[mt], 99))
                if metrics["tether_p99"] > cfg.tether_force_n:
                    reasons.append("tether_force")
        # force-response consistency (surge)
        if _has_gt(log) and (mg & gtok).sum() > 100:
            m = mg & gtok
            f = Xs[m]
            if f.std() > 0.05 * F_scale:
                A = np.column_stack([f, us[m], us[m] * np.abs(us[m]), np.ones(m.sum())])
                cf, *_ = np.linalg.lstsq(A, au[m], rcond=None)
                metrics["force_gain"] = float(cf[0])
        # voltage compensation
        if vmed is not None:
            vb = log["battery"]
            mv = (vb.t >= e0) & (vb.t < e1) & (vb["voltage"] > 5)
            if mv.any():
                sc = float(tmap.thrust_n(1900.0, vb["voltage"][mv].mean()) / tmap.thrust_n(1900.0, vmed))
                metrics["thrust_scale_V"] = sc
                if abs(sc - 1) > 0.03:
                    reasons.append("voltage_comp")
        usable = (w > cfg.w_min) and not (HARD & set(reasons))
        segs.append(dict(t0=float(e0), t1=float(e1), usable=bool(usable), weight=float(w if usable else 0.0),
                         reasons=reasons, metrics=metrics))
    # force-response consistency: the surge acceleration gain to estimated thrust must be positive and not far below
    # the log's typical value (a pinned / tethered / contacting vehicle shows a collapsed gain)
    gains = [s["metrics"]["force_gain"] for s in segs if "force_gain" in s["metrics"]]
    gmed = float(np.median(gains)) if gains else 0.0
    for s in segs:
        g = s["metrics"].get("force_gain")
        if g is not None and (g <= 0 or (gmed > 0 and g < cfg.gain_collapse * gmed)):
            s["reasons"].append("inconsistent")
            s["usable"], s["weight"] = False, 0.0
    return segs


# ----------------------------------------------------------------------------- entry points
def qualify(log, tmap, cfg=None) -> QualReport:
    cfg = cfg or QualConfig()
    t0, t1 = log.t_span
    t = np.arange(t0 + 0.5, t1 - 0.5, cfg.dt)
    gtok = _gt_ok(log, t, cfg)
    summ = _log_level(log, tmap, cfg, t, gtok)
    # segment pass on the offset-corrected log, then the command lag on usable segments, then a final pass
    work = corrected_log(log, summ)
    raw = log["cmd"]["u"]
    segs = _segments(work, tmap, cfg, t, gtok, summ, raw)
    wts = QualReport(segs, summ, cfg).sample_weights(t)
    summ.update(_cmd_lag(work, tmap, cfg, t, gtok, wts))
    segs = _segments(work, tmap, cfg, t, gtok, summ, raw)
    n = len(segs)
    reasons = {}
    for s in segs:
        for r in s["reasons"]:
            reasons[r] = reasons.get(r, 0) + 1
    summ.update(n_segments=n, usable_frac=float(np.mean([s["usable"] for s in segs])) if n else 0.0,
                weighted_usable_s=float(sum(s["weight"] * (s["t1"] - s["t0"]) for s in segs)),
                reason_counts=reasons,
                closed_loop_frac=reasons.get("closed_loop", 0) / max(n, 1),
                recommendation=("scale-free parameterisation (ratios to thrust gain) unless a scale anchor is "
                                "supplied" if summ["thrust_source"] == "command_only" else "absolute"))
    for k in ("lag_surge_s", "lag_yaw_s"):
        if k in summ and summ[k] < -cfg.neg_lag_flag_s:
            summ["flags"].append("NEGATIVE_CMD_LAG")
            break
    return QualReport(segs, summ, cfg)


def corrected_log(log, summ):
    """Apply log-level corrections: shift onboard streams by the estimated offset (onboard stamped late by `off`
    -> subtract), decode NaN commands as stopped, subtract gyro bias when estimated."""
    off = summ.get("offset_onboard_vs_gt_s") or 0.0
    out = _shift(log, ONBOARD, off) if off else VehicleLog(dict(log.meta), dict(log.streams))
    out = _with_cmd(out, decode_cmd(out))
    b = summ.get("gyro_bias")
    if b and "imu" in out:
        s = out["imu"]
        g = s["gyro"].copy()
        g[:, 2] -= b
        out.streams["imu"] = Stream(s.t, {**s.data, "gyro": g}, s.units)
    return out
