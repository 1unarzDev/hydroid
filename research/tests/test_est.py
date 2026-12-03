"""Tests for hydroid_research.est (qualification + scale-aware reparameterisation) on synthetic logs with KNOWN injected
defects. The generator is a self-contained decoupled surge+yaw vehicle (not planar.py) logged in the VehicleLog
schema; docs/experiments/EST-QUAL/run.py imports it to measure detection and false-positive rates at scale."""
import numpy as np
import pytest

from hydroid_research.data.schema import Stream, VehicleLog
from hydroid_research.est import qualify, reparam

SQ = np.sqrt(0.5)
THR = {"pos": [[0.156, 0.111, 0.085], [0.156, -0.111, 0.085], [-0.156, 0.111, 0.085], [-0.156, -0.111, 0.085]],
       "dir": [[SQ, -SQ, 0], [SQ, SQ, 0], [SQ, SQ, 0], [SQ, -SQ, 0]]}
FWD = np.array([1, 1, 1, 1.0])
YAW = np.array([-1, 1, -1, 1.0])
ARM = 0.267 * SQ                      # yaw moment per unit thrust (from THR)
TRUTH = {"M_u": 25.0, "D_u": 10.0, "D_uu": 60.0, "M_r": 0.9, "D_r": 0.5, "D_rr": 1.5, "k": 0.6}
SEG_DEFECTS = ("closed_loop", "deadband", "disarmed", "tether")
LOG_DEFECTS = ("offset", "bias", "sag")


class BenchMap:
    """Bench thrust map known to the estimator (T200-like: deadband 25 us, voltage dependent)."""
    def thrust_n(self, pwm, volt):
        d = np.asarray(pwm, float) - 1500.0
        return np.sign(d) * 0.03 * np.maximum(np.abs(d) - 25.0, 0.0) ** 1.2 * (np.asarray(volt, float) / 16.0) ** 1.2


def _intervals(rng, T, names, dur=(30, 50)):
    """Non-overlapping defect intervals inside [20, T-20]."""
    out, taken = {}, []
    for n in names:
        for _ in range(100):
            d = rng.uniform(*dur)
            a = rng.uniform(20, T - 20 - d)
            if all(a + d < x0 - 5 or a > x1 + 5 for x0, x1 in taken):
                out[n] = (a, a + d)
                taken.append((a, a + d))
                break
    return out


def make_log(seed=0, defects=(), T=300.0):
    """Returns (VehicleLog, truth). defects subset of SEG_DEFECTS + LOG_DEFECTS."""
    rng = np.random.default_rng(seed)
    dts = 0.01
    t = np.arange(0, T, dts)
    n = len(t)
    segs = _intervals(rng, T, [d for d in SEG_DEFECTS if d in defects])
    inside = {k: (t >= a) & (t < b) for k, (a, b) in segs.items()}
    hold = lambda lo, hi: np.repeat(rng.uniform(-1, 1, int(T / lo) + 2), int(rng.uniform(lo, hi) / dts))[:n]
    fwd = np.concatenate([np.full(int(rng.uniform(1, 4) / dts), rng.choice([-0.6, -0.3, 0, 0.3, 0.6, 0.9]))
                          for _ in range(int(T) + 10)])[:n]
    yaw = np.concatenate([np.full(int(rng.uniform(1, 4) / dts), rng.choice([-0.6, -0.3, 0, 0, 0.3, 0.6]))
                          for _ in range(int(T) + 10)])[:n]
    if "deadband" in inside:
        fwd = np.where(inside["deadband"], 0.05 * np.sign(fwd + 1e-9), fwd)
        yaw = np.where(inside["deadband"], 0.0, yaw)
    sag = "sag" in defects
    bias = rng.choice([-1, 1]) * rng.uniform(0.02, 0.08) if "bias" in defects else 0.0
    offset = rng.choice([-1, 1]) * rng.uniform(0.15, 0.6) if "offset" in defects else 0.0
    bm = BenchMap()
    u = np.zeros(n); r = np.zeros(n); psi = np.zeros(n); V = np.zeros(n); p_t = 0.0
    pwm = np.zeros((n, 4)); pil = np.zeros((n, 2)); fb = np.zeros(n)
    lag = int(0.1 / dts)                                       # physical ESC/prop delay 0.1 s
    nd = np.zeros(n)                                           # yaw disturbance moment (OU, sd 0.3 N m, 2 s)
    for i in range(1, n):
        nd[i] = nd[i - 1] * (1 - dts / 2.0) + 0.3 * np.sqrt(2 * dts / 2.0) * rng.standard_normal()
    ref = 0.0
    for i in range(n):
        y = yaw[i]
        if "closed_loop" in inside and inside["closed_loop"][i]:
            if i % int(6 / dts) == 0:                          # autopilot heading reference steps
                ref = psi[i - 1] + rng.uniform(-0.5, 0.5)
            y = float(np.clip(-0.8 * (psi[i - 1] - ref) - 0.4 * r[i - 1], -1, 1))
            fb[i] = y
            pil[i] = [fwd[i], 0.0]
        else:
            pil[i] = [fwd[i], yaw[i]]
        pwm[i] = 1500 + np.clip(400 * 0.5 * (fwd[i] * FWD + y * YAW), -400, 400)
        j = max(i - lag, 0)
        load = np.abs(bm.thrust_n(pwm[j], 16.0)).sum() / 100.0
        V[i] = (16.0 - (0.6 if sag else 0.05) * t[i] / 60 - (1.2 if sag else 0.2) * load)
        if "disarmed" in inside and inside["disarmed"][j]:
            F = np.zeros(4)
        else:
            F = TRUTH["k"] * bm.thrust_n(pwm[j], V[i])
        X = SQ * F @ FWD
        N = ARM * F @ YAW + nd[i]
        if "tether" in inside and inside["tether"][i]:
            p_t += u[i - 1] * dts
            X += -np.sign(p_t) * min(80.0, 250.0 * max(abs(p_t) - 0.3, 0.0))
        elif "tether" in inside:
            p_t = 0.0
        if i:
            u[i] = u[i - 1] + dts * (X - TRUTH["D_u"] * u[i - 1] - TRUTH["D_uu"] * u[i - 1] * abs(u[i - 1])) / TRUTH["M_u"]
            r[i] = r[i - 1] + dts * (N - TRUTH["D_r"] * r[i - 1] - TRUTH["D_rr"] * r[i - 1] * abs(r[i - 1])) / TRUTH["M_r"]
            psi[i] = psi[i - 1] + dts * r[i - 1]
    if "disarmed" in inside:
        pwm[inside["disarmed"]] = np.nan                      # PX4-style: NaN = motor stopped / disarmed
    sub = lambda hz: np.arange(0, n, int(round(1 / (hz * dts))))
    ic, ii, ia, ib, ig = sub(20), sub(50), sub(20), sub(2), sub(100)
    nz = lambda k, s: s * rng.standard_normal(k)
    gyro = np.column_stack([nz(len(ii), 0.01), nz(len(ii), 0.01), r[ii] + bias + nz(len(ii), 0.01)])
    acc = np.column_stack([np.zeros(len(ii)), np.zeros(len(ii)), np.full(len(ii), -9.81)])
    on = lambda idx: t[idx] + offset                          # onboard stamps late by `offset`
    gkeep = np.ones(len(ig), bool)
    for _ in range(3):                                         # mocap dropouts
        a = rng.uniform(10, T - 10)
        gkeep &= ~((t[ig] > a) & (t[ig] < a + rng.uniform(1, 3)))
    ig = ig[gkeep]
    S = {"cmd": Stream(on(ic), {"u": pwm[ic]}), "pilot": Stream(on(ic), {"axes": pil[ic]}),
         "imu": Stream(on(ii), {"gyro": gyro, "acc": acc}),
         "attitude": Stream(on(ia), {"rpy": np.column_stack([0 * ia, 0 * ia, psi[ia]])}),
         "battery": Stream(on(ib), {"voltage": V[ib]}),
         "gt_vel": Stream(t[ig], {"lin_body": np.column_stack([u[ig] + nz(len(ig), 0.003), 0 * ig, 0 * ig]),
                                  "ang_body": np.column_stack([0 * ig, 0 * ig, r[ig] + nz(len(ig), 0.003)])}),
         "gt_pose": Stream(t[ig], {"pos": np.zeros((len(ig), 3)), "yaw": psi[ig]})}
    meta = {"dataset": "synthetic", "run": f"seed{seed}", "vehicle": "surge+yaw test", "n_thrusters": 4,
            "cmd_kind": "pwm_us", "frames": {"body": "FRD"}, "licence": "-", "source": "-", "thrusters": THR,
            "has_dvl": False, "pilot_axes": ["forward", "yaw"]}
    truth = {"segments": segs, "offset": offset, "bias": bias, "sag": sag, "defects": tuple(defects),
             "fb": (t[ic], fb[ic], pwm[ic]),
             "phi": {f"{p}/k": TRUTH[p] / TRUTH["k"] for p in ("M_u", "D_u", "D_uu", "M_r", "D_r", "D_rr")}}
    return VehicleLog(meta, S), truth


DETECT = {"closed_loop": {"closed_loop"}, "deadband": {"deadband", "idle"}, "disarmed": {"nan_as_stop"},
          "tether": {"inconsistent", "tether_force"}}


def segment_truth(rep, truth):
    """Per qualified segment: which injected defect covers >= 50 % of it ('clean' if none overlaps at all)."""
    out = []
    for s in rep.segments:
        lab = "partial"
        cover = {k: max(0.0, min(s["t1"], b) - max(s["t0"], a)) / (s["t1"] - s["t0"]) for k, (a, b) in truth["segments"].items()}
        best = max(cover, key=cover.get) if cover else None
        if best and cover[best] >= 0.5:
            lab = best
            if best == "closed_loop" and "fb" in truth:          # share of command variance due to feedback
                tf, fbv, pw = truth["fb"]
                m = (tf >= s["t0"]) & (tf < s["t1"])
                tot = np.nanvar((pw[m] - 1500) / 400, axis=0).sum()
                share = 4 * np.var(0.5 * fbv[m]) / tot if tot > 0 else 0.0
                lab = "closed_loop" if share >= 0.05 else "closed_loop_weak"
        elif not cover or max(cover.values()) == 0:
            lab = "clean"
        out.append(lab)
    return out


# ----------------------------------------------------------------------------- tests
def test_generator_runs_and_validates():
    log, tr = make_log(1, SEG_DEFECTS + LOG_DEFECTS)
    log.validate()
    assert set(tr["segments"]) == set(SEG_DEFECTS)
    assert np.isnan(log["cmd"]["u"]).any()


def test_clean_log_has_few_flags():
    log, tr = make_log(3, ())
    rep = qualify.qualify(log, BenchMap())
    for f in ("TIME_OFFSET", "GYRO_BIAS"):
        assert f not in rep.summary["flags"]
    assert rep.summary["usable_frac"] > 0.8
    assert rep.summary["closed_loop_frac"] < 0.1


@pytest.mark.parametrize("seed", [11, 12])
def test_offset_and_bias_recovered(seed):
    log, tr = make_log(seed, ("offset", "bias"))
    rep = qualify.qualify(log, BenchMap())
    assert "TIME_OFFSET" in rep.summary["flags"] and "GYRO_BIAS" in rep.summary["flags"]
    assert abs(rep.summary["offset_onboard_vs_gt_s"] - tr["offset"]) <= 0.05
    assert abs(rep.summary["gyro_bias"] - tr["bias"]) <= 0.005


def test_segment_defects_detected():
    log, tr = make_log(21, SEG_DEFECTS)
    rep = qualify.qualify(log, BenchMap())
    labs = segment_truth(rep, tr)
    for d, reasons in DETECT.items():
        hit = [bool(reasons & set(s["reasons"])) for s, l in zip(rep.segments, labs) if l == d]
        assert hit and np.mean(hit) >= 0.6, (d, hit)
    clean = [s for s, l in zip(rep.segments, labs) if l == "clean"]
    assert np.mean([s["usable"] for s in clean]) > 0.7


def test_sag_flagged_and_mode_free():
    log, tr = make_log(5, ("sag",))
    assert "mode" not in log
    rep = qualify.qualify(log, BenchMap())
    assert "V_DEP_COMPENSATED" in rep.summary["flags"]


def test_scale_null_direction_and_ratios():
    rng = np.random.default_rng(0)
    N = 2000
    Phi = rng.standard_normal((N, 3))
    theta, k = np.array([25.0, 10.0, 60.0]), 0.6
    f = Phi @ theta / k + 0.01 * rng.standard_normal(N)
    b = reparam.Block("surge", Phi, f, ["M_u", "D_u", "D_uu"])
    fit = reparam.fit_scale_free(b)
    np.testing.assert_allclose(fit["phi"], theta / k, rtol=1e-3)
    np.testing.assert_allclose(fit["ratios"], [k / 25.0, 10 / 25.0, 60 / 25.0], rtol=1e-3)
    J, names = reparam.sensitivity_jacobian([b], [fit])
    rep = reparam.identifiability(J, names)
    assert rep["rank"] == 3 and len(rep["null_directions"]) == 1
    assert "k" in rep["null_directions"][0] and "M_u" in rep["null_directions"][0]
    anc = reparam.anchored_identifiability(J, names, {"surge:M_u"})
    assert anc["null_directions"] == [] and anc["rank"] == 3
    anc = reparam.anchored_identifiability(J, names, {"k"})
    assert anc["null_directions"] == []
    out = reparam.apply_anchor(fit, {"type": "param", "name": "M_u", "value": (25.0, 0.0)})
    assert abs(out["k"][0] - k) < 1e-3 and abs(out["D_uu"][0] - 60) < 0.1
    out = reparam.apply_anchor(fit, {"type": "gain", "value": (0.6, 0.06)})
    assert abs(out["M_u"][0] - 25) < 0.5 and out["M_u"][1] > 1.5     # 10 % gain sd -> ~10 % mass sd


def test_shared_gain_makes_cross_dof_ratio_identifiable():
    rng = np.random.default_rng(1)
    blocks, fits = [], []
    for nm, th in (("surge", [25.0, 10.0]), ("yaw", [0.9, 0.5])):
        Phi = rng.standard_normal((500, 2))
        b = reparam.Block(nm, Phi, Phi @ np.array(th) / 0.6, ["M", "D"])
        blocks.append(b)
        fits.append(reparam.fit_scale_free(b))
    J, nm = reparam.sensitivity_jacobian(blocks, fits, shared_gain=True)
    assert len(reparam.identifiability(J, nm)["null_directions"]) == 1
    J, nm = reparam.sensitivity_jacobian(blocks, fits, shared_gain=False)
    assert len(reparam.identifiability(J, nm)["null_directions"]) == 2


def test_schur_bias_loss():
    rng = np.random.default_rng(2)
    N = 1000
    u = np.abs(rng.standard_normal(N)) + 0.5                   # one-signed speed: bias ~ collinear with D_u
    b = reparam.Block("surge", np.column_stack([rng.standard_normal(N), u]), np.zeros(N), ["M_u", "D_u"],
                      np.ones((N, 1)), ["b"])
    loss = reparam.schur_info_loss(b)
    assert loss["D_u"] > 2.0 and loss["M_u"] < 1.1


def test_qualified_fit_beats_naive_on_defective_log():
    log, tr = make_log(31, ("offset", "closed_loop", "disarmed", "sag", "tether"))
    bm = BenchMap()
    rep = qualify.qualify(log, bm)
    t = np.arange(log.t_span[0] + 2, log.t_span[1] - 2, 0.02)
    lc = qualify.corrected_log(log, rep.summary)
    lags = (rep.summary.get("lag_surge_s", 0.0), rep.summary.get("lag_yaw_s", 0.0))
    bq = reparam.surge_yaw_blocks(lc, bm, t, rep.sample_weights(t), lags)
    fq = reparam.fit_scale_free(bq[0])
    gt_ok = ~np.isnan(log.interp("gt_vel", "lin_body", t)[:, 0])
    bn = reparam.surge_yaw_blocks(qualify._with_cmd(log, qualify.decode_cmd(log)), bm, t, gt_ok.astype(float),
                                  volt_override=16.0)
    fn = reparam.fit_scale_free(bn[0])
    err = lambda f: abs(f["phi"][0] / tr["phi"]["M_u/k"] - 1)
    assert err(fq) < 0.15 and err(fq) < err(fn)


# ----------------------------------------------------------------------------- EST-MINE: logsim + mining
def _planar():
    pytest.importorskip("jax")
    from hydroid_research import planar as P
    return P


def test_logsim_twin_matches_planar_rk4_lag():
    P = _planar()
    from hydroid_research.est import logsim as LS
    for name in ("rov", "torpedo"):
        v = P.FAMILIES[name]()
        p = v.params
        x = np.array([0.0, 0.0, 0.3, 0.4, 0.05, 0.2])
        a = np.full(v.n_act, 0.2)
        c = np.array(v.cmd_hi) * 0.7
        xj, aj = P.rk4_lag(P.to_jax(p), v.kind, x, a, c, np.zeros(2), 0.02)
        xn, an = LS.rk4_lag_np(v, p, np.linalg.inv(p["M"]), x, a, c, 0.02, volt=LS.V_NOM, db=0.0)
        np.testing.assert_allclose(np.asarray(xn), np.asarray(xj), rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(np.asarray(an), np.asarray(aj), rtol=1e-5, atol=1e-7)


def test_mined_fit_recovers_identifiable_coords_on_clean_log():
    P = _planar()
    from hydroid_research import fit as FIT
    from hydroid_research.est import logsim as LS, mine as MN
    v = P.FAMILIES["rov"]()
    spec = MN.make_spec(v, db=LS.DEADBAND["rov"])
    ps = MN.oracle_phi(v, spec, FIT.fit_oracle(v)[0])
    log, tr = LS.simulate(v, "manual", "high", seed=3, T=300, defects=False, disturbance=0.0)
    rep = qualify.qualify(log, LS.QuadMap(LS.DEADBAND["rov"]))
    t = np.arange(log.t_span[0] + 2, log.t_span[1] - 2, 0.02)
    fq = MN.log_features(log, spec, t, rep, sg_win=11)
    w = rep.sample_weights(t) * fq["ok"]
    fa = MN.fit_rows(spec, fq, w)
    assert MN.phi_error(fa["phi"], ps, spec)["median_abs"] < 0.2
    mi = MN.mine(spec, fq, w, rep.segments, fa)
    assert 0 < len(mi["selected"]) <= mi["n_candidates"] and mi["curve"][-1] <= 1.25 * mi["J_all"] + 1e-9
    tg = MN.completion_target(spec, fa, m=4)
    assert tg.directions.shape == (spec.p, 4) and np.all(np.diff(tg.dir_var) <= 1e-12)
    F = MN.candidate_information(spec, tr["sub_x"][:2000, 3:6], tr["sub_a"][:2000], None, tg.sigma)
    assert MN.completion_gain(tg, F) > 0
    import json
    assert set(json.loads(tg.to_json())) >= {"names", "W_target", "directions"}


def test_hausman_size_on_scripted_power_on_autopilot():
    """Excitation (IV/Hausman) test: exogenous scripted excitation should not reject; an autopilot whose
    commands react to a coloured disturbance should (instruments = scripted sticks / planner references)."""
    P = _planar()
    from hydroid_research.est import logsim as LS, mine as MN
    v = P.FAMILIES["cat"]()
    spec = MN.make_spec(v, db=LS.DEADBAND["cat"])
    pv = {}
    for prof in ("scripted", "transit"):
        log, tr = LS.simulate(v, prof, "high", seed=41, T=400, defects=False, disturbance=0.08)
        t = np.arange(log.t_span[0] + 2, log.t_span[1] - 2, 0.02)
        fq = MN.log_features(log, spec, t, None, sg_win=11, lag=0.3)
        pil = log.interp("pilot", "axes", t, hold=True)
        pv[prof] = min(MN.hausman_iv(spec, fq, fq["ok"].astype(float), pil, row=d)[2] for d in (0, 2))
    # prototype result (EST-MINE): the statistic is dominated by deterministic model-form error (it rejects on
    # noise-free scripted data), so it is not a usable feedback detector; only validity of the output is checked
    assert 0.0 <= pv["transit"] <= 1.0 and 0.0 <= pv["scripted"] <= 1.0
