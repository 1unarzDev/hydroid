"""Tests for hydroid_research.core (ModelCard, adapters) and the pure-Python parts of ros/hydroid_ros (no rclpy needed).

Covers: JSON/YAML round trip (+ tamper/schema checks), dynamics vs planar.body_accel, numpy == JAX, linearization vs
central finite differences (free points, trim points, lagged-actuator model), envelope check (box, hull, voltage,
unidentified DOF), uncertainty-set containment of sampled posterior models, adapters (fit_ls, reparam, mine),
absolute values through anchors, allocation, ROS parameter YAML shape, predict service body, MCAP -> VehicleLog."""
import copy
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from hydroid_research import fit as F
from hydroid_research import planar as P
from hydroid_research.core import Discrepancy, ModelCard, SegmentRecord, Verdict
from hydroid_research.core import adapters as A

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ros_legacy" / "hydroid_ros"))

FAMS = ["rov", "cat", "torpedo"]


def in_class(v):
    v = copy.deepcopy(v)
    th = v.params["Theta"].copy()
    th[~v.mask] = 0.0
    v.params["Theta"] = th
    return v


def noisy_fit_card(fam="rov", n=3000, noise=0.05, seed=0, volt=None):
    """fit.fit_ls on noisy truth samples in a speed box -> card with a real covariance and a data envelope."""
    v = P.FAMILIES[fam]()
    env = {"u": (-0.2, 0.6), "v": (-0.2, 0.2), "r": (-0.5, 0.5)}
    nu, a, ph, nudot = F.truth_samples(v, n, seed, env)
    rng = np.random.default_rng(seed + 1)
    nd = nudot + noise * rng.standard_normal(nudot.shape)
    out = F.fit_ls(v, nu, a, ph, nd)
    card = A.from_fit_ls(v, out, nu, a, nd, volt=volt, segments=[SegmentRecord("synthetic", "s0", 0.0, 60.0, "sim")])
    return v, card, (nu, a, nd)


@pytest.fixture(scope="module")
def rov_fit():
    return noisy_fit_card("rov")


# ----------------------------------------------------------------------------- round trip
@pytest.mark.parametrize("fam", FAMS)
def test_roundtrip_named(fam, tmp_path):
    c = A.from_vehicle(P.FAMILIES[fam](), rel_sd=0.1)
    c.discrepancy = Discrepancy.from_residuals(np.random.default_rng(0).normal(size=(200, 3)) * 0.1)
    c.set_verdict(Verdict("station_keeping", "not_ready", epsilon=0.1, notes="test"))
    for path in (tmp_path / "c.json", tmp_path / "c.yaml"):
        (c.to_json if path.suffix == ".json" else c.to_yaml)(path)
        c2 = ModelCard.load(path)
        assert c2.card_id() == c.card_id()
        assert c2.to_dict() == c.to_dict()
        np.testing.assert_array_equal(c2.C(), c.C())
        assert c2.readiness["station_keeping"].status == "not_ready"


def test_roundtrip_fit_card_and_guards(rov_fit):
    _, c, _ = rov_fit
    s = c.to_yaml()
    c2 = ModelCard.from_yaml(s)
    assert c2.to_dict() == c.to_dict()
    np.testing.assert_array_equal(c2.envelope.hull_A, c.envelope.hull_A)
    d = c.to_dict()
    d["posterior"]["mean"][0] += 1.0                         # tampered content
    with pytest.raises(ValueError, match="card_id"):
        ModelCard.from_dict(d)
    d = c.to_dict()
    d["schema"] = "hydroid_research.modelcard/2"
    with pytest.raises(ValueError, match="unsupported"):
        ModelCard.from_dict(d)
    with pytest.raises(ValueError):
        Verdict("x", "maybe")


# ----------------------------------------------------------------------------- dynamics
@pytest.mark.parametrize("fam", FAMS)
def test_dynamics_match_planar_and_jax(fam):
    import jax
    v = in_class(P.FAMILIES[fam]())
    c = A.from_vehicle(v)
    rng = np.random.default_rng(1)
    f = c.dynamics_np()
    for _ in range(5):
        nu = rng.normal(size=3) * 0.4
        a = rng.uniform(v.cmd_lo, v.cmd_hi)
        with jax.enable_x64(True):
            ref = np.asarray(P.body_accel(P.to_jax(v.params), v.kind, nu, 0.3, a, np.zeros(2)))
            fj = c.dynamics_jax()
            xj = np.asarray(fj(np.r_[0, 0, 0.3, nu], a))
        x = f(np.r_[0, 0, 0.3, nu], a)
        np.testing.assert_allclose(x[3:], ref, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(xj, x, rtol=1e-10, atol=1e-12)
    # batched evaluation
    X = np.c_[np.zeros((4, 3)), rng.normal(size=(4, 3)) * 0.3]
    U = rng.uniform(v.cmd_lo, v.cmd_hi, size=(4, v.n_act))
    np.testing.assert_allclose(f(X, U), np.array([f(x, u) for x, u in zip(X, U)]))
    # absolute values through the anchors reproduce the vehicle's mass matrix
    np.testing.assert_allclose(c.absolute()["M"], v.params["M"], rtol=1e-10, atol=1e-10)


# ----------------------------------------------------------------------------- linearization
def _fd(f, x, u, h=1e-6):
    A = np.column_stack([(f(x + h * e, u) - f(x - h * e, u)) / (2 * h) for e in np.eye(len(x))])
    B = np.column_stack([(f(x, u + h * e) - f(x, u - h * e)) / (2 * h) for e in np.eye(len(u))])
    return A, B


@pytest.mark.parametrize("fam", FAMS)
def test_linearization_vs_fd(fam):
    c = A.from_vehicle(P.FAMILIES[fam]())
    v = c.vehicle
    rng = np.random.default_rng(2)
    f = c.dynamics_np()
    for _ in range(3):
        x = np.r_[rng.normal(size=2), rng.uniform(-3, 3), rng.normal(size=3) * 0.4 + 0.05]
        u = rng.uniform(0.2, 0.9, v.n_act) * rng.choice([-1, 1], v.n_act) * np.abs(v.cmd_hi)
        L = c.linearize(x, u)
        Afd, Bfd = _fd(f, x, u)
        np.testing.assert_allclose(L.A, Afd, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(L.B, Bfd, rtol=1e-6, atol=1e-6)
    # trim points: nu_dot ~ 0 and Jacobians still match FD
    for L in c.linearize_at_trims([[0.3, 0.0, 0.0], [0.2, 0.05, 0.1]] if fam != "torpedo" else [[1.0, 0, 0]]):
        assert L.trim_residual < 1e-6
        np.testing.assert_allclose(L.f0[3:6], 0.0, atol=1e-6)
        Afd, Bfd = _fd(f, L.x0, L.u0)
        np.testing.assert_allclose(L.A, Afd, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(L.B, Bfd, rtol=1e-5, atol=1e-5)
        Ad, Bd = L.discrete(0.05)
        assert Ad.shape == L.A.shape and np.all(np.isfinite(Bd))


def test_linearization_with_actuator_lag():
    c = A.from_vehicle(P.FAMILIES["cat"]())
    n = c.vehicle.n_act
    rng = np.random.default_rng(3)
    x = np.r_[0.0, 0.0, 0.4, 0.3, 0.05, 0.1, rng.uniform(0.2, 0.8, n)]
    u = rng.uniform(-0.8, 0.8, n)
    fa = c.dynamics_np(include_actuator=True)
    L = c.linearize(x, u, include_actuator=True)
    Afd, Bfd = _fd(fa, x, u)
    np.testing.assert_allclose(L.A, Afd, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(L.B[6:], np.diag(1 / c.vehicle.lag), rtol=1e-9)


# ----------------------------------------------------------------------------- envelope
def test_envelope_check(rov_fit):
    v, c, (nu, a, _) = rov_fit
    r = c.envelope_check(nu[:50], a[:50])
    assert np.all(r["inside"])
    x_in = np.r_[0, 0, 0, 0.2, 0.0, 0.1]
    assert c.envelope_check(x_in, np.zeros(4))["inside"]
    r = c.envelope_check(np.r_[0, 0, 0, 1.0, 0.0, 0.0], np.zeros(4))   # surge beyond the logged speed (D0026)
    assert not r["inside"] and any(f.startswith("u=") for f in r["flags"])
    r = c.envelope_check(np.r_[0.0, 0.0, 0.0], np.r_[0, 0, 0, 1.5])     # input beyond what was applied
    assert not r["inside"] and any(f.startswith("t3=") for f in r["flags"])
    # inside the box but outside the convex hull: data fill the simplex u + v <= 1, query the empty corner
    g = np.random.default_rng(0).uniform(0, 1, (2000, 3))
    Z = g[g[:, 0] + g[:, 1] <= 1]
    c2 = c.copy()
    c2.envelope = type(c.envelope).from_samples(["u", "v", "r"], Z, volt=[14.0, 16.0])
    assert c2.envelope.hull_A is not None
    r = c2.envelope_check(np.r_[0.9, 0.9, 0.5], np.zeros(4), volt=15.0)
    assert not r["inside"] and any("hull" in f for f in r["flags"]) and not any(f.startswith("u=") for f in r["flags"])
    assert c2.envelope_check(np.r_[0.3, 0.3, 0.5], np.zeros(4), volt=15.0)["inside"]
    r = c2.envelope_check(np.r_[0.3, 0.3, 0.5], np.zeros(4), volt=12.0)        # voltage extrapolation (D0026)
    assert not r["inside"] and any("voltage" in f for f in r["flags"])
    assert "t0" in r["unconstrained"]
    # predict flags extrapolation along a rollout that accelerates out of the envelope
    pr = c.predict(np.r_[0, 0, 0, 0.1, 0, 0], np.tile([0.9, 0.9, -0.9, -0.9], (200, 1)), 0.05)
    assert pr["in_envelope"][0] and not pr["in_envelope"][-1]


# ----------------------------------------------------------------------------- uncertainty set
def test_uncertainty_set_contains_posterior_models(rov_fit):
    _, c, _ = rov_fit
    level = 0.95
    us_i = c.uncertainty_set(level, method="interval")
    us_s = c.uncertainty_set(level, method="sampled", n_samples=3000)
    assert np.all(us_s.w_param <= us_i.w_param * (1 + 1e-9))
    rng = np.random.default_rng(5)
    S = rng.multivariate_normal(c.posterior.mean, c.posterior.cov, 4000)
    inside = us_i.contains(S)
    assert abs(inside.mean() - level) < 0.03                 # chi^2 radius gives the stated coverage
    # envelope points: box corners + data-supported random points
    e = c.envelope
    Zb = rng.uniform(e.lo, e.hi, size=(3000, len(e.names)))
    Zb = Zb[e.check(Zb)["inside"]]
    nu, a = Zb[:, :3], Zb[:, 3:]
    Psi = c.features_np(nu, a)
    C0 = c.C()
    worst = np.zeros(3)
    for phi in S[inside][:400]:
        w = Psi @ (c.C(phi) - C0).T
        worst = np.maximum(worst, np.abs(w).max(0))
    assert np.all(worst <= us_i.w_param + 1e-12), (worst, us_i.w_param)
    assert np.all(worst <= us_s.w_param + 1e-12), (worst, us_s.w_param)
    # model-form slot adds on top
    c2 = c.copy()
    c2.discrepancy = Discrepancy(method="test", bound=np.array([0.1, 0.2, 0.3]))
    np.testing.assert_allclose(c2.uncertainty_set(level).w_total, us_i.w_param + [0.1, 0.2, 0.3])


# ----------------------------------------------------------------------------- adapters
def test_from_fit_ls_oracle_recovers_in_class_truth():
    v = in_class(P.FAMILIES["rov"]())
    nu, a, ph, nudot = F.truth_samples(v, 2000, 0)
    c = A.from_fit_ls(v, F.fit_ls(v, nu, a, ph, nudot), nu, a, nudot)
    ref = A.from_vehicle(v)
    np.testing.assert_allclose(c.posterior.mean, ref.posterior.mean, rtol=1e-6, atol=1e-8)
    cr = A.from_fit_ls(v, F.fit_ls(v, nu, a, ph, nudot), nu, a, nudot, refit=True)
    np.testing.assert_allclose(cr.posterior.mean, ref.posterior.mean, rtol=1e-6, atol=1e-8)
    assert c.posterior.cov.shape == (c.p, c.p)


def test_from_reparam_ratios_and_anchor():
    from hydroid_research.est import reparam as R
    rng = np.random.default_rng(0)
    T = {"M_u": 25.0, "D_u": 10.0, "D_uu": 60.0, "b": 0.5, "k": 0.6, "M_r": 0.9, "D_r": 0.5, "D_rr": 1.5}
    n, dt = 4000, 0.02
    t = np.arange(n) * dt
    u = 0.3 * np.sin(0.4 * t) + 0.1 * np.sin(1.3 * t)
    r = 0.4 * np.sin(0.7 * t + 1) + 0.2 * np.sin(2.1 * t)
    du, dr = np.gradient(u, dt), np.gradient(r, dt)
    fX = (T["M_u"] * du + T["D_u"] * u + T["D_uu"] * u * np.abs(u) + T["b"]) / T["k"] + 0.05 * rng.normal(size=n)
    fN = (T["M_r"] * dr + T["D_r"] * r + T["D_rr"] * r * np.abs(r)) / T["k"] + 0.002 * rng.normal(size=n)
    one = np.ones((n, 1))
    bx = R.Block("surge", np.c_[du, u, u * np.abs(u)], fX, ["M_u", "D_u", "D_uu"], one, ["b_X"])
    by = R.Block("yaw", np.c_[dr, r, r * np.abs(r)], fN, ["M_r", "D_r", "D_rr"], one, ["b_N"])
    fits = [R.fit_scale_free(bx), R.fit_scale_free(by)]
    c = A.from_reparam(fits, [bx, by], anchors=[{"type": "gain", "value": (0.6, 0.01)}],
                       volt=np.linspace(15.0, 16.0, n), vehicle_name="synthetic")
    C = c.C()
    fe = c.features
    assert c.structure.identified_dofs == ["u", "r"]
    np.testing.assert_allclose(C[0, fe.index("fX")], T["k"] / T["M_u"], rtol=0.02)
    np.testing.assert_allclose(C[0, fe.index("u|u|")], -T["D_uu"] / T["M_u"], rtol=0.05)
    np.testing.assert_allclose(C[2, fe.index("r|r|")], -T["D_rr"] / T["M_r"], rtol=0.05)
    np.testing.assert_allclose(C[0, fe.index("1")], -T["b"] / T["M_u"], rtol=0.1)
    ab = c.absolute()
    np.testing.assert_allclose([ab["M"][0, 0], ab["M"][2, 2]], [T["M_u"], T["M_r"]], rtol=0.03)
    # delta-method covariance vs ratio covariance of fit_scale_free (k/M entry)
    i = c.posterior.names.index("u:fX")
    np.testing.assert_allclose(c.posterior.cov[i, i], fits[0]["ratio_cov"][0, 0], rtol=1e-9)
    # envelope: speed and voltage from the blocks; sway (not identified) is flagged when nonzero
    assert c.envelope_check(np.r_[0.0, 0.0, 0.0], np.zeros(3), volt=15.5)["inside"]
    r_ = c.envelope_check(np.r_[0.8, 0.0, 0.0], np.zeros(3), volt=15.5)
    assert not r_["inside"]
    r_ = c.envelope_check(np.r_[0.1, 0.2, 0.0], np.zeros(3), volt=15.5)
    assert not r_["inside"] and any("not identified" in f for f in r_["flags"])
    r_ = c.envelope_check(np.r_[0.1, 0.0, 0.0], np.zeros(3), volt=12.0)
    assert not r_["inside"]
    assert ModelCard.from_json(c.to_json()).card_id() == c.card_id()


@pytest.mark.parametrize("fam", ["rov", "torpedo"])
def test_from_mine_features_match(fam):
    from hydroid_research.est import mine as Mi
    v = P.FAMILIES[fam]()
    spec = Mi.make_spec(v)
    phi = Mi.oracle_phi(v, spec, v.params)
    c = A.from_mine(spec, dict(phi=phi, cov=np.eye(len(phi)) * 1e-4, sigma=np.ones(3) * 0.01, n=100), v=v)
    rng = np.random.default_rng(0)
    nu = rng.normal(size=(50, 3)) * 0.3
    a = rng.uniform(v.cmd_lo, v.cmd_hi, size=(50, v.n_act))
    volt = rng.uniform(14, 16.5, 50)
    Pm = Mi.psi_full(spec, nu, a, volt, bench=True)
    pred_mine = np.column_stack([Pm[:, spec.rows[d]] @ phi[sum(len(r) for r in spec.rows[:d]):][:len(spec.rows[d])]
                                 for d in range(3)])
    pc = c.features_np(nu, a, volt) @ c.C().T
    np.testing.assert_allclose(pc, pred_mine, rtol=1e-10, atol=1e-12)


def test_allocation_and_absolute_rov():
    v = P.FAMILIES["rov"]()
    c = A.from_vehicle(v)
    al = c.allocation()
    B, kf, kr, M = v.params["B"], v.params["kf"], v.params["kr"], v.params["M"]
    np.testing.assert_allclose(al["B_force_fwd"], B * kf, rtol=1e-10)
    np.testing.assert_allclose(al["B_force_rev"], B * kr, rtol=1e-10)
    np.testing.assert_allclose(al["B_accel_fwd"], np.linalg.solve(M, B * kf), rtol=1e-10)
    # no scale anchor -> no absolute values, but the scale-free allocation stays
    c.anchors = [an for an in c.anchors if an.role != "scale"]
    assert c.absolute(strict=False) is None and "B_force_fwd" not in c.allocation()
    # asymmetric (failed) thruster -> per-thruster structure
    w = copy.deepcopy(v)
    w.params["kf"] = w.params["kf"] * np.array([1, 1, 0.5, 1])
    cw = A.from_vehicle(w)
    assert cw.structure.actuator_model == "thr_per"
    np.testing.assert_allclose(cw.allocation()["B_force_fwd"], B * w.params["kf"], rtol=1e-10)
    np.testing.assert_allclose(cw.absolute()["M"], M, rtol=1e-10, atol=1e-12)


# ----------------------------------------------------------------------------- ROS (pure parts)
def _leaves(d, pre=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from _leaves(v, f"{pre}{k}.")
        else:
            yield f"{pre}{k}", v


def test_ros_param_yaml(rov_fit, tmp_path):
    _, c, _ = rov_fit
    c.set_verdict(Verdict("heading_step", "ready", epsilon=0.1))
    s = c.to_ros_params_yaml(tmp_path / "p.yaml", node="hydroid_card")
    d = yaml.safe_load(s)
    params = d["hydroid_card"]["ros__parameters"]
    for name, val in _leaves(params):
        if isinstance(val, list):
            assert len(val) > 0, name
            assert len({type(x) for x in val}) == 1, f"{name}: mixed types {val[:5]}"
            assert type(val[0]) in (float, int, str, bool), name
        else:
            assert type(val) in (float, int, str, bool), name
    assert len(params["model"]["C_nominal"]) == 3 * len(c.features)
    assert params["uncertainty"]["w_total"] and params["readiness"]["status"] == ["ready"]
    from hydroid_ros.core_bridge import flatten_params
    flat = dict(flatten_params(c, prefix="card"))
    assert flat["card.card_id"] == c.card_id()


def test_ros_predict_bridge(rov_fit):
    from hydroid_ros.core_bridge import predict_request
    _, c, _ = rov_fit
    r = predict_request(c, [0, 0, 0, 0.1, 0, 0], [0.2, 0.2, -0.2, -0.2] * 10, 0.05, 0.0)
    assert r["ok"] and len(r["x"]) == 11 * 6 and len(r["in_envelope"]) == 10
    np.testing.assert_allclose(np.reshape(r["x"], (11, 6)),
                               c.predict([0, 0, 0, 0.1, 0, 0], np.tile([0.2, 0.2, -0.2, -0.2], (10, 1)), 0.05)["x"])
    assert not predict_request(c, [0, 0, 0], [0.1] * 4, 0.05)["ok"]
    assert not predict_request(c, [0] * 6, [0.1] * 3, 0.05)["ok"]


def test_ros_recommend_stub():
    from hydroid_ros.recommend import format_recommendation, next_recommendation_text
    assert "no recommendation" in next_recommendation_text().lower() or "not importable" in next_recommendation_text()
    txt = format_recommendation(dict(label="surge step", instruction="full ahead 5 s", cost_s=12.0,
                                     expected_gain=0.3, criterion="A_HR"))
    assert txt.startswith("NEXT: surge step")

    class Fake:
        def recommend(self, ctx, remaining):
            return None
    assert next_recommendation_text(Fake(), {}, 10).startswith("STOP")


def test_mcap_ingest_roundtrip(tmp_path):
    from hydroid_ros import mcap_ingest as I
    W = I.CDRWriter
    msgs = {"/odom": [], "/imu": [], "/bat": [], "/pwm": []}
    for k in range(20):
        t = 100.0 + 0.1 * k
        yaw_enu = 0.3
        q = [0.0, 0.0, np.sin(yaw_enu / 2), np.cos(yaw_enu / 2)]
        w = W().header(t, "odom").string("base_link").put("d", 8, 1.0, 2.0, 0.0).put("d", 8, *q)
        w.put("d", 8, *([0.0] * 36)).put("d", 8, 0.5, 0.1, 0.0).put("d", 8, 0.0, 0.0, 0.2).put("d", 8, *([0.0] * 36))
        msgs["/odom"].append((t, w.bytes()))
        w = W().header(t, "imu").put("d", 8, *q).put("d", 8, *([0.0] * 9)).put("d", 8, 0.0, 0.0, 0.2)
        w.put("d", 8, *([0.0] * 9)).put("d", 8, 0.0, 0.0, 9.81).put("d", 8, *([0.0] * 9))
        msgs["/imu"].append((t, w.bytes()))
        msgs["/bat"].append((t, W().header(t, "").put("f", 4, 15.5).bytes()))
        w = W().put("I", 4, 0).put("I", 4, 0).put("I", 4, 4).put("H", 2, 1500, 1600, 1400, 1500)
        msgs["/pwm"].append((t + 0.01, w.bytes()))
    path = I.write_mcap(tmp_path / "b.mcap", msgs)
    tm = {"/odom": {"type": "odometry"}, "/imu": {"type": "imu"}, "/bat": {"type": "battery_state"},
          "/pwm": {"type": "uint16_array", "cmd_kind": "pwm_us"}}
    log = I.bag_to_vehicle_log(path, tm, meta={"vehicle": "test"})
    log.validate()
    np.testing.assert_allclose(log["gt_vel"]["lin_body"][0], [0.5, -0.1, 0.0])      # FLU -> FRD
    np.testing.assert_allclose(log["gt_vel"]["ang_body"][0], [0.0, 0.0, -0.2])
    np.testing.assert_allclose(log["gt_pose"]["yaw"][0], np.pi / 2 - 0.3)           # ENU -> NED heading
    np.testing.assert_allclose(log["imu"]["acc"][0], [0, 0, -9.81])
    np.testing.assert_allclose(log["battery"]["voltage"], 15.5)
    np.testing.assert_allclose(log["cmd"]["u"][3], [1500, 1600, 1400, 1500])
    np.testing.assert_allclose(log["cmd"].t[0], 100.01)                              # no header -> log time
    np.testing.assert_allclose(log["gt_vel"].t[:2], [100.0, 100.1])
    assert log.meta["cmd_kind"] == "pwm_us" and log.meta["n_thrusters"] == 4


REAL_BAG = Path(os.path.expanduser("~/boatdata/2026-11-28/155553/155553_2.mcap"))


@pytest.mark.skipif(not REAL_BAG.exists(), reason="owner boat bag not present")
def test_mcap_ingest_real_bag():
    from hydroid_ros import mcap_ingest as I
    tm = {"/odom/local": {"type": "odometry"}, "/mavros/imu/data": {"type": "imu"},
          "/mavros/battery": {"type": "battery_state"}, "/thrusters/pwm": {"type": "uint16_array", "cmd_kind": "pwm_us"}}
    log = I.bag_to_vehicle_log(REAL_BAG, tm, meta={"vehicle": "cat"})
    log.validate()
    assert abs(np.median(log["imu"]["acc"][:, 2]) + 9.8) < 0.5     # gravity reads -g on FRD z at rest
    assert 1000 < np.median(log["cmd"]["u"]) < 2000
