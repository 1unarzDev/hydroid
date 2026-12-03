"""Tests for the OE core (hydroid_research.est.oe), UQ helpers, adequacy and the closed-loop detector (EST-OE)."""
import copy

import numpy as np
import pytest

from hydroid_research import planar as P
from hydroid_research.est import cldetect as CL, logsim as LS, mine as MN, oe as OE, qualify as Q, uq as UQ


def _in_class(vn, lag=None):
    v = P.FAMILIES[vn]()
    p = copy.deepcopy(v.params)
    th = p["Theta"].copy()
    th[~v.mask] = 0.0
    p["Theta"] = th
    if lag is not None:
        p["lag"] = np.full_like(np.asarray(p["lag"], float), lag)
    return v, p


def test_parammap_roundtrip_and_passive_linear_block():
    v = P.FAMILIES["rov"]()
    spec = MN.make_spec(v)
    for extra in (None, OE.class_extras("lin")):
        o = OE.from_mine_spec(spec, extra)
        pm = OE.ParamMap(o)
        phi0 = OE.project_to_spec(MN.oracle_phi(v, spec, v.params), spec.flat_names, o)
        phi = pm.phi(pm.theta(phi0))
        signed = [i for i in range(o.p) if pm.sg[i] != 0]
        assert np.all(pm.sg[signed] * phi[signed] >= 0)
        if o.lin_full:
            g = phi[pm.gain]
            D = -phi[pm.lin] / g[:, None]
            assert np.linalg.eigvalsh(0.5 * (D + D.T)).min() >= -1e-12          # passive by construction
        else:
            assert np.allclose(phi, phi0, rtol=1e-6, atol=1e-6)


def test_simulate_matches_truth_with_true_parameters():
    """Model + input model with the true delay / lag reproduce the truth trajectory over 1-s segments."""
    v, p = _in_class("rov")
    spec = MN.make_spec(v, db=LS.DEADBAND["rov"])
    log, tr = LS.simulate(v, "manual", "med", seed=3, T=60.0, defects=False, truth_params=p, disturbance=0.0)
    lnd = OE.derive_nodvl_log(log, pos_sd=0.0, yaw_sd=0.0)
    rep = Q.qualify(lnd, LS.QuadMap(LS.DEADBAND["rov"]))
    d = OE.oe_data_logsim(lnd, spec, rep, v.delay_s)
    ex, eu = d.inp(d.inp.init(v.delay_s, float(p["lag"][0])))
    sg = OE.make_segments(d, 1.0)
    o = OE.from_mine_spec(spec)
    pm = OE.ParamMap(o)
    idx = sg.i0[:, None] + np.arange(sg.L + 1)[None]
    X = np.column_stack([np.interp(d.t, tr["sub_t"], tr["sub_x"][:, j]) for j in range(6)])
    trj = OE.simulate(pm.C(MN.oracle_phi(v, spec, p))[None], X[sg.i0][None], np.zeros((1, len(sg.i0), 3)),
                      ex[idx[:, :-1]], eu[idx[:, :-1]], d.dt)[0]
    err = np.abs(trj[:, -1, 3:6] - X[idx[:, -1], 3:6])
    assert np.sqrt(np.mean(err ** 2)) < 0.01


def test_oe_recovers_in_class_parameters_without_velocity():
    v, p = _in_class("cat")
    spec = MN.make_spec(v, db=LS.DEADBAND["cat"])
    log, tr = LS.simulate(v, "manual", "med", seed=3, T=200.0, defects=False, truth_params=p, disturbance=0.0)
    tmap = LS.QuadMap(LS.DEADBAND["cat"])
    t = np.arange(log.t_span[0] + 2, log.t_span[1] - 2, 0.02)
    lnd = OE.derive_nodvl_log(log, seed=3)
    assert "pose-derived" in lnd.meta["velocity_source"]
    rep = Q.qualify(lnd, tmap)
    fn = MN.log_features(lnd, spec, t, rep, sg_win=11)
    fp = MN.fit_rows(spec, fn, rep.sample_weights(t) * fn["ok"])
    d = OE.oe_data_logsim(lnd, spec, rep, fn["lag"])
    res = OE.fit_oe(d, OE.from_mine_spec(spec), fp["phi"], noise=OE.Noise(sw=np.array(fp["sigma"]) * 0.5))
    pt = MN.oracle_phi(v, spec, p)
    e_oe = MN.phi_error(res["phi"], pt, spec)["median_abs"]
    e_ee = MN.phi_error(fp["phi"], pt, spec)["median_abs"]
    assert e_oe < 0.03 and e_oe < 0.3 * e_ee
    assert abs(res["input"]["delay_s"] - v.delay_s) < 0.01
    assert abs(res["input"]["tau_s"][0] - p["lag"][0]) < 0.02


def test_conformal_restores_coverage_of_a_too_narrow_band():
    rng = np.random.default_rng(0)
    y = rng.standard_normal((400, 11, 3))
    lo, hi = -0.5 * np.ones_like(y), 0.5 * np.ones_like(y)                  # far too narrow
    q = UQ.conformal_q(lo[:200], hi[:200], y[:200], [5, 10])
    lo2, hi2 = UQ.apply_conformal(lo[200:], hi[200:], q)
    cov = UQ.coverage(lo2, hi2, y[200:], [5, 10])
    assert all(0.9 < c < 0.99 for c in cov.values())
    assert UQ.coverage(lo[200:], hi[200:], y[200:], [5])[5] < 0.5


def test_weighted_band_and_bma():
    d = np.concatenate([np.zeros((50, 1, 1, 1)), np.ones((50, 1, 1, 1))])
    lo, hi = UQ.band(d, 0.1, weights=np.r_[np.ones(50), np.zeros(50) + 1e-9])
    assert hi.max() < 0.5
    w = UQ.pseudo_bma([10.0, 10.0, 1e6])
    assert np.allclose(w[:2], 0.5) and w[2] < 1e-9


def test_pid_detector_finds_assisted_heading_hold_and_is_quiet_open_loop():
    v = P.FAMILIES["cat"]()
    spec = MN.make_spec(v, db=LS.DEADBAND["cat"])
    log, tr = LS.simulate(v, "manual", "high", seed=5000, T=200.0, closed_share=0.6,
                          defects=dict(offset=0.0, bias=0.0, drain=0.02, sag=0.8, nan=False, tether=False, gt_gaps=1))
    rep = Q.qualify(log, LS.QuadMap(LS.DEADBAND["cat"]))
    lc = Q.corrected_log(log, rep.summary)
    res = CL.detect(lc, spec, rep.segments, rho=float(v.params["kr"][0] / v.params["kf"][0]))
    det, fa = [], []
    for s, o in zip(rep.segments, res):
        mc = (tr["tc"] >= s["t0"]) & (tr["tc"] < s["t1"])
        cls = tr["closed"][mc].mean()
        (det if cls > 0.5 else fa if cls < 0.1 else []).append(o["flag"])
    assert np.mean(det) >= 0.7 and np.mean(fa) <= 0.1
