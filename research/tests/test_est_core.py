"""EST-CORE: the unified estimation core (hydroid_research.est.core) and the design adapter (hydroid_research.est.design_adapter)."""
import copy

import numpy as np
import pytest

from hydroid_research import planar as P
from hydroid_research.est import core as EC
from hydroid_research.est import logsim as LS
from hydroid_research.est import mine as MN
from hydroid_research.est import oe as OE
from hydroid_research.est import qualify as Q


def _in_class(vn, lag=1e-4):
    v = P.FAMILIES[vn]()
    p = copy.deepcopy(v.params)
    th = p["Theta"].copy()
    th[~v.mask] = 0.0
    p["Theta"] = th
    p["lag"] = np.full_like(np.asarray(p["lag"], float), lag)
    return v, p


# ----------------------------------------------------------------------------- structure
def test_structure_matches_mine_and_oe_coordinates():
    for vn in ("rov", "cat", "torpedo"):
        v = P.FAMILIES[vn]()
        spec = MN.make_spec(v, db=LS.DEADBAND[vn])
        st = EC.CoreStructure.from_mine_spec(spec, v)
        o_ref, o = OE.from_mine_spec(spec), st.oe_spec()
        assert o.rows == o_ref.rows and o.sign == o_ref.sign and o.n_exo == o_ref.n_exo
        assert o.lin_full == o_ref.lin_full
        rng = np.random.default_rng(0)
        nu = rng.normal(size=(50, 3)) * 0.5
        a = rng.uniform(-1, 1, (50, v.n_act))
        volt = rng.uniform(13, 16.5, 50)
        X = st.features(nu, a, volt)
        Xm = MN.psi_full(spec, nu, a, volt, bench=True)
        assert np.allclose(X, Xm)
        e1, e2 = st.oe_features(a, volt)
        r1, r2 = OE.exo_logsim(spec, a, volt)
        assert np.allclose(e1, r1) and np.allclose(e2, r2)


def test_structure_per_thruster_no_deadband_from_vehicle():
    v = P.FAMILIES["rov"]()
    st = EC.CoreStructure.from_vehicle(v, actuator_model="thr_per")
    assert st.deadband == 0.0 and st.gamma == 0.0
    assert any(f.startswith("thr+0") for f in sum(st.rows, []))
    o = st.oe_spec()
    assert o.p == len(st.coord_names) and not o.lin_full


# ----------------------------------------------------------------------------- linear MAP engine
def test_gaussian_linear_full_prior_equals_diag_and_sandwich_matches_fim_when_correct():
    rng = np.random.default_rng(1)
    p, n = 4, 600
    A = rng.normal(size=(n, p))
    phi = np.array([1.0, -2.0, 0.5, 3.0])
    b = A @ phi + rng.normal(size=n) * 0.3
    w = np.full(n, 1 / 0.09)
    sd = np.array([2.0, 1.0, 0.5, 3.0])
    pd = EC.GaussianPrior(list("abcd"), np.zeros(p), sd=sd)
    pf = EC.GaussianPrior(list("abcd"), np.zeros(p), cov=np.diag(sd ** 2))
    e1, e2 = EC.GaussianLinear(pd), EC.GaussianLinear(pf)
    for k in range(30):
        sl = slice(20 * k, 20 * (k + 1))
        e1.add_rows(A[sl], b[sl], w[sl], block=k)
        e2.add_rows(A[sl], b[sl], w[sl], block=k)
    assert np.allclose(e1.mean(), e2.mean()) and np.allclose(e1.cov(), e2.cov())
    # closed form MAP
    L = A.T @ (A * w[:, None]) + np.diag(1 / sd ** 2)
    assert np.allclose(e1.mean(), np.linalg.solve(L, A.T @ (w * b)))
    # correct white-noise model: sandwich ~ FIM
    r = np.sqrt(np.diag(e1.cov_sandwich()) / np.diag(e1.cov()))
    assert np.all((r > 0.7) & (r < 1.4))
    cb = EC._bootstrap_linear(e1, 200, np.random.default_rng(0))
    rb = np.sqrt(np.diag(cb) / np.diag(e1.cov()))
    assert np.all((rb > 0.6) & (rb < 1.5))


def test_sandwich_detects_correlated_errors():
    """AR(1) errors (rho 0.9) inside blocks: FIM is over-confident, the block sandwich is not."""
    rng = np.random.default_rng(2)
    p, nb, m = 2, 200, 50
    est = []
    eng = EC.GaussianLinear(EC.GaussianPrior(["a", "b"], np.zeros(p), sd=np.full(p, 100.0)))
    for k in range(nb):
        x = np.cumsum(rng.normal(size=m)) * 0.1 + rng.normal(size=m)
        A = np.column_stack([np.ones(m), x])
        e = np.zeros(m)
        for i in range(1, m):
            e[i] = 0.9 * e[i - 1] + rng.normal() * 0.1
        eng.add_rows(A, A @ np.array([1.0, 2.0]) + e, np.full(m, 1.0 / np.var(e)), block=k)
    ratio = np.sqrt(np.diag(eng.cov_sandwich()) / np.diag(eng.cov()))
    assert ratio[0] > 2.0                     # intercept: errors strongly correlated within blocks


# ----------------------------------------------------------------------------- log pathway (EE + OE)
@pytest.fixture(scope="module")
def rov_log():
    v, p = _in_class("rov")
    log, tr = LS.simulate(v, "manual", "high", seed=5, T=150.0, skill="expert", defects=False, truth_params=p,
                          disturbance=0.01)
    lnd = OE.derive_nodvl_log(log, pos_sd=0.002, yaw_sd=0.003, win=25, seed=5)
    spec = MN.make_spec(v, db=LS.DEADBAND["rov"])
    return v, p, spec, lnd


def test_ee_log_matches_mine_fit_rows(rov_log):
    v, p, spec, lnd = rov_log
    st = EC.CoreStructure.from_mine_spec(spec, v)
    res = EC.estimate(lnd, st, method="ee", sg_win=11)
    rep = Q.qualify(lnd, LS.QuadMap(LS.DEADBAND["rov"]))
    t = np.arange(lnd.t_span[0] + 2, lnd.t_span[1] - 2, 0.02)
    f = MN.log_features(lnd, spec, t, rep, sg_win=11)
    ref = MN.fit_rows(spec, f, rep.sample_weights(t) * f["ok"])
    assert np.allclose(res.mean, ref["phi"], rtol=1e-6, atol=1e-8)
    assert np.allclose(res.covs["fim_ar1"], ref["cov"])
    assert set(res.covs) >= {"fim", "sandwich"} and res.card.p == len(res.names)


def test_oe_map_prior_and_covariance_options(rov_log):
    v, p, spec, lnd = rov_log
    st = EC.CoreStructure.from_mine_spec(spec, v)
    res = EC.estimate(lnd, st, method="oe", n_boot=3, boot_maxit=3)
    ps = MN.oracle_phi(v, spec, p)
    err = np.median(np.abs(res.mean - ps) / MN.normaliser(ps, spec))
    assert err < 0.15
    for k in EC.COV_OPTIONS:
        assert res.covs[k].shape == (len(ps), len(ps)) and np.all(np.isfinite(np.diag(res.covs[k])))
    assert res.cov_kind == EC.DEFAULT_COV
    assert res.identifiability["rank"] == len(ps)
    assert res.card.posterior.cov is not None and res.card.vehicle.delay_s >= 0
    assert "rho" in res.disturbance and res.raw["sandwich"]["n_blocks"] >= 2
    # a tight prior at the truth pulls the MAP to it; a prior names mismatch is rejected
    pr = EC.GaussianPrior(st.coord_names, ps, sd=1e-3 * np.maximum(np.abs(ps), 1e-3))
    rp = EC.estimate(lnd, st, prior=pr, method="oe")
    assert np.median(np.abs(rp.mean - ps) / MN.normaliser(ps, spec)) < 0.2 * max(err, 1e-3) + 1e-3
    with pytest.raises(ValueError):
        EC.estimate(lnd, st, prior=EC.GaussianPrior(["x"] * len(ps), ps, sd=np.ones(len(ps))), method="oe")


def test_segments_reject_oe_and_need_anchors():
    v = P.FAMILIES["rov"]()
    st = EC.CoreStructure.anchored(v)
    pr = EC.GaussianPrior(EC.anchored_names(v), np.ones(len(EC.anchored_names(v))), sd=np.ones(len(EC.anchored_names(v))))
    with pytest.raises(NotImplementedError):
        EC.estimate([], st, pr, method="oe")
    with pytest.raises(ValueError):
        EC.estimate([], st, pr, method="ee")


# ----------------------------------------------------------------------------- design adapter (equivalence)
@pytest.fixture(scope="module")
def gen_cell():
    from hydroid_research.design import run as R
    return R.Cell("rov", "pool18x12", 0, source="gen")


@pytest.mark.parametrize("arm_name", ["c2", "protocol_ls", "random"])
def test_design_adapter_equivalent_on_design_run(gen_cell, arm_name):
    """Every arm on est.core (patched_design) reproduces the design estimator along a 250-s run: same primitives
    chosen (adaptive arm) and the same posterior means (to floating-point round-off)."""
    from hydroid_research.design import baselines as BL
    from hydroid_research.design import run as R
    from hydroid_research.est import design_adapter as DA
    cell = gen_cell
    arm = BL.make_arm(arm_name, cell.truth, cell.card, None)
    log0, phis0, _ = R.run_arm(cell, arm, 250.0)
    arm = BL.make_arm(arm_name, cell.truth, cell.card, None)
    with DA.patched_design():
        log1, phis1, _ = R.run_arm(cell, arm, 250.0)
    assert [r["prim"] for r in log0] == [r["prim"] for r in log1] and len(log0) > 1
    for a, b in zip(phis0, phis1):
        assert np.max(np.abs(a - b) / cell.card.sd0) < 1e-8
    for a, b in zip(log0, log1):
        assert abs(a["logdet"] - b["logdet"]) < 1e-8 and abs(a["a_hr"] - b["a_hr"]) < 1e-8 * max(1, abs(a["a_hr"]))


def test_design_batch_estimate_equals_incremental_and_card(gen_cell):
    """est.core.estimate on the list of executed segments == the incremental adapter posterior; the result carries
    scale-free coordinates (delta method), sandwich covariance and a ModelCard."""
    from hydroid_research.design import primitives as PR
    from hydroid_research.design import sim as S
    from hydroid_research.est import design_adapter as DA
    cell = gen_cell
    card = cell.card
    post = DA.CorePosterior(card)
    ctx = dict(card=card, post=post, v_anchor=cell.truth, w_params=cell.w_params)
    rng = np.random.default_rng(3)
    segs = []
    for pr in [q for q in cell.lib.prims if not q.bollard][:4]:
        ex = S.execute(cell.truth, pr.cmds, pr.psi0, rng, start_sd=PR.START_SD)
        DA.credit(ctx, pr.cmds, ex)
        segs.append(dict(nu=ex["nu"], nudot=ex["nudot"], cmds=pr.cmds))
    opts = EC.SegmentOptions(eq_sd=np.asarray(card.sig_eq), weight_params=cell.w_params)
    res = EC.estimate(segs, DA._structure(card, "core"), DA._prior(card, "core"), method="ee",
                      anchors=EC.AnchorSet.bollard(cell.truth), segment_options=opts)
    assert np.allclose(res.anchored["mean"], post.mean(), rtol=1e-10, atol=1e-12)
    r2 = DA.result(post)
    assert np.allclose(r2.mean, res.mean) and set(res.covs) >= {"fim", "sandwich"}
    assert res.card.p == len(res.names) == len(res.mean)
    assert np.all(np.linalg.eigvalsh(res.covs["fim"]) > -1e-9 * np.abs(res.covs["fim"]).max())
