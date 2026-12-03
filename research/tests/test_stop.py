"""Unit tests for hydroid_research.stop.rule (C4 stopping rule). Fast: no simulator, no JAX."""
import numpy as np
import pytest

from hydroid_research.est import core as EC
from hydroid_research.stop import rule as RU


def _post(p=4, extra_sd=None, extra_sets=None):
    pr = EC.GaussianPrior([f"x{i}" for i in range(p)], np.zeros(p), sd=np.ones(p))
    return EC.GaussianLinear(pr, extra_sd, extra_sets)


def test_worst_case_quadratic_closed_form():
    Sig = np.diag([1.0, 4.0])
    W, d = RU.worst_case(Sig, np.eye(2), 1.0)
    assert W == pytest.approx(2.0)
    assert abs(d[1]) == pytest.approx(2.0)
    # brute force over the ellipsoid boundary
    th = np.linspace(0, 2 * np.pi, 2001)
    H = np.array([[2.0, 0.5], [0.5, 1.0]])
    pts = np.stack([np.cos(th), 2 * np.sin(th)], 1) * np.sqrt(3.0)
    bf = 0.5 * np.max(np.einsum("ni,ij,nj->n", pts, H, pts))
    assert RU.worst_case(Sig, H, 3.0)[0] == pytest.approx(bf, rel=1e-4)


def test_extreme_points_on_boundary_and_attain_worst_case():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(3, 3))
    Sig = A @ A.T + np.eye(3)
    H = np.diag([3.0, 1.0, 0.1])
    pts = RU.extreme_points(Sig, H, 2.0, k=2)
    Si = np.linalg.inv(Sig)
    for d in pts:
        assert d @ Si @ d == pytest.approx(2.0, rel=1e-8)
    assert 0.5 * pts[0] @ H @ pts[0] == pytest.approx(RU.worst_case(Sig, H, 2.0)[0], rel=1e-8)


def test_mixture_radius_is_anytime_valid_with_adaptive_regressors():
    """Linear-Gaussian model, psi* ~ prior, regressors chosen ADAPTIVELY from the current estimate (greedy on the
    current posterior); the mixture radius must hold simultaneously over t in >= 1 - delta of the runs."""
    rng = np.random.default_rng(1)
    p, T, reps = 3, 60, 300
    cfg = RU.StopConfig(radius="mixture", delta1=0.05, delta2=0.05)
    fails = 0
    for _ in range(reps):
        psi_star = rng.normal(size=p)
        post = _post(p)
        bad = False
        for t in range(T):
            # adaptive regressor: direction of largest posterior variance, tilted by the current estimate
            C = np.linalg.inv(post.precision(True))
            w, V = np.linalg.eigh(C)
            a = V[:, -1] + 0.3 * np.tanh(post.psi())
            A = a[None, :]
            b = A @ psi_star + rng.normal(size=1)
            post.add_rows(A, b, np.ones(1), block=t)
            s = RU.snapshot(post)
            e = s.psi - psi_star
            if e @ s.L @ e > RU.radius2(s, cfg):
                bad = True
                break
        fails += bad
    assert fails / reps <= 0.10 + 2 * np.sqrt(0.1 * 0.9 / reps)


def test_sandwich_inflates_under_heteroscedastic_misspecification():
    rng = np.random.default_rng(2)
    post = _post(2)
    for blk in range(40):
        A = rng.normal(size=(20, 2))
        sd = 3.0 if blk % 2 else 0.3
        b = A @ np.array([0.5, -0.5]) + sd * rng.normal(size=20)
        post.add_rows(A, b, np.ones(20), block=blk)
    s = RU.snapshot(post)
    assert np.trace(s.cov_sw) > 2.0 * np.trace(s.cov_fim)
    assert s.sigma2 > 2.0


def test_structure_shift_detects_omitted_term():
    rng = np.random.default_rng(3)
    post = _post(2, extra_sd=np.array([1.0]), extra_sets=[[0]])
    for blk in range(20):
        A = rng.normal(size=(30, 2))
        E = (A[:, :1] + 0.5 * rng.normal(size=(30, 1)))       # omitted term correlated with column 0
        b = A @ np.array([0.2, 0.1]) + 1.5 * E[:, 0] + 0.1 * rng.normal(size=30)
        post.add_rows(A, b, np.ones(30) * 100, E=E, block=blk)
    s = RU.snapshot(post)
    assert len(s.dpsi_struct) == 1
    assert abs(s.dpsi_struct[0][0]) > 0.5
    assert RU.bias_allowance(s, np.eye(2)) > 0.1


def test_library_rate_upper_bounds_every_primitive():
    rng = np.random.default_rng(4)
    F = np.stack([(lambda X: X @ X.T)(rng.normal(size=(3, 2))) for _ in range(5)])
    cost = rng.uniform(10, 50, 5)
    pred = dict(F=F, cost=cost, ok=np.array([True] * 4 + [False]))
    C = RU.library_rate(pred)
    for c in range(4):
        assert np.min(np.linalg.eigvalsh(C - F[c] / cost[c])) >= -1e-12


def test_futility_and_decisions():
    cfg = RU.StopConfig(eps=0.1, fut_window=4, fut_min_t=0.0, T_max=900)
    ts = [100, 200, 300, 400]
    assert RU.futility(ts, [0.5, 0.48, 0.47, 0.46], cfg)[0]
    assert not RU.futility(ts, [0.5, 0.3, 0.18, 0.11], cfg)[0]
    # decision: well-informed posterior -> sufficient
    post = _post(2)
    rng = np.random.default_rng(5)
    for blk in range(30):
        A = rng.normal(size=(50, 2))
        post.add_rows(A, A @ np.array([0.1, 0.1]) + rng.normal(size=50), np.ones(50), block=blk)
    r = RU.StopRule(card=None, cfg=RU.StopConfig.variant("sandwich_bias"), H=0.01 * np.eye(2))
    d = r.evaluate(RU.snapshot(post), t=300.0, k=30)
    assert d.decision == "sufficient" and d.S <= 0.1
    # information verdict: a direction no primitive excites with large regret weight stays above eps
    post2 = _post(2)
    r2 = RU.StopRule(card=None, cfg=RU.StopConfig.variant("fim"), H=np.diag([0.01, 5.0]))
    d2 = r2.evaluate(RU.snapshot(post2), t=0.0, k=0, C_bar=np.diag([1.0, 0.0]))
    assert d2.decision == "information"


def test_quantile_regret_matches_chi2_for_rank_one():
    from scipy import stats
    h = np.array([1.0, 0.0, 0.0])
    H = np.outer(h, h)
    Sig = np.diag([0.04, 1.0, 1.0])
    q = RU.quantile_regret(Sig, H, 0.95)
    assert q == pytest.approx(0.5 * 0.04 * stats.chi2.ppf(0.95, 1), rel=0.03)
    # worst case over the p-dim ellipsoid is much larger than the regret quantile
    assert RU.worst_case(Sig, H, stats.chi2.ppf(0.95, 3))[0] > 2 * q


# ------------------------------------------------------------------------------------------- C4B validation stopping
def test_c4b_validation_stops_on_plateau_and_deploys_best_card():
    from hydroid_research.stop import validate as VA
    t = np.arange(0, 21) * 30.0                      # 20 primitives, 30 s each
    V = np.array([9.0, 8, 6, 5, 4.0, 4.05, 3.9, 4.2, 4.3, 4.4, 4.5] + [5.0] * 10)
    regret = np.where(V <= 4.0, 0.05, 0.5)
    regret[7:] = 0.5                                  # drift: later cards are worse
    cfg = VA.ValConfig(every=1, m=2, delta=0.05, bound=4.5, margin=0.0)
    o = VA.apply_validation(t, regret, V, 20.0, cfg)
    assert o["decision"] == "sufficient"
    assert o["k_deployed"] == 6 and o["ready"] and not o["false_sufficient"]
    # water time charges every validation flight
    assert o["t_used"] == pytest.approx(t[o["k_stop"]] + o["n_val"] * 20.0)
    # the latest-card ablation deploys the stop card
    o2 = VA.apply_validation(t, regret, V, 20.0, VA.ValConfig(every=1, m=2, delta=0.05, bound=4.5, deploy="latest"))
    assert o2["k_deployed"] == o2["k_stop"]


def test_c4b_bound_blocks_stop_and_budget_respected():
    from hydroid_research.stop import validate as VA
    t = np.arange(0, 41) * 30.0
    V = np.full(41, 6.0)
    regret = np.full(41, 0.3)
    o = VA.apply_validation(t, regret, V, 25.0, VA.ValConfig(every=2, m=1, delta=0.05, bound=5.0))
    assert o["decision"] == "budget" and o["t_used"] <= 900.0 + 1e-9
    assert o["n_val"] >= 1 and o["k_deployed"] % 2 == 0     # deployed card was validated
    # plateau + under the bound but the margin forbids the stop
    o = VA.apply_validation(t, regret, V, 25.0, VA.ValConfig(every=2, m=1, delta=0.05, bound=6.2, margin=0.1))
    assert o["decision"] == "budget"


def test_c4b_measured_stage_matches_frozen_cost_without_noise():
    from hydroid_research.stop import validate as VA
    g = dict(sp=0.1, spsi=0.1)
    x = np.zeros((5, 6))
    ref = np.zeros((5, 9))
    ref[:, 0] = 0.1
    ref[:, 2] = 2 * np.pi + 0.1                       # heading error wraps
    c = np.ones((5, 4))
    st = VA.measured_stage(g, x, ref, c, 4, 0.01)
    assert st == pytest.approx(np.full(5, 1.0 + 1.0 + 0.01))
