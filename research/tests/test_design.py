"""Q2-BUILD: invariants of the experiment-design package (hydroid_research.design)."""
from __future__ import annotations

import numpy as np
import pytest

from hydroid_research import fit as F
from hydroid_research import planar as P
from hydroid_research.design import baselines as BL
from hydroid_research.design import c2 as C2
from hydroid_research.design import info as I
from hydroid_research.design import model as M
from hydroid_research.design import primitives as PR
from hydroid_research.design import run as R
from hydroid_research.design import sim as S


@pytest.fixture(scope="module")
def rov_cell():
    return R.Cell("rov", "pool18x12", 0)


def test_multisine_orthogonal():
    W = PR.orth_multisine(3, 20.0, 0.05, 1.5)
    G = W.T @ W
    off = G - np.diag(np.diag(G))
    assert np.max(np.abs(off)) < 1e-6 * np.max(np.diag(G))
    assert np.allclose(np.max(np.abs(W), 0), 1.0)


def test_null_space_pattern_zero_nominal_wrench():
    v = M.make_card("rov").v
    Nn = PR.null_space(v)
    assert Nn.shape[1] == 1 and np.allclose(v.params["B"] @ Nn, 0, atol=1e-12)
    ns = [p for p in PR.thr_templates(v) if p.type == "nullspace"]
    assert ns
    for p in ns:
        c = p.cmds
        k = np.where(c >= 0, v.params["kf"], v.params["kr"])
        tau = (k * c * np.abs(c)) @ v.params["B"].T
        assert np.max(np.abs(tau)) < 1e-8 * np.max(k)


def test_library_footprints_inside_arena(rov_cell):
    lib = rov_cell.lib
    Lx, Ly = lib.arena[0] / 2, lib.arena[1] / 2
    assert len(lib) > 20 and any(p.bollard for p in lib.prims)
    for p in lib.prims:
        if p.bollard:
            continue
        b = p.box
        assert b[0] >= -Lx - 1e-9 and b[1] <= Lx + 1e-9 and b[2] >= -Ly - 1e-9 and b[3] <= Ly + 1e-9, p.label
        assert p.slack >= 0
    for p in lib.rejected:
        assert p.slack < 0


def test_estimator_recovers_in_class_truth_noise_free(rov_cell):
    """Clean data from the in-class truth: the shared estimator (posterior mean, prior nearly irrelevant with this
    much data) matches the identifier-class truth, and its unweighted LS matches fit.fit_ls."""
    card, lib = rov_cell.card, rov_cell.lib
    inc = M.in_class(rov_cell.truth)
    phi_true = M.phi_of(inc, inc.params, card.names, card.free)
    post = M.Posterior(card)
    rows = []
    for lab in ("multisine high 100% 20s", "multisine low 100% 40s", "null-space pattern 100% T=2s"):
        pr = next(p for p in lib.prims if p.label == lab)
        ex = S.execute(inc, pr.cmds, pr.psi0, np.random.default_rng(0), start_sd=0.0, cur_mag=0.0)
        a_est, _ = S.reconstruct_actuator(card.v, inc.params["lag"], pr.cmds)
        nu, nd = ex["xs"][:, 3:6], ex["nudot_true"]
        Af, bf, *_ = F.regressor(inc, nu, a_est, P.phi_np(nu), nd, "bollard")
        post.add_rows(Af * 1e3, bf * 1e3, M.row_weights(card, len(nu)))
        rows.append((nu, a_est, nd))
    z = (post.mean() - phi_true) / card.sd0
    assert np.max(np.abs(z)) < 0.05
    nu, a, nd = (np.concatenate(x) for x in zip(*rows))
    p_ls, names = F.fit_ls(inc, nu, a, P.phi_np(nu), nd)
    assert np.allclose(M.phi_of(inc, p_ls, card.names, card.free), phi_true, rtol=1e-3, atol=1e-4)


def test_actuator_reconstruction_matches_truth(rov_cell):
    card, lib = rov_cell.card, rov_cell.lib
    pr = next(p for p in lib.prims if p.type == "doublet")
    ex = S.execute(rov_cell.truth, pr.cmds, pr.psi0, np.random.default_rng(1))
    a_est, _ = S.reconstruct_actuator(card.v, rov_cell.truth.params["lag"], pr.cmds)
    assert np.max(np.abs(a_est - ex["a_true"])) < 1e-5


def test_eiv_correction_reduces_bias(rov_cell):
    card, lib = rov_cell.card, rov_cell.lib
    inc = M.in_class(rov_cell.truth)
    phi_true = M.phi_of(inc, inc.params, card.names, card.free)
    pr = next(p for p in lib.prims if p.label == "step +X 35% 3s")
    err = {}
    for eiv in (False, True):
        e = []
        for rep in range(3):
            post, rng = M.Posterior(card), np.random.default_rng(rep)
            for _ in range(6):
                ex = S.execute(inc, pr.cmds, pr.psi0, rng, cur_mag=0.0)
                Af, bf, _, _, corr = S.rows(inc, card, ex["nu"], ex["nudot"], pr.cmds, eiv=eiv)
                post.add_rows(Af, bf, M.row_weights(card, len(ex["nu"])), corr)
            d = post.mean() - phi_true
            e.append(0.5 * d @ card.H_R @ d)
        err[eiv] = np.mean(e)
    assert err[True] < err[False]


def test_HR_psd_and_effvar(rov_cell):
    H = rov_cell.card.H_R
    assert np.allclose(H, H.T) and np.min(np.linalg.eigvalsh(H)) > -1e-9 * np.max(np.abs(H))
    card = rov_cell.card
    nu = np.random.default_rng(0).normal(size=(50, 3)) * 0.3
    ev = M.eff_var(card, card.v.params, nu, np.zeros((50, card.v.n_act)))
    assert np.all(ev >= card.sig_eq[None, :] ** 2 - 1e-12)


def test_bollard_informs_only_reverse_gains(rov_cell):
    card = rov_cell.card
    Fb = I.bollard_info(card, card.v.params)
    kr = I.kr_index(card)
    mask = np.zeros(card.p, bool)
    mask[kr] = True
    assert np.all(Fb[~mask][:, ~mask] == 0) and np.all(np.diag(Fb)[kr] > 0)


def test_run_deterministic_equal_budget(rov_cell):
    budget = 150.0
    out = {}
    for name in ("c2", "protocol", "random"):
        logs = []
        for _ in range(2):
            arm = BL.make_arms(rov_cell.truth, rov_cell.card, [name])[name]
            log, phis, dec = R.run_arm(rov_cell, arm, budget)
            logs.append(log)
        assert [(r["prim"], r["t"], r["hr_err"]) for r in logs[0]] == [(r["prim"], r["t"], r["hr_err"]) for r in logs[1]]
        grid = np.array([60.0, 120.0, budget])
        ks = R.on_grid(logs[0], grid)
        assert all(logs[0][k]["t"] <= g + 1e-9 for k, g in zip(ks, grid))
        assert logs[0][-1]["incidents"] == 0
        out[name] = logs[0]
    # adaptive arms are charged the decision latency per decision
    c2log = out["c2"]
    assert len(c2log) > 1


def test_recommend_and_credit_executed(rov_cell):
    card, lib = rov_cell.card, rov_cell.lib
    planner = C2.C2Planner()
    post = M.Posterior(card)
    ctx = dict(card=card, lib=lib, post=post, v_anchor=rov_cell.truth, budget=600.0, latency=R.L_DEC,
               w_params=rov_cell.w_params)
    rec = planner.recommend(ctx, 600.0)
    assert rec is not None and rec["instruction"].startswith("Hold at") and rec["cost_s"] > 0
    pr = lib.prims[rec["index"]]
    executed = pr.cmds * 0.8                  # the human under-delivers: the estimator must credit what was executed
    ex = S.execute(rov_cell.truth, executed, pr.psi0, np.random.default_rng(0))
    C2.C2Planner.credit(ctx, executed, ex)
    m_exec = post.mean()
    post2 = M.Posterior(card)
    ctx2 = dict(ctx, post=post2)
    C2.C2Planner.credit(ctx2, pr.cmds, ex)
    assert not np.allclose(m_exec, post2.mean())
    d1 = np.linalg.norm((m_exec - rov_cell.phi_star) / card.sd0)
    d2 = np.linalg.norm((post2.mean() - rov_cell.phi_star) / card.sd0)
    assert d1 < d2


def test_lookahead_runs(rov_cell):
    arm = C2.C2Planner("c2_la", lookahead=1)
    log, _, _ = R.run_arm(rov_cell, arm, 120.0)
    assert len(log) > 1


def test_instructions_all_prims():
    for fam in ("rov", "torpedo"):
        card = M.make_card(fam)
        prims = PR.thr_templates(card.v) if card.v.kind == "thr" else PR.fin_templates(card.v)
        for p in prims:
            s = PR.instruction(card, p)
            assert isinstance(s, str) and len(s) > 30


# ------------------------------------------------------------------------------------------------ round 2
from hydroid_research.design import genprior as G


@pytest.fixture(scope="module")
def gen_cell():
    return R.Cell("rov", "pool18x12", 0, source="gen")


def test_gen_prior_independent_of_truth(gen_cell):
    card, tv = gen_cell.card, gen_cell.truth
    assert getattr(card, "source", "") == "gen"
    assert np.allclose(card.v.mrb, tv.mrb)                     # weighed mass is measured
    phi_t = M.phi_of(M.in_class(tv), M.in_class(tv).params, card.names, card.free)
    assert np.max(np.abs(phi_t - card.mu0) / card.sd0) > 0.3   # prior chain != truth chain
    assert np.all(card.sd0 > 0)
    th = tv.params["Theta"]
    for d, b in ((0, "u"), (0, "u|u|"), (1, "v"), (1, "v|v|"), (2, "r"), (2, "r|r|")):
        assert th[d, P.IDX[b]] <= 0                           # dissipativity guard


def test_structure_ensemble_and_bias_cost(gen_cell):
    card = gen_cell.card
    assert card.extras and card.extra_sets and card.P_task.shape == (card.p, len(card.extras))
    post = M.Posterior(card)
    st = post.structures()
    for idx, mE, S_ in st:
        assert np.allclose(mE, 0) and np.allclose(S_, np.diag(card.sdE[idx] ** 2))
    L = np.eye(card.p) * 5.0
    assert M.bias_cost(card, L, L @ card.P_task, st) < 1e-9       # design absorbs extras like the tasks: no bias
    assert M.bias_cost(card, L, np.zeros_like(card.P_task), st) >= 0


def test_lag_profile_recovers_lag(gen_cell):
    card, lib = gen_cell.card, gen_cell.lib
    inc = M.in_class(gen_cell.truth)
    inc.params["lag"] = 1.55 * np.asarray(card.v.params["lag"])
    post = M.LagProfilePosterior(card)
    ctx = dict(card=card, post=post, v_anchor=inc, w_params=gen_cell.w_params, eiv=False)
    prims = [p for p in lib.prims if p.type in ("spin", "doublet")][:3]
    assert prims
    for pr in prims:
        ex = S.execute(inc, pr.cmds, pr.psi0, np.random.default_rng(0), start_sd=0.0, cur_mag=0.0)
        C2.C2Planner.credit(ctx, pr.cmds, dict(nu=ex["xs"][:, 3:6], nudot=ex["nudot_true"]))
    assert post.lag_scale == 1.55


def test_equal_tuning_grids():
    for arm, g in BL.HYPER_GRIDS.items():
        assert len(g) == BL.N_EVAL, arm
    assert len(BL.FIN_MULTISINE) == BL.N_EVAL


def test_ceiling_runs(gen_cell):
    arm = BL.make_arm("ceiling", gen_cell.truth, gen_cell.card)
    log, _, _ = R.run_arm(gen_cell, arm, 80.0)
    assert len(log) > 1 and log[-1]["incidents"] == 0


def test_q1_regret_signed_and_clipfrac(gen_cell):
    from hydroid_research.design import q1regret as Q
    ev = Q.RegretEval("rov", gen_cell.truth, gen_cell.p_rich, recipes=("lqr",), n_var=1)
    out = ev.regret([gen_cell.p_rich, R.model_params(gen_cell, gen_cell.card.mu0)])
    assert abs(out["lqr"][0]) < 1e-6 and abs(out["lqr_signed"][0]) < 1e-6     # M* against itself
    assert out["lqr"][1] >= max(out["lqr_signed"][1], 0) - 1e-12
    assert 0 <= out["lqr_clipfrac"][1] <= 1
    assert set(Q.suite("rov")) == set(ev.tasks)


def test_plain_ls_arm_and_truth_factory(gen_cell):
    arm = BL.make_arm("protocol_ls", gen_cell.truth, gen_cell.card, None)
    log, phis, _ = R.run_arm(gen_cell, arm, 200.0)
    assert len(log) > 1 and np.all(np.isfinite(phis[-1]))
    c2 = R.Cell("rov", "pool18x12", 0, source="factory:hydroid_research.design.genprior:draw_truth")
    assert np.allclose(c2.truth.params["Theta"], gen_cell.truth.params["Theta"])


def test_truth_key_F1_matches_legacy_and_F1b_runs(gen_cell):
    """Every runner takes the truth key: factory("F1") reproduces the legacy planar generator path (execution and
    frozen regret); "F1b" runs the same arm and regret on the out-of-class truth."""
    from hydroid_research.design import cluster_runner as CR
    assert R.resolve_truth("gen", "gen") == ("gen", None)
    assert R.resolve_truth("gen", "F1b:wall=0") == ("gen", "F1b:wall=0")
    assert R.parse_truth("F1b:wall=0,memory=2") == ("F1b", {"wall": 0.0, "memory": 2.0})
    c1 = R.Cell("rov", "pool18x12", 0, source="gen", truth="F1")
    assert c1.T_exec is not None and c1.T_eval.tier == "F1"
    pr = next(p for p in gen_cell.lib.prims if not p.bollard)
    e0 = S.execute(gen_cell.truth, pr.cmds, pr.psi0, np.random.default_rng(3))
    e1 = c1.T_exec.execute(pr.cmds, pr.psi0, np.random.default_rng(3))
    assert np.allclose(e0["xs"], e1["xs"], atol=1e-4) and np.allclose(e0["nudot"], e1["nudot"], atol=1e-3)
    from hydroid_research.design import q1regret as Q        # lqr only: the MPC episode compiles slowly on a laptop
    lq = lambda c: Q.RegretEval("rov", c.truth, c.p_rich, recipes=("lqr",), n_var=1, truth_obj=c.T_eval).regret(
        [R.model_params(c, c.card.mu0)])["lqr"][0]
    r0, r1 = lq(gen_cell), lq(c1)
    assert np.isclose(r0, r1, rtol=1e-3, atol=1e-4)
    cb = R.Cell("rov", "pool18x12", 0, source="gen", truth="F1b")
    assert cb.T_exec.tier == "F1b" and not np.allclose(cb.p_rich["M"], c1.p_rich["M"])
    arm = BL.make_arm("protocol", cb.truth, cb.card, None)
    log, phis, _ = R.run_arm(cb, arm, 120.0)
    ev = Q.RegretEval("rov", cb.truth, cb.p_rich, recipes=("lqr",), n_var=1, truth_obj=cb.T_eval)
    reg = ev.regret([R.model_params(cb, ph) for ph in (phis[0], phis[-1])])
    assert np.all(np.isfinite(reg["lqr"])) and ev.hyper_source.startswith("q2r2_recipe_hyper")
    assert CR._tier({"truth": "gen"}) is None and CR._tier({"truth": "F1b"}) == "F1b" and CR._tier({}) is None


def test_h12_arms_use_single_recipe_HR(gen_cell):
    card = gen_cell.card
    assert hasattr(card, "H_by_recipe")
    a = BL.make_arm("c2_bias_Hlqr", gen_cell.truth, card, dict(bias_w=1.0, lookahead=0))
    b = BL.make_arm("c2_bias_Hmpc", gen_cell.truth, card, dict(bias_w=1.0, lookahead=0))
    assert np.allclose(a._hr_card(card).H_R, card.H_by_recipe["lqr"])
    assert np.allclose(b._hr_card(card).H_R, card.H_by_recipe["mpc"])
    assert np.allclose(card.H_R, 0.5 * (card.H_by_recipe["lqr"] + card.H_by_recipe["mpc"]))   # shared card untouched
    log, phis, _ = R.run_arm(gen_cell, b, 150.0)
    assert len(log) > 1 and np.all(np.isfinite(phis[-1]))


def test_runner_estimator_core_switch():
    from hydroid_research.design import cluster_runner as CR
    import contextlib
    assert isinstance(CR._estimator_ctx({}), contextlib.nullcontext)
    with CR._estimator_ctx({"estimator": "core"}):
        from hydroid_research.design import model as M2
        assert M2.LagProfilePosterior.__name__ == "_CoreLag"
    assert M.LagProfilePosterior.__name__ == "LagProfilePosterior"


def test_ttr_ceiling_runs(gen_cell):
    arm = BL.make_arm("ceiling_ttr", gen_cell.truth, gen_cell.card, {"eps": 0.1})
    log, _, _ = R.run_arm(gen_cell, arm, 80.0)
    assert len(log) > 1 and arm.eps == 0.1
