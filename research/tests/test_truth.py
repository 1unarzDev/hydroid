"""Truth tiers (hydroid_research.truth): F1b reduces to F1, passivity, each effect is out of class and switchable, wall
images match the analytic bank suction, interfaces match the planar twins."""
from __future__ import annotations

import copy

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hydroid_research import control as C
from hydroid_research import fit as F
from hydroid_research import planar as P
from hydroid_research import tasks as TK
from hydroid_research import truth
from hydroid_research.truth import f1b as B

FAMS = list(P.FAMILIES)
OFF = {k: 0.0 for k in truth.KNOBS}


def _cmds(v, n, seed=0, frac=0.6):
    rng = np.random.default_rng(seed)
    c = np.repeat(rng.uniform(frac * v.cmd_lo, frac * v.cmd_hi, (n // 10 + 1, v.n_act)), 10, 0)[:n]
    if v.kind == "fin":
        c[:, 0] = np.abs(c[:, 0]) * 0.6 + 0.3
    return c


# ------------------------------------------------------------------ reduction to F1
@pytest.mark.parametrize("fam", FAMS)
def test_knobs_zero_equals_f1(fam):
    with jax.enable_x64(True):
        v = P.FAMILIES[fam]()
        T0 = truth.factory("F1b", v, **OFF)
        assert not any(T0.flags.values())
        cmds = _cmds(v, 300)
        x0 = np.array([0.5, -0.3, 0.4, 0.3, 0.05, 0.1])
        r0 = P.rollout(v.params, v.kind, x0, cmds, cur_n=(0.05, 0.02))
        r1 = T0.rollout(x0, cmds, cur_n=(0.05, 0.02))
        assert np.abs(r0["x"] - r1["x"]).max() <= 1e-9
        assert np.abs(r0["nudot"] - r1["nudot"]).max() <= 1e-9
        r2 = truth.factory("F1", v).rollout(x0, cmds, cur_n=(0.05, 0.02))
        assert np.abs(r0["x"] - r2["x"]).max() <= 1e-9


@pytest.mark.parametrize("fam", FAMS)
def test_episode_twin_equals_control_on_f1(fam):
    with jax.enable_x64(True):
        v = P.FAMILIES[fam]()
        tname = "step" if v.kind == "thr" else "heading"
        task = TK.variant(TK.tasks_for(v)[tname], 0)
        mp, g = C.recipe_setup(v, C.prep_model(v, v.params), task, tname, "lqr", (1.0, 1.0))
        args = (mp, g, jnp.asarray(task["ref"]), jnp.asarray(task["cur"]), jnp.asarray(task["x0"], float))
        c0 = C.make_episode(v, "lqr")(P.to_jax(v.params), *args)
        T0 = truth.factory("F1", v)
        c1 = T0.make_episode("lqr")(T0.params(task), *args)
        assert abs(float(c0[0]) - float(c1[0])) <= 1e-9 * max(1.0, abs(float(c0[0])))


@pytest.mark.parametrize("fam", FAMS)
def test_truth_samples_twin_on_f1(fam):
    v = P.FAMILIES[fam]()
    a = F.truth_samples(v, 500, 3)
    b = truth.factory("F1", v).truth_samples(500, 3)
    for x, y in zip(a, b):
        assert np.abs(x - y).max() <= 1e-9 * max(1.0, np.abs(x).max())


# ------------------------------------------------------------------ passivity
@pytest.mark.parametrize("fam", FAMS)
@pytest.mark.parametrize("level", ["default", "top"])
def test_passive_without_input(fam, level):
    """Zero commands, no current: kinetic + wall-image + memory storage never increases."""
    with jax.enable_x64(True):
        v = P.FAMILIES[fam]()
        kn = {} if level == "default" else {k: truth.RANGES[k][1] for k in truth.KNOBS}
        T = truth.factory("F1b", v, **kn)
        tp = T.params()
        L, W = T.info["pool"]
        step = jax.jit(lambda X, a: T.step(tp, X, a, jnp.zeros(v.n_act), jnp.zeros(2), 0.005))
        for s in range(3):
            rng = np.random.default_rng(s)
            x0 = np.r_[rng.uniform(-L / 2 + 1, L / 2 - 1), rng.uniform(-W / 2 + 1, W / 2 - 1), rng.uniform(0, 6.28),
                       rng.normal(size=3) * [0.5, 0.3, 0.5]]
            X = T.augment(jnp.asarray(x0))
            X = X.at[6:].add(jnp.asarray(rng.normal(size=3) * 0.1))
            a = jnp.zeros(v.n_act)
            E = [float(T.energy(tp, X))]
            for _ in range(1500):
                X, a = step(X, a)
                E.append(float(T.energy(tp, X)))
            assert np.diff(E).max() <= 1e-12 * E[0]
            assert E[-1] < E[0]


def _undamped(v):
    w = copy.deepcopy(v)
    th = np.zeros_like(w.params["Theta"])
    for (d, b), val in P.coriolis_theta(w.params["M"]).items():
        th[d, P.IDX[b]] = val
    w.params["Theta"] = th
    return w


def test_wall_images_conservative_and_attractive():
    """Undamped ROV with only the wall effect: energy conserved, motion parallel to a wall is pulled toward it."""
    with jax.enable_x64(True):
        v = _undamped(P.bluerov2_heavy())
        T = truth.factory("F1b", v, **dict(OFF, wall=3.0))
        tp = T.params()
        Lx = T.info["pool"][0] / 2
        X = T.augment(jnp.array([Lx - 0.6, 0.0, np.pi / 2, 0.4, 0.0, 0.0]))     # heading +y, wall at x = +Lx
        a = jnp.zeros(v.n_act)
        step = jax.jit(lambda X, a: T.step(tp, X, a, jnp.zeros(v.n_act), jnp.zeros(2), 0.005))
        E0 = float(T.energy(tp, X))
        for _ in range(400):
            X, a = step(X, a)
        assert abs(float(T.energy(tp, X)) - E0) / E0 < 1e-7
        assert float(X[0]) > Lx - 0.6 + 1e-6


def test_bank_suction_matches_image_theory():
    """Single-sphere ROV moving parallel to a wall at distance h: normal force = 3 pi rho a^6 U^2 / (16 h^4) (both
    x-walls), from the Lagrangian implementation."""
    with jax.enable_x64(True):
        v = _undamped(P.bluerov2_heavy())
        T = truth.factory("F1b", v, **dict(OFF, wall=1.0))
        tp = T.params()
        Lx = T.info["pool"][0] / 2
        h, U = 1.0, 0.5
        X = T.augment(jnp.array([Lx - h, 0.0, np.pi / 2, U, 0.0, 0.0]))
        Mb, Fb = B._wall_terms(tp, X[:6], X[3:6], X[3:6])
        a = float(tp["wall_a"][0])
        pred = 3 * np.pi * B.RHO * a ** 6 * U ** 2 / 16 * (1 / h ** 4 - 1 / (2 * Lx - h) ** 4)
        # heading +y: body sway axis points to -x, so a pull toward +x is a negative sway force
        assert abs(-float(Fb[1]) - pred) / pred < 1e-3
        assert abs(float(Fb[0])) < 1e-12 * pred + 1e-15


# ------------------------------------------------------------------ out of class, switchable
@pytest.mark.parametrize("fam", FAMS)
def test_each_effect_switchable_and_out_of_class(fam):
    """Every effect present for the family changes the accelerations, and the rich class cannot absorb it: the
    noise-free rich-class LS residual on the effect-only truth exceeds the F1 floor."""
    v = P.FAMILIES[fam]()
    base = truth.factory("F1", v)
    nu, a, ph, nd0 = base.truth_samples(4000, 1)
    vr = F.rich_view(v)
    Af, bf, *_ = F.regressor(vr, nu, a, ph, nd0, "bollard")
    floor = np.linalg.norm(bf - Af @ np.linalg.lstsq(Af, bf, rcond=None)[0]) / np.linalg.norm(bf)
    assert floor < 1e-9
    for k in truth.KNOBS:
        T = truth.factory("F1b", v, **dict(OFF, **{k: 1.0}))
        if not any(T.flags.values()):
            continue
        nu, a, ph, nd = T.truth_samples(4000, 1)
        assert np.abs(nd - nd0).max() > 1e-6, k
        Af, bf, *_ = F.regressor(vr, nu, a, ph, nd, "bollard")
        res = np.linalg.norm(bf - Af @ np.linalg.lstsq(Af, bf, rcond=None)[0]) / np.linalg.norm(bf)
        assert res > 3e-8, (k, res)          # F1 floor ~1e-15; jet is ~1e-7 on these layouts (jets miss)


def test_strip_calibration_reproduces_card():
    for fam in FAMS:
        v = P.FAMILIES[fam]()
        T = truth.factory("F1b", v, **dict(OFF, crossflow=1.0))
        tp = {k: np.asarray(x) for k, x in T.params().items()}
        th = v.params["Theta"]
        for nu, row, b in [((0, 0.4, 0), 1, "v|v|"), ((0, 0, 0.7), 2, "r|r|"), ((0, 0.4, 0), 2, "v|v|")]:
            f = np.asarray(B.strip_force(tp, jnp.asarray(nu, float)))[row]
            ph = P.phi_np(np.asarray(nu, float))
            assert np.isclose(f, th[row, P.IDX[b]] * ph[P.IDX[b]], rtol=1e-4, atol=1e-9), (fam, row, b)


def test_open_water_task_disables_walls():
    v = P.bluerov2_heavy()
    T = truth.factory("F1b", v)
    tk = TK.tasks_for(v)
    assert float(T.params(tk["line_fast"])["wall_gain"]) == 0.0
    assert float(T.params(tk["step"])["wall_gain"]) == 1.0


def test_factory_rejects_unknown():
    v = P.bluerov2_heavy()
    with pytest.raises(ValueError):
        truth.factory("F9", v)
    with pytest.raises(ValueError):
        truth.factory("F1b", v, warp=1.0)


@pytest.mark.parametrize("fam", FAMS)
def test_wall_closed_form_matches_autodiff(fam):
    with jax.enable_x64(True):
        v = P.FAMILIES[fam]()
        T = truth.factory("F1b", v, **dict(OFF, wall=2.0))
        tp = T.params()
        L, W = T.info["pool"]
        rng = np.random.default_rng(4)
        for _ in range(20):
            x = jnp.asarray(np.r_[rng.uniform(-L / 2 + 0.3, L / 2 - 0.3), rng.uniform(-W / 2 + 0.3, W / 2 - 0.3),
                                  rng.uniform(0, 6.3), rng.normal(size=3)])
            nu_r = x[3:6] - jnp.asarray(np.r_[rng.normal(size=2) * 0.1, 0.0])
            M1, F1_ = B._wall_terms(tp, x, x[3:6], nu_r)
            M2, F2_ = B._wall_terms_ad(tp, x, x[3:6], nu_r)
            assert np.allclose(M1, M2, rtol=1e-9, atol=1e-12) and np.allclose(F1_, F2_, rtol=1e-8, atol=1e-12)
