"""INFRA-F1-3DOF: invariants of the 3-DOF planar harness (hydroid_research.planar / fit / tasks / control)."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import enable_x64

from hydroid_research import control as C
from hydroid_research import fit as F
from hydroid_research import planar as P
from hydroid_research import tasks as T

FAMS = list(P.FAMILIES)


def in_class(v):
    """Truth restricted to the identifier class (truth-only Theta entries zeroed)."""
    th = v.params["Theta"].copy()
    th[~v.mask] = 0.0
    v.params["Theta"] = th
    return v


def envelope(v, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    U = v.speeds["deploy"]
    return np.stack([rng.uniform(-0.5 * U, U, n), rng.uniform(-0.5 * U, 0.5 * U, n),
                     rng.uniform(-1, 1, n) * (1.5 if v.kind == "thr" else 0.5)], 1)


# ---------------------------------------------------------------- physics
@pytest.mark.parametrize("fam", FAMS)
def test_mass_matrix_spd(fam):
    v = P.FAMILIES[fam]()
    M = v.params["M"]
    assert np.allclose(M, M.T) and np.linalg.eigvalsh(M).min() > 0
    assert np.linalg.eigvalsh(M - v.mrb).min() > -1e-9 or fam == "torpedo"


@pytest.mark.parametrize("fam", ["rov", "cat"])
def test_coriolis_entries_conservative(fam):
    """The Coriolis/Munk Theta entries of the thr vehicles equal coriolis_theta(M) and do no work."""
    v = P.FAMILIES[fam]()
    ref = P.coriolis_theta(v.params["M"])
    th = np.zeros((3, P.K))
    for (d, b), val in ref.items():
        th[d, P.IDX[b]] = val
    for (d, b), val in ref.items():
        assert np.isclose(v.params["Theta"][d, P.IDX[b]], val)
    nu = envelope(v)
    work = np.einsum("ni,ni->n", nu, P.phi_np(nu) @ th.T)
    assert np.abs(work).max() < 1e-10


def test_fossen_vehicle_coriolis_conservative_offdiag():
    M = np.array([[31.4, 0, 0], [0, 66.0, -1.93], [0, -1.93, 8.3]])
    v = P.fossen_vehicle("t", M, np.diag([1.0, 2.0, 3.0]), [0, 0, 0])
    nu = envelope(dict_speed(v))
    Cth = v.params["Theta"] + np.diag([1.0, 2.0, 3.0]) @ np.eye(3, P.K)  # remove damping
    work = np.einsum("ni,ni->n", nu, P.phi_np(nu) @ Cth.T)
    assert np.abs(work).max() < 1e-10


def dict_speed(v):
    v.speeds = dict(pool=0.5, deploy=1.5)
    return v


@pytest.mark.parametrize("fam", ["rov", "cat"])
def test_passivity_unforced(fam):
    """Unforced, no current: dE/dt = nu^T Theta phi(nu) <= 0 over the envelope, and the kinetic energy of a free
    decay is monotone non-increasing. (Torpedo: Prestero maneuvering form with Munk/lift terms is not passive by
    design, straight-line unstable AUVs exist; it is excluded here.)"""
    v = P.FAMILIES[fam]()
    nu = envelope(v)
    power = np.einsum("ni,ni->n", nu, P.phi_np(nu) @ v.params["Theta"].T)
    assert power.max() <= 1e-9, f"energy injection {power.max():.3g} W"
    with enable_x64():
        p = {k: jnp.asarray(np.asarray(x, float)) for k, x in v.params.items()}
        x = jnp.array([0, 0, 0.3, 0.8, -0.3, 0.6])
        a = jnp.zeros(v.n_act)
        M = np.asarray(v.params["M"])
        E = []
        for _ in range(500):
            x = P.rk4(p, v.kind, x, a, jnp.zeros(2), 0.02)
            nuv = np.asarray(x[3:])
            E.append(0.5 * nuv @ M @ nuv)
    assert np.all(np.diff(E) <= 1e-12)
    assert E[-1] < 0.05 * E[0]


@pytest.mark.parametrize("fam", FAMS)
def test_rk4_fourth_order(fam):
    """RK4 shows order ~4 on a segment where no velocity component or command crosses zero. (The basis has
    x|x| terms, so the RHS is only C^1 at u, v, r = 0 and the observed order drops to ~2 across a crossing; that is
    a property of the model, and the diagnostics use the step-refinement criterion instead.)"""
    v = P.FAMILIES[fam]()
    with enable_x64():
        p = {k: jnp.asarray(np.asarray(x, float)) for k, x in v.params.items()}
        vs = -0.3 if fam == "torpedo" else 0.3
        x0 = jnp.array([0.0, 0.0, 0.2, 0.8 * v.speeds["deploy"], vs, 0.4])
        a = jnp.asarray(0.6 * v.cmd_hi * (np.array([1.0, -1.0]) if fam == "torpedo" else 1.0))
        cur = jnp.zeros(2)
        Tend = 0.32

        def run(dt, keep=False):
            x, xs = x0, []
            for _ in range(int(round(Tend / dt))):
                x = P.rk4(p, v.kind, x, a, cur, dt)
                xs.append(np.asarray(x))
            return np.array(xs) if keep else np.asarray(x)
        fine = run(0.00125, keep=True)
        assert np.all(np.sign(fine[:, 3:6]) == np.sign(np.asarray(x0[3:6]))), "segment crosses a kink"
        ref = fine[-1]
        errs = [np.abs(run(dt) - ref).max() for dt in (0.08, 0.04, 0.02)]
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(orders > 3.5), (errs, orders)


@pytest.mark.parametrize("fam", ["rov", "cat"])
def test_allocation_roundtrip(fam):
    v = P.FAMILIES[fam]()
    mp = C.prep_model(v, v.params)
    rng = np.random.default_rng(1)
    tmax = np.abs(v.params["B"]) @ v.params["kr"]
    for _ in range(50):
        tau = jnp.asarray(rng.uniform(-0.2, 0.2, 3) * tmax)
        c = C.allocate(mp, tau, jnp.asarray(v.cmd_lo), jnp.asarray(v.cmd_hi))
        assert np.all(np.abs(np.asarray(c)) < 1)
        back = P.tau_act(mp, v.kind, jnp.zeros(3), c)
        np.testing.assert_allclose(np.asarray(back), np.asarray(tau), rtol=1e-4, atol=1e-4 * tmax.max())


def test_prop_cmd_roundtrip():
    v = P.torpedo()
    mp = C.prep_model(v, v.params)
    for X in (-3.0, -0.5, 0.2, 4.0):
        c = C.prop_cmd(mp, jnp.asarray(X), -1.0, 1.0)
        th = P.tau_act(mp, "fin", jnp.array([1.0, 0, 0]), jnp.array([c, 0.0]))
        assert abs(float(th[0]) - X) < 1e-4 * max(1, abs(X))


def test_lag_exact_update():
    with enable_x64():
        p = {"lag": jnp.array([0.05, 0.3])}
        a0, c = jnp.array([0.0, 1.0]), jnp.array([1.0, -0.5])
        one = P.lag_update(p, a0, c, 0.1)
        two = P.lag_update(p, P.lag_update(p, a0, c, 0.05), c, 0.05)
        exact = c + (a0 - c) * np.exp(-0.1 / np.array([0.05, 0.3]))
        np.testing.assert_allclose(np.asarray(one), exact, rtol=1e-12)
        np.testing.assert_allclose(np.asarray(two), exact, rtol=1e-12)


@pytest.mark.parametrize("fam", FAMS)
def test_current_is_galilean(fam):
    """Constant irrotational current: the world trajectory equals the still-water trajectory of the same relative
    initial velocity plus v_c t (Fossen 2011 property 10.1), at any heading and yaw rate."""
    v = P.FAMILIES[fam]()
    with enable_x64():
        p = {k: jnp.asarray(np.asarray(x, float)) for k, x in v.params.items()}
        vc = jnp.array([0.3, -0.2])
        psi0 = 0.7
        nur0 = jnp.array([0.5, 0.1, 0.4])
        R = np.array([[np.cos(psi0), np.sin(psi0)], [-np.sin(psi0), np.cos(psi0)]])
        vcb = R @ np.asarray(vc)
        xa = jnp.concatenate([jnp.array([0.0, 0.0, psi0]), nur0 + jnp.array([vcb[0], vcb[1], 0.0])])
        xb = jnp.concatenate([jnp.array([0.0, 0.0, psi0]), nur0])
        a = jnp.asarray(0.4 * v.cmd_hi)
        dt, n = 0.01, 400
        for _ in range(n):
            xa = P.rk4(p, v.kind, xa, a, vc, dt)
            xb = P.rk4(p, v.kind, xb, a, jnp.zeros(2), dt)
        t = dt * n
        np.testing.assert_allclose(np.asarray(xa[:2]), np.asarray(xb[:2]) + t * np.asarray(vc), atol=1e-9)
        np.testing.assert_allclose(float(xa[2]), float(xb[2]), atol=1e-10)


def test_kinematics_rotation():
    p = {k: jnp.asarray(x) for k, x in P.bluerov2_heavy().params.items()}
    x = jnp.array([1.0, 2.0, np.pi / 2, 0.5, 0.2, 0.1])
    d = P.deriv(p, "thr", x, jnp.zeros(4), jnp.zeros(2))
    np.testing.assert_allclose(np.asarray(d[:3]), [-0.2, 0.5, 0.1], atol=1e-6)


def test_wrap():
    a = jnp.array([0.0, np.pi - 1e-6, -np.pi + 1e-6, 3 * np.pi + 0.1, -7.0])
    w = np.asarray(P.wrap(a))
    assert np.all(w >= -np.pi) and np.all(w < np.pi)
    np.testing.assert_allclose(np.cos(w), np.cos(np.asarray(a)), atol=1e-6)


# ---------------------------------------------------------------- identification
@pytest.mark.parametrize("fam", FAMS)
def test_fit_oracle_recovers_in_class(fam):
    v = in_class(P.FAMILIES[fam]())
    p, names, info = F.fit_oracle(v, n=3000, return_info=True)
    assert info["null_dim"] == 0
    np.testing.assert_allclose(p["Theta"], v.params["Theta"], atol=1e-8)
    np.testing.assert_allclose(p["M"], v.params["M"], atol=1e-8)
    np.testing.assert_allclose(p["kr"], v.params["kr"], rtol=1e-8)
    if v.kind == "fin":
        np.testing.assert_allclose(p["Gd"], v.params["Gd"], rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("fam,null", [("rov", 1), ("cat", 1), ("torpedo", 2)])
def test_scale_unidentifiable_without_anchor(fam, null):
    """K8: without a force anchor the equation-error regressor has the scale null space(s) (theory §3)."""
    v = in_class(P.FAMILIES[fam]())
    _, _, info = F.fit_oracle(v, n=3000, anchor="none", return_info=True)
    assert info["null_dim"] == null


def test_perturb_keeps_coriolis_consistent():
    v = P.bluerov2_heavy()
    p = F.perturb(v, v.params, 0.5, np.random.default_rng(0))
    ref = P.coriolis_theta(p["M"])
    for (d, b), val in ref.items():
        assert np.isclose(p["Theta"][d, P.IDX[b]], val)
    assert np.linalg.eigvalsh(p["M"]).min() > 0


# ---------------------------------------------------------------- closed loop
RECIPES = ["ctpid", "lqr", "mpc", "nomodel"]


@pytest.mark.parametrize("fam", FAMS)
@pytest.mark.parametrize("recipe", RECIPES)
def test_recipe_closes_loop(fam, recipe):
    """Each recipe on the true model: finite, no reset, bounded speeds; in-envelope tasks end near the reference."""
    v = P.FAMILIES[fam]()
    tp = C.prep_model(v, v.params)
    ep = C.make_episode(v, recipe, traj=True)
    for tn, tk in T.tasks_for(v).items():
        if recipe == "nomodel":
            mp, g = C.nomodel_model(v), C.nomodel_gains(v, tk)
        else:
            mp, g = tp, C.base_gains(v, tk)
            if recipe == "lqr":
                g.update(C.lqr_gain(v, tp, tk, tn))
        cost, bad, xs, cmds = ep(tp, mp, g, jnp.asarray(tk["ref"]), jnp.asarray(tk["cur"]), jnp.asarray(tk["x0"]))
        xs = np.asarray(xs)
        assert not bool(bad) and np.all(np.isfinite(xs)), (tn, "non-finite")
        assert np.abs(xs[:, 3:5]).max() < 3 * v.speeds["deploy"] + 1, (tn, "speed blow-up")
        assert np.abs(xs[:, 5]).max() < 5.0, (tn, "yaw-rate blow-up")
        if tk["env"] == "in":
            ref = np.asarray(tk["ref"])
            if v.kind == "thr":
                err = np.hypot(*(xs[-1, :2] - ref[-1, :2]))
                assert err < 0.5 * min(v.arena), (tn, err)
            else:
                assert abs(xs[-1, 3] - ref[-1, 3]) < 0.5 * v.speeds["pool"], (tn, "speed")


def test_truth_delay_substeps():
    """The truth applies the command delay at substep resolution (ROV 0.04 s = 2 substeps of 0.02 s)."""
    assert C.delay_substeps(P.bluerov2_heavy()) == 2
    assert C.delay_substeps(P.catamaran()) == 10
    v = P.bluerov2_heavy()
    tp = C.prep_model(v, v.params)
    tk = T.tasks_for(v)["step"]
    g = C.base_gains(v, tk)
    ep = C.make_episode(v, "ctpid", traj=True)
    v0 = P.bluerov2_heavy(); v0.delay_s = 0.0
    ep0 = C.make_episode(v0, "ctpid", traj=True)
    args = (tp, tp, g, jnp.asarray(tk["ref"]), jnp.asarray(tk["cur"]), jnp.asarray(tk["x0"]))
    assert np.abs(np.asarray(ep(*args)[2]) - np.asarray(ep0(*args)[2])).max() > 1e-4


def test_episode_deterministic():
    v = P.catamaran()
    tp = C.prep_model(v, v.params)
    tk = T.tasks_for(v)["eight"]
    g = C.base_gains(v, tk)
    ep = C.make_episode(v, "ctpid")
    args = (tp, tp, g, jnp.asarray(tk["ref"]), jnp.asarray(tk["cur"]), jnp.asarray(tk["x0"]))
    assert float(ep(*args)[0]) == float(ep(*args)[0])
