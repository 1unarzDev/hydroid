"""Unit tests for hydroid_research.gen (HydroGen v0). Run: PYTHONPATH=~/hydroid pytest -q tests/test_gen.py"""
import ast
import math
import pathlib

import numpy as np
import pytest

from hydroid_research.gen import coeffs, geom, grammar, named, prior, truth

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _ast_assign(path, name):
    tree = ast.parse(pathlib.Path(path).read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


# ---------------------------------------------------------------- determinism / grammar
@pytest.mark.parametrize("fam", grammar.FAMILIES)
def test_deterministic_from_family_seed(fam):
    a, b = grammar.generate(fam, 5), grammar.generate(fam, 5)
    assert a.card_hash() == b.card_hash()
    assert grammar.generate(fam, 6).card_hash() != a.card_hash()
    ca, cb = coeffs.vehicle_card(a), coeffs.vehicle_card(b)
    np.testing.assert_array_equal(ca["truth"]["planar"]["Theta"], cb["truth"]["planar"]["Theta"])


def test_grammar_covers_actuation_kinds():
    seen = {"steer": False, "fail": False, "derate": False, "redundant": False, "asym": False}
    for fam in grammar.FAMILIES:
        for s in range(60):
            d = grammar.generate(fam, s)
            seen["steer"] |= any(t.steer != (0.0, 0.0) for t in d.thrusters)
            seen["fail"] |= any(t.health == 0 for t in d.thrusters)
            seen["derate"] |= any(0 < t.health < 1 for t in d.thrusters)
            seen["redundant"] |= len(d.thrusters) > 8
            seen["asym"] |= bool(d.tags.get("asym"))
    assert all(seen.values()), seen


# ---------------------------------------------------------------- reference physics
def test_lamb_sphere_and_spheroid():
    al, be, ga = truth.lamb_abc(1.0, 1.0, 1.0)
    assert abs(al - 2 / 3) < 1e-6 and abs(be - 2 / 3) < 1e-6
    ma = truth.ellipsoid_added_mass(0.3, 0.3, 0.3, 1000.0)
    V = 4 / 3 * math.pi * 0.3 ** 3
    assert abs(ma[0] / (1000 * V) - 0.5) < 1e-5
    # prolate spheroid closed form (Lamb; Fossen 2021 eq. 8.x / PythonVehicleSimulator remus100.py)
    a, b = 0.8, 0.095
    e = math.sqrt(1 - (b / a) ** 2)
    a0 = 2 * (1 - e * e) / e ** 3 * (0.5 * math.log((1 + e) / (1 - e)) - e)
    b0 = 1 / e ** 2 - (1 - e * e) / (2 * e ** 3) * math.log((1 + e) / (1 - e))
    k1, k2 = a0 / (2 - a0), b0 / (2 - b0)
    kp = e ** 4 * (b0 - a0) / ((2 - e * e) * (2 * e * e - (2 - e * e) * (b0 - a0)))
    ma = truth.ellipsoid_added_mass(a, b, b, 1000.0)
    m = 1000 * 4 / 3 * math.pi * a * b * b
    Iy = m / 5 * (a * a + b * b)
    assert abs(ma[0] / m - k1) < 1e-4 * max(1, k1) + 1e-6
    assert abs(ma[1] / m - k2) < 1e-4
    assert abs(ma[5] / Iy - kp) < 1e-3
    assert ma[3] == 0.0


def test_lewis_circle():
    assert abs(truth._lewis_c(1.0, math.pi / 4) - 1.0) < 1e-9


def test_transfer_symmetric_psd():
    M = geom.transfer(np.diag([2.0, 3.0, 4.0, 0.1, 0.2, 0.3]), np.array([0.3, -0.2, 0.1]))
    np.testing.assert_allclose(M, M.T, atol=1e-12)
    assert np.linalg.eigvalsh(M).min() > 0
    assert abs(M[5, 5] - (0.3 + 2.0 * 0.2 ** 2 + 3.0 * 0.3 ** 2)) < 1e-12


def test_elements_dissipative():
    rng = np.random.default_rng(0)
    d = grammar.generate("rov", 1)
    c = truth.coefficients(d, grammar.CATALOG)
    for _ in range(50):
        nu = rng.normal(size=6)
        assert nu @ truth.element_forces(c["elems"], nu, d.rho) <= 1e-12


# ---------------------------------------------------------------- layouts and interfaces
def test_basis_matches_planar():
    assert coeffs.BASIS == _ast_assign(ROOT / "hydroid_research" / "planar.py", "BASIS")


def test_marine6_fields_match_kernel():
    path = pathlib.Path.home() / "crane_ml" / "engine" / "kernels" / "marine6.py"
    if not path.exists():
        pytest.skip("crane_ml not present")
    fields = _ast_assign(path, "FIELDS") if "NT * 6" not in path.read_text() else None
    src = path.read_text()
    assert "('Minv', 36), ('Mrb', 36), ('Ma', 36), ('Dl', 36), ('Dq', 6)" in src
    names = [n for n, _ in coeffs.FIELDS]
    for n in names:
        assert f"('{n}'," in src
    d = grammar.generate("rov", 1)
    card = coeffs.vehicle_card(d)
    v = coeffs.pack_marine6(card["truth"]["marine6"])
    assert v.size == sum(n for _, n in coeffs.FIELDS) and np.all(np.isfinite(v))


@pytest.mark.parametrize("fam", grammar.FAMILIES)
def test_card_shapes_and_filters(fam):
    for s in range(6):
        card = coeffs.vehicle_card(grammar.generate(fam, s))
        for ch in ("truth", "prior"):
            pl = card[ch]["planar"]
            assert pl["Theta"].shape == (3, coeffs.K) and pl["M"].shape == (3, 3)
            assert np.all(np.isfinite(pl["Theta"]))
            m6 = card[ch]["marine6"]
            assert m6["Ma"].shape == (6, 6) and m6["Dq"].shape == (6,)
        assert set(card["filters"]) == {"pd", "passive", "stability", "trim", "speed", "timeconst", "control"}
        if all(card["filters"].values()):
            M = card["truth"]["marine6"]["Mrb"] + card["truth"]["marine6"]["Ma"]
            assert np.linalg.eigvalsh(0.5 * (M + M.T)).min() > 0


def test_planar_simulates():
    jax = pytest.importorskip("jax")
    from hydroid_research import planar
    for fam in grammar.FAMILIES:
        card = coeffs.vehicle_card(grammar.generate(fam, 2))
        pl = card["truth"]["planar"]
        keys = ("M", "Theta", "kf", "kr", "lag") + (("Gd",) if pl["kind"] == "fin" else ("B",))
        p = planar.to_jax({k: pl[k] for k in keys})
        x = jax.numpy.zeros(6).at[3].set(0.3)
        a = jax.numpy.full(len(pl["lag"]) if pl["kind"] == "thr" else 2, 0.2)
        for _ in range(20):
            x = planar.rk4(p, pl["kind"], x, a, jax.numpy.zeros(2), 0.05)
        assert bool(jax.numpy.all(jax.numpy.isfinite(x)))


# ---------------------------------------------------------------- chain independence
def test_prior_does_not_import_truth():
    for mod, other in (("prior.py", "truth"), ("truth.py", "prior")):
        src = (ROOT / "hydroid_research" / "gen" / mod).read_text().splitlines()
        assert not any(l.strip().startswith(("import", "from")) and other in l for l in src), mod


def test_prior_blind_to_hidden_truth_factors():
    p = grammar.sample_params("rov", 3)
    p["fault"], p["health"] = "none", 1.0
    d0 = grammar.build("rov", dict(p), 3)
    p["fault"], p["health"] = "fail", 0.0
    d1 = grammar.build("rov", dict(p), 3)
    t0, t1 = truth.coefficients(d0, grammar.CATALOG), truth.coefficients(d1, grammar.CATALOG)
    q0, q1 = prior.coefficients(d0, grammar.CATALOG), prior.coefficients(d1, grammar.CATALOG)
    assert np.any(t1["fmax"] == 0) and not np.any(t0["fmax"] == 0)
    np.testing.assert_array_equal(q0["fmax"], q1["fmax"])


def test_prior_not_truth_times_constant():
    """Ratio prior/truth must vary across vehicles (not a fixed scaling of the truth)."""
    for fam in grammar.FAMILIES:
        r = []
        for s in range(12):
            c = coeffs.vehicle_card(grammar.generate(fam, s))
            r.append(c["prior_raw"]["Ma"][1, 1] / c["truth_raw"]["Ma"][1, 1])
        assert np.std(np.log(r)) > 0.02, fam


def test_named_vehicles_build():
    for nm in named.NAMED:
        card = coeffs.vehicle_card(named.design(nm))
        assert card["filters"]["pd"] and card["filters"]["passive"] and card["filters"]["control"]
    assert set(named.NAMED) >= {"bluerov2_heavy", "remus100", "otter", "cybership2", "roboboat_cat"}
    m = coeffs.vehicle_card(named.design("remus100"))["truth_raw"]["m"]
    assert abs(m - 30.5) / 30.5 < 0.05


# ---------------------------------------------------------------- GEN-V0b additions
def test_axisym_panel_matches_lamb():
    for a, b in ((1.0, 1.0), (3.0, 1.0), (0.665, 0.0955)):
        s = np.linspace(0, np.pi, 401)
        A = truth.axisym_added_mass(a * np.cos(s), b * np.sin(s), 1000.0, n_panels=80)
        assert abs(A / truth.ellipsoid_added_mass(a, b, b, 1000.0)[0] - 1) < 0.03


def test_perturbation_truth_only_and_deterministic():
    from hydroid_research.gen import perturb
    d = grammar.generate("rov", 4)
    c0, c1 = coeffs.vehicle_card(d, perturbed=False), coeffs.vehicle_card(d, perturbed=True)
    np.testing.assert_array_equal(c0["prior"]["planar"]["Theta"], c1["prior"]["planar"]["Theta"])
    np.testing.assert_array_equal(c0["prior_raw"]["Ma"], c1["prior_raw"]["Ma"])
    assert not np.allclose(c0["truth_raw"]["Dq"], c1["truth_raw"]["Dq"])
    f1, f2 = perturb.factors(d), perturb.factors(d)
    np.testing.assert_array_equal(f1["dq"], f2["dq"])
    M = c1["truth_raw"]["Ma"]
    np.testing.assert_allclose(M, M.T, atol=1e-12)
    assert np.linalg.eigvalsh(M + geom.mrb6(c1["truth_raw"]["m"], c1["truth_raw"]["I"])).min() > 0


def test_perturbation_widens_truth_spread():
    from hydroid_research.gen import perturb
    logs = [np.log(perturb.factors(grammar.generate("rov", s))["dq"][0]) for s in range(200)]
    assert 0.4 < np.std(logs) < 0.65


def test_asv_hull_lift_independent_of_prior_core():
    r = []
    for s in range(15):
        c = coeffs.vehicle_card(grammar.generate("mono", s), perturbed=False)
        r.append(c["prior_raw"]["lift"][(1, "uv")] / c["truth_raw"]["lift"][(1, "uv")])
    assert np.std(np.log(r)) > 0.05


def test_thinning_keeps_distinct_and_drops_copies():
    from hydroid_research.gen import shard
    cards = [coeffs.vehicle_card(grammar.generate("rov", s)) for s in range(6)]
    rows = [shard._rows(c) for c in cards] + [shard._rows(cards[0])]
    Z = {k: np.stack([np.asarray(r[k]) for r in rows]) for k in rows[0]}
    Z["family"] = np.full(len(rows), "rov")
    keep, _ = shard.thin(Z)
    assert keep[:6].all() and not keep[6]


# ---------------------------------------------------------------- GEN-L2 (BEM, optional dependency)
def test_bem_spheroid_and_l2_truth_only():
    pytest.importorskip("capytaine")
    from hydroid_research.gen import bem
    cpt = bem._cpt()
    a, b = 1.5, 0.5
    t = np.linspace(0, np.pi, 30)
    th = np.linspace(0, 2 * np.pi, 17)
    V, F = bem._grid_mesh(np.repeat((a * np.cos(t))[:, None], 17, 1), (b * np.sin(t))[:, None] * np.cos(th),
                          (b * np.sin(t))[:, None] * np.sin(th), cpt)
    m = bem._fix_orientation(cpt.Mesh(vertices=bem._to_cpt(V), faces=F), cpt)
    body = cpt.FloatingBody(mesh=m, dofs=cpt.rigid_body_dofs(rotation_center=(0, 0, 0)))
    A = cpt.BEMSolver().solve(cpt.RadiationProblem(body=body, free_surface=np.inf, water_depth=np.inf, omega=np.inf,
                                                   radiating_dof="Sway")).added_masses["Sway"]
    assert abs(A / truth.ellipsoid_added_mass(a, b, b, 1000.0)[1] - 1) < 0.10
    d = named.design("remus100")
    c0, c2 = coeffs.vehicle_card(d, perturbed=False), coeffs.vehicle_card(d, perturbed=False, l2=True)
    np.testing.assert_array_equal(c0["prior_raw"]["Ma"], c2["prior_raw"]["Ma"])
    M = c2["truth_raw"]["Ma"]
    assert np.linalg.eigvalsh(0.5 * (M + M.T) + geom.mrb6(c2["truth_raw"]["m"], c2["truth_raw"]["I"])).min() > 0
    assert abs(M[1, 1] / c0["truth_raw"]["Ma"][1, 1] - 1) < 0.25


def test_asv_hull_mesh_outward():
    pytest.importorskip("capytaine")
    from hydroid_research.gen import bem
    m = bem.build_mesh(grammar.generate("mono", 1))
    c, n = np.asarray(m.faces_centers), np.asarray(m.faces_normals)
    assert np.mean(np.sign(c[:, 1]) * n[:, 1]) > 0.5


# ---------------------------------------------------------------- GEN-V1
def test_damping_shift_truth_only_fixed_and_sampled():
    from hydroid_research.gen import perturb
    d = grammar.generate("torpedo", 3)
    c0 = coeffs.vehicle_card(d)
    c1 = coeffs.vehicle_card(d, damping_shift={"yaw": 3, "surge": 3})
    np.testing.assert_array_equal(c0["prior"]["planar"]["Theta"], c1["prior"]["planar"]["Theta"])
    np.testing.assert_allclose(c1["truth_raw"]["Dq"][[0, 5]], 3 * c0["truth_raw"]["Dq"][[0, 5]])
    np.testing.assert_allclose(c1["truth_raw"]["Dq"][[1, 2, 3, 4]], c0["truth_raw"]["Dq"][[1, 2, 3, 4]])
    i = coeffs.IDX["r|r|"]
    assert np.isclose(c1["truth"]["planar"]["Theta_damp"][2, i], 3 * c0["truth"]["planar"]["Theta_damp"][2, i])
    s1, s2 = perturb.shift_factors(d, "sample"), perturb.shift_factors(d, "sample")
    np.testing.assert_array_equal(s1, s2)
    assert 1 <= s1[5] <= 10 and 1 <= s1[0] <= 5


def test_shift_vehicle_planar():
    pytest.importorskip("jax")
    from hydroid_research import planar
    from hydroid_research.gen import perturb
    v = planar.catamaran()
    w = perturb.shift_vehicle(v, {"yaw": 3})
    i, j = planar.IDX["r|r|"], planar.IDX["uv"]
    assert np.isclose(w.params["Theta"][2, i], 3 * v.params["Theta"][2, i])
    assert w.params["Theta"][2, j] == v.params["Theta"][2, j]          # Coriolis/lift untouched
    assert v.params["Theta"][2, i] == planar.catamaran().params["Theta"][2, i]


@pytest.mark.parametrize("fam", grammar.UNSEEN)
def test_unseen_families_generate(fam):
    ok = 0
    for s in range(8):
        card = coeffs.vehicle_card(grammar.generate(fam, s))
        assert card["design"].family == fam
        ok += all(card["filters"].values())
    assert ok >= 4


def test_export_roundtrip_and_flags():
    pytest.importorskip("jax")
    from hydroid_research.gen import export
    for fam in grammar.FAMILIES:
        card = coeffs.vehicle_card(grammar.generate(fam, 2))
        ex = export.export_card(card)
        v = ex["vehicle"]
        assert v.name in ("rov", "cat", "torpedo") and v.params["Theta"].shape == (3, coeffs.K)
        z = export._de(export._ser(v))
        np.testing.assert_allclose(z.params["M"], v.params["M"])
    d = grammar.build("torpedo", dict(grammar.sample_params("torpedo", 1), actuation="hover"), 1)
    assert export.flags_of(coeffs.vehicle_card(d))["mixed_thr_fin"]
