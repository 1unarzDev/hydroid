"""Vehicle profiles: CRANE schema and citations, generated JSONs, coefficient formulas, scripted 60 s runs."""
import json

import numpy as np
import pytest

from world import plant as PT, pool as PL, thrusters as TH, vehicles as V


@pytest.mark.parametrize('name', V.NAMES)
def test_profile_loads_with_citations_and_matches_builder(name):
    path = V.HERE / f'{name}.json'
    assert json.loads(path.read_text()) == json.loads(json.dumps(V.BUILDERS[name]()))
    v = V.load(name)
    p = v.params()
    assert np.all(np.linalg.eigvalsh(p.added_mass) >= -1e-12)
    assert np.min(np.linalg.eigvalsh(0.5 * (v.lin_damp + v.lin_damp.T))) >= -1e-12
    assert v.n_thr >= 1 and len(v.contact) == 8


def test_bluerov2_matches_von_benzon_table():
    v = V.load('bluerov2_heavy')
    assert v.mass == 13.5 and np.allclose(np.diag(v.inertia_cg), [0.26, 0.23, 0.37])
    assert np.allclose(v.quad_damp, [141.0, 217.0, 190.0, 1.19, 0.47, 1.5])
    assert abs(v.added_mass[0, 4]) > 0                    # coupling from the hydrodynamic-centre transform


def test_catamaran_clarke_coefficients():
    v = V.load('owner_cat')
    cl = V.clarke1983(1.06, 0.16, 0.13, 0.682, 997.756)
    assert abs(v.added_mass[1, 1] + 2 * cl['Yvd']) < 1e-2
    assert abs(v.added_mass[1, 5] + (cl['Yrd'] + cl['Nvd'])) < 1e-2
    tot = {(e['row'], e['b']): e.get('value_total') for e in v.cross_terms}
    assert abs(tot[(5, 1)] - 2 * cl['Nv']) < 1e-2 and abs(tot[(1, 5)] - 2 * cl['Yr']) < 1e-2
    # hand check of the first Clarke term
    assert abs(cl['Yvd'] + np.pi * (0.13 / 1.06) ** 2 * (1 + 0.16 * 0.682 * 0.16 / 0.13 - 5.1 * (0.16 / 1.06) ** 2)
               * 0.5 * 997.756 * 1.06 ** 3) < 1e-9


def test_munk_part_not_double_counted():
    """Total derivatives minus the C_A part: REMUS N_uv residual = -24 + (Z_wdot... ) i.e. -(X_udot - Y_vdot)."""
    v = V.load('remus_torpedo')
    e = [x for x in v.cross_terms if x['row'] == 5 and x['b'] == 1 and x['type'] == 'ab'][0]
    assert abs(e['value_total'] - (-24.0)) < 1e-12
    assert abs(e['value'] - (-24.0 + (35.5 - 0.93))) < 1e-9


def test_epsilon_is_positively_buoyant_and_pitch_unactuated():
    v = V.load('epsilon_auv')
    assert abs(997.0 * v.gravity * v.volume - v.mass * v.gravity - 4.904) < 0.01
    B = TH.allocation(v.thrusters)
    assert np.linalg.matrix_rank(B, tol=1e-6) == 5
    assert np.abs(B[4]).max() < 0.01                      # ~no pitch authority (VL/VR on the CG, 6 mm arms)


def _script(name, v):
    B = TH.allocation(v.thrusters)
    Bp = np.linalg.pinv(B, rcond=1e-6)

    def pwm(t, P):
        if name == 'remus_torpedo':
            return np.array([TH.pwm_for_thrust(6.0, 15.5, v.thrusters[0]), 1500 + (150 if 20 < t < 30 else 0), 1500])
        a = 0.3 * np.sin(0.4 * t)
        tau = {'bluerov2_heavy': [40 * a, 20 * np.cos(0.3 * t), 15 * a, 0, 0, 3 * np.sin(0.2 * t)],
               'owner_cat': [25 * a, 10 * np.cos(0.3 * t), 0, 0, 0, 5 * np.sin(0.2 * t)],
               'epsilon_auv': [2 * a, 1.5 * np.cos(0.3 * t), 4.9, 0, 0, 0.2 * np.sin(0.2 * t)]}[name]
        f = Bp @ np.array(tau, float)
        return np.array([TH.pwm_for_thrust(fi, 15.5, s) for fi, s in zip(f, v.thrusters)])
    return pwm


@pytest.mark.parametrize('name,pool,pos', [('bluerov2_heavy', 'small', (1.5, 1.0, 1.0)),
                                           ('owner_cat', 'backyard', (4.0, 4.0, -0.17)),
                                           ('epsilon_auv', 'small', (1.5, 1.0, 1.0)),
                                           ('remus_torpedo', 'tank', (2.0, 2.5, 1.0))])
def test_scripted_60s_run_in_small_pool(name, pool, pos):
    v = V.load(name)
    pl = PL.preset(pool)
    P = PT.Plant(v, pl, seed=4, pos=pos)
    tr = P.run(_script(name, v), 60.0)
    assert len(tr['t']) == 1 + int(60.0 / P.h + 0.5)
    for k, a in tr.items():
        assert np.all(np.isfinite(a)), k
    lo, hi = pl.extent
    assert np.all(tr['pos'][:, :2] > lo - 0.05) and np.all(tr['pos'][:, :2] < hi + 0.05)
    assert np.all(tr['pos'][:, 2] < pl.depth + 0.05)
    assert np.abs(tr['nu'][:, :3]).max() < 3.0
    assert tr['volt'].min() > 12.0
