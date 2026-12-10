"""Independent-truth tier (world/indep.py): off = Fossen tier exactly; each effect against an analytic case,
energy, limits and its calibration."""
import math

import numpy as np
import pytest

from world import generate as GN, indep as IND, plant as PT, pool as PL, thrusters as TH, vehicles as V


def no_damping(v):
    """Copy with every velocity-dependent hydrodynamic term removed (kernel damping, strips, speed terms)."""
    v = v.copy()
    v.lin_damp = np.zeros((6, 6))
    v.quad_damp = np.zeros(6)
    v.strips = {}
    v.cross_terms = []
    return v


def neutral(v):
    from world import faults as F
    return F.Faults(buoyancy_scale=v.mass / (997.0 * v.volume))


def drive(P, pwm, secs, dt=0.02):
    for _ in range(int(round(secs / dt))):
        P.step(pwm, dt)
    return P.truth()


@pytest.mark.parametrize('name', ['owner_cat', 'bluerov2_heavy', 'remus_torpedo'])
def test_knobs_off_is_the_fossen_tier(name):
    v = V.load(name)
    pwm = np.full(v.n_thr + v.n_srv, 1500)
    pwm[0] = 1700
    pos = (20, 12, 0.0 if v.surface else 1.0)
    a = drive(PT.Plant(v, PL.preset('basin'), seed=2, pos=pos), pwm, 4.0)
    b = drive(PT.Plant(IND.apply(v, 'none'), PL.preset('basin'), seed=2, pos=pos), pwm, 4.0)
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_memory_coast_matches_analytic_momentum_split():
    """No damping, memory on, start at u0 with the filter at rest: M_hi u + dA h is conserved, so the vehicle
    coasts down to u_inf = M_hi / M u0 (low-frequency mass M = M_hi + dA), dissipating energy (B(w) >= 0)."""
    v = no_damping(V.load('bluerov2_heavy'))
    vi = IND.apply(v, 'memory')
    env = PL.Env(proximity=False)
    P = PT.Plant(vi, PL.preset('basin'), faults=neutral(v), env=env, seed=0, pos=(20, 12, 1.0), unit_spread=False,
                 nu=(0.3, 0, 0, 0, 0, 0))
    M = P.p[PT.MRB] + P.p[PT.MA] + P.ia[PT.IA['dA0']]          # low-frequency surge mass (diagonal entry)
    M_hi = M - P.ia[PT.IA['dA0']]
    E0 = P.kinetic_energy()
    tr = drive(P, np.full(8, 1500), 20.0)
    u_inf = 0.3 * M_hi / M
    assert abs(tr['nu'][-1, 0] - u_inf) < 2e-3
    E = [P.kinetic_energy()]
    assert E[0] < E0 and abs(E[0] - 0.5 * M * u_inf ** 2) / E[0] < 0.05
    # high-frequency limit: the instantaneous response to a force is the high-frequency mass
    w = P.wrench(nu=np.zeros(6), xm=np.zeros(6))
    w2 = P.wrench(nu=[0.2, 0, 0, 0, 0, 0], xm=np.zeros(6))
    assert np.isclose(w2['tau_env'][0] - w['tau_env'][0], -P.ia[PT.IA['dA0']] * P.ia[PT.IA['beta']] * 0.2, rtol=1e-9)


def test_wall_images_conserve_energy():
    """Segment images are conservative: a frictionless vehicle gliding past a wall keeps its total kinetic energy
    (rigid + added + image fluid energy) while the image force deflects it."""
    v = no_damping(V.load('bluerov2_heavy'))
    vi = IND.apply(v, {'wall': 3.0})
    env = PL.Env(wall_drag_k=0.0)
    pool = PL.preset('pool18')
    lo, hi = pool.extent
    P = PT.Plant(vi, pool, faults=neutral(v), env=env, seed=0, pos=(4.0, float(lo[1]) + 0.45, 2.0),
                 rpy=(0, 0, 0.1), unit_spread=False, nu=(0.4, -0.05, 0, 0, 0, 0))
    E0 = P.kinetic_energy()
    Es = []
    for _ in range(150):
        P.step(np.full(8, 1500), 0.02)
        Es.append(P.kinetic_energy())
    tr = P.truth()
    assert tr['contact'].max() == 0
    assert np.max(np.abs(np.array(Es) - E0)) / E0 < 5e-3
    # the image force did something (path deviates from the no-wall glide)
    P2 = PT.Plant(vi, pool, faults=neutral(v), env=PL.Env(wall_drag_k=0.0, proximity=False), seed=0,
                  pos=(4.0, float(lo[1]) + 0.45, 2.0), rpy=(0, 0, 0.1), unit_spread=False,
                  nu=(0.4, -0.05, 0, 0, 0, 0))
    tr2 = drive(P2, np.full(8, 1500), 3.0)
    assert np.abs(tr['pos'][-1] - tr2['pos'][-1]).max() > 1e-3


def test_bank_suction_single_segment_matches_sphere_formula():
    """One segment of radius a moving parallel to a wall at distance h: suction F = 9 m_eq a^3 U^2 / (32 h^4)
    towards the wall (= 3 pi rho a^6 U^2 / (16 h^4) for m_eq = rho V / 2; Milne-Thomson 1968 §16)."""
    v = no_damping(V.load('bluerov2_heavy'))
    vi = IND.apply(v, {'wall': 1.0}, overrides={'n_seg_x': 1})
    pool = PL.preset('pool18')
    lo, hi = pool.extent
    h, U = 0.6, 0.5
    P = PT.Plant(vi, pool, faults=neutral(v), env=PL.Env(wall_drag_k=0.0), seed=0, unit_spread=False,
                 pos=(9.0, float(lo[1]) + h, 2.0))
    assert P.ia[PT.IA['nseg']] == 1
    lx, ly, lz, a, share = P.seg[0]
    hseg = h + ly                                               # wall at y = lo: segment distance
    P0 = PT.Plant(vi, pool, faults=neutral(v), env=PL.Env(wall_drag_k=0.0, proximity=False), seed=0,
                  unit_spread=False, pos=(9.0, float(lo[1]) + h, 2.0))
    F = P.wrench(nu=[U, 0, 0, 0, 0, 0])['tau_env'] - P0.wrench(nu=[U, 0, 0, 0, 0, 0])['tau_env']
    mag = P.vm[PT.VM['ma_iso']] * share
    expect = 9.0 * mag * a ** 3 * U ** 2 / (32.0 * hseg ** 4)
    assert F[1] < 0                                             # towards the wall (-y)
    assert abs(-F[1] - expect) / expect < 0.02


@pytest.mark.parametrize('name', ['owner_cat', 'bluerov2_heavy', 'remus_torpedo'])
def test_strip_reproduces_card_on_pure_axes_and_couples_them(name):
    v = V.load(name)
    P = PT.Plant(IND.apply(v, 'strip'), PL.preset('basin'), env=PL.Env(proximity=False), seed=0, unit_spread=False,
                 pos=(20, 12, 0.0 if v.surface else 1.0))
    base = P.wrench(nu=np.zeros(6))['tau_env']
    dq = v.quad_damp
    Fv = P.wrench(nu=[0, 0.3, 0, 0, 0, 0])['tau_env'] - base
    Fr = P.wrench(nu=[0, 0, 0, 0, 0, 0.4])['tau_env'] - base
    assert np.isclose(Fv[1], -dq[1] * 0.09, rtol=1e-6)
    assert np.isclose(Fr[5], -dq[5] * 0.16, rtol=1e-6)
    assert np.isclose(Fv[3], -P.ia[PT.IA['zlat']] * Fv[1], rtol=1e-9, atol=1e-12)     # heel at the area centroid
    # combined sway + yaw is not the sum of the pure-axis terms (cross-flow principle)
    Fvr = P.wrench(nu=[0, 0.3, 0, 0, 0, 0.4])['tau_env'] - base
    assert abs(Fvr[1] - (Fv[1] + Fr[1])) > 0.05 * abs(Fv[1])


def test_alternative_damping_calibrated_and_coupled():
    """Alt damping matches the card's surge force curve in least squares over 0.1-1 m/s (within 35 % pointwise),
    is not a polynomial (Re dependence) and, for a frame (kappa = 1), couples surge to the resultant speed."""
    v = V.load('bluerov2_heavy')
    P = PT.Plant(IND.apply(v, 'damping'), PL.preset('basin'), env=PL.Env(proximity=False), seed=0,
                 unit_spread=False, pos=(20, 12, 1.0))
    base = P.wrench(nu=np.zeros(6))['tau_env']
    for U in (0.2, 0.5, 0.9):
        F = (P.wrench(nu=[U, 0, 0, 0, 0, 0])['tau_env'] - base)[0]
        card = -(v.lin_damp[0, 0] * U + v.quad_damp[0] * U * U)
        assert abs(F - card) / abs(card) < 0.35
    Fu = (P.wrench(nu=[0.3, 0, 0, 0, 0, 0])['tau_env'] - base)[0]
    Fuw = (P.wrench(nu=[0.3, 0, 0.3, 0, 0, 0])['tau_env'] - base)[0]
    assert Fuw < 1.3 * Fu                                       # more surge drag with heave motion (both negative)
    # ASV: friction law with laminar-turbulent transition (C_F not monotone in Re)
    assert IND.cf_friction(2e5) > IND.cf_friction(6e5) < IND.cf_friction(2e6)


def test_jet_interaction_and_coanda():
    """Thruster 1 placed 3 D behind thruster 0 on its axis: with both at full forward, thruster 1 loses
    1 - 0.8 tanh(G tanh(2 / 1.01) / 0.8), G = 0.75^(3^(2/3)) (Dang & Laheij 2004); alone it does not. Coanda: bollard
    thrust x (1 - k_co h)."""
    v = V.load('bluerov2_heavy')
    t0, t1 = v.thrusters[0], v.thrusters[1]
    d0 = np.asarray(t0.dir, float)
    t1.dir = tuple(d0)
    t1.pos = tuple(np.asarray(t0.pos, float) - 3.0 * t0.D * d0)
    vi = IND.apply(v, 'thruster')
    vf = IND.apply(v, 'none')
    P = PT.Plant(vi, PL.preset('basin'), seed=0, unit_spread=False, pos=(20, 12, 1.0))
    Pf = PT.Plant(vf, PL.preset('basin'), seed=0, unit_spread=False, pos=(20, 12, 1.0))
    w = TH.rotor_ss(1.0, 16.0)
    rot_both = np.zeros(8)
    rot_both[:2] = w
    rot_one = np.zeros(8)
    rot_one[1] = w
    T_both = P.wrench(rotor=rot_both)['thrust'][1] / Pf.wrench(rotor=rot_both)['thrust'][1]
    T_one = P.wrench(rotor=rot_one)['thrust'][1] / Pf.wrench(rotor=rot_one)['thrust'][1]
    h1 = P.tj[1, 0]
    co = 1.0 - P.ia[PT.IA['kco']] * h1
    G = 0.75 ** (3.0 ** (2.0 / 3.0))
    assert np.isclose(T_one, co, rtol=1e-9)
    assert np.isclose(T_both, co * (1.0 - 0.8 * math.tanh(G * math.tanh(2.0 / 1.01) / 0.8)), rtol=1e-6)


def test_generated_profile_switch():
    prof = GN.profile(2003, version=2)
    pi = GN.profile(2003, version=2, truth='indep', knobs='strip,memory')
    vi = V.from_profile(pi)
    assert V.from_profile(prof).indep is None
    assert vi.indep['knobs']['memory'] == 1.0 and vi.indep['knobs']['wall'] == 0.0
    s0, s1 = GN.description(prof), GN.description(pi)            # the team's description does not change
    assert s0.mass == s1.mass and all(np.allclose(a.pos, b.pos) for a, b in zip(s0.thrusters, s1.thrusters))
    P = PT.Plant(vi, PL.preset('pool18'), seed=1, pos=(9, 6, 1.0))
    assert P.indep_info['knobs']['strip'] == 1.0
    for fam in GN.FAMILIES:                                      # every family builds with every knob
        pr = GN.profile(11, fam, truth='indep')
        PT.Plant(V.from_profile(pr), PL.preset('basin'), seed=1, pos=(20, 12, 0.0 if fam.endswith('asv') else 1.0))
