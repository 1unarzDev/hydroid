"""Faults change the wrench (and the body) exactly as specified, and compose."""
import numpy as np

from world import faults as F, plant as PT, pool as PL, vehicles as V


def bollard(faults=None, pwm=None, name='bluerov2_heavy', secs=1.2, pos=(5, 5, 1.0)):
    v = V.load(name)
    P = PT.Plant(v, PL.preset('pool18'), faults=faults, seed=0, pos=pos, restrained=True, unit_spread=False)
    pwm = np.full(P.nch, 1500) if pwm is None else np.asarray(pwm)
    for _ in range(int(secs / 0.02)):
        P.step(pwm, 0.02)
    return P, P.truth()


ONE = np.array([1750, 1500, 1500, 1500, 1500, 1500, 1500, 1500])     # thruster 0 only


def test_reversed_thruster_gives_reverse_curve_backwards():
    _, a = bollard(pwm=ONE)
    _, b = bollard(F.Faults(sign={0: -1}), pwm=ONE)
    ratio = b['thrust'][-1, 0] / a['thrust'][-1, 0]
    assert abs(ratio + 0.785) < 0.01                       # spins backwards: reverse (78 %) curve, opposite sign
    assert np.allclose(b['tau_thr'][-1], ratio * a['tau_thr'][-1], rtol=1e-6, atol=1e-9)


def test_misoriented_thruster_rotates_its_force():
    rv = (0.0, 0.0, np.deg2rad(20.0))
    _, a = bollard(pwm=ONE)
    _, b = bollard(F.Faults(rot={0: rv}), pwm=ONE)
    fa, fb = a['tau_thr'][-1, :3], b['tau_thr'][-1, :3]
    assert np.allclose(fb, F.rotvec_to_R(rv) @ fa, atol=1e-9)
    s0 = V.load('bluerov2_heavy').thrusters[0]
    p0 = np.asarray(s0.pos)
    assert np.allclose(b['tau_thr'][-1, 3:], np.cross(p0, fb) + s0.q_per_T * fb, atol=1e-9)   # arm + reaction


def test_channel_permutation_swaps_thrusters():
    perm = (1, 0, 2, 3, 4, 5, 6, 7)
    _, a = bollard(pwm=ONE)
    _, b = bollard(F.Faults(perm=perm), pwm=ONE)
    assert b['thrust'][-1, 0] == 0.0
    assert abs(b['thrust'][-1, 1] - a['thrust'][-1, 0]) < 1e-9
    assert b['pwm_esc'][-1, 1] == 1750.0


def test_dead_and_derated():
    _, a = bollard(pwm=np.full(8, 1750))
    _, b = bollard(F.Faults(derate={0: 0.65}), pwm=np.full(8, 1750))
    assert abs(b['thrust'][-1, 0] / a['thrust'][-1, 0] - 0.65) < 1e-9     # owner boat FL derate
    assert np.allclose(b['thrust'][-1, 1:], a['thrust'][-1, 1:], rtol=1e-9)
    _, c = bollard(F.Faults(dead=frozenset({2})), pwm=np.full(8, 1750))
    assert np.all(c['thrust'][:, 2] == 0.0)
    assert c['current'][-1] < a['current'][-1]                            # a dead motor draws nothing
    assert np.all(c['thrust'][-1, [0, 1, 3]] >= a['thrust'][-1, [0, 1, 3]])  # ... so the others see more volts


def test_dropout_window_goes_neutral():
    f = F.Faults(dropouts=[(1.0, 2.0, None)])
    P, tr = bollard(f, pwm=np.full(8, 1750), secs=3.5)
    t = tr['t']
    dead = PT.TH.TPI['dead_time']
    td = P.tp[0, dead]
    inwin = (t > 1.0 + 0.6) & (t < 2.0)
    h = P.h                                                # record time = step end; the ESC acts from the start
    assert np.all(tr['pwm_esc'][(t > 1.0 + h + 1e-9) & (t <= 2.0 + 1e-9)] == 1500.0)
    assert np.all(np.abs(tr['thrust'][inwin]) < 0.05 * np.abs(tr['thrust'][t < 1.0]).max())
    assert np.all(tr['thrust'][t > 2.0 + td + 0.6] > 0)


def test_cg_offset_tilts_neutral_vehicle_as_hand_calc():
    v = V.load('bluerov2_heavy')
    k = v.mass / (997.0 * v.volume)
    dy = 0.005
    BG = 0.01                                              # r_b z = -0.01, r_g z = 0
    phi = np.arctan(dy / BG)                               # equilibrium: tan(phi) = y_g / BG
    for r0, stay in ((phi, True), (0.0, False)):
        P = PT.Plant(v, PL.preset('pool18'), faults=F.Faults(buoyancy_scale=k, cg_offset=(0, dy, 0)), seed=0,
                     pos=(9, 6, 2), rpy=(r0, 0, 0))
        for _ in range(100):
            P.step(np.full(8, 1500), 0.02)
        roll = P.truth()['rpy'][:, 0]
        if stay:
            assert np.abs(roll - phi).max() < 1e-4
        else:
            assert roll.max() > 1.5 * phi * 0.9           # released level: swings past the equilibrium


def test_payload_and_buoyancy_error_change_net_heave():
    v = V.load('bluerov2_heavy')
    g = v.gravity
    for f, dn in ((F.Faults(buoyancy_scale=1.02), -0.02 * 997.0 * g * v.volume),
                  (F.Faults(payload=[(0.5, (0, 0, 0.05), 0.0002)]), 0.5 * g - 997.0 * g * 0.0002)):
        P0, a = bollard()
        P1, b = bollard(f)
        # restrained: the net vertical static force is tau_env z (buoyancy) + weight (kernel). Compare totals:
        W0, W1 = P0.mass * g, P1.mass * g
        net0 = a['tau_env'][-1, 2] + W0
        net1 = b['tau_env'][-1, 2] + W1
        assert abs((net1 - net0) - dn) < 1e-6, (net1 - net0, dn)


def test_faults_compose():
    a = F.Faults(sign={0: -1}, derate={1: 0.5}, rot={2: (0, 0, 0.1)}, perm=(1, 0, 2, 3))
    b = F.Faults(sign={0: -1, 3: -1}, derate={1: 0.8}, rot={2: (0, 0, 0.2)}, perm=(0, 2, 1, 3), dead={3})
    c = a + b
    assert c.thruster_sign(4).tolist() == [1, 1, 1, -1]
    assert np.allclose(c.thruster_gain(4), [1, 0.4, 1, 0])
    assert np.allclose(c.rot[2], (0, 0, 0.3))
    assert c.channel_of(4).tolist() == [1, 2, 0, 3]
