"""Plant physics against hand calculations: hydrostatics, contact, damping, proximity, environment, determinism."""
import time

import numpy as np
import pytest

from world import faults as F, plant as PT, pool as PL, thrusters as TH, vehicles as V


def neutral_rov():
    """BlueROV2 Heavy trimmed neutral in the 997 kg/m^3 pool (B = W)."""
    v = V.load('bluerov2_heavy')
    k = v.mass * v.gravity / (997.0 * v.gravity * v.volume)
    return v, F.Faults(buoyancy_scale=k)


def drive(P, pwm, secs, dt=0.02):
    for _ in range(int(round(secs / dt))):
        P.step(pwm, dt)
    return P.truth()


def test_neutral_submerged_vehicle_stays_put():
    v, f = neutral_rov()
    P = PT.Plant(v, PL.preset('pool18'), faults=f, seed=0, pos=(9, 6, 2.0))
    tr = drive(P, np.full(8, 1500), 10.0)
    assert np.abs(tr['pos'] - tr['pos'][0]).max() < 1e-3
    assert np.abs(tr['rpy']).max() < 1e-6
    assert np.allclose(tr['f'][-1], [0, 0, -v.gravity], atol=1e-6)


def test_asv_floats_at_design_draft():
    v = V.load('owner_cat')
    P = PT.Plant(v, PL.preset('basin'), seed=0, pos=(20, 12, -0.10))       # dropped 7 cm high
    tr = drive(P, np.full(4, 1500), 20.0)
    # corpus draft 0.13 m below a waterline 0.17 m below base_link (keel at 0.30 m)
    assert abs(tr['pos'][-1, 2] - (-0.17)) < 0.003
    assert abs(tr['submerged'][-1] * P.vm[PT.VM['vol_full']] - v.mass / 997.756) < 2e-4
    assert np.abs(tr['nu'][-1]).max() < 1e-3
    # heave oscillation decayed (radiation + bottom cross-flow damping)
    assert np.abs(tr['nu'][:, 2][-200:]).max() < 1e-3


def test_asv_roll_restoring_matches_waterplane():
    """Small roll release: period from GM_T of the twin-hull waterplane (hand calc, +-15 %)."""
    v = V.load('owner_cat')
    P = PT.Plant(v, PL.preset('basin'), seed=0, pos=(20, 12, -0.17), rpy=(0.05, 0, 0))
    tr = drive(P, np.full(4, 1500), 4.0)
    roll = tr['rpy'][:, 0]
    z = np.where(np.diff(np.sign(roll)) != 0)[0]
    period = 2 * np.mean(np.diff(tr['t'][z]))
    L, B, s, T = 1.06, 0.16, 0.3302, 0.13
    vol = v.mass / 997.756
    IT = 2 * (L * B ** 3 / 12 + L * B * s ** 2)
    GM = IT / vol + T / 2 - (0.30 - v.r_g[2])
    I44 = v.inertia_cg[0, 0] + v.added_mass[3, 3]
    hand = 2 * np.pi * np.sqrt(I44 / (997.756 * 9.80665 * vol * GM))
    assert abs(period - hand) / hand < 0.15, (period, hand)


def test_wall_contact_stops_penetration():
    v = V.load('bluerov2_heavy')
    P = PT.Plant(v, PL.preset('small'), seed=0, pos=(1.5, 1.0, 1.0))
    B = TH.allocation(v.thrusters)
    f = np.linalg.pinv(B) @ np.array([80.0, 0, 0, 0, 0, 0])
    pwm = np.array([TH.pwm_for_thrust(fi, 15.0, s) for fi, s in zip(f, v.thrusters)])
    tr = drive(P, pwm, 8.0)
    half = 0.5 * v.extent[0]
    assert tr['contact'][-1] == 1.0
    assert tr['wall_dist'].min() > half * 0.7 - 0.02          # front corners within 2 cm of the wall (any yaw)
    assert abs(tr['nu'][-1, 0]) < 0.02
    # penetration of every contact point bounded
    Rm = PT._quat_R(tr['q'])
    pts = tr['pos'][:, None, :] + np.einsum('nij,cj->nci', Rm, P.cpts)
    walls = P.walls
    pen = np.max(pts[..., :2] @ walls[:, :2].T - walls[:, 2], axis=(1, 2))
    assert pen.max() < 0.02


def test_floor_contact_holds_heavy_vehicle():
    v = V.load('bluerov2_heavy')
    f = F.Faults(payload=[(1.0, (0.0, 0.0, 0.1), 0.0)])               # 1 kg lead, no volume
    P = PT.Plant(v, PL.preset('small'), faults=f, seed=0, pos=(1.5, 1.0, 1.0))
    tr = drive(P, np.full(8, 1500), 15.0)
    assert tr['contact'][-1] == 1.0
    assert abs(tr['altitude'][-1] - 0.5 * v.extent[2]) < 0.01
    assert abs(tr['nu'][-1, 2]) < 1e-3


def energy(P, tr, i):
    nu = tr['nu'][i]
    M = P.p[PT.MRB:PT.MRB + 36].reshape(6, 6) + P.p[PT.MA:PT.MA + 36].reshape(6, 6)
    R = PT._quat_R(tr['q'][i:i + 1])[0]
    W = P.mass * P.gravity
    Bf = 997.0 * P.gravity * P.vm[PT.VM['vol_full']]
    cb = np.sum(P.cols[:, :3] * (P.cols[:, 3] * P.cols[:, 4])[:, None], axis=0) / P.vm[PT.VM['vol_full']]
    zg = tr['pos'][i, 2] + (R @ P.r_g)[2]
    zb = tr['pos'][i, 2] + (R @ cb)[2]
    return 0.5 * nu @ M @ nu - W * zg + Bf * zb


def test_energy_decays_with_damping():
    v, f = neutral_rov()
    env = PL.Env(proximity=False)
    P = PT.Plant(v, PL.preset('pool18'), faults=f, env=env, seed=0, pos=(9, 6, 2.0),
                 nu=(0.5, 0.2, 0.1, 0.4, 0.3, 0.6))
    tr = drive(P, np.full(8, 1500), 6.0)
    E = np.array([energy(P, tr, i) for i in range(0, len(tr['t']), 4)])
    assert np.all(np.diff(E) <= 1e-7 * abs(E[0]) + 1e-9)
    assert E[0] - energy(P, tr, len(tr['t']) - 1) > 0.0
    assert 0.5 * tr['nu'][-1] @ tr['nu'][-1] < 0.01 * 0.5 * tr['nu'][0] @ tr['nu'][0]


def test_specific_force_and_acceleration_are_consistent():
    v = V.load('bluerov2_heavy')
    P = PT.Plant(v, PL.preset('pool18'), seed=3, pos=(9, 6, 2.0))
    g = np.random.default_rng(0)
    for _ in range(100):
        P.step(g.integers(1300, 1700, 8), 0.02)
    tr = P.truth()
    t, nu, nud = tr['t'], tr['nu'], tr['nu_dot']
    fd = (nu[2:] - nu[:-2]) / (t[2:] - t[:-2])[:, None]
    assert np.abs(fd - nud[1:-1]).max() < 0.05 * np.abs(nud).max() + 1e-3
    Rm = PT._quat_R(tr['q'])
    w, vv = nu[:, 3:], nu[:, :3]
    f = nud[:, :3] + np.cross(w, vv) - Rm[:, 2, :] * P.gravity
    assert np.allclose(f, tr['f'], atol=1e-12)


def test_near_wall_added_mass_and_suction():
    v, f = neutral_rov()
    out = {}
    for y0 in (0.40, 6.0):
        env = PL.Env(wall_drag_k=0.0)
        P = PT.Plant(v, PL.preset('pool18'), faults=f, env=env, seed=0, pos=(9, y0, 2.0), nu=(0.3, 0, 0, 0, 0, 0))
        tr = drive(P, np.full(8, 1500), 0.02)
        out[y0] = (tr['nu_dot'][0, 0], tr['nu_dot'][0, 1])
    a = (3 * v.volume * f.buoyancy_scale / (4 * np.pi)) ** (1 / 3)
    hmin = 1.2 * a
    he = 0.5 * (0.40 + hmin + np.sqrt((0.40 - hmin) ** 2 + 1e-4))
    dM = 3 / 16 * (a / he) ** 3 * np.trace(v.added_mass[:3, :3]) / 3
    m11 = v.mass + v.added_mass[0, 0]
    assert abs(out[0.40][0] / out[6.0][0] - m11 / (m11 + dM)) < 0.001
    assert out[0.40][0] / out[6.0][0] < 0.999
    assert out[0.40][1] < -1e-5 and abs(out[6.0][1]) < 1e-6        # bank suction towards the wall at y = 0


def test_waterfall_jet_pushes_vehicle():
    v, f = neutral_rov()
    pool = PL.preset('backyard')
    env = PL.Env.waterfall(pool, U0=0.3)
    P = PT.Plant(v, pool, faults=f, env=env, seed=0, pos=(4.0, 1.5, 0.15))
    tr = drive(P, np.full(8, 1500), 10.0)
    assert tr['water_n'][0, 1] > 0.05
    assert tr['pos'][-1, 1] - tr['pos'][0, 1] > 0.1


def test_tether_drag_slows_vehicle():
    v, f = neutral_rov()
    sp = []
    for teth in (None, PL.Tether(anchor=(6.0, 0.0, 0.0), length=30.0)):
        P = PT.Plant(v, PL.preset('pool18'), faults=f, env=PL.Env(tether=teth), seed=0, pos=(6, 6, 2.0),
                     unit_spread=False)
        B = TH.allocation(v.thrusters)
        fr = np.linalg.pinv(B) @ np.array([30.0, 0, 0, 0, 0, 0])
        pwm = np.array([TH.pwm_for_thrust(fi, 15.5, s) for fi, s in zip(fr, v.thrusters)])
        tr = drive(P, pwm, 10.0)
        sp.append(tr['nu'][-1, 0])
    assert sp[1] < sp[0] - 0.005


def test_waves_move_asv():
    v = V.load('owner_cat')
    env = PL.Env(waves=[PL.Wave(amp=0.03, period=1.2, heading=0.0)])
    P = PT.Plant(v, PL.preset('basin'), env=env, seed=0, pos=(20, 12, -0.17))
    tr = drive(P, np.full(4, 1500), 10.0)
    zz = tr['pos'][len(tr['t']) // 2:, 2]
    assert 0.005 < np.ptp(zz) < 0.1
    assert np.ptp(tr['surface_z']) > 0.05


def test_wind_pushes_asv_downwind():
    v = V.load('owner_cat')
    env = PL.Env(wind_mean=6.0, wind_dir=np.pi / 2, wind_gust_sd=1.0)
    P = PT.Plant(v, PL.preset('basin'), env=env, seed=0, pos=(20, 12, -0.17))
    tr = drive(P, np.full(4, 1500), 10.0)
    assert tr['pos'][-1, 1] - tr['pos'][0, 1] > 0.05


def test_ventilation_near_surface():
    """A T200 near/through the free surface loses thrust (restrained ROV at the surface vs deep): the
    ventilation law of world.thrusters at the horizontal thrusters' immersion."""
    v = V.load('bluerov2_heavy')
    s = v.thrusters[0]
    for z in (-0.05, -0.1):
        res = {}
        for zz in (1.0, z):
            P = PT.Plant(v, PL.preset('pool18'), seed=0, pos=(5, 5, zz), restrained=True, unit_spread=False)
            tr = drive(P, np.full(8, 1800), 1.0)
            res[zz] = np.abs(tr['thrust'][-1, :4]).mean()
        h = z + s.pos[2]
        on = s.vent_onset_D * s.D
        hand = s.vent_floor + (1 - s.vent_floor) * h / on if h >= 0 else s.vent_floor * (1 + 2 * h / s.D)
        assert abs(res[z] / res[1.0] - hand) < 0.02, (z, res[z] / res[1.0], hand)


def test_advance_ratio_loss():
    v = V.load('bluerov2_heavy')
    P0 = PT.Plant(v, PL.preset('pool18'), seed=0, pos=(5, 5, 1), restrained=True, unit_spread=False)
    P1 = PT.Plant(v, PL.preset('pool18'), seed=0, pos=(5, 5, 1), restrained=True, unit_spread=False,
                  env=PL.Env(current=(-0.8, 0.0, 0.0)))      # water flows aft: inflow into the forward-facing props
    t0 = drive(P0, np.full(8, 1800), 1.0)['thrust'][-1, 0]
    t1 = drive(P1, np.full(8, 1800), 1.0)['thrust'][-1, 0]
    s = v.thrusters[0]
    w = P0.truth()['rotor'][-1, 0]
    Va = 0.8 * np.asarray(s.dir)[0]
    hand = 1 - 2 * np.pi * Va / (s.J0 * s.D * w)
    assert abs(t1 / t0 - hand) < 0.05


def test_determinism_under_seed():
    def go(seed):
        v = V.load('owner_cat')
        env = PL.Env(wind_mean=3.0, wind_gust_sd=0.5)
        P = PT.Plant(v, PL.preset('basin'), env=env, seed=seed, pos=(20, 12, -0.17))
        g = np.random.default_rng(5)
        for _ in range(100):
            P.step(g.integers(1300, 1700, 4), 0.02)
        return P.truth()
    a, b, c = go(7), go(7), go(8)
    for k in a:
        assert np.array_equal(a[k], b[k]), k
    assert not np.array_equal(a['pos'], c['pos'])


def test_speed_at_least_50x_real_time():
    v = V.load('bluerov2_heavy')
    P = PT.Plant(v, PL.preset('small'), seed=0, pos=(1.5, 1.0, 1.0))
    P.step(np.full(8, 1500), 0.02)                            # compile / cache load
    g = np.random.default_rng(0)
    cmds = g.integers(1350, 1650, (1000, 8))
    t0 = time.process_time()                                  # CPU time: robust to a loaded machine
    for c in cmds:
        P.step(c, 0.02)
    factor = 20.0 / (time.process_time() - t0)
    assert factor >= 50.0, factor
