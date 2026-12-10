"""Thruster, ESC and battery effects against hand calculations and the T200 vendor data."""
import numpy as np
import pytest

from world import battery as BA, plant as PT, pool as PL, thrusters as TH, vehicles as V


def bollard(name='bluerov2_heavy', pwm=None, secs=1.5, **kw):
    """Restrained plant (fixture): returns (plant, truth)."""
    v = V.load(name)
    kw.setdefault('unit_spread', False)
    P = PT.Plant(v, PL.preset('pool18'), seed=0, pos=(5, 5, 1.0), restrained=True, **kw)
    pwm = np.full(P.nch, 1500) if pwm is None else np.asarray(pwm)
    for _ in range(int(secs / 0.02)):
        P.step(pwm, 0.02)
    return P, P.truth()


def test_deadband_gives_zero_thrust():
    v = V.load('bluerov2_heavy')
    lo, hi = v.thrusters[0].db_lo, v.thrusters[0].db_hi
    for pw in (lo + 1, 1500, hi - 1):
        _, tr = bollard(pwm=np.full(8, int(pw)), secs=0.6)
        assert np.all(tr['thrust'] == 0.0) and np.all(tr['duty'] == 0.0)
    _, tr = bollard(pwm=np.full(8, int(hi) + 30), secs=0.6)
    assert np.all(tr['thrust'][-1] > 0.0)
    # bench law: zero inside the asymmetric band, nonzero just outside
    assert TH.bench_thrust(1484, 16.0) == 0.0 and TH.bench_thrust(1526, 16.0) > 0.0


def test_owner_boat_asymmetric_deadband():
    v = V.load('owner_cat')
    assert (v.thrusters[0].db_lo, v.thrusters[0].db_hi) == (1484.0, 1516.0)
    _, tr = bollard('owner_cat', pwm=np.full(4, 1515), secs=0.5)
    assert np.all(tr['thrust'] == 0.0)
    _, tr = bollard('owner_cat', pwm=np.full(4, 1520), secs=0.8)
    assert np.all(tr['thrust'][-1] > 0.0)


def test_reverse_is_78_percent_of_forward():
    _, f = bollard(pwm=np.full(8, 1900), secs=2.0, soc0=0.95)
    _, r = bollard(pwm=np.full(8, 1100), secs=2.0, soc0=0.95)
    ratio = -r['thrust'][-1] / f['thrust'][-1]
    assert np.allclose(ratio, TH.T200['kTr'] / TH.T200['kTf'], rtol=0.02)
    assert 0.75 < ratio.mean() < 0.80                     # T200 xlsx: 0.749-0.789


def test_voltage_scaling_matches_t200_data():
    f12, f16, f20 = (float(TH.bench_thrust(1900, v)) for v in (12, 16, 20))
    assert abs(f20 / f12 - 1.81) / 1.81 < 0.07            # xlsx: x1.81 full throttle 12 -> 20 V
    assert abs(f16 / 9.80665 - 5.25) / 5.25 < 0.02        # xlsx 16 V: 5.25 kgf
    assert abs(f12 / 9.80665 - 3.71) / 3.71 < 0.03


def test_fit_reproduces_vendor_table():
    D = TH.load_t200_table()
    if D is None:
        pytest.skip('T200 xlsx not on this machine (HYDROID_T200_XLSX)')
    m = D[:, 0] <= 16.5
    T = TH.bench_thrust(D[m, 1], D[m, 0])
    err = T - D[m, 4]
    assert np.sqrt(np.mean(err ** 2)) < 0.6 and np.abs(err).max() < 2.0
    I = TH.bench_current(D[m, 1], D[m, 0])
    assert np.sqrt(np.mean((I - D[m, 3]) ** 2)) < 0.4


def test_battery_sags_under_load_and_drifts():
    P, tr = bollard(pwm=np.full(8, 1850), secs=3.0, soc0=1.0)
    b = P.vehicle.battery
    # hand calc at the end: V = OCV(soc) - I R0 - v1 (v1 from the RC branch)
    I = tr['current'][-1]
    assert I > 60.0                                        # 8 x T200 near full throttle
    v_pred = b.ocv(tr['soc'][-2]) - I * b.R0
    assert tr['volt'][-1] < v_pred + 1e-6 and tr['volt'][-1] > v_pred - b.R1 * I - 0.05
    assert tr['volt'][0] - tr['volt'][-1] > 2.0           # sag 16.8 -> ~14 V
    assert np.all(np.diff(tr['soc'][1:]) < 0)
    # sag costs thrust: same command at the sagged voltage vs at the open-circuit voltage
    loss = 1 - TH.bench_thrust(1850, tr['volt'][-1]) / TH.bench_thrust(1850, 16.8)
    assert 0.12 < loss < 0.4


def test_battery_ocv_table():
    b = BA.Battery()
    assert abs(b.ocv(1.0) - 16.8) < 1e-9 and abs(b.ocv(0.0) - 4 * 3.27) < 1e-9
    assert np.all(np.diff(BA.OCV_CELL) > 0)


def test_dead_time_and_lag():
    v = V.load('owner_cat')
    P = PT.Plant(v, PL.preset('basin'), seed=0, pos=(10, 10, 0), restrained=True, unit_spread=False)
    P.step(np.full(4, 1500), 0.1)
    t_cmd = P.t
    for _ in range(40):
        P.step(np.full(4, 1700), 0.02)
    tr = P.truth()
    dead = v.thrusters[0].dead_time
    early = (tr['t'] > t_cmd) & (tr['t'] < t_cmd + dead - 0.01)
    late = tr['t'] > t_cmd + dead + 5 * v.thrusters[0].tau
    assert np.all(tr['thrust'][early] == 0.0)
    assert np.all(tr['thrust'][late] > 0.9 * tr['thrust'][-1])


def test_pwm_quantization():
    v = V.load('bluerov2_heavy')
    for s in v.thrusters:
        s.quant_us = 10.0
    P = PT.Plant(v, PL.preset('pool18'), seed=0, pos=(5, 5, 1), restrained=True, unit_spread=False)
    P.step(np.full(8, 1623), 0.3)
    assert np.all(P.truth()['pwm_esc'][-1] == 1620.0)
