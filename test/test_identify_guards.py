"""hydroid.api.identify on logs that broke it in the adversary suite (bench/adversary.py, results/adversary): NaN
odometry, a prop + fins vehicle, a miswired vehicle with no per-thruster pulses, an axis the log never moves."""
import numpy as np
import pytest

import check_synth as CS
from hydroid import api, quality as Q
from hydroid.est import dataset as D
from hydroid.log import Log, Stream


def _mixed(sp, T=60.0, seed=0, **fault):
    t, a = CS.mixed(sp, T=T, seed=seed)
    log, _ = CS.simulate(sp, t, a, CS.true_allocation(sp, **fault), delay=0.2, seed=seed)
    return log


def _nan_windows(log, wins):
    od = log['odom']
    data = {k: np.array(v, float) for k, v in od.data.items()}
    for a, b in wins:
        m = (od.t >= a) & (od.t < b)
        data['pos'][m] = np.nan
        data['lin'][m] = np.nan
    return Log(dict(log.meta), dict(log.streams, odom=Stream(od.t.copy(), data)))


def test_nan_odometry_is_dropped_as_gaps_and_fits():
    sp = CS.boat_spec()
    wins = [(15.0, 16.0), (35.0, 36.0)]
    log = _nan_windows(_mixed(sp), wins)
    clean = D.finite(log)
    assert clean is not log and clean.meta['dropped_nonfinite']['odom'] == 2 * 50
    assert np.all(np.isfinite(clean['odom']['pos'])) and D.finite(clean) is clean
    ds = D.build(log)
    assert np.all(np.isfinite(ds.nu[ds.valid])) and not ds.valid[(ds.t > 15.2) & (ds.t < 15.8)].any()
    q = Q.label(log, sp)
    for a, b in wins:                               # the NaN seconds are gaps, never trusted
        assert all(w.label in ('suspect', 'invalid') for w in q.windows if w.t0 < b and w.t1 > a)
    res = api.identify(log, sp, actuator='thrusters', draws=5, pem=False, setup_check=False)
    assert np.all(np.isfinite(res.fit.sol.mean)) and res.card['fit']['status'] == 'ok'


def test_prop_and_fins_torpedo_fits():
    """One propeller + control surfaces: no body axis to decouple (derive.decoupling had an empty matrix)."""
    pytest.importorskip('world')
    from bench import adversary as AD, generality as G
    from world import generate as GN
    sc = AD.scenarios()['torpedo_fins']
    vs, fam, lay = sc.veh
    cfg = AD.Veh(vs, fam, lay, G.pool_for(GN.profile(vs, fam, lay, version=2)).name)
    log, *_ = AD.session(cfg, sc, 40.0, 10 * vs + 1, sc.fit_style, 'fit')
    res = api.identify(log, cfg.spec, draws=5, pem=False)
    assert np.all(np.isfinite(res.fit.sol.mean))
    assert np.allclose(res.derived['decoupling'], np.eye(6))


def test_reversed_thruster_without_pulses_is_a_setup_error(tmp_path):
    from hydroid.export import card as XC
    sp = CS.boat_spec()
    res = api.identify(_mixed(sp, sign={1: -1}), sp, actuator='thrusters', draws=5, pem=False)
    c = XC.load(XC.write(res.card, tmp_path / 'card.yaml'))           # the new sections survive the card file
    assert c['check']['ran'] and c['check']['verdicts']['FR']['verdict'] == 'reversed'
    assert c['fit']['status'] == 'setup_error' and 'fix thruster FR' in c['fit']['message']
    assert any('fix thruster FR' in w for w in c['warnings'])
    ok = api.identify(_mixed(sp), sp, actuator='thrusters', draws=5, pem=False)
    assert ok.card['fit']['status'] == 'ok' and ok.card['check']['setup_errors'] == []
    assert not any('setup error' in w for w in ok.card.get('warnings') or [])


def test_swapped_channels_without_pulses_are_a_setup_error():
    sp = CS.boat_spec()
    res = api.identify(_mixed(sp, perm=[2, 1, 0, 3]), sp, actuator='thrusters', draws=5, pem=False)
    assert res.card['fit']['status'] == 'setup_error'
    assert 'fix thruster FL' in res.card['fit']['message'] and 'fix thruster RR' in res.card['fit']['message']


def test_unexcited_axis_is_not_identified_and_falls_back_to_the_prior():
    """Surge + yaw driving only: sway never moves (< VEL_MIN of its top speed), so the card says 'not identified'
    and the EE fit's sway mass and damping are the (scaled) prior; a surge-only log (sway and yaw rows fit to ~0
    residual) fits without a singular solve."""
    from hydroid.est import excitation as EX
    sp = CS.boat_spec()
    t, a = CS.mixed(sp, T=90.0, seed=1, axes=(0, 5))
    log, _ = CS.simulate(sp, t, a, CS.true_allocation(sp), delay=0.2, seed=1)
    res = api.identify(log, sp, actuator='thrusters', draws=5, pem=False, setup_check=False)
    exc = res.card['excitation']
    assert exc['not_identified'] == ['sway'] and exc['data']['sway'] < EX.VEL_MIN <= exc['data']['surge']
    assert exc['replaced']['ee'] == {'sway': 'prior'}
    assert any(w.startswith('not identified: sway') for w in res.card['warnings'])
    raw = api.identify(log, sp, actuator='thrusters', draws=5, pem=False, setup_check=False, excitation=False)
    ds = D.build(log, labels=raw.labels)
    prior = EX._ee_prior(raw.fit, ds)
    k = EX.ee_scale(raw.fit, prior, ['surge', 'yaw'])
    for p in EX.EE_PARAMS['sway']:
        assert res.fit.sol[p] == pytest.approx(prior[p][0] * k)
    for p in EX.EE_PARAMS['surge'] + EX.EE_PARAMS['yaw']:          # excited axes keep their fitted values
        assert res.fit.sol[p] == raw.fit.sol[p]
    t, a = CS.mixed(sp, T=90.0, seed=1, axes=(0,))
    log, _ = CS.simulate(sp, t, a, CS.true_allocation(sp), delay=0.2, seed=1)
    res = api.identify(log, sp, actuator='thrusters', draws=5, pem=False, setup_check=False)
    assert set(res.card['excitation']['not_identified']) == {'sway', 'yaw'}
    assert np.all(np.isfinite(res.fit.sol.mean))
