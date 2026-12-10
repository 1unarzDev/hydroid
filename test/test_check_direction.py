"""hydroid.check v3 items: the direction (misorientation) test, the reasons on inconclusive verdicts, the pool-fixed
external force term, and the heading-vs-integrated-gyro consistency check (synthetic vehicle, test/check_synth.py)."""
import numpy as np
import pytest

import check_synth as CS
from hydroid import check
from hydroid.check import kinematic as K


def _mixed(spec, seed, **kw):
    t, a = CS.mixed(spec, T=60.0, seed=seed)
    fault = {k: kw.pop(k) for k in ('rot', 'gain', 'sign', 'perm') if k in kw}
    log, tr = CS.simulate(spec, t, a, CS.true_allocation(spec, **fault), delay=0.3, seed=seed, **kw)
    return check.thrusters(log, spec), tr


@pytest.mark.parametrize('deg,seed', [(30, 0), (30, 1), (45, 0), (45, 1)])
def test_misorientation_under_mixed_driving_is_named_and_not_its_partner(deg, seed):
    """A yaw misalignment under mixer-allocated driving: at 30 deg the joint test's floor hid it and the direction
    test overrules its 'ok'; at 45 deg it confirms the joint 'misoriented'. The rotation bends the shared inertia
    fit, so its partners looked rotated too before the greedy re-judging; the partner is never named, and the
    external-force alternative does not absorb it."""
    sp = CS.boat_spec()
    res, _ = _mixed(sp, seed, rot={0: (0.0, 0.0, np.radians(deg))})
    v = [x.verdict for x in res.verdicts]
    assert v[0] == 'misoriented', check.words(res)
    assert deg - 15 <= res.verdicts[0].angle_deg <= deg + 15
    assert all(x != 'misoriented' for x in v[1:]), check.words(res)
    assert res.meta['external_check']['demoted'] == []


def test_healthy_mixed_boat_has_no_direction_claim():
    sp = CS.boat_spec()
    for seed in (0, 1, 2):
        res, _ = _mixed(sp, seed)
        assert [x.verdict for x in res.verdicts] == ['ok'] * 4, check.words(res)
        assert not any(m['found'] for m in res.meta['rot'])


def test_inconclusive_carries_a_reason():
    """A never-commanded channel: inconclusive with reason 'weak_excitation', worded 'not enough data'."""
    sp = CS.boat_spec()
    t, a = CS.mixed(sp, T=60.0, seed=0)
    a = a.copy()
    a[:, 2] = 0.0
    log, _ = CS.simulate(sp, t, a, delay=0.3, seed=0)
    res = check.thrusters(log, sp)
    v = res.verdicts[2]
    assert v.verdict == 'inconclusive' and v.reason == 'weak_excitation'
    assert check.REASONS['weak_excitation'] in check.words(res)[-2]
    assert all(x.reason == '' for x in res.verdicts if x.verdict != 'inconclusive')


def test_pool_fixed_force_is_modelled_and_not_blamed_on_thrusters():
    """A spring-like pool-fixed force (a taut tether to a point in the pool): the column fit takes it into the
    nuisance (body components of the world position and heading) and every thruster stays ok; with no such force the
    terms are not used."""
    sp = CS.boat_spec()
    res, _ = _mixed(sp, 1, ext_force=lambda pos, R: -60.0 * np.r_[pos[:2] - 5.0, 0.0])
    ext = res.meta['fit'].meta['external']
    assert ext['applied'] and ext['gain'] > 0.5
    assert [x.verdict for x in res.verdicts] == ['ok'] * 4, check.words(res)
    res0, _ = _mixed(sp, 1)
    assert not res0.meta['fit'].meta['external']['applied']


def test_heading_wander_against_the_gyro_is_flagged_without_position():
    """Compass distortion (odometry yaw bent by a position-dependent field) shows as heading-vs-integrated-gyro
    wander within 20 s windows; a clean heading does not."""
    sp = CS.sub_spec()
    t, a = CS.mixed(sp, T=90.0, seed=5, level=0.5)
    out = {}
    for amp in (0.0, 0.3):
        log, _ = CS.simulate(sp, t, a, seed=5,
                             heading_bump=lambda x, y: amp * np.sin(1.5 * (x - 5)) * np.cos(1.5 * (y - 5)))
        it = check.sensors(log, sp).get('heading vs integrated gyro')
        assert it is not None
        out[amp] = it
    assert not out[0.0].flag and out[0.0].value < K.HCONS_DEG
    assert out[0.3].flag and out[0.3].value > 2 * K.HCONS_DEG


def test_a_rotation_an_external_force_explains_is_not_judged():
    """check.external_check: a 'misoriented' channel that reads otherwise once the pool-fixed force is in the model
    (and whose rotation no longer shows there) becomes inconclusive with reason 'external_force'; one whose rotation
    survives is kept."""
    import copy
    sp = CS.boat_spec()
    res, _ = _mixed(sp, 0)
    for j in (0, 1):
        res.verdicts[j].verdict = 'misoriented'
    alt = copy.deepcopy(res)
    alt.verdicts[0].verdict = alt.verdicts[1].verdict = 'ok'
    alt.meta['rot'] = [dict(m, lam=(0.5 if m['j'] == 0 else 100.0)) for m in res.meta['rot']]
    check.external_check(res, lambda: alt)
    assert res.verdicts[0].verdict == 'inconclusive' and res.verdicts[0].reason == 'external_force'
    assert check.REASONS['external_force'] in res.verdicts[0].evidence
    assert res.verdicts[1].verdict == 'misoriented'
    assert res.meta['external_check']['demoted'] == [0]


def test_leaning_rotation_is_said_not_judged():
    """A rotation the direction test leans to but cannot claim (chi2 between the confirming and the overruling bar)
    leaves the verdict 'ok' and says 'may be rotated' in the evidence."""
    from hydroid.check import hypotheses as H
    sp = CS.boat_spec()
    lr = H.ROT_LR
    try:
        H.ROT_LR = 1e9                  # no claim possible: the 30 deg rotation (chi2 ~60) can only lean
        res, _ = _mixed(sp, 0, rot={0: (0.0, 0.0, np.radians(30))})
    finally:
        H.ROT_LR = lr
    v = res.verdicts[0]
    assert v.verdict == 'ok' and v.reason == '' and 'may be rotated' in v.evidence, v.evidence
    assert [m['leans'] for m in res.meta['rot'] if m['j'] == 0] == [True]
