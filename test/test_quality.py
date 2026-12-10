"""Quality labels (hydroid.quality): each kind of bad data gets its label and evidence, the labels weight both fits,
and the card carries them. Loopback data (idealised, fine for unit tests; benchmark numbers come from bench/quality.py
on the world)."""
from pathlib import Path

import numpy as np
import pytest

from hydroid import loopback as L, quality as Q
from hydroid.describe import spec as S
from hydroid.log import Recorder

from helpers import steps

DESC = Path(__file__).resolve().parents[1] / 'descriptions'


def _drive(plant, seq, dt=0.05, cut=None):
    """helpers.drive, but the plant gets zero during ``cut`` (t0, t1) while the log keeps the commands (pulses that
    never reached the thrusters)."""
    rec = Recorder()
    for i, (e, dur) in enumerate(seq):
        for _ in range(int(round(dur / dt))):
            off = cut is not None and cut[0] <= plant.t < cut[1]
            plant.send_body(np.zeros(6) if off else e)
            plant.advance(dt)
            m = plant.measure()
            if off:
                m['thrusters'] = dict(a=last_a)
            else:
                last_a = m['thrusters']['a']
            for k, v in m.items():
                rec.add(k, plant.t, **v)
            rec.add('body', plant.t, e=e)
            rec.add('marks', plant.t, id=i)
    return rec.log()


@pytest.fixture(scope='module')
def boat():
    sp = S.load(DESC / 'omni_boat')
    pl = L.Plant(sp, L.truth(sp, seed=1), seed=1)
    return sp, _drive(pl, steps(sp, reps=1))


def _win(q, t):
    return q.windows[int(np.clip(np.searchsorted([w.t0 for w in q.windows], t, side='right') - 1, 0,
                                 len(q.windows) - 1))]


def test_clean_log_is_trusted(boat):
    sp, log = boat
    q = Q.label(log, sp)
    s = q.seconds()
    assert s['suspect'] + s['invalid'] < 0.05 * sum(s.values()), q.words()
    assert s['trusted'] > 0.85 * sum(s.values()), q.words()
    assert q.meta['checks']['regression']['r2'] > 0.5
    assert np.all(q.weight_at(log['odom'].t[10:-10]) > 0)


def test_odometry_gap_is_invalid_and_cut_from_segments(boat):
    sp, log0 = boat
    log = _copy(log0)
    od = log['odom']
    keep = (od.t < 30.0) | (od.t > 31.6)
    od.t = od.t[keep]
    od.data = {k: v[keep] for k, v in od.data.items()}
    q = Q.label(log, sp)
    w = _win(q, 31.0)
    assert w.label == 'invalid' and any('odom silent' in e for e in w.evidence), w
    assert q.weight_at(np.array([31.0]))[0] == 0.0
    assert all(not (a < 31.0 < b) for a, b in q.segments())


def test_pose_jump_is_invalid(boat):
    sp, log0 = boat
    log = _copy(log0)
    od = log['odom']
    od.data['pos'] = od['pos'].copy()
    od.data['pos'][od.t >= 50.0, 0] += 1.5
    q = Q.label(log, sp)
    w = _win(q, 50.02)
    assert w.label == 'invalid' and 'reset' in w.kinds, w


def test_battery_sag_is_degraded(boat):
    sp, log0 = boat
    log = _copy(log0)
    b = log['battery']
    b.data['v'] = np.where((b.t > 60) & (b.t < 70), 13.0, np.asarray(b['v'], float))
    q = Q.label(log, sp)
    w = _win(q, 65.0)
    assert w.label == 'degraded' and 'battery' in w.kinds, w
    assert q.weight_at(np.array([65.0]))[0] == pytest.approx(Q.WEIGHT['degraded'])


def test_commands_that_never_arrive_are_suspect():
    sp = S.load(DESC / 'omni_boat')
    pl = L.Plant(sp, L.truth(sp, seed=2), seed=2)
    seq = steps(sp, reps=1)
    log = _drive(pl, seq, cut=(22.0, 28.0))         # inside the second surge hold (0.7 effort, 20-26 s)
    q = Q.label(log, sp)
    bad = [w for w in q.windows if 22.0 <= 0.5 * (w.t0 + w.t1) <= 28.0]
    info = [(w.t0, w.label, w.evidence) for w in bad]
    # steady step holds: the coast after the cut reads as a disturbance (degraded), the held push with no motion as
    # a stall (suspect); on varied driving the response gain catches it too (bench/quality.py)
    assert bad and all(w.label != 'trusted' for w in bad), info
    assert any(w.label in ('suspect', 'invalid') for w in bad), info


def test_surface_contact_for_a_sub():
    sp = S.load(DESC / 'pvc_sub')
    pl = L.Plant(sp, L.truth(sp, seed=3), seed=3)
    log = _drive(pl, steps(sp, reps=1)[:6])
    d = log['depth']
    d.data['z'] = np.where((d.t > 10) & (d.t < 14), 0.02, np.asarray(d['z'], float))
    q = Q.label(log, sp)
    w = _win(q, 12.0)
    assert w.label == 'suspect' and 'surface' in w.kinds, w


def test_segments_merge_usable_windows():
    ws = [Q.Window(0, 2, 'trusted'), Q.Window(2, 4, 'degraded'), Q.Window(4, 6, 'suspect'),
          Q.Window(6, 8, 'trusted'), Q.Window(8, 10, 'invalid'), Q.Window(10, 12, 'trusted'),
          Q.Window(12, 14, 'trusted')]
    q = Q.Labels(ws)
    assert q.segments() == [(0.0, 4.0), (6.0, 8.0), (10.0, 14.0)]
    assert q.segments(min_s=3.0) == [(0.0, 4.0), (10.0, 14.0)]
    assert q.segments(usable=('trusted',)) == [(0.0, 2.0), (6.0, 8.0), (10.0, 14.0)]
    assert np.allclose(q.weight_at([1, 3, 5, 9, 13, 20]), [1, 0.3, 0, 0, 1, 0])
    c = q.card()
    assert c['seconds']['trusted'] == 8.0 and len(c['runs']) == 3


def test_labels_weight_the_ee_fit(boat):
    from hydroid.est import dataset as D, fit as F
    sp, log = boat
    q = Q.label(log, sp)
    ones = Q.Labels(q.windows, dict(Q.WEIGHT, degraded=1.0))
    for w in ones.windows:                          # all usable, all weight 1: identical to no labels
        w.label = 'trusted'
    f0 = F.fit(D.build(log), sp, actuator='thrusters')
    f1 = F.fit(D.build(log, labels=ones), sp, actuator='thrusters')
    assert np.allclose(f0.sol.mean, f1.sol.mean, rtol=1e-6, atol=1e-9)
    half = Q.Labels([Q.Window(w.t0, w.t1, 'degraded' if i % 2 else 'trusted') for i, w in enumerate(q.windows)])
    ds = D.build(log, labels=half)
    assert set(np.unique(ds.weight)) <= {1.0, Q.WEIGHT['degraded']}
    f2 = F.fit(ds, sp, actuator='thrusters')
    assert np.all(np.isfinite(f2.sol.mean)) and not np.allclose(f0.sol.mean, f2.sol.mean)
    drop = Q.Labels([Q.Window(w.t0, w.t1, 'suspect' if 20 <= w.t0 < 40 else 'trusted') for w in q.windows])
    ds3 = D.build(log, labels=drop)
    assert not ds3.valid[(ds3.t >= 20.5) & (ds3.t < 39.5)].any()


def test_identify_card_carries_quality_and_pem_status(boat):
    from hydroid import api
    sp, log = boat
    res = api.identify(log, sp, actuator='thrusters', draws=10, pem=False)
    assert res.labels is not None and 'quality' in res.card and res.card['quality']['seconds']
    assert res.card['pem'] == dict(used=False, reason='off') and res.card['fit']['primary'] == 'ee'
    assert 'PEM not run' in res.card['fit']['primary_why']
    assert 'envelope' in res.card and res.card['envelope']['words']
    res2 = api.identify(log, sp, actuator='thrusters', draws=10, pem=False, quality=False)
    assert res2.labels is None and res2.card['quality'] == dict(skipped='quality labels off')


def test_pem_weights_scale_the_free_run_objective():
    pytest.importorskip('jax')
    from hydroid.est import pem
    from hydroid.model import six as SX
    from lab.data import owner_boat as OB
    from test_pem import _synthetic_log
    sp = OB.spec(10101)
    card = SX.Card.prior(sp)
    log, _ = _synthetic_log(card, sp, T=30.0)
    g1 = pem.build_grid(log, sp, [(0.5, 29.5)], use_imu=False)
    gw = pem.build_grid(log, sp, [(0.5, 29.5)], use_imu=False, weight=lambda t: np.full(len(t), 0.5))
    assert g1.w is None and np.allclose(gw.w[gw.valid], 0.5)
    L = pem.extend_layout(card.layout, g1, sp, multistep=True)
    ms = dict(h=3.0)
    m1, mw = pem.Model(L, sp, g1, multistep=ms), pem.Model(L, sp, gw, multistep=ms)
    th = np.asarray(L.mu, float)
    xs = m1.states(th)
    prior = 0.0                                      # theta = prior mean: the prior term is zero
    v1, vw = float(m1.ms_value(th, xs)) - prior, float(mw.ms_value(th, xs)) - prior
    assert vw == pytest.approx(0.5 * v1, rel=1e-6)


def test_api_envelope_query_words(boat):
    from hydroid import api
    sp, log = boat
    res = api.identify(log, sp, actuator='thrusters', draws=10, pem=False)
    frac, worst, words = api.check_query(res.card, log)
    assert frac < 0.2
    fast = _copy(log)
    fast['odom'].data['lin'] = fast['odom']['lin'] * 3.0
    frac2, worst2, words2 = api.check_query(res.card, fast)
    assert frac2 > frac and words2 and 'outside the fitted envelope' in words2[0]


def _copy(log):
    from hydroid.log import Log, Stream
    return Log(dict(log.meta), {n: Stream(s.t.copy(), {k: np.array(v, copy=True) for k, v in s.data.items()})
                                for n, s in log.streams.items()})


def test_identify_fits_pem_on_the_labelled_stretches(boat, tmp_path):
    """The product path (watch/_after/finish -> identify): EE warm start, PEM on the usable stretches with the label
    weights, a PEM card saved and reloaded as the warm start of the next refit."""
    pytest.importorskip('jax')
    from hydroid import api
    sp, log0 = boat
    log = _copy(log0)
    od = log['odom']                                 # a bad stretch: odometry silent 1.5 s -> invalid, cut out
    keep = (od.t < 40.0) | (od.t > 41.5)
    od.t = od.t[keep]
    od.data = {k: v[keep] for k, v in od.data.items()}
    res = api.identify(log, sp, actuator='thrusters', draws=10, pem=True, pem_kw=dict(maxiter=15))
    p = res.card['pem']
    assert p['used'] and p['segments'] >= 2 and p['fitted_s'] > 30, p
    segs = res.pem.card.info['segments']
    assert all(not (a < 40.7 < b) for a, b in segs)
    assert np.all(np.isfinite(res.pem.card.theta))
    assert res.card['fit']['primary'] in ('pem', 'ee') and res.card['fit']['primary_why']
    path = api.save_pem(res.pem, tmp_path / 'pem_card.npz')
    prev = api.load_pem(path)
    res2 = api.identify(log, sp, actuator='thrusters', draws=10, pem=True, theta0=prev, pem_kw=dict(maxiter=15))
    assert res2.card['pem']['warm'] and res2.card['pem']['used']


def _rotate_heading(log, dlt_fn):
    """A heading (compass / EKF yaw) offset: yaw + delta(t), the body twist rotated by -delta so the world velocity and
    the positions are unchanged (as bench/quality.py injects it)."""
    od = log['odom']
    dlt = dlt_fn(od.t)
    rpy, lin0 = od['rpy'].copy(), np.asarray(od['lin'], float)
    rpy[:, 2] = (rpy[:, 2] + dlt + np.pi) % (2 * np.pi) - np.pi
    c, s = np.cos(dlt), np.sin(dlt)
    lin = lin0.copy()
    lin[:, 0], lin[:, 1] = c * lin0[:, 0] + s * lin0[:, 1], -s * lin0[:, 0] + c * lin0[:, 1]
    od.data['rpy'], od.data['lin'] = rpy, lin
    return log


@pytest.fixture(scope='module')
def surge_boat():
    sp = S.load(DESC / 'omni_boat')
    pl = L.Plant(sp, L.truth(sp, seed=4), seed=4)
    seq = []
    for lvl in (0.5, 0.7, -0.6, 0.6, 0.8, -0.7):
        e = np.zeros(6)
        e[0] = lvl
        seq += [(e, 8.0), (np.zeros(6), 3.0)]
    return sp, _drive(pl, seq)


def test_heading_offset_constant_is_degraded_and_measured(surge_boat):
    sp, log0 = surge_boat
    q0 = Q.label(log0, sp)
    assert not any('heading' in w.kinds for w in q0.windows), q0.words()
    log = _rotate_heading(_copy(log0), lambda t: np.full(len(t), np.radians(35.0)))
    q = Q.label(log, sp)
    h = q.meta['checks']['heading']
    assert h['windows'] >= Q.HDG_MIN_WINDOWS and abs(h['offset_deg'] - 35.0) < 8.0, h
    hw = [w for w in q.windows if 'heading' in w.kinds]
    assert hw and all(w.kinds['heading'] == 1 for w in hw), [w.evidence for w in hw]
    assert any('heading off by ~+3' in e for w in hw for e in w.evidence)
    assert any('constant' in n for n in q.meta['notes'])


def test_heading_offset_that_varies_is_suspect(surge_boat):
    sp, log0 = surge_boat
    t_mid = 0.5 * sum(log0.span())
    log = _rotate_heading(_copy(log0), lambda t: np.where(t > t_mid, np.radians(40.0), 0.0))
    q = Q.label(log, sp)
    late = [w for w in q.windows if 'heading' in w.kinds and w.t0 > t_mid + 1.0]
    assert late and all(w.label in ('suspect', 'invalid') for w in late), [(w.t0, w.evidence) for w in late]
    assert not any('heading' in w.kinds for w in q.windows if w.t1 < t_mid - 1.0)


def test_pick_segments_caps_the_pooled_stretches(boat):
    from hydroid import api
    sp, log = boat
    t0, t1 = log.span()
    segs = [(t0 + 1.0, t0 + 50.0), (t0 + 60.0, t1 - 1.0)]
    assert api.pick_segments(log, segs, 1e9) == segs
    got = api.pick_segments(log, segs, 40.0)
    tot = sum(b - a for a, b in got)
    assert 40.0 <= tot <= 40.0 + api.PEM_PIECE_S + api.PEM_MIN_SEG_S
    assert got == sorted(got) and all(any(a >= s0 - 1e-9 and b <= s1 + 1e-9 for s0, s1 in segs) for a, b in got)
    assert all(b - a >= api.PEM_MIN_SEG_S - 1e-9 for a, b in got)
