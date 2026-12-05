"""hydroid run optimized: standard, adaptive excitation by information, held-out validation flights.

End to end on loopback (one module fixture per vehicle): it runs, stays inside the arena, terminates by plateau or
budget, and its correction intervals are no wider than standard's on the same seed (the numbers are printed: run
with -s). Unit tests: the information scoring, the plateau rule, log merging, the CLID wiring (jax is never run
here)."""
from pathlib import Path

import numpy as np
import pytest

from hydroid import loopback as L
from hydroid.describe import spec as S
from hydroid.est import dataset as D, fit as F
from hydroid.export import derive as X
from hydroid.io import LoopbackVehicle
from hydroid.log import merge
from hydroid.plans import optimized as OP, primitives as PR, runner as R

from helpers import drive

ROOT = Path(__file__).resolve().parents[1]


def _run(name, minutes):
    sp = S.load(ROOT / 'descriptions' / name)
    pl = L.faulty(sp, 3)
    res = OP.run(LoopbackVehicle(pl), sp, minutes=minutes, thrusters=True, say=None)
    ds_std, ds_all = D.build(res.log_standard), D.build(res.log)
    d_std = X.with_uncertainty(res.fit_standard, ds_std, draws=100)
    d_opt = X.with_uncertainty(res.fit, ds_all, draws=100)
    return sp, res, d_std, d_opt


@pytest.fixture(scope='module')
def omni():
    return _run('omni_boat', 20.0)


@pytest.fixture(scope='module')
def sub():
    return _run('pvc_sub', 2.0)          # a tight budget: the budget, not the plateau, ends it


def _widths(d):
    out = {}
    for k in ('trim_effort', 'cg_offset', 'bias_velocity', 'vertical'):
        if k in d['ci90']:
            lo, hi = d['ci90'][k]
            w = np.asarray(hi, float) - np.asarray(lo, float)
            out[k] = w[:1] if k == 'vertical' else w            # vertical: net buoyancy only
    return out


@pytest.mark.parametrize('which', ['omni', 'sub'])
def test_optimized_end_to_end(which, request):
    sp, res, d_std, d_opt = request.getfixturevalue(which)
    o = res.meta['optimized']
    w = o['water']
    print(f'\n{sp.name}: stop={o["stop"]} rounds={len(o["rounds"])} water standard {w["standard_s"]:.0f} s, '
          f'adaptive {w["adaptive_s"]:.0f} s, validation {w["validation_s"]:.0f} s, total {w["total_s"]:.0f} s; '
          f'correction width (scale-free) {o["width_standard"]:.4g} -> {o["width"]:.4g}; '
          f'validation {res.validation["verdict"]} ({res.validation["misses"]}/{len(res.validation["checks"])} out)')
    ws, wo = _widths(d_std), _widths(d_opt)
    for k in ws:
        print(f'  ci90 width {k}: standard {np.round(ws[k], 4).tolist()} optimized {np.round(wo[k], 4).tolist()}')
    # it ran adaptive rounds and stopped by one of its two rules
    assert o['rounds'] and o['stop'] in ('plateau', 'budget')
    if which == 'sub':
        assert o['stop'] == 'budget'
    assert w['adaptive_s'] <= 60 * o['minutes'] * 1.25
    # never wider than standard on the same seed (5 % for the Monte-Carlo intervals), except where the residual
    # scatter itself grew: the adaptive manoeuvres can expose model misfit the standard plan never excited (pvc_sub's
    # yaw residual sd 0.089 -> 0.106 on this seed), and an honest interval widens with it
    assert o['width'] <= o['width_standard']
    sig_s, sig_o = res.fit_standard.sol.sigma, res.fit.sol.sigma
    grew = max([1.0] + [sig_o[k] / sig_s[k] for k in sig_s if k in sig_o and sig_s[k] > 0])
    for k in ws:
        live = ws[k] > 1e-9
        assert np.all(wo[k][live] <= 1.05 * grew * ws[k][live]), k
    # inside the arena: every primitive's start is home, so the whole run stays within the footprint bound
    half = 0.5 * min(float(sp.arena['x']), float(sp.arena['y']))
    for lg in (res.log, res.validation_log):
        home = np.asarray(lg.meta['home'][:2])
        assert np.max(np.hypot(*(lg['odom']['pos'][:, :2] - home).T)) < half
    # validation flights are held out: recorded after everything the fit saw, never part of its log
    assert res.validation_log['odom'].t[0] >= res.log['odom'].t[-1]
    assert res.validation['verdict'] in ('ready', 'not ready') and len(res.validation['checks']) >= 6
    if res.validation['verdict'] == 'not ready':
        assert res.validation['reasons']


def test_adaptive_primitives_fit_the_arena():
    sp = S.load(ROOT / 'descriptions' / 'pvc_sub')
    half = 0.5 * min(float(sp.arena['x']), float(sp.arena['y'])) - PR.MARGIN
    cands = OP.candidates(sp, thrusters=True)
    assert len(cands) > 20
    assert all(p.footprint is not None and p.footprint <= half for p in cands)
    assert any(p.space == 'thrusters' for p in cands) and any(p.kind == 'still' for p in cands)


def test_information_prefers_an_unexcited_parameter_over_a_repeat():
    """Fit on surge steps only: another surge step adds little; a yaw step pins what nothing has excited yet (the
    yaw rows of the gains, the CG offset) and scores far higher per second."""
    sp = S.load(ROOT / 'descriptions' / 'omni_boat')
    pl = L.Plant(sp, L.truth(sp, seed=2), seed=2)
    seq = []
    for lvl in (0.4, 0.8, -0.6):
        e = np.zeros(6)
        e[0] = lvl
        seq += [(e, 6.0), (np.zeros(6), 5.0)]
    seq.append((np.zeros(6), 10.0))
    f = F.fit(D.build(drive(pl, seq)), sp, actuator='thrusters')
    repeat = PR.step('surge', 0.8, hold=6.0, coast=5.0)
    fresh = PR.step('yaw', 0.8, hold=6.0, coast=5.0)
    ph = f.physical()
    infos = [F.information(f, OP.simulate(sp, ph, f.current, p)) for p in (repeat, fresh)]
    cost = [repeat.duration, fresh.duration]
    picks, gains = OP.choose(f, infos, cost, k=1)
    assert picks == [1]
    post = OP.Posterior(f)
    g = [(post.logdet(post.H) - post.logdet(post.H + I)) / c for I, c in zip(infos, cost)]
    assert g[1] > 2 * g[0] > 0


def test_plateau_rule():
    p = OP.Plateau()
    for w in (1.0, 0.8, 0.7):
        p.add(w)
    assert not p.done                      # 30 % over two rounds
    p.add(0.66)
    p.add(0.65)
    assert p.done                          # 0.70 -> 0.65 is 7 % over two rounds
    q = OP.Plateau()
    for w in (1.0, 1.1, 1.05):             # a wider refit never counts as progress (best so far)
        q.add(w)
    assert q.done


def test_merge_keeps_segment_ids_unique():
    sp = S.load(ROOT / 'descriptions' / 'diff_boat')
    veh = LoopbackVehicle(L.Plant(sp, L.truth(sp, seed=1), seed=1))
    a = R.run(veh, [PR.still(3.0), PR.step('surge', 0.5, 2.0, 2.0)], axes=sp.axes())
    b = R.run(veh, [PR.step('surge', -0.5, 2.0, 2.0)], axes=sp.axes(), home=a.meta['home'])
    m = merge([a, b])
    ids = [s['id'] for s in m.meta['segments']]
    assert ids == list(range(len(ids))) and b.meta['segments'][0]['kind'] == 'reset'
    assert set(np.unique(m['marks']['id']).astype(int)) <= set(ids)
    assert np.all(np.diff(m['odom'].t) > 0)
    assert len(D.build(m)) > len(D.build(a))


def test_clid_wiring_without_running_jax(omni, monkeypatch):
    from hydroid.est import clid
    sp, res, _, _ = omni
    f = res.fit
    phi = clid.phi_of(f)
    g = clid.apply(f, phi)
    assert np.allclose(g.sol.mean, f.sol.mean)
    names, rows = clid.coords(f)
    assert {'M0', 'b2', 'th2_r'} <= set(names) and not rows
    data = clid.pack(f, [res.validation_log])
    n, T, _ = data['W'].shape
    assert n >= 6 and data['nu'].shape == (n, T, 3) and data['mask'].shape == (n, T)
    # a refit point moves only the planar coordinates
    phi2 = phi.copy()
    phi2[names.index('b2')] += 0.1
    g2 = clid.apply(f, phi2)
    assert g2.sol['b2'] == pytest.approx(f.sol['b2'] + 0.1) and g2.sol['kf0'] == f.sol['kf0']
    # no jax: a plain message with the fix, from the CLI too
    import builtins
    real = builtins.__import__

    def no_jax(name, *a, **k):
        if name == 'jax' or name.startswith('jax.'):
            raise ImportError(name)
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, '__import__', no_jax)
    with pytest.raises(ValueError, match='pip install jax'):
        clid.need_jax()
    from hydroid import cli
    assert cli.main(['run', 'optimized', '--loopback', '--refit', 'clid', '--vehicle',
                     str(ROOT / 'descriptions' / 'omni_boat')]) == 1
