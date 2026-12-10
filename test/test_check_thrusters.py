"""hydroid.check: thruster effect columns and the hypothesis test, on a small exactly-known synthetic vehicle
(test/check_synth.py), from per-thruster pulses and from mixed (mixer-allocated) driving."""
import numpy as np
import pytest

import check_synth as CS
from hydroid import check


def _run(spec, src, seed=0, **fault):
    t, a = CS.pulses(spec.n, reps=1) if src == 'pulses' else CS.mixed(spec, T=60.0, seed=seed)
    log, _ = CS.simulate(spec, t, a, CS.true_allocation(spec, **fault), delay=0.3, seed=seed)
    return check.thrusters(log, spec)


@pytest.mark.parametrize('src', ['pulses', 'mixed'])
def test_healthy_boat_passes_and_delay_is_found(src):
    sp = CS.boat_spec()
    res = _run(sp, src)
    assert [v.verdict for v in res.verdicts] == ['ok'] * 4, check.words(res)
    assert all(v.posterior['ok'] > 0.9 for v in res.verdicts)
    assert abs(res.meta['fit'].delay - 0.3) <= 0.04
    assert all(abs(v.gain - 1.0) < 0.1 for v in res.verdicts)


@pytest.mark.parametrize('src', ['pulses', 'mixed'])
def test_reversed_thruster_is_named(src):
    sp = CS.boat_spec()
    res = _run(sp, src, sign={1: -1})
    v = [x.verdict for x in res.verdicts]
    assert v[1] == 'reversed' and res.verdicts[1].confidence > 0.9, check.words(res)
    assert v[0] == v[2] == v[3] == 'ok'


@pytest.mark.parametrize('src', ['pulses', 'mixed'])
def test_swapped_channels_are_found_as_a_pair(src):
    sp = CS.boat_spec()
    res = _run(sp, src, perm=[2, 1, 0, 3])
    assert res.verdicts[0].verdict == 'permuted' and res.verdicts[0].slot == 2, check.words(res)
    assert res.verdicts[2].verdict == 'permuted' and res.verdicts[2].slot == 0
    assert res.assignment == [2, 1, 0, 3]
    assert res.verdicts[1].verdict == res.verdicts[3].verdict == 'ok'


def test_dead_and_derated():
    sp = CS.boat_spec()
    res = _run(sp, 'pulses', gain={2: 0.0})
    assert res.verdicts[2].verdict == 'dead', check.words(res)
    res = _run(sp, 'mixed', gain={3: 0.5})
    assert res.verdicts[3].verdict == 'derated' and abs(res.verdicts[3].gain - 0.5) < 0.1, check.words(res)
    assert [v.verdict for v in res.verdicts[:3]] == ['ok'] * 3


def test_misoriented_thruster_from_pulses():
    sp = CS.boat_spec()
    res = _run(sp, "pulses", rot={0: (0.0, 0.0, np.radians(40))})     # ~30 deg is the limit at the calibrated floor
    assert res.verdicts[0].verdict == 'misoriented', check.words(res)
    assert [v.verdict for v in res.verdicts[1:]] == ['ok'] * 3


def test_mixed_driving_reports_the_unexcited_combination():
    """A mixer sends wrench directions only: the X boat's common mode (all four equal) is never commanded."""
    sp = CS.boat_spec()
    res = _run(sp, 'mixed')
    null = res.meta['fit'].null
    assert null.shape[0] == 1
    assert np.all(null[0] > 0) or np.all(null[0] < 0)
    assert np.all((np.abs(null[0]) > 0.3) & (np.abs(null[0]) < 0.7))


def test_submerged_six_thrusters_reversed_vertical():
    sp = CS.sub_spec()
    res = _run(sp, 'pulses', sign={4: -1})
    v = [x.verdict for x in res.verdicts]
    assert v[4] == 'reversed', check.words(res)
    assert v[:4] == ['ok'] * 4 and v[5] == 'ok', check.words(res)


def test_words_name_every_channel():
    sp = CS.boat_spec()
    res = _run(sp, 'pulses', sign={1: -1})
    w = '\n'.join(check.words(res))
    for t in sp.thrusters:
        assert t.name in w
    assert 'reversed' in w


# ---------------------------------------------------------------------------------------- joint assignment search
HEAVY_HEAVE = np.array([1.6, 1.6, 6.0, 6.0, 1.6, 1.6])     # heave and roll added inertia ~4x surge's (hover AUV)


def _run_ms(spec, src, ms, seed=0, **fault):
    t, a = CS.pulses(spec.n, reps=1) if src == 'pulses' else CS.mixed(spec, T=90.0, seed=seed)
    log, _ = CS.simulate(spec, t, a, CS.true_allocation(spec, **fault), delay=0.3, seed=seed, mass_scale=ms)
    return check.thrusters(log, spec)


@pytest.mark.parametrize('src', ['pulses', 'mixed'])
def test_cross_axis_swap_is_found(src):
    """A horizontal and a vertical channel swapped on a vehicle whose heave/roll respond 4x less than surge
    (generality seed 2045): the old single-fit Hungarian found the pair but called the healthy partner vertical
    'derated' (the swap bent the shared inertia fit)."""
    sp = CS.sub_spec()
    res = _run_ms(sp, src, HEAVY_HEAVE, perm=[4, 1, 2, 3, 0, 5])
    v = res.verdicts
    assert v[0].verdict == 'permuted' and v[0].slot == 4, check.words(res)
    assert v[4].verdict == 'permuted' and v[4].slot == 0, check.words(res)
    assert res.assignment == [4, 1, 2, 3, 0, 5]
    assert [v[j].verdict for j in (1, 2, 3, 5)] == ['ok'] * 4, check.words(res)


@pytest.mark.parametrize('src', ['pulses', 'mixed'])
def test_swap_with_a_dead_thruster(src):
    """Channel 0 drives slot 4, which is dead; channel 4 drives slot 0 (generality seed 1031): the dead one reads
    dead, its live partner permuted, and nobody else is blamed."""
    sp = CS.sub_spec()
    res = _run_ms(sp, src, HEAVY_HEAVE, perm=[4, 1, 2, 3, 0, 5], gain={4: 0.0})
    v = res.verdicts
    assert v[0].verdict == 'dead', check.words(res)
    assert v[4].verdict == 'permuted' and v[4].slot == 0, check.words(res)
    assert [v[j].verdict for j in (1, 2, 3, 5)] == ['ok'] * 4, check.words(res)


def test_unexcited_thruster_is_not_dead():
    """A channel that was never commanded: 'not enough data', never a dead or derated claim."""
    sp = CS.sub_spec()
    t, a = CS.mixed(sp, T=60.0, seed=1, axes=(0, 1, 5))           # no heave / roll commands: verticals idle
    a[:, 4] = 0.0
    log, _ = CS.simulate(sp, t, a, delay=0.3, seed=1)
    res = check.thrusters(log, sp)
    v = res.verdicts[4]
    assert v.verdict == 'inconclusive', check.words(res)
    assert 'not enough data' in v.evidence
    assert all(x.verdict not in ('dead', 'derated') for x in res.verdicts), check.words(res)


def test_mixed_thruster_classes_get_their_own_delay():
    """Vertical thrusters of another class with a longer dead time (0.6 s vs 0.15 s): each class is regressed at its
    own delay, and the healthy verticals read ok (one common delay made them look dead on generated vehicles)."""
    sp = CS.sub_spec()
    for t_ in sp.thrusters[4:]:
        t_.kf, t_.kr = 15.0, 12.0
    t, a = CS.pulses(sp.n, reps=1)
    log, _ = CS.simulate(sp, t, a, delay=np.array([0.15] * 4 + [0.6] * 2), seed=2)
    res = check.thrusters(log, sp)
    fit = res.meta['fit']
    assert np.allclose(fit.delays[:4], 0.15, atol=0.05) and np.allclose(fit.delays[4:], 0.6, atol=0.05), fit.delays
    assert [v.verdict for v in res.verdicts] == ['ok'] * 6, check.words(res)


def test_channel_pinned_at_its_limit_is_not_judged():
    """A hold loop fighting a reversed vertical pins its command at the limit most of the time (generality seeds
    1017, 2027, 1035): the column is weakly excited and read near zero. No dead/derated claim; the report says why."""
    sp = CS.sub_spec()
    t, a = CS.mixed(sp, T=90.0, seed=3)
    rng = np.random.default_rng(3)
    a[:, 5] = np.where(rng.random(len(t)) < 0.85, -1.0, a[:, 5])       # pinned 85 % of the time
    log, _ = CS.simulate(sp, t, a, CS.true_allocation(sp, sign={5: -1}), delay=0.3, seed=3)
    res = check.thrusters(log, sp)
    v = res.verdicts[5]
    assert v.verdict in ('inconclusive', 'reversed'), check.words(res)
    if v.verdict == 'inconclusive':
        assert 'pinned at its limit' in v.evidence
    assert all(x.verdict not in ('dead', 'derated') for x in res.verdicts), check.words(res)


# ------------------------------------------------------------------------- conservative permutation verdicts
def test_swap_in_a_run_dominated_by_other_faults_is_only_possible():
    """'Permuted' makes a team rewire. When most of the other channels are faulty, the model is failing broadly
    and a rewiring is cheap to buy (manual-driving false swaps on the detection bench): report a possible swap
    and ask for single-thruster pulses instead, and keep the described wiring."""
    sp = CS.sub_spec()
    t, a = CS.pulses(sp.n, reps=1)
    A = CS.true_allocation(sp, perm=[1, 0, 2, 3, 4, 5], gain={2: 0.5, 3: 0.5}, sign={4: -1})
    log, _ = CS.simulate(sp, t, a, A, delay=0.3, seed=0)
    res = check.thrusters(log, sp)
    v = res.verdicts
    assert v[0].verdict == v[1].verdict == 'inconclusive', check.words(res)
    assert 'possible swap of H1<->H2' in v[0].evidence and 'pulse each on its own' in v[0].evidence
    assert res.assignment == list(range(6))
    assert res.meta['perm_gate']['demoted'] and res.meta['perm_gate']['raw'][:2] == ['permuted'] * 2
    assert [x.verdict for x in v[2:]] == ['derated', 'derated', 'reversed', 'ok'], check.words(res)
    assert 'possible swap' in '\n'.join(check.words(res))
    hl = check.health(log, sp, res=res)            # the pair still counts against judging dropouts on this model
    assert {'H1', 'H2'} <= set(hl.meta['dropouts_skipped'])


def test_permutation_needs_a_margin_that_scales_with_the_misfit():
    """The gate itself: a clean swap is kept; the same verdicts with a margin under PERM_MARGIN x dispersion, or
    with a residual dispersion that swallows the margin, are demoted to a possible swap."""
    import copy
    from types import SimpleNamespace as NS
    from hydroid.check import hypotheses as H
    sp = CS.boat_spec()
    res = _run(sp, 'pulses', perm=[2, 1, 0, 3])
    cx = NS(n=4, rows=res.meta['fit'].rows)
    dof = len(cx.rows) * 4 - 4 - len(cx.rows)
    perm = [2, 1, 0, 3]
    g = H._perm_gate(copy.deepcopy(res.verdicts), perm, 3 * H.PERM_MARGIN, {'chi2': dof}, cx, sp)
    assert not g['demoted'] and g['phi'] == 1.0
    vs = copy.deepcopy(res.verdicts)
    g = H._perm_gate(vs, perm, 0.5 * H.PERM_MARGIN, {'chi2': dof}, cx, sp)
    assert g['demoted'] and vs[0].verdict == vs[2].verdict == 'inconclusive' and vs[0].slot is None
    assert 'possible swap of FL<->RR' in vs[0].evidence
    vs = copy.deepcopy(res.verdicts)
    g = H._perm_gate(vs, perm, 3 * H.PERM_MARGIN, {'chi2': 4 * dof}, cx, sp)     # 4x misfit: margin not enough
    assert g['demoted'] and abs(g['phi'] - 4.0) < 1e-9 and vs[0].verdict == 'inconclusive'


# ---------------------------------------------------------------------------- speed-dependent thrust, heading
def _fast_boat(seed=1, straight=False, **kw):
    """Manual-like driving at speed; ``straight`` interleaves straight surge runs (as real manual logs have)."""
    sp = CS.boat_spec()
    t, a = CS.mixed(sp, T=120.0, seed=seed, level=0.6)
    if straight:
        blocks = []
        for k in range(4):
            blocks.append(CS.mixed(sp, T=25.0, seed=seed + 10 * k, level=0.6)[1])
            blocks.append(CS.mixed(sp, T=20.0, seed=seed + 10 * k + 5, level=0.6, axes=(0,))[1])
        a = np.vstack(blocks)
        t = np.arange(len(a)) * 0.02
    log, tr = CS.simulate(sp, t, a, delay=0.3, seed=seed, mass_scale=0.8, **kw)
    return sp, log, tr


def test_heading_offset_of_the_velocity_is_measured_and_removed():
    """A compass 36 deg off rotates the estimator's body velocity: the IMU accelerations do not see it, so the
    offset is measured on the straight runs and the velocity de-rotated; verdicts stay ok and the report names it."""
    sp, log, _ = _fast_boat(straight=True, vel_yaw_err=np.radians(36))
    res = check.thrusters(log, sp)
    f = res.meta['fit']
    assert abs(np.degrees(f.yaw_offset) - 36) <= 4, np.degrees(f.yaw_offset)
    assert [v.verdict for v in res.verdicts] == ['ok'] * 4, check.words(res)
    assert 'heading offset +3' in '\n'.join(check.words(res))
    sp, log, _ = _fast_boat(straight=True)
    assert abs(np.degrees(check.thrusters(log, sp).meta['fit'].yaw_offset)) < 3


def test_drifting_odometry_heading_is_a_setup_finding():
    """The owner's boat 11-28: pure-surge sideslip of the logged twist drifted +37 .. -21 deg over the session (and
    about -140 deg on other days). Offsets from the straight runs follow it at any angle, the report calls the odometry heading
    unreliable (a setup finding), and the thrusters still read ok."""
    drift = lambda t: np.radians(37.0 - 58.0 * t / 180.0 + (t > 135.0) * -100.0)     # noqa: E731
    sp, log, _ = _fast_boat(straight=True, vel_yaw_err=drift)
    res = check.thrusters(log, sp)
    hd = res.meta['fit'].meta['heading']
    good = hd['conc'] > 0.5
    truth = np.degrees(drift(hd['t'][good]))
    err = (np.degrees(hd['psi'][good]) - truth + 180) % 360 - 180
    assert np.median(np.abs(err)) < 6, err
    assert hd['spread_deg'] > 100
    assert 'odometry heading unreliable' in '\n'.join(check.words(res))
    assert [v.verdict for v in res.verdicts] == ['ok'] * 4, check.words(res)


def test_inflow_loss_is_modelled_when_asked_and_the_data_ask_for_it():
    """Thrust falls with inflow along the axis (linear K_T(J); reverse loses faster here): at 0.7-1.1 m/s the
    static model reads the reverse-driven front pair low. The profiled inflow term finds the loss and brings the
    gains back to the thruster at rest; slow pulses keep the static model."""
    from hydroid.check.columns import INFLOW_GRID
    sp, log, _ = _fast_boat(inflow_v0=(4.0, 1.2))
    st = check.thrusters(log, sp, profile_flow=False)
    fl = check.thrusters(log, sp, inflow_grid=INFLOW_GRID)        # opt-in (off by default, see columns.INFLOW_V0)
    f = fl.meta['fit']
    assert np.isfinite(f.inflow[1]) and f.inflow[1] <= 2.5, f.inflow
    err = lambda r: max(abs(v.gain - 1.0) for v in r.verdicts)
    assert err(fl) < err(st) and err(fl) < 0.08, (check.words(st), check.words(fl))
    assert 'inflow' in '\n'.join(check.words(fl))
    t, a = CS.pulses(sp.n, reps=1)
    log, _ = CS.simulate(sp, t, a, delay=0.3, seed=0)
    assert not np.isfinite(check.thrusters(log, sp, inflow_grid=INFLOW_GRID).meta['fit'].inflow).any()
    sp, log, _ = _fast_boat(inflow_v0=(4.0, 1.2))
    assert not np.isfinite(check.thrusters(log, sp).meta['fit'].inflow).any()            # default: off


def test_verdict_that_depends_on_speed_is_not_issued():
    """A thruster that loses thrust only in the fast stretches (owner's boat 11-28: verdicts flipped between slow
    and fast driving): all data read 'derated', the low-speed samples 'ok', so the channel is not judged and the
    report says why; the healthy channels read ok."""
    sp = CS.boat_spec()
    t1, a1 = CS.mixed(sp, T=120.0, seed=1, level=0.15)
    _, a2 = CS.mixed(sp, T=90.0, seed=11, level=0.7)
    a = np.vstack([a1, a2])
    t = np.arange(len(a)) * 0.02
    g = lambda tt: np.array([0.45 if tt > 120.0 else 1.0, 1.0, 1.0, 1.0])      # noqa: E731
    log, _ = CS.simulate(sp, t, a, delay=0.3, seed=1, mass_scale=3.0, gain_t=g)
    res = check.thrusters(log, sp)
    sp_ = res.meta['speed']
    assert sp_['split'] and sp_['all'][0] == 'derated' and sp_['slow'][0] == 'ok', sp_
    v = res.verdicts
    assert v[0].verdict == 'inconclusive' and 'depends on speed' in v[0].evidence, check.words(res)
    assert [x.verdict for x in v[1:]] == ['ok'] * 3, check.words(res)
    w = '\n'.join(check.words(res))
    assert 'FL: depends on speed' in w and 'cross-checked on the low-speed data' in w
