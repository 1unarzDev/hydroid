"""hydroid.plans.loop: the outer loop (next manoeuvre by expected task-loss reduction, pool safety, termination).

Unit tests of each piece on known numbers, and one short end-to-end run on the loopback plant (it runs, stays inside
the arena, and stops by 'ready' or the budget)."""
from pathlib import Path

import numpy as np
import pytest

from hydroid import loopback as L
from hydroid.describe import spec as S
from hydroid.io import LoopbackVehicle
from hydroid.log import Log, Stream
from hydroid.plans import loop as LP, primitives as PR

ROOT = Path(__file__).resolve().parents[1]


def _task(**kw):
    d = dict(axes=('surge',), amp={'surge': 2.0}, tol={'surge': 0.2}, speed={'surge': 0.6}, kind='track',
             duration=40.0, sensor_delay=0.1)
    d.update(kw)
    return LP.Task(**d)


PHI = np.array([0.4, 0.05, 0.6, 0.2])        # m_e, d1_e, d2_e, tau (effort units)


def test_closed_loop_mismatch_costs_more():
    t = _task()
    exact = LP.closed_loop(t, 'surge', PHI, PHI[None])[0]
    wrong = PHI.copy()
    wrong[2] *= 3.0                             # true quadratic drag 3x the design: feed-forward short at speed
    slower = PHI.copy()
    slower[3] = 0.6                             # true delay 3x the design: the bandwidth is too high for it
    J = LP.closed_loop(t, 'surge', PHI, np.array([wrong, slower]))
    assert exact < 0.05
    assert J[0] > 2 * exact and J[1] > 2 * exact


def test_margins_and_bandwidth():
    pm, gm = LP.margins(1.0, 0.0, 1.0, 0.0, 2.0, 0.0)         # PD on a double integrator, no delay: PM ~ 76 deg
    assert 70 < pm < 80 and gm == np.inf
    w_fast = LP._w_margin(1.0, 0.1, 0.05)
    w_slow = LP._w_margin(1.0, 0.1, 0.4)
    assert w_fast > 2 * w_slow                 # the delay bounds the bandwidth


def test_open_loop_steady_speed():
    u = np.full(int(60 / LP.DT_SIM), 0.5)
    v, path = LP.open_loop(PHI[None], u)
    assert abs(v[0, -1] - LP._steady_speed(PHI, 0.5)) < 0.01
    assert path[0] > v[0, -1] * 50              # includes the coast to rest


def test_two_speeds_separate_linear_and_quadratic_drag():
    """One steady speed cannot tell d1 from d2 (their information is nearly singular); a two-speed staircase can."""
    one = PR.step('surge', 0.5, hold=20.0, coast=1.0)
    two = LP.steady('surge', (0.3, 0.9), (20.0, 20.0), 1.0)
    I1 = LP.information(one, 'surge', PHI, 0.03)[1:3, 1:3]
    I2 = LP.information(two, 'surge', PHI, 0.03)[1:3, 1:3]
    c1 = np.linalg.cond(I1)
    c2 = np.linalg.cond(I2)
    assert c2 < c1 / 5


def test_arena_radius_and_limits():
    small = LP.Arena(np.array([[0, 0], [3, 0], [3, 2], [0, 2]], float), np.array([1.5, 1.0]), margin=0.6)
    assert abs(small.radius() - 0.4) < 1e-9
    t = _task()
    phi = {'surge': PHI}
    pess = LP.pessimistic_sets(phi, {})
    assert LP.shrink_to_arena(PR.step('surge', 1.0, hold=10.0, coast=5.0), pess, t, small) is None
    info, notes = LP.arena_limits(t, phi, pess, small)
    assert not info['surge']['two_speeds'] and any('surge' in n for n in notes)
    big = LP.Arena(np.array([[0, 0], [40, 0], [40, 25], [0, 25]], float), np.array([20.0, 12.5]), margin=0.6)
    info, _ = LP.arena_limits(t, phi, pess, big)
    assert info['surge']['two_speeds']


def test_still_always_fits_and_footprint_grows_with_thrust():
    t = _task()
    phi = {'surge': PHI}
    tiny = LP.Arena(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float), np.array([0.5, 0.5]), margin=0.4)
    assert LP.shrink_to_arena(PR.still(10.0), LP.pessimistic_sets(phi, {}), t, tiny) is not None
    p = PR.step('surge', 0.6, hold=4.0, coast=3.0)
    a, _ = LP.footprint(p, {'surge': PHI[None]}, t, tiny)
    strong = PHI.copy()
    strong[:3] /= 1.4
    b, _ = LP.footprint(p, {'surge': strong[None]}, t, tiny)
    assert b > a


def test_task_hessian_psd():
    H = LP.task_hessian(_task(), 'surge', PHI, 0.2 * PHI)
    assert np.all(np.linalg.eigvalsh(H) >= -1e-12)
    assert H[2, 2] > 0                          # the quadratic drag matters at 0.6 m/s


def test_calibration_scale_finite_sample():
    cal = [dict(e_pos=float(r), r_pos=1.0) for r in np.arange(1, 11)]
    assert LP.calibration_scale(cal) == 10.0    # ceil(11 * 0.9) = 10th of 10
    assert LP.calibration_scale(cal[:3]) is None


def test_check_validation():
    w = [dict(e_pos=0.1, r_pos=0.05)] * 8 + [dict(e_pos=1.0, r_pos=0.05)] * 2
    assert LP.check_validation(w, 3.0)['ok']
    assert not LP.check_validation(w, 1.0)['ok']


def _log(t0, n=50):
    t = t0 + np.arange(n) * 0.1
    return Log({'segments': [dict(id=0, kind='still', t0=float(t[0]), t1=float(t[-1]))]},
               {'odom': Stream(t, {'pos': np.zeros((n, 3)), 't_rx': t + 0.05})})


def test_chain_shifts_sessions():
    m = LP.chain([_log(0.0), _log(0.0)])
    t = m['odom'].t
    assert np.all(np.diff(t) > 0)
    (a0, b0), (a1, b1) = m.meta['sessions']
    assert a1 >= b0 + 5.0 - 1e-9
    assert np.allclose(m['odom']['t_rx'] - t, 0.05)


def test_hybrid_flies_the_fixed_list_once_then_designs():
    prims = [PR.step('surge', 0.5, 4.0, 4.0), PR.step('surge', -0.5, 4.0, 4.0)]
    h = LP.Hybrid(prims, batch_s=30.0)
    h.adaptive.next = lambda st: ['designed']
    assert len(h.first(None)) == 2 and h.next(None) == ['designed']


def test_fixed_cycles():
    prims = [PR.step('surge', 0.5, 4.0, 4.0), PR.step('surge', -0.5, 4.0, 4.0)]
    f = LP.Fixed(prims, batch_s=30.0)
    a, b = f.next(None), f.next(None)
    assert len(a) == 2 and len(b) == 2 and b[0].level == 0.5


def test_loop_end_to_end_loopback():
    sp = S.load(ROOT / 'descriptions' / 'omni_boat')
    veh = LoopbackVehicle(L.faulty(sp, 3))
    task = LP.Task(axes=('surge', 'sway', 'yaw'), amp={'surge': 2.0, 'sway': 1.0, 'yaw': 0.6},
                   speed={'surge': 0.6, 'sway': 0.3, 'yaw': 0.4}, tol={'surge': 0.2, 'sway': 0.2, 'yaw': 0.1},
                   duration=40.0, sensor_delay=0.1)
    arena = LP.Arena(np.array([[-10, -6], [10, -6], [10, 6], [-10, 6]], float), np.zeros(2))
    res = LP.run(LP.vehicle_executor(veh, sp), sp, task, arena, budget_s=400, check=False, say=None)
    assert res.stop in ('ready', 'budget', 'nothing left')
    assert res.pool_s <= 400 + 150              # one batch may overrun the remaining budget on a real vehicle
    od = res.log['odom']['pos']
    assert np.max(np.abs(od[:, 0])) < 10 and np.max(np.abs(od[:, 1])) < 6
    assert res.rounds and 'agree' in res.rounds[0]
    assert all(r['model_used'] in ('prior', res.rounds[0]['model']) for r in res.rounds)
    if len(res.rounds) > 1:
        assert any('heldout_fit_prior' in r for r in res.rounds[1:])


def test_seed_set_sized_to_small_pool():
    """The adaptive seed set is shrunk on the description's prior before any data: in a 3x2 m pool no seed
    manoeuvre's pessimistic path leaves the walls-minus-margin."""
    sp = S.load(ROOT / 'descriptions' / 'omni_boat')
    em = LP.description_effort_map(sp)
    task = _task(axes=('surge', 'sway', 'yaw'), amp={'surge': 0.5, 'sway': 0.5, 'yaw': 0.5},
                 tol={'surge': 0.2, 'sway': 0.2, 'yaw': 0.1}, speed={'surge': 0.2, 'sway': 0.2, 'yaw': 0.3})
    small = LP.Arena(np.array([[0, 0], [3, 0], [3, 2], [0, 2]], float), np.array([1.5, 1.0]), margin=0.5)
    st = LP.State(task, small, sp, 600.0)
    st.prior = LP.Belief.prior(sp, em, task.axes)
    seed = LP.Adaptive().first(st)
    pess = LP.pessimistic_sets(st.prior.phi(), {})
    for p in seed:
        if p.kind != 'still':
            assert LP.footprint(p, pess, task, small)[0] <= small.radius() + 1e-9


def test_jackknife_blocks_split_long_segments():
    from types import SimpleNamespace
    t = np.arange(0, 100, 0.05)
    ds = SimpleNamespace(t=t, seg=np.where(t < 70, 0, 1))
    b = LP.blocks(ds, 20.0)
    assert len(np.unique(b)) == 4 + 2          # 70 s -> 4 blocks, 30 s -> 2


def test_parameter_scale_sees_bias_below_the_floor():
    """Errors the odometry floor explains give no parameter inflation; a consistent bias far outside a narrow
    parameter band does, although the floored kappa of (b) stays small."""
    quiet = [dict(e_pos=0.015, r_pos=LP.R_FLOOR, r_raw_pos=0.001, e_yaw=0.01, r_raw_yaw=0.001)] * 10
    assert LP.parameter_scale(quiet) == 0.0
    biased = [dict(e_pos=0.05, r_pos=LP.R_FLOOR, r_raw_pos=0.002, e_yaw=0.0, r_raw_yaw=0.001)] * 10
    assert LP.calibration_scale(biased) == pytest.approx(2.5)
    assert LP.parameter_scale(biased) == pytest.approx(15.0)


def test_closed_loop_flight_gates_ready():
    """(d): with a fly_task that never meets the tolerance the loop never says 'ready', and each attempt is charged."""
    sp = S.load(ROOT / 'descriptions' / 'omni_boat')
    veh = LoopbackVehicle(L.faulty(sp, 3))
    task = LP.Task(axes=('surge', 'yaw'), amp={'surge': 2.0, 'yaw': 0.6}, speed={'surge': 0.6, 'yaw': 0.4},
                   tol={'surge': 0.3, 'yaw': 0.2}, duration=40.0, sensor_delay=0.1)
    arena = LP.Arena(np.array([[-10, -6], [10, -6], [10, 6], [-10, 6]], float), np.zeros(2))
    calls = []

    def fly(belief):
        calls.append(belief)
        return dict(ok=False, seconds=30.0, err=1.0)
    res = LP.run(LP.vehicle_executor(veh, sp), sp, task, arena, budget_s=400, check=False, say=None, fly_task=fly)
    assert res.verdict != 'ready'
    assert all(r['d']['ok'] is False for r in res.rounds if 'd' in r)
    nd, nc = len([r for r in res.rounds if 'd' in r]), len([r for r in res.rounds if 'd_current' in r])
    assert nd + nc == len(calls) and nc <= 1                 # current gains (fly_task(None)) fly at most once
    assert sum(c is None for c in calls) == nc
    if calls:
        assert res.gains == 'current'                        # no retuned flight beat them: the team keeps its gains
    if calls:
        assert 'closed-loop' in res.reason


def test_why_not_names_the_blocking_criterion():
    """Not-ready reasons: repeated closed-loop misses that more data does not move read as out of reach; improving
    misses as 'more pool time may help'; a check flag and model disagreement are named; ready has no reason."""
    d = lambda e: dict(ok=False, err=e, tol=0.3, seconds=60.0)          # noqa: E731
    flat = [dict(d=d(1.2)), dict(d=d(1.1)), dict(d=d(1.25))]
    assert 'out of reach' in LP.why_not(flat, 'budget')
    tether = flat[:-1] + [dict(d=d(1.25), check=[dict(name='T3', verdict='inconclusive', reason='unexplained')])]
    assert 'T3' in LP.why_not(tether, 'budget') and 'external force' in LP.why_not(tether, 'budget')
    better = [dict(d=dict(ok=False, captured=2, goals=6)), dict(d=dict(ok=False, captured=5, goals=6))]
    assert 'still improving' in LP.why_not(better, 'budget')
    fl = [dict(index=1, name='FR', verdict='reversed', confidence=0.99, evidence='gain -0.8')]
    assert 'reversed' in LP.why_not([dict(flags=fl)], 'nothing left')
    assert LP.why_not([dict(flags=fl, pool_s=130.0)], 'setup').startswith('fix thruster FR (reversed)')
    ag = {'surge': dict(ok=False, spread=0.9), 'yaw': dict(ok=True, spread=0.1)}
    assert 'disagree' in LP.why_not([dict(agree=ag)], 'budget') and 'surge' in LP.why_not([dict(agree=ag)], 'budget')
    assert 'no pool time' in LP.why_not([dict(b=dict(ok=True, n=10, inside=1.0))], 'budget')
    assert LP.why_not(flat, 'ready') == ''


def test_setup_flag_stops_the_loop_on_the_first_batch(monkeypatch):
    """(c) runs on every batch from the first; an actionable flag stops the loop with 'fix thruster X (reason)'."""
    sp = S.load(ROOT / 'descriptions' / 'omni_boat')
    veh = LoopbackVehicle(L.faulty(sp, 3))
    fl = [dict(index=0, name=sp.thrusters[0].name, verdict='reversed', confidence=0.97, evidence='gain -0.8 +- 0.1')]
    monkeypatch.setattr(LP, 'misconfiguration', lambda log, spec: (fl, '', fl))
    task = _task(axes=('surge', 'yaw'), amp={'surge': 2.0, 'yaw': 0.6}, speed={'surge': 0.6, 'yaw': 0.4},
                 tol={'surge': 0.3, 'yaw': 0.2})
    arena = LP.Arena(np.array([[-10, -6], [10, -6], [10, 6], [-10, 6]], float), np.zeros(2))
    res = LP.run(LP.vehicle_executor(veh, sp), sp, task, arena, budget_s=400, say=None)
    assert res.stop == 'setup' and len(res.rounds) == 1
    assert res.verdict == f'fix thruster {sp.thrusters[0].name} (reversed)'


def test_actionable_ignores_inconclusive_evidence():
    from types import SimpleNamespace as N
    assert LP.actionable(N(verdict='reversed', evidence='gain -0.8'))
    assert not LP.actionable(N(verdict='misoriented', evidence='angle 40 deg; not enough data: gain sd 0.6 > 0.5'))
    assert not LP.actionable(N(verdict='derated', evidence='gain 0.6'))
    assert not LP.actionable(N(verdict='inconclusive', evidence='possible swap of T1 and T2'))
    assert not LP.actionable(N(verdict='misoriented', evidence='axis off by ~60 deg', reason='unexplained'))
    assert LP.actionable(N(verdict='misoriented', evidence='not enough data', reason=''))
    assert not LP.actionable(dict(verdict='dead', evidence='gain 0.0', reason='weak_excitation'))
    assert not LP.actionable(N(verdict='inconclusive', evidence='', reason='unexplained'))


def test_judge_track_margin_is_the_flights_own_noise():
    """A steady flight passes just under the tolerance; a ragged flight with the same RMS does not."""
    rng = np.random.default_rng(0)
    t = np.arange(0, 90, 0.1)
    steady = 0.28 + 0.005 * rng.standard_normal(len(t))
    ragged = np.where((t // 10) % 2 == 0, 0.08, 0.39)
    ragged *= 0.28 / np.sqrt(np.mean(ragged ** 2))
    a, b = LP.judge_track(steady, 0.1, 0.3), LP.judge_track(ragged, 0.1, 0.3)
    assert abs(a['err'] - 0.28) < 0.01 and abs(b['err'] - 0.28) < 0.01
    assert a['ok'] and not b['ok'] and b['upper'] > a['upper']


def test_arcs_settle_surge_where_no_straight_hold_fits():
    """In a pool where no settled straight surge hold fits (arena_limits), the design still offers steady circles
    (surge + yaw held) that fit on the pessimistic plants, and their planar footprint is far below the straight path
    length of the same surge effort."""
    sp = S.load(ROOT / 'descriptions' / 'omni_boat')
    em = LP.description_effort_map(sp)
    task = _task(axes=('surge', 'sway', 'yaw'), amp={'surge': 2.5, 'sway': 0.3, 'yaw': 2.0},
                 tol={'surge': 0.3, 'sway': 0.3, 'yaw': 0.1}, speed={'surge': 0.6, 'sway': 0.05, 'yaw': 0.5})
    arena = LP.Arena(np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float), np.array([5.0, 5.0]), margin=0.8)
    phi = LP.Belief.prior(sp, em, task.axes).phi()
    pess = LP.pessimistic_sets(phi, {})
    info, _ = LP.arena_limits(task, phi, pess, arena)
    assert info['surge']['v_steady_max'] == 0.0
    arcs = LP.arcs(phi, arena, pess)
    assert arcs and all(LP.footprint(q, pess, task, arena)[0] <= arena.radius() + 1e-9 for q in arcs)
    q = arcs[0]
    straight = float(np.max(LP.open_loop(pess['surge'], LP.effort_series(q, 'surge'))[1]))
    assert LP.footprint(q, pess, task, arena)[0] < 0.5 * straight
    assert q.label.startswith('arc surge') and q.axis == 'surge+yaw'
    assert any(p.kind == 'arc' for p in LP.candidates(task, phi, arena=arena, pess=pess))


def test_pick_by_flights_uses_the_task_flights_once_both_have_flown():
    c = {'ee': 'FIT', 'prior': 'PRIOR'}
    dock = lambda cap, err=0.05: dict(ok=False, captured=cap, goals=6, err=err, tol=0.1)
    assert LP.pick_by_flights([], c, 'PRIOR') == ('PRIOR', '')                      # free-run choice before flights
    r = [dict(model_used='prior', d=dock(2))]
    assert LP.pick_by_flights(r, c, 'PRIOR') == ('FIT', 'other untried')             # the prior missed: fit's turn
    r.append(dict(model_used='ee', d=dock(4)))
    assert LP.pick_by_flights(r, c, 'PRIOR') == ('FIT', 'flights')                   # fit captured more
    r.append(dict(model_used='ee', d=dock(1)))
    assert LP.pick_by_flights(r, c, 'FIT') == ('PRIOR', 'flights')                   # latest flights compared
    trk = lambda e: dict(ok=False, err=e, tol=0.2)
    r = [dict(model_used='ee', d=trk(0.3)), dict(model_used='prior', d=trk(0.3)), dict(model_used='ee', d={})]
    assert LP.pick_by_flights(r, c, 'PRIOR') == ('FIT', 'flights')                   # tie: the fit


def test_swap_named_makes_a_flag_on_the_named_thruster_ambiguous():
    d = [dict(name='FR', verdict='inconclusive', reason='possible_swap',
              evidence='gain +1.90; looks like thruster VRL; possible swap of FR driving VRL: pulse each'),
         dict(name='VRL', verdict='dead', reason='', evidence='gain -0.04'),
         dict(name='RL', verdict='reversed', reason='', evidence='gain -0.9')]
    assert LP.swap_named(d) == {'VRL'}
    assert LP.swap_named([dict(name='RL', verdict='ok', reason='', evidence='')]) == set()


def test_out_of_reach_needs_similar_wide_misses_without_trend():
    d = lambda e: dict(ok=False, err=e, tol=0.2)                       # noqa: E731
    assert LP.out_of_reach([d(1.20), d(1.19)])                          # 6 x tol, flat: the model is not the limit
    assert not LP.out_of_reach([d(1.20)])                               # one flight is not enough
    assert not LP.out_of_reach([d(0.25), d(0.26)])                      # near the tolerance: keep identifying
    assert not LP.out_of_reach([d(1.20), d(0.80)])                      # improving
    assert not LP.out_of_reach([d(0.40), d(0.80)])                      # not similar
    assert not LP.out_of_reach([d(1.2), dict(ok=True, err=0.1, tol=0.2)])
    dk = lambda c: dict(ok=False, captured=c, goals=6)                  # noqa: E731
    assert LP.out_of_reach([dk(1), dk(0)]) and not LP.out_of_reach([dk(2), dk(5)])
    rounds = [dict(d=d(1.2)), dict(d=d(1.19), check=[dict(name='T3', reason='unexplained')])]
    w = LP.why_not(rounds, 'out of reach')
    assert w.startswith('out of reach at this tolerance (best 1.190 m = ') and 'T3' in w


def test_judge_dock_needs_capture_and_steady_error_in_the_box():
    assert LP.judge_dock(3, 3, [0.05, 0.06, 0.04], 0.12)['ok']
    assert not LP.judge_dock(3, 3, [0.15, 0.16, 0.15], 0.12)['ok']      # captured once, then hovering outside
    assert not LP.judge_dock(2, 3, [0.05, 0.06, 0.04], 0.12)['ok']


def test_misoriented_stops_only_when_confirmed_and_large():
    f = lambda n, a, g=1.0, v='misoriented': dict(name=n, verdict=v, angle_deg=a, gain=g)    # noqa: E731
    stop, warn = LP.stop_flags([f('FR', 20.0)], {'FR'})
    assert not stop and warn                                           # small: warning only
    stop, warn = LP.stop_flags([f('FR', 35.0)], set())
    assert not stop and warn                                           # large but not confirmed yet
    stop, warn = LP.stop_flags([f('FR', 35.0)], {'FR'})
    assert stop and not warn                                           # large and seen in the previous batch
    stop, _ = LP.stop_flags([f('FR', 10.0, g=0.6)], {'FR'})
    assert stop                                                        # weak along its axis
    stop, _ = LP.stop_flags([f('RR', float('nan'), v='reversed')], set())
    assert stop                                                        # reversed: at once
