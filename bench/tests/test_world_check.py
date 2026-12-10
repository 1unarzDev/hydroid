"""bench.world_check scorers on synthetic truth with known answers, plus one short real scenario end to end."""
import numpy as np

from bench import world_check as W
from hydroid.log import Log, Stream
from world.faults import Faults


def _truth(n=4000, dt=0.0025, n_thr=4):
    t = np.arange(n) * dt
    pos = np.column_stack([0.1 * t, np.zeros(n), np.full(n, 0.5)])
    rpy = np.column_stack([np.zeros(n), np.zeros(n), 0.05 * t])
    nu = np.zeros((n, 6))
    nu[:, 0], nu[:, 5] = 0.1, 0.05
    rot = np.full((n, n_thr), 200.0)
    thr = 1e-3 * rot ** 2
    cur = 5 + 3 * np.sin(t)
    return dict(t=t, pos=pos, rpy=rpy, nu=nu, rotor=rot, thrust=thr, pwm_esc=np.full((n, n_thr), 1700.0),
                tau_thr=np.zeros((n, 6)), wall_dist=np.full(n, 1.0), contact=np.zeros(n), current=cur,
                volt=16.0 - 0.05 * cur)


def test_envelope_moves_arena_battery_known_answers():
    tr = _truth()
    e = W.envelope(tr, 'bluerov2_heavy')
    assert abs(e['max_speed'] - 0.1) < 1e-12 and e['envelope_ok']
    tr2 = dict(tr, nu=tr['nu'] * 20)
    assert not W.envelope(tr2, 'bluerov2_heavy')['envelope_ok']
    m = W.moves(tr)
    assert abs(m['path_m'] - 0.1 * tr['t'][-1]) < 1e-6 and m['moves']
    tr3 = dict(tr, wall_dist=np.where(tr['t'] > 9.0, -0.1, 1.0), contact=(tr['t'] > 9.0).astype(float))
    a = W.arena(tr3)
    assert abs(a['inside'] - np.mean(tr['t'] <= 9.0)) < 1e-12 and not a['arena_ok']
    b = W.battery(tr)
    assert b['volt_current_corr'] < -0.99 and abs(b['sag_v'] - 0.05 * (8 - 5)) < 1e-3 and b['battery_ok']
    flat = dict(tr, volt=np.full(len(tr['t']), 16.0))
    assert not W.battery(flat)['battery_ok']


def test_fault_evidence_detects_and_rejects():
    tr = _truth()
    tr['thrust'][:, 1] *= 0.6                                      # derated unit
    tr['thrust'][:, 2] = 0.0                                       # dead unit
    tr['thrust'][:, 3] *= -0.8                                     # reversed unit
    t = tr['t']
    tr['pwm_esc'][(t > 2) & (t < 4)] = 1500.0                      # dropout window
    f = Faults(derate={1: 0.6}, dead=frozenset({2}), sign={3: -1}, dropouts=[(2.0, 4.0, None)])
    ev = W.fault_evidence(tr, f, 4)
    assert ev == {'dead_2': True, 'derate_1': True, 'sign_3': True, 'dropout_2': True}
    wrong = Faults(derate={0: 0.6}, dead=frozenset({1}), sign={0: -1}, dropouts=[(5.0, 7.0, None)])
    ev = W.fault_evidence(_truth(), wrong, 4)
    assert not any(ev.values())


def test_segment_errors_and_hold_ok():
    t = np.arange(0, 20, 0.02)
    sp = np.full((len(t), 3), np.nan)
    sp[:, 0], sp[:, 1] = 1.0, 2.0
    rpy = np.full((len(t), 3), np.nan)
    rpy[:, 2] = 0.5
    od_pos = np.column_stack([np.full(len(t), 1.05), np.full(len(t), 2.0), np.zeros(len(t))])
    od_rpy = np.column_stack([np.zeros(len(t)), np.zeros(len(t)), np.full(len(t), 0.5 + 0.2)])
    log = Log({'segments': [dict(id=0, name='h', kind='hold', t0=0.0, t1=20.0)]},
              {'setpoint': Stream(t, {'pos': sp, 'rpy': rpy}),
               'odom': Stream(t, {'pos': od_pos, 'rpy': od_rpy, 'lin': np.zeros((len(t), 3)), 'ang': np.zeros((len(t), 3))})})
    tr = dict(t=t, pos=od_pos + np.array([3.0, 4.0, 0.0]) + np.array([0.0, 0.1, 0.0]), rpy=od_rpy - [0, 0, 0.2])
    rows = W.segment_errors(log, tr, (3.0, 4.0, 0.0))
    r = rows[0]
    assert abs(r['est_x'] - 0.05) < 1e-9 and abs(r['est_y']) < 1e-9 and abs(r['est_yaw'] - 0.2) < 1e-9
    assert abs(r['true_y'] - 0.1) < 1e-9 and abs(r['true_yaw']) < 1e-9 and 'est_z' not in r
    assert not W.hold_ok(rows)                                     # yaw 0.2 rad > 0.15
    assert W.hold_ok(rows, faults=Faults(dropouts=[(5.0, 6.0, None)]))   # exempt: dropout inside


def test_short_scenario_end_to_end():
    row, segs = W.check('auv_epsilon_depthhold', seed=1, max_s=25.0)
    assert row['dataset_ok'] and row['envelope_ok'] and row['arena_ok'] and row['moves']
    assert row['closed_loop_ok'] and segs and 'est_z' in segs[0]
    assert row['wall_per_sim_min'] > 0
