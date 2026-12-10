"""H3 tables (bench/final_tables_h3.py) and the MOTORDETECT retune (bench/detection.py) on constructed rows: the
shipped verdicts are the threshold-2 point of hydroid's score, the matched false-alarm threshold never exceeds the
baseline's rate, missing units count as the worst case, the trivial corners are drawn, the bootstrap resamples seeds,
and the retune objective / interior check."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from bench import detection as BD  # noqa: E402
from bench import final_tables_h3 as H3  # noqa: E402

N = 4                                         # channels per unit


def _row(v, seed, healthy, source, suite, verdicts, post_ok=None, labels=None, sweep=None):
    labels = labels or [[] for _ in range(N)]
    r = dict(vehicle=v, seed=seed, healthy=healthy, source=source, suite=suite, verdicts=json.dumps(verdicts),
             labels=json.dumps(labels), dont_care=json.dumps([[] for _ in range(N)]))
    if post_ok is not None:
        r['post_ok'] = json.dumps(post_ok)
    if sweep is not None:
        r['md_sweep'] = json.dumps(sweep)
    return r


def _write(tmp, rows, units=None, name='det_0_4'):
    d = tmp / 'out' / 'detection'
    d.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open(d / f'{name}.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)
    if units is not None:
        (d / f'{name}_units.json').write_text(json.dumps(dict(units=units)))
    return tmp


def _world(tmp, drop=()):
    """4 seeds x 1 vehicle, faulty + healthy each. Faulty unit: channel 0 reversed, channel 1 derated. hydroid flags
    channel 0 always, channel 1 only by posterior (P(ok) 0.3, not flagged); healthy units: P(ok) 0.9 except seed 3
    (0.5). MOTORDETECT tuned: flags channel 0 on every faulty unit and a channel on healthy seed 0."""
    rows = []
    lab = [['reversed'], ['derated'], [], []]
    for s in range(4):
        rows.append(_row('owner_cat', s, 0, 'pulses', 'owner_boat', ['reversed', 'ok', 'ok', 'ok'],
                         [0.01, 0.3, 0.95, 0.95], lab))
        hp = 0.5 if s == 3 else 0.9
        rows.append(_row('owner_cat', s, 1, 'pulses', 'owner_boat', ['ok'] * N, [hp, 0.95, 0.95, 0.95]))
        rows.append(_row('owner_cat', s, 0, 'motordetect_tuned', '-', ['reversed', 'ok', 'ok', 'ok'], labels=lab,
                         sweep={'0.5': ['reversed', 'failed', 'ok', 'ok'], '2': ['ok'] * N}))
        rows.append(_row('owner_cat', s, 1, 'motordetect_tuned', '-',
                         ['failed', 'untested', 'untested', 'untested'] if s == 0 else ['ok'] * N,
                         sweep={'0.5': ['failed'] + ['untested'] * 3, '2': ['ok'] * N}))
    rows = [r for r in rows if (r['source'], r['seed'], r['healthy']) not in drop]
    units = [['owner_cat', s, h] for s in range(4) for h in (0, 1)]
    return _write(tmp, rows, units)


def test_score_threshold_two_is_the_shipped_verdict():
    r = _row('v', 0, 0, 'pulses', 'x', ['reversed', 'ok', 'inconclusive', 'derated'], [0.0, 0.0, 0.0, 0.99])
    sc = H3.hydroid_scores(r)
    assert list(sc >= H3.FLAG_THR) == [True, False, False, True]
    assert sc[1] == pytest.approx(1.0) and sc[3] == pytest.approx(2.01)


def test_operating_points_matched_rate_and_paired_counts(tmp_path):
    D = H3.load(_world(tmp_path))
    A = H3.analyse(D, n_boot=200)
    op = {r['method']: r for r in A['ops']}
    assert op['pulses/imu']['fa'] == 0.0 and op['pulses/imu']['det_any'] == pytest.approx(0.5)
    assert op['motordetect_tuned']['fa'] == pytest.approx(0.25)
    m = [r for r in A['matched'] if r['method'] == 'pulses/imu' and r['baseline'] == 'motordetect_tuned'
         and r['kind'] == 'any'][0]
    # at FA <= 0.25 hydroid may flag P(ok) <= 0.5 on one healthy unit: channel 1 (P(ok) 0.3, score 0.7) is now
    # flagged on every faulty unit -> detection 1.0; never above the baseline's rate
    assert m['fa_h'] <= m['target_fa'] + 1e-12
    assert m['det_h'] == pytest.approx(1.0) and m['det_b'] == pytest.approx(0.5)
    der = [r for r in A['matched'] if r['method'] == 'pulses/imu' and r['baseline'] == 'motordetect_tuned'
           and r['kind'] == 'derated'][0]
    assert der['det_h'] == 1.0 and der['det_b'] == 0.0
    pc = {r['point']: r for r in A['mcnemar'] if r['baseline'] == 'motordetect_tuned'}
    assert (pc['shipped']['both'], pc['shipped']['only_hydroid'], pc['shipped']['neither']) == (4, 0, 4)
    assert pc['matched']['only_hydroid'] == 4


def test_missing_units_are_the_worst_case(tmp_path):
    D = H3.load(_world(tmp_path, drop={('pulses', 1, 1), ('pulses', 2, 0)}))
    A = H3.analyse(D, n_boot=100)
    op = {r['method']: r for r in A['ops']}['pulses/imu']
    assert op['fa'] == pytest.approx(0.25)                 # the missing healthy unit is a false alarm
    assert op['det_any'] == pytest.approx(3 / 8)           # the missing faulty unit's two channels are missed
    f = {r['method']: r for r in A['failures']}['pulses/imu']
    assert (f['missing_healthy'], f['missing_faulty']) == (1, 1)


def test_unit_missing_for_every_method_gets_recomputed_labels(tmp_path):
    rows = [_row('owner_cat', 0, 1, 'pulses', 'owner_boat', ['ok'] * N, [0.9] * N)]
    _write(tmp_path, rows, units=[['owner_cat', 0, 1], ['owner_cat', 5, 0]])
    D = H3.load(tmp_path)
    assert ('owner_cat', 5, 0) in D['lab']
    from world import vehicles as WV
    veh = WV.load('owner_cat')
    want = [sorted(l) for l, _ in BD.channel_labels(BD.draw_faults(veh.n_thr, 5, False, asv=True), veh)]
    assert D['lab'][('owner_cat', 5, 0)][0] == want


def test_trivial_corners_and_baseline_sweep_points(tmp_path):
    D = H3.load(_world(tmp_path))
    A = H3.analyse(D, n_boot=50)
    roc = {(r['method'], r['point']): r for r in A['roc']}
    assert roc[('trivial: flag nothing', '')]['fa'] == 0 and roc[('trivial: flag nothing', '')]['det_any'] == 0
    assert roc[('trivial: flag everything', '')]['fa'] == 1 and roc[('trivial: flag everything', '')]['det_any'] == 1
    assert roc[('motordetect_tuned', 'thresholds x0.5')]['det_any'] == 1.0
    assert roc[('motordetect_tuned', 'thresholds x0.5')]['fa'] == 1.0
    assert roc[('motordetect_tuned', 'thresholds x2')]['det_any'] == 0.0
    hy = [r for r in A['roc'] if r['method'] == 'pulses/imu']
    assert any(r['fa'] == 1.0 and r['det_any'] == 1.0 for r in hy)         # its own flag-everything end


def test_bootstrap_resamples_seeds_not_channels():
    W = H3._weights(7, 500, 0)
    assert W.shape == (500, 7) and np.all(W.sum(1) == 7)
    # a statistic constant within each seed: every resample of a 1-seed world gives the same value
    D = dict(units=[('owner_cat', 0, 0)], lab={('owner_cat', 0, 0): ([[]], [[]])}, by={}, methods=[])
    assert H3.analyse(D, n_boot=10)['seeds'] == [0]


def test_h3_tables_entry_point_writes_tables_and_csvs(tmp_path):
    T, files = H3.h3_tables(_world(tmp_path), n_boot=100)
    assert len(T) == 5 and '(primary)' in T[0]
    names = {Path(f).name for f in files}
    assert {'h3_matched.csv', 'h3_ops.csv', 'h3_roc.csv', 'h3_paired.csv', 'h3_power.csv', 'h3.md'} <= names


# ----------------------------------------------------------------------------- MOTORDETECT retune
def _trow(v, healthy, flags, labels, sc=1.0, ts=0.5, tuned=1):
    return dict(vehicle=v, seed=0, healthy=healthy, tuned=tuned, scale=sc, thrust_s=ts, flags=json.dumps(flags),
                labels=json.dumps(labels), pool_s=20.0 * ts)


def test_md_operating_counts_crash_as_worst_case():
    lab = [['reversed'], [], [], []]
    rows = [_trow('owner_cat', 0, [1, 0, 0, 0], lab), _trow('owner_cat', 0, None, lab),
            _trow('owner_cat', 1, None, [[]] * 4), _trow('owner_cat', 1, [0, 0, 0, 0], [[]] * 4)]
    det, fa, nf, nh = BD.md_operating(rows)
    assert (det, fa, nf, nh) == (0.5, 0.5, 2, 2)


def test_md_tune_picks_best_youden_and_reports_edges(monkeypatch):
    monkeypatch.setattr(BD, 'TUNE_SCALE', (0.5, 1.0, 2.0))
    monkeypatch.setattr(BD, 'TUNE_THRUST', (0.3, 0.5, 1.0))
    lab = [['reversed'], [], [], []]
    rows = [_trow('owner_cat', 0, [0, 0, 0, 0], lab, tuned=0), _trow('owner_cat', 1, [0, 0, 0, 0], [[]] * 4, tuned=0)]
    for sc in (0.5, 1.0, 2.0):
        for ts in (0.3, 0.5, 1.0):
            det = int(sc <= 1.0)                       # small thresholds find the fault ...
            fa = int(sc == 0.5 or ts == 1.0)           # ... the smallest and the longest pulse also cry wolf
            rows += [_trow('owner_cat', 0, [det, 0, 0, 0], lab, sc, ts), _trow('owner_cat', 1, [fa, 0, 0, 0], [[]] * 4,
                                                                               sc, ts)]
    best = BD.md_tune_summary(rows)
    assert best['owner_cat'] == (1.0, 0.3, 0.4)           # J = 1; ties broken by lower FA then shorter test


def test_tune_md_refuses_fresh_seeds():
    with pytest.raises(AssertionError):
        BD.tune_md([8_000_000])


def test_md_run_stock_scale_one_is_the_stock_run():
    from world import vehicles as WV
    veh = WV.load('epsilon_auv')
    f = BD.draw_faults(veh.n_thr, 1001, False)
    a = BD.md_run(veh, f, 'epsilon_auv', 1001, False, 1.0, 0.5)
    b = BD.md_run(veh, f, 'epsilon_auv', 1001, False, 1.0, 0.5)
    assert a.status == b.status
    c = BD.md_run(veh, f, 'epsilon_auv', 1001, False, 4.0, 0.5)     # stock thresholds x4: nothing reads -> failed
    assert c.status[0] == 'failed'
    from bench.baselines import motordetect as MD
    assert MD.THRESH == (0.4, 0.4, 0.5)                              # restored after the scaled stock run
