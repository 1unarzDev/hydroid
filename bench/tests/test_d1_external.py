"""bench/d1_external.py on a synthetic D1-schema set (the real D1 is reserved: never read by tests)."""
import numpy as np

from bench import d1_external as D


def test_synthetic_schema_folds_and_scoring(tmp_path):
    from bench import d2_protocol as D2
    from lab.data import d1_dfki as L
    root = tmp_path / 'd1'
    D.synth(root, runs=D.SYNTH_RUNS[:3], T=20.0)
    names = D.run_names(root)
    assert names == sorted(D.SYNTH_RUNS[:3])
    f = D.folds(names)
    assert f['A'] == names[0::2] and f['B'] == names[1::2] and not set(f['A']) & set(f['B'])
    vl = L.load_run(root / names[0], root)                       # the archive loader reads the synthetic files
    t, X, U = D.table(vl)
    assert X.shape[1] == 12 and U.shape == (len(t), 6) and np.all(np.isfinite(X))
    assert np.allclose(np.diff(t), D.DT)
    att = np.interp(t, vl['attitude'].t, np.unwrap(vl['attitude']['rpy'][:, 2]))
    assert np.median(np.abs(np.angle(np.exp(1j * (X[:, 5] - (att - np.pi)))))) < 0.02   # marker yaw = attitude yaw - pi
    tabs = D.load_tables(root, names)
    m = D.di6(tabs)
    e = D2.endpoint_errors(m, tabs[1]['X'], tabs[1]['U'], 10)
    assert e.shape == (len(tabs[1]['X']) - 10, 12) and np.isfinite(e).all()
    log, spans = D.train_log(tabs[:2])
    assert len(spans) == 2 and spans[1][0] > spans[0][1]


def test_real_d1_refused_outside_final(tmp_path):
    import pytest
    with pytest.raises(SystemExit):
        D.job(tmp_path, 'A', synthetic=False, real_final=False)
