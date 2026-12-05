"""The export gate: real corrections pass, corrections that would not help are withheld with a reason."""
from pathlib import Path

import numpy as np
import pytest

from hydroid import loopback as L
from hydroid.describe import spec as S
from hydroid.est import dataset as D, fit as F
from hydroid.export import derive as X, gate as G

from helpers import drive, steps

DESC = Path(__file__).resolve().parents[1] / 'descriptions'


@pytest.fixture(scope='module', params=['effort', 'thrust'])
def omni(request):
    sp = S.load(DESC / 'omni_boat')
    asym = np.ones(sp.n)
    asym[1] = 0.8
    tr = L.truth(sp, seed=2, cg=[0.0, 0.04, 0], asym=asym, bias=[1.0, -0.8, 0.6])
    pl = L.Plant(sp, tr, current=(0.02, -0.01), seed=2)
    pl.mixer.space = request.param
    ds = D.build(drive(pl, steps(sp, reps=2)))
    f = F.fit(ds, sp, actuator='thrusters')
    return sp, tr, ds, f


def test_real_corrections_are_kept(omni):
    sp, tr, ds, f = omni
    d = G.gate(f, ds, X.derive(f, ds), draws=60)
    assert d['gate']['decoupling']['kept'], d['gate']
    assert d['gate']['trim']['kept'], d['gate']
    assert not np.allclose(d['decoupling'], np.eye(6))


def test_a_wrong_decoupling_is_withheld(omni):
    sp, tr, ds, f = omni
    d = X.derive(f, ds)
    bad = np.eye(6)
    bad[5, 0] = bad[1, 0] = 0.35                 # pure surge now also pushes yaw and sway hard
    d['decoupling'], d['decoupling_negative'] = bad, bad
    g = G.gate(f, ds, d, draws=60)
    assert not g['gate']['decoupling']['kept']
    assert np.allclose(g['decoupling'], np.eye(6))
    assert any('decoupling withheld' in n for n in g['notes'])


def test_decoupling_without_a_measured_mixer_is_withheld(omni):
    sp, tr, ds, f = omni
    d = X.derive(f, ds)
    d['mixer'] = None                            # as when the log has a readback but no body command
    g = G.gate(f, ds, d, draws=20)
    assert not g['gate']['decoupling']['kept']
    assert any('not measured' in n for n in g['notes'])


def test_withheld_trim_withholds_the_bias_velocity_too(omni):
    sp, tr, ds, f = omni
    d = X.derive(f, ds)
    d['trim_effort'] = -np.asarray(d['trim_effort'])          # a trim that pushes the wrong way: cannot help
    g = G.gate(f, ds, d, draws=30)
    assert not g['gate']['trim']['kept']
    assert np.allclose(g['bias_velocity'], 0)


def test_mixer_bootstrap_resamples_holds_not_fragments():
    """An axis with one real hold and a few one-sample fragments (a closed-loop return grazing the steady test):
    no resample may replace the real hold with fragments (a mixer no re-run of the plan could give)."""
    from types import SimpleNamespace
    rng = np.random.default_rng(0)
    A = rng.normal(0, 0.5, (4, 6))
    A[:, [2, 3, 4]] = 0
    dt, E, bad = 0.05, [], []
    def put(e, n, corrupt=False):
        E.extend([e] * n)
        bad.extend([corrupt] * n)
    for k in (0, 1, 5):
        for s in (1, -1):
            for _ in range(1 if (k, s) == (0, -1) else 2):
                e = np.zeros(6)
                e[k] = 0.6 * s
                put(np.zeros(6), 20)
                put(e, 40)
    for _ in range(3):                        # fragments: steady at -0.14 surge, one sample just over 0.15
        e = np.zeros(6)
        e[0] = -0.14
        put(e, 12)
        e = e.copy()
        e[0] = -0.16
        put(e, 1, True)
        put(np.zeros(6), 20)
    E = np.array(E)
    T = (A @ E.T).T
    a = np.sign(T) * np.sqrt(np.abs(T))
    a[np.array(bad)] = 0.9 * np.sign(a[np.array(bad)])          # a readback far off the mixer
    ds = SimpleNamespace(body=E, thr=a, dt=dt)
    ens = G.mixer_ensemble(ds, 40, 0)
    assert len(ens) == 40
    worst = max(np.abs(m["Mn"][:, 0] - A[:, 0]).max() for m in ens)
    assert worst < 0.15, worst
