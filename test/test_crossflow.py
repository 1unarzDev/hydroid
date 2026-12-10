"""The coupled planar class is a hull's cross-flow drag (Y_|r|v, N_|v|r, model.planar.COUPLED): the parity a fore-aft
symmetric strip body has, bounded as damping, and recovered from a loopback truth that has it."""
from pathlib import Path

import numpy as np

from hydroid import loopback as L
from hydroid.describe import spec as S
from hydroid.est import dataset as D, fit as F
from hydroid.model import planar as P

from helpers import drive

DESC = Path(__file__).resolve().parents[1] / 'descriptions'


def strip(v, r, c=1.0, L_=1.0, n=40):
    """Cross-flow strip drag of a fore-aft symmetric hull: (Y, N)."""
    x = ((np.arange(n) + 0.5) / n - 0.5) * L_
    w = v + x * r
    return -c * np.sum(np.abs(w) * w) / n, -c * np.sum(x * np.abs(w) * w) / n


def test_coupled_class_has_the_strip_parity_and_is_bounded_as_damping():
    for v, r in ((0.3, 0.4), (-0.2, 0.7), (0.5, -0.1)):
        Y, N = strip(v, r)
        assert np.isclose(strip(-v, r)[0], -Y) and np.isclose(strip(v, -r)[0], Y)      # Y odd in v, even in r
        assert np.isclose(strip(-v, r)[1], N) and np.isclose(strip(v, -r)[1], -N)      # N even in v, odd in r
    assert set(P.COUPLED) - set(P.DIAGONAL) == {(1, '|r|v'), (2, '|v|r')}
    for rw, b in ((1, '|r|v'), (2, '|v|r')):
        assert F.TH_NAMES[(rw, b)] in F.DAMPING


def test_crossflow_terms_recovered_and_never_energy_adding():
    sp = S.load(DESC / 'bluerov2_heavy')
    tr = L.truth(sp, seed=3, coupled=False)
    tr.extra = {(1, '|r|v'): -0.5 * tr.quad[1], (2, '|v|r'): -0.5 * tr.quad[2]}
    seq = []
    for lv in (0.6, -0.6, 0.35):
        for e in ([0, lv, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0.6 * lv], [0, lv, 0, 0, 0, 0.5], [0, lv, 0, 0, 0, -0.5]):
            seq += [(np.array(e, float), 6.0), (np.zeros(6), 4.0)]
    pl = L.Plant(sp, tr, seed=3)
    ds = D.build(drive(pl, seq))
    f = F.fit(ds, sp, actuator='thrusters', current=np.zeros(2))
    assert f.cls == 'coupled'
    m = f.sol['M1'] / tr.M[1, 1]                        # the fit's force scale (masses and damping share it)
    got, want = f.sol['th1_|r|v'] / m, -0.5 * tr.quad[1]
    assert got <= 0.0 and abs(got - want) < 0.5 * abs(want), (got, want)
    assert f.sol['th2_|v|r'] <= 0.0
    # sway damping per unit mass close to the truth (the old class's Y_r / Y_|v|r took part of it)
    q = f.sol['th1_v|v|'] / m
    assert abs(q + tr.quad[1]) < 0.35 * tr.quad[1], (q, tr.quad[1])
