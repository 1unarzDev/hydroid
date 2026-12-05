"""The G1 anchor's oracle (validation.md, Amendment 2026-12-05 (2)): the identity is always admissible, so the anchor is
never above uncorrected; each rule only shrinks the admissible set (OP-422 band 0 on still rows, then rule (i))."""
import numpy as np

from hydroid import loopback as L
from hydroid.describe import spec as S
from hydroid_research.matrix import cell as CL, oracle as O
from hydroid_research.matrix.vehicles import make


def test_rules_only_shrink_the_admissible_set():
    seed = 1001
    sp = S.load(make('rudder_boat'))
    faults, _ = CL.draw_faults(sp, np.random.default_rng(seed))
    truth = L.truth(sp, seed=seed, level=0.3, **faults)
    raw = CL.leakage(sp, truth, mixer='effort')[0]
    a = O.best(sp, truth, 'effort', seed=seed)[0]
    b = O.best(sp, truth, 'effort', seed=seed, still_band=0.0)[0]
    lb, lbs, corr, _ = O.best(sp, truth, 'effort', seed=seed, still_band=0.0, trim_lowers_still=True)
    assert a <= b + 1e-9 <= raw + 2e-9 and b <= lb + 1e-9 <= raw + 2e-9
    rows = np.concatenate(CL.leakage(sp, truth, corr, mixer='effort', rows=True))
    raw_rows = np.concatenate(CL.leakage(sp, truth, mixer='effort', rows=True))
    assert np.all(rows[3:] <= raw_rows[3:] + 1e-12)          # no still row rises (band 0)
