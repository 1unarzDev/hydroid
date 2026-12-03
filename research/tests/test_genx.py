"""GENX-TRUTH: generator draws carry their own F1b geometry; named-vehicle cards keep the fixed GEOM."""
import numpy as np
import pytest

from hydroid_research import planar as P
from hydroid_research.gen import genx
from hydroid_research.truth import f1b as B


def test_named_cards_keep_fixed_geom():
    v = P.bluerov2_heavy()
    assert B.geom_of(v) is B.GEOM["rov"]


@pytest.mark.parametrize("fam,lay", [("mono", "twin"), ("multi", "x4"), ("torpedo", "stern")])
def test_draw_has_own_geometry(fam, lay):
    s = genx.cell_seeds(fam, lay, n=1)[0]
    g = genx.draw(fam, lay, s)
    geo = B.geom_of(g.vehicle)
    assert geo is g.vehicle.f1b_geom and geo["length"] == pytest.approx(g.vehicle.f1b_geom["length"])
    assert geo["length"] != B.GEOM[g.cls]["length"]
    assert g.mask.shape == (3, P.K) and g.card.v.n_act == g.vehicle.n_act
    if g.vehicle.kind == "thr":
        assert np.allclose(P._alloc(geo["layout"]), g.actuator["B"])
        assert np.allclose(g.truth.tp_np["thr_pos"], np.asarray(geo["layout"])[:, :2])
    x = g.truth.rollout(np.zeros(6), np.tile(0.5 * g.vehicle.cmd_hi, (50, 1)))["x"]
    assert np.all(np.isfinite(x)) and x[-1, 3] > 0


def test_out_of_tier_cells_raise():
    for fam, lay in (("torpedo", "hover"), ("mono", "azimuth"), ("multi", "azimuth")):
        with pytest.raises(ValueError):
            genx.draw(fam, lay, genx.DEV_START)
