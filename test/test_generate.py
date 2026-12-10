"""world/generate.py: reproducible draws that world.vehicles.from_profile accepts, with sane hydrostatics."""
import json

import numpy as np
import pytest

from world import generate as GN, plant as WP, pool as WPO, vehicles as WV


def test_reproducible_and_family_specific():
    a, b = GN.profile(3), GN.profile(3)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert json.dumps(GN.profile(3, 'cat_asv'), sort_keys=True) != json.dumps(GN.profile(3, 'mono_asv'), sort_keys=True)
    assert GN.profile(4, 'rov_work', layout='vec8')['generator']['layout'] == 'vec8'


@pytest.mark.parametrize('family', GN.FAMILIES)
def test_from_profile_accepts_and_ranges(family):
    for seed in range(4):
        prof = GN.profile(seed, family)
        veh = WV.from_profile(prof)
        assert 3.0 <= veh.mass <= 150.0
        assert 1 <= veh.n_thr <= 8 and veh.n_thr + veh.n_srv >= 2      # fins: one prop + rudder + elevator
        L = prof['generator']['extent'][0]
        assert 0.3 <= L <= 2.6
        assert np.all(np.linalg.eigvalsh(veh.added_mass) > 0)
        assert np.all(np.linalg.eigvalsh(veh.inertia_cg) > 0)
        spec = GN.description(prof)
        assert spec.n == veh.n_thr and spec.submerged == (family in GN.SUBMERGED)
        assert all(t.kf > 0 and t.kr > 0 for t in spec.thrusters)


@pytest.mark.parametrize('family', ['cat_asv', 'mono_asv', 'rov_small', 'torpedo_auv'])
def test_hydrostatics(family):
    """At neutral command: an ASV floats at its design waterline, level; a submerged vehicle rises slowly
    (0.3-3 % light), roughly level (trimmed)."""
    prof = GN.profile(5, family)
    veh = WV.from_profile(prof)
    sub = prof['generator']['submerged']
    pl = WP.Plant(veh, WPO.preset('basin'), seed=1, pos=(20.0, 12.0, 1.0 if sub else 0.0), unit_spread=False)
    for _ in range(300):
        pl.step(np.full(veh.n_thr + veh.n_srv, 1500), 0.02)
    tr = pl.truth()
    rp = np.degrees(np.abs(tr['rpy'][-1, :2]))
    if sub:
        assert tr['pos'][-1, 2] < 1.0 and tr['nu'][-1, 2] < 0.2
        assert np.all(rp < 12.0)
    else:
        assert abs(tr['pos'][-1, 2]) < 0.02 and np.all(rp < 6.0)
