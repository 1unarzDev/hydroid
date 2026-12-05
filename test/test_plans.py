"""Plans end-to-end on the loopback plant, including a vehicle whose thrusters only push coupled axes."""
import numpy as np

from hydroid import loopback as L
from hydroid.describe import spec as S
from hydroid.est import dataset as D, fit as F
from hydroid.io import LoopbackVehicle
from hydroid.plans import plans as PL, runner as R

TORPEDO = '''<robot name="torp">
  <link name="base_link"><inertial><origin xyz="0 0 0"/><mass value="30"/>
    <inertia ixx="0.2" iyy="3.4" izz="3.4" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <link name="aft_thruster_link"/><link name="bow_thruster_link"/>
  <joint name="aft" type="fixed"><parent link="base_link"/><child link="aft_thruster_link"/><origin xyz="-0.8 0 0"/></joint>
  <joint name="bow" type="fixed"><parent link="base_link"/><child link="bow_thruster_link"/>
    <origin xyz="0.6 0 0" rpy="0 0 1.5708"/></joint>
</robot>'''


def torpedo(tmp_path):
    (tmp_path / 'torp.urdf').write_text(TORPEDO)
    (tmp_path / 'hydroid.yaml').write_text('urdf: torp.urdf\nhull: submerged\n'
                                           'thrusters: {links: [aft_thruster_link, bow_thruster_link], kf: 20, kr: 15}\n'
                                           'arena: {x: 30, y: 15, depth: 4}\n')
    return S.load(tmp_path)


def test_coupled_thruster_gets_its_own_ladder(tmp_path):
    sp = torpedo(tmp_path)
    assert sp.axes() == ['surge']
    assert sp.coupled() == [(1, ['sway', 'yaw'])]
    labels = [p.label for p in PL.quick(sp, thrusters=True, fit_check=False)]
    assert any(l.startswith('thruster bow step') for l in labels)


def test_torpedo_sway_yaw_identified_through_bow_thruster(tmp_path):
    sp = torpedo(tmp_path)
    tr = L.truth(sp, seed=3, bias=[0, 0.1, 0.2])
    pl = L.Plant(sp, tr, current=(0.03, 0.0), seed=3)
    log = R.run(LoopbackVehicle(pl), PL.quick(sp, thrusters=True), axes=sp.axes())
    f = F.fit(D.build(log), sp, actuator='thrusters')
    ph = f.physical()
    assert np.allclose(np.diag(ph.M), np.diag(tr.M), rtol=0.2)
    assert np.allclose(ph.thr.kf, tr.thr.kf, rtol=0.15)
    assert abs(ph.bias[2] - 0.2) < 0.1


def test_quick_plan_fits_the_arena_on_every_reference_vehicle():
    from pathlib import Path
    for name in ('diff_boat', 'omni_boat', 'pvc_sub', 'bluerov2_heavy'):
        sp = S.load(Path(__file__).resolve().parents[1] / 'descriptions' / name)
        ps = PL.quick(sp)
        half = 0.5 * min(sp.arena['x'], sp.arena['y'])
        assert len(ps) > 6 and all(p.footprint <= half for p in ps), name


def test_sparse_streams_do_not_narrow_the_dataset():
    from hydroid.log import Recorder
    from hydroid.est import dataset as D
    rec = Recorder()
    for k in range(400):
        t = k * 0.05
        rec.add('odom', t, pos=[0, 0, 0], rpy=[0, 0, 0], lin=[0, 0, 0], ang=[0, 0, 0])
        rec.add('body', t, e=np.zeros(6))
        if k > 350:
            rec.add('thrusters_cmd', t, a=[0.5, 0])
    assert len(D.build(rec.log())) > 380



def test_saturated_step_is_repeated_lower_only_with_a_readback():
    """A single-axis step that drove the thrusters to full measures only the direction of the vehicle's mixer column:
    with ``unsaturate`` the runner repeats it at 60 % of the level (once per axis and sign); an unsaturated step and
    a run without the option are left alone."""
    from pathlib import Path
    from hydroid.plans import primitives as PR
    sp = S.load(Path(__file__).resolve().parents[1] / 'descriptions' / 'azimuth_boat')
    tr = L.truth(sp, seed=1, level=0.0)

    def labels(prims, unsaturate):
        log = R.run(LoopbackVehicle(L.Plant(sp, tr, seed=1)), prims, axes=sp.axes(), unsaturate=unsaturate)
        return [s['label'] for s in log.meta['segments'] if s['kind'] != 'reset']
    prims = [PR.step('yaw', 0.3, 3.0, 2.0), PR.step('yaw', 0.6, 3.0, 2.0), PR.step('surge', 0.3, 3.0, 2.0)]
    assert labels(prims, True) == ['step yaw +30%', 'step yaw +18%', 'step yaw +60%', 'step surge +30%']
    assert labels(prims, False) == ['step yaw +30%', 'step yaw +60%', 'step surge +30%']
