"""Actuator kinds and model additions: injected faults come back on the loopback plant, and sidecar mistakes are
refused with file:line."""
from pathlib import Path

import numpy as np
import pytest

from hydroid import loopback as L
from hydroid import yamlio as Y
from hydroid.describe import spec as S
from hydroid.est import dataset as D, fit as F

from helpers import drive, steps

DESC = Path(__file__).resolve().parents[1] / 'descriptions'
URDF = ('<robot name="r"><link name="base_link"><inertial><mass value="20"/>'
        '<inertia ixx="1" iyy="2" izz="3" ixy="0" ixz="0" iyz="0"/></inertial></link>'
        '<link name="a_thruster_link"/><joint name="a_j" type="fixed"><parent link="base_link"/>'
        '<child link="a_thruster_link"/><origin xyz="-0.5 0.2 0" rpy="0 0 0"/></joint>'
        '<link name="b_thruster_link"/><joint name="b_j" type="fixed"><parent link="base_link"/>'
        '<child link="b_thruster_link"/><origin xyz="-0.5 -0.2 0" rpy="0 0 0"/></joint>{extra}</robot>')


def _vehicle(tmp_path, sidecar, extra='', files=None):
    (tmp_path / 'r.urdf').write_text(URDF.format(extra=extra))
    (tmp_path / 'hydroid.yaml').write_text('urdf: r.urdf\n' + sidecar)
    for k, v in (files or {}).items():
        (tmp_path / k).write_text(v)
    return tmp_path


# ------------------------------------------------------------------------------------------------ thrust tables
def test_table_shape_normalised_and_scaled():
    sp = S.load(DESC / 'table_boat')
    th = sp.actuators()
    assert sp.thrusters[0].kf == pytest.approx(51.5) and sp.thrusters[0].kr == pytest.approx(40.2)
    T = th.thrust(np.array([1.0, -1.0, 0.5, 0.05]))
    assert T == pytest.approx([51.5, -40.2, 18.1, 0.0])
    a = np.linspace(-1, 1, 81)
    s = th.shape(np.column_stack([a] * 4))[:, 0]
    assert np.all(np.diff(s) >= 0)                            # monotone


def test_table_fit_recovers_weak_thruster():
    sp = S.load(DESC / 'table_boat')
    asym = np.ones(sp.n)
    asym[2] = 0.8
    tr = L.truth(sp, seed=2, asym=asym, bias=[0, 0, 0.2])
    pl = L.Plant(sp, tr, current=(0.03, 0.0), seed=2)
    f = F.fit(D.build(drive(pl, steps(sp, reps=2))), sp, actuator='thrusters')
    ph = f.physical()
    assert ph.thr.table is not None
    k = ph.thr.kf / tr.thr.kf
    assert np.all(np.abs(k - 1) < 0.15)
    assert ph.thr.kf[2] < min(ph.thr.kf[[0, 1, 3]])           # the weak thruster is found
    assert abs(ph.bias[2] - 0.2) < 0.1


@pytest.mark.parametrize('csv,match', [
    ('command,N\n-1,-10\n0,0\n0.5,6\n0.4,8\n1,10\n', r't\.csv:5: table commands must increase'),
    ('-1,-10\n0,0\n0.5,6\n0.7,5\n1,10\n', r't\.csv:4: table thrust must not fall'),
    ('-0.5,-10\n0,0\n1,10\n', r't\.csv:1: the table must cover commands -1..1'),
    ('-1,-10\n0,0\n0.5,x\n1,10\n', r't\.csv:3: expected two numbers'),
    ('-1,-10\n0,1\n1,10\n', r't\.csv:2: thrust 1 N at zero command'),
])
def test_table_csv_errors_name_file_and_line(tmp_path, csv, match):
    p = _vehicle(tmp_path, "thrusters: {match: '*_thruster_link', curve: table, table: t.csv}\n", files={'t.csv': csv})
    with pytest.raises(Y.ConfigError, match=match):
        S.load(p)


def test_table_inline_errors_name_sidecar_line(tmp_path):
    p = _vehicle(tmp_path, "hull: surface\nthrusters:\n  match: '*_thruster_link'\n  curve: table\n"
                           "  table: [[-1, -5], [0, 0], [0.9, 5]]\n")
    with pytest.raises(Y.ConfigError, match=r'hydroid\.yaml:4: thrusters \(row 3\): the table must cover'):
        S.load(p)
    p = _vehicle(tmp_path, "thrusters: {match: '*_thruster_link', table: [[-1, -5], [1, 5]], curve: t200}\n")
    with pytest.raises(Y.ConfigError, match='table: needs curve: table'):
        S.load(p)


# ------------------------------------------------------------------------------------------------ azimuth thrusters
@pytest.fixture(scope='module')
def azimuth():
    sp = S.load(DESC / 'azimuth_boat')
    tr = L.truth(sp, seed=2, asym=np.array([1.0, 0.8]), cg=[0, 0.03, 0], bias=[0, 0, 0.5])
    pl = L.Plant(sp, tr, current=(0.03, 0.0), seed=2)
    return sp, tr, pl, D.build(drive(pl, steps(sp, reps=2)))


def test_azimuth_geometry_and_mixer():
    sp = S.load(DESC / 'azimuth_boat')
    assert sp.axes() == ['surge', 'sway', 'yaw'] and len(sp.steered) == 2
    assert np.allclose(sp.thrusters[0].steer[0], [0, 0, -1])      # URDF z-up joint axis, FRD
    pl = L.Plant(sp, L.truth(sp, seed=1, level=0.0))
    a, ang = pl.mix([0, 0.4, 0, 0, 0, 0])
    w = pl.ph.thr.wrench(a, ang)
    assert w[1] > 5 and np.all(np.abs(ang) <= 1.57)                # sway comes from turning the thrusters
    assert np.allclose(pl.ph.thr.wrench(a, np.zeros(2))[1], 0)     # ... and only from that


def test_azimuth_fit_recovers_weak_thruster_and_cg(azimuth):
    sp, tr, pl, ds = azimuth
    assert ds.steer is not None and np.ptp(ds.steer) > 0.3
    f = F.fit(ds, sp, actuator='thrusters')
    ph = f.physical()
    assert ph.thr.kf[1] / ph.thr.kf[0] == pytest.approx(0.8, abs=0.06)
    assert abs(f.sol['cgy'] - 0.03) < 3 * max(f.sol.sd('cgy'), 0.003)
    assert abs(ph.bias[2] - 0.5) < 0.15
    assert np.allclose(f.current, pl.cur, atol=0.01)


def test_azimuth_needs_the_steer_stream(azimuth):
    sp, tr, pl, ds = azimuth
    import copy
    d2 = copy.copy(ds)
    d2.steer = None
    with pytest.raises(ValueError, match='no steer stream'):
        F.fit(d2, sp, actuator='thrusters')


def test_azimuth_thrusters_path_corrects_through_the_measured_angles(azimuth):
    """The azimuth stack's mixer is measured through its commands and angles, so the per-thruster path derives a
    decoupling and trim, and they lower the true leakage (the matrix's metric, through the true stand-in stack).
    This stand-in saturates the thrusters at 30 % yaw, so the quick plan's lowest yaw step only measures its
    direction: the runner repeats it lower (unsaturate), which is what makes the yaw column measurable."""
    from hydroid.export import derive as X
    from hydroid.io import LoopbackVehicle
    from hydroid.model import leakage as LK
    from hydroid.plans import plans as PL, runner as R
    sp, tr, _, _ = azimuth
    pl = L.Plant(sp, tr, current=(0.03, 0.0), seed=2)
    log = R.run(LoopbackVehicle(pl), PL.quick(sp, thrusters=True), axes=sp.axes(), unsaturate=True)
    assert any(s.get('label') == 'step yaw +18%' for s in log.meta['segments'])
    ds = D.build(log)
    d = X.derive(F.fit(ds, sp, actuator='thrusters'), ds)
    assert d['mixer'] == 'thrust' and not any('steers thrusters' in n for n in d['notes'])
    mix = L.Plant(sp, tr).mixer
    full = tr.reach(sp.top_speed())
    b6 = np.zeros(6)
    b6[[0, 1, 5]] = tr.bias

    def leak(C, Cn, trim):
        mix.C, mix.Cn, mix.trim = C, Cn, trim

        def push(e):
            a, ang = mix.mix(e)
            return tr.thr.wrench(a, ang), a
        return LK.leakage(push, full, [0, 1, 5], b6)
    raw = leak(np.eye(6), np.eye(6), None)
    hyd = leak(d['decoupling'], d['decoupling_negative'], d['trim_effort'])
    assert hyd[0] < 0.5 * raw[0] and hyd[1] <= raw[1] + 1e-3, (raw, hyd)


STEER_URDF = ('<link name="s_link"/><joint name="s_joint" type="{typ}"><parent link="base_link"/>'
              '<child link="s_link"/><origin xyz="-0.5 0 0"/><axis xyz="{ax}"/></joint>'
              '<link name="c_thruster_link"/><joint name="c_j" type="fixed"><parent link="s_link"/>'
              '<child link="c_thruster_link"/></joint>')


@pytest.mark.parametrize('typ,ax,steer,match', [
    ('revolute', '0 0 1', '{joint: nope}', r"hydroid\.yaml:6: no URDF joint 'nope'; revolute joints: s_joint"),
    ('fixed', '0 0 1', '{joint: s_joint}', r"hydroid\.yaml:6: joint 's_joint' is fixed"),
    ('revolute', '1 0 0', '{joint: s_joint}', r'hydroid\.yaml:6: .*turns about the thrust line'),
    ('revolute', '0 0 1', '{joint: s_joint, range: [1, -1]}', r'hydroid\.yaml:6: range must be'),
    ('revolute', '0 0 1', '{joint: s_joint, rate: 2}', r"hydroid\.yaml:6: unknown key 'rate'"),
])
def test_steer_errors_name_sidecar_line(tmp_path, typ, ax, steer, match):
    p = _vehicle(tmp_path, f"thrusters:\n  links: [c_thruster_link]\n  kf: 10\n  per:\n"
                           f"    c_thruster_link: {{steer: {steer}}}\n", extra=STEER_URDF.format(typ=typ, ax=ax))
    with pytest.raises(Y.ConfigError, match=match):
        S.load(p)


# ------------------------------------------------------------------------------------------------ control surfaces
@pytest.fixture(scope='module')
def rudder():
    from hydroid.io import LoopbackVehicle
    from hydroid.plans import plans as PL, runner as R
    sp = S.load(DESC / 'rudder_boat')
    tr = L.truth(sp, seed=3, cg=[0, 0.02, 0], bias=[0, 0, 0.4])
    pl = L.Plant(sp, tr, current=(0.03, 0.0), seed=3)
    prims = PL.quick(sp)
    return sp, tr, pl, prims, D.build(R.run(LoopbackVehicle(pl), prims, axes=sp.axes()))


def test_rudder_plan_turns_at_speed(rudder):
    sp, tr, pl, prims, ds = rudder
    assert sp.axes() == ['surge'] and 'yaw' in sp.surface_axes()
    turns = [p for p in prims if p.axis == 'yaw']
    assert turns and all(p.phases[0][1][0] == pytest.approx(0.6) for p in turns)
    assert ds.surfaces is not None and np.ptp(ds.surfaces) > 0.5


def test_rudder_fit_recovers_lift_and_cg(rudder):
    sp, tr, pl, prims, ds = rudder
    f = F.fit(ds, sp, actuator='thrusters')
    ph = f.physical()
    assert ph.surf.cL[0] / tr.surf.cL[0] == pytest.approx(1.0, abs=0.1)
    assert ph.surf.cD[0] / tr.surf.cD[0] == pytest.approx(1.0, abs=0.3)
    assert abs(f.sol['cgy'] - 0.02) < 3 * max(f.sol.sd('cgy'), 0.003)
    assert abs(ph.bias[2] - 0.4) < 0.1
    fb = F.fit(ds, sp, actuator='body')                        # body gains for the thruster, the rudder as a kind
    assert fb.physical().surf.cL[0] / tr.surf.cL[0] == pytest.approx(1.0, abs=0.15)
    assert not [n for n in fb.sol.names if n[:2] in ('Gp', 'Gn') and n[3] == '5']   # yaw effort is the rudder's


def test_rudder_card_says_no_sway_or_yaw_correction_exists(rudder):
    """The thruster pushes surge only and a rudder pushes sway and yaw together and only with flow: no body-level
    trim or decoupling exists for them, and the notes say so in plain words (not 'withheld: more data')."""
    from hydroid.export import derive as X
    sp, tr, pl, prims, ds = rudder
    d = X.with_uncertainty(F.fit(ds, sp, actuator='thrusters'), ds, draws=20)
    said = [n for n in d['notes'] if n.startswith('no decoupling or trim exists for sway and yaw')]
    assert said and 'surfaces' in said[0] and 'never at rest' in said[0]
    assert d['trim_effort'][1] == 0 and d['trim_effort'][5] == 0


@pytest.mark.parametrize('entry,match', [
    ('{joint: nope, area: 0.02}', r"hydroid\.yaml:4: no URDF joint 'nope'"),
    ('{joint: r_joint}', r'hydroid\.yaml:4: area: .* is required'),
    ('{joint: r_joint, area: 0.02, axis: [1, 0, 0]}', r'hydroid\.yaml:4: the hinge .* lies along the flow'),
    ('{joint: r_joint, area: 0.02, range: [0.1, 0.5]}', r'hydroid\.yaml:4: range must be'),
    ('{joint: r_joint, area: 0.02, chord: 0.1}', r"hydroid\.yaml:4: unknown key 'chord'"),
])
def test_surface_errors_name_sidecar_line(tmp_path, entry, match):
    rud = ('<link name="r_link"/><joint name="r_joint" type="revolute"><parent link="base_link"/>'
           '<child link="r_link"/><origin xyz="-0.6 0 0"/><axis xyz="0 0 1"/></joint>')
    p = _vehicle(tmp_path, f"thrusters: {{links: [a_thruster_link, b_thruster_link], kf: 10}}\nsurfaces:\n"
                           f"  - {entry}\n", extra=rud)
    with pytest.raises(Y.ConfigError, match=match):
        S.load(p)


# ------------------------------------------------------------------------------------------------ sway-yaw added mass
def test_slender_is_auto_from_the_urdf_and_can_be_set(tmp_path):
    assert S.load(DESC / 'torpedo_fins').slender                 # 1.6 m x 0.2 m collision cylinder
    assert not any(S.load(DESC / v).slender for v in ('omni_boat', 'pvc_sub', 'bluerov2_heavy', 'diff_boat'))
    p = _vehicle(tmp_path, "hull: {type: submerged, slender: true}\nthrusters: {match: '*_thruster_link', kf: 10}\n")
    sp = S.load(p)
    assert sp.slender and sp.submerged and F.nominal(sp).M[1, 2] == 0.0   # no collision shapes: strip rule gives 0
    p = _vehicle(tmp_path, "hull: {type: submerged, slender: maybe}\nthrusters: {match: '*_thruster_link', kf: 10}\n")
    with pytest.raises(Y.ConfigError, match=r'hydroid\.yaml:2: slender must be true or false'):
        S.load(p)


def test_m26_recovered_through_the_block():
    from hydroid.io import LoopbackVehicle
    from hydroid.plans import plans as PL, runner as R
    sp = S.load(DESC / 'torpedo_fins')
    tr = L.truth(sp, seed=4, m26=-3.0, bias=[0, 0, 0.2])
    pl = L.Plant(sp, tr, current=(0.02, 0.0), seed=4)
    ds = D.build(R.run(LoopbackVehicle(pl), PL.quick(sp), axes=sp.axes()))
    f = F.fit(ds, sp, actuator='thrusters')
    ph = f.physical()
    scale = np.median(np.diag(ph.M) / np.diag(tr.M))              # the force-scale gauge
    assert abs(f.sol['M26'] - scale * -3.0) < 3 * f.sol.sd('M26') and f.sol['M26'] < 0
    assert ph.M[1, 2] == ph.M[2, 1] == f.sol['M26']
    from hydroid.export import derive as X
    sc = X.speed_curves(ph, np.eye(6) * 10, np.eye(6) * 10, ['sway', 'yaw'])
    assert all(np.isfinite(v['t95']) for v in sc.values())


# ------------------------------------------------------------------------------------------------ command-free fit
COMMAND_KEYS = ('Gp', 'Gn', 'decoupling', 'decoupling_negative', 'trim_effort', 'speed', 'cg_offset',
                'thruster_gain')


@pytest.fixture(scope='module')
def sub_none():
    sp = S.load(DESC / 'pvc_sub')
    tr = L.truth(sp, seed=5, bias=[0.0, 0.0, 0.05], trim=(0.03, -0.04), buoyancy=-0.3)
    pl = L.Plant(sp, tr, current=(0.03, -0.02), seed=5)
    return sp, tr, pl, D.build(drive(pl, steps(sp, reps=2, rest=8.0)))


def test_command_free_fit_finds_what_coasts_show(sub_none):
    from hydroid.export import derive as X
    sp, tr, pl, ds = sub_none
    f = F.fit(ds, sp, actuator='none')
    ph = f.physical()
    assert f.actuator == 'none' and f.n > 500
    assert np.allclose(f.current, pl.cur, atol=0.015)
    M, Mt = np.diag(ph.M), np.diag(tr.M)
    # surge and sway coast for seconds; this sub's yaw dies in ~0.4 s, mostly inside the thrust-decay cut, so its
    # yaw damping is weak here (the test does not claim it)
    assert np.allclose(ph.quad[:2] / M[:2], tr.quad[:2] / Mt[:2], rtol=0.15)
    assert np.allclose(ph.lin[:2] / M[:2], tr.lin[:2] / Mt[:2], rtol=0.15)
    d = X.with_uncertainty(f, ds, draws=30)
    t_true = X.coast_time(Mt[0], tr.lin[0], tr.quad[0], sp.top_speed())
    assert d['coast_t95']['surge'] == pytest.approx(t_true, rel=0.1)
    bv_true = X.steady_speed(tr.lin[2], tr.quad[2], tr.bias[2])
    assert d['bias_velocity'][2] == pytest.approx(bv_true, abs=0.02)
    assert np.degrees(tr.vertical.trim()[0]) == pytest.approx(d['vertical']['roll0_deg'], abs=0.6)
    assert d['vertical']['sink_acceleration'] < 0                                    # floats up (F_net < 0)
    assert not [k for k in COMMAND_KEYS if k in d]                                   # withheld, never guessed
    assert 'net_buoyancy_N' not in d['vertical'] and any('withheld' in n for n in d['notes'])
    assert np.all(np.isnan(f.body_gain().Gp))


def test_command_free_fit_from_odometry_alone(sub_none):
    import copy
    sp, tr, pl, ds = sub_none
    d2 = copy.copy(ds)
    d2.thr = d2.body = None
    f = F.fit(d2, sp, actuator='none')
    assert np.allclose(f.current, pl.cur, atol=0.02)


def test_command_free_card_and_words(sub_none, tmp_path):
    from hydroid import cli
    from hydroid.export import card as XC, derive as X
    sp, tr, pl, ds = sub_none
    f = F.fit(ds, sp, actuator='none')
    card = XC.build(f, X.with_uncertainty(f, ds, draws=20))
    assert 'coast_t95' in card['corrections'] and 'trim_effort' not in card['corrections']
    w = '\n'.join(cli.words(card))
    assert 'trim effort: withheld' in w and 'coasts from top speed' in w and 'sinks at' in w


# ------------------------------------------------------------------------------------------------ roll excitation
def test_roll_doublets_only_where_a_lever_arm_pushes_roll():
    from hydroid.plans import plans as PL
    rolls = lambda v: [p for p in PL.quick(S.load(DESC / v), fit_check=False) if p.axis == 'roll']
    assert len(rolls('pvc_sub')) == 3 and all(p.kind == 'doublet' for p in rolls('pvc_sub'))
    assert not rolls('omni_boat') and not rolls('torpedo_fins')      # a boat; a sub with no roll thrusters


def test_roll_doublets_separate_restoring_from_inertia():
    from hydroid.io import LoopbackVehicle
    from hydroid.plans import plans as PL, runner as R
    sp = S.load(DESC / 'pvc_sub')
    tr = L.truth(sp, seed=6, trim=(0.04, -0.02), buoyancy=-0.2)
    pl = L.Plant(sp, tr, current=(0.02, 0.0), seed=6)
    ds = D.build(R.run(LoopbackVehicle(pl), PL.quick(sp), axes=sp.axes()))
    v, vt = F.fit(ds, sp, actuator='thrusters').physical().vertical, tr.vertical
    assert v.k_p / v.I_p == pytest.approx(vt.k_p / vt.I_p, rel=0.08)   # without the doublets: 8-33 % off
    assert v.d1_p / v.I_p == pytest.approx(vt.d1_p / vt.I_p, rel=0.15)
