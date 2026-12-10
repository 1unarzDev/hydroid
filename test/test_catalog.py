"""Schema tests of the real-platform data catalog (lab.data.catalog) on small synthetic fixtures (test/fixtures/
catalog, written by make_fixtures.py; no real data): every raw-format parser -> Log -> catalog.check() == [],
plus the role guard and the platform split."""
from __future__ import annotations

import io
import shutil
from pathlib import Path

import numpy as np
import pytest

from lab.data import catalog as C

FIX = Path(__file__).resolve().parent / 'fixtures' / 'catalog'


def _ok(log, spec):
    errs = C.check(log, spec)
    assert errs == [], errs
    od = log['odom']
    assert od.t.size > 10 and np.all(np.isfinite(od['pos']))
    return log


# ------------------------------------------------------------------------------------------------ parsers
def test_ulog_reader_and_px4_log():
    from lab.data import px4, ulog
    u = ulog.read(FIX / 'tiny.ulg')
    assert u.info['ver_hw'] == 'TESTBOAT' and u.params['CA_AIRFRAME'] == 6
    lp = u.data[('vehicle_local_position', 0)]
    assert len(lp) == 200 and abs(lp['vx'][0] - 0.3) < 1e-6
    am = u.data[('actuator_motors', 0)]
    assert am['control'][0, 0] == pytest.approx(0.4)        # trailing padding dropped; arrays as subarrays
    log = px4.to_log(u, {'id': 'fixture'})
    assert log.meta['sitl'] is False
    spec = px4.spec(log)
    assert spec.n == 2                                        # differential pair from RD_WHEEL_TRACK
    _ok(log, spec)
    assert np.allclose(log['thrusters']['a'][:, :2], [0.4, 0.5])
    assert log['odom']['rpy'][-1, 2] == pytest.approx(0.05 * 19.9, abs=1e-3)


def test_rosbag_reader_and_ariel(tmp_path):
    from lab.data import ariel, rosbag1
    raw = (FIX / 'tiny.bag').read_bytes()
    topics = {t for t, *_ in rosbag1.messages(io.BytesIO(raw))}
    assert '/camera' in topics and '/mavros/rc/out' in topics
    root = tmp_path / 'ariel'
    (root / 'raw').mkdir(parents=True)
    (root / 'derived').mkdir()
    shutil.copy(FIX / 'traj_01_mocap.tum', root / 'raw')
    shapes = ariel.extract(io.BytesIO(raw), root / 'derived' / 'traj_01.npz')
    assert shapes['mavros__rc__out'][0] == 100 and shapes['qualisys__ariel__pose'][0] == 100
    assert ariel.sessions(root) == ['traj_01']
    log = ariel.load('traj_01', root)
    _ok(log, ariel.spec(log))
    assert np.allclose(log['thrusters']['a'][0, :2], [0.125, -0.125])
    assert log['depth']['z'].max() == pytest.approx(0.0, abs=1e-9)          # constant pressure = surface ref
    od = log['odom']
    assert np.median(od['lin'][:, 0]) == pytest.approx(0.4, abs=0.02)       # forward in FRD
    assert np.median(od['ang'][:, 2]) == pytest.approx(-0.1, abs=0.02)      # CCW about z-up = negative r in FRD
    assert np.median(log['imu']['gyro'][:, 2]) == pytest.approx(-0.1)       # FLU -> FRD


def test_msgpack_and_deepleng(tmp_path):
    from lab.data import deepleng, msgpack_lite as M
    d = M._D((FIX / 'deepleng' / 'ctd.msg').read_bytes())
    n = d.map_len()
    assert n == 2
    assert d.decode() == 'sensor_ctd.pressure_samples'
    d.skip()                                                  # skip must land exactly on the next key
    assert d.decode() == 'sensor_ctd.depth_samples'
    root = tmp_path / 'deepleng'
    (root / 'derived').mkdir(parents=True)
    deepleng.extract(FIX / 'deepleng', root / 'derived' / '7035064.npz')
    assert deepleng.sessions(root) == ['7035064']
    log = deepleng.load('7035064', root)
    spec = deepleng.spec(log)
    _ok(log, spec)
    a = log['thrusters']['a']
    assert np.all(a[:, 0] > 0.99)                             # negative main speed = forward
    assert np.max(np.abs(a[:, 1:])) <= 1.5
    assert np.allclose(np.median(log['odom']['lin'], 0), [0.5, 0, 0], atol=1e-9)   # DVL rotated 45 deg to body
    assert np.allclose(np.median(log['imu']['acc'], 0), [-0.3, 0, -9.8])  # IMU 180 deg about z, then FLU -> FRD
    assert np.median(log['imu']['gyro'][:, 2]) == pytest.approx(-0.02)
    assert np.median(log['depth']['z']) == pytest.approx(2.0)
    assert 'main_status' in log


def test_wpcc(tmp_path):
    from lab.data import wpcc
    root = FIX / 'wpcc'
    assert wpcc.sessions(root) == ['1']
    log = wpcc.load('1', root)
    spec = wpcc.spec(log, root)
    _ok(log, spec)
    assert len(spec.surfaces) == 2 and log['surfaces']['a'].shape[1] == 2
    assert np.median(log['odom']['lin'][:, 0]) == pytest.approx(0.9, abs=0.05)


def test_swamp(tmp_path, monkeypatch):
    from lab.data import swamp
    monkeypatch.setattr(swamp, 'BTS', tmp_path / 'none')
    root = tmp_path / 'swamp'
    (root / 'raw').mkdir(parents=True)
    shutil.copy(FIX / 'swamp_zigzag.csv', root / 'raw' / 'zigzag.csv')
    assert swamp.sessions(root) == ['zigzag_az60_rpm1600']
    log = swamp.load('zigzag_az60_rpm1600', root)
    spec = swamp.spec(log)
    _ok(log, spec)
    assert np.all(np.diff(log['odom'].t) > 0)                 # quantised stamps spread
    assert np.median(log['odom']['lin'][5:-5, 0]) == pytest.approx(0.6, abs=0.05)
    assert log['steer']['a'].shape[1] == len(spec.steered) == 4


def test_otter():
    from lab.data import otter
    root = FIX / 'otter'
    assert otter.sessions(root) == ['logs/2024-03-07_15-26-00']
    log = otter.load('logs/2024-03-07_15-26-00', root)
    _ok(log, otter.spec(log))
    a = log['thrusters']['a']
    assert np.allclose(a, a[0]) and a[0, 0] == pytest.approx(50.0 / 119.7, abs=1e-6)   # tau_X 100 N split evenly
    assert np.allclose(log['body']['e'][:, 0], 0.5)


def test_mbari(tmp_path):
    from lab.data import mbari
    root = tmp_path / 'mbari'
    shutil.copytree(FIX / 'mbari', root)
    s = 'veh__202401010000_202401010100'
    assert mbari.sessions(root) == [s]
    assert mbari.platform_of(s) == 'mbari:veh'
    log = mbari.load(s, root)
    spec = mbari.spec(log)
    _ok(log, spec)
    assert log['surfaces']['a'].shape[1] == len(spec.surfaces) == 2
    assert log['thrusters']['a'][0, 0] == pytest.approx(30.0 / mbari.PROP_REF)


# ------------------------------------------------------------------------------------------------ catalog
def test_registry_fields_and_split_policy():
    roles = {'prior', 'validation', 'final'}
    for d in C.DATASETS.values():
        assert d.role in roles and d.licence and d.url and d.citation and d.module
        assert all(r in roles for r in d.role_by_platform.values())
    assert C.get('mbari_lrauv').role_by_platform == {'mbari:triton': 'validation', 'mbari:aku': 'validation'}
    assert {'cnu_tug1', 'milliampere'}.isdisjoint(C.DATASETS)


def test_role_guard_and_split(monkeypatch, tmp_path):
    from lab.data import mbari
    root = tmp_path / 'mbari'
    (root / 'derived').mkdir(parents=True)
    src = FIX / 'mbari' / 'derived' / 'veh__202401010000_202401010100.npz'
    for v in ('tethys', 'triton'):
        shutil.copy(src, root / 'derived' / f'{v}__202401010000_202401010100.npz')
    monkeypatch.setattr(mbari, 'ROOT', root)
    monkeypatch.setattr(C, 'DATASETS', {'mbari_lrauv': C.DATASETS['mbari_lrauv']})
    got = dict(C.sessions('mbari_lrauv'))
    assert got == {'tethys__202401010000_202401010100': 'prior', 'triton__202401010000_202401010100': 'validation'}
    with pytest.raises(PermissionError):
        C.load('mbari_lrauv', 'triton__202401010000_202401010100')
    log = C.load('mbari_lrauv', 'triton__202401010000_202401010100', heldout_ok=True)
    assert log.meta['catalog_role'] == 'validation' and log.meta['platform'] == 'mbari:triton'
    seen = [(n, s) for n, s, _, _ in C.iter_logs('prior')]
    assert seen == [('mbari_lrauv', 'tethys__202401010000_202401010100')]
    assert C.check_split()
    # a platform listed in two roles must fail the split check
    monkeypatch.setattr(C, 'platforms', lambda role=None: {'x:y': {'prior', 'validation'}})
    with pytest.raises(AssertionError):
        C.check_split()
