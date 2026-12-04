"""Sinks (hydroid.io.sinks): which one a sidecar picks and its strict checks, the RC channel map, and the tether sink
against tether's virtual board (deadman, close, signals). Pure: no ROS. tether is skipped when it is not beside
hydroid (~/worktrees/tether, or $TETHER_SRC)."""
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from hydroid import yamlio as Y
from hydroid.describe import spec as S
from hydroid.io import LoopbackVehicle
from hydroid.io import sinks as SK

DESC = Path(__file__).resolve().parents[1] / 'descriptions'
TETHER = Path(os.environ.get('TETHER_SRC', '~/worktrees/tether')).expanduser()


def io(text):
    return Y.loads(text, 'hydroid.yaml')


# ---------------------------------------------------------------------------------------------- selection + checks
def test_sink_selection_defaults_to_twist_and_watch_gets_none():
    assert SK.kind({'odom': '/o'}) == 'twist'
    assert SK.kind({'odom': '/o', 'sink': 'tether'}) == 'tether'
    assert SK.kind({'odom': '/o', 'sink': 'tether'}, observe=True) == 'none'
    for name in ('omni_boat', 'diff_boat', 'pvc_sub', 'bluerov2_heavy'):      # reference sidecars still load
        assert SK.kind(S.load(DESC / name).io) == 'twist'


@pytest.mark.parametrize('text,match', [
    ('odom: /o\nbogus: 1\n', "hydroid.yaml:1: unknown key 'bogus' in io"),
    ('odom: /o\nsink: pwm\n', 'io.sink must be one of'),
    ('odom: /o\nsink: thrusters\n', 'needs io.thrusters_out'),
    ('odom: /o\nsink: tether\n', 'needs io.tether'),
    ('odom: /o\nsink: tether\ntether: {group: g, pins: 3}\n', "hydroid.yaml:3: unknown key 'pins' in io.tether"),
    ('odom: /o\ntether: {group: g}\n', 'io.tether is set but io.sink is twist'),
    ('odom: /o\nrc: {}\n', 'add sink: mavros_rc'),
    ('odom: /o\nsink: mavros_rc\nrc: {chanels: {}}\n', "unknown key 'chanels' in io.rc"),
    ('odom: /o\nsink: mavros_rc\nrc: {channels: {surge: 5, sway: 5}}\n', 'distinct channel numbers'),
    ('odom: /o\nsink: mavros_rc\nrc: {channels: {forward: 5}}\n', "unknown axis 'forward'"),
    ('odom: /o\nsink: mavros_rc\nrc: {channels: {surge: 19}}\n', 'distinct channel numbers 1..18'),
    ('odom: /o\nsink: mavros_rc\nrc: {reversed: [roll], channels: {surge: 5}}\n', 'reversed names an axis'),
    ('odom: /o\nthrusters: {topic: /t, nuetral: 1500}\n', "unknown key 'nuetral' in io.thrusters"),
])
def test_io_is_checked_strictly(text, match):
    with pytest.raises(Y.ConfigError, match=match):
        SK.check_io(io(text))


def test_good_io_blocks_pass():
    SK.check_io(io('odom: /o\ncommand: /c\nthrusters_out: {topic: /t}\nsink: thrusters\n'))
    SK.check_io(io('odom: /o\nsink: tether\ntether: {group: thrusters, map: pins.yaml}\n'))
    SK.check_io(io('odom: /o\nsink: mavros_rc\n'))


def test_sidecar_io_errors_name_the_file_and_line(tmp_path):
    text = (DESC / 'diff_boat' / 'hydroid.yaml').read_text().replace('io:', 'io:\n  sink: rc', 1)
    (tmp_path / 'hydroid.yaml').write_text(text)
    for f in (DESC / 'diff_boat').iterdir():
        if f.name != 'hydroid.yaml':
            (tmp_path / f.name).write_bytes(f.read_bytes())
    line = text.splitlines().index('io:') + 2          # the io mapping starts on its first key
    with pytest.raises(Y.ConfigError, match=rf'hydroid.yaml:{line}: io.sink must be one of'):
        S.load(tmp_path)


# ---------------------------------------------------------------------------------------------- RC mapping
def test_rc_neutral_and_unmapped_channels():
    rc = SK.rc_config()
    ch = SK.rc_pwm(np.zeros(6), rc)
    assert len(ch) == 18 and ch[:6] == [1500] * 6 and ch[6:] == [SK.RC_NOCHANGE] * 12
    assert SK.rc_release(rc) == [0] * 6 + [SK.RC_NOCHANGE] * 12


@pytest.mark.parametrize('axis,channel,pwm', [
    (0, 5, 1900),        # surge forward: forward channel up
    (1, 6, 1900),        # sway to starboard (FRD +Y): lateral up (right)
    (2, 3, 1100),        # heave down (FRD +Z): throttle DOWN (ArduSub throttle up = ascend)
    (3, 2, 1900),        # roll starboard-down: roll up (right)
    (4, 1, 1900),        # pitch nose up (FRD +M): pitch up
    (5, 4, 1900),        # yaw right (FRD +N, clockwise from above): yaw up
])
def test_rc_signs_per_axis(axis, channel, pwm):
    e = np.zeros(6)
    e[axis] = 1.0
    ch = SK.rc_pwm(e, SK.rc_config())
    assert ch[channel - 1] == pwm
    assert all(c == 1500 for i, c in enumerate(ch[:6]) if i != channel - 1)


def test_rc_scaling_clipping_override_and_reversed():
    rc = SK.rc_config(io('channels: {surge: 3, yaw: 1}\nneutral: 1520\nspan: 300\nreversed: [yaw]\n'))
    ch = SK.rc_pwm([0.5, 0.9, 0.9, 0.9, 0.9, 2.0], rc)          # unmapped axes ignored, effort clipped to 1
    assert ch[2] == 1670 and ch[0] == 1220
    assert [c for i, c in enumerate(ch) if i not in (0, 2)] == [SK.RC_NOCHANGE] * 16
    assert SK.rc_pwm([np.nan] * 6, rc)[2] == 1520                # NaN is neutral, never a full command


# ---------------------------------------------------------------------------------------------- log meta
class _MetaVehicle(LoopbackVehicle):
    meta = {'io_sink': 'tether', 'mixer': {'owner': 'hydroid'}}


def test_vehicle_meta_reaches_the_log():
    from hydroid import loopback as L
    from hydroid.drive.session import Session
    sp = S.load(DESC / 'omni_boat')
    sess = Session(_MetaVehicle(L.faulty(sp, 0)), sp, meta={'plan': 'x'})
    sess.tick()
    m = sess.log().meta
    assert m['mixer'] == {'owner': 'hydroid'} and m['plan'] == 'x' and m['vehicle'] == sp.name


# ---------------------------------------------------------------------------------------------- tether sink
MAP = """boards: {main: {type: virtual}}
pins:
  t_fl: {at: main/1, kind: esc}
  t_fr: {at: main/2, kind: esc}
  t_rr: {at: main/3, kind: esc}
  t_rl: {at: main/4, kind: esc}
  t_power: {at: main/5, kind: switch}
  t_a: {at: main/6, kind: esc}
  t_b: {at: main/7, kind: esc}
groups:
  thrusters: {pins: [t_fl, t_fr, t_rr, t_rl], power: t_power}
  pair: {pins: [t_a, t_b]}
"""


@pytest.fixture
def tether(tmp_path, monkeypatch):
    if not (TETHER / 'tether' / 'claim.py').is_file():
        pytest.skip(f'tether not found at {TETHER}')
    monkeypatch.syspath_prepend(str(TETHER))
    t = pytest.importorskip('tether')
    from tether.drivers import virtual
    monkeypatch.setenv('TETHER_LOCKS', str(tmp_path / 'locks'))
    (tmp_path / 'pins.yaml').write_text(MAP)
    monkeypatch.setenv('TETHER_MAP', str(tmp_path / 'pins.yaml'))
    virtual.LINES.clear()
    yield virtual
    virtual.LINES.clear()
    assert t


def _safe(group):
    return all(m.value == m.kind.safe(m.params) for m in group.members)


def test_tether_body_effort_goes_through_hydroids_mixer(tether):
    sp = S.load(DESC / 'omni_boat')
    sink = SK.TetherSink(sp, {'group': 'thrusters'})
    try:
        assert sink.caps == {'body', 'thrusters'} and _safe(sink.group) and sink.group.powered
        e = np.array([0.5, 0, 0, 0, 0, 0.2])
        sink.send_body(e)
        a = SK.own_mixer(sp)(e)
        want = [m.kind.effort(x, m.params) for m, x in zip(sink.group.members, a)]
        assert [m.value for m in sink.group.members] == want and not _safe(sink.group)
        assert tether.LINES['main/1'].value == sink.group.members[0].level
        assert np.allclose(sink.sample()['thrusters']['a'], a)
        assert sink.meta['mixer']['owner'] == 'hydroid' and sink.meta['mixer']['space'] == 'thrust'
        assert sink.meta['tether_pins'] == ['t_fl', 't_fr', 't_rr', 't_rl']
        assert np.allclose(sink.meta['mixer']['A'], sp.allocation())
    finally:
        sink.close()
    assert tether.LINES == {}                          # safe, then released (virtual lines closed)


def test_tether_deadman_makes_pins_safe_after_silence(tether):
    sink = SK.TetherSink(S.load(DESC / 'omni_boat'), {'group': 'thrusters'})
    try:
        for _ in range(10):                            # commands at 20 Hz keep it driving
            sink.send_thrusters([0.4, -0.4, 0.4, -0.4])
            time.sleep(0.05)
        assert not _safe(sink.group)
        t0 = time.monotonic()
        while not _safe(sink.group) and time.monotonic() - t0 < 1.0:
            time.sleep(0.01)
        assert _safe(sink.group) and time.monotonic() - t0 <= 0.6
        assert sink.group.powered                       # deadman is neutral, not a release
    finally:
        sink.close()


def test_tether_close_is_safe_idempotent_and_frees_the_pins(tether):
    sp = S.load(DESC / 'omni_boat')
    sink = SK.TetherSink(sp, {'group': 'thrusters'})
    sink.send_body([0.8, 0, 0, 0, 0, 0])
    lines = dict(tether.LINES)
    sink.close()
    sink.close()
    safe = {m.spec.at: m.kind.primitive(m.kind.safe(m.params), m.params) for m in sink.group.members}
    assert all(lines[k].value == v for k, v in safe.items()) and lines['main/5'].value is False
    sink.send_body([0.8, 0, 0, 0, 0, 0])               # after close: ignored, nothing reopened
    assert tether.LINES == {}
    SK.TetherSink(sp, {'group': 'thrusters'}).close()  # the locks went with close


def test_tether_signal_closes_then_chains(tether):
    seen = []
    prev = signal.signal(signal.SIGHUP, lambda s, f: seen.append(s))
    try:
        sink = SK.TetherSink(S.load(DESC / 'omni_boat'), {'group': 'thrusters'})
        sink.send_body([0.5, 0, 0, 0, 0, 0])
        os.kill(os.getpid(), signal.SIGHUP)
        time.sleep(0.05)
        assert sink._closed and tether.LINES == {} and seen == [signal.SIGHUP]
        assert signal.getsignal(signal.SIGHUP) != sink._on_signal       # handler restored
    finally:
        signal.signal(signal.SIGHUP, prev)


def test_tether_errors_are_plain(tether):
    sp = S.load(DESC / 'omni_boat')
    with pytest.raises(ValueError, match='group pair has 2 pins; the description has 4'):
        SK.TetherSink(sp, {'group': 'pair'})
    with pytest.raises(ValueError, match='io.sink tether:.*nope'):
        SK.TetherSink(sp, {'group': 'nope'})
    held = SK.TetherSink(sp, {'group': 'thrusters'})
    try:
        with pytest.raises(ValueError, match='held by'):
            SK.TetherSink(sp, {'group': 'thrusters'})
    finally:
        held.close()


def test_core_import_does_not_load_tether():
    import subprocess
    code = 'import hydroid.io.sinks, hydroid.describe.spec, sys; print("tether" in sys.modules)'
    out = subprocess.run([sys.executable, '-c', code], cwd=Path(__file__).resolve().parents[1],
                         capture_output=True, text=True, timeout=60)
    assert out.stdout.strip() == 'False', out.stderr
