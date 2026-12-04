"""The drive screen in a real terminal (tmux), on the loopback: keys step levels, space stops, and a closed terminal
(an ssh link dropping: SIGHUP, or a hung-up tty that curses would otherwise read as 'no key') stops the vehicle
through the same path as Ctrl-C. Skipped without tmux.
Uses its own tmux server (-L), so it never touches a user's sessions."""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which('tmux') is None, reason='tmux not installed')


def tmux(*args, sock):
    return subprocess.run(['tmux', '-L', sock, *args], capture_output=True, text=True, timeout=20)


@pytest.fixture
def screen(tmp_path):
    sock = f'hydroid-test-{os.getpid()}'
    rc = tmp_path / 'rc'
    cmd = (f"cd {ROOT} && HYDROID_DATA={tmp_path} PYTHONPATH={ROOT} {sys.executable} bin/hydroid drive "
           f"--loopback --vehicle descriptions/omni_boat 2>{tmp_path / 'err'}; echo $? > {rc}")
    # the wrapper shell dies with the terminal; the exit status is then read from the err file instead
    tmux('new-session', '-d', '-s', 'd', '-x', '120', '-y', '40', 'sh', '-c', cmd, sock=sock)

    def pane():
        return tmux('capture-pane', '-p', '-t', 'd', sock=sock).stdout

    def wait_for(text, timeout=15.0):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            out = pane()
            if text in out:
                return out
            time.sleep(0.3)
        raise AssertionError(f'{text!r} never appeared:\n{pane()}')

    yield dict(sock=sock, pane=pane, wait_for=wait_for, rc=rc, err=tmp_path / 'err')
    tmux('kill-server', sock=sock)


def _line(out, name):
    return next(l for l in out.splitlines() if l.strip().startswith(name))


def test_keys_step_levels_and_space_stops(screen):
    screen['wait_for']('hydroid drive')
    tmux('send-keys', '-t', 'd', 'w', 'w', 'w', 'a', sock=screen['sock'])
    out = screen['wait_for']('+30%')
    assert '+30%' in _line(out, 'surge')
    assert '-10%' in _line(out, 'sway')
    tmux('send-keys', '-t', 'd', 'Space', sock=screen['sock'])
    time.sleep(1.0)
    out = screen['pane']()
    assert '+0%' in _line(out, 'surge') and '+0%' in _line(out, 'sway')
    tmux('send-keys', '-t', 'd', 'Escape', sock=screen['sock'])
    t0 = time.monotonic()
    while not screen['rc'].exists() and time.monotonic() - t0 < 15:
        time.sleep(0.2)
    assert screen['rc'].exists(), 'Esc did not quit'


def test_closed_terminal_stops_like_ctrl_c(screen):
    screen['wait_for']('hydroid drive')
    tmux('send-keys', '-t', 'd', 'w', 'w', sock=screen['sock'])
    screen['wait_for']('+20%')
    tmux('kill-session', '-t', 'd', sock=screen['sock'])          # the terminal goes away: SIGHUP
    t0 = time.monotonic()
    while 'stopped' not in screen['err'].read_text() and time.monotonic() - t0 < 15:
        time.sleep(0.2)
    assert 'stopped (the vehicle was sent neutral)' in screen['err'].read_text()
    time.sleep(1.0)
    left = subprocess.run(['pgrep', '-f', f"HYDROID_DATA={screen['err'].parent}"], capture_output=True, text=True)
    assert not left.stdout.strip(), 'drive still running after its terminal closed'
