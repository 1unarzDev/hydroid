"""The curses drive screen: telemetry, the command being sent, coverage and what to do next.

    hydroid drive [--vehicle DIR]        (astro drive: `astro hydroid drive`)

Everything that decides what is sent lives in hydroid.drive.state (tested without a terminal); this file only reads
keys and draws. Key releases (hold-to-drive) are used when the terminal reports them (kitty keyboard protocol);
otherwise keys step levels, which behaves the same everywhere (tmux, ssh, plain terminals).
"""
from __future__ import annotations

import curses
import os
import sys
import time

import numpy as np

from ..model.actuators import AXES
from . import look
from .session import TICK

KITTY_ON, KITTY_OFF = '\x1b[>11u', '\x1b[<u'
FOCUS_ON, FOCUS_OFF = '\x1b[?1004h', '\x1b[?1004l'


def _kitty_events(buf):
    """Parse CSI-u key events ('\x1b[CODE;MODS:EVENTu'); returns (events, rest). event 1 press, 2 repeat, 3 release."""
    out = []
    while buf:
        if buf.startswith('\x1b[I'):
            buf = buf[3:]
            continue
        if buf.startswith('\x1b[O'):
            out.append(('focus-out', 'press'))
            buf = buf[3:]
            continue
        if buf.startswith('\x1b['):
            end = next((i for i, c in enumerate(buf[2:], 2) if c.isalpha() or c == '~'), None)
            if end is None:
                break
            body, term = buf[2:end], buf[end]
            buf = buf[end + 1:]
            if term == 'u':
                parts = body.split(';')
                code = int(parts[0].split(':')[0] or 0)
                ev = int(parts[1].split(':')[1]) if len(parts) > 1 and ':' in parts[1] else 1
                kind = {1: 'press', 2: 'repeat', 3: 'release'}.get(ev, 'press')
                out.append(('\x1b' if code == 27 else chr(code), kind))
            continue
        out.append((buf[0], 'press'))
        buf = buf[1:]
    return out, buf


def _draw(scr, sess, utf, acc, kitty):
    st, s = sess.state, sess.last
    scr.erase()
    h, w = scr.getmaxyx()
    put = look.put
    put(scr, 0, 0, f' hydroid drive · {sess.spec.name}', curses.A_BOLD | acc)
    put(scr, 0, max(0, w - 34), ('hold keys' if st.hold else 'level keys') + f' · step {st.step:.0%}', curses.A_DIM)
    od = s.get('odom')
    y = 2
    if od is not None:
        u, v, wz = od['lin'][0], od['lin'][1], od['ang'][2]
        put(scr, y, 1, f'speed  u {u:+.2f} m/s   v {v:+.2f} m/s   r {np.degrees(wz):+6.1f} °/s   '
                       f'heading {np.degrees(od["rpy"][2]) % 360:5.1f}°')
        if sess.spec.submerged:
            z = s.get('depth', {}).get('z', od['pos'][2])
            put(scr, y + 1, 1, f'depth  {float(np.ravel(z)[0]):.2f} m   w {od["lin"][2]:+.2f} m/s   '
                               f'roll {np.degrees(od["rpy"][0]):+.1f}°  pitch {np.degrees(od["rpy"][1]):+.1f}°')
    else:
        put(scr, y, 1, 'no odometry yet', curses.A_BOLD)
    if 'battery' in s:
        put(scr, y, max(0, w - 14), f'{float(np.ravel(s["battery"]["v"])[0]):5.1f} V', curses.A_DIM)
    y += 3
    space, cmd = st.command(sess.veh.now()) if not sess.observe else ('body', np.zeros(6))
    put(scr, y, 1, 'command' if not sess.observe else 'watching (hydroid sends nothing)', curses.A_BOLD)
    y += 1
    if space == 'body':
        for i, a in enumerate(AXES):
            if a in sess.spec.axes():
                put(scr, y, 3, f'{a:<6} {cmd[i]:+5.0%} {look.bar(abs(cmd[i]), 20, utf)}')
                y += 1
    else:
        for j, nm in enumerate(st.thr_names or range(len(cmd))):
            put(scr, y, 1, look.mark(j == st.sel, utf) + f'{nm!s:<8} {cmd[j]:+5.0%}', curses.A_BOLD if j == st.sel else 0)
            y += 1
    if 'thrusters' in s:
        a = np.ravel(s['thrusters']['a'])
        put(scr, y, 3, 'thrusters ' + ' '.join(f'{x:+.2f}' for x in a), curses.A_DIM)
        y += 1
    y += 1
    put(scr, y, 1, f'coverage {sess.cov.total():4.0%}', curses.A_BOLD)
    for a in sess.cov.axes:
        y += 1
        put(scr, y, 3, f'{a:<6} {look.bar(sess.cov.fraction(a), 20, utf)}')
    y += 2
    rem = st.remaining(sess.veh.now())
    if rem:
        put(scr, y, 1, f'running: {rem[1]}  {rem[0]:.0f} s (any key stops)', curses.A_BOLD | acc)
    else:
        nxt = sess.cov.needed(2)
        if st.guided:
            put(scr, y, 1, f'g runs next: {st.guided[0].label}', acc)
            y += 1
        for t in nxt:
            put(scr, y, 1, f'do next: {t}', curses.A_DIM)
            y += 1
    put(scr, h - 2, 1, st.message[:w - 2])
    keys = ('w/s surge  a/d sway  q/e yaw  r/f heave  [ ] step  1-9 thruster  0 body  g guided  m mark  '
            'space stop  Esc quit')
    put(scr, h - 1, 1, keys[:w - 2], curses.A_DIM)
    scr.refresh()


def _terminal_alive():
    """A hung-up terminal (closed window, dropped ssh link) gives curses no keys and no error: the loop would keep
    driving at the last level. A hung-up tty fails tcgetattr (EIO) and the process is reparented when its terminal's
    session ends, so either stops the vehicle like Ctrl-C."""
    import termios
    try:
        termios.tcgetattr(sys.stdin.fileno())
    except (termios.error, OSError, ValueError):
        raise KeyboardInterrupt('terminal closed') from None


def run(sess):
    """Drive until Esc. Returns the session (log in sess.log())."""
    def main(scr):
        curses.curs_set(0)
        scr.nodelay(True)
        utf, acc = look.utf8(), look.accent()
        kitty = os.environ.get('TERM', '').startswith('xterm-kitty') or os.environ.get('KITTY_WINDOW_ID')
        if kitty:
            sys.stdout.write(KITTY_ON + FOCUS_ON)
            sys.stdout.flush()
            sess.state.hold = True
        buf = ''
        next_t = time.monotonic()
        last_check = 0.0
        try:
            while not sess.state.quit:
                if time.monotonic() - last_check > 0.5:
                    last_check = time.monotonic()
                    _terminal_alive()
                try:
                    while True:
                        ch = scr.get_wch()
                        buf += ch if isinstance(ch, str) else ''
                except curses.error:
                    pass
                events, buf = _kitty_events(buf)
                for k, kind in events:
                    sess.state.key(k, kind, now=sess.veh.now())
                sess.tick()
                _draw(scr, sess, utf, acc, kitty)
                if not getattr(sess.veh, 'realtime', False):      # a ROS vehicle's sleep() already paces it
                    next_t += TICK
                    time.sleep(max(0.0, next_t - time.monotonic()))
        finally:
            sess.stop()
            if kitty:
                sys.stdout.write(KITTY_OFF + FOCUS_OFF)
                sys.stdout.flush()
    try:
        curses.wrapper(main)
    except curses.error:
        # restoring a hung-up terminal fails after the vehicle was already stopped (main's finally): report the
        # stop, not the cosmetic error
        _terminal_alive()
        raise
    return sess
