"""The drive screen's state, free of curses so it can be tested with key sequences.

Level input (default; works the same in every terminal, tmux and ssh included): a key steps its axis's level and
the level stays until changed. Hold input (only when the terminal reports key releases, kitty protocol): a key
drives its axis while held. Space zeroes everything; Esc zeroes and asks to quit; losing focus zeroes.

Keys (body mode):  w/s surge   a/d sway (a = left)   q/e yaw (q = left)   r/f heave (r = up)   [ ] step size
                   1..9 thruster mode (that thruster), 0 back to body mode   g run the next guided manoeuvre
                   n skip it   m mark   space stop   Esc quit
Thruster mode:     w/s step the selected thruster, 1..9 select another, 0 body mode.
Guided: the next manoeuvre of the plan runs by itself (any key stops it and keeps the vehicle still).
Body efforts are FRD (hydroid's frame); the ROS layer converts to the vehicle's FLU.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..model.actuators import AXES

BODY_KEYS = {'w': (0, 1), 's': (0, -1), 'd': (1, 1), 'a': (1, -1), 'e': (5, 1), 'q': (5, -1),
             'f': (2, 1), 'r': (2, -1)}
STEPS = (0.05, 0.1, 0.2)


@dataclass
class DriveState:
    axes: list                                  # actuated axes (names)
    n_thr: int = 0
    thr_names: tuple = ()
    can_thrusters: bool = False                 # a per-thruster output is configured
    limit: float = 1.0
    step_i: int = 1
    mode: str = 'body'                          # body | thruster
    levels: np.ndarray = field(default_factory=lambda: np.zeros(6))
    thr: np.ndarray = None
    sel: int = 0
    hold: bool = False                          # hold input (key releases available)
    held: set = field(default_factory=set)
    guided: list = field(default_factory=list)  # primitives still to run
    macro: list = None                          # [(t_end, command, space, label)] of the running manoeuvre
    message: str = ''
    quit: bool = False
    marks: list = field(default_factory=list)

    def __post_init__(self):
        if self.thr is None:
            self.thr = np.zeros(self.n_thr)

    @property
    def step(self):
        return STEPS[self.step_i]

    def zero(self, why=''):
        self.levels[:] = 0.0
        self.thr[:] = 0.0
        self.held.clear()
        self.macro = None
        if why:
            self.message = why

    def key(self, k, kind='press', now=0.0):
        """One key event. kind: press | repeat | release (release only arrives with hold input)."""
        if self.macro is not None and kind == 'press':
            self.zero('manoeuvre stopped')
            return
        if kind == 'release':
            self.held.discard(k)
            return
        if k == ' ':
            self.zero('stopped')
        elif k == '\x1b':
            self.zero()
            self.quit = True
        elif k == 'focus-out':
            self.zero('focus lost: stopped')
        elif k in '[]' and len(k) == 1:
            self.step_i = max(0, min(len(STEPS) - 1, self.step_i + (1 if k == ']' else -1)))
            self.message = f'step {self.step:.0%}'
        elif k == '0':
            self.mode = 'body'
            self.thr[:] = 0.0
            self.message = 'body mode'
        elif k.isdigit():
            j = int(k) - 1
            if not self.can_thrusters:
                self.message = 'no per-thruster output configured (io.thrusters in hydroid.yaml)'
            elif j < self.n_thr:
                self.levels[:] = 0.0
                self.mode, self.sel = 'thruster', j
                self.message = f'thruster {self.thr_names[j] if self.thr_names else j + 1}'
        elif k == 'm':
            self.marks.append(now)
            self.message = 'marked'
        elif k == 'n' and self.guided:
            self.guided.pop(0)
        elif k == 'g':
            self.start_guided(now)
        elif self.mode == 'thruster' and k in ('w', 's'):
            d = self.step if k == 'w' else -self.step
            self.thr[self.sel] = float(np.clip(self.thr[self.sel] + d, -self.limit, self.limit))
        elif self.mode == 'body' and k in BODY_KEYS:
            i, sgn = BODY_KEYS[k]
            if AXES[i] not in self.axes:
                self.message = f'{AXES[i]}: this vehicle cannot push it on its own'
                return
            if self.hold:
                self.held.add(k)
            else:
                self.levels[i] = float(np.clip(round((self.levels[i] + sgn * self.step) / 0.05) * 0.05,
                                               -self.limit, self.limit))

    def start_guided(self, now):
        if not self.guided:
            self.message = 'nothing left to guide: quit to fit'
            return
        p = self.guided.pop(0)
        self.zero()
        t, steps = now, []
        for dur, cmd, phase in p.phases:
            t += dur
            steps.append((t, np.asarray(cmd, float), p.space, f'{p.label} · {phase}'))
        self.macro = steps
        self.message = p.instruction()

    def command(self, now=0.0):
        """('body', e6) or ('thrusters', a) to send now."""
        if self.macro is not None:
            while self.macro and now >= self.macro[0][0]:
                self.macro.pop(0)
            if not self.macro:
                self.macro = None
                self.message = 'manoeuvre done'
            else:
                _, cmd, space, _ = self.macro[0]
                return space, cmd
        if self.mode == 'thruster':
            return 'thrusters', self.thr.copy()
        if self.hold:
            e = np.zeros(6)
            for k in self.held:
                i, sgn = BODY_KEYS[k]
                e[i] += sgn * min(self.limit, 4 * self.step)
            return 'body', np.clip(e, -self.limit, self.limit)
        return 'body', self.levels.copy()

    def remaining(self, now):
        if self.macro:
            return self.macro[-1][0] - now, self.macro[0][3]
        return None
