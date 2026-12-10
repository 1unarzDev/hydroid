"""What the data already cover and what is still needed: seconds of steady, single-axis driving per axis, sign and
effort band. Used by the TUI (coverage bars, "do next" prompts) and by ``hydroid watch`` while a person drives."""
from __future__ import annotations

import numpy as np

from ..model.actuators import AXES

BANDS = ((0.2, 0.45), (0.45, 0.75), (0.75, 1.01))
TARGET_S = 6.0                 # steady seconds wanted per (axis, sign, band)
STILL_S = 15.0


class Coverage:
    def __init__(self, axes, dt=0.05, settle_s=1.5, xtalk=0.25):
        self.axes = [a for a in axes if a in AXES]
        self.dt, self.settle, self.xtalk = dt, settle_s, xtalk
        self.sec = {(a, s, b): 0.0 for a in self.axes for s in (1, -1) for b in range(len(BANDS))}
        self.still = 0.0
        self._last, self._run = None, 0.0

    def add(self, e):
        e = np.asarray(e, float)
        if not np.all(np.isfinite(e)):
            self._last, self._run = None, 0.0
            return
        steady = self._last is not None and np.max(np.abs(e - self._last)) < 0.05
        self._run = self._run + self.dt if steady else 0.0
        self._last = e.copy()
        if self._run < self.settle:
            return
        mag = np.abs(e)
        if mag.max() < 0.05:
            self.still += self.dt
            return
        i = int(np.argmax(mag))
        if np.sort(mag)[-2] > self.xtalk * mag[i] or AXES[i] not in self.axes:
            return
        for b, (lo, hi) in enumerate(BANDS):
            if lo <= mag[i] < hi:
                self.sec[(AXES[i], int(np.sign(e[i])), b)] += self.dt

    def fraction(self, axis):
        keys = [k for k in self.sec if k[0] == axis]
        return float(np.mean([min(self.sec[k] / TARGET_S, 1.0) for k in keys])) if keys else 0.0

    def total(self):
        parts = [min(self.still / STILL_S, 1.0)] + [self.fraction(a) for a in self.axes]
        return float(np.mean(parts))

    def needed(self, n=3):
        """The emptiest cells as plain prompts, most needed first."""
        out = []
        if self.still < STILL_S:
            out.append((self.still / STILL_S, f'let go and hold still ({STILL_S - self.still:.0f} s more)'))
        words = {'surge': ('forward', 'back'), 'sway': ('right', 'left'), 'yaw': ('turn right', 'turn left'),
                 'heave': ('down', 'up'), 'roll': ('roll right', 'roll left'), 'pitch': ('nose up', 'nose down')}
        for (a, s, b), v in self.sec.items():
            if v < TARGET_S:
                lo, hi = BANDS[b]
                out.append((v / TARGET_S, f'{a} {words[a][0 if s > 0 else 1]} at ~{(lo + min(hi, 1)) / 2:.0%} '
                                          f'steady for {TARGET_S - v:.0f} s'))
        out.sort(key=lambda x: x[0])
        return [t for _, t in out[:n]]
