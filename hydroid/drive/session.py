"""One driving session: each tick sends the drive state's command to the vehicle, records what the vehicle reports
and what was sent, and updates coverage. The curses screen and the tests both drive it, so a manual-drive test runs
exactly the code the screen does."""
from __future__ import annotations

import numpy as np

from ..log import Recorder
from .coverage import Coverage
from .state import DriveState

TICK = 0.05


class Session:
    def __init__(self, vehicle, spec, state: DriveState = None, meta=None, observe=False):
        self.veh, self.spec = vehicle, spec
        self.state = state or DriveState(spec.axes(), spec.n, tuple(t.name for t in spec.thrusters))
        self.rec = Recorder({**(getattr(vehicle, 'meta', None) or {}), **(meta or {}),   # the vehicle's: its mixer
                             'vehicle': spec.name, 'driver': 'hydroid drive' if not observe else 'watch'})
        self.cov = Coverage(spec.axes(), dt=TICK)
        self.observe = observe              # watch: never send anything; the coverage uses the observed command
        self.last = {}

    def tick(self):
        now = self.veh.now()
        if not self.observe:
            space, cmd = self.state.command(now)
            if space == 'thrusters':
                self.veh.send_thrusters(cmd)
                self.rec.add('thrusters_cmd', now, a=cmd)
                self.rec.add('body', now, e=np.full(6, np.nan))
                self.cov.add(np.full(6, np.nan))
            else:
                self.veh.send_body(cmd)
                self.rec.add('body', now, e=cmd)
                self.cov.add(cmd)
        self.veh.sleep(TICK)
        s = self.veh.sample()
        t = self.veh.now()
        for name, fields in s.items():
            self.rec.add(name, t, **fields)
        if self.observe and 'body' in s:
            self.cov.add(s['body']['e'])
        self.last = s
        return s

    def stop(self):
        for _ in range(5):
            self.veh.stop()
            self.veh.sleep(TICK)

    def log(self):
        lg = self.rec.log()
        lg.meta['marks'] = list(self.state.marks)
        return lg
