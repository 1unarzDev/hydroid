"""Cross-axis leakage of a vehicle's (corrected) mixer, judged on the TRUE plant (evaluation only; the tool never
imports this). Ported from the tool branch's research matrix (``cell.leakage``): for each actuated planar axis pushed at
+-level, the largest other-axis wrench divided by that axis's own full-effort gain, and the bias at zero command.
0.05 = 'pure surge leaks 5 % of a full yaw command'."""
from __future__ import annotations

import numpy as np

from hydroid import loopback as L
from hydroid.model import leakage as LK


def _pushes(sp, ph, correction, mixer):
    pl = L.Plant(sp, ph)
    mix = pl.mixer
    mix.space = mixer
    if correction is not None:
        mix.C, mix.Cn, mix.trim = correction
    ax = [i for i in (0, 1, 5) if i in mix.axes]
    full = ph.reach(sp.top_speed())
    bias6 = np.zeros(6)
    bias6[[0, 1, 5]] = ph.bias

    def push(e):
        a, ang = mix.mix(e)
        return ph.thr.wrench(a, ang), a
    return push, full, ax, bias6


def leakage(sp, ph, correction=None, level=0.6, mixer='thrust', rows=False):
    push, full, ax, bias6 = _pushes(sp, ph, correction, mixer)
    if rows:
        return LK.leakage_rows(push, full, ax, bias6, level)
    return LK.leakage(push, full, ax, bias6, level)
