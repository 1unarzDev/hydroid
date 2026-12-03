"""A simulated person driving by hand (the manual / observe-only path): follows hydroid's prompts imperfectly.

Per prompt (a primitive's instruction): reacts after 0.3-0.9 s, holds the asked axis at the asked level with a slow
wobble (+-10 %) and stick crosstalk onto the other axes (5-15 %), holds 70-130 % of the asked time, lets go, waits
roughly the coast time, then drives back towards the start by eye (a sloppy proportional return). With
``heading_hold`` they also correct heading by hand while holding surge (closed loop, as people do).
hydroid publishes nothing: the log holds only what a tap would see (body = the team's teleop command, thrusters =
the vehicle's per-thruster readback).
"""
from __future__ import annotations

import numpy as np

from hydroid.log import Recorder
from hydroid.model.planar import wrap

DT = 0.05


def drive(plant, prims, rng, heading_hold=False):
    rec = Recorder({'driver': 'simulated operator', 'segments': []})
    od = plant.measure()['odom']
    home = (od['pos'][0], od['pos'][1], od['rpy'][2])
    xtalk = rng.uniform(0.05, 0.15, 6) * rng.choice([-1, 1], 6)

    def tick(e, sid):
        plant.send_body(e)
        plant.advance(DT)
        for k, v in plant.measure().items():
            rec.add(k, plant.t, **v)
        rec.add('body', plant.t, e=e)
        rec.add('marks', plant.t, id=sid)

    sid = 0
    for p in prims:
        if p.space == 'thrusters':
            continue                                  # a person drives body axes, not single thrusters
        for _ in range(int(rng.uniform(0.3, 0.9) / DT)):
            tick(np.zeros(6), -1)
        psi_ref = plant.measure()['odom']['rpy'][2]
        for dur, cmd, phase in p.phases:
            T = dur * (rng.uniform(0.7, 1.3) if phase != 'still' else 1.0)
            ph0 = rng.uniform(0, 2 * np.pi)
            for k in range(int(T / DT)):
                e = cmd * (1 + 0.1 * np.sin(2 * np.pi * 0.2 * k * DT + ph0))
                main = np.argmax(np.abs(cmd)) if np.any(cmd) else None
                if main is not None:
                    e = e + xtalk * abs(cmd[main]) * (np.arange(6) != main) * np.isin(np.arange(6), [0, 1, 5])
                    if heading_hold and main == 0:
                        m = plant.measure()['odom']
                        e[5] = np.clip(0.8 * wrap(psi_ref - m['rpy'][2]) - 0.3 * m['ang'][2], -0.3, 0.3)
                tick(np.clip(e, -1, 1), sid)
        sid += 1
        # drive back by eye
        for _ in range(int(40 / DT)):
            m = plant.measure()['odom']
            dx, dy = home[0] - m['pos'][0], home[1] - m['pos'][1]
            if np.hypot(dx, dy) < 1.5 and np.hypot(*m['lin'][:2]) < 0.15:
                break
            c, s = np.cos(m['rpy'][2]), np.sin(m['rpy'][2])
            bx, by = c * dx + s * dy, -s * dx + c * dy
            e = np.zeros(6)
            bearing = wrap(np.arctan2(dy, dx) - m['rpy'][2])
            e[5] = np.clip(0.6 * bearing, -0.3, 0.3)
            if abs(bearing) < 0.7:
                e[0] = np.clip(0.15 * np.hypot(bx, by), 0, 0.3)
            tick(np.round(e, 1), -1)                  # sloppy, stepped stick
    for _ in range(int(3 / DT)):
        tick(np.zeros(6), -1)
    return rec.log()
