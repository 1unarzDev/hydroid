"""Shared loopback helpers for the tests: a short excitation sequence driven through the stand-in mixer."""
import numpy as np

from hydroid import loopback as L
from hydroid.log import Recorder


def steps(spec, reps=1, levels=(0.35, 0.7, -0.5), hold=6.0, rest=4.0):
    axes = [0, 1, 5] + ([2] if spec.submerged else [])
    axes = [a for a in axes if a in {'surge': 0, 'sway': 1, 'yaw': 5, 'heave': 2}.values()
            and {0: 'surge', 1: 'sway', 5: 'yaw', 2: 'heave'}[a] in spec.axes()]
    seq = []
    for _ in range(reps):
        for ax in axes:
            for lvl in levels:
                e = np.zeros(6)
                e[ax] = lvl
                seq += [(e, hold), (np.zeros(6), rest)]
        seq.append((np.zeros(6), 6.0))
    return seq


def drive(plant, seq, dt=0.05, body=True):
    rec = Recorder()
    for i, (e, dur) in enumerate(seq):
        for _ in range(int(round(dur / dt))):
            plant.send_body(e)
            plant.advance(dt)
            for k, v in plant.measure().items():
                rec.add(k, plant.t, **v)
            if body:
                rec.add('body', plant.t, e=e)
            rec.add('marks', plant.t, id=i)
    return rec.log()
