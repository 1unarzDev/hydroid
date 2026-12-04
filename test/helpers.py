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


def loop_card(name, actuators=('thrusters',), seed=4, draws=20, cg=(0.0, 0.04, 0.0)):
    """Cards from one loopback quick run of a reference vehicle (FL weak, CG off to starboard, a yaw bias): loopback
    plant -> plans.quick -> runner -> dataset -> fit -> derive.with_uncertainty -> card, one card per actuator path.
    Returns (spec, {actuator: card})."""
    from pathlib import Path

    from hydroid.describe import spec as S
    from hydroid.est import dataset as D, fit as F
    from hydroid.export import card as XC, derive as X
    from hydroid.io import LoopbackVehicle
    from hydroid.plans import plans as PL, runner as R
    sp = S.load(Path(__file__).resolve().parents[1] / 'descriptions' / name)
    asym = np.ones(sp.n)
    asym[0] = 0.85
    tr = L.truth(sp, seed=seed, cg=list(cg), asym=asym, bias=[0.0, 0.0, 0.5])
    pl = L.Plant(sp, tr, current=(0.03, -0.02), seed=seed)
    ds = D.build(R.run(LoopbackVehicle(pl), PL.quick(sp), axes=sp.axes()))
    cards = {}
    for act in actuators:
        f = F.fit(ds, sp, actuator=act)
        cards[act] = XC.build(f, X.with_uncertainty(f, ds, draws=draws), plan='quick')
    return sp, cards
