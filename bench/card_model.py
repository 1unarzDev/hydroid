"""A hydroid.model.six.Card behind the bench rollout interface ``run(cmd_t, cmd_a, t0, pose0, nu0, t_end, dt)``
(bench/boat_scoring.py models): free run of the card on logged per-thruster commands, planar pose out."""
from __future__ import annotations

import numpy as np

from hydroid.est import pem as PEM


class CardModel:
    def __init__(self, card, spec, name='pem', b=None):
        self.card, self.spec, self.name = card, spec, name
        self.b = b

    def run(self, cmd_t, cmd_a, t0, pose0, nu0, t_end, dt=0.02):
        L = self.card.layout
        # history before t0 feeds the delay/lag pipeline: start 2 s early with the logged commands
        pre = 2.0
        t = np.arange(t0 - pre, t_end + dt / 2, dt)
        idx = np.clip(np.searchsorted(cmd_t, t, side='right') - 1, 0, len(cmd_t) - 1)
        a = np.asarray(cmd_a, float)[idx]
        k0 = int(round(pre / dt))
        na = len(L.dofs)
        if na != 3:
            raise NotImplementedError('planar scoring of a 6-DOF card: use the 6-DOF rollout')
        # integrate only from t0, but with the pipeline warmed: simulate the warm-up as a held state
        E, U = PEM.simulate(self.card, self.spec, a, dt, np.asarray(pose0, float), np.asarray(nu0, float), b=self.b,
                            hold_until=k0)
        return t[k0:], E[k0:], U[k0:]
