"""The current astro/mhseals decoupling method as a baseline arm, using ITS OWN code.

The couple test (astro_dock tools/astro/engine/procedures.py ``couple``) is a live search: each hold sets a
candidate decoupling column on the driver, commands the main axis alone, measures the drift-removed cross velocity
(fit.response) and lets fit.Search choose the next column. Here the loopback plant's mixer stands in for the driver
and the hold timings/tolerances are those of mhseals_hardware config/tests.yaml. fit.py is imported unmodified from
the astro_dock checkout (ASTRO_DOCK, default ~/astro_dock); nothing is re-implemented except the hold loop.
The ladder writes no bias correction (no astro test estimates mechanical_bias), so trim is None.
"""
from __future__ import annotations

import importlib.util
import os

import numpy as np

from hydroid import loopback as L

TESTS = {'surge': dict(tolerance=[0.05, 0.015]), 'sway': dict(tolerance=[0.05, 0.015]),
         'yaw': dict(tolerance=[0.10, 0.10])}
HOLD = dict(baseline_s=2.0, settle_s=4.0, measure_s=3.0, holds=4, probe=0.15, limit=1.0, min_response=0.03)
IDX6 = (0, 1, 5)


def astro_fit():
    root = os.path.expanduser(os.environ.get('ASTRO_DOCK', '~/astro_dock'))
    path = os.path.join(root, 'tools', 'astro', 'engine', 'fit.py')
    if not os.path.exists(path):        # on a cluster box: the copy the submitter shipped (vendor/, commit-stamped)
        path = os.path.join(os.path.dirname(__file__), '..', '..', 'vendor', 'astro_engine_fit.py')
    spec = importlib.util.spec_from_file_location('astro_engine_fit', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rows(pl, seconds, e, dt=0.05):
    rows = []
    for _ in range(int(round(seconds / dt))):
        pl.send_body(e)
        pl.advance(dt)
        m = pl.measure()['odom']
        rows.append((pl.t, float(m['lin'][0]), float(m['lin'][1]), float(m['ang'][2]), float(m['rpy'][2])))
    return rows


def ladder(sp, truth, current, seed=0, amplitude=0.5, mixer='thrust'):
    """Run couple-{surge,sway,yaw} on a copy of the vehicle; returns ((C, C-, None), water seconds, report)."""
    fit = astro_fit()
    pl = L.Plant(sp, truth, current=current, seed=seed + 7)
    pl.mixer.space = mixer
    axes = [a for a in ('surge', 'sway', 'yaw') if a in sp.axes()]
    n = 3
    mats = {1: np.eye(3), -1: np.eye(3)}
    report = []
    for name in axes:
        j = ('surge', 'sway', 'yaw').index(name)
        cross = fit.cross_axes(j, n)
        searches = {s: fit.Search(TESTS[name]['tolerance'], HOLD['probe'], HOLD['limit'], HOLD['holds'],
                                  start=tuple(mats[s][k, j] for k in cross), square=True) for s in (1, -1)}

        def candidate(sign):
            m = mats[sign].copy()
            for k, value in zip(cross, searches[sign].column):
                m[k, j] = value
            return m
        while not all(s.done for s in searches.values()):
            for sign in (1, -1):
                s = searches[sign]
                if s.done:
                    continue
                C6p, C6n = np.eye(6), np.eye(6)
                C6p[np.ix_(IDX6, IDX6)] = candidate(1)
                C6n[np.ix_(IDX6, IDX6)] = candidate(-1)
                pl.mixer.C, pl.mixer.Cn = C6p, C6n
                cmd3 = fit.command_for(j, sign, amplitude, (0.0,) * len(cross), n)
                e = np.zeros(6)
                e[list(IDX6)] = cmd3
                before = _rows(pl, HOLD['baseline_s'], np.zeros(6))
                _rows(pl, HOLD['settle_s'], e)
                during = _rows(pl, HOLD['measure_s'], e)
                _rows(pl, 4.0, np.zeros(6))                     # coast before the next hold
                delta = fit.response(before, during)
                if sign * delta[j] < HOLD['min_response']:
                    s.done = True                               # astro aborts the test here: keep the current column
                    report.append(dict(axis=name, sign=sign, aborted='min_response'))
                    continue
                _, ratios = fit.cross_response(delta, j, sign)
                s.add(ratios)
        for sign in (1, -1):
            if searches[sign].points:
                searches[sign].column = searches[sign].result()['column']
                mats[sign] = candidate(sign)
                report.append(dict(axis=name, sign=sign, **{k: v for k, v in searches[sign].result().items()
                                                            if k != 'column'}))
    C6p, C6n = np.eye(6), np.eye(6)
    C6p[np.ix_(IDX6, IDX6)] = mats[1]
    C6n[np.ix_(IDX6, IDX6)] = mats[-1]
    return (C6p, C6n, None), float(pl.t), report
