"""What a card says a vehicle will do, and how two cards differ.

  fit_of(card, spec)        the card's fit back (posterior mean and covariance, actuator path, delay, lag, current)
  predict(card, log, spec)  open-loop replay of a log's commands through the card's model, reset to the measured
                            velocity every ``window_s`` (as the validation matrix's G3): per-axis NRMSE (u, v, r)
  compare(card_a, card_b)   per quantity: both values with 90 % intervals, whether the intervals overlap, the change

The crane twin check uses all three: a card identified on the twin against the card from the water, and the water
log's commands replayed through the twin.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

Z90 = 1.645


def fit_of(card, spec):
    """A hydroid.est.fit.Fit rebuilt from a card (enough for ``physical()`` and ``body_gain()``)."""
    from .est.fit import Fit, Solution
    from .model.physical import nominal
    po, fi = card['posterior'], card['fit']
    names = list(po['names'])
    sol = Solution(names, np.asarray(po['mean'], float), np.asarray(po['cov'], float), fi.get('sigma') or {}, 0.0)
    axes = tuple(sorted({int(n[3]) for n in names if n.startswith('Gp') and len(n) == 4}))
    return Fit(sol, fi['actuator'], fi.get('shape', 'linear'), axes, float(fi.get('delay_s', 0.0)),
               float(fi.get('lag_s', 0.0)), np.asarray(fi.get('current_world', [0.0, 0.0]), float),
               'coupled' if 'M26' in names else 'diagonal', spec, nominal(spec), int(fi.get('samples', 0)))


@dataclass
class Prediction:
    nrmse: np.ndarray             # (3,) u, v, r: rms error / spread of the measured velocity
    t: np.ndarray
    measured: np.ndarray          # (N, 3)
    model: np.ndarray             # (N, 3), NaN where not predicted
    windows: int = 0


def predict(card, log, spec, window_s=6.0):
    """Replay ``log``'s commands (per-thruster readback on a thrusters card, body effort on a body card) through the
    card's planar model from the measured velocity at the start of every window."""
    from .est import dataset as D
    from .model import planar as P
    ds = D.build(log)
    f = fit_of(card, spec)
    ph = f.physical()
    th = ph.theta()
    if f.actuator == 'thrusters':
        cmd = ds.thr if ds.thr is not None else (log.interp('thrusters_cmd', 'a', ds.t, hold=True)
                                                 if 'thrusters_cmd' in log else None)
        wrench = lambda a, i: ph.thr.wrench(a, ds.steer[i] if ds.steer is not None else None)
    elif f.actuator == 'body':
        cmd = ds.body
        bg = f.body_gain()
        wrench = lambda e, i: bg.wrench(e)
    else:
        raise ValueError('a command-free card predicts no commanded motion')
    if cmd is None:
        raise ValueError(f'the log has no {"per-thruster" if f.actuator == "thrusters" else "body"} commands')
    cmd = np.nan_to_num(np.asarray(cmd, float))
    k = int(round(f.delay / ds.dt))
    alpha = 1.0 if f.lag <= 0 else min(1.0, ds.dt / f.lag)
    n, win = len(ds), max(1, int(round(window_s / ds.dt)))
    model = np.full((n, 3), np.nan)
    nu, psi, a = None, 0.0, None
    windows = 0
    for i in range(n):
        if i % win == 0:
            nu, psi, a = ds.nu[i].copy(), float(ds.psi[i]), cmd[max(i - k, 0)].copy()
            windows += 1
        if ds.valid[i]:
            model[i] = nu
        a = a + alpha * (cmd[max(i - k, 0)] - a)
        w = wrench(a, i)
        nud = P.accel(ph.M, th, nu, psi, w[[0, 1, 5]], ph.bias, f.current)
        nu = nu + ds.dt * nud
        psi += ds.dt * nu[2]
    ok = np.all(np.isfinite(model), axis=1)
    err = model[ok] - ds.nu[ok]
    spread = np.maximum(np.std(ds.nu[ok], axis=0), 1e-6)
    return Prediction(np.sqrt(np.mean(err ** 2, axis=0)) / spread, ds.t, ds.nu, model, windows)


# ---------------------------------------------------------------------------------------------- compare
@dataclass
class Row:
    key: str
    a: float
    a_ci: tuple
    b: float
    b_ci: tuple

    @property
    def delta(self):
        return self.b - self.a

    @property
    def overlap(self):
        return self.a_ci[0] <= self.b_ci[1] and self.b_ci[0] <= self.a_ci[1]


@dataclass
class Comparison:
    rows: list = field(default_factory=list)
    only_a: list = field(default_factory=list)
    only_b: list = field(default_factory=list)

    def get(self, key):
        return next((r for r in self.rows if r.key == key), None)

    def ok(self, bounds=None):
        """Every compared quantity within ``bounds`` {key: max |delta|} where given, else intervals overlapping."""
        bounds = bounds or {}
        return all((abs(r.delta) <= bounds[r.key]) if r.key in bounds else r.overlap for r in self.rows)

    def table(self):
        out = ['| quantity | a (90 %) | b (90 %) | change | overlap |', '|---|---|---|---|---|']
        for r in self.rows:
            out.append(f'| {r.key} | {r.a:.4g} ({r.a_ci[0]:.4g}..{r.a_ci[1]:.4g}) | {r.b:.4g} '
                       f'({r.b_ci[0]:.4g}..{r.b_ci[1]:.4g}) | {r.delta:+.4g} | {"yes" if r.overlap else "NO"} |')
        return '\n'.join(out)


def _quantities(card):
    """{key: (value, lo, hi)}: the headline corrections' 90 % intervals, then every posterior parameter."""
    out = {}
    for key, ci in (card.get('ci90') or {}).items():
        lo, hi = np.atleast_1d(np.asarray(ci['lo'], float)), np.atleast_1d(np.asarray(ci['hi'], float))
        val = card['corrections'].get(key)
        if isinstance(val, dict):                  # the vertical correction: compared as its interval's vector
            from .export.derive import vertical_vector
            val = vertical_vector(val)
        v = np.atleast_1d(np.asarray(val, float)) if val is not None else (lo + hi) / 2
        if v.shape != lo.shape:
            continue
        for i, (x, l, h) in enumerate(zip(v.ravel(), lo.ravel(), hi.ravel())):
            out[f'{key}[{i}]' if v.size > 1 else key] = (float(x), float(l), float(h))
    po = card.get('posterior') or {}
    for n, m, s in zip(po.get('names', []), po.get('mean', []), po.get('sd', [])):
        out[n] = (float(m), float(m) - Z90 * float(s), float(m) + Z90 * float(s))
    return out


def compare(card_a, card_b):
    qa, qb = _quantities(card_a), _quantities(card_b)
    rows = [Row(k, qa[k][0], qa[k][1:], qb[k][0], qb[k][1:]) for k in qa if k in qb]
    return Comparison(rows, sorted(set(qa) - set(qb)), sorted(set(qb) - set(qa)))
