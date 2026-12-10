"""The card: one YAML per characterization with everything needed to act on it later, without the log.

    schema: hydroid.card/1
    vehicle, source (description path), date, hydroid version, plan, log path
    fit: actuator, shape, delay, lag, current, sigma (residual sd per equation)
    model: masses, damping (lin, quad), speed terms (Dx_Yuv, Dx_Yur, Dx_Nuv, Dx_Nur: force -= Dx u v / u r, beyond the
           Coriolis/Munk of the masses; hydroid.model.physical.SPEED_CELLS), bias, cg offset, thruster gains (or body
           gains), vertical
    corrections: decoupling, decoupling_negative, trim effort, bias velocity, speed curves, vertical (from derive)
    posterior: names, mean, sd (and the full covariance) so anything can be re-derived with uncertainty
    ci90: 90 % intervals of the headline corrections
"""
from __future__ import annotations

import datetime

import numpy as np

from .. import __version__, yamlio as Y


def _plain(o):
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return _plain(np.round(o.astype(float), 6).tolist())
    if isinstance(o, (np.floating, float)):
        return round(float(o), 6)
    if isinstance(o, np.integer):
        return int(o)
    return o


def build(fit, derived, plan='', log_path='', meta=None):
    s, ph = fit.sol, fit.physical()
    model = dict(mass=np.diag(ph.M), damping_linear=ph.lin, damping_quadratic=ph.quad, bias_force=ph.bias)
    if getattr(fit, 'speed', False) or any(ph.speed_terms.values()):
        model['speed_terms'] = ph.speed_terms
    if fit.actuator == 'thrusters':
        model['thrusters'] = {n: dict(kf=float(kf), kr=float(kr)) for n, kf, kr in
                              zip(ph.thr.names, ph.thr.kf, ph.thr.kr)}
        model['cg_offset_m'] = [s.get('cgx'), s.get('cgy')]
    else:
        bg = fit.body_gain()
        model['body_gain_positive'], model['body_gain_negative'] = bg.Gp, bg.Gn
        if bg.H:                                  # extra columns of fit.shape (model.actuators.body_columns)
            model['body_gain_extra'] = {k: dict(positive=p, negative=n) for k, (p, n) in bg.H.items()}
    if ph.vertical is not None:
        v = ph.vertical
        model['vertical'] = dict(heave_mass=v.m_w, heave_damping=[v.d1_w, v.d2_w], net_buoyancy_N=v.F_net,
                                 roll=dict(inertia=v.I_p, damping=v.d1_p, restoring=v.k_p, offset=v.L_0),
                                 pitch=dict(inertia=v.I_q, damping=v.d1_q, restoring=v.k_q, offset=v.M_0))
    corr = {k: derived[k] for k in ('gain_source', 'decoupling', 'decoupling_negative', 'trim_effort',
                                    'bias_velocity', 'speed', 'vertical', 'cg_offset', 'Gp', 'Gn', 'damping_per_mass',
                                    'coast_t95', 'bias_acceleration', 'withheld') if k in derived}
    if derived.get('notes'):
        corr['notes'] = list(derived['notes'])
    if derived.get('gate'):
        corr['gate'] = derived['gate']
    if 'thruster_gain' in derived:
        corr['thruster_gain_relative'] = derived['thruster_gain']
    card = dict(schema='hydroid.card/1', vehicle=fit.spec.name, source=fit.spec.source,
                date=f'{datetime.datetime.now():%Y-%m-%d %H:%M:%S}', hydroid=__version__, plan=plan, log=log_path,
                fit=dict(actuator=fit.actuator, shape=fit.shape, delay_s=fit.delay, lag_s=fit.lag,
                         current_world=fit.current, samples=fit.n, sigma=fit.diag.get('sigma'),
                         dropped_multi_axis=fit.diag.get('dropped_multi_axis', 0),
                         constraints=[dict(param=c['param'], note=c['note'])
                                      for c in fit.diag.get('constraints') or []]),
                model=model, corrections=corr,
                posterior=dict(names=list(s.names), mean=s.mean, sd=np.sqrt(np.maximum(np.diag(s.cov), 0)),
                               cov=s.cov))
    if 'ci90' in derived:
        card['ci90'] = {k: dict(lo=lo, hi=hi) for k, (lo, hi) in derived['ci90'].items()}
    card.update(meta or {})
    return _plain(card)


def write(card, path):
    with open(path, 'w') as f:
        f.write('# hydroid card: model + corrections with uncertainty. Export: hydroid export astro|ros|crane THIS\n')
        f.write(Y.dump(card))
    return path


def load(path):
    c = Y.load(path)
    if c.get('schema') != 'hydroid.card/1':
        raise Y.ConfigError(f'{path}: not a hydroid card (schema {c.get("schema")!r})')
    return c


def derived_from(card):
    """The derive() dict back from a card (arrays restored), for the exporters."""
    c = dict(card['corrections'])
    for k in ('decoupling', 'decoupling_negative', 'trim_effort', 'bias_velocity', 'Gp', 'Gn', 'cg_offset'):
        if k in c and c[k] is not None:
            c[k] = np.array(c[k], float)
    return c
