"""Per-axis excitation: did the log move the vehicle enough on each axis to identify that axis's dynamics?

Measure (``data_measures`` 'vel'): p90 of |velocity| on the axis over the valid (quality-weighted) samples, divided
by the description's top speed on that axis (nominal damping against the largest pure wrench the thrusters make;
roll and pitch, restoring axes identified from small oscillations, and axes nothing pushes are not judged). Model-free and in the same units for the EE fit and for the PEM's stretches.

Why not the fits' Fisher information (``ee_measures`` / ``pem_measures``, kept as diagnostics): the EE fit's
information is J'J / sigma^2 with sigma the equation's own residual sd, and an equation the log never excites fits
to ~0 residual, so its information explodes instead of vanishing (synthetic surge-only log: sway 3e12 x the prior's;
torpedo that moved at 2 % of its top speed: surge 2.6e4). bench/excitation_sweep.py records both.

Gate (``gate``): an axis under ``VEL_MIN`` is 'not identified'; its mass and damping go back to the prior on the EE
card (times the force scale the excited axes settled on: motion data fix masses, damping and gains only up to one
common factor), and on the PEM card an axis whose fitted stretches are under ``VEL_MIN`` takes the EE fit's values
when the EE data excite it, else the scaled prior. Threshold from the dev sweep (docs/SOURCES.md row).
"""
from __future__ import annotations

import copy

import numpy as np

AXES = ('surge', 'sway', 'yaw', 'heave', 'roll', 'pitch')
EE_PARAMS = {'surge': ('M0', 'th0_u', 'th0_u|u|'), 'sway': ('M1', 'th1_v', 'th1_v|v|'),
             'yaw': ('M2', 'th2_r', 'th2_r|r|'), 'heave': ('Mw', 'dw1', 'dw2'), 'roll': ('Ip', 'dp1'),
             'pitch': ('Iq', 'dq1')}
PEM_AX = {'surge': 'X', 'sway': 'Y', 'yaw': 'N', 'heave': 'Z', 'roll': 'K', 'pitch': 'M'}
UNACTUATED = 1e-3            # an axis whose largest pure wrench is under this x the largest planar one: not judged
JUDGED = ('surge', 'sway', 'yaw', 'heave')   # roll / pitch are restoring axes (small oscillations): not judged
# Dev sweep 12-07 (bench/excitation_sweep.py, 48 adversary fit scenarios + generality dev configs 0-19): no scenario
# worse at 10 s for VEL_MIN 0.01-0.09; at 0.11 ROV heave (0.08-0.11 of top speed, well identified) starts to lose, at
# 0.11-0.2 ASV sway on asv_lazy (0.10: 2.11 -> 3.06 m) and generality configs. 0.05 = half the lowest well-identified
# dev axis. HOW: 'judged' was the only replacement never worse there ('all'/'none': torpedo_fins 2.58 -> 2.80/2.86 m;
# 'dpm' diverges at 0.11).
VEL_MIN = 0.05
HOW = 'judged'


def pem_params(ax):
    a = PEM_AX[ax]
    return (f'logM_{a}', f'logD1_{a}', f'logD2_{a}')


def ee_measures(fit, ds):
    """{axis: dict(info, info_m)} for the axes the EE fit has (hydroid.est.fit.Fit on dataset ``ds``)."""
    from . import fit as F
    names = list(fit.sol.names)
    md = F.assemble(fit, ds)
    if md is None:
        return {}
    prior = {**md.params, **md.masses}
    I = F.information(fit, ds)
    out = {}
    for ax, ps in EE_PARAMS.items():
        if ps[0] not in names:
            continue
        vals = {}
        for p in ps:
            if p in names and p in prior:
                i = names.index(p)
                vals[p] = float(I[i, i]) * float(prior[p][1]) ** 2
        if vals:
            out[ax] = dict(info=max(vals.values()), info_m=vals.get(ps[0], 0.0),
                           per={k: round(v, 4) for k, v in vals.items()})
    return out


def pem_measures(card):
    """{axis: dict(info, info_m)} for the DOFs of a hydroid.model.six.Card with a covariance."""
    if card is None or card.cov is None:
        return {}
    L = card.layout
    try:
        H = np.linalg.inv(np.asarray(card.cov, float))
    except np.linalg.LinAlgError:
        H = np.linalg.pinv(np.asarray(card.cov, float))
    idx = {n: i for i, n in enumerate(L.names)}
    out = {}
    for ax in AXES:
        ps = [p for p in pem_params(ax) if p in idx]
        if not ps:
            continue
        vals = {p: max(float(H[idx[p], idx[p]]) * float(L.sd[idx[p]]) ** 2 - 1.0, 0.0) for p in ps}
        out[ax] = dict(info=max(vals.values()), info_m=vals.get(ps[0], 0.0),
                       per={k: round(v, 4) for k, v in vals.items()})
    return out


def data_measures(ds, spec, segments=None):
    """Model-free reference: p90 |velocity| / nominal top speed and sd(acceleration) / (max wrench / nominal mass)
    over the valid samples (inside ``segments`` [(t0, t1)], e.g. the stretches the PEM fitted, when given)."""
    from ..model.physical import nominal
    from ..export.derive import steady_speed
    ph = nominal(spec)
    W = np.asarray(spec.max_wrench(), float)
    v = ds.valid if ds.valid is not None else np.ones(len(ds), bool)
    if segments is not None:
        v = v & np.any([(ds.t >= a) & (ds.t <= b) for a, b in segments], axis=0) if len(segments) else v & False
    out = {}
    if v.sum() < 10:
        return out
    wmax = max(float(np.max(W[:3])), float(W[5]), 1e-9)
    for k, (ax, wi) in enumerate((('surge', 0), ('sway', 1), ('yaw', 5))):
        if W[wi] <= UNACTUATED * wmax:            # nothing pushes this axis: no top speed to compare with
            out[ax] = dict(vel=float('nan'), acc=float('nan'), unactuated=True)
            continue
        vmax = abs(float(steady_speed(ph.lin[k], ph.quad[k], W[wi])))
        amax = W[wi] / ph.M[k, k]
        out[ax] = dict(vel=float(np.percentile(np.abs(ds.nu[v, k]), 90)) / max(vmax, 1e-6),
                       acc=float(np.std(ds.nud[v, k])) / max(amax, 1e-6))
    if ds.vert is not None and ph.vertical is not None:
        V, pv = ds.vert, ph.vertical
        if W[2] <= UNACTUATED * wmax:
            out['heave'] = dict(vel=float('nan'), acc=float('nan'), unactuated=True)
        else:
            vmax = abs(float(steady_speed(pv.d1_w, pv.d2_w, W[2])))
            out['heave'] = dict(vel=float(np.percentile(np.abs(V['w'][v]), 90)) / max(vmax, 1e-6),
                                acc=float(np.std(V['wd'][v])) / max(W[2] / pv.m_w, 1e-6))
    return out


def _ee_prior(fit, ds):
    from . import fit as F
    md = F.assemble(fit, ds)
    return {**md.params, **md.masses} if md is not None else {}


def ee_scale(fit, prior, keep):
    """The fit's force scale against its prior: exp(mean log(mass_fit / mass_prior)) over the axes in ``keep``
    (motion data fix masses, damping and gains only up to one common factor: the prior values put back on an
    unexcited axis must carry the scale the excited axes settled on, or that axis is mis-scaled against the gains)."""
    r = []
    for ax in keep:
        m = EE_PARAMS[ax][0]
        if m in fit.sol.names and m in prior and prior[m][0] > 0 and fit.sol[m] > 0:
            r.append(np.log(fit.sol[m] / prior[m][0]))
    return float(np.exp(np.mean(r))) if r else 1.0


def ee_to_prior(fit, ds, axes, how=None):
    """A copy of the EE fit with the mass and damping of ``axes`` from the fit's prior. ``how`` (default HOW):
    'judged' prior x the force scale of the excited judged axes (ee_scale); 'all' the same over every other axis
    (roll/pitch too); 'none' the bare prior; 'dpm' the fitted mass kept and the damping at the prior's damping per
    unit mass (the log fixed the response to thrust, not its speed dependence)."""
    how = HOW if how is None else ('none' if how is False else 'all' if how is True else how)
    prior = _ee_prior(fit, ds)
    names = list(fit.sol.names)
    pool = JUDGED if how == 'judged' else tuple(EE_PARAMS)
    keep = [a for a in pool if a not in axes and EE_PARAMS[a][0] in names]
    k = ee_scale(fit, prior, keep) if how in ('judged', 'all') else 1.0
    f2 = copy.copy(fit)
    s2 = copy.copy(fit.sol)
    s2.mean = np.array(fit.sol.mean, float).copy()
    for ax in axes:
        ps = EE_PARAMS[ax]
        kk = k
        if how == 'dpm':
            m = ps[0]
            kk = fit.sol[m] / prior[m][0] if m in names and m in prior and prior[m][0] > 0 else 1.0
            ps = ps[1:]
        for p in ps:
            if p in names and p in prior:
                s2.mean[names.index(p)] = prior[p][0] * kk
    f2.sol = s2
    return f2


def pem_replace(card, axes, ee=None, how=None):
    """A copy of a PEM card with the mass and damping of ``axes`` from the prior (``how`` as in ee_to_prior, in log
    coordinates), or (``ee``: an EE Fit) at the EE fit's values (hydroid.est.pem.warm_from_physical)."""
    how = HOW if how is None else ('none' if how is False else 'all' if how is True else how)
    L = card.layout
    th = np.array(card.theta, float).copy()
    idx = {n: i for i, n in enumerate(L.names)}
    if ee is not None:
        from .pem import warm_from_physical
        src = warm_from_physical(L, ee.physical(), theta=card.theta)
    else:
        src = np.array(L.mu, float).copy()
        if how in ('judged', 'all'):
            pool = JUDGED if how == 'judged' else AXES
            keep = [f'logM_{PEM_AX[a]}' for a in pool if a not in axes and f'logM_{PEM_AX[a]}' in idx]
            if keep:
                ls = float(np.mean([th[idx[n]] - L.mu[idx[n]] for n in keep]))
                for ax in axes:
                    for p in pem_params(ax):
                        if p in idx:
                            src[idx[p]] += ls
        elif how == 'dpm':
            for ax in axes:
                m = pem_params(ax)[0]
                if m in idx:
                    src[idx[m]] = th[idx[m]]
                    for p in pem_params(ax)[1:]:
                        if p in idx:
                            src[idx[p]] += th[idx[m]] - L.mu[idx[m]]
    for ax in axes:
        for p in pem_params(ax):
            if p in idx:
                th[idx[p]] = src[idx[p]]
    c2 = copy.copy(card)
    c2.theta = th
    return c2


def gate(fit, pfit, ds, spec, replace=True, vel_min=None):
    """(EE fit, PEM fit, card section). An axis whose data measure (``data_measures`` 'vel': p90 |velocity| over
    the valid samples / the description's top speed on that axis) is under ``vel_min`` (default VEL_MIN) is 'not
    identified'. With ``replace``: the EE fit's not-identified axes go back to its prior (scaled by the fit's force
    scale from the other axes); on the PEM card an axis whose fitted stretches are under ``vel_min`` takes the EE
    fit's values when the EE fit's data excite it (the PEM is less excited there than the EE fit), else the scaled
    prior. The returned fits are copies when anything changed (the originals are untouched)."""
    tau = VEL_MIN if vel_min is None else float(vel_min)
    sec = dict(measure='p90 |velocity| on the axis / the description\'s top speed on it (valid samples)', min=tau,
               data={}, data_pem={}, pem_info={}, not_identified=[], replaced={}, words=[])
    try:
        dm = data_measures(ds, spec)
        segs = (pfit.card.info.get('segments') or None) if pfit is not None else None
        dp = data_measures(ds, spec, segs) if segs else dm
        pm = pem_measures(pfit.card) if pfit is not None else {}
    except (ValueError, IndexError, KeyError, np.linalg.LinAlgError) as e:   # never block a fit on the measure
        sec['error'] = str(e)
        return fit, pfit, sec
    names = list(fit.sol.names) if fit is not None and getattr(fit, 'actuator', '') != 'none' else []
    ee_axes = [a for a in AXES if a in dm and EE_PARAMS[a][0] in names]
    pem_axes = [a for a in AXES if a in dm and a in pm]
    axes = [a for a in AXES if a in ee_axes or a in pem_axes]
    sec['data'] = {a: None if not np.isfinite(dm[a]['vel']) else round(dm[a]['vel'], 4) for a in axes}
    if pfit is not None:
        sec['data_pem'] = {a: None if not np.isfinite(dp[a]['vel']) else round(dp[a]['vel'], 4) for a in pem_axes}
        sec['pem_info'] = {a: round(pm[a]['info'], 3) for a in pem_axes}
    low_ = lambda m, a: a in JUDGED and np.isfinite(m[a]['vel']) and m[a]['vel'] < tau
    sec['not_identified'] = [a for a in axes if low_(dm, a)]
    for a in sec['not_identified']:
        sec['words'].append(f'{a}: the log moves it to {dm[a]["vel"]:.0%} of its top speed (< {tau:.0%}): its mass '
                            f'and damping are the description\'s prior, not measured; drive {a} to identify it')
    if not replace:
        return fit, pfit, sec
    U_ee = [a for a in ee_axes if low_(dm, a)]
    f2 = ee_to_prior(fit, ds, U_ee) if U_ee else fit
    if U_ee:
        sec['replaced']['ee'] = {a: 'prior' for a in U_ee}
    p2 = pfit
    low = [a for a in pem_axes if low_(dp, a)]
    if low:
        to_ee = [a for a in low if a in ee_axes and not low_(dm, a)]
        to_pr = [a for a in low if a not in to_ee]
        card = pfit.card
        if to_ee:
            card = pem_replace(card, to_ee, ee=fit)
        if to_pr:
            card = pem_replace(card, to_pr)
        p2 = copy.copy(pfit)
        p2.card = card
        card.info = dict(card.info, excitation=dict(from_ee=to_ee, from_prior=to_pr))
        sec['replaced']['pem'] = {**{a: 'ee' for a in to_ee}, **{a: 'prior' for a in to_pr}}
    return f2, p2, sec
