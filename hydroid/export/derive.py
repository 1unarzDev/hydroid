"""From a fit to the numbers people act on: corrections and limits, each with an uncertainty.

  decoupling C, C-   pre-mixer matrices (positive / negative effort) that make each body effort push only its axis:
                     G C = diag(G) on the actuated axes, with G the effort->wrench gain (sign split). G comes from a
                     body fit, or from a thrusters fit plus the vehicle's own per-thruster readback (the mixer's map
                     effort -> thruster commands, observed; the identified thruster physics then give the wrench).
                     Multiply into the vehicle's current matrix: C_new = C_current C (the data were taken through it).
  trim effort        constant body effort that cancels the body bias b (what makes it creep with no command).
  bias velocity      the steady body velocity b alone causes (what a velocity controller's feed-forward subtracts).
  cg offset          lever-arm error in m (thrusters fits): the push line misses the CG by this much.
  speed curves       steady speed vs effort per signed axis, plus top speed, t95 and acceleration limits.
  vertical           net buoyancy (N, and grams of ballast/foam to fix it), static roll/pitch trim, hold effort.

Uncertainties: the fit's posterior is sampled (``draws``) and every quantity recomputed; the report gives the median
and a 90 % interval.
"""
from __future__ import annotations

import numpy as np

from ..model import mixing as MX
from ..model.actuators import AXES, PLANAR, body_shape
from ..model.physical import G as GRAV

AX = {a: i for i, a in enumerate(AXES)}


def held(e, dt, settle_s=0.5, wobble=0.05):
    """Samples whose command (N, 6) has stayed within ``wobble`` over the whole last ``settle_s`` (so a readback
    reflects it). The whole window counts, not only its first sample: a closed-loop command that wanders and comes
    back (a return to start on noisy odometry) is not one the thrusters have settled on."""
    k = max(1, int(round(settle_s / dt)))
    pad = np.vstack([np.repeat(e[:1], k, 0), e])
    win = np.lib.stride_tricks.sliding_window_view(pad, k + 1, axis=0)       # (N, 6, k+1)
    return (win.max(axis=2) - win.min(axis=2)).max(axis=1) < wobble


def gain_from_readback(fit, ds, settle_s=0.5, wobble=0.05, xtalk=0.25):
    """Effort -> wrench gains (Gp, Gn) for a thrusters fit, through the vehicle's observed mixer: the modelled wrench
    at the readback thruster commands, regressed on sign-split efforts using only samples where one axis dominates
    (others under ``xtalk`` of it, e.g. a person's stick crosstalk) and the command has stayed within ``wobble`` for
    ``settle_s`` (so the readback reflects it). A mixer is not linear across combined commands (saturation,
    per-thruster forward/reverse split), so mixed manoeuvres and transitions are left out."""
    if ds.body is None or ds.thr is None:
        return None
    ph = fit.physical()
    e = np.nan_to_num(ds.body)
    ok = np.all(np.isfinite(ds.body), axis=1) & np.all(np.isfinite(ds.thr), axis=1)
    steady = held(e, ds.dt, settle_s, wobble)
    mag = np.abs(e)
    main = mag.max(axis=1)
    dominant = (main > 0.15) & (np.sort(mag, axis=1)[:, -2] < xtalk * main)
    m = ok & steady & dominant
    if m.sum() < 30:
        return None
    ang = ds.steer[m] if ds.steer is not None else [None] * int(m.sum())
    W = np.array([ph.thr.wrench(x, g) for x, g in zip(ds.thr[m], ang)])
    X = np.hstack([np.maximum(e[m], 0), np.minimum(e[m], 0)])
    used = np.concatenate([np.any(mag[m] > 0.15, axis=0)] * 2)
    sol, *_ = np.linalg.lstsq(X[:, used], W, rcond=None)
    full = np.zeros((12, 6))
    full[used] = sol
    return full[:6].T.copy(), full[6:].T.copy()


def mixer_samples(ds, settle_s=0.5, wobble=0.05, xtalk=0.25):
    """Boolean mask of the samples a mixer can be measured from: finite, steady for ``settle_s`` (the readback reflects
    the command; measured steer angles too), unsaturated (a desaturated command is scaled by its peak), one axis
    dominant (others under ``xtalk`` of it). None without a body/readback pair."""
    if ds.body is None or ds.thr is None:
        return None
    e = np.nan_to_num(ds.body)
    ok = np.all(np.isfinite(ds.body), axis=1) & np.all(np.isfinite(ds.thr), axis=1)
    steady = held(e, ds.dt, settle_s, wobble)
    steer = getattr(ds, 'steer', None)
    if steer is not None:                 # an azimuth turns at a finite rate: its angle must have arrived too
        ok &= np.all(np.isfinite(steer), axis=1)
        steady &= held(np.nan_to_num(steer), ds.dt, settle_s, wobble)
    mag = np.abs(e)
    main = mag.max(axis=1)
    unsat = np.all(np.abs(np.nan_to_num(ds.thr)) < 0.98, axis=1)
    return ok & steady & unsat & (main > 0.15) & (np.sort(mag, axis=1)[:, -2] < xtalk * main)


def mixer_fit(E, a, ang=None, steer=None):
    """Fit both mixer families to efforts E (N, 6) and thruster commands a (N, n); keep the smaller residual.

    Both are linear in T = a|a| (per-axis parts add in T): thrust space T = M_s e, effort space
    T = sum_k (M_s e_k)|M_s e_k| = sum_k S_s e_k|e_k| with S = M|M|. Fitting this structural form keeps a person's
    stick crosstalk (off-axis effort in a fixed ratio to the main one within a hold) from being folded into the
    main axis's column; a column is only fitted for an axis and sign that was the main one in enough samples.

    Steered thrusters (``steer``: [(j, lo, hi)] in the order of the measured angles ``ang`` (N, n_steered)): T is
    split into virtual thrusts along the zero-angle and +90 deg directions (mixing.virtual), in which an azimuth
    mixer is linear too; the returned matrices then map to those (mixing.turn gives commands and angles back)."""
    if len(E) < 30:
        return None
    steer = list(steer or ())
    st = [j for j, _, _ in steer]
    T = MX.virtual(a * np.abs(a), ang, st)
    av = np.sign(T) * np.sqrt(np.abs(T))
    mag = np.abs(E)
    arg = np.argmax(mag, axis=1)
    pos = E[np.arange(len(E)), arg] > 0
    # a column per axis and sign that was the main one in enough samples (one never driven that way, e.g. never
    # astern, stays zero: measured_column then says so, rather than a near-zero fit of nothing)
    used = np.concatenate([np.array([np.sum((arg == k) & pos) >= 10 for k in range(6)]),
                           np.array([np.sum((arg == k) & ~pos) >= 10 for k in range(6)])])
    best = None
    for space, F in (('effort', E * np.abs(E)), ('thrust', E)):
        X = np.hstack([np.maximum(F, 0), np.minimum(F, 0)])
        sol, *_ = np.linalg.lstsq(X[:, used], T, rcond=None)
        pred = X[:, used] @ sol
        pa = np.sign(pred) * np.sqrt(np.abs(pred))
        rss = float(np.sum((pa - av) ** 2))
        full = np.zeros((12, T.shape[1]))
        full[used] = sol if space == 'thrust' else np.sign(sol) * np.sqrt(np.abs(sol))
        if best is None or rss < best['rss']:
            best = dict(space=space, Mp=full[:6].T.copy(), Mn=full[6:].T.copy(), rss=rss, n=len(E))
            if st:
                best.update(steered=st, ranges=[(lo, hi) for _, lo, hi in steer])
    return best


def steer_ranges(thr):
    """[(j, lo, hi)] of a Thrusters' steered thrusters (the order of the measured angles), for mixer_fit."""
    return [(j, thr.steer[j][3], thr.steer[j][4]) for j in thr.steered]


def mixer_model(fit, ds, settle_s=0.5, wobble=0.05, xtalk=0.25, thr=None):
    """The vehicle's own mixer, measured from the per-thruster readback on steady single-axis samples:
    thruster command a = f(M_s e_k) per axis k and sign s, with f = identity ('effort' space: per-axis effort mixing,
    thrust then follows a|a|) or a = sgn sqrt(|M_s e_k|) ('thrust' space: the mixer allocates thrust). Both are
    fitted; the one with the smaller residual is kept. Steered thrusters (``thr``, default the fit's) are measured
    through their angles (mixer_fit). Returns dict(space, Mp, Mn, rss, n[, steered, ranges]) or None."""
    m = mixer_samples(ds, settle_s, wobble, xtalk)
    if m is None or m.sum() < 30:
        return None
    thr = thr if thr is not None else (fit.physical().thr if fit is not None else None)
    steer = steer_ranges(thr) if thr is not None and thr.steered else None
    if steer and getattr(ds, 'steer', None) is None:
        return None
    return mixer_fit(np.nan_to_num(ds.body)[m], ds.thr[m], ds.steer[m] if steer else None, steer)


def measured_column(mm, j, sgn):
    """Whether the measured mixer has a column for body axis j at sign ``sgn`` (an axis never held that way, e.g. a
    person who never drove backwards, has none: the law then predicts no effect for it)."""
    return bool(np.any((mm['Mp'] if sgn > 0 else mm['Mn'])[:, j] != 0))


def signed_bounds(mm, idx, sgn):
    """Bounds for added efforts on axes ``idx`` that are multiplied by an effort of sign ``sgn`` (a decoupling
    column; +1 for a trim): an added effort may only take a sign whose mixer column was measured, since through an
    unmeasured one the model predicts nothing and the solve would push it to the bound unseen (dev-4 twin_bow_boat
    manual_hh 1009: never reversed, so a full-astern surge trim was 'free' and raised the drift by 0.38)."""
    lo = np.array([-1.0 if measured_column(mm, j, -sgn) else 0.0 for j in idx])
    hi = np.array([1.0 if measured_column(mm, j, sgn) else 0.0 for j in idx])
    return lo, hi


def decoupling_numeric(ph, mm, axes, level=0.6):
    """C, C- (6x6) whose columns make a single-axis effort push only its axis through the measured mixer and the
    identified thrusters (what the astro couple test searches for on the water, solved on the model instead)."""
    from scipy.optimize import least_squares
    idx = [AX[a] for a in axes]
    full = ph.thr.reach()
    law = MX.measured(mm)
    out = []
    for sgn in (1, -1):
        C = np.eye(6)
        for k in idx:
            if not measured_column(mm, k, sgn):    # this effort's own mixing was never seen: nothing to solve on
                continue
            others = [j for j in idx if j != k]
            lo, hi = signed_bounds(mm, others, sgn)

            e = np.zeros(6)
            e[k] = sgn * level

            def resid(c):
                Ck = np.eye(6)
                Ck[others, k] = c
                w = ph.thr.wrench(*MX.mix(law, e, Ck, Ck))
                return np.array([w[j] / max(full[j], 1e-9) for j in others])
            r = least_squares(resid, np.zeros(len(others)), bounds=(lo, hi + 1e-12))
            C[others, k] = r.x
        out.append(C)
    return out


def trim_numeric(ph, mm, bias, axes, start=None):
    """Constant body effort whose wrench through the measured mixer cancels the bias on the actuated planar axes.
    In an effort-space mixer the trim is mixed as its own part (thrust ~ (M t)|M t|), so a linear solve would be
    far too small; solved on the model instead. Only axes whose mixer column was measured are trimmed (an unmeasured
    column predicts no effect, so a trim on it would be a guess; per sign, see signed_bounds)."""
    from scipy.optimize import least_squares
    idx = [AX[a] for a in axes if AX[a] in PLANAR and (measured_column(mm, AX[a], 1) or
                                                        measured_column(mm, AX[a], -1))]
    if not idx:
        return np.zeros(6)
    lo, hi = signed_bounds(mm, idx, 1)
    b6 = np.zeros(6)
    b6[[0, 1, 5]] = bias
    full = ph.thr.reach()

    law = MX.measured(mm)

    def wrench(t):
        trim = np.zeros(6)
        trim[idx] = t
        return ph.thr.wrench(*MX.mix(law, np.zeros(6), trim=trim))

    f = lambda t: (wrench(t) + b6)[idx] / np.maximum(full[idx], 1e-9)
    # a|a| has zero slope at zero effort, so never start there: start from the linear solution and its signed root
    s0 = np.zeros(len(idx)) if start is None else np.asarray(start, float)[idx]
    best = None
    for x0 in (np.sign(s0) * np.sqrt(np.abs(s0)), s0, -0.05 * np.sign(b6[idx] + 1e-12)):
        x0 = np.where(np.abs(x0) < 1e-4, 1e-3 * np.where(hi > 0, 1, -1), x0)
        x0 = np.clip(x0, np.where(lo < 0, lo, 1e-3), np.where(hi > 0, hi, -1e-3))
        r = least_squares(f, x0, bounds=(np.minimum(lo, x0), np.maximum(hi, x0)))
        if best is None or r.cost < best.cost:
            best = r
    out = np.zeros(6)
    out[idx] = best.x
    return out


def decoupling(Gp, Gn, axes):
    """C, C- (6x6, identity outside the actuated axes) with G C = diag(G) on ``axes``."""
    idx = [AX[a] for a in axes]
    out = []
    for G in (Gp, Gn):
        C = np.eye(6)
        Gs = G[np.ix_(idx, idx)]
        if idx and np.linalg.cond(Gs) < 1e6:       # no axes (e.g. prop + fins: one thruster): nothing to decouple
            C[np.ix_(idx, idx)] = np.linalg.solve(Gs, np.diag(np.diag(Gs)))
        out.append(C)
    return out


def trim_effort(Gp, Gn, bias, axes):
    """Body effort that cancels the bias on the actuated planar axes (sign-aware: one fixed-point pass)."""
    idx = [AX[a] for a in axes if AX[a] in PLANAR]
    b = np.zeros(6)
    b[[0, 1, 5]] = bias
    e = np.zeros(6)
    for _ in range(3 if idx else 0):
        G = np.where(e >= 0, 1, 0)[None, :] * Gp + np.where(e < 0, 1, 0)[None, :] * Gn
        Gs = G[np.ix_(idx, idx)]
        if np.linalg.cond(Gs) > 1e6:
            break
        e[idx] = np.linalg.solve(Gs, -b[idx])
    return np.clip(e, -1, 1)


def trim_body(bg, bias, axes):
    """trim_effort through the full body-gain law: with extra columns (model.actuators.body_shape) the wrench is not
    a straight line in the effort, and a trim is a small effort where the secant gain is wrong (deadband)."""
    from scipy.optimize import least_squares
    idx = [AX[a] for a in axes if AX[a] in PLANAR]
    b = np.zeros(6)
    b[[0, 1, 5]] = bias
    e0 = trim_effort(bg.Gp, bg.Gn, bias, axes)     # the family column alone: the small-effort slope
    if not idx:
        return e0

    def put(x):
        e = np.zeros(6)
        e[idx] = x
        return e
    r = least_squares(lambda x: bg.wrench(put(x))[idx] + b[idx], np.clip(e0[idx], -0.99, 0.99), bounds=(-1, 1))
    return put(r.x)


def steady_speed(lin, quad, force):
    """Solve lin v + quad v|v| = force for v."""
    f = np.asarray(force, float)
    if quad <= 1e-9:
        return f / max(lin, 1e-9)
    return np.sign(f) * (-lin + np.sqrt(lin * lin + 4 * quad * np.abs(f))) / (2 * quad)


def rise_time(m, lin, quad, force, frac=0.95, dt=0.002, t_max=120.0):
    """Time from rest to ``frac`` of the steady speed under a constant force (m v' = F - lin v - quad v|v|)."""
    v_ss = abs(steady_speed(lin, quad, force))
    if v_ss <= 0 or m <= 0:
        return float('nan')
    f, v, t = abs(force), 0.0, 0.0
    while v < frac * v_ss and t < t_max:
        v += dt * (f - lin * v - quad * v * v) / m
        t += dt
    return float(t)


def speed_curves(ph, Gp, Gn, axes, efforts=(0.2, 0.4, 0.6, 0.8, 1.0), wrench=None):
    """Per signed planar axis: steady speed at each effort (pure axis), top speed, t95 (rise from rest to 95 % at
    0.6 effort) and the acceleration limit 3 v / t95 (the same definition as the astro ladder). ``wrench(e)``: the
    body-gain law (a body fit), else the force is the gain times the effort."""
    out = {}
    # the mass a pure sway or yaw push accelerates: with a slender hull's m26 the other one moves too (Schur
    # complement of the 2x2 block); diagonal M: the diagonal itself
    Mf = np.asarray(ph.M, float)
    M = np.array([Mf[0, 0], Mf[1, 1] - Mf[1, 2] ** 2 / Mf[2, 2], Mf[2, 2] - Mf[1, 2] ** 2 / Mf[1, 1]])
    for a in axes:
        i = {'surge': 0, 'sway': 1, 'yaw': 2}.get(a)
        if i is None:
            continue
        r = (0, 1, 5)[i]
        for sgn, G in ((1, Gp), (-1, Gn)):
            g = abs(G[r, r])
            if wrench is None:
                force = lambda e: g * e
            else:
                force = lambda e: abs(wrench(sgn * e * np.eye(6)[r])[r])
            v = np.array([steady_speed(ph.lin[i], ph.quad[i], force(e)) for e in efforts])
            t95 = rise_time(M[i], ph.lin[i], ph.quad[i], force(0.6))
            vmax = float(v[-1])
            out[f'{a}{"+" if sgn > 0 else "-"}'] = dict(effort=list(efforts), speed=v.tolist(), vmax=vmax,
                                                       t95=float(t95), accel=float(3 * vmax / max(t95, 1e-9)))
    return out


def vertical(ph, spec, Gp=None):
    v = ph.vertical
    if v is None:
        return {}
    roll0, pitch0 = v.trim()
    hold = None
    if Gp is not None and abs(Gp[2, 2]) > 1e-6:
        hold = float(-v.F_net / Gp[2, 2])
    return dict(net_buoyancy_N=float(v.F_net), ballast_g=float(-v.F_net / GRAV * 1000.0),
                roll0_deg=float(np.degrees(roll0)), pitch0_deg=float(np.degrees(pitch0)),
                roll_moment_Nm=float(v.L_0), pitch_moment_Nm=float(v.M_0), hold_effort=hold)


COMMAND_FREE_WITHHELD = ('gains (effort -> force)', 'decoupling', 'trim effort', 'speed curves',
                         'velocity and acceleration limits', 'CG offset', 'thruster gains', 'vertical hold effort',
                         'net buoyancy in N and ballast grams')


def coast_time(m, lin, quad, v0, frac=0.05, dt=0.002, t_max=120.0):
    """Time for a coast m v' = -lin v - quad v|v| from v0 to ``frac`` v0 (ratios only: m scales out)."""
    if v0 <= 0 or m <= 0 or lin + quad <= 0:
        return float('nan')
    v, t = v0, 0.0
    while v > frac * v0 and t < t_max:
        v -= dt * (lin * v + quad * v * v) / m
        t += dt
    return float(t)


def derive_none(fit):
    """A command-free fit (decays, coasts, stills): only quantities that do not need the force scale or a command
    model. Everything else is withheld, and the notes say so in plain words."""
    ph, spec = fit.physical(), fit.spec
    M = np.array([ph.M[0, 0], ph.M[1, 1], ph.M[2, 2]])
    pr = dict(top_speed=spec.top_speed(), yaw_rate=(spec.prior or {}).get('yaw_rate', 1.0))
    v0 = (pr['top_speed'], 0.6 * pr['top_speed'], pr['yaw_rate'])
    bias_v = np.array([steady_speed(ph.lin[i], ph.quad[i], ph.bias[i]) for i in range(3)])
    out = dict(gain_source='none: command-free fit (decays, coasts and stills only)', bias_velocity=bias_v,
               bias_acceleration=ph.bias / M, current=np.asarray(fit.current),
               damping_per_mass=dict(linear=ph.lin / M, quadratic=ph.quad / M),
               coast_t95={a: coast_time(M[i], ph.lin[i], ph.quad[i], v0[i]) for i, a in
                          enumerate(('surge', 'sway', 'yaw'))},
               mixer=None, withheld=list(COMMAND_FREE_WITHHELD),
               notes=['command-free fit: no command was modelled, so ' + ', '.join(COMMAND_FREE_WITHHELD) +
                      ' are withheld (never guessed); record io.command or io.thrusters to get them']
               + [c['note'] for c in fit.diag.get('constraints') or []] + list(fit.diag.get('notes') or []))
    v = ph.vertical
    out['vertical'] = {}
    if v is not None:
        roll0, pitch0 = v.trim()
        out['vertical'] = dict(roll0_deg=float(np.degrees(roll0)), pitch0_deg=float(np.degrees(pitch0)),
                               sink_acceleration=float(v.F_net / v.m_w),
                               roll_period_s=float(2 * np.pi * np.sqrt(v.I_p / v.k_p)) if v.k_p > 0 else float('nan'),
                               pitch_period_s=float(2 * np.pi * np.sqrt(v.I_q / v.k_q)) if v.k_q > 0 else float('nan'))
    return out


def derive(fit, ds=None):
    """Point values (no uncertainty) of every correction."""
    if fit.actuator == 'none':
        return derive_none(fit)
    spec = fit.spec
    ph = fit.physical()
    axes = [a for a in spec.axes()]
    mm = None
    if fit.actuator == 'body':
        bg = fit.body_gain()
        # decoupling sees the gain at the push level (the straight family column is that gain already)
        Gp, Gn = bg.secant(0.6) if bg.H else (bg.Gp, bg.Gn)
        src = 'body fit'
    else:
        g = gain_from_readback(fit, ds) if ds is not None else None
        # with steered thrusters the measured angles are part of the mixer (virtual thrusts, mixer_fit)
        mm = mixer_model(fit, ds, thr=ph.thr) if ds is not None else None
        if g is None:
            from ..est.fit import nominal_body_gain
            Gp, Gn = nominal_body_gain(spec, ph)
            src = 'thrusters fit + nominal mixer (no body/readback pair in the log)'
        else:
            Gp, Gn = g
            src = 'thrusters fit + observed mixer'
    dec_axes = [a for a in axes if a in ('surge', 'sway', 'yaw', 'heave')]
    # physical constraints the fit ended on (damping pinned at 0, a mass at its floor, a gain at 0): what the data
    # could not support, said plainly
    notes = [c['note'] for c in fit.diag.get('constraints') or []] + list(fit.diag.get('notes') or [])
    loose = [a for a in ('sway', 'yaw') if a not in axes]
    if loose:
        # no correction in body effort reaches an axis nothing pushes alone: say so instead of a 'withheld' reason
        why = 'no thruster pushes ' + (' or '.join(loose)) + ' alone'
        if getattr(spec, 'surfaces', None):
            why += ('; the control surfaces push sway and yaw only together (cancelling a yaw moment with them '
                    'makes a sideways push) and only with flow, never at rest')
        notes.append(f'no decoupling or trim exists for {" and ".join(loose)}: {why}. Their drift is reported (bias '
                     f'force and bias velocity), not corrected')
    if fit.actuator == 'thrusters' and mm is not None:
        C, Cn = decoupling_numeric(ph, mm, dec_axes)
        src += f' ({mm["space"]}-space, {mm["n"]} samples)'
    elif fit.actuator == 'body' and body_shape(fit.shape)[0] == 'quadratic':
        # thrust ~ effort^2 per axis: an effort-space mixer, where cross terms act inside the square and a linear
        # rule overshoots; without a per-thruster readback the correct matrix cannot be measured, so none is given
        C, Cn = np.eye(6), np.eye(6)
        notes.append('decoupling not derived: this vehicle mixes in effort space (thrust ~ effort^2) and the log '
                     'has no per-thruster readback; add io.thrusters (e.g. the driver\'s PWM readback) to measure it')
    else:
        C, Cn = decoupling(Gp, Gn, dec_axes)
    if fit.actuator == 'thrusters' and mm is not None:
        trim = trim_numeric(ph, mm, ph.bias, axes, start=trim_effort(Gp, Gn, ph.bias, axes))
    elif fit.actuator == 'body' and body_shape(fit.shape)[0] == 'quadratic':
        # an effort-space mixer mixes a multi-axis trim inside one square: without the mixer (a readback) the trim's
        # effect cannot be predicted, so none is given (the bias velocity below still serves velocity controllers)
        trim = np.zeros(6)
        notes.append('trim effort not derived: effort-space mixer without a per-thruster readback (io.thrusters)')
    elif fit.actuator == 'body' and bg.H:
        trim = trim_body(bg, ph.bias, axes)
    else:
        trim = trim_effort(Gp, Gn, ph.bias, axes)
    bias_v = np.array([steady_speed(ph.lin[i], ph.quad[i], ph.bias[i]) for i in range(3)])
    out = dict(gain_source=src, Gp=Gp, Gn=Gn, decoupling=C, decoupling_negative=Cn, trim_effort=trim,
               bias_force=ph.bias, bias_velocity=bias_v, current=np.asarray(fit.current),
               speed=speed_curves(ph, Gp, Gn, axes, wrench=bg.wrench if fit.actuator == 'body' else None), delay=fit.delay, lag=fit.lag, notes=notes,
               mixer=None if mm is None else mm['space'])
    if fit.actuator == 'thrusters':
        out['cg_offset'] = np.array([fit.sol.get('cgx'), fit.sol.get('cgy')])
        out['thruster_gain'] = dict(zip(ph.thr.names, (ph.thr.kf / np.median(ph.thr.kf)).tolist()))
    else:
        # equivalent lever: yaw moment per unit surge force (N = dy * X for a push line offset dy)
        out['cg_offset'] = np.array([np.nan, Gp[5, 0] / Gp[0, 0] if abs(Gp[0, 0]) > 1e-9 else np.nan])
    out['vertical'] = vertical(ph, spec, Gp)
    return out


def vertical_vector(v):
    """The vertical correction as the vector its 90 % interval covers: net buoyancy (N; or the sink acceleration when
    the force scale is unknown), roll0 (deg), pitch0 (deg)."""
    return [v.get('net_buoyancy_N', v.get('sink_acceleration', np.nan)), v.get('roll0_deg', np.nan),
            v.get('pitch0_deg', np.nan)]


def cov_sqrt(cov):
    """L with L L^T = cov: Cholesky, or (numerically indefinite, e.g. an equation the log never excites) the
    symmetric square root with negative eigenvalues set to 0."""
    cov = np.asarray(cov, float)
    try:
        return np.linalg.cholesky(cov + 1e-12 * np.eye(len(cov)))
    except np.linalg.LinAlgError:
        e, V = np.linalg.eigh(0.5 * (cov + cov.T))
        return V * np.sqrt(np.maximum(e, 0.0))


def with_uncertainty(fit, ds=None, draws=200, seed=0, keys=('trim_effort', 'bias_velocity', 'cg_offset',
                                                               'bias_force')):
    """Point values plus 90 % intervals of the listed vector quantities, by sampling the posterior; then the export
    gate (export/gate.py) withholds every correction the data cannot show helps."""
    import copy
    base = derive(fit, ds)
    keys = tuple(k for k in keys if k in base)
    rng = np.random.default_rng(seed)
    L = cov_sqrt(fit.sol.cov)
    samples = {k: [] for k in keys}
    vert = []
    for _ in range(draws):
        f2 = copy.copy(fit)
        f2.sol = copy.copy(fit.sol)
        f2.sol.mean = fit.sol.mean + L @ rng.standard_normal(len(fit.sol.mean))
        try:
            d = derive(f2, ds)
        except (np.linalg.LinAlgError, ValueError):
            continue
        for k in keys:
            samples[k].append(np.asarray(d[k], float))
        if d['vertical']:
            vert.append(vertical_vector(d['vertical']))
    ci = {k: (np.percentile(v, 5, axis=0), np.percentile(v, 95, axis=0)) for k, v in samples.items() if v}
    if vert:
        vert = np.array(vert)
        ci['vertical'] = (np.nanpercentile(vert, 5, axis=0), np.nanpercentile(vert, 95, axis=0))
    base['ci90'] = ci
    from .gate import gate
    return gate(fit, ds, base, draws=draws, seed=seed)
