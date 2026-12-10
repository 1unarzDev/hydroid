"""hydroid as a library: describe a vehicle, characterize it, predict and compare.

    import hydroid
    spec = hydroid.describe_vehicle(name='boat', hull='surface', mass=31.0, inertia=[2.1, 2.4, 3.9],
                            thrusters=[dict(name='FL', position=[0.4, -0.3, 0.1], direction=[1, 0, 0], kf=51.5,
                                            kr=40.2), ...])          # FRD about the CG; or hydroid.load('dir/')
    res = hydroid.characterize(vehicle, spec, plan='standard')         # -> Result(card, log, fit, derived, meta)
    pred = hydroid.predict(res.card, other_log, spec)                  # open-loop replay of a log's commands
    cmp = hydroid.compare(card_a, card_b)                              # per quantity, with 90 % intervals

``vehicle`` is anything with the Vehicle interface (hydroid.io): ``now() sleep(dt) sample() send_body(e6)
send_thrusters(a) stop()``. hydroid never looks at the clock itself, so a simulator stepped in-process runs as fast
as it computes. Nothing here imports ROS, a terminal UI or jax.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

from . import yamlio as Y



# ---------------------------------------------------------------------------------------------- describe
def load(path):
    """A vehicle from its description (a URDF plus hydroid.yaml; see hydroid.describe.spec)."""
    from .describe import spec as S
    return S.load(path)


def describe_vehicle(name, hull, mass, inertia, thrusters, io=None, arena=None, limits=None, prior=None):
    """A vehicle without a URDF. ``inertia``: [Ixx, Iyy, Izz] or 3x3 (kg m^2, FRD about the CG). ``thrusters``: one
    dict per thruster: name, position (m, FRD from the CG), direction (FRD thrust direction for a positive command),
    and kf, kr (N at full forward/reverse) or curve: t200 (voltage) or table: [[cmd, N], ...]; optional deadband
    (command fraction) and lag (s)."""
    from .actuate import thruster as KT
    from .describe.spec import Thruster, VehicleSpec
    if hull not in ('surface', 'submerged'):
        raise Y.ConfigError(f'{name}: hull must be surface or submerged')
    I = np.asarray(inertia, float)
    I = np.diag(I) if I.shape == (3,) else I
    if I.shape != (3, 3) or float(mass) <= 0:
        raise Y.ConfigError(f'{name}: mass > 0 and inertia [Ixx, Iyy, Izz] or 3x3 are required')
    out = []
    for j, t in enumerate(thrusters):
        what = f'{name}: thrusters[{j}]'
        Y.check_keys(t, ('name', 'position', 'direction', 'kf', 'kr', 'curve', 'voltage', 'table', 'deadband',
                         'lag'), what)
        d = np.asarray(t.get('direction', [1, 0, 0]), float)
        tab = None
        if t.get('curve') == 'table' or 'table' in t:
            tab, kf, kr = KT.table(t['table'], Path.cwd(), what)
        else:
            kf, kr = KT.gains(t, what)
        out.append(Thruster(str(t.get('name', j)), KT.vec(t['position'], f'{what}: position'),
                            d / np.linalg.norm(d), kf, kr, float(t.get('deadband', 0.0)), float(t.get('lag', 0.05)),
                            tab))
    from .io.sinks import check_io
    check_io(io, 'io')
    return VehicleSpec(name, hull, float(mass), I, out, dict(io or {}), dict(arena or {}), dict(limits or {}),
                       dict(prior or {}), source='hydroid.describe_vehicle')


# ---------------------------------------------------------------------------------------------- characterize
@dataclass
class Result:
    card: dict                       # the card (hydroid.export.card): model, corrections, intervals, gate
    log: object                      # everything the plan recorded (hydroid.log.Log)
    fit: object                      # the fit (hydroid.est.fit.Fit)
    derived: dict                    # corrections with intervals, before the card's rounding
    meta: dict = field(default_factory=dict)
    extra_logs: dict = field(default_factory=dict)   # e.g. the optimized plan's validation flights
    labels: object = None            # hydroid.quality.Labels the fit was weighted by (None: labels off)
    pem: object = None               # hydroid.est.pem.Fit (None: PEM not run; card['pem']['reason'] says why)
    envelope_words: list = field(default_factory=list)
    selection: object = None         # hydroid.est.select.Selection (select='verify'|'learned'), else None


def run(vehicle, spec, plan='quick', thrusters=False, minutes=20.0, refit=None, on_segment=None, say=None,
        prims=None):
    """Drive ``plan`` on ``vehicle``; returns (log, fit or None, meta, extra logs). The optimized plan fits as it
    goes (its fit is returned); quick and standard return fit None (``prims``: that plan's manoeuvres, if already
    built)."""
    from .plans import plans as PL, runner as R
    if plan == 'optimized':
        from .plans import optimized as OP
        r = OP.run(vehicle, spec, minutes=minutes, thrusters=thrusters, refit=refit,
                   say=say or (lambda *a, **k: None), on_segment=on_segment)
        return r.log, r.fit, dict(r.meta), {'validation': r.validation_log}
    if plan not in PL.PLANS:
        raise ValueError(f'plan must be one of {", ".join(list(PL.PLANS) + ["optimized"])}')
    prims = prims if prims is not None else PL.PLANS[plan](spec, thrusters=thrusters)
    log = R.run(vehicle, prims, meta=dict(plan=plan), axes=spec.axes(), on_segment=on_segment, unsaturate=True,
                hold=R.hold_gains(spec) or None)       # submerged: attitude / depth / heading held under primitives
    return log, None, {}, {}


LIVE_PLANS = ('watch', 'drive', 'optimized', 'quick', 'standard')   # poolside: the vehicle is in the water now


def resolve_select(select, theta0=None, plan='fit', live=None):
    """(mode, record) for identify's ``select``. 'auto' follows the setting (BRIEF: poolside live, offline on logs):
    an offline log fit (no previous card to warm-start from, not a live plan) gets 'verify_all' (time is cheap: every
    candidate, a submerged vehicle's 6-DOF PEM too); a poolside refit (``theta0`` given or a live plan, or
    ``live=True``) gets 'rules' (the warm-start refit inside the poolside budget). ``live=False`` forces offline.
    Other values pass through. HYDROID_SELECT_AUTO_OFFLINE overrides the offline mode (test/conftest.py: 'rules')."""
    if select != 'auto':
        return select, dict(requested=select, resolved=select)
    if live is None:
        live = theta0 is not None or plan in LIVE_PLANS
        why = ('warm start from a previous card' if theta0 is not None else f'live plan {plan!r}') if live else \
            'no previous card, not a live plan'
    else:
        why = f'live={bool(live)} given'
    import os
    mode = 'rules' if live else os.environ.get('HYDROID_SELECT_AUTO_OFFLINE', 'verify_all')   # tests: 'rules'
    why = (f'poolside refit ({why}): the rules warm-start fits the poolside budget' if live else
           f'offline log fit ({why}): every candidate verified on held-back blocks of the log (time is cheap)')
    return mode, dict(requested='auto', resolved=mode, setting='poolside' if live else 'offline', why=why)


def identify(log, spec, plan='fit', actuator='auto', bollard=None, fit=None, meta=None, draws=100, seed=0,
             quality=True, pem='auto', theta0=None, pem_kw=None, select='rules', select_kw=None, setup_check='auto',
             excitation=True, live=None):
    """Check the thruster signs (hydroid.est.signs; raises SignError), label the data's quality (hydroid.quality),
    fit (unless ``fit`` is given), derive the corrections with intervals, gate them, build the card. ``meta``: extra
    card sections (``log_path`` is the log's file, recorded in the card).

    ``quality``: True labels every window trusted / degraded / suspect / invalid and weights both fits by it
    (hydroid.quality.WEIGHT); the labels and their evidence are in the card (``quality``). A Labels object may be
    passed instead.
    ``pem``: the prediction-error fit (hydroid.est.pem, multi-step) on the usable stretches, warm-started from the
    equation-error fit, or from ``theta0`` (a previous PEM card: a warm refit). 'auto' = when jax is installed, the
    log has per-thruster commands and the card is planar (a 6-DOF PEM refit does not fit the poolside budget);
    True forces it, False skips it. The EE fit stays the warm start, the source of the exported corrections and the
    fallback; the card says which model is primary (``fit.primary``) and why.
    ``select``: how the fit structure is chosen. 'rules' (default): the hand rules above. 'verify': every candidate
    configuration (hydroid.est.select: EE / PEM horizons / speed terms / yaw-bias / label weights / levelling) is
    fitted on time blocks of this log and scored on the held-back blocks; the best (or a stack, or one per yaw-rate
    regime) is refitted on all data and becomes primary. 'verify' fits the cheap (poolside) set (select.VERIFY_SET:
    the EE variants, the rules' PEM and its no-yaw-bias twin); 'verify_all' every candidate (offline logs);
    'learned' the learned proposal's top-k.
    'auto' resolves by setting (resolve_select: an offline log fit gets 'verify_all', a poolside refit 'rules'; ``live``
    overrides the inference); the resolution is in the card (``select_setting``).
    The decision and its evidence are in the card (``selection``); ``select_kw`` goes to select.identify_select.
    ``setup_check``: 'auto' runs hydroid.check.thrusters when the sign check could not judge every thruster (no
    per-thruster pulses of the product's runner in the log: manual, closed-loop or foreign logs); verdicts in
    ``card['check']``. A reversed or permuted verdict (the check's own gates passed) does not stop the fit: the card's
    ``fit.status`` reads 'setup_error' with the line to fix, and ``card['warnings']`` says so. True always, False never.
    ``excitation``: per-axis excitation of the fits (hydroid.est.excitation) in ``card['excitation']``; an axis under
    its threshold is 'not identified' and (rules path) its mass and damping fall back to the EE fit or the prior."""
    from .est import dataset as D, fit as F, signs as SG
    from .export import card as XC, derive as X
    log = D.finite(log)                            # NaN/inf sensor rows (driver glitches) become gaps everywhere
    signs = SG.require(log, spec)                  # a reversed thruster cannot be fitted honestly: stop first
    chk = _setup_check(log, spec, signs, setup_check)
    labels, qnote = _labels(log, spec, quality)
    ds = D.build(log, labels=labels)
    if fit is None:
        fit = F.fit(ds, spec, actuator=actuator, bollard=bollard or None)
    der = X.with_uncertainty(fit, ds, draws=draws, seed=seed)
    unsure = [r.name for r in signs if r.thrust == 'inconclusive']
    if unsure:                                     # direction not confirmed: say so, never call it 'weak'
        der['notes'] = list(der.get('notes') or []) + [
            f'thrust direction not confirmed for {", ".join(unsure)} (too little motion in its pulses): its gain is '
            f'not evidence of a weak thruster; run hydroid check --spin with clear water to confirm it']
    meta = dict(meta or {})
    log_path = meta.pop('log_path', '')
    checked = [r for r in signs if r.thrust != 'unknown']
    if checked:
        meta['signs'] = {r.name: dict(thrust=r.thrust, readback=r.readback, gain=round(r.gain, 3), z=round(r.z, 1))
                         for r in checked}
    if labels is not None:
        meta['quality'] = labels.card()
    elif qnote:
        meta['quality'] = dict(skipped=qnote)
    sel = None
    select, meta['select_setting'] = resolve_select(select, theta0=theta0, plan=plan, live=live)
    if select not in ('rules', 'verify', 'verify_all', 'learned'):
        raise ValueError(f"select must be 'rules', 'verify', 'verify_all', 'learned' or 'auto', not {select!r}")
    if select in ('verify', 'verify_all', 'learned'):
        from .est import select as SEL
        sel = SEL.identify_select(log, spec, labels, fit, mode=select, actuator=actuator,
                                  theta0=None if select == 'verify_all' else theta0,   # offline: all data, no cap
                                  **(select_kw or {}))
        meta['selection'] = sel.info
        pfit, why = _selected_pem(sel)
        win_fit = sel.fits.get(sel.winner) if sel.winner else None
        if sel.mode != 'none' and SEL.BY_NAME[sel.winner].kind == 'ee' and win_fit is not None \
                and sel.winner != 'ee':
            fit = win_fit                          # the selected EE variant is the card's model
            der = X.with_uncertainty(fit, ds, draws=draws, seed=seed)
    else:
        poolside = bool(live) if live is not None else theta0 is not None     # cli.finish passes live=True
        pfit, why = fit_pem(log, spec, labels, fit, mode=pem, theta0=theta0, live=poolside, **(pem_kw or {}))
    exc = None
    if excitation:
        from .est import excitation as EX
        fit_g, pfit, exc = EX.gate(fit, pfit, ds, spec, replace=sel is None)
        if fit_g is not fit:                       # an EE axis went back to its prior: corrections from that model
            fit = fit_g
            der = X.with_uncertainty(fit, ds, draws=draws, seed=seed)
        meta['excitation'] = exc
    meta['pem'] = pem_section(pfit, why)
    env_words = _envelope(log, labels, der, meta)
    card = XC.build(fit, der, plan=plan, log_path=log_path, meta=meta or None)
    ps = meta['pem']
    if sel is not None and sel.winner is not None and sel.mode != 'none':
        win = SEL.BY_NAME[sel.winner]
        card['fit']['primary'] = 'pem' if win.kind == 'pem' and pfit is not None else 'ee'
        card['fit']['primary_why'] = (f'selected by in-session verification ({sel.mode}): {sel.winner} '
                                      f'({win.describe()}); {sel.info.get("why", "")}')
        if win.kind == 'ee' and sel.fits.get(sel.winner) is not None:
            card['fit']['selected_ee'] = sel.winner
    elif ps.get('used') and not ps.get('fallback_to_start'):
        card['fit']['primary'] = 'pem'
        card['fit']['primary_why'] = ('PEM multi-step fit ' + ('converged' if ps.get('ok') else
                                      'not fully converged (objective below its EE start): ' +
                                      '; '.join(ps.get('warnings') or [])))
    else:
        card['fit']['primary'] = 'ee'
        card['fit']['primary_why'] = ('PEM fell back to its EE start (fitted objective worse)' if ps.get('used')
                                      else f'PEM not run: {ps.get("reason")}')
    _status(card, chk, exc)
    res = Result(card, log, fit, der, meta)
    res.labels, res.pem, res.envelope_words = labels, pfit, env_words
    res.selection = sel
    return res


def free_run_model(res, spec):
    """The batched free-run predictor of an identify Result: ``run(a_hist (B, P+K, n), dt, P, eta0 (B, 6), nu0 (B, 6))
    -> eta (B, K+1, 6)``. With a selection (select='verify'|'learned') this is what verification chose: the stack of
    the refitted candidates with its weights (per yaw-rate regime when chosen); else the primary model (PEM card or
    EE fit)."""
    from .est import select as SEL
    sel = getattr(res, 'selection', None)
    if sel is not None and sel.mode != 'none':
        p = sel.predictor(spec)
        if p is not None:
            return p
    if res.card.get('fit', {}).get('primary') == 'pem' and res.pem is not None:
        return SEL.CardRun(res.pem.card, spec)
    return SEL.EERun(res.fit, len(spec.thrusters))


def primary_model(res, spec):
    """The batched free-run predictor of the card's own primary model alone (what is exported: the PEM card when
    ``fit.primary`` is 'pem', else the EE fit, which is the selected EE variant when verification chose one), ignoring
    any stack. Same interface as free_run_model; with select='rules' the two are the same model."""
    from .est import select as SEL
    if res.card.get('fit', {}).get('primary') == 'pem' and res.pem is not None:
        return SEL.CardRun(res.pem.card, spec)
    return SEL.EERun(res.fit, len(spec.thrusters))


def _selected_pem(sel):
    """(PEM fit, reason) from a Selection: the winner's refit when it is a PEM candidate, else the best-scoring PEM
    candidate's refit (kept in the card, not primary), else None."""
    from .est import select as SEL
    if sel.mode == 'none':
        return None, f'selection not possible: {sel.info.get("why", "")}'
    names = [sel.winner] if SEL.BY_NAME[sel.winner].kind == 'pem' else []
    names += sorted((n for n, s in sel.scores.items() if SEL.BY_NAME[n].kind == 'pem' and 'pos10' in s),
                    key=lambda n: sel.scores[n]['pos10'])
    for n in names:
        fp = sel.fits.get(n)
        if fp is not None:
            fp.card.info['selection'] = dict(candidate=n, mode=sel.mode, winner=sel.winner, weights=sel.weights)
            return fp, ''
    return None, f'no PEM candidate refitted (winner {sel.winner})'


def _setup_check(log, spec, signs, mode='auto'):
    """hydroid.check.thrusters on a log whose thrusters the pulse sign check could not judge: the card section, or
    None when not run (``mode`` False, or 'auto' with every thruster judged by its own pulses)."""
    if mode is False or mode is None:
        return None
    if mode == 'auto' and signs and all(r.thrust != 'unknown' for r in signs):
        return None
    from . import check as CK
    try:
        res = CK.thrusters(log, spec)
    except (ValueError, np.linalg.LinAlgError, KeyError, IndexError) as e:   # never block a fit on the check
        return dict(ran=False, reason=f'thruster check failed: {e}')
    names = [t.name for t in spec.thrusters]
    out, fixes = {}, []
    for v in res.verdicts:
        conf = v.confidence
        out[v.name] = dict(verdict=v.verdict, confidence=None if not np.isfinite(conf) else round(conf, 3),
                           gain=round(float(v.gain), 3), gain_sd=round(float(v.gain_sd), 3),
                           slot=names[v.slot] if v.slot is not None else None, evidence=v.evidence)
        if v.verdict == 'reversed':
            fixes.append(f'fix thruster {v.name}: it pushes the opposite way to the description (p {conf:.2f}); flip '
                         f'it in the stack (the driver\'s reversed flag) or negate its axis in the vehicle file')
        elif v.verdict == 'permuted' and v.slot is not None:
            fixes.append(f'fix thruster {v.name}: its channel drives thruster {names[v.slot]} (p {conf:.2f}); '
                         f'correct the channel order in the stack or the vehicle file')
    return dict(ran=True, source='hydroid.check.thrusters (the log has no per-thruster pulses to check signs on)',
                verdicts=out, assignment=[names[k] for k in res.assignment], setup_errors=fixes,
                words=CK.words(res))


def _status(card, chk, exc):
    """card['fit']['status'] ('ok' | 'setup_error'), its message, card['check'] and card['warnings']."""
    warn = []
    card['fit']['status'] = 'ok'
    if chk is not None:
        card['check'] = chk
        if chk.get('setup_errors'):
            card['fit']['status'] = 'setup_error'
            card['fit']['message'] = '; '.join(chk['setup_errors'])
            warn.append('setup error: ' + card['fit']['message'] + '. The model was fitted to a miswired vehicle: do '
                        'not use it; fix the wiring or the vehicle file and identify again')
    if exc and exc.get('not_identified'):
        warn.append(f'not identified: {", ".join(exc["not_identified"])} (the log barely moves the vehicle on '
                    f'{"this axis" if len(exc["not_identified"]) == 1 else "these axes"}); '
                    + '; '.join(exc.get('words') or []))
    if warn:
        card['warnings'] = list(card.get('warnings') or []) + warn


def _labels(log, spec, quality):
    """(Labels or None, note)."""
    if quality is False or quality is None:
        return None, 'quality labels off'
    if not isinstance(quality, bool):
        return quality, ''
    from . import quality as Q
    try:
        return Q.label(log, spec), ''
    except (ValueError, np.linalg.LinAlgError) as e:   # never block a fit on the labeller; say so in the card
        return None, f'quality labels failed: {e}'


PEM_MS_H = 6.0             # free-run horizon of the PEM dynamics stage (s; SYSTEM §3.3: ~ the use horizon)
PEM_MIN_SEG_S = 8.0        # usable stretches shorter than this are left to the EE fit (free runs need h + 2 s)
PEM_MIN_TOTAL_S = 30.0     # less usable data than this: no PEM
PEM_MAX_S = 600.0          # cold fit: at most this much of the pooled stretches (the most excited 20 s pieces); a
                           # cold fit costs ~5 s per s of data on the loaded box (11-25 bag: 158 s -> 638 s)
PEM_WARM_MAX_S = 120.0     # warm refit (watch mode, poolside budget <= 30 s): loopback 96 s -> 24 s warm, 12-06
PEM_PIECE_S = 20.0         # pieces the pooled stretches are cut into before picking (= the PEM chunk length)


def pick_segments(log, segs, cap, piece_s=PEM_PIECE_S, min_s=PEM_MIN_SEG_S):
    """At most ``cap`` s of ``segs``: cut into pieces of <= ``piece_s`` (a remainder shorter than ``min_s`` joins the
    piece before it), score each by how much the per-thruster commands move (sum over thrusters of std + mean |a|),
    keep the best until ``cap``. Returned in time order. All of ``segs`` when they fit."""
    if sum(b - a for a, b in segs) <= cap:
        return list(segs)
    th = log['thrusters']
    ta, A = th.t, np.asarray(th['a'], float).reshape(len(th.t), -1)
    pieces = []
    for a, b in segs:
        n = max(1, int(np.floor((b - a) / piece_s)))
        cuts = list(a + piece_s * np.arange(n + 1))
        cuts[-1] = b if b - cuts[-1] < min_s else cuts[-1]
        if cuts[-1] < b:
            cuts.append(b)
        pieces += [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]
    score = []
    for a, b in pieces:
        m = (ta >= a) & (ta < b)
        score.append(float(np.sum(A[m].std(axis=0) + np.abs(A[m]).mean(axis=0))) if m.sum() > 2 else 0.0)
    out, tot = [], 0.0
    for i in np.argsort(score)[::-1]:
        if tot >= cap:
            break
        out.append(pieces[i])
        tot += pieces[i][1] - pieces[i][0]
    return sorted(out)


def pem_available():
    try:
        import jax  # noqa: F401
        return True
    except ImportError:
        return False


def fit_pem(log, spec, labels, ee, mode='auto', theta0=None, maxiter=200, ms=PEM_MS_H, min_seg_s=PEM_MIN_SEG_S,
            r_imu=None, verbose=False, live=False):
    """The PEM fit on the label-weighted usable stretches, or (None, reason). ``live`` (poolside refit, SYSTEM §5
    <= 30 s): at most PEM_WARM_MAX_S of data even without a previous card, and a warm refit gets pem.WARM_LM
    iterations and the substep cap pem.WARM_NSUB_GROWTH."""
    import os
    if mode is False or mode is None:
        return None, 'off'
    if mode == 'auto' and os.environ.get('HYDROID_PEM', '1') == '0':
        return None, 'off (HYDROID_PEM=0)'
    if not pem_available():
        return None, 'jax is not installed (pip install jax): EE card only'
    if 'thrusters' not in log or len(log['thrusters'].t) < 10:
        return None, 'needs per-thruster commands (io.thrusters readback): EE card only'
    if mode == 'auto' and getattr(spec, 'submerged', False):
        return None, 'a 6-DOF PEM refit takes minutes (over the 30 s poolside budget): EE card; pass pem=True offline'
    t_a, t_b = log.span()
    if labels is not None:
        segs = labels.segments(min_s=min_seg_s)
        weight = labels.weight_at
    else:
        segs, weight = [(t_a + 1.0, t_b - 0.5)], None
    tot = sum(b - a for a, b in segs)
    if tot < PEM_MIN_TOTAL_S:
        return None, f'only {tot:.0f} s of usable stretches >= {min_seg_s:g} s (need {PEM_MIN_TOTAL_S:g}): EE card only'
    pooled = segs
    segs = pick_segments(log, segs, PEM_WARM_MAX_S if (theta0 is not None or live) else PEM_MAX_S, min_s=min_seg_s)
    from .est import pem as PEM
    warm_kw = dict(maxiter_lm=PEM.WARM_LM, nsub_growth=PEM.WARM_NSUB_GROWTH) if (live and theta0 is not None) else {}
    start = theta0
    if start is None and ee is not None and getattr(ee, 'actuator', '') == 'thrusters':
        start = ee.physical()
    try:
        fp = PEM.fit(log, spec, segs, pose_stream='odom', r_imu=np.zeros(3) if r_imu is None else r_imu,
                     theta0=start, maxiter=maxiter, multistep=dict(h=ms), weight=weight, verbose=verbose, **warm_kw)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as e:
        return None, f'PEM failed ({e}): EE card'
    fp.card.info['segments'] = [(round(a, 2), round(b, 2)) for a, b in segs]
    fp.card.info['warm'] = theta0 is not None
    fp.card.info['pooled_s'] = round(float(tot), 1)
    fp.card.info['pooled_segments'] = len(pooled)
    return fp, ''


def pem_section(fp, why=''):
    """The card's PEM section: primary or not and why, timing, warnings, the fitted card's values with sd."""
    if fp is None:
        return dict(used=False, reason=why)
    info = fp.card.info
    tim = info.get('timing') or {}
    summ = {k: [round(v, 6), round(s, 6)] for k, (v, s) in fp.card.summary().items()
            if not k.startswith(('R_', 'Q_', 'S_ms', 'ba'))}
    fb = any('FALLBACK' in w for w in info.get('warnings') or [])
    return dict(used=True, ok=bool(info.get('ok')), fallback_to_start=fb, warm=bool(info.get('warm')),
                seconds=round(float(fp.seconds), 1), message=str(info.get('message', '')),
                warnings=list(info.get('warnings') or []), dofs=list(info.get('dofs') or []),
                segments=len(info.get('segments') or []),
                fitted_s=round(sum(b - a for a, b in info.get('segments') or []), 1),
                pooled_s=info.get('pooled_s'),
                timing={k: v for k, v in tim.items() if k.endswith('_s')}, theta=summ)


def _envelope(log, labels, der, meta):
    """The fitted envelope in the card, and notes where an exported quantity leaves it (a speed curve asked for an
    effort / speed the fit never saw)."""
    from .est import envelope as E
    if 'thrusters' not in log or len(log['thrusters'].t) < 10:
        return []
    segs = labels.segments() if labels is not None else None
    try:
        env = E.of(log, segs or None)
    except (ValueError, IndexError, KeyError):
        return []
    words = env.words()
    meta['envelope'] = dict(lo=env.lo.tolist(), hi=env.hi.tolist(), effort_lo=env.a_lo.tolist(),
                            effort_hi=env.a_hi.tolist(), seconds=env.seconds, words=words)
    out = []
    w = np.maximum(env.hi - env.lo, 1e-6)
    for key, cur in (der.get('speed') or {}).items():
        ax = {'surge': 0, 'sway': 1, 'yaw': 2}.get(key[:-1])
        if ax is None:
            continue
        sgn = 1 if key.endswith('+') else -1
        edge = env.hi[ax] + 0.15 * w[ax] if sgn > 0 else -(env.lo[ax] - 0.15 * w[ax])
        sp = np.abs(np.asarray(cur.get('speed', []), float))
        ef = np.asarray(cur.get('effort', []), float)
        bad = sp > max(edge, 0.0)
        if bad.any():
            unit = 'rad/s' if ax == 2 else 'm/s'
            out.append(f'speed curve {key}: efforts >= {ef[bad][0]:.1f} predict {sp[bad][0]:.2f}-{sp[bad][-1]:.2f} '
                       f'{unit}, outside the fitted envelope ({E.AXES[ax]} up to {max(edge, 0):.2f} {unit} seen): '
                       f'extrapolated')
    if out:
        der['notes'] = list(der.get('notes') or []) + out
    return words + out


def check_query(card, log, segments=None):
    """Whether a query log (e.g. a planned run, a validation flight) leaves the card's fitted envelope:
    (fraction of samples outside, {axis: worst excursion}, words). Empty words when inside."""
    from .est import envelope as E
    ev = card.get('envelope') if isinstance(card, dict) else None
    if not ev:
        return 0.0, {}, []
    env = E.Envelope(np.asarray(ev['lo'], float), np.asarray(ev['hi'], float), np.asarray(ev['effort_lo'], float),
                     np.asarray(ev['effort_hi'], float), seconds=float(ev.get('seconds', 0.0)))
    if segments is None:
        segments = [tuple(log['odom'].t[[0, -1]])]
    t = np.concatenate([np.arange(a, b, 0.1) for a, b in segments if b > a])
    nu = E._nu(log, t)
    a = None
    if 'thrusters' in log:
        th = log['thrusters']
        a = np.asarray(th['a'], float)[np.clip(np.searchsorted(th.t, t, side='right') - 1, 0, len(th.t) - 1)]
    frac, worst = E.check(env, nu, a)
    words = []
    if worst:
        words.append(f'{frac:.0%} of the query is outside the fitted envelope: ' + ', '.join(
            f'{k} {v:+.2f}' for k, v in worst.items()) + ' (the model extrapolates there)')
    return frac, worst, words


def save_pem(fp_or_card, path):
    """A PEM card to .npz (names, theta, cov, info) for warm refits (``load_pem``)."""
    import json
    card = getattr(fp_or_card, 'card', fp_or_card)
    np.savez_compressed(path, names=np.array(card.layout.names), theta=np.asarray(card.theta, float),
                        cov=np.asarray(card.cov, float),
                        info=np.array(json.dumps(card.info, default=lambda o: o.tolist() if hasattr(o, 'tolist')
                                                 else str(o))))
    return path


def load_pem(path):
    """A saved PEM card as a warm start for hydroid.est.pem.fit (coordinates matched by name)."""
    import json
    from types import SimpleNamespace
    with np.load(path, allow_pickle=False) as z:
        return SimpleNamespace(layout=SimpleNamespace(names=[str(n) for n in z['names']]), theta=z['theta'],
                               cov=z['cov'], info=json.loads(str(z['info'])))


def spin(vehicle, spec, on_segment=None):
    """The sign check (hydroid check --spin): each thruster alone at +-40 % for 2 s, then whether each pushes and
    reads back the way the description says. Returns (log, [hydroid.est.signs.SignResult])."""
    from .est import signs as SG
    from .plans import plans as PL, runner as R
    log = R.run(vehicle, PL.spin(spec), meta=dict(plan='spin'), axes=spec.axes(), on_segment=on_segment)
    return log, SG.check_signs(log, spec)


def characterize(vehicle, spec, plan='quick', thrusters=False, actuator='auto', minutes=20.0, refit=None,
                 draws=100, seed=0, on_segment=None, say=None):
    """Run ``plan`` on ``vehicle`` and identify it: the whole tool in one call. Returns a Result."""
    log, fit, meta, extra = run(vehicle, spec, plan, thrusters=thrusters, minutes=minutes, refit=refit,
                                on_segment=on_segment, say=say)
    res = identify(log, spec, plan=plan, actuator=fit.actuator if fit is not None else actuator, fit=fit,
                   meta=meta or None, draws=draws, seed=seed)
    res.extra_logs = extra
    return res
