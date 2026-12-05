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
    log = R.run(vehicle, prims, meta=dict(plan=plan), axes=spec.axes(), on_segment=on_segment, unsaturate=True)
    return log, None, {}, {}


def identify(log, spec, plan='fit', actuator='auto', bollard=None, fit=None, meta=None, draws=100, seed=0):
    """Check the thruster signs (hydroid.est.signs; raises SignError), fit (unless ``fit`` is given), derive the
    corrections with intervals, gate them, build the card. ``meta``: extra card sections (``log_path`` is the log's
    file, recorded in the card)."""
    from .est import dataset as D, fit as F, signs as SG
    from .export import card as XC, derive as X
    signs = SG.require(log, spec)                  # a reversed thruster cannot be fitted honestly: stop first
    ds = D.build(log)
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
    card = XC.build(fit, der, plan=plan, log_path=log_path, meta=meta or None)
    return Result(card, log, fit, der, meta)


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
