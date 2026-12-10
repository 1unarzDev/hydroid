"""hydroid's command line. ``hydroid --help`` lists the commands (hydroid/commands.py is the registry)."""
from __future__ import annotations

import argparse
import datetime
import os
import sys
from pathlib import Path

import numpy as np

from . import commands as CMD
from . import yamlio as Y


class Fail(Exception):
    pass


# ---------------------------------------------------------------------------------------------- shared
def vehicle(path):
    from .describe import spec as S
    path = os.environ.get('HYDROID_VEHICLE', '') if path in (None, '', 'auto') else path
    if not path:
        raise Fail('no vehicle: pass --vehicle DIR (a URDF + hydroid.yaml) or set HYDROID_VEHICLE')
    try:
        return S.load(path)
    except (OSError, Y.ConfigError, ValueError) as e:
        raise Fail(str(e)) from None


def sim_time():
    """True to follow /clock: HYDROID_SIM_TIME, else a workspace's sim flag (astro's ASTRO_SIM_TIME on a sim robot);
    None leaves the node's default (wall time). A simulator slower than real time then keeps manoeuvres in sim seconds."""
    for name in ('HYDROID_SIM_TIME', 'ASTRO_SIM_TIME'):
        value = os.environ.get(name, '').strip().lower()
        if value:
            return value in ('1', 'true', 'yes')
    return None


def backend(spec, loopback, seed=0, observe=False):
    if loopback:
        from . import loopback as L
        from .io import LoopbackVehicle
        return LoopbackVehicle(L.faulty(spec, seed))
    try:
        from .ros.vehicle import RosVehicle
        return RosVehicle(spec, observe=observe, use_sim_time=sim_time())
    except ImportError:
        raise Fail('ROS 2 is not sourced (rclpy missing): source your ROS setup, or add --loopback to try '
                   'hydroid on a simulated copy of the vehicle') from None
    except ValueError as e:
        raise Fail(str(e)) from None


def outdir(spec):
    root = Path(os.path.expanduser(os.environ.get('HYDROID_DATA', '~/.local/share/hydroid')))
    now = datetime.datetime.now()
    d = root / f'{now:%Y-%m-%d}' / f'{spec.name}-{now:%H%M%S}'
    d.mkdir(parents=True, exist_ok=True)
    return d


def words(card):
    """The corrections in plain words (each with its 90 % interval when the card has one)."""
    c, ci = card['corrections'], card.get('ci90', {})
    out = []

    def rng(key, i, scale=1.0, fmt='{:+.2f}'):
        if key in ci:
            lo, hi = ci[key]['lo'][i] * scale, ci[key]['hi'][i] * scale
            return f' (90 %: {fmt.format(lo)} to {fmt.format(hi)})'
        return ''
    cg = c.get('cg_offset')
    if cg is not None and cg[1] is not None and np.isfinite(cg[1]):
        side = 'starboard' if cg[1] > 0 else 'port'
        out.append(f'push line misses the CG by {abs(cg[1]) * 100:.1f} cm to {side}{rng("cg_offset", 1, 100, "{:+.1f}")} cm')
    bv = c['bias_velocity']
    out.append(f'with no command it creeps {bv[0]:+.3f} m/s surge, {bv[1]:+.3f} m/s sway, '
               f'{np.degrees(bv[2]):+.1f} deg/s yaw (FRD)')
    te = c.get('trim_effort')
    gate = c.get('gate') or {}
    if te is None:
        out.append('trim effort: withheld (no command was modelled)')
    elif (gate.get('trim') or {}).get('kept') is False:
        out.append('trim effort: withheld (see the note below)')
    else:
        out.append(f'trim effort that cancels it: surge {te[0]:+.1%}, sway {te[1]:+.1%}, yaw {te[5]:+.1%}'
                   f'{rng("trim_effort", 5, 100, "{:+.1f}")} % yaw')
    dg = gate.get('decoupling') or {}
    if dg.get('kept'):
        out.append(f'decoupling: lowers cross-axis leakage in {dg["share_better"]:.0%} of the plausible vehicles '
                   f'(median change {dg["change_median"]:+.1%} of full effort)')
    elif dg:
        out.append('decoupling: withheld (see the note below)')
    for name, g in (c.get('thruster_gain_relative') or {}).items():
        if abs(g - 1) > 0.07:
            out.append(f'thruster {name} is {abs(g - 1):.0%} {"stronger" if g > 1 else "weaker"} than the median')
    for k, s in sorted((c.get('speed') or {}).items()):
        out.append(f'{k}: top speed {s["vmax"]:.2f}, reaches 95 % in {s["t95"]:.1f} s')
    for k, t in sorted((c.get('coast_t95') or {}).items()):
        dm = c.get('damping_per_mass') or {}
        i = ('surge', 'sway', 'yaw').index(k)
        out.append(f'{k}: coasts from top speed to 5 % in {t:.1f} s (damping per mass: linear '
                   f'{dm["linear"][i]:.3f} /s, quadratic {dm["quadratic"][i]:.3f} /m)')
    v = c.get('vertical') or {}
    if v and 'net_buoyancy_N' not in v:
        out.append(f'sinks at {v["sink_acceleration"]:+.4f} m/s^2 with no command (in N it needs a force scale: '
                   f'withheld)')
        out.append(f'static trim roll {v["roll0_deg"]:+.1f} deg, pitch {v["pitch0_deg"]:+.1f} deg')
    elif v:
        heavy = v['net_buoyancy_N'] > 0
        out.append(f'net buoyancy {v["net_buoyancy_N"]:+.2f} N ({"sinks" if heavy else "floats up"}): '
                   f'{"add" if heavy else "remove"} ~{abs(v["ballast_g"]):.0f} g of foam' if heavy else
                   f'net buoyancy {v["net_buoyancy_N"]:+.2f} N (floats up): add ~{abs(v["ballast_g"]):.0f} g of ballast')
        out.append(f'static trim roll {v["roll0_deg"]:+.1f} deg, pitch {v["pitch0_deg"]:+.1f} deg')
    out += readiness(card)
    cur = card['fit']['current_world']
    out.append(f'water current {np.hypot(*cur):.3f} m/s (not stored as a correction; it changes daily)')
    out += [f'note: {n}' for n in c.get('notes') or []]
    return out


def readiness(card):
    """The optimized plan's verdict from its held-out validation flights, and its water time, in plain words."""
    v, o = card.get('validation'), card.get('optimized')
    out = []
    if o:
        w = o.get('water') or {}
        out.append(f'water time {w.get("total_s", 0) / 60:.1f} min (standard {w.get("standard_s", 0) / 60:.1f}, '
                   f'adaptive {w.get("adaptive_s", 0) / 60:.1f} in {len(o.get("rounds") or [])} rounds, stopped by '
                   f'{o.get("stop")}; validation {w.get("validation_s", 0) / 60:.1f})')
        if o.get('width_standard'):
            out.append(f'correction uncertainty {o["width"] / o["width_standard"]:.0%} of what standard alone gave')
    if v:
        out.append(f'model {v["verdict"].upper()}: validation flights (never fitted) drift as predicted in '
                   f'{v["checks"] - v["misses"]} of {v["checks"]} checks')
        if v['verdict'] == 'ready':
            out += [f'  outside its interval (1 in 10 allowed): {r}' for r in v.get('outside') or []]
        else:
            out += [f'  why: {r}' for r in v.get('reasons') or []]
    return out


def finish(log, spec, plan, d, actuator='auto', bollard=None, save_log=True, f=None, meta=None, pem='auto',
           live=True):
    """Label the data's quality, identify (hydroid.api.identify: sign check, EE fit unless ``f`` is given, PEM on the
    usable stretches when jax is installed, derive, gate, card), then write the card, the PEM card (pem_card.npz, the
    warm start of the next refit of this vehicle) and the astro result. ``meta``: extra card sections (the optimized
    plan's rounds, water time, validation). ``live``: True for a poolside refit (the rules warm-start), False for an
    offline log fit (hydroid fit: every candidate verified, api.resolve_select)."""
    from . import api
    from .est import signs as SG
    from .export import astro as XA, card as XC
    if save_log:
        log.save(d / 'log.npz')
    prev = last_pem_card(spec, exclude=d)
    if f is None:
        print(f'fitting ({actuator}) ...', flush=True)
    try:
        res = api.identify(log, spec, plan=plan, actuator=actuator, bollard=bollard, fit=f,
                           meta=dict(meta or {}, log_path=str(d / 'log.npz')), pem=pem,
                           theta0=api.load_pem(prev) if prev is not None else None, select='auto', live=live)
    except SG.SignError as e:
        raise Fail('not fitted: a thruster does not push the way the vehicle file says\n  ' +
                   str(e).replace('\n', '\n  ')) from None
    f, der, card = res.fit, res.derived, res.card
    if res.pem is not None:
        api.save_pem(res.pem, d / 'pem_card.npz')
        card['pem']['card_file'] = str(d / 'pem_card.npz')
        if prev is not None:
            card['pem']['warm_from'] = str(prev)
    XC.write(card, d / 'card.yaml')
    for w in quality_words(res):
        print('  ' + w)
    if f.actuator == 'none':                      # nothing command-dependent to apply: no astro result
        print(f'{spec.name}: {plan} fitted without commands ({f.n} coasting samples)')
        for w in words(card):
            print('  ' + w)
        print(f'card:   {d / "card.yaml"}\nresult: none (a command-free fit has no correction to apply)')
        return card
    res_a = XA.result(der, spec, plan=plan)
    rpath = XA.write_result(res_a, os.environ.get('ASTRO_DATA') or str(d))
    print(f'{spec.name}: {plan} fitted on {f.actuator} commands ({f.n} samples)')
    for w in words(card):
        print('  ' + w)
    for n in res_a['notes']:
        if n not in (card['corrections'].get('notes') or []):
            print('  note: ' + n)
    print(f'card:   {d / "card.yaml"}\nresult: {rpath}\nnext:   astro apply {rpath}')
    return card


def quality_words(res):
    """Quality labels, the model used (PEM or EE, and why) and the fitted envelope, in plain words."""
    out = [f'WARNING {w}' for w in res.card.get('warnings') or []]
    if res.labels is not None:
        out += res.labels.words(max_runs=12)
    elif (res.card.get('quality') or {}).get('skipped'):
        out.append('quality: ' + res.card['quality']['skipped'])
    p = res.card.get('pem') or {}
    if p.get('used'):
        state = 'converged' if p.get('ok') else ('FELL BACK to its start (EE card)' if p.get('fallback_to_start')
                                                  else 'not fully converged (still below its EE start)')
        how = 'warm refit' if p.get('warm') else 'cold'
        pool = p.get('pooled_s')
        picked = (f' (the most excited {p["fitted_s"]:.0f} s of {pool:.0f} s pooled)'
                  if pool and pool > p['fitted_s'] + 1 else '')
        out.append(f'model: PEM multi-step fit {state}, {p["seconds"]:.0f} s ({how}), {p["segments"]} usable '
                   f'stretches, {p["fitted_s"]:.0f} s{picked}')
        out += [f'  PEM warning: {w}' for w in p.get('warnings') or []]
        out.append(f'  primary model: {res.card["fit"].get("primary", "ee").upper()} '
                   f'({res.card["fit"].get("primary_why", "")}); the exported corrections come from the EE fit')
    else:
        out.append(f'model: EE fit only (PEM {p.get("reason", "not run")})')
    out += list(getattr(res, 'envelope_words', []) or [])
    return out


def last_pem_card(spec, exclude=None):
    """The newest pem_card.npz written for this vehicle under the data root (a warm start), or None."""
    root = Path(os.path.expanduser(os.environ.get('HYDROID_DATA', '~/.local/share/hydroid')))
    if not root.exists():
        return None
    cands = [p for p in root.glob(f'*/{spec.name}-*/pem_card.npz') if exclude is None or p.parent != Path(exclude)]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


# ---------------------------------------------------------------------------------------------- commands
def cmd_check(a):
    sp = vehicle(a.vehicle)
    from . import actuate
    extra = f', {len(sp.surfaces)} surfaces' if sp.surfaces else ''
    print(f'{sp.name}: {sp.hull}, {sp.mass:.2f} kg, {sp.n} thrusters{extra}, pushes {", ".join(sp.axes())} '
          f'(positions FRD from the CG)')
    for k in actuate.kinds(sp):
        for line in k.describe(sp):
            print('  ' + line)
    for j, touched in sp.coupled():
        print(f'  {sp.thrusters[j].name} pushes {"+".join(touched)} together only: plans give it its own ladder')
    io = sp.io
    for k, why in (('command', 'to drive (hydroid drive/run)'), ('odom', 'always')):
        print(f'  io.{k:<12} {io.get(k, "MISSING")}  ({why})')
    for k, why in (('thrusters', 'per-thruster readback: exact commands, per-thruster gains, CG offset'),
                   ('thrusters_out', 'per-thruster pulses'), ('observed', 'watch the team\'s own driving'),
                   ('depth', 'vertical channel'), ('battery', 'voltage compensation')):
        print(f'  io.{k:<12} {io.get(k, "-")}  (optional: {why})')
    print(f'  io.{"sink":<12} {io.get("sink", "twist")}  (where commands go)')
    for k, why, on in (('steer', 'measured azimuth angles (rad)', sp.steered),
                       ('surfaces', 'measured surface deflections (rad)', sp.surfaces)):
        if on:
            print(f'  io.{k:<12} {io.get(k, "MISSING")}  (needed by the fit: {why})')
    if a.topics:
        veh = backend(sp, False, observe=True)
        veh.sleep(5.0)
        got = veh.sample()
        for k in ('odom', 'thrusters', 'body', 'depth', 'battery', 'imu'):
            print(f'  {k:<10} {"publishing" if k in got else "silent"}')
        veh.close()
    if a.spin:
        return spin(sp, a)
    return 0


def spin(sp, a):
    """hydroid check --spin: each thruster alone, then the sign check (hydroid.est.signs)."""
    from . import api
    from .est import signs as SG
    veh = backend(sp, a.loopback, a.seed)
    if 'thrusters' not in getattr(veh, 'caps', ('body', 'thrusters')):
        raise Fail(f'{sp.source}: --spin drives single thrusters: set io.thrusters_out (or a thrusters sink)')
    if not a.loopback and sys.stdin.isatty():
        if input('--spin moves the vehicle (each thruster alone, 2 s). Clear water around it? [y/N] ').strip() != 'y':
            veh.close() if hasattr(veh, 'close') else None
            return 1
    try:
        _, res = api.spin(veh, sp, on_segment=lambda i, p: print(f'  - {p.label}', flush=True))
    except KeyboardInterrupt:
        print('stopped (the vehicle was sent neutral)')
        return 130
    finally:
        if hasattr(veh, 'close'):
            veh.close()
    for w in SG.words(res):
        print('  ' + w)
    return 2 if any(r.bad for r in res) else 0


def cmd_drive(a):
    from .drive import screen
    from .drive.session import Session
    from .drive.state import DriveState
    from .plans import plans as PL
    sp = vehicle(a.vehicle)
    veh = backend(sp, a.loopback, a.seed)
    st = DriveState(sp.axes(), sp.n, tuple(t.name for t in sp.thrusters),
                    can_thrusters='thrusters' in getattr(veh, 'caps', ('body', 'thrusters')),
                    guided=PL.PLANS[a.plan](sp))
    sess = screen.run(Session(veh, sp, st))
    return _after(sess.log(), sp, 'drive', veh)


def cmd_watch(a):
    from .drive import screen
    from .drive.session import Session
    from .drive.state import DriveState
    if a.loopback:
        raise Fail('watch needs someone driving the real vehicle; to try the screen use: hydroid drive --loopback')
    sp = vehicle(a.vehicle)
    if not (sp.io.get('thrusters') or sp.io.get('observed')):
        raise Fail(f'{sp.source}: watch needs a command tap: io.thrusters (readback) or io.observed (teleop Twist)')
    veh = backend(sp, False, observe=True)
    sess = screen.run(Session(veh, sp, DriveState(sp.axes(), sp.n), observe=True))
    return _after(sess.log(), sp, 'watch', veh)


def _after(log, sp, plan, veh):
    if hasattr(veh, 'close'):
        veh.close()
    if 'odom' not in log or len(log['odom'].t) < 200:
        print('not enough data to fit (under 10 s of odometry); nothing written')
        return 1
    finish(log, sp, plan, outdir(sp))
    return 0


def cmd_run(a):
    from . import api
    from .plans import plans as PL
    sp = vehicle(a.vehicle)
    plan = a.words[-1]
    refit = None
    if plan == 'optimized':
        refit = None if a.refit in (None, 'none') else a.refit
        if refit == 'clid':
            from .est import clid
            try:
                clid.need_jax()
            except ValueError as e:
                raise Fail(str(e)) from None
    veh = backend(sp, a.loopback, a.seed)
    if plan == 'optimized':
        thrusters, prims = bool(a.thrusters) or 'thrusters' in getattr(veh, 'caps', ('body', 'thrusters')), None
        print(f'{sp.name}: optimized (standard, then adaptive manoeuvres for up to {a.minutes:g} min of water, then '
              f'validation flights); Ctrl-C stops the vehicle')
        seg = lambda i, p: print(f'  - {p.label}', flush=True)
    else:
        thrusters = a.thrusters
        prims = PL.PLANS[plan](sp, thrusters=thrusters)
        print(f'{sp.name}: {plan}, {len(prims)} manoeuvres, ~{sum(p.duration for p in prims) / 60:.0f} min plus '
              f'returns; Ctrl-C stops the vehicle')
        seg = lambda i, p: print(f'  [{i + 1}/{max(len(prims), i + 1)}] {p.label}', flush=True)
    try:
        log, f, meta, extra = api.run(veh, sp, plan, thrusters=thrusters, minutes=getattr(a, 'minutes', 20.0),
                                      refit=refit, on_segment=seg, say=print, prims=prims)
    except KeyboardInterrupt:
        print('stopped (the vehicle was sent neutral)')
        return 130
    finally:
        if hasattr(veh, 'close'):
            veh.close()
    d = outdir(sp)
    if 'validation' in extra:
        extra['validation'].save(d / 'validation.npz')
        meta = dict(meta, validation_log=str(d / 'validation.npz'))
    finish(log, sp, plan, d, actuator=f.actuator if f is not None else 'auto', f=f, meta=meta or None)
    return 0


def cmd_fit(a):
    from .log import Log
    sp = vehicle(a.vehicle)
    if a.log.endswith('.npz'):
        log = Log.load(a.log)
    else:                                   # a ROS 2 bag: a .mcap or a rosbag2 directory, read with the io topics
        from . import bag
        try:
            log = bag.to_log(a.log, sp)
        except ValueError as e:
            raise Fail(str(e)) from None
    d = Path(a.log).resolve()
    d = d.parent if d.is_file() else d
    if not os.access(d, os.W_OK) or not a.log.endswith('.npz'):
        d = outdir(sp)
    finish(log, sp, log.meta.get('plan', 'fit'), d, actuator=a.actuator, bollard=a.bollard,
           save_log=not a.log.endswith('.npz'), live=False)
    return 0


def cmd_verify(a):
    from . import verify as V
    from .export import card as XC
    from .log import Log
    from .plans import runner as R
    sp = vehicle(a.vehicle)
    try:
        card = XC.load(a.card)
    except (OSError, Y.ConfigError) as e:
        raise Fail(str(e)) from None
    cdir = Path(a.card).resolve().parent
    veh = backend(sp, a.loopback, a.seed)
    if a.loopback and not a.before:          # the simulated copy gets the correction, as astro apply would
        d = XC.derived_from(card)
        veh.plant.mixer.C, veh.plant.mixer.Cn = d['decoupling'], d['decoupling_negative']
        veh.plant.mixer.trim = np.asarray(d['trim_effort'], float)
    prims = V.plan(sp, level=a.level)
    print(f'{sp.name}: verify ({"before the correction" if a.before else "with the correction"}), '
          f'{len(prims)} manoeuvres; Ctrl-C stops the vehicle')
    try:
        log = R.run(veh, prims, meta=dict(plan='verify'), axes=sp.axes())
    except KeyboardInterrupt:
        print('stopped (the vehicle was sent neutral)')
        return 130
    finally:
        if hasattr(veh, 'close'):
            veh.close()
    m = V.measure(log, card, level=a.level)
    if a.before:
        V.save(m, cdir / 'verify_before.json')
        print(f'before: cross-axis leakage {100 * np.median(m["cross"]):.1f} % ({len(m["cross"])} holds); saved '
              f'{cdir / "verify_before.json"}\nnext: apply the correction, then hydroid verify {a.card}')
        return 0
    if (cdir / 'verify_before.json').exists():
        before, src = V.load(cdir / 'verify_before.json'), 'verify --before'
    elif card.get('log') and Path(card['log']).exists():
        before, src = V.measure(Log.load(card['log']), card, level=a.level), 'the card\'s own log'
    else:
        raise Fail('no "before" measurement: run hydroid verify CARD --before before applying the correction')
    v = V.verdict(before, m)
    v['before_source'] = src
    text = V.report(v, a.level) + f'\n(before measured from {src})\n'
    (cdir / 'verify.md').write_text(text)
    print(text + f'written: {cdir / "verify.md"}')
    return 0 if v['verdict'] != 'revert' else 3


def cmd_card_show(a):
    from .export import card as XC
    c = XC.load(a.card)
    print(f'{c["vehicle"]} ({c["date"]}, {c["plan"]}, fitted on {c["fit"]["actuator"]} commands)')
    for w in words(c):
        print('  ' + w)
    return 0


def cmd_export(a):
    """hydroid export NAME CARD: the exporter from the registry (hydroid/export/registry.py)."""
    from .export import card as XC, registry as XR
    m = XR.get(a.words[-1])
    c = XC.load(a.card)
    sp = vehicle(c['source'])
    opts = {k: getattr(a, k) for k in (p['name'].lstrip('-').replace('-', '_') for p in m.PARAMS) if k != 'card'}
    out = opts.pop('out', None) or str(Path(a.card).resolve().parent)
    try:
        paths = m.write(c, sp, out, card_path=a.card, say=print, **opts)
    except ValueError as e:
        raise Fail(str(e)) from None
    print('\n'.join(str(p) for p in paths))
    nxt = getattr(m, 'NEXT', None)
    if nxt and paths:
        print('next: ' + (nxt(paths) if callable(nxt) else nxt.format(path=paths[0])))
    return 0


# ---------------------------------------------------------------------------------------------- parser
def parser_for(c):
    ap = argparse.ArgumentParser(prog=f'hydroid {c["name"]}', description=c['summary'])
    for p in c.get('params', []):
        n = p['name']
        if p.get('type') == 'bool':
            ap.add_argument(n, action='store_true', help=p['description'])
            continue
        kind = {'int': int, 'float': float}.get(p.get('type'), str)
        if n.startswith('-'):
            ap.add_argument(n, type=kind, default=p.get('default'), choices=p.get('choices'), help=p['description'])
        else:
            ap.add_argument(n, type=kind, help=p['description'])
    return ap


def _stop_on_hangup():
    """A closed terminal or ssh link (SIGHUP) or a kill (SIGTERM) must stop the vehicle like Ctrl-C does: turn them
    into KeyboardInterrupt so every neutral-on-exit path (drive's finally, the runner, the sinks' close) runs."""
    import signal

    def stop(signum, frame):
        raise KeyboardInterrupt(f'signal {signum}')
    for sig in (signal.SIGHUP, signal.SIGTERM):
        try:
            signal.signal(sig, stop)
        except (ValueError, OSError):          # not the main thread (e.g. embedded): leave the default
            pass


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ('-h', '--help'):
        print('hydroid: characterize a boat or sub and fix its drift\n')
        for c in CMD.COMMANDS:
            print(f'  hydroid {c["name"]:<16} {c["summary"]}')
        print('\n  hydroid help --write | --check    regenerate / verify help.yaml')
        return 0
    if argv[0] == 'help':
        target = Path(__file__).resolve().parents[1] / 'help.yaml'
        text = CMD.help_yaml()
        if '--write' in argv:
            target.write_text(text)
            print(f'wrote {target}')
            return 0
        if '--check' in argv:
            ok = target.exists() and target.read_text() == text
            print('help.yaml is current' if ok else 'help.yaml is stale: run hydroid help --write')
            return 0 if ok else 1
        return main([])
    c, rest = CMD.find(argv)
    if c is None:
        print(f'hydroid: unknown command {" ".join(argv[:2])!r}; hydroid --help lists them', file=sys.stderr)
        return 2
    a = parser_for(c).parse_args(rest)
    a.words = c.get('words') or c['name'].split()
    mod, fn = c['handler'].split(':')
    import importlib
    _stop_on_hangup()
    try:
        return getattr(importlib.import_module(mod), fn)(a) or 0
    except KeyboardInterrupt:
        print('stopped (the vehicle was sent neutral)', file=sys.stderr)
        return 130
    except RuntimeError as e:                 # e.g. the runner refusing to move without odometry
        print(f'hydroid {c["name"]}: {e}', file=sys.stderr)
        return 1
    except Fail as e:
        print(f'hydroid {c["name"]}: {e}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
