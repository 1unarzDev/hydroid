"""The one registry of hydroid's commands. argparse, ``hydroid --help``, and help.yaml (astro's help browser and
``astro hydroid ...``) are generated from it; ``hydroid help --check`` fails when help.yaml has drifted and
``hydroid help --write`` regenerates it. The ``export NAME`` commands come from the exporter registry."""
from __future__ import annotations

from .export import registry as XR

VEHICLE = dict(name='--vehicle', type='path', default='auto', required=False,
               description='The vehicle folder (URDF + hydroid.yaml); auto uses $HYDROID_VEHICLE, e.g. ~/boats/my_boat.',
               details='Defaults to $HYDROID_VEHICLE (set by the astro profile).')
LOOPBACK = dict(name='--loopback', type='bool', default=False, required=False,
                description='Run against a simulated copy of the vehicle instead of the real one, to try things out.')
SEED = dict(name='--seed', type='int', default=0, required=False,
            description='Loopback only: which random faults the simulated vehicle gets, e.g. 3.')

COMMANDS = [
    dict(name='check', handler='hydroid.cli:cmd_check', level='core',
         summary='Check a vehicle description: thrusters found, which axes it can push, and the topics it needs.',
         notes='Run this first on a new vehicle. Nothing moves unless --spin is given.',
         details='Loads URDF + hydroid.yaml strictly (unknown keys refused with file:line). With ROS sourced it also '
                 'waits a few seconds for each io topic and says which quantities a missing optional topic costs.',
         params=[VEHICLE, LOOPBACK, SEED,
                 dict(name='--topics', type='bool', default=False, required=False,
                      description='Also wait for each configured topic to publish (needs ROS sourced).'),
                 dict(name='--spin', type='bool', default=False, required=False,
                      description='Moves the vehicle: each thruster alone at +-40 % for 2 s, then says whether each '
                                  'pushes (and reads back) the way the vehicle file says, with the line to change.')],
         examples=['hydroid check --vehicle descriptions/omni_boat', 'hydroid check --spin --loopback']),
    dict(name='drive', handler='hydroid.cli:cmd_drive', level='core', interactive=True,
         summary='Drive the vehicle by hand with live speed, coverage and what to do next; quit to fit and export.',
         notes='Keys step each axis (w/s surge, a/d sway, q/e yaw, r/f heave); space stops. g runs the next guided '
               'manoeuvre by itself.',
         details='Publishes body effort on io.command (Twist, FLU) at 20 Hz; per-thruster mode needs '
                 'io.thrusters_out. Records everything; on quit fits a card and writes an astro result.',
         params=[VEHICLE, LOOPBACK, SEED, dict(name='--plan', type='str', default='quick', required=False,
                                               choices=['quick', 'standard'],
                                               description='The guided manoeuvres g steps through, e.g. quick.')],
         examples=['hydroid drive', 'hydroid drive --loopback --vehicle descriptions/diff_boat']),
    dict(name='run quick', handler='hydroid.cli:cmd_run', level='core', words=['run', 'quick'],
         summary='Characterize automatically with the short ladder: still, then steps at three levels per axis.',
         notes='Needs clear water the size of arena in hydroid.yaml. Any key or Ctrl-C stops the vehicle.',
         details='Bounded primitives with pessimistic footprints, a gentle return to the start between them. '
                 'Writes log.npz, card.yaml and an astro result under $HYDROID_DATA (~/.local/share/hydroid).',
         params=[VEHICLE, LOOPBACK, SEED, dict(name='--thrusters', type='bool', default=False, required=False,
                                               description='Also pulse each thruster alone (needs io.thrusters_out).')],
         examples=['hydroid run quick', 'hydroid run quick --loopback --vehicle descriptions/pvc_sub']),
    dict(name='run standard', handler='hydroid.cli:cmd_run', level='core', words=['run', 'standard'],
         summary='Characterize automatically, thoroughly: the ladder up to full effort, fast doublets and thruster pulses.',
         notes='About twice as long as quick; finds weak or reversed thrusters when a per-thruster output exists.',
         params=[VEHICLE, LOOPBACK, SEED, dict(name='--thrusters', type='bool', default=False, required=False,
                                               description='Also pulse each thruster alone (needs io.thrusters_out).')],
         examples=['hydroid run standard --thrusters']),
    dict(name='run optimized', handler='hydroid.cli:cmd_run', level='core', words=['run', 'optimized'],
         summary='Characterize until the corrections are pinned: standard, the most informative manoeuvres, a check.',
         notes='Standard first; then rounds of the manoeuvres that shrink the corrections\' uncertainty most per '
               'second, until it stops shrinking or --minutes of water is used; then fresh straight runs the fit never '
               'saw. The card says ready or not ready, and why.',
         details='Candidates: every axis and actuator kind at several levels and holds that fit the arena, scored by '
                 'the linearised posterior of the decoupling gains, trim, CG offset and net buoyancy (scale-free). '
                 'Stops when that width shrinks under 10 % over two rounds. Ready when the validation flights drift '
                 'inside the predicted 90 % intervals. Writes log.npz, validation.npz, card.yaml and an astro result.',
         params=[VEHICLE, LOOPBACK, SEED,
                 dict(name='--minutes', type='float', default=20.0, required=False,
                      description='Water time for the adaptive manoeuvres (standard and validation come on top), '
                                  'e.g. 20.'),
                 dict(name='--refit', type='str', default='none', required=False, choices=['none', 'clid'],
                      description='clid: also refit on extra validation flights (needs jax; helped only step '
                                  'tasks in the study).'),
                 dict(name='--thrusters', type='bool', default=False, required=False,
                      description='Pulse each thruster alone (automatic when the vehicle takes per-thruster '
                                  'commands).')],
         examples=['hydroid run optimized', 'hydroid run optimized --loopback --vehicle descriptions/pvc_sub '
                                            '--minutes 10']),
    dict(name='watch', handler='hydroid.cli:cmd_watch', level='core', interactive=True,
         summary='Characterize while someone drives with their own controller; hydroid only listens and prompts.',
         notes='Needs a command tap: the per-thruster readback (best) or the team\'s teleop topic (io.observed).',
         details='Never publishes. Ground truth command from io.thrusters (readback after the mixer) or io.observed '
                 '(Twist). Shows coverage and prompts; on quit fits a card.',
         params=[VEHICLE, LOOPBACK, SEED, dict(name='--seconds', type='float', default=0.0, required=False,
                                               description='Stop by itself after this long (0 = until Esc), e.g. 600.')],
         examples=['hydroid watch']),
    dict(name='fit', handler='hydroid.cli:cmd_fit', level='core',
         summary='Fit a card from a recording, a hydroid log or a ROS 2 bag, without the vehicle.',
         details='A bag (.mcap or a rosbag2 directory, uncompressed) is read with the io topics of the vehicle '
                 'file: io.odom is required; io.thrusters, io.observed, io.command, io.depth, io.battery if recorded.',
         params=[dict(name='log', type='path', description='A log.npz from drive/run/watch, or a bag, e.g. '
                                                           '~/astro_dock/bags/boat_20261203_101500.'),
                 VEHICLE, dict(name='--actuator', type='str', default='auto', required=False,
                               choices=['auto', 'thrusters', 'body', 'none'],
                               description='Which command to fit on; auto prefers the per-thruster readback; none '
                                           'fits coasts only and withholds every command-dependent number.'),
                 dict(name='--bollard', type='float', default=0.0, required=False,
                      description='Measured total forward thrust at full surge (N), if you have it, e.g. 160.')],
         examples=['hydroid fit run/log.npz']),
    dict(name='verify', handler='hydroid.cli:cmd_verify', level='core',
         summary='Check on the water that an applied correction helps: the same short test before and after.',
         notes='Run with --before first, apply the correction (e.g. astro apply), then run again. Exit code 3 means '
               'revert.',
         details='A still, then each axis as +-60 % doublets, as long as the arena allows; the off-axis force each '
                 'hold needed (inverse dynamics with the card\'s model, relative to the still drift so current does '
                 'not count) is the cross-axis leakage, worst axis and sign. Writes verify.md beside the card: keep, '
                 'revert or inconclusive.',
         params=[dict(name='card', type='path', description='The card whose correction was applied, e.g. card.yaml.'),
                 VEHICLE, LOOPBACK, SEED,
                 dict(name='--before', type='bool', default=False, required=False,
                      description='Measure the vehicle before applying the correction (saved beside the card).'),
                 dict(name='--level', type='float', default=0.6, required=False,
                      description='Effort of the test holds, e.g. 0.6.')],
         examples=['hydroid verify card.yaml --before', 'hydroid verify card.yaml']),
    dict(name='card show', handler='hydroid.cli:cmd_card_show', level='core', words=['card', 'show'],
         summary='Show a card: the corrections in plain words, each with its 90 % interval.',
         params=[dict(name='card', type='path', description='The card a drive, run, watch or fit wrote, e.g. '
                                                            '~/.local/share/hydroid/2026-12-03/my_boat-101500/card.yaml.')],
         examples=['hydroid card show card.yaml']),
] + XR.commands()                 # export NAME: one per exporter (hydroid/export/registry.py)


def find(argv):
    """The command whose words are the longest prefix of argv; returns (command, rest)."""
    best = None
    for c in COMMANDS:
        words = c.get('words') or c['name'].split()
        if argv[:len(words)] == words and (best is None or len(words) > len(best[1])):
            best = (c, words)
    if best is None:
        return None, argv
    return best[0], argv[len(best[1]):]


def help_yaml():
    from . import yamlio as Y
    out = dict(package='hydroid',
               summary='Characterize a boat or sub and fix its drift: drive or watch, fit with uncertainty, export.',
               commands=[])
    for c in COMMANDS:
        e = dict(name=f'hydroid {c["name"]}', run=f'ros2 run hydroid hydroid {c["name"]}', summary=c['summary'])
        for k in ('level', 'interactive', 'notes', 'details'):
            if c.get(k) not in (None, 'core'):
                e[k] = c[k]
        ps = []
        for p in c.get('params', []):
            q = {k: p[k] for k in ('name', 'type', 'default', 'choices', 'description', 'required') if k in p}
            ps.append(q)
        if ps:
            e['params'] = ps
        e['examples'] = c.get('examples', [])
        out['commands'].append(e)
    head = ("# Commands this package provides, for astro's help browser and verbs (astro hydroid ...); generated from\n"
            "# hydroid/commands.py by `hydroid help --write` (do not edit by hand; `hydroid help --check` in the tests).\n")
    return head + Y.dump(out)
