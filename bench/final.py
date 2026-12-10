"""Final runs for the paper: every paper benchmark on held-out data at one git commit, as one command.

    # dry run (dev seeds/configs, working tree as it is, small sizes):
    .venv/bin/python -m bench.final run --set dev --quick --commit WORKTREE --remote box2=8
    # the final run (after the method tag; fresh seeds/configs; real data local):
    .venv/bin/python -m bench.final run --set final --commit paper-method-v1 --remote box2=32,box3=32 \\
        --results results/final
    .venv/bin/python -m bench.final plan --set final [--timing <dry run dir>/timing.json] [--remote ...]
    .venv/bin/python -m bench.final status  --run-dir <dir>      # progress of every shard (pulls remote results)
    .venv/bin/python -m bench.final finish  --run-dir <dir>      # pull + bootstrap tables + make_figs check
    .venv/bin/python -m bench.final kill    --run-dir <dir>      # stop this run's shards (process groups only)

What it does
  1. Source: ``git archive <commit>`` into <run>/src (or, for --commit WORKTREE, a copy of the tracked + untracked
     files, recorded as dirty with a diff hash). Every job runs from that snapshot, locally and on the rented boxes
     (synced to /workspace/hydroid-final/<label>/src, never to the shared /workspace/hydroid that other workers
     re-sync), so later edits of the working tree cannot leak into a run.
  2. Jobs: one per seed / config shard / split (``build_jobs``), each a ``python -m ...`` command with its own log
     and status file; owner data (November bags, boat and Epsilon corpora) are ``local`` jobs only; world and public
     data may go to a rented box. Shards (one per host) run their jobs with at most N processes and a memory budget;
     a finished job (status rc 0) is skipped on a rerun, so a run can be resumed.
  3. Tables: bench/stats.py bootstrap intervals (95 %, percentile) — world: resample seeds / configs; real data:
     two-stage cluster bootstrap over recordings (bag / session) and their windows / trials (never anchors) — and
     paired win counts with an interval on the median paired difference. CSVs in --results (make_figs schemas plus
     *_ci.csv), manifest.json, SUMMARY.md.
  4. Figure check: a copy of paper/make_figs.py run on the outputs through the PAPER_* redirects (into
     <run>/figcheck, the paper's own figures are not touched).

Seeds and configs (SETS): ``dev`` = development seeds already looked at (dry runs); ``final`` = never looked at:
  detection 100-119 (0-39 used), generality configs 5000-5059 (1000-2059 used), pem_world 300-319 (train seed s uses
  test session s + 100; dev seeds 1-25 already use 101-125), m1 100-109, time-to-ready 100-109. ``--set final`` is
  refused for the working tree or before the tag ``paper-method-v1`` exists (``--force`` overrides).

G1/G2 rows (off by default, one switch each): ``--opts '{"prior": "learned"}'`` adds the generality configs and
pem_world seeds re-run with the learned prior (vs the snapshot's default prior; if the learned prior has become the
default, vs the hand-coded one), ``--opts '{"select": "verify"}'`` adds api.identify select=verify vs select=rules on
the same sessions. Tables g1_prior*.csv / g2_select*.csv (paired per config / seed).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS_BASE = Path('~/.cache/hydroid-runs/2026-12/final').expanduser()
SCRATCH = Path('~/.cache/hydroid-scratch').expanduser()
LOCAL_PY = str(Path('.venv/bin/python'))
REMOTE_PY = '/workspace/hydroid/.venv/bin/python'
REMOTE_BASE = '/workspace/hydroid-final'
REMOTE_DATA = '/root/.cache/hydroid-data'      # $HYDROID_DATASETS default on the boxes (loaders' public-data root)
OSL_DATA = Path('~/.cache/hydroid-data/osl/repo/dataset').expanduser()
D1_DATA = Path('~/.cache/hydroid-data/d1_dfki_genoa/raw/extracted/rov_tether_dataset_v1.2').expanduser()
BAG_REMOTE = f'{REMOTE_BASE}/bagdata'          # staged November bags on a box (removed by `finish` / `cleanup`)
REMOTE_SCRIPTS = {'box2': SCRATCH / 'remote2.sh', 'box3': SCRATCH / 'remote3.sh'}
D2_REPO = Path('~/.cache/hydroid-data/d2_marinarium/raw/repo').expanduser()
METHOD_TAG = 'paper-method-v1'
BUDGET_H = 4.0
N_BOOT = 10000          # bootstrap resamples (BENCHMARKS §Final evaluation: 95 %, 10k, paired)

# ============================================================================================ seed / config sets
# slots decided outside this file before the tag; a final run refuses while a slot is None
FINAL_G1_BUDGET = 120.0     # G1 fit-budget arm (coordinator 12-07): learned (no-mass form) vs default prior, both
                            # fitted on the first 120 s of the fit session, plus the full-budget pair
FINAL_TTR_SHIPPED = 'standard'    # 'adaptive' | 'standard': the shipped TTR default (07:15Z); a label, both arms run
FINAL_TTR_ENV = dict(TTR_ROTATE='0', TTR_FLY_TASK='1', TTR_AGREE_SCALE='one', TTR_SELECT_PRIOR='1',
                     TTR_CURRENT_GAINS='1')         # bench/time_to_ready switches, pinned in every final TTR job
FINAL_OPTS = dict(          # headline truth = strong (first tier); indep and fossen are context
    gen_tiers=['strong', 'indep', 'fossen'], select='verify', select_tiers=['strong'], verify_all_tiers=[],
    prior='learned', prior_tiers=['strong'], prior_budget=FINAL_G1_BUDGET, prior_cells=['primary'], prior_pw=False,
    h5=True, bands_tiers=['strong'],
    repro=dict(gen=5, pw=2), bags_where='@remote2.sh', ttr_backend='ee', labgen_named=True)
FINAL_SLOTS = {'prior_budget (G1 budget arm)': lambda: FINAL_G1_BUDGET,
               'ttr shipped default': lambda: FINAL_TTR_SHIPPED}
FINAL_CLI_OK = ('remote', 'local_procs', 'local_mem', 'detach', 'commit', 'label', 'results', 'poll', 'batch',
                'remote_slow', 'local_load', 'timing', 'local_world', 'set', 'plan_only', 'cmd')

SETS = {
    'dev': dict(
        detection=dict(seeds=(0, 10), healthy=5, sensor_seeds=3),        # lead: dev seeds 0-9 (used up, now dev)
        generality=dict(configs=list(range(0, 12)), gen_version=2, timeout=4200),
        pem_world=dict(seeds=[1, 2, 3]),
        m1=dict(seeds=[0, 1], scenarios=['cat_dock', 'rov_fig8_fast', 'auv_depth_steps']),
        ttr=dict(seeds=[0, 1], scenarios=None),
        quality=dict(labels=list(range(0, 10)), fit=[0, 1, 2], test=[50, 51, 52]),      # bench/quality.py dev seeds
        osl=dict(heldout=False),        # dev: train runs only (pseudo split), never the 14 held-out runs
        d1=dict(synthetic=True),        # dev: a synthetic D1-schema set, never the real D1 (external validation)
        d2=dict(folds=5),
        # H1 on lab/gen vehicles (dev = lab/gen 0-999): opt-in on dev (--opts '{"labgen": true}') until the bridge's
        # bench.generality source switch is in the snapshot
        # lab/gen configuration ids (bench/generality LABGEN_ID0 + slot x 10M + seed: rov 0, torpedo 1, mono 2, multi
        # 3 of the dev block) so they never collide with the world configs 0-11 (job names, cfg_<id>.json)
        labgen=dict(core=[1_010_000_000, 1_020_000_001, 1_030_000_002, 1_040_000_003], unseen=[], named=False,
                    source='world'),
    ),
    # BENCHMARKS.md §Final evaluation, declared fresh blocks (data loop D0, 12-07); FRESH below is the guard. The
    # final run is fixed by the tag: everything below (arms, tiers, scenarios, sizes, batches) is frozen here and
    # `run --set final` refuses --opts / --only / --skip / --quick / --force (only hosts, processes, memory, detach).
    'final': dict(
        opts=FINAL_OPTS,
        # batch 'main' first; 'ttr' is a second batch, submitted only if the D1 headroom condition holds
        batches=dict(main=['generality', 'pem_world', 'd1', 'd2', 'detection', 'quality', 'osl', 'bags', 'bands'],
                     ttr=['ttr']),
        detection=dict(seeds=(8_000_000, 8_000_400), healthy=200, sensor_seeds=60),   # dev ratios: half healthy, 15 %
        # world/generate generality: no fresh block (seeds >= 41,000 spent by G2 selection); H1 = lab/gen below
        generality=dict(configs=[], gen_version=2, timeout=4200),
        # H1: GEN.labgen_final_seeds(family, 32) per family (primary cell: the first 32 thruster-steered designs;
        # fin-steered designs met on the way: a separate 'fins' cell), plus every named vehicle
        labgen=dict(select='labgen_final_seeds', n=32, named=True),
        pem_world=dict(seeds=list(range(8_300_000, 8_300_020))),      # test session = seed + 100 (bench.pem_world)
        m1=None,                                                      # no declared fresh block: not in the final set
        # arms fixed in advance: the shipped default (FINAL_TTR_SHIPPED, a label) and the other of adaptive/standard,
        # manual (ASSUMED operator model, labelled) and 'reference' (team gains, trivial; oracle as context)
        # frozen at 20 seeds (coordinator 12-07): first 20 of the declared 8,100,000-039 block; 020-039 stay unused
        ttr=dict(seeds=list(range(8_100_000, 8_100_020)), scenarios=None,
                 methods=['adaptive', 'standard', 'manual', 'reference'], env=FINAL_TTR_ENV, shipped=FINAL_TTR_SHIPPED),
        # labels + hdrift 8,200,000-019; the fit job's training sessions are the first 10 of the labels block (training
        # data only, no test unit); clean test sessions 8,200,100-119
        quality=dict(labels=list(range(8_200_000, 8_200_020)), fit=list(range(8_200_000, 8_200_010)),
                     test=list(range(8_200_100, 8_200_120))),
        osl=dict(heldout=True),         # development/calibration data (>= 6 variants scored): never called held-out
        d1=dict(synthetic=False),       # DFKI D1, 14 runs, 2-fold cross-fitting by run, scored once at the tag
        d2=dict(folds=5),               # D2: 5 chronological folds (forward chaining, final_jobs.d2_fold_span)
    ),
}
# declared fresh blocks of the final set (inclusive); build_jobs and every job entry (bench/final_jobs.guard) raise
# for any final job seed outside its block
FRESH = {
    'detection': ((8_000_000, 8_000_399),),
    'ttr': ((8_100_000, 8_100_039),),
    'quality_labels': ((8_200_000, 8_200_019),),
    'quality_test': ((8_200_100, 8_200_119),),
    'pem_world': ((8_300_000, 8_300_019),),
    'pem_world_test': ((8_300_100, 8_300_119),),       # bench.pem_world: the test session is seed + 100
    'labgen': ((6_000_000, 6_000_999), (7_000_000, 7_000_999)),
}
PW_TEST_OFFSET = 100
QUICK = dict(       # --quick: fewer units, same per-unit settings for world jobs (so timings scale); real data
    detection=dict(),                                                     # lightened per job
    generality=dict(configs=2),
    pem_world=dict(seeds=1),
    m1=dict(seeds=1, plan={'cat_dock': None, 'rov_fig8_fast': ['team', 'ee_quick'],
                           'auv_depth_steps': ['team', 'ee_quick']}),
    ttr=dict(seeds=1, scenarios=['cat_dock'], methods=['reference', 'adaptive', 'fixed_len', 'quick']),
    quality=dict(labels=2, fit=1, test=1),
)
M1_GROUPS = {'A': ['oracle', 'team', 'nominal', 'karras', 'field'], 'B': ['ee_quick', 'ee_standard', 'pem']}
TTR_METHODS = ['reference', 'adaptive', 'fixed_len', 'quick', 'standard', 'manual']
BOAT_BAGS = Path(os.environ.get('HYDROID_BOAT_BAGS', '~/boatdata')).expanduser()
BAG_DAYS = ('2026-11-24', '2026-11-25', '2026-11-27', '2026-11-28')     # days the splits use (copied to a box)
BAG_SPLITS = {   # name: boat_bags_heldout args (bb_28 / bb_27 as in results/bb_2*_heldout; bb_x28 the cross-day split)
    'bb_28': ['--fit-days', '--test-days', '2026-11-28', '--move', '155553', '160646'],
    'bb_27': ['--fit-days', '2026-11-24', '2026-11-25', '--test-days', '2026-11-27'],
    'bb_x28': ['--fit-days', '2026-11-24', '2026-11-25', '2026-11-27', '--test-days', '2026-11-28'],
}
D2_SETS = ['2025_11_06_manual', '2025_11_06_stabilized']
BENCHES = ('detection', 'generality', 'pem_world', 'm1', 'ttr', 'quality', 'bags', 'owner_boat', 'epsilon', 'd2', 'osl',
           'd1', 'bands')
# rough single-process seconds per job kind (historical: BENCHMARKS / results); replaced by --timing measurements
EST = {'detection/seed': 600, 'generality/config': 700, 'pem_world/seed': 600, 'generality_prior/config': 700,
       'generality_select/arm': 285, 'generality_budget/config': 200, 'generality_bands/config': 300, 'pem_world_bands/seed': 300, 'pem_world_prior/seed': 600, 'pem_world_select/arm': 240, 'm1/cat_dock/A': 700,
       'm1/cat_dock/B': 600, 'm1/rov_fig8_fast/A': 900, 'm1/rov_fig8_fast/B': 2000, 'm1/auv_depth_steps/A': 700,
       'm1/auv_depth_steps/B': 1400, 'ttr/job': 1500, 'bags/split': 1500, 'owner_boat/ee': 1800, 'owner_boat/pem': 3600,
       'epsilon/all': 3600, 'd2/2025_11_06_manual': 900, 'd2/2025_11_06_stabilized': 4200, 'd2/2025_10_30': 1500,
       'bands/all': 1800, 'bands/owner_boat': 1800, 'bands/epsilon': 2400,
       'quality/labels': 900, 'quality/hdrift': 600, 'quality/fit': 3600, 'osl/all': 5400, 'd1/fold': 5400}


# ============================================================================================ jobs
@dataclass
class Job:
    name: str
    kind: str                      # timing key, e.g. 'generality/config'
    argv: list                     # after `python -m`; '{run}' / '{src}' resolved by the shard
    where: str = 'any'             # 'local' (owner data) or 'any'
    procs: int = 1
    units: float = 1.0             # est = EST[kind] * units / procs
    mem_gb: float = 1.5
    after: list = field(default_factory=list)
    timeout: float = 6 * 3600
    env: dict = field(default_factory=dict)
    needs: list = field(default_factory=list)      # data a remote host must have: 'd2', 'boat_bags'
    group: str = ''                # jobs of one group run on one host (shared caches)
    priority: float = 6.0          # shards start lower values first (headline rows land first if the window is cut)
    info: dict = field(default_factory=dict)        # copied into every status row (e.g. D1 planned start counts)

    def est(self, timing=None):
        t = (timing or {}).get(self.kind, EST.get(self.kind, 1200))
        return float(t) * self.units / max(1, self.procs)


def ttr_named(src):
    """bench.time_to_ready.NAMED of the source tree (subprocess: the module imports the world)."""
    r = subprocess.run([LOCAL_PY, '-c', 'import json; from bench import time_to_ready as T; print(json.dumps(T.NAMED))'],
                       cwd=src, capture_output=True, text=True, timeout=600,
                       env=dict(os.environ, TMPDIR=str(SCRATCH / 'tmp')))
    try:
        return json.loads(r.stdout.strip().split('\n')[-1])
    except (ValueError, IndexError):
        print(f'time_to_ready scenarios unavailable ({r.stderr.strip()[-300:]}); ttr jobs skipped', flush=True)
        return []


def _take(xs, n):
    return list(xs)[:n] if n else list(xs)


def g_arms(opts):
    """G1/G2 comparison rows (off unless asked): ``opts['prior']`` 'learned'|'default' adds the generality and pem_world
    re-runs with that prior (vs the snapshot's default; when it already is the default, vs the other one);
    ``opts['select']`` 'verify'|'learned' adds api.identify select=<mode> vs select='rules' on the same sessions."""
    arms = {k: opts.get(k) for k in ('prior', 'select') if opts.get(k)}
    if arms.get('prior') not in (None, 'learned', 'default'):
        raise SystemExit(f"--opts prior must be 'learned' or 'default', not {arms['prior']!r}")
    if arms.get('select'):
        modes = [arms['select']] if isinstance(arms['select'], str) else list(arms['select'])
        modes = list(dict.fromkeys(m for x in modes for m in str(x).split(',') if m))
        bad = [m for m in modes if m not in SELECT_COST]
        if bad or not modes:
            raise SystemExit(f"--opts select: modes from {sorted(SELECT_COST)} (a string or a list), not {bad}")
        arms['select'] = ','.join(modes)
    return arms


# G2 arms' cost in rules-equivalents per unit (rules = 1 incl. the session simulation; product notes 12-07: 'verify'
# the poolside 7-candidate set ~1.6x the rules' wall, 'verify_all' the 14-candidate offline set ~5x; 'learned' the
# proposal's top-k ~2x): a select job's ``units`` = units x (1 + sum), timed per rules-equivalent ('.../arm').
SELECT_COST = {'verify': 1.6, 'verify_all': 5.0, 'learned': 2.0}


def select_units(n, modes):
    """Rules-equivalents of a select job: rules + each mode; the widest mode refits every candidate (refit='all',
    for the fixed / oracle rows): x WIDE_REFIT."""
    ms = [m for m in modes.split(',') if m]
    wide = 'verify_all' if 'verify_all' in ms else (ms[-1] if ms else None)
    return n * (1.0 + sum(SELECT_COST[m] * (WIDE_REFIT if m == wide else 1.0) for m in ms))


WIDE_REFIT = 1.3


# generality truth tiers (bench.generality --truth / --strong): strong leads the tables; every tier runs the base
# shards, and the G1/G2 arms (``opts['prior_tiers']`` / ``['select_tiers']``, default all)
GEN_TIERS = ('strong', 'indep', 'fossen')
# two-host repeat (repro.csv): the rules arm on the first 5 generality configs and 2 pem_world seeds per host;
# ``--opts '{"repro": false}'`` turns it off (one host), or {"hosts": [...], "gen": n, "pw": n}
REPRO_DEFAULT = dict(gen=5, pw=2)     # hosts: the run's first two remote hosts (--remote names), never a fallback


def build_jobs(set_name, quick, benches, opts):
    """Jobs of one run. ``opts['sizes']`` cuts unit lists ({'m1': 6, 'ttr': 6, 'generality': 36, 'detection': 12,
    'pem_world': 10}: the first n seeds/configs), ``opts['ttr_scenarios']`` limits time-to-ready scenarios."""
    import copy
    S, Q = copy.deepcopy(SETS[set_name]), (QUICK if quick else {})
    opts = {**S.get('opts', {}), **opts}          # the set's frozen options (final: FINAL_OPTS) under any overrides
    G_ARMS = g_arms(opts)
    if not opts.get('old_corpus'):   # the older field corpus (owner boat 10101-10104, Epsilon): off unless approved
        benches = [b for b in benches if b not in OLD_CORPUS]
    cut = opts.get('sizes', {})
    if 'detection' in cut:
        a, b = S['detection']['seeds']
        S['detection']['seeds'] = (a, min(b, a + int(cut['detection'])))
        S['detection']['healthy'] = min(S['detection']['healthy'], int(cut['detection']))
    if 'generality' in cut:
        S['generality']['configs'] = S['generality']['configs'][:int(cut['generality'])]
    for k in ('pem_world', 'm1', 'ttr'):
        if k in cut and S.get(k):
            S[k]['seeds'] = S[k]['seeds'][:int(cut[k])]
    skipped = [b for b in benches if b in S and S[b] is None]     # no declared fresh block in this set
    if skipped:
        print(f'{set_name}: {skipped} skipped (no declared fresh block)', flush=True)
        benches = [b for b in benches if b not in skipped]
    J = []
    if 'detection' in benches:
        d = S['detection']
        s0, s1 = d['seeds']
        h_end = s0 + d['healthy']
        k = int(opts.get('det_procs', 4))
        step = int(opts.get('det_shard', 2))
        for a in range(s0, s1, step):
            b = min(a + step, s1)
            nh = max(0, min(b, h_end) - a)            # healthy runs on the first `healthy` seeds of the whole set
            argv = ['bench.final', 'x', 'detection', '--run-dir', '{run}', '--seeds', f'{a}:{b}', '--healthy', str(nh),
                    '--jobs', str(k), '--stem', f'{{run}}/out/detection/det_{a}_{b}']
            ns = max(0, min(b, s0 + d['sensor_seeds']) - a)   # sensor cases on the first `sensor_seeds` seeds
            if ns:
                argv += ['--sensors', '--sensor-seeds', str(ns)]
            J.append(Job(f'det_{a}_{b}', 'detection/seed', argv, procs=k, units=b - a, mem_gb=0.8 * k))
    if 'generality' in benches:
        g = S['generality']
        step = int(opts.get('gen_shard', 6))
        tiers = list(opts.get('gen_tiers', GEN_TIERS))
        arm_tiers = {key: list(opts.get(f'{key}_tiers', tiers)) for key in ('prior', 'select')}
        for src, cfgs, cell in gen_sources(S, Q, opts, cut):
            arm_n = {key: opts.get(f'{key}_configs') for key in ('prior', 'select')}   # first n configs (plan B)
            sa = [] if src == 'world' else ['--source', src]
            for tier in tiers:
                suf = '' if tier == 'fossen' else f'_{tier}'
                for i in range(0, len(cfgs), step):
                    part = cfgs[i:i + step]
                    k = min(len(part), int(opts.get('gen_procs', 6)))
                    # bench.generality run's equivalent through bench.final_jobs.gen_arm (same run_one, 1 thread,
                    # timeout -> rescored without PEM) so each cfg_<seed>.json carries its session fingerprint
                    gid = f'gen_{part[0]}_{part[-1]}{suf}'
                    argv = ['bench.final', 'x', 'gen_arm', '--run-dir', '{run}', '--seeds', ','.join(map(str, part)),
                            '--jobs', str(k), '--timeout', str(g['timeout']), '--gen-version', str(g['gen_version']),
                            '--truth', tier, *sa]
                    J.append(Job(gid, 'generality/config', argv, procs=k, units=len(part), mem_gb=1.5 * k, group=gid))
                    if opts.get('h5', True) and tier in opts.get('bands_tiers', [tiers[0]]):
                        # H5: post-hoc conformal bands (bench/bands_gen.py), sessions regenerated on the same host
                        J.append(Job(f'gen_bands_{part[0]}_{part[-1]}{suf}', 'generality_bands/config',
                                     ['bench.final', 'x', 'gen_bands', *argv[3:], *(['--quick'] if quick else [])],
                                     procs=k, units=len(part), mem_gb=1.5 * k, group=gid, after=[gid]))
                    for key in ('prior', 'select'):
                        sub = [c for c in part if not arm_n[key] or c in cfgs[:int(arm_n[key])]]
                        if not (G_ARMS.get(key) and tier in arm_tiers[key] and sub):
                            continue
                        if key == 'prior' and cell not in opts.get('prior_cells', [cell]):
                            continue
                        kk = min(len(sub), k if key == 'prior' else int(opts.get('select_procs', k)))
                        if key == 'prior':       # the twin regenerates the sessions: same host as its base (Job.group)
                            J.append(Job(f'gen_prior_{sub[0]}_{sub[-1]}{suf}', 'generality_prior/config',
                                         [*argv[:6], ','.join(map(str, sub)), '--jobs', str(kk), *argv[9:],
                                          '--prior', G_ARMS['prior']], procs=kk, units=len(sub), mem_gb=1.5 * kk,
                                         group=gid))
                            fb = opts.get('prior_budget')
                            if fb:               # G1 fit-budget pair: default vs learned on the first fb s of the fit
                                for nm, extra in (('gen_b', []), ('gen_prior_b', ['--prior', G_ARMS['prior']])):
                                    J.append(Job(f'{nm}{float(fb):g}_{sub[0]}_{sub[-1]}{suf}',
                                                 'generality_budget/config',
                                                 [*argv[:6], ','.join(map(str, sub)), '--jobs', str(kk), *argv[9:],
                                                  *extra, '--fit-s', f'{float(fb):g}'], procs=kk, units=len(sub),
                                                 mem_gb=1.5 * kk, group=gid))
                        else:                    # every arm inside one job on the same sessions: no host constraint
                            modes = G_ARMS['select']
                            if tier not in opts.get('verify_all_tiers', tiers):     # shrink: verify_all off on this tier
                                modes = ','.join(m for m in modes.split(',') if m != 'verify_all')
                            if not modes:
                                continue
                            J.append(Job(f'gen_select_{sub[0]}_{sub[-1]}{suf}', 'generality_select/arm',
                                         ['bench.final', 'x', 'gen_select', '--run-dir', '{run}', '--seeds',
                                          ','.join(map(str, sub)), '--select', modes, '--jobs', str(kk),
                                          '--timeout', str(g['timeout'] * max(1.0, select_units(1, modes) / 2.6)),
                                          '--gen-version', str(g['gen_version']), '--truth', tier, *sa], procs=kk,
                                         units=select_units(len(sub), modes), mem_gb=3.0 * kk))
    if 'pem_world' in benches:
        for s in _take(S['pem_world']['seeds'], Q.get('pem_world', {}).get('seeds')):
            J.append(Job(f'pw_{s}', 'pem_world/seed', ['bench.final', 'x', 'pem_world', '--run-dir', '{run}',
                                                        '--seed', str(s)], mem_gb=2.0, group=f'pw_{s}'))
            if opts.get('h5', True):         # H5: product-holdout refit + conformal bands
                J.append(Job(f'pw_bands_{s}', 'pem_world_bands/seed',
                             ['bench.final', 'x', 'pw_bands', '--run-dir', '{run}', '--seed', str(s),
                              *(['--quick'] if quick else [])], mem_gb=2.0, group=f'pw_{s}'))
            if G_ARMS.get('prior') and opts.get('prior_pw', True):      # the twin regenerates the sessions
                J.append(Job(f'pw_prior_{s}', 'pem_world_prior/seed', ['bench.final', 'x', 'pw_prior', '--run-dir',
                                                                       '{run}', '--seed', str(s), '--prior',
                                                                       G_ARMS['prior']], mem_gb=2.0, group=f'pw_{s}'))
            if G_ARMS.get('select'):         # rules and every select mode inside one job
                J.append(Job(f'pw_select_{s}', 'pem_world_select/arm', ['bench.final', 'x', 'pw_select', '--run-dir',
                                                                        '{run}', '--seed', str(s), '--select',
                                                                        G_ARMS['select']],
                             units=select_units(1, G_ARMS['select']), mem_gb=3.0))
    rp = opts.get('repro', REPRO_DEFAULT)
    if rp:
        rp = dict(rp)
        rh = list(rp.get('hosts') or opts.get('_hosts') or [])[:2]
        if len(rh) < 2:
            print(f'repro (two-host repeat): needs two remote hosts, have {rh}: not run', flush=True)
            rp = None
        else:
            rp['hosts'] = rh
    if rp and ('generality' in benches or 'pem_world' in benches):
        # two-host repeat: the rules arm on the same configs / seeds on each named host (pinned), repro.csv
        gs = gen_sources(S, Q, opts, cut) if 'generality' in benches else []
        rsrc, rg = (gs[0][0], _take(gs[0][1], int(rp.get('gen', 5)))) if gs else ('world', [])
        rw = _take(S['pem_world']['seeds'], int(rp.get('pw', 2)))
        for h in rp['hosts']:
            if 'generality' in benches and rg:
                J.append(Job(f'repro_gen_{h}', 'generality_select/arm',
                             ['bench.final', 'x', 'gen_select', '--run-dir', '{run}', '--seeds', ','.join(map(str, rg)),
                              '--select', '', '--jobs', str(min(5, len(rg))), '--timeout', str(S['generality']['timeout']),
                              '--gen-version', str(S['generality']['gen_version']), '--outdir', f'repro_{h}/generality',
                              *([] if rsrc == 'world' else ['--source', rsrc])],
                             procs=min(5, len(rg)), units=len(rg), mem_gb=3.0 * min(5, len(rg)), where=h))
            if 'pem_world' in benches:
                for s_ in rw:
                    J.append(Job(f'repro_pw_{s_}_{h}', 'pem_world_select/arm',
                                 ['bench.final', 'x', 'pw_select', '--run-dir', '{run}', '--seed', str(s_), '--select', '',
                                  '--outdir', f'repro_{h}/pem_world'], units=1, mem_gb=3.0, where=h))
    if 'm1' in benches:
        m = S['m1']
        plan = Q.get('m1', {}).get('plan')
        tuned = opts.get('m1_tuned', '{run}/inputs/m1_tuning.json')
        for sc in m['scenarios']:
            for s in _take(m['seeds'], Q.get('m1', {}).get('seeds')):
                groups = M1_GROUPS if not plan or plan.get(sc) is None else {'Q': plan[sc]}
                for gname, methods in groups.items():
                    argv = ['bench.m1', '--scenarios', sc, '--seeds', str(s), '--methods', *methods,
                            '--out', f'{{run}}/out/m1/rows_{sc}_{s}_{gname}.csv', '--runs', '{run}/runs/m1',
                            '--tuned', tuned]
                    kind = f'm1/{sc}/{gname if gname in M1_GROUPS else "A"}'
                    # method groups of one scenario/seed are compared paired: one host (sessions are not
                    # bit-reproducible across machines)
                    J.append(Job(f'm1_{sc}_{s}_{gname}', kind, argv, mem_gb=2.5, group=f'm1_{sc}_{s}'))
    if 'ttr' in benches:
        t = S['ttr']
        qt = Q.get('ttr', {})
        scen = qt.get('scenarios') or opts.get('ttr_scenarios') or t['scenarios'] or ttr_named(opts.get('src', ROOT))
        methods = qt.get('methods') or t.get('methods') or TTR_METHODS
        tenv = dict(t['env']) if 'env' in t else {}
        for sc in scen:
            for s in _take(t['seeds'], qt.get('seeds')):
                groups = []
                g = [x for x in methods if x in ('adaptive', 'fixed_len')]
                if len(g) == 2:                  # fixed_len rides on the adaptive run (same sequence, no stop rule)
                    groups.append(g)
                groups += [[x] for x in methods if x not in (g if len(g) == 2 else [])]
                for grp in groups:
                    J.append(Job(f'ttr_{sc}_{s}_{"+".join(grp)}', 'ttr/job',
                                 ['bench.final', 'x', 'ttr', '--run-dir', '{run}', '--scenario', sc, '--seed', str(s),
                                  '--group', ','.join(grp), '--backend', opts.get('ttr_backend', 'ee')],
                                 units=len(grp), mem_gb=2.0, group=f'ttr_{sc}_{s}', env=tenv))   # paired across groups
    if 'quality' in benches:
        qs = S['quality']
        lab = _take(qs['labels'], Q.get('quality', {}).get('labels'))
        step = int(opts.get('quality_shard', 2))
        for i in range(0, len(lab), step):
            part = lab[i:i + step]
            sd = ','.join(map(str, part))
            J.append(Job(f'quality_labels_{part[0]}_{part[-1]}', 'quality/labels',
                         ['bench.final', 'x', 'quality', '--run-dir', '{run}', '--mode', 'labels', '--seeds', sd,
                          '--procs', '4'], procs=4, units=len(part), mem_gb=4.0))
            J.append(Job(f'quality_hdrift_{part[0]}_{part[-1]}', 'quality/hdrift',
                         ['bench.final', 'x', 'quality', '--run-dir', '{run}', '--mode', 'hdrift', '--seeds', sd,
                          '--procs', str(len(part))], procs=len(part), units=len(part), mem_gb=2.0 * len(part)))
        test = ','.join(map(str, _take(qs['test'], Q.get('quality', {}).get('test'))))
        for s in _take(qs['fit'], Q.get('quality', {}).get('fit')):
            J.append(Job(f'quality_fit_{s}', 'quality/fit', ['bench.final', 'x', 'quality', '--run-dir', '{run}',
                                                              '--mode', 'fit', '--seeds', str(s), '--test-seeds', test],
                         mem_gb=3.0))
    real_q = ['--quick'] if quick else []
    if 'osl' in benches:     # third party (authors' permission, owner 12-06): a box is fine
        J.append(Job('osl', 'osl/all', ['bench.final', 'x', 'osl', '--run-dir', '{run}',
                                        *([] if S['osl']['heldout'] else ['--pseudo']), *real_q],
                     mem_gb=float(opts.get('osl_mem', 4.0)), needs=['osl']))
    if 'd1' in benches:      # public (CC BY 4.0); the real set only in the final set
        for fold in ('A', 'B'):
            J.append(Job(f'd1_fold{fold}', 'd1/fold', ['bench.final', 'x', 'd1', '--run-dir', '{run}', '--fold', fold,
                                                        *(['--synthetic'] if S['d1']['synthetic'] else ['--real-final']),
                                                        *real_q],
                         mem_gb=float(opts.get('d1_mem', 6.0)),
                         needs=['d2'] + ([] if S['d1']['synthetic'] else ['d1']),   # d2: authors' repo
                         after=['d1_foldA'] if fold == 'B' and S['d1']['synthetic'] else [],  # one synthetic set
                         info=d1_planned_starts(fold) if not S['d1']['synthetic'] else {}))
    bw = opts.get('bags_where', 'box2')      # November bags: rented box allowed (deleted by `finish`); old corpus: local
    if 'bags' in benches:
        for name in BAG_SPLITS:
            J.append(Job(f'bags_{name}', 'bags/split', ['bench.final', 'x', 'bags', '--run-dir', '{run}', '--split',
                                                        name, *real_q], where=bw, mem_gb=3.0, needs=['boat_bags'],
                         group='boat_bags'))
    if 'owner_boat' in benches:
        J.append(Job('owner_boat', 'owner_boat/ee', ['bench.final', 'x', 'owner_boat', '--run-dir', '{run}',
                                                     *real_q], where='local', mem_gb=3.0))
        for c in ((10101,) if quick else tuple(opts.get('owner_pem_configs', (10101, 10102, 10103, 10104)))):
            J.append(Job(f'owner_boat_pem_{c}', 'owner_boat/pem', ['bench.final', 'x', 'owner_boat_pem', '--run-dir',
                                                                   '{run}', '--config', str(c), *real_q],
                         where='local', mem_gb=2.5, after=['owner_boat']))
    if 'epsilon' in benches:
        J.append(Job('epsilon', 'epsilon/all', ['bench.final', 'x', 'epsilon', '--run-dir', '{run}', *real_q],
                     where='local', mem_gb=3.0))
    if 'd2' in benches:      # H2: the 80/20 split (the authors' protocol) + chronological folds, Koopman refit in each
        nf = int(opts.get('d2_folds', (S.get('d2') or {}).get('folds', 0)))
        folds = [None] + ([nf - 1] if quick and nf else list(range(nf)))
        for ds in (D2_SETS[:1] if quick else opts.get('d2_sets', D2_SETS)):
            for fk in folds:
                J.append(Job(f'd2_{ds}' + ('' if fk is None else f'_chrono{fk}'), f'd2/{ds}',
                             ['bench.final', 'x', 'd2', '--run-dir', '{run}', '--dataset', ds,
                              *([] if fk is None else ['--fold', str(fk)]), *real_q],
                             where=opts.get('d2_where', 'any'), mem_gb=3.0, needs=['d2']))
    if 'bands' in benches:
        J.append(Job('bands', 'bands/all', ['bench.final', 'x', 'bands', '--run-dir', '{run}', *real_q],
                     where=bw, mem_gb=2.0, after=[j.name for j in J if j.name.startswith('bags_')],
                     needs=['boat_bags'], group='boat_bags'))
        for c in ('owner_boat', 'epsilon'):
            if c in benches:
                dep = [j.name for j in J if j.name.startswith('owner_boat_pem')] if c == 'owner_boat' else [c]
                J.append(Job(f'bands_{c}', f'bands/{c}', ['bench.final', 'x', f'bands_{c}', '--run-dir', '{run}',
                                                         *real_q], where='local', mem_gb=2.0, after=dep))
    for j in J:
        j.priority = job_priority(j)
        if j.procs == 1 and j.est() >= LONG_SINGLE_S and j.priority < 4.0:   # long single-process headline jobs
            j.priority = 0.5 + j.priority / 100.0   # (H1-H3) start first (a late start would be the run's tail)
    dup = sorted({j.name for j in J if sum(k.name == j.name for k in J) > 1})
    if dup:
        raise SystemExit(f'duplicate job names (their outputs would collide): {dup[:5]}')
    if set_name == 'final':
        check_fresh(J)
    return J


def gen_sources(S, Q, opts, cut):
    """[(source, config ids)] of the generality bench: world/generate configs (SETS[..]['generality']['configs']) and
    the lab/gen slot (SETS[..]['labgen']: core + UNSEEN seed blocks, then the named vehicles), all through the same
    gen_arm / gen_select path with ``--source``. lab/gen is on by default where the set declares it non-empty and
    named (final), opt-in on dev (``--opts '{"labgen": true}'``); ``sizes.generality`` cuts each list to its first n."""
    n = Q.get('generality', {}).get('configs') or (int(cut['generality']) if 'generality' in cut else None)
    out = []
    g = S.get('generality') or {}
    if g.get('configs'):
        out.append(('world', _take(g['configs'], n), 'primary'))
    lg = S.get('labgen')
    if lg and opts.get('labgen', bool(lg.get('named'))):
        if lg.get('select'):                     # final: GEN.labgen_final_seeds per family (primary + fins cells)
            cells = labgen_cells(opts.get('src'), int(lg.get('n', 32)), opts.get('_run'))
            for key in ('core', 'unseen', 'fins'):
                ids = _take(cells[key], n)
                if ids:
                    out.append(('labgen', ids, 'fins' if key == 'fins' else 'primary'))
        else:
            for key in ('core', 'unseen'):            # separate lists: shards never straddle core and UNSEEN
                ids = _take(lg.get(key, []), n)
                if ids:
                    out.append((lg.get('source', 'labgen'), ids, 'primary'))
        if lg.get('named') and opts.get('labgen_named', True):
            out.append(('labgen_named', labgen_named(), 'named'))
    return out


_LG_CACHE = {}


def labgen_cells(src=None, n=32, run=None):
    """{'core': [...], 'unseen': [...], 'fins': [...], 'by_family': {fam: {'primary', 'fins'}}, 'provisional': bool}
    from the source tree's GEN.labgen_final_seeds(family, n) (primary cell: the first n thruster-steered designs of
    the family; fin-steered designs met on the way: 'fins'). Without that function (bridge not in the tree) the
    first n seeds of each family's residue class in the declared blocks, marked provisional: plan only, a final
    run refuses it."""
    key = (str(src or ROOT), n, str(run))
    if key in _LG_CACHE:
        return _LG_CACHE[key]
    code = ('import json\nfrom bench import generality as G\nf = getattr(G, "labgen_final_seeds", None)\nout = {}\n'
            'for fam in list(G.LABGEN_CORE) + list(G.LABGEN_UNSEEN):\n'
            '    try:\n'
            f'        out[fam] = f(fam, {n}) if f else None\n'
            '    except Exception as e:\n'
            '        out[fam] = None; err = repr(e)[:300]\n'
            'print(json.dumps(dict(core=list(G.LABGEN_CORE), unseen=list(G.LABGEN_UNSEEN), cells=out)))')
    env = dict(os.environ, TMPDIR=str(SCRATCH / 'tmp'))
    env.pop('HYDROID_FINAL_RUN', None)
    if run:                                   # the launcher's final run (manifest set 'final', clean snapshot)
        env['HYDROID_FINAL_RUN'] = str(run)
    r = subprocess.run([LOCAL_PY, '-c', code], cwd=src or ROOT, capture_output=True, text=True, timeout=1800,
                       env=env)
    try:
        d = json.loads(r.stdout.strip().split('\n')[-1])
    except (ValueError, IndexError):
        raise SystemExit(f'lab/gen seed selection failed: {r.stderr.strip()[-600:]}')
    out = dict(core=[], unseen=[], fins=[], by_family={}, provisional=False)
    for grp, fams, (lo, hi) in (('core', d['core'], FRESH['labgen'][0]), ('unseen', d['unseen'], FRESH['labgen'][1])):
        for i, fam in enumerate(fams):
            c = d['cells'].get(fam)
            if c is None:
                out['provisional'] = True
                prim, fins = [lo + i + len(fams) * k for k in range(n)], []
            elif isinstance(c, dict):
                prim, fins = list(c.get('primary') or []), list(c.get('fin_steered') or c.get('fins') or [])
            else:
                prim, fins = list(c), []
            out['by_family'][fam] = dict(primary=prim, fins=fins)
            out[grp] += prim
            out['fins'] += fins
    for k in ('core', 'unseen', 'fins'):
        out[k] = sorted(out[k])
    if out['provisional']:
        print('WARNING lab/gen: GEN.labgen_final_seeds unavailable here (not in this tree, or fresh seeds refused '
              'outside a final run / before the tag): H1 seeds PROVISIONAL (first n of each family residue class); '
              'a final run refuses them', flush=True)
    _LG_CACHE[key] = out
    return out





def labgen_named():
    """Named vehicles of lab/gen/named.py (NAMED keys; published coefficients, no seed)."""
    try:
        from lab.gen import named as NM
        return sorted(NM.NAMED)
    except Exception as e:                                                         # noqa: BLE001
        raise SystemExit(f'lab/gen/named.py not importable: {e}')


def _seed_args(argv, flag):
    out = []
    for i, a in enumerate(argv[:-1]):
        if a == flag:
            v = argv[i + 1]
            if ':' in v:
                lo, hi = map(int, v.split(':'))
                out += list(range(lo, hi))
            else:
                out += [x for x in v.split(',') if x]
    return out


def check_fresh(J):
    """Raise unless every seed of every final job lies in its declared fresh block (FRESH; BENCHMARKS.md §Final
    evaluation). Real-data jobs (D1, D2, OSL, bags) carry no seed. A seeded job of a bench without a block raises."""
    def need(j, block, vals):
        bad = [v for v in vals if not (str(v).lstrip('-').isdigit()
                                       and any(a <= int(v) <= b for a, b in FRESH[block]))]
        if bad:
            raise SystemExit(f'final set: job {j.name} seeds {bad[:5]} outside the declared fresh block {block} '
                             f'{FRESH[block]} (BENCHMARKS.md §Final evaluation)')
    named = None
    for j in J:
        a, n = j.argv, j.name
        seeds = _seed_args(a, '--seeds') + _seed_args(a, '--seed')
        tests = _seed_args(a, '--test-seeds')
        if not (seeds or tests):
            continue
        if n.startswith('det_'):
            need(j, 'detection', seeds)
        elif n.startswith('ttr_'):
            need(j, 'ttr', seeds)
        elif n.startswith('quality_'):
            need(j, 'quality_labels', seeds)
            need(j, 'quality_test', tests)
        elif n.startswith(('pw_', 'repro_pw_')):
            need(j, 'pem_world', seeds)
            need(j, 'pem_world_test', [int(v) + PW_TEST_OFFSET for v in seeds])
        elif n.startswith(('gen_', 'repro_gen_')):
            src = a[a.index('--source') + 1] if '--source' in a else 'world'
            if src == 'labgen':
                need(j, 'labgen', seeds)
            elif src == 'labgen_named':
                named = labgen_named() if named is None else named
                bad = [v for v in seeds if v not in named]
                if bad:
                    raise SystemExit(f'final set: job {n} vehicles {bad} not in lab/gen/named.py')
            else:
                raise SystemExit(f'final set: job {n} uses world/generate configs {seeds[:5]}: no fresh block '
                                 '(seeds >= 41,000 spent); H1 runs on lab/gen')
        else:
            raise SystemExit(f'final set: job {n} has seeds {seeds[:5]} but its bench has no declared fresh block')


LONG_SINGLE_S = 3600.0

OLD_CORPUS = ('owner_boat', 'epsilon')     # needs --opts '{"old_corpus": true}' (Liam has not approved paper use)


def job_priority(j):
    """Start order, headline first (BENCHMARKS.md §Final evaluation): H1 generality base (lab/gen; strong truth
    first, then indep, fossen) and the pem_world base; H2 D1 + D2 folds; H3 detection; H6 G2 then G1 arms (ride on
    H1's vehicles); H5 bands; H4 time to ready; H7 quality; then OSL, bags, the two-host repeat and the rest."""
    n = j.name
    tier = 0.0 if n.endswith('_strong') else 0.05 if n.endswith('_indep') else 0.1
    if n.startswith(('gen_bands_', 'pw_bands_')):
        return 5.0 + tier
    if n.startswith(('gen_select_', 'pw_select_')):
        return 4.0 + tier
    if n.startswith(('gen_prior_', 'pw_prior_')) or re.match(r'gen_b\d', n):
        return 4.5 + tier
    if n.startswith('gen_'):
        return 1.0 + tier
    if n.startswith('pw_'):
        return 1.3
    if n.startswith('d1_'):
        return 2.0
    if n.startswith('d2_'):
        return 2.1
    if n.startswith('det_'):
        return 3.0
    if n.startswith('bands'):
        return 5.0
    if n.startswith('ttr_'):
        return 6.0
    if n.startswith('quality_'):
        return 7.0
    return 8.0


# ============================================================================================ hosts + plan
@dataclass
class Host:
    name: str
    procs: int
    mem_gb: float
    ssh_host: str = ''
    port: int = 0
    script: str = ''               # the remoteN.sh helper the host was made from (pins like '@remote2.sh')

    @property
    def remote(self):
        return bool(self.ssh_host)


def parse_remote_script(path):
    """(user@host, port) from a remote*.sh (H=... and ssh -p PORT)."""
    s = Path(path).read_text()
    h = re.search(r'^H=(\S+)', s, re.M)
    p = re.search(r'ssh -p (\d+)', s)
    if not (h and p):
        raise ValueError(f'cannot parse host/port from {path}')
    return h.group(1), int(p.group(1))


def make_hosts(local_procs, local_mem, remote_spec):
    hosts = [Host('local', local_procs, local_mem)]
    for part in [x for x in (remote_spec or '').split(',') if x]:
        name, n = (part.split('=') + ['8'])[:2]
        num = re.search(r'(\d+)$', name)      # boxN / cpuN: remoteN.sh
        script = REMOTE_SCRIPTS.get(name) or (SCRATCH / f'remote{num.group(1)}.sh' if num else None)
        if script is None or not script.exists():
            raise SystemExit(f'no remote script for {name} ({script})')
        h, p = parse_remote_script(script)
        hosts.append(Host(name, int(n), 8.0 * int(n), h, p, str(script)))
    return hosts


def pinned_hosts(j, hosts):
    """Hosts a pinned job may run on: ``where`` a host name or '@remoteN.sh' (the host made from that helper). A pin
    to a host that is not in this run is an error (never a silent fallback)."""
    if j.where.startswith('@'):
        ok = [h for h in hosts if h.script and Path(h.script).name == j.where[1:]]
    else:
        ok = [h for h in hosts if h.name == j.where]
    if not ok:
        raise SystemExit(f'job {j.name} is pinned to {j.where}, which is not among the hosts '
                         f'{[h.name + (" (" + Path(h.script).name + ")" if h.script else "") for h in hosts]}')
    return ok


def assign(jobs, hosts, timing=None, local_world=False):
    """Greedy longest-first: each job goes to the eligible host whose estimated finish (load / procs) is lowest.
    Owner-data jobs ('local') only on this machine; world/public jobs only on the rented boxes when there are any
    (local RAM is shared with other projects) unless ``local_world``. Dependent jobs stay on their dependency's host."""
    remotes = [h for h in hosts if h.remote]
    load = {h.name: 0.0 for h in hosts}
    out = {h.name: [] for h in hosts}
    where = {}
    gwhere = {}
    names = {j.name for j in jobs}
    order = sorted([j for j in jobs if not any(a in names for a in j.after)], key=lambda j: -j.est(timing) * j.procs)
    order += [j for j in jobs if any(a in names for a in j.after)]     # build order: dependencies come first
    for j in order:
        if j.group and j.group in gwhere:
            hn = gwhere[j.group]
        elif any(a in names for a in j.after):
            hn = where[next(a for a in j.after if a in names)]
        else:
            if j.where not in ('local', 'any'):            # pinned (bags: where the data is staged; repro hosts)
                ok = pinned_hosts(j, hosts)
            elif j.where == 'local':
                ok = [h for h in hosts if not h.remote]
            else:
                ok = (hosts if local_world or not remotes else remotes)
            hn = min(ok, key=lambda h: (load[h.name] + j.est(timing) * j.procs) / h.procs).name
        where[j.name] = hn
        if j.group:
            gwhere.setdefault(j.group, hn)
        out[hn].append(j)
        load[hn] += j.est(timing) * j.procs
    return out


def makespan(jobs, procs, timing=None, mem_gb=None, slow=1.0):
    """Event simulation of one shard (the same rule as ``shard``: longest first, a job starts when its dependencies
    are done and it fits the free processes and memory, or when nothing runs): wall seconds."""
    mem_gb = float('inf') if mem_gb is None else mem_gb
    names = {j.name for j in jobs}
    todo = sorted(jobs, key=lambda j: (j.priority, -j.est(timing)))
    t, running, done = 0.0, [], set()
    while todo or running:
        started = True
        while started:
            started = False
            used = sum(j.procs for _, j in running)
            mem = sum(j.mem_gb for _, j in running)
            for j in list(todo):
                if any(a in names and a not in done for a in j.after):
                    continue
                if (used + j.procs <= procs and mem + j.mem_gb <= mem_gb) or not running:
                    running.append((t + slow * j.est(timing), j))
                    todo.remove(j)
                    started = True
                    break
        if not running:
            break
        running.sort(key=lambda x: x[0])
        t, j = running.pop(0)
        done.add(j.name)
    return t


def slowdowns(hosts, local_load=None, remote_slow=1.25):
    """Wall/CPU factor per host. Local: other projects' runnable threads share the cores (CFS): with load L on C cores
    each of our k single-thread processes runs at C / (L + k) of a core, so a job takes (L + k) / C times its CPU
    seconds. Rented boxes: ``remote_slow`` (shared, partly loaded)."""
    c = os.cpu_count() or 1
    L = os.getloadavg()[2] if local_load is None else float(local_load)
    out = {}
    for h in hosts:
        out[h.name] = remote_slow if h.remote else max(1.0, (L + h.procs) / c)
    return out, L


def plan_text(assigned, hosts, timing=None, budget_h=BUDGET_H, slow=None):
    """Plan table. Job estimates are single-process CPU seconds (timing.json) x the host's slowdown."""
    slow = slow or {}
    L = ['host      procs  slow  jobs  CPU-h  est. wall (h)  heaviest jobs (wall)']
    worst, over = 0.0, []
    tail = 0.25
    for h in hosts:
        js = assigned.get(h.name, [])
        f = slow.get(h.name, 1.0)
        w = makespan(js, h.procs, timing, h.mem_gb, f)
        worst = max(worst, w)
        if w / 3600 + tail > budget_h:
            over.append(h)
        cpu = sum(j.est(timing) * j.procs for j in js) / 3600
        top = ', '.join(f'{j.name} {f * j.est(timing) / 60:.0f}m' for j in sorted(js, key=lambda j: -j.est(timing))[:3])
        L.append(f'{h.name:9s} {h.procs:5d} {f:5.2f} {len(js):5d} {cpu:6.1f}  {w / 3600:12.2f}  {top}')
    by = {}
    for h in hosts:
        for j in assigned.get(h.name, []):
            b = j.name.split('_')[0]
            by[b] = by.get(b, 0.0) + j.est(timing) * j.procs
    L.append('CPU-hours by benchmark: ' + ', '.join(f'{k} {v / 3600:.1f}' for k, v in sorted(by.items())))
    L.append(f'longest host {worst / 3600:.2f} h + {tail:.2f} h tables/figures vs budget {budget_h:.1f} h: '
             + ('FITS' if worst / 3600 + tail <= budget_h else 'DOES NOT FIT')
             + f' (margin {budget_h - worst / 3600 - tail:+.2f} h)')
    if any(h.remote for h in over):
        L.append('remote cut order (least paper value per CPU-hour first): ttr seeds 10->6, m1 seeds 10->6 (ROV PEM '
                 'dominates), generality configs 60->36, d2 stabilized PEM (60 min) -> EE only, detection seeds 20->12; '
                 'or add a box (CPU-h column / 4 h = processes needed)')
    if any(not h.remote for h in over):
        L.append('local (old corpus, must stay local) cut order: owner-boat PEM configs -> 1 (--opts \'{"owner_pem_configs":'
                 ' [10101]}\'), then --local-procs/--local-mem up if RAM is free (more processes = larger CPU share '
                 'under load), then epsilon PEM data minutes 6 -> 3')
    return '\n'.join(L), worst


# ============================================================================================ snapshot + manifest
def git(*a, cwd=ROOT):
    return subprocess.run(['git', *a], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def make_snapshot(commit, dest):
    """Source tree at ``commit`` (git archive) or the working tree ('WORKTREE'); returns provenance."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    head = git('rev-parse', 'HEAD')
    if commit == 'WORKTREE':
        files = subprocess.run(['git', 'ls-files', '-co', '--exclude-standard', '-z'], cwd=ROOT, capture_output=True,
                               check=True).stdout
        subprocess.run(['rsync', '-a', '--from0', '--files-from=-', f'{ROOT}/', f'{dest}/'], input=files, check=True)
        diff = subprocess.run(['git', 'diff', 'HEAD'], cwd=ROOT, capture_output=True, check=True).stdout
        untracked = git('ls-files', '-o', '--exclude-standard').split('\n')
        return dict(commit=head, requested='WORKTREE', dirty=True, diff_sha256=hashlib.sha256(diff).hexdigest(),
                    untracked=[u for u in untracked if u])
    sha = git('rev-parse', f'{commit}^{{commit}}')
    tar = subprocess.run(['git', 'archive', '--format=tar', sha], cwd=ROOT, capture_output=True, check=True).stdout
    subprocess.run(['tar', '-x', '-C', str(dest)], input=tar, check=True)
    tags = git('tag', '--points-at', sha).split('\n')
    return dict(commit=sha, requested=commit, dirty=False, tags=[t for t in tags if t])


def check_final_allowed(commit, force=False):
    """A final run needs a committed source that contains the method tag. No override (--force is refused)."""
    if force:
        raise SystemExit('--force is refused for --set final')
    if commit == 'WORKTREE':
        raise SystemExit('--set final needs a committed source (--commit <tag/hash>), not the working tree')
    try:
        tag = git('rev-parse', f'{METHOD_TAG}^{{commit}}')
    except subprocess.CalledProcessError:
        raise SystemExit(f'tag {METHOD_TAG} does not exist yet: fresh seeds are reserved until the method tag')
    sha = git('rev-parse', f'{commit}^{{commit}}')
    ok = subprocess.run(['git', 'merge-base', '--is-ancestor', tag, sha], cwd=ROOT).returncode == 0
    if not ok:
        raise SystemExit(f'{commit} does not contain {METHOD_TAG}')
    return True


def planned_units(jobs, set_name):
    """{set: [unit ids]} of a job list, with the unit ids the job outputs carry: generality/<tier> configuration ids
    (cfg_<id>.json 'seed'), pem_world seeds, ttr '<scenario>|<seed>' (arms are columns), quality labels seeds
    ('labels|<s>', also hdrift) and test sessions ('test|<s>'), detection seeds, d1 run names (both folds' test runs),
    d2 '<dataset>/split8020' and '<dataset>/chrono<k>of5' (all their 10 s blocks), osl 'all', bags splits."""
    out = {}

    def add(k, *ids):
        out.setdefault(k, [])
        out[k] += [i for i in ids if i not in out[k]]
    for j in jobs:
        a, n = j.argv, j.name
        seeds = _seed_args(a, '--seeds') + _seed_args(a, '--seed')
        if j.kind == 'generality/config' and not n.startswith('repro'):
            tier = a[a.index('--truth') + 1] if '--truth' in a else 'fossen'
            add(f'generality/{tier}', *[_int_or(x) for x in seeds])
        elif j.kind == 'pem_world/seed':
            add('pem_world', *map(int, seeds))
        elif j.kind == 'ttr/job':
            add('ttr', f"{a[a.index('--scenario') + 1]}|{a[a.index('--seed') + 1]}")
        elif j.kind == 'quality/labels':
            add('quality', *[f'labels|{x}' for x in seeds])
        elif j.kind == 'quality/fit':
            add('quality', *[f'test|{x}' for x in _seed_args(a, '--test-seeds')])
        elif j.kind == 'detection/seed':
            add('detection', *map(int, seeds))
        elif j.kind == 'd1/fold':
            add('d1', *d1_units(set_name, a[a.index('--fold') + 1]))
        elif j.kind.startswith('d2/'):
            ds = a[a.index('--dataset') + 1]
            add('d2', f'{ds}/chrono{a[a.index("--fold") + 1]}of5' if '--fold' in a else f'{ds}/split8020')
        elif j.kind == 'osl/all':
            add('osl', 'all')
        elif j.kind == 'bags/split':
            add('bags', a[a.index('--split') + 1])
    return out


def _int_or(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return str(x)


def d1_planned_starts(fold):
    """{'planned_starts': {H: n}} of a real D1 fit fold: the scored starts per horizon (D2.HORIZONS steps) over the
    other fold's runs, so a fold that fails both attempts becomes that many inf starts in the tables."""
    try:
        from bench import d1_external as D1X, d2_protocol as D2
        from lab.data import d1_dfki as L
        root = L.default_root()
        te = D1X.load_tables(root, D1X.folds(D1X.run_names(root))['B' if fold == 'A' else 'A'])
        return dict(planned_starts={str(H): int(sum(max(0, len(r['X']) - H) for r in te if len(r['X']) > H + 1))
                                    for H in D2.HORIZONS},
                    planned_runs=[r['run'] for r in te])
    except Exception as e:                                                     # noqa: BLE001
        return dict(planned_starts=None, planned_starts_error=f'{type(e).__name__}: {e}'[:300])


def d1_units(set_name, fold):
    """D1 test-run names scored by fit fold ``fold`` (the other fold's runs; real data only in the final set)."""
    try:
        from bench import d1_external as D1X
        from lab.data import d1_dfki as L
        if SETS[set_name]['d1']['synthetic']:
            names = list(D1X.SYNTH_RUNS)
        else:
            names = D1X.run_names(L.default_root())
        fl = D1X.folds(names)
        return list(fl['B' if fold == 'A' else 'A'])
    except Exception as e:                                                     # noqa: BLE001
        print(f'd1 planned units unavailable ({type(e).__name__}: {e}); fold ids used', flush=True)
        return [f'fold{"B" if fold == "A" else "A"}']


def check_final_cli(a, user_opts):
    """`run --set final`: the run is fixed by the tag. Refuse every option other than host / process / memory /
    detach (and the label / results / batch / planning flags), refuse --force, and refuse unset slots."""
    bad = []
    if user_opts:
        bad.append(f'--opts {sorted(user_opts)}')
    for k in ('only', 'skip'):
        if getattr(a, k, None):
            bad.append(f'--{k}')
    if getattr(a, 'quick', False):
        bad.append('--quick')
    if getattr(a, 'force', False):
        bad.append('--force')
    if bad:
        raise SystemExit(f'--set final is fixed by the tag (SETS["final"]): refused {", ".join(bad)}; choose a batch '
                         f'with --batch {sorted(SETS["final"]["batches"])}')
    if not getattr(a, 'batch', None) or a.batch not in SETS['final']['batches']:
        raise SystemExit(f'--set final needs --batch {sorted(SETS["final"]["batches"])}')
    unset = [k for k, f in FINAL_SLOTS.items() if f() is None]
    if unset:
        raise SystemExit(f'--set final: slots not decided yet in bench/final.py: {unset}')


def write_guard(run, set_name, prov, tag_ok):
    """<run>/inputs/final_guard.json: what every job entry checks (bench/final_jobs.guard); copied to the boxes."""
    g = dict(set=set_name, requested=prov.get('requested'), commit=prov.get('commit'), dirty=bool(prov.get('dirty')),
             tag=METHOD_TAG, tag_ok=bool(tag_ok), fresh={k: [list(b) for b in v] for k, v in FRESH.items()},
             pw_test_offset=PW_TEST_OFFSET, ttr_env=SETS[set_name].get('ttr', {}).get('env') or {}, utc=_utc())
    (Path(run) / 'inputs').mkdir(parents=True, exist_ok=True)
    (Path(run) / 'inputs' / 'final_guard.json').write_text(json.dumps(g, indent=1))
    return g


def m1_tuning_from_results(src, out):
    """bench.m1 --tuned file {scenario: {best: {method: cfg}}} rebuilt from the cfg column of the snapshot's
    results/m1.csv (the configs picked on tuning seed 7 for the reported M1 run)."""
    f = Path(src) / 'results' / 'm1.csv'
    best = {}
    if f.exists():
        for r in csv.DictReader(open(f)):
            if r.get('cfg') and r['cfg'] not in ('{}', ''):
                best.setdefault(r['scenario'], {})[r['method']] = json.loads(r['cfg'])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({sc: dict(best=b, table={}, source=str(f)) for sc, b in best.items()}, indent=1))
    return best


# ============================================================================================ shard executor
def _resolve(x, run, src):
    return str(x).replace('{run}', str(run)).replace('{src}', str(src))


def job_env(run, py_threads=1, extra=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith('TTR_')}   # TTR switches only from the job
    t = str(py_threads)
    env.update(OMP_NUM_THREADS=t, OPENBLAS_NUM_THREADS=t, MKL_NUM_THREADS=t, NUMBA_NUM_THREADS=t,
               XLA_FLAGS=f'--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads={t}',
               HYDROID_RUNS=str(Path(run) / 'runs'), HYDROID_FINAL_RUN=str(run), PYTHONUNBUFFERED='1',
               HYDROID_JAX_CACHE=str(Path(run) / 'jaxcache'), JAX_COMPILATION_CACHE_DIR=str(Path(run) / 'jaxcache'))
    tmp = Path(run) / 'tmp'
    tmp.mkdir(parents=True, exist_ok=True)
    env['TMPDIR'] = str(tmp)
    env.update(extra or {})
    return env


def host_env(run):
    """This machine's environment for the manifest: hostname, CPU model, core count, Python and numeric library
    versions, and the run's jax compile cache (a fresh, empty directory per run; its entry count at shard start)."""
    import platform
    from importlib import metadata
    cpu = ''
    try:
        cpu = next((ln.split(':', 1)[1].strip() for ln in open('/proc/cpuinfo') if ln.startswith('model name')), '')
    except OSError:
        pass
    vers = {}
    for m in ('numpy', 'scipy', 'jax', 'jaxlib', 'numba'):
        try:
            vers[m] = metadata.version(m)
        except metadata.PackageNotFoundError:
            vers[m] = None
    cache = Path(job_env(run)['HYDROID_JAX_CACHE'])
    crane = Path(os.environ.get('CRANE_ML', Path.home() / 'crane_ml'))   # the world's marine6 kernels (outside src)
    h = hashlib.sha1()
    for f in sorted((crane / 'engine').rglob('*.py')) if (crane / 'engine').exists() else []:
        h.update(str(f.relative_to(crane)).encode())
        h.update(f.read_bytes())
    return dict(hostname=socket.gethostname(), cpu_model=cpu, crane_ml=str(crane),
                crane_engine_sha1=h.hexdigest() if (crane / 'engine').exists() else None, cpu_count=os.cpu_count(), machine=platform.machine(),
                kernel=platform.release(), python=platform.python_version(), versions=vers, jax_cache_dir=str(cache),
                jax_cache_entries_at_start=sum(1 for _ in cache.rglob('*') if _.is_file()) if cache.exists() else 0,
                utc=_utc())


def write_env(run, shard_name):
    d = Path(run) / 'env'
    d.mkdir(parents=True, exist_ok=True)
    f = d / f'{shard_name}.json'
    if not f.exists():                         # the first start of this shard (a resume keeps it)
        f.write_text(json.dumps(host_env(run), indent=1))


def _cpu_busy(dt=0.3):
    """{cpu: busy fraction} over ``dt`` s from /proc/stat (empty where unavailable)."""
    def snap():
        out = {}
        for ln in open('/proc/stat'):
            if ln.startswith('cpu') and ln[3].isdigit():
                f = ln.split()
                v = list(map(int, f[1:]))
                out[int(f[0][3:])] = (sum(v), v[3] + (v[4] if len(v) > 4 else 0))
        return out
    a = snap()
    time.sleep(dt)
    b = snap()
    return {c: 1.0 - (b[c][1] - a[c][1]) / max(1, b[c][0] - a[c][0]) for c in a if c in b}


class CpuPin:
    """Disjoint CPU affinity masks for a shard's jobs. jax/XLA sizes its thread pools to the schedulable CPUs (the
    affinity mask): unpinned, every jax process starts ~550-700 threads on a 128-thread box, and the rented containers
    cap tasks at ~15.6k for all tenants (pthread_create EAGAIN -> abort, seen on box5 12-07). A mask of max(2, procs)
    CPUs cuts that to ~12 threads per process. Each job takes its width in the CPUs least used by this shard, then
    least busy on the machine (/proc/stat over 0.3 s: other tenants and other shards are not pinned to by us), so
    concurrent shards and other workers' processes are avoided. HYDROID_FINAL_CPUS="a-b,c" restricts the pool;
    HYDROID_FINAL_NO_PIN=1 turns pinning off."""

    def __init__(self, cpus=None, busy=None):
        if cpus is None:
            cpus = os.sched_getaffinity(0)
            spec = os.environ.get('HYDROID_FINAL_CPUS', '')
            if spec:
                want = set()
                for part in spec.split(','):
                    lo, _, hi = part.partition('-')
                    want |= set(range(int(lo), int(hi or lo) + 1))
                cpus = [c for c in cpus if c in want] or cpus
        self.cpus = sorted(cpus)
        self.busy = busy if busy is not None else _cpu_busy
        self.use = {c: 0 for c in self.cpus}
        self.held = {}
        self.off = bool(os.environ.get('HYDROID_FINAL_NO_PIN')) or len(self.cpus) < 4

    def take(self, name, procs):
        if self.off:
            return None
        w = min(len(self.cpus), max(2, int(procs)))
        try:
            busy = self.busy()
        except Exception:                                                      # noqa: BLE001
            busy = {}
        mask = sorted(sorted(self.cpus, key=lambda c: (self.use[c], round(busy.get(c, 0.0) * 4), c))[:w])
        for c in mask:
            self.use[c] += 1
        self.held[name] = mask
        return mask

    def give(self, name):
        for c in self.held.pop(name, []):
            self.use[c] -= 1


def shard(spec_path, run, max_procs, mem_gb, py):
    """Run a host's jobs (JSON list of Job dicts) with <= max_procs processes and <= mem_gb claimed memory."""
    run = Path(run).resolve()
    src = Path.cwd().resolve()
    jobs = [Job(**d) for d in json.loads(Path(spec_path).read_text())]
    for d in ('status', 'logs', *[f'out/{b}' for b in ('detection', 'generality', 'pem_world', 'm1', 'ttr', 'bags',
                                                        'owner_boat', 'epsilon', 'd2', 'bands')]):
        (run / d).mkdir(parents=True, exist_ok=True)
    host = socket.gethostname()
    write_env(run, Path(spec_path).stem)
    state_f = run / f'shard_{Path(spec_path).stem}.state.json'
    (run / f'shard_{Path(spec_path).stem}.pgid').write_text(str(os.getpgid(0)))

    def done(j):
        f = run / 'status' / f'{j.name}.json'
        return f.exists() and json.loads(f.read_text()).get('rc') == 0
    todo = [j for j in sorted(jobs, key=lambda j: (j.priority, -j.est())) if not done(j)]
    names = {j.name for j in jobs}
    running = {}
    finished = {j.name: 0 for j in jobs if done(j)}
    pin = CpuPin()
    attempts = {}
    while todo or running:
        used = sum(r[1].procs for r in running.values())
        mem = sum(r[1].mem_gb for r in running.values())
        for j in list(todo):
            deps = [a for a in j.after if a in names]
            if any(a not in finished for a in deps):
                continue
            if any(finished.get(a) != 0 for a in deps):
                todo.remove(j)
                _status(run, j, rc=-2, wall=0, host=host, note='dependency failed')
                finished[j.name] = -2
                continue
            fits = (used + j.procs <= max_procs and mem + j.mem_gb <= mem_gb) or not running
            if not fits:
                continue
            log = open(run / 'logs' / f'{j.name}.log', 'w')
            argv = [py, '-m', *[_resolve(a, run, src) for a in j.argv]]
            log.write(' '.join(shlex.quote(a) for a in argv) + '\n')
            log.flush()
            env = job_env(run, extra={k: _resolve(v, run, src) for k, v in j.env.items()})
            mask = pin.take(j.name, j.procs)
            pre = (lambda m=mask: os.sched_setaffinity(0, m)) if mask else None
            p = subprocess.Popen(argv, cwd=src, stdout=log, stderr=subprocess.STDOUT, env=env, preexec_fn=pre)
            running[j.name] = (p, j, time.time(), log)
            todo.remove(j)
            used += j.procs
            mem += j.mem_gb
        state_f.write_text(json.dumps(dict(host=host, t=time.time(), running=sorted(running), todo=[j.name for j in todo],
                                           finished=finished)))
        time.sleep(5)
        for n, (p, j, t0, log) in list(running.items()):
            if time.time() - t0 > j.timeout:
                p.kill()
            pid, st, ru = os.wait4(p.pid, os.WNOHANG)      # rusage: the job and its reaped workers
            rc = None if pid == 0 else os.waitstatus_to_exitcode(st)
            if rc is not None:
                p.returncode = rc
                log.close()
                k = attempts[n] = attempts.get(n, 0) + 1
                timed_out = time.time() - t0 > j.timeout
                err = '' if rc == 0 else (('timeout; ' if timed_out else '') + _log_tail(run / 'logs' / f'{n}.log'))
                rerun = rc != 0 and k < 2                  # exactly one automatic rerun of a failed job
                _status(run, j, rc=rc, wall=time.time() - t0, host=host, start=t0, cpu=ru.ru_utime + ru.ru_stime,
                        maxrss_gb=ru.ru_maxrss / 1048576.0, attempt=k, error=err,
                        note='failed: one automatic rerun scheduled' if rerun else ('failed after the rerun' if rc
                                                                                    else ''))
                if rerun:
                    (run / 'status' / f'{n}.json').rename(run / 'status' / f'{n}.attempt1.json')
                    (run / 'logs' / f'{n}.log').rename(run / 'logs' / f'{n}.attempt1.log')
                    todo.insert(0, j)
                else:
                    finished[n] = rc
                del running[n]
                pin.give(n)
    state_f.write_text(json.dumps(dict(host=host, t=time.time(), running=[], todo=[], finished=finished,
                                       complete=True)))


def _status(run, j, rc, wall, host, start=None, note='', cpu=None, maxrss_gb=None, attempt=1, error=''):
    """Status row of a job (also on failure: status 'ok' / 'failed', the error = the log tail; the analysis scores
    the planned units of a failed job as losses)."""
    (Path(run) / 'status' / f'{j.name}.json').write_text(json.dumps(dict(
        name=j.name, kind=j.kind, rc=rc, status='ok' if rc == 0 else 'failed', error=error, attempt=attempt,
        wall_s=round(wall, 1), cpu_s=None if cpu is None else round(cpu, 1),
        maxrss_gb=None if maxrss_gb is None else round(maxrss_gb, 2),
        host=host, start=start, units=j.units, procs=j.procs, note=note, argv=j.argv, **(j.info or {}))))


def _log_tail(path, n=1500):
    try:
        return Path(path).read_text(errors='replace')[-n:]
    except OSError:
        return ''


# ============================================================================================ remote
def _ssh(h, cmd, timeout=120, check=True):
    r = subprocess.run(['ssh', '-p', str(h.port), '-o', 'LogLevel=ERROR', '-o', 'ServerAliveInterval=30',
                        '-o', 'ConnectTimeout=20', h.ssh_host, cmd], capture_output=True, text=True, timeout=timeout)
    if check and r.returncode:
        raise RuntimeError(f'ssh {h.name}: {r.stderr.strip()[:500]}')
    return r.stdout


def _rsync(h, a, b, extra=(), timeout=1800):
    e = f'ssh -p {h.port} -o LogLevel=ERROR -o ServerAliveInterval=30'
    subprocess.run(['rsync', '-az', '-e', e, *extra, a, b], check=True, timeout=timeout)


def remote_dir(label):
    return f'{REMOTE_BASE}/{label}'


def launch_remote(h, run, label, spec, needs):
    rd = remote_dir(label)
    _ssh(h, f'mkdir -p {rd}/src {rd}/run/shards {rd}/run/inputs')
    _rsync(h, f'{run}/src/', f'{h.ssh_host}:{rd}/src/', ['--exclude', 'results/*.html'])
    _rsync(h, f'{run}/inputs/', f'{h.ssh_host}:{rd}/run/inputs/')
    _rsync(h, str(spec), f'{h.ssh_host}:{rd}/run/shards/')
    if 'd2' in needs:      # public data (CC BY 4.0), code of the D2 authors (MIT): fine on a rented box
        _ssh(h, 'mkdir -p /root/.cache/hydroid-data/d2_marinarium/raw/repo')
        _rsync(h, f'{D2_REPO}/', f'{h.ssh_host}:/root/.cache/hydroid-data/d2_marinarium/raw/repo/',
               ['--exclude', 'media', '--exclude', '*.mp4'], timeout=7200)
    for key, local, remote in (('osl', OSL_DATA, REMOTE_DATA + '/osl/repo/dataset'),
                               ('d1', D1_DATA, REMOTE_DATA + '/d1_dfki_genoa/raw/extracted/rov_tether_dataset_v1.2')):
        if key in needs:       # third-party / public data sets (not owner data): fine on a rented box
            _ssh(h, f'mkdir -p {remote}')           # (no spaces in the roots; run folders inside may have them)
            _rsync(h, f'{local}/', f'{h.ssh_host}:{remote}/', timeout=7200)
    if 'boat_bags' in needs:    # owner's November bags (Liam 12-06: OK on a rented box, deleted after; never committed)
        stage_bags(h, run)
        _ssh(h, f'ln -sfn {BAG_REMOTE} {rd}/run/bagdata')
    cmd = (f'cd {rd}/src || exit 1; setsid nohup env CRANE_ML=/workspace/crane_ml JAX_PLATFORMS=cpu {REMOTE_PY} -m bench.final '
           f'shard --spec {rd}/run/shards/{Path(spec).name} --run-dir {rd}/run --max-procs {h.procs} '
           f'--mem-gb {h.mem_gb} --python {REMOTE_PY} > {rd}/run/shard_{h.name}.log 2>&1 < /dev/null & echo $!')
    return _ssh(h, cmd).strip()


def pull_remote(h, run, label):
    rd = remote_dir(label)
    keep = ['--include', '/real/', '--include', '/real/bb_*/', '--include', '/real/bb_*/*.csv',
            '--include', '/real/bb_*/*.json', '--exclude', '/real/**']      # bag splits: score tables only, no caches
    _rsync(h, f'{h.ssh_host}:{rd}/run/', f'{run}/', [*keep, '--exclude', '/bagdata', '--exclude', '/shards',
                                                     '--exclude', '/inputs', '--exclude', '*.pkl', '--exclude', '/jaxcache',
                                                     '--exclude', '/tmp', '--exclude', '/runs'])


def stage_bags(h, run):
    """Copy the November bag days to the box (incremental: a pre-staged copy is only checked). ~5.7 GB, ~35 min."""
    _ssh(h, f'mkdir -p {BAG_REMOTE}')
    t = time.time()
    for d in BAG_DAYS:
        _rsync(h, f'{BOAT_BAGS}/{d}', f'{h.ssh_host}:{BAG_REMOTE}/', timeout=4 * 3600)
    _owner_log(run, f'staged {BOAT_BAGS}/{{{",".join(BAG_DAYS)}}} on {h.name}:{BAG_REMOTE} ({time.time() - t:.0f} s)')


def _owner_log(run, msg):
    with open(Path(run) / 'owner_data.log', 'a') as f:
        f.write(f'[{_utc()}] {msg}\n')
    print(msg, flush=True)


def cleanup_remote(run, force=False, keep_staged=None):
    """Delete owner bag data on every rented box of the run (raw bag copy, bag caches, bag-derived outputs, temp files)
    after a final pull; logged to <run>/owner_data.log and the manifest. Skips a box whose shard still runs. The staged
    bag copy (BAG_REMOTE) is kept after dev runs (for the final run) and always removed after a final-set run."""
    run = Path(run)
    hosts, man = _hosts_of(run)
    keep = (man.get('set') != 'final') if keep_staged is None else keep_staged
    rd = remote_dir(man['label'])
    done = []
    for h in hosts:
        if not h.remote or not man['jobs'].get(h.name):
            continue
        st = run / f'shard_{h.name}.state.json'
        if not force and not (st.exists() and json.loads(st.read_text()).get('complete')):
            _owner_log(run, f'cleanup {h.name}: SKIPPED, shard not complete (run `cleanup --force` after `kill`)')
            continue
        pull_remote(h, run, man['label'])
        paths = [f'{rd}/run/{x}' for x in ('bagdata', 'real', 'out/bags', 'out/bands', 'tmp', 'runs')]
        paths += [] if keep else [BAG_REMOTE]
        _ssh(h, 'rm -rf ' + ' '.join(paths), timeout=600)
        scope = rd + ('' if keep else f' {BAG_REMOTE}')
        left = _ssh(h, f'ls -d {" ".join(paths)} 2>/dev/null; find {scope} \\( -name "*.mcap" -o -name "*.db3" '
                       f'-o -name "test_*.npz" -o -name "fit.npz" \\) -print 2>/dev/null | head', check=False).strip()
        ok = not left
        other = _ssh(h, f'ls -d {REMOTE_BASE}/*/run/bagdata {REMOTE_BASE}/*/run/real/bb_* 2>/dev/null; '
                        f'ls -d {BAG_REMOTE} 2>/dev/null', check=False).split()
        if other:
            _owner_log(run, f'note {h.name}: bag data of other runs / the staged copy still on the box: {other}')
        _owner_log(run, f'cleanup {h.name}: removed {" ".join(paths)}; ' + ('verified empty' if ok else f'LEFT: {left}')
                   + (f'; staged copy {BAG_REMOTE} KEPT for the final run (removed by its finish)'
                      if keep and BAG_REMOTE in other else '; no staged bag copy on this host' if keep else ''))
        done.append(dict(host=h.name, utc=_utc(), removed=paths, verified=ok, staged_kept=keep))
    man = json.loads((run / 'manifest.json').read_text())
    man.setdefault('cleanup', []).extend(done)
    (run / 'manifest.json').write_text(json.dumps(man, indent=1, default=str))
    return done


# ============================================================================================ run / status / finish
def run_cmd(a):
    user_opts = json.loads(a.opts or '{}')
    tag_ok = False
    if a.set == 'final' and not a.plan_only:
        check_final_cli(a, user_opts)
        tag_ok = check_final_allowed(a.commit, a.force)
    if a.set == 'final' and getattr(a, 'batch', None):
        benches = list(SETS['final']['batches'][a.batch])
    else:
        benches = [b for b in (a.only.split(',') if a.only else BENCHES) if b not in (a.skip or '').split(',')]
    opts = dict(user_opts)
    hosts = make_hosts(a.local_procs, a.local_mem, a.remote)
    opts['_hosts'] = [h.name for h in hosts if h.remote]
    timing = None
    for f in (a.timing.split(',') if a.timing else []):      # several timing.json: later files override earlier ones
        timing = {**(timing or {}), **json.loads(Path(f).read_text())}
    run = None
    if not a.plan_only:            # snapshot first: jobs are built from the snapshot (time_to_ready scenarios)
        sha = git('rev-parse', '--short', 'HEAD' if a.commit == 'WORKTREE' else f'{a.commit}^{{commit}}')
        label = a.label or (f'{"dry" if a.set == "dev" else "final"}-{sha}{"-dirty" if a.commit == "WORKTREE" else ""}'
                            f'-{time.strftime("%Y%m%dT%H%M", time.gmtime())}')
        run = RUNS_BASE / label
        (run / 'shards').mkdir(parents=True, exist_ok=True)
        prov = make_snapshot(a.commit, run / 'src')
        m1_tuning_from_results(run / 'src', run / 'inputs' / 'm1_tuning.json')
        opts['src'] = str(run / 'src')
        opts['_run'] = str(run)
        guard = write_guard(run, a.set, prov, tag_ok)
        # preliminary manifest: bench.generality's own guard (HYDROID_FINAL_RUN) reads set + source while the jobs
        # are built (lab/gen seed selection walks the fresh blocks)
        (run / 'manifest.json').write_text(json.dumps(dict(label=label, set=a.set, source=prov), default=str))
    jobs = build_jobs(a.set, a.quick, benches, opts)
    if a.set == 'final' and not a.plan_only and 'generality' in benches:
        if labgen_cells(opts.get('src'), int(SETS['final']['labgen'].get('n', 32)), opts.get('_run'))['provisional']:
            raise SystemExit('final run: the lab/gen seed selection is provisional (GEN.labgen_final_seeds failed)')
    asg = assign(jobs, hosts, timing, a.local_world)
    slow, load = slowdowns(hosts, a.local_load, a.remote_slow)
    txt, _ = plan_text(asg, hosts, timing, slow=slow)
    txt = (f'local load {load:.0f} on {os.cpu_count()} cores (--local-load), rented-box factor {a.remote_slow}; '
           f'timing {a.timing or "built-in estimates"}\n' + txt)
    print(txt, flush=True)
    if a.plan_only:
        return
    pu = planned_units(jobs, a.set)
    (run / 'planned_units.json').write_text(json.dumps(pu, indent=1, default=str))
    man = dict(label=label, set=a.set, quick=a.quick, benches=benches, opts=opts, source=prov, guard=guard,
               batch=getattr(a, 'batch', None), planned_units=pu,
               ttr_env=SETS[a.set].get('ttr', {}).get('env') or {k: v for k, v in os.environ.items()
                                                                  if k.startswith('TTR_')},
               labgen_cells=(labgen_cells(opts.get('src'), int(SETS[a.set]['labgen'].get('n', 32)), opts.get('_run'))
                             if (SETS[a.set].get('labgen') or {}).get('select') and 'generality' in benches else None),
               sets=SETS[a.set], quick_sizes=QUICK if a.quick else None, started_utc=_utc(),
               launcher_host=socket.gethostname(), hosts=[asdict(h) for h in hosts], n_boot=N_BOOT, level=0.95,
               plan=txt, jobs={hn: [j.name for j in js] for hn, js in asg.items()}, results=str(a.results or ''))
    (run / 'manifest.json').write_text(json.dumps(man, indent=1, default=str))
    print(f'run dir {run}', flush=True)
    for h in hosts:
        js = asg.get(h.name, [])
        if not js:
            continue
        spec = run / 'shards' / f'{h.name}.json'
        spec.write_text(json.dumps([asdict(j) for j in js], indent=1))
        launch(h, run, label, spec, js)
    if a.detach:
        print(f'detached; follow with: .venv/bin/python -m bench.final status --run-dir {run}')
        return
    wait_and_finish(run, a.poll, a.results)


def launch(h, run, label, spec, js):
    if h.remote:
        pid = launch_remote(h, run, label, spec, sorted({n for j in js for n in j.needs}))
        print(f'{h.name}: shard pid {pid} ({len(js)} jobs)', flush=True)
    else:
        log = open(run / f'shard_{h.name}.log', 'a')
        p = subprocess.Popen([LOCAL_PY, '-m', 'bench.final', 'shard', '--spec', str(spec), '--run-dir', str(run),
                              '--max-procs', str(h.procs), '--mem-gb', str(h.mem_gb), '--python', LOCAL_PY],
                             cwd=run / 'src', stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                             env=dict(os.environ, TMPDIR=str(SCRATCH / 'tmp')))
        print(f'local: shard pid {p.pid} ({len(js)} jobs)', flush=True)


def resume(run, refresh_src=False, hosts_only=None, rebuild=False, redo=()):
    """Relaunch the shards of an existing run (finished jobs are skipped). ``refresh_src`` re-copies the working tree
    into the snapshot: dry runs (WORKTREE) only. ``rebuild`` re-creates the job list with the current bench/final.py
    (same set, sizes and benches): changed jobs are updated in place, new jobs go to their dependency's host, else
    local (owner data) or the least loaded host; a job of a Job.group goes to its group's host."""
    run = Path(run)
    hosts, man = _hosts_of(run)
    if rebuild and man.get('set') == 'final':
        raise SystemExit('resume --rebuild is refused for a final run (the job list is fixed by the tag)')
    if refresh_src:
        if not man['source'].get('dirty'):
            raise SystemExit('--refresh-src is for WORKTREE dry runs only: a committed run keeps its commit')
        man['source'] = make_snapshot('WORKTREE', run / 'src')
        man.setdefault('refreshed_utc', []).append(_utc())
    if rebuild:
        jobs = {j.name: j for j in build_jobs(man['set'], man['quick'], man['benches'], dict(man['opts']))}
        where = {n: hn for hn, ns in man['jobs'].items() for n in ns}
        load = {h.name: len(man['jobs'].get(h.name, [])) / max(1, h.procs) for h in hosts}
        for n, j in jobs.items():
            if n in where:
                continue
            mates = [m for m, k in jobs.items() if j.group and k.group == j.group and m in where]
            if mates:                                # paired arms stay on their group's host
                where[n] = where[mates[0]]
            elif j.after and j.after[0] in where:
                where[n] = where[j.after[0]]
            elif j.where == 'local':
                where[n] = 'local'
            else:
                where[n] = min(load, key=load.get)
        man['jobs'] = {h.name: [n for n in jobs if where.get(n) == h.name] for h in hosts}
        for h in hosts:
            js = [jobs[n] for n in man['jobs'][h.name]]
            if js:
                (run / 'shards' / f'{h.name}.json').write_text(json.dumps([asdict(j) for j in js], indent=1))
    (run / 'manifest.json').write_text(json.dumps(man, indent=1, default=str))
    for n in redo:                                   # forget these jobs' results so the shard runs them again
        (run / 'status' / f'{n}.json').unlink(missing_ok=True)
        for h in hosts:
            if h.remote and n in man['jobs'].get(h.name, []):
                _ssh(h, f'rm -f {remote_dir(man["label"])}/run/status/{n}.json', check=False)
    for h in hosts:
        spec = run / 'shards' / f'{h.name}.json'
        if not spec.exists() or (hosts_only and h.name not in hosts_only):
            continue
        st = run / f'shard_{h.name}.state.json'
        if st.exists() and not json.loads(st.read_text()).get('complete') and time.time() - \
                json.loads(st.read_text()).get('t', 0) < 60:
            print(f'{h.name}: shard still running (state updated < 60 s ago); not relaunched')
            continue
        js = [Job(**d) for d in json.loads(spec.read_text())]
        if st.exists():
            st.unlink()
        launch(h, run, man['label'], spec, js)


def _utc():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def _hosts_of(run):
    man = json.loads((Path(run) / 'manifest.json').read_text())
    return [Host(**h) for h in man['hosts']], man


def status(run, pull=True, quiet=False):
    run = Path(run)
    hosts, man = _hosts_of(run)
    complete = True
    lines = []
    for h in hosts:
        if not man['jobs'].get(h.name):
            continue
        if h.remote and pull:
            try:
                pull_remote(h, run, man['label'])
            except Exception as e:                                     # noqa: BLE001
                lines.append(f'{h.name}: pull failed {e}')
        sf = run / f'shard_{h.name}.state.json'
        st = json.loads(sf.read_text()) if sf.exists() else {}
        fin = st.get('finished', {})
        bad = [k for k, v in fin.items() if v != 0]
        complete &= bool(st.get('complete'))
        lines.append(f'{h.name}: {len(fin)}/{len(man["jobs"][h.name])} done, running {st.get("running", "?")}, '
                     f'failed {bad}' + (' COMPLETE' if st.get('complete') else ''))
    if not quiet:
        print(f'[{_utc()}] ' + '\n  '.join(lines), flush=True)
    return complete


def wait_and_finish(run, poll, results):
    while not status(run):
        time.sleep(poll)
    finish(run, results)


# job kinds whose per-unit work --quick reduces (fewer iterations / trials / methods): their quick timings are not used
QUICK_SHRINKS = {'bags', 'owner_boat', 'owner_boat_pem', 'epsilon', 'd2', 'bands', 'ttr', 'osl', 'd1', 'm1/rov_fig8_fast/A',
                 'm1/auv_depth_steps/A'}


def write_timing(run):
    """Per job kind: CPU seconds per unit (median over jobs), from the status files (load-independent; the plan
    multiplies by each host's slowdown)."""
    per = {}
    quick = json.loads((Path(run) / 'manifest.json').read_text()).get('quick')
    for f in (Path(run) / 'status').glob('*.json'):
        s = json.loads(f.read_text())
        if quick and (s['kind'].split('/')[0] in QUICK_SHRINKS or s['kind'] in QUICK_SHRINKS):
            continue                                 # --quick shrinks the work per unit here: not a full-size timing
        if s.get('rc') == 0 and s.get('wall_s'):
            c = s['cpu_s'] if s.get('cpu_s') else s['wall_s'] * s.get('procs', 1)    # older status files: wall x procs
            per.setdefault(s['kind'], []).append(c / max(s.get('units', 1), 1e-9))
    t = {k: float(np.median(v)) for k, v in per.items()}
    (Path(run) / 'timing.json').write_text(json.dumps(t, indent=1))
    return t


def group_hosts(run, man):
    """Paired arms in separate jobs share a Job.group and must have run on one host (sessions are bit-exact on one
    machine only): {'ok', 'split': {group: {job: host}}} from the status files."""
    jobs = build_jobs(man['set'], man['quick'], man['benches'], dict(man['opts']))
    split = {}
    for g in sorted({j.group for j in jobs if j.group}):
        hosts = {}
        for j in jobs:
            f = Path(run) / 'status' / f'{j.name}.json'
            if j.group == g and f.exists():
                hosts[j.name] = json.loads(f.read_text()).get('host')
        if len(set(hosts.values())) > 1:
            split[g] = hosts
    return dict(ok=not split, n_groups=len({j.group for j in jobs if j.group}), split=split)


def finish(run, results=None):
    run = Path(run)
    man = json.loads((run / 'manifest.json').read_text())
    res = Path(results or man.get('results') or run / 'results')
    if not res.is_absolute():
        res = ROOT / res
    res.mkdir(parents=True, exist_ok=True)
    timing = write_timing(run)
    gh = group_hosts(run, man)
    if not gh['ok']:
        print(f'ERROR paired jobs ran on different hosts (their sessions may differ): {gh["split"]}', flush=True)
    if (run / 'src' / 'bench' / 'final_tables.py').exists():    # tables with the snapshot's benches (schemas)
        r = subprocess.run([LOCAL_PY, '-m', 'bench.final', 'tables', '--run-dir', str(run), '--results', str(res)],
                           cwd=run / 'src', capture_output=True, text=True, env=dict(os.environ, TMPDIR=str(SCRATCH / 'tmp')))
        print(r.stdout[-4000:], r.stderr[-2000:], flush=True)
        try:
            notes = json.loads(r.stdout[r.stdout.rindex('\n['):])
        except ValueError:
            notes = [f'tables subprocess rc {r.returncode}: {r.stderr[-800:]}']
    else:
        from bench import final_tables as FT
        notes = FT.all_tables(run, res, n_boot=N_BOOT)
    src_ = man.get('source', {})
    man.update(commit=src_.get('commit'), dirty=bool(src_.get('dirty')), requested=src_.get('requested'),
               environment={f.stem: json.loads(f.read_text()) for f in sorted((run / 'env').glob('*.json'))})
    (res / 'manifest.json').write_text(json.dumps(man, indent=1, default=str))      # make_figs reads it (provenance)
    fig = figcheck(run, res)
    cleanup_remote(run)
    man = json.loads((run / 'manifest.json').read_text())
    man.update(commit=src_.get('commit'), dirty=bool(src_.get('dirty')), requested=src_.get('requested'),
               finished_utc=_utc(), timing=timing, tables=notes, figcheck=fig,
               environment={f.stem: json.loads(f.read_text()) for f in sorted((run / 'env').glob('*.json'))},
               paired_host_check=gh,
               job_status={f.stem: json.loads(f.read_text()) for f in sorted((run / 'status').glob('*.json'))})
    (run / 'manifest.json').write_text(json.dumps(man, indent=1, default=str))
    (res / 'manifest.json').write_text(json.dumps(man, indent=1, default=str))
    print(json.dumps(dict(results=str(res), figcheck=fig['ok'], failed=[k for k, v in man['job_status'].items()
                                                                       if v.get('rc') != 0]), indent=1))


def figcheck(run, res):
    """Run a copy of the snapshot's paper/make_figs.py on the outputs (PAPER_* redirects) inside <run>/figcheck."""
    run, res = Path(run), Path(res)
    d = run / 'figcheck'
    (d / 'paper').mkdir(parents=True, exist_ok=True)
    (d / 'results').mkdir(exist_ok=True)
    mk = run / 'src' / 'paper' / 'make_figs.py'
    if not mk.exists():
        return dict(ok=False, error='no paper/make_figs.py in the snapshot')
    (d / 'paper' / 'make_figs.py').write_text(mk.read_text())
    env = dict(os.environ, TMPDIR=str(SCRATCH / 'tmp'), MPLBACKEND='Agg')
    if 'PAPER_RESULTS' in mk.read_text():          # current make_figs: one results directory (+ its manifest.json)
        env['PAPER_RESULTS'] = str(res)
        for k in [k for k in env if k.startswith('PAPER_') and k != 'PAPER_RESULTS']:
            del env[k]
        r = subprocess.run([LOCAL_PY, str(d / 'paper' / 'make_figs.py')], cwd=d, env=env, capture_output=True,
                           text=True, timeout=900)
        warn = [ln for ln in (r.stdout + r.stderr).splitlines() if 'WARNING' in ln or 'no input' in ln
                or 'unexpected' in ln or 'unmapped' in ln]
        out = dict(ok=r.returncode == 0, rc=r.returncode, results=str(res), notes=warn, stdout=r.stdout[-3000:],
                   stderr=r.stderr[-6000:], figures=str(d / 'paper' / 'figures'))
        (run / 'figcheck.json').write_text(json.dumps(out, indent=1))
        print(('make_figs OK' if out['ok'] else 'make_figs FAILED') + ' (PAPER_RESULTS)\n' + '\n'.join(warn)
              + '\n' + r.stderr[-2500:], flush=True)
        return out
    redirect = {'PAPER_BAGS_A': 'bb_28_heldout.csv', 'PAPER_BAGS_B': 'bb_27_heldout.csv',
                'PAPER_COVERAGE': 'band_coverage_bb_28.csv', 'PAPER_GENERALITY_V1': 'generality.csv',
                'PAPER_GENERALITY_V2': 'generality_v2_empty.csv', 'PAPER_DETECTION': 'detection.csv',
                'PAPER_D2': 'd2_baselines.csv'}
    if (res / 'generality.csv').exists():
        hdr = open(res / 'generality.csv').readline()
        (res / 'generality_v2_empty.csv').write_text(hdr)
    for k, v in redirect.items():
        env[k] = str(res / v) if (res / v).exists() else str(run / 'src' / 'results' / '__missing__' / v)
    missing = [v for v in redirect.values() if not (res / v).exists()]
    r = subprocess.run([LOCAL_PY, str(d / 'paper' / 'make_figs.py')], cwd=d, env=env, capture_output=True, text=True,
                       timeout=900)
    out = dict(ok=r.returncode == 0, rc=r.returncode, missing_inputs=missing, redirects={k: env[k] for k in redirect},
               stdout=r.stdout[-3000:], stderr=r.stderr[-3000:], figures=str(d / 'paper' / 'figures'))
    (run / 'figcheck.json').write_text(json.dumps(out, indent=1))
    print(('make_figs OK' if out['ok'] else 'make_figs FAILED') + f' (missing inputs: {missing})\n' + r.stdout[-1500:]
          + r.stderr[-1500:], flush=True)
    return out


def kill(run):
    run = Path(run)
    hosts, man = _hosts_of(run)
    for h in hosts:
        if not man['jobs'].get(h.name):
            continue
        if h.remote:
            rd = remote_dir(man['label'])
            print(h.name, _ssh(h, f'for f in {rd}/run/shard_*.pgid; do [ -f "$f" ] && kill -TERM -- -$(cat "$f") '
                                  f'&& echo killed $(cat "$f"); done; true', check=False))
        else:
            for f in run.glob('shard_local*.pgid'):
                try:
                    os.killpg(int(f.read_text()), signal.SIGTERM)
                    print('local killed', f.read_text())
                except ProcessLookupError:
                    pass


# ============================================================================================ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('run', 'plan'):
        p = sub.add_parser(name)
        p.add_argument('--set', choices=list(SETS), required=True)
        p.add_argument('--quick', action='store_true', help='dry-run sizes (fewer units; real-data fits lightened)')
        p.add_argument('--commit', default='WORKTREE', help="git commit/tag, or WORKTREE (dry runs only)")
        p.add_argument('--only', default=None, help='comma list of ' + ','.join(BENCHES))
        p.add_argument('--skip', default=None)
        p.add_argument('--remote', default='', help="e.g. box2=8,box3=8 (hosts from ~/.cache/hydroid-scratch/remote*.sh)")
        p.add_argument('--local-procs', type=int, default=4)
        p.add_argument('--local-mem', type=float, default=6.0, help='GB of claimed memory for local jobs')
        p.add_argument('--local-world', action='store_true', help='also put world/public jobs on this machine')
        p.add_argument('--timing', default=None, help='timing.json of earlier runs, comma list (per-unit CPU seconds)')
        p.add_argument('--local-load', type=float, default=None,
                       help='plan for this load average from other projects (default: current 15-min load)')
        p.add_argument('--remote-slow', type=float, default=1.25, help='wall/CPU factor on the rented boxes')
        p.add_argument('--opts', default=None, help='json overrides, e.g. {"det_procs": 8, "d2_where": "local"}')
        p.add_argument('--results', default=None, help='output dir for the tables (default <run>/results)')
        p.add_argument('--label', default=None)
        p.add_argument('--force', action='store_true')
        p.add_argument('--batch', default=None, help='final set: the frozen batch to run (main | ttr)')
        p.add_argument('--detach', action='store_true')
        p.add_argument('--poll', type=float, default=120)
        p.set_defaults(plan_only=name == 'plan')
    p = sub.add_parser('shard')
    p.add_argument('--spec', required=True)
    p.add_argument('--run-dir', required=True)
    p.add_argument('--max-procs', type=int, default=4)
    p.add_argument('--mem-gb', type=float, default=6.0)
    p.add_argument('--python', default=sys.executable)
    p = sub.add_parser('resume')
    p.add_argument('--run-dir', required=True)
    p.add_argument('--refresh-src', action='store_true')
    p.add_argument('--hosts', default=None)
    p.add_argument('--rebuild', action='store_true', help='re-create the job list with the current code')
    p.add_argument('--redo', default='', help='comma list of job names to run again')
    p = sub.add_parser('stage-bags', help='copy the November bags to a box ahead of the run (logged to --log-dir)')
    p.add_argument('--remote', required=True, help='e.g. box2')
    p.add_argument('--log-dir', default=str(RUNS_BASE))
    p = sub.add_parser('cleanup', help='delete owner bag data on the rented boxes (also run by finish)')
    p.add_argument('--run-dir', required=True)
    p.add_argument('--force', action='store_true', help='even if a shard is not marked complete (after kill)')
    p.add_argument('--purge-staged', action='store_true', help='also remove the staged bag copy after a dev run')
    for name in ('status', 'finish', 'kill', 'wait'):
        p = sub.add_parser(name)
        p.add_argument('--run-dir', required=True)
        p.add_argument('--results', default=None)
        p.add_argument('--poll', type=float, default=120)
    p = sub.add_parser('x', help='job entry points (wrappers around the benches; see bench/final_jobs.py)')
    p.add_argument('rest', nargs=argparse.REMAINDER)
    p = sub.add_parser('tables')
    p.add_argument('--run-dir', required=True)
    p.add_argument('--results', default=None)
    p = sub.add_parser('figcheck')
    p.add_argument('--run-dir', required=True)
    p.add_argument('--results', required=True)
    a = ap.parse_args(argv)
    if a.cmd in ('run', 'plan'):
        run_cmd(a)
    elif a.cmd == 'shard':
        shard(a.spec, a.run_dir, a.max_procs, a.mem_gb, a.python)
    elif a.cmd == 'resume':
        resume(a.run_dir, a.refresh_src, a.hosts.split(',') if a.hosts else None, a.rebuild,
               [x for x in a.redo.split(',') if x])
    elif a.cmd == 'status':
        status(a.run_dir)
    elif a.cmd == 'wait':
        wait_and_finish(a.run_dir, a.poll, a.results)
    elif a.cmd == 'finish':
        status(a.run_dir)
        finish(a.run_dir, a.results)
    elif a.cmd == 'stage-bags':
        for h in make_hosts(1, 1, a.remote)[1:]:
            stage_bags(h, a.log_dir)
    elif a.cmd == 'cleanup':
        print(json.dumps(cleanup_remote(a.run_dir, a.force, False if a.purge_staged else None), indent=1))
    elif a.cmd == 'kill':
        kill(a.run_dir)
    elif a.cmd == 'x':
        from bench import final_jobs as FJ
        FJ.main(a.rest)
    elif a.cmd == 'tables':
        from bench import final_tables as FT
        res = Path(a.results or Path(a.run_dir) / 'results')
        res.mkdir(parents=True, exist_ok=True)
        print(json.dumps(FT.all_tables(Path(a.run_dir), res, n_boot=N_BOOT), indent=1, default=str))
    elif a.cmd == 'figcheck':
        figcheck(a.run_dir, a.results)


if __name__ == '__main__':
    main()
