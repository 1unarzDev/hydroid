"""Generality benchmark: the product's fits on many generated vehicle configurations (world/generate.py).

Owner: "keep in mind the generalization aspect, so testing heavily on numerous configurations of thrusters and body
for the highly general method is key". Per configuration (family x layout x thruster classes x faults x description
errors, drawn from one seed):

  1. two world sessions on the TRUE plant (world.plant + world.logs: real sensor suites, clocks, team EKF, battery,
     unit spread, hidden faults, light wind / tether): a FIT session (300 s of per-thruster random holds, the
     pem_world excitation) and a held-out TEST session (180 s of body-axis "pilot" commands: different seed, different
     excitation). In both an operator keeps the vehicle off the walls and (submerged) at depth; that supervisor
     acts on the true pose plus 5 cm / 0.05 rad noise sampled at 20 Hz (a pilot watching the vehicle) and also
     counter-steers spins faster than min(1, 1.5/L) rad/s: it shapes the excitation only, the tool never sees it.
  2. the product's setup check (hydroid.check.thrusters) on the fit log, and the description corrected the way a
     team would act on its verdicts (reversed -> flip the axis and swap kf/kr; permuted -> re-slot); dead, derated
     and misoriented are left to the fit;
  3. fits on the fit log: EE (hydroid.est.fit, product defaults) on the raw and on the corrected description; PEM
     (hydroid.est.pem.fit, the bench/pem_world.py settings: multistep h = 6 s with b = 0, speed terms on, 80 iters,
     warm started from the corrected EE fit) on the corrected description;
  4. free-run prediction on the TEST log from the team-odometry state every 5 s: displacement error vs world truth
     at 1/3/10 s (3-D for submerged, horizontal for ASVs), yaw error, depth error. References: zero (hold), const
     velocity, nominal (the description's prior card, no data).

    python -m bench.generality one --seed 1000                 # one configuration -> OUT/cfg_1000.json
    python -m bench.generality run --seeds 1000-1035 --jobs 12  # many, one process each (timeout per config)
    python -m bench.generality report                           # results/generality.csv + results/generality.md

Seeds: 0-99 dev (used while building the generator and this bench), 1000+ benchmark (never looked at before the
run). Truth is read only by the scorer and the excitation supervisor.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get('HYDROID_GEN_OUT', '~/.cache/hydroid-runs/2026-12/generality')).expanduser()
HORIZONS = (1.0, 3.0, 10.0)
MODELS = ('zero', 'const_vel', 'nominal', 'ee_raw', 'ee', 'pem', 'truth')
FIT_S, TEST_S = 300.0, 180.0
GEN_VERSION = 2                    # world.generate version (env HYDROID_GEN_VERSION; the first run 1000-1035 used 1)
PEM_KW = dict(maxiter=80, multistep=dict(h=6.0, b='zero'), card_kw=dict(speed_terms=True), use_imu=True,
              use_acc=True)


# ============================================================================================ lab/gen vehicles
# lab/gen grammar vehicles (world/from_labgen.py) run through the same benchmark under integer configuration ids
#   id = LABGEN_ID0 + slot x LABGEN_SLOT + labgen seed,  slot: rov 1, torpedo 2, mono 3, multi 4, sphere 5, glider 6,
#   workclass 7, named vehicle j (lab/gen/named.py NAMED order) 10 + j (seed = instance seed),
# so run_one / score / the final-run job plumbing take them unchanged (e.g. sphere seed 7,000,003 -> 1,057,000,003).
# Declared lab/gen seed blocks (docs/BENCHMARKS.md, 12-07):
#   dev     0-999 for every family and named vehicle (dry runs, looked at);
#   fresh   core families 6,000,000-6,000,999 with family = FAMILIES[seed % 4],
#           UNSEEN families 7,000,000-7,000,999 with family = UNSEEN[seed % 3],
#           named vehicles: every vehicle, instance seeds 6,000,000-6,000,999 (one design each; the instance seed
#           draws faults, description errors, ESC spread and sessions; the final set uses 6,000,000).
# Final selection (labgen_final_seeds): per family, walk its block in seed order; the first 32 THRUSTER-steered
# designs are the primary H1 cell; fin-steered designs met on the way (stern torpedo / glider: PEM 'unsupported')
# are run and reported as a separate cell.
# lab/gen/export.py's own ranges (DEV_SEED0 2,000,000+, TEST 5,000,000-5,999,999) are outside every block here.
# Fresh seeds run only inside a final run (HYDROID_FINAL_RUN manifest set 'final' from a clean snapshot, which
# bench/final.py makes only after the method tag) or with HYDROID_LABGEN_SET=final in a checkout that contains the
# method tag; a final job asking for any seed outside its fresh block raises before any vehicle is built.
LABGEN_ID0, LABGEN_SLOT = 1_000_000_000, 10_000_000
LABGEN_SLOTS = {'rov': 1, 'torpedo': 2, 'mono': 3, 'multi': 4, 'sphere': 5, 'glider': 6, 'workclass': 7}
LABGEN_NAMED_SLOT0 = 10
LABGEN_DEV = (0, 999)
LABGEN_FRESH_CORE = (6_000_000, 6_000_999)
LABGEN_FRESH_UNSEEN = (7_000_000, 7_000_999)
LABGEN_FRESH_NAMED = (6_000_000, 6_000_999)
LABGEN_CORE = ('rov', 'torpedo', 'mono', 'multi')
LABGEN_UNSEEN = ('sphere', 'glider', 'workclass')
LABGEN_TETHERED = {'rov': True, 'workclass': True, 'named:bluerov2_heavy': True}
METHOD_TAG = 'paper-method-v1'


def _named_list():
    from lab.gen import named
    return list(named.NAMED)


def labgen_id(family, seed, name=None):
    """Configuration id of a lab/gen vehicle (see the block comment)."""
    seed = int(seed)
    if not 0 <= seed < LABGEN_SLOT:
        raise ValueError(f'lab/gen seed {seed} out of range')
    if family == 'named':
        slot = LABGEN_NAMED_SLOT0 + _named_list().index(name)
    else:
        slot = LABGEN_SLOTS[family]
    return LABGEN_ID0 + slot * LABGEN_SLOT + seed


def is_labgen(cid):
    return int(cid) >= LABGEN_ID0


def parse_labgen(cid):
    """(family, lab/gen seed, named vehicle or None) of a configuration id."""
    k, seed = divmod(int(cid) - LABGEN_ID0, LABGEN_SLOT)
    if k >= LABGEN_NAMED_SLOT0:
        return 'named', seed, _named_list()[k - LABGEN_NAMED_SLOT0]
    fam = {v: f for f, v in LABGEN_SLOTS.items()}.get(k)
    if fam is None:
        raise ValueError(f'config id {cid}: no lab/gen family slot {k}')
    return fam, seed, None


def labgen_block(family, seed):
    """'dev', 'fresh' or None (undeclared) for a lab/gen (family, seed)."""
    seed = int(seed)
    if LABGEN_DEV[0] <= seed <= LABGEN_DEV[1]:
        return 'dev'
    if family in LABGEN_CORE and LABGEN_FRESH_CORE[0] <= seed <= LABGEN_FRESH_CORE[1] \
            and LABGEN_CORE[seed % 4] == family:
        return 'fresh'
    if family in LABGEN_UNSEEN and LABGEN_FRESH_UNSEEN[0] <= seed <= LABGEN_FRESH_UNSEEN[1] \
            and LABGEN_UNSEEN[seed % 3] == family:
        return 'fresh'
    if family == 'named' and LABGEN_FRESH_NAMED[0] <= seed <= LABGEN_FRESH_NAMED[1]:
        return 'fresh'
    return None


def labgen_fresh_ids():
    """{'core': [...], 'unseen': [...], 'named': [...]}: configuration ids of EVERY seed of the fresh blocks (the final
    set is a prefix per family: labgen_final_seeds)."""
    core = [labgen_id(LABGEN_CORE[s % 4], s) for s in range(LABGEN_FRESH_CORE[0], LABGEN_FRESH_CORE[1] + 1)]
    uns = [labgen_id(LABGEN_UNSEEN[s % 3], s) for s in range(LABGEN_FRESH_UNSEEN[0], LABGEN_FRESH_UNSEEN[1] + 1)]
    return dict(core=core, unseen=uns, named=[labgen_id('named', LABGEN_FRESH_NAMED[0], n) for n in _named_list()])


def labgen_family_of(seed):
    """Family of a bare lab/gen seed: FAMILIES[seed % 4] in the dev block (0-999) and the fresh core block,
    UNSEEN[seed % 3] in the fresh UNSEEN block; dev UNSEEN vehicles need an explicit family (or a configuration id)."""
    seed = int(seed)
    if LABGEN_FRESH_UNSEEN[0] <= seed <= LABGEN_FRESH_UNSEEN[1]:
        return LABGEN_UNSEEN[seed % 3]
    if LABGEN_DEV[0] <= seed <= LABGEN_DEV[1] or LABGEN_FRESH_CORE[0] <= seed <= LABGEN_FRESH_CORE[1]:
        return LABGEN_CORE[seed % 4]
    raise SeedBlockError(f'lab/gen seed {seed} is in no declared block (dev {LABGEN_DEV}, fresh core '
                         f'{LABGEN_FRESH_CORE}, unseen {LABGEN_FRESH_UNSEEN})')


def named_key(v):
    """(vehicle, instance seed) of a named lab/gen configuration 'name' or 'name:instance'. Without an instance: the
    first fresh instance (6,000,000) inside a final run, else dev instance 0."""
    v = str(v)
    nm, _, inst = v.partition(':')
    if nm not in _named_list():
        raise ValueError(f'{nm!r} is not a lab/gen/named.py vehicle ({_named_list()})')
    if inst:
        return nm, int(inst)
    return nm, (LABGEN_FRESH_NAMED[0] if run_context()[0] == 'final' else LABGEN_DEV[0])


def labgen_steering(family, seed, name=None):
    """'fin_steered' (control surfaces: world servos) or 'thruster_steered' of a lab/gen draw (design only)."""
    from world import from_labgen as FL
    d, _, _, _ = FL._design(family, seed, name)
    return 'fin_steered' if FL.fin_steered(d) else 'thruster_steered'


def labgen_final_seeds(family, n=32, block=None, context=None):
    """The final set's lab/gen seeds of one family: walk the family's fresh block in seed order (core: seed % 4,
    UNSEEN: seed % 3) and return {'primary': first ``n`` thruster-steered seeds, 'fin_steered': the fin-steered seeds
    met on the way}. Classifying needs the design (geometry only, no session), so the method-tag guard applies.
    ``block`` / ``context``: test hooks (a dev block, an explicit run context)."""
    if family in LABGEN_CORE:
        lo, hi = block or LABGEN_FRESH_CORE
        fams, mod = LABGEN_CORE, 4
    elif family in LABGEN_UNSEEN:
        lo, hi = block or LABGEN_FRESH_UNSEEN
        fams, mod = LABGEN_UNSEEN, 3
    else:
        raise ValueError(f'lab/gen family {family!r}')
    prim, fin = [], []
    for seed in range(lo, hi + 1):
        if fams[seed % mod] != family:
            continue
        if block is None:
            check_labgen(family, seed, context=context)
        (prim if labgen_steering(family, seed) == 'thruster_steered' else fin).append(seed)
        if len(prim) >= n:
            break
    if len(prim) < n:
        raise SeedBlockError(f'{family}: only {len(prim)} thruster-steered designs in its block ({lo}-{hi})')
    return dict(primary=prim, fin_steered=fin)


STEERING = {'fin_steered': 'fin', 'thruster_steered': 'thruster'}


def steering_of(cfg):
    """'fin' (actuated control surfaces: world servos) or 'thruster', for any configuration (world/generate or
    lab/gen). Passive fins (lab/gen hover designs) do not count."""
    if cfg.labgen is not None:
        return STEERING[cfg.gen['steering']]
    return 'fin' if len(cfg.veh.servos) else 'thruster'


def run_context():
    """('final' | 'dev', method tag present?) of this process: a bench/final.py run (HYDROID_FINAL_RUN manifest) or
    an interactive one (HYDROID_LABGEN_SET, git tag in this checkout)."""
    run = os.environ.get('HYDROID_FINAL_RUN')
    g = Path(run) / 'inputs' / 'final_guard.json' if run else None
    if g is not None and g.exists() and not (Path(run) / 'manifest.json').exists():   # on a rented box (12-07 fix)
        gd = json.loads(g.read_text())
        final = gd.get('set') == 'final'
        return ('final' if final else 'dev'), bool(final and not gd.get('dirty', True) and gd.get('tag_ok'))
    if run and (Path(run) / 'manifest.json').exists():
        man = json.loads((Path(run) / 'manifest.json').read_text())
        final = man.get('set') == 'final'
        src = man.get('source') or {}
        return ('final' if final else 'dev'), bool(final and not src.get('dirty', True))
    ctx = 'final' if os.environ.get('HYDROID_LABGEN_SET') == 'final' else 'dev'
    import subprocess
    try:
        tag = subprocess.run(['git', 'rev-parse', '-q', '--verify', f'{METHOD_TAG}^{{commit}}'], cwd=ROOT,
                             capture_output=True, text=True)
        ok = tag.returncode == 0 and subprocess.run(['git', 'merge-base', '--is-ancestor', tag.stdout.strip(), 'HEAD'],
                                                    cwd=ROOT, capture_output=True).returncode == 0
    except OSError:
        ok = False
    return ctx, ok


class SeedBlockError(RuntimeError):
    pass


def check_labgen(family, seed, name=None, context=None):
    """Raise SeedBlockError unless (family, seed) is in a declared block allowed in this context: dev seeds only
    outside final runs; fresh seeds only in a final run after the method tag; nothing undeclared."""
    blk = labgen_block(family, seed)
    ctx, tag_ok = context or run_context()
    if blk is None:
        raise SeedBlockError(f'lab/gen {family}{":" + name if name else ""} seed {seed} is in no declared block '
                             f'(dev {LABGEN_DEV}, fresh core {LABGEN_FRESH_CORE} seed%4, unseen {LABGEN_FRESH_UNSEEN} '
                             f'seed%3, named {LABGEN_FRESH_NAMED})')
    if ctx == 'final' and blk != 'fresh':
        raise SeedBlockError(f'final-set job asked for lab/gen {family} seed {seed} outside its fresh block')
    if blk == 'fresh' and ctx != 'final':
        raise SeedBlockError(f'lab/gen {family} seed {seed} is a FRESH seed: only a final-set job may run it')
    if blk == 'fresh' and not tag_ok:
        raise SeedBlockError(f'lab/gen fresh seed {seed}: the method tag {METHOD_TAG} is not in this source yet')
    return blk


def labgen_pool(prof):
    """Venue of a lab/gen vehicle: world/generate.py's rule (ASV basin above 1.2 m, else pool18; torpedo basin; frame
    tank below 0.6 m, else pool18), and an open-water 'harbor' (120 x 80 x 8 m, ASSUMED: a sheltered marina basin) for
    vehicles that do not fit them (length > 2.5 m, or a frame taller than 1.2 m / longer than 1.6 m: work-class)."""
    from world import pool as WPO
    gen = prof['generator']
    L, H = float(gen['extent'][0]), float(gen['extent'][2])
    gt = gen['gtype']
    if L > 2.5 or (gt == 'parts' and (L > 1.6 or H > 1.2)):
        return WPO.rect('harbor', 120.0, 80.0, 8.0)
    if gt == 'hull':
        return WPO.preset('basin' if L > 1.2 else 'pool18')
    if gt == 'rev':
        return WPO.preset('basin')
    return WPO.preset('tank' if L < 0.6 else 'pool18')


# ============================================================================================ configuration
def pool_for(prof):
    """Venue by family and size (REALITY §1 venues; ITTC tank length >= 15 x model length where it fits)."""
    from world import pool as WPO
    gen = prof['generator']
    L = gen['extent'][0]
    if gen.get('source') == 'labgen':
        return labgen_pool(prof)
    if gen['family'] in ('cat_asv', 'mono_asv'):
        return WPO.preset('basin' if L > 1.2 else 'pool18')
    if gen['family'] == 'torpedo_auv':
        return WPO.preset('basin')
    return WPO.preset('tank' if L < 0.6 else 'pool18')


def suite_for(prof):
    """ASVs: the owner-boat suite (IMU, lidar odometry, compass, GNSS -> 2-D EKF). Submerged: the Epsilon suite (IMU,
    pressure, 10 Hz mocap with gaps -> EKF)."""
    from world import logs as WL
    return WL.owner_boat(optical=False) if not prof['generator']['submerged'] else WL.epsilon()


def env_for(prof, pool, seed):
    """Light disturbances: ASV wind 0-2 m/s with gusts (Fossen 2011 §10.1 model in world.pool); ROV tether to the
    deck at the nearest short wall with probability 0.5 (von Benzon 2022 tether)."""
    from world import pool as WPO
    g = np.random.default_rng([int(seed), 5])
    gen = prof['generator']
    if not gen['submerged']:
        V = float(g.uniform(0.0, 2.0))
        return WPO.Env(wind_mean=V, wind_dir=float(g.uniform(-np.pi, np.pi)), wind_gust_sd=0.3 * V)
    if (gen['family'] in ('rov_small', 'rov_work') or LABGEN_TETHERED.get(gen['family'], False)) and g.random() < 0.5:
        lo, hi = pool.extent
        return WPO.Env(tether=WPO.Tether(anchor=(float(lo[0]), 0.5 * float(lo[1] + hi[1]), 0.0),
                                         length=float(hi[0] - lo[0])))
    return WPO.Env()


class Config:
    def __init__(self, seed, version=None, truth=None, knobs='all', overrides=None, source=None, family=None,
                 name=None):
        """``truth``: None/'fossen' (the default world truth) or 'indep' (world/indep.py independent-truth tier with
        ``knobs`` / ``overrides``); the vehicle draw, faults, description and sessions' seeds are the same.
        ``source='labgen'`` (with ``family`` and, for 'named', ``name``): a lab/gen grammar vehicle (world/from_labgen.py)
        whose lab/gen seed is ``seed``; the configuration id (``self.seed``, what run_one / the CSV / the session seeds
        use) is then labgen_id(family, seed, name). A plain integer id >= LABGEN_ID0 selects the same vehicle."""
        from world import generate as GN, vehicles as WV
        if source == 'labgen':
            seed = labgen_id(family or labgen_family_of(seed), seed)
        elif source == 'labgen_named':
            nm, inst = named_key(seed if name is None else f'{name}:{seed}')
            seed = labgen_id('named', inst, nm)
        elif source not in (None, 'world', 'generate'):
            raise ValueError(f'source {source!r}: world, labgen or labgen_named')
        self.seed = int(seed)
        self.version = int(version or os.environ.get('HYDROID_GEN_VERSION', GEN_VERSION))
        self.labgen = parse_labgen(self.seed) if is_labgen(self.seed) else None
        if self.labgen is not None:
            from world import from_labgen as FL
            fam, lseed, nm = self.labgen
            check_labgen(fam, lseed, nm)                 # declared seed blocks + method-tag guard, before any build
            self.prof = FL.profile(fam, lseed, name=nm)
        else:
            self.prof = GN.profile(seed, version=self.version)
        self.truth = truth or 'fossen'
        if self.truth == 'indep':
            GN.set_truth(self.prof, knobs, overrides)
        self.gen = self.prof['generator']
        self.veh = WV.from_profile(self.prof)
        self.pool = pool_for(self.prof)
        if self.labgen is not None:
            from world import from_labgen as FL
            self.spec = FL.description(self.prof, self.pool)
        else:
            self.spec = GN.description(self.prof, self.pool)
        self.summary = GN.summary(self.prof)
        self.sub = bool(self.gen['submerged'])
        self.fit_seed, self.test_seed = 10 * self.seed + 1, 10 * self.seed + 7

    def faults(self, session_seed, T):
        from world import generate as GN
        return GN.faults(self.prof, session_seed=session_seed, session_s=T)


# ============================================================================================ sessions
class Pilot:
    """Excitation + operator. ``style`` 'holds' (per-thruster random holds, as bench/pem_world.py) or 'pilot'
    (body-axis random holds through the description's allocation, yaw at 0.4 of the amplitude). The operator's wall return, depth hold and
    levelling go through the same allocation (the team's mixer from its description)."""

    def __init__(self, cfg, style, seed, amp):
        self.cfg, self.style, self.amp = cfg, style, amp
        self.g = np.random.default_rng([int(seed), 11])
        sp = cfg.spec
        self.n = sp.n
        self.A = sp.allocation()
        self.kf = np.array([t.kf for t in sp.thrusters])
        self.kr = np.array([t.kr for t in sp.thrusters])
        self.db = np.array([t.deadband for t in sp.thrusters])
        self.k = 0.5 * (self.kf + self.kr)
        self.Ap = np.linalg.pinv(self.A)
        self.m_eff = 1.6 * float(sp.mass)
        self.I_eff = 1.5 * np.diag(np.asarray(sp.inertia, float))
        self.auth = np.abs(self.A) @ self.k + 1e-9
        self.u = np.zeros(self.n)
        self.w = np.zeros(6)
        self.nsrv = cfg.veh.n_srv
        self.fins = np.zeros(self.nsrv)
        self.srv_max = np.array([s['max_rad'] for s in cfg.veh.servos]) if self.nsrv else np.zeros(0)
        self.srv_rpu = np.array([s['rad_per_us'] for s in cfg.veh.servos]) if self.nsrv else np.zeros(0)
        self.next_axis = np.zeros(6)
        self.zi = 0.0
        self.obs = None
        self.t_obs = -1.0
        L = float(cfg.gen['extent'][0])
        self.L = L
        self.margin = max(2.0, 3.0 * L)
        lo, hi = cfg.pool.extent
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)
        self.depth = float(cfg.pool.depth)
        self.z_set = float(np.clip(0.4 * self.depth, 0.6, 1.5)) if cfg.sub else 0.0
        self.prop_fwd = cfg.gen['layout'] in ('fins',) or cfg.gen['family'] == 'torpedo_auv' or (
            cfg.gen.get('gtype') == 'rev')                       # lab/gen bodies of revolution: unit 0 is the prop

    def observe(self, pl, t):
        """The operator's view: true pose + noise, refreshed at 20 Hz."""
        if t - self.t_obs >= 0.05 - 1e-9:
            st = pl.state
            from world.sensors import quat_to_R, R_to_rpy
            rpy = np.asarray(R_to_rpy(quat_to_R(np.asarray(st['q'])[None]))[0], float)
            self.obs = dict(pos=st['pos'] + self.g.normal(0, 0.05, 3), rpy=rpy + self.g.normal(0, 0.05, 3),
                            nu=st['nu'] + self.g.normal(0, 0.03, 6))
            self.t_obs = t
        return self.obs

    def supervisor(self, o):
        """Wrench (6,) body from desired accelerations x the description's mass/inertia (x1.6 / x1.5 for added mass):
        wall return, bow to the pool centre, spin limit, depth hold with integral and levelling (submerged). Low
        bandwidth (~1-2 rad/s), as a pilot or a team's slow hold loop."""
        w = np.zeros(6)
        p, rpy, nu = o['pos'], o['rpy'], o['nu']
        me, Ie = self.m_eff, self.I_eff
        psi = rpy[2]
        c, s = math.cos(psi), math.sin(psi)
        d_lo, d_hi = p[:2] - self.lo, self.hi - p[:2]
        f_n = np.zeros(2)
        for j in range(2):
            if d_lo[j] < self.margin:
                f_n[j] += (self.margin - d_lo[j]) / self.margin
            if d_hi[j] < self.margin:
                f_n[j] -= (self.margin - d_hi[j]) / self.margin
        near = np.abs(f_n) > 0
        vn = np.array([c * nu[0] - s * nu[1], s * nu[0] + c * nu[1]])
        a_n = np.where(near, 0.6 * f_n - 0.8 * vn, 0.0)              # m/s^2, world x/y
        ab = np.array([c * a_n[0] + s * a_n[1], -s * a_n[0] + c * a_n[1]])
        w[0] = np.clip(me * ab[0], -0.8 * self.auth[0], 0.8 * self.auth[0])
        w[1] = np.clip(me * ab[1], -0.8 * self.auth[1], 0.8 * self.auth[1])
        if np.any(near):                                         # turn the bow towards the pool centre
            cen = 0.5 * (self.lo + self.hi) - p[:2]
            e = math.atan2(cen[1], cen[0]) - psi
            e = (e + np.pi) % (2 * np.pi) - np.pi
            w[5] = Ie[2] * (1.0 * e - 1.6 * nu[5])
        r_max = min(1.0, 1.5 / self.L)                            # the pilot counter-steers fast spins
        if abs(nu[5]) > r_max:
            w[5] -= Ie[2] * 3.0 * math.copysign(abs(nu[5]) - r_max, nu[5])
        w[5] = np.clip(w[5], -0.8 * self.auth[5], 0.8 * self.auth[5])
        if self.cfg.sub:
            ez = self.z_set - p[2]
            self.zi = float(np.clip(self.zi + 0.3 * ez * 0.02, -0.4, 0.4))
            w[2] = np.clip(me * (1.0 * ez - 1.6 * nu[2] + self.zi), -0.9 * self.auth[2], 0.9 * self.auth[2])
            w[3] = np.clip(Ie[0] * (-4.0 * rpy[0] - 2.5 * nu[3]), -0.5 * self.auth[3], 0.5 * self.auth[3])
            w[4] = np.clip(Ie[1] * (-4.0 * rpy[1] - 2.5 * nu[4]), -0.5 * self.auth[4], 0.5 * self.auth[4])
        return w

    def command(self, pl, t, dt):
        o = self.observe(pl, t)
        g = self.g
        if self.style == 'holds':
            if g.random() < dt / 3.0:
                self.u = g.uniform(-self.amp, self.amp, self.n) * (g.random(self.n) < 0.7)
                if self.prop_fwd:
                    self.u[0] = abs(self.u[0]) if g.random() < 0.85 else self.u[0]
                if self.nsrv:
                    self.fins = g.uniform(-1, 1, self.nsrv) * self.srv_max
            T = self.u * np.where(self.u >= 0, self.kf, self.kr)
        else:
            for j in (0, 1, 5) + ((2,) if self.cfg.sub else ()):
                if t >= self.next_axis[j]:
                    self.w[j] = g.uniform(-self.amp, self.amp) * self.auth[j] * (g.random() < 0.7) * (
                        0.4 if j == 5 else 1.0)
                    if j == 0 and self.prop_fwd:
                        self.w[0] = abs(self.w[0])
                    self.next_axis[j] = t + g.uniform(2.0, 6.0)
            T = self.Ap @ self.w
            if self.nsrv:
                if t >= self.next_axis[3]:
                    self.fins = g.uniform(-1, 1, self.nsrv) * self.srv_max
                    self.next_axis[3] = t + g.uniform(2.0, 6.0)
        wf = self.supervisor(o)
        T = T + self.Ap @ wf
        fins = self.fins.copy()
        if self.nsrv:                                             # fins: steer off walls, hold depth by pitch
            if np.any(wf[:2] != 0):                               # a fin-steered vehicle turns away under way
                fins[0] = float(np.clip(-np.sign(wf[5]) * self.srv_max[0], -self.srv_max[0], self.srv_max[0]))
                T[0] = 0.4 * self.kf[0]
            th_set = float(np.clip(0.6 * (o['pos'][2] - self.z_set), -0.4, 0.4))
            fins[1] = float(np.clip(2.0 * (o['rpy'][1] - th_set) + 0.5 * o['nu'][4], -1, 1)) * self.srv_max[1]
        T = np.clip(T, -self.kr, self.kf)
        a = np.sign(T) * np.sqrt(np.abs(T) / np.where(T >= 0, self.kf, self.kr))     # the stack's a|a| inversion
        pwm = np.where(a > 0, 1500 + 400 * (self.db + a * (1 - self.db)),
                       np.where(a < 0, 1500 - 400 * (self.db - a * (1 - self.db)), 1500.0))
        pwm = np.rint(np.clip(pwm, 1100, 1900)).astype(int)
        if self.nsrv:
            pwm = np.concatenate([pwm, np.rint(1500 + fins / self.srv_rpu).astype(int)])
        return pwm


def session(cfg, T, seed, style):
    """(log, truth) of one world session. Thruster channels -> 'thrusters' (normalised); fin channels -> 'surfaces'
    (rad, the commanded angle the stack logs)."""
    from hydroid.log import Log, Stream
    from world import logs as WL, plant as WP
    poly = np.asarray(cfg.pool.poly, float)
    c = poly.mean(axis=0)
    z0 = float(np.clip(0.4 * cfg.pool.depth, 0.6, 1.5)) if cfg.sub else 0.0
    g = np.random.default_rng([int(seed), 3])
    pl = WP.Plant(cfg.veh, cfg.pool, faults=cfg.faults(seed, T), env=env_for(cfg.prof, cfg.pool, seed), seed=seed,
                  pos=(float(c[0]), float(c[1]), z0), rpy=(0.0, 0.0, float(g.uniform(-np.pi, np.pi))))
    amp = float(g.uniform(0.3, 0.6))
    pil = Pilot(cfg, style, seed, amp)
    dt, t, cmds = 0.02, 0.0, []
    while t < T:
        pwm = pil.command(pl, t, dt)
        pl.step(pwm, dt)
        cmds.append(dict(t=t, pwm=pwm.copy()))
        t += dt
    tr = pl.truth()
    log = WL.make_log(tr, cmds, suite_for(cfg.prof), seed=seed, pool=cfg.pool)
    n = cfg.veh.n_thr
    if cfg.veh.n_srv:
        th = log['thrusters']
        rpu = np.array([s['rad_per_us'] for s in cfg.veh.servos])
        st = dict(log.streams)
        st['thrusters'] = Stream(th.t, {'a': th['a'][:, :n], 't_rx': th['t_rx']})
        st['surfaces'] = Stream(th.t, {'a': th['a'][:, n:] * 400.0 * rpu, 't_rx': th['t_rx']})
        log = Log(log.meta, st)
    return log, tr, amp


# ============================================================================================ check -> description
def corrected_spec(spec, res):
    """The description after acting on the check's verdicts: reversed -> axis flipped (and the reverse/forward
    datasheet gains swapped: the propeller now runs its reverse curve forward); permuted -> each channel takes the
    geometry of the slot it was found to drive; dead -> datasheet gains x 1e-3 (the planar fit re-estimates per-thruster
    gains and finds ~0 anyway, but the decoupled vertical channel keeps the described gains: a dead vertical thruster
    left at its datasheet gain drove seed 1031's heave fit to zero damping and +21 N net force, 13-16 m depth error
    at 10 s; with the verdict applied, 2.2 m). Derated verdicts are left to the fit (check gains are confounded by
    description mass errors)."""
    import copy
    sp = copy.deepcopy(spec)
    thr = [copy.deepcopy(t) for t in spec.thrusters]
    acts = []
    for v in res.verdicts:
        i = v.index
        if v.verdict == 'reversed':
            t = thr[i]
            t.dir = -np.asarray(t.dir, float)
            t.kf, t.kr = t.kr, t.kf
            acts.append(f'flip{i}')
        elif v.verdict == 'permuted' and v.slot is not None and v.slot != i:
            src = spec.thrusters[v.slot]
            thr[i].pos, thr[i].dir = np.array(src.pos, float), np.array(src.dir, float)
            acts.append(f'slot{i}->{v.slot}')
        elif v.verdict == 'dead':
            thr[i].kf, thr[i].kr = thr[i].kf * 1e-3, thr[i].kr * 1e-3
            acts.append(f'dead{i}')
    sp.thrusters = thr
    return sp, acts


# ============================================================================================ models
class EE6:
    """bench.epsilon_scoring.Physical6 (the product's planar + decoupled vertical model as it integrates) plus the
    fitted control surfaces, if any (fin angles appended to the command columns)."""

    def __init__(self, ph, current, name, n_thr):
        from bench import epsilon_scoring as S
        self.base = S.Physical6(ph, current, name)
        self.name, self.n = name, n_thr
        if ph.surf is not None:
            base = self.base
            surf = ph.surf
            CL, CD = surf.columns()
            orig = base._deriv

            def deriv(x, a, orig=orig):
                d = orig(x, a[:, :n_thr])
                q = x[:, 6] * np.abs(x[:, 6])
                dl = a[:, n_thr:]
                W = (surf.cL * q[:, None] * dl) @ CL + (surf.cD * q[:, None] * dl * dl) @ CD
                nud = W[:, [0, 1, 5]] @ base.Minv.T
                d[:, [6, 7, 11]] += nud
                if ph.vertical is not None:
                    v = ph.vertical
                    d[:, 8] += W[:, 2] / v.m_w
                    d[:, 9] += W[:, 3] / v.I_p
                    d[:, 10] += W[:, 4] / v.I_q
                return d
            base._deriv = deriv

    def run(self, a_hist, dt, P, eta0, nu0):
        if self.base.ph.surf is None:
            a_hist = a_hist[:, :, :self.n]
        return self.base.run(a_hist, dt, P, eta0, nu0)


class CardRun:
    """A hydroid.model.six.Card free run (b = 0) on the 6-DOF batched interface: 6-DOF cards through
    bench.epsilon_scoring.Card (jax, vmapped); planar cards through hydroid.est.pem.simulate per window."""

    def __init__(self, card, spec, name):
        self.card, self.spec, self.name = card, spec, name
        self.n = spec.n
        if len(card.layout.dofs) == 6:
            from bench import epsilon_scoring as S
            self.c6 = S.Card(card, spec, name)
        else:
            self.c6 = None

    def run(self, a_hist, dt, P, eta0, nu0):
        a_hist = a_hist[:, :, :self.n]
        if self.c6 is not None:
            return self.c6.run(a_hist, dt, P, eta0, nu0)
        from hydroid.est import pem as PEM
        B, N, _ = a_hist.shape
        K = N - P
        out = np.full((B, K + 1, 6), np.nan)
        for b in range(B):
            e0 = np.array([eta0[b, 0], eta0[b, 1], eta0[b, 5]])
            n0 = np.array([nu0[b, 0], nu0[b, 1], nu0[b, 5]])
            try:
                E, _ = PEM.simulate(self.card, self.spec, a_hist[b], dt, e0, n0, hold_until=P)
            except Exception:
                continue
            E = E[P - 1:] if P >= 1 else E
            E = E[:K + 1]
            out[b, :len(E), 0], out[b, :len(E), 1], out[b, :len(E), 5] = E[:, 0], E[:, 1], E[:, 2]
            out[b, :len(E), 2] = eta0[b, 2]
            out[b, :len(E), 3:5] = 0.0
        return out


# ============================================================================================ scoring
def wrap(a):
    return (np.asarray(a, float) + np.pi) % (2 * np.pi) - np.pi


DIVERGED_FACTOR = 10.0      # a window whose prediction is non-finite scores 10 x the zero predictor's error there


class TruthRun:
    """Oracle reference ('truth'): the TRUE plant (same vehicle, assembly faults, unit spread (same seed) and
    environment) free-run from each window's start with the same logged commands. Start state: the true pose (the
    pool geometry matters) and the team-odometry body velocity (the same estimate every model starts from); the
    2 s of pre-window commands spin the actuators up with the body held (Plant restrained). The result is expressed
    in the odometry frame (displacements rotated from the true to the odometry heading), as every model's is.
    Scorer-side only: no fitted model ever sees it."""

    name = 'truth'

    def __init__(self, cfg, seed):
        self.cfg, self.seed = cfg, int(seed)
        self.t0 = self.tr = None

    def set_windows(self, t0, tr):
        self.t0, self.tr = np.asarray(t0, float), tr

    def run(self, a_hist, dt, P, eta0, nu0):
        from world import plant as WP
        from world.sensors import R_to_rpy, quat_to_R
        cfg, tr = self.cfg, self.tr
        n, ns = cfg.veh.n_thr, cfg.veh.n_srv
        rpu = np.array([s_['rad_per_us'] for s_ in cfg.veh.servos]) if ns else np.zeros(0)
        B, N, _ = a_hist.shape
        K = N - P
        out = np.full((B, K + 1, 6), np.nan)
        flt = cfg.faults(None, 0.0)
        for b in range(B):
            j0 = min(int(np.searchsorted(tr['t'], self.t0[b])), len(tr['t']) - 1)
            p0, rpy0 = np.asarray(tr['pos'][j0], float), np.asarray(tr['rpy'][j0], float)
            kw = dict(soc0=float(tr['soc'][j0])) if 'soc' in tr else {}
            pl = WP.Plant(cfg.veh, cfg.pool, faults=flt, env=env_for(cfg.prof, cfg.pool, self.seed), seed=self.seed,
                          pos=tuple(p0), rpy=tuple(rpy0), restrained=True, **kw)

            def pwm(a):
                th = np.rint(1500.0 + 400.0 * np.clip(a[:n], -1, 1))
                return np.concatenate([th, np.rint(1500.0 + a[n:n + ns] / rpu)]) if ns else th
            for i in range(P):
                pl.step(pwm(a_hist[b, i]), dt)
            pl.vm[WP.VM['fixed']] = 0.0
            nu = np.asarray(nu0[b], float).copy()
            if not cfg.sub:
                nu[2:5] = 0.0
            pl.x[WP.NU:WP.NU + 6] = nu
            traj = [(pl.x[:3].copy(), pl.x[3:7].copy())]
            for i in range(K):
                pl.step(pwm(a_hist[b, P + i]), dt)
                traj.append((pl.x[:3].copy(), pl.x[3:7].copy()))
            pos = np.array([t_[0] for t_ in traj])
            rpy = np.asarray(R_to_rpy(quat_to_R(np.array([t_[1] for t_ in traj]))), float)
            yaw = np.unwrap(rpy[:, 2])
            d = eta0[b, 5] - yaw[0]
            c, s_ = math.cos(d), math.sin(d)
            dp = pos[:, :2] - pos[0, :2]
            out[b, :, 0] = eta0[b, 0] + c * dp[:, 0] - s_ * dp[:, 1]
            out[b, :, 1] = eta0[b, 1] + s_ * dp[:, 0] + c * dp[:, 1]
            out[b, :, 2] = eta0[b, 2] + (pos[:, 2] - pos[0, 2])
            out[b, :, 3:5] = rpy[:, :2]
            out[b, :, 5] = eta0[b, 5] + (yaw - yaw[0])
        return out


def imu_lever(cfg, spec):
    """IMU lever arm about the DESCRIBED CG (the spec's cg_urdf, FLU -> FRD): what a team can know. Never the true
    CG (cfg.veh.r_g)."""
    cg = np.asarray(spec.cg_urdf if spec.cg_urdf is not None else np.zeros(3), float)
    cg_frd = np.array([cg[0], -cg[1], -cg[2]])
    return np.asarray(suite_for(cfg.prof).spec('imu').sensor.mount.lever, float) - cg_frd


def score(models, log, tr, sub, every=5.0, dt=0.02, pre=2.0, horizons=HORIZONS, keep=None):
    """Free runs from the team odometry (pose, body velocity) every ``every`` s on the logged commands; per model
    and horizon the mean over windows of: pos (3-D displacement error, horizontal for ASVs), horiz, depth, yaw.
    Displacements are compared in the initial-heading frame (the EKF frame may sit off the pool frame, as in
    bench/pem_world.py)."""
    od = log['odom']
    th = log['thrusters']
    tt = tr['t']
    t0s = np.arange(od.t[0] + 5.0, od.t[-1] - max(horizons) - 1.0, every)
    K = int(np.ceil((max(horizons) + 0.1) / dt))
    P = int(round(pre / dt))
    rel = dt * np.arange(-P, K)
    tq = t0s[:, None] + rel[None, :]
    idx = np.clip(np.searchsorted(th.t, tq, side='right') - 1, 0, len(th.t) - 1)
    a = np.asarray(th['a'], float)[idx]
    if 'surfaces' in log:
        sf = log['surfaces']
        js = np.clip(np.searchsorted(sf.t, tq, side='right') - 1, 0, len(sf.t) - 1)
        a = np.concatenate([a, np.asarray(sf['a'], float)[js]], axis=2)
    k = np.clip(np.searchsorted(od.t, t0s), 0, len(od.t) - 1)
    eta0 = np.concatenate([od['pos'][k], od['rpy'][k]], axis=1)
    nu0 = np.concatenate([od['lin'][k], od['ang'][k]], axis=1)
    if not sub:
        eta0[:, 2:5] = 0.0
        nu0[:, 2:5] = 0.0
    tpos, trpy = tr['pos'], np.column_stack([tr['rpy'][:, :2], np.unwrap(tr['rpy'][:, 2])])
    out, per = {}, {}
    for m in models:
        if hasattr(m, 'set_windows'):                             # the truth reference needs the window times
            m.set_windows(od.t[k], tr)
        try:
            eta = m.run(a, dt, P, eta0, nu0)
        except Exception as e:                                    # a model that cannot run scores NaN
            print(f'score {m.name}: {type(e).__name__}: {e}', flush=True)
            eta = np.full((len(t0s), K + 1, 6), np.nan)
        if keep is not None:
            keep[m.name] = (eta0, eta)
        res = {h: dict(pos=[], horiz=[], depth=[], yaw=[], diverged=[]) for h in horizons}
        for b, t0 in enumerate(t0s):
            j0 = int(np.searchsorted(tt, od.t[k[b]]))
            for h in horizons:
                i = int(round(h / dt))
                j = int(np.searchsorted(tt, od.t[k[b]] + h))
                if j >= len(tt):                                   # no truth this far: not a window (all models)
                    for q in res[h].values():
                        q.append(np.nan)
                    continue
                psi_m, psi_t = eta0[b, 5], trpy[j0, 2]
                dtr = tpos[j, :2] - tpos[j0, :2]
                ct, st = math.cos(-psi_t), math.sin(-psi_t)
                et = np.array([ct * dtr[0] - st * dtr[1], st * dtr[0] + ct * dtr[1]])
                dz_t = (tpos[j, 2] - tpos[j0, 2]) if sub else 0.0
                dy_t = trpy[j, 2] - trpy[j0, 2]
                if i >= eta.shape[1] or not np.all(np.isfinite(eta[b, i])):
                    # a diverged / failed prediction is a loss, never dropped: DIVERGED_FACTOR x the hold-still
                    # (zero) predictor's error in the same window (yaw capped at pi)
                    eh, ez = DIVERGED_FACTOR * float(np.hypot(*et)), DIVERGED_FACTOR * float(abs(dz_t))
                    res[h]['horiz'].append(eh)
                    res[h]['depth'].append(ez)
                    res[h]['pos'].append(float(math.hypot(eh, ez)))
                    res[h]['yaw'].append(float(min(np.pi, DIVERGED_FACTOR * abs(wrap(dy_t)))))
                    res[h]['diverged'].append(1.0)
                    continue
                dm = eta[b, i, :2] - eta0[b, :2]
                cm, sm = math.cos(-psi_m), math.sin(-psi_m)
                em = np.array([cm * dm[0] - sm * dm[1], sm * dm[0] + cm * dm[1]])
                eh = float(np.hypot(*(em - et)))
                ez = float(abs((eta[b, i, 2] - eta0[b, 2]) - dz_t)) if sub else 0.0
                res[h]['horiz'].append(eh)
                res[h]['depth'].append(ez)
                res[h]['pos'].append(float(math.hypot(eh, ez)))
                res[h]['yaw'].append(float(abs(wrap((eta[b, i, 5] - eta0[b, 5]) - dy_t))))
                res[h]['diverged'].append(0.0)
        out[m.name] = {h: {kk: (float(np.nanmean(v)) if np.isfinite(v).any() else np.nan)
                           for kk, v in d.items()} for h, d in res.items()}
        per[m.name] = {str(h): {kk: [None if not np.isfinite(x) else round(float(x), 4) for x in v]
                                for kk, v in d.items()} for h, d in res.items()}
    return out, per, t0s


# ============================================================================================ one configuration
def run_one(seed, out=OUT, pem=True, verbose=True, truth=None, knobs='all', overrides=None, version=None,
            source=None, family=None, name=None):
    """One configuration -> out/cfg_<seed>.json. ``source`` None/'world' (``seed`` a world/generate seed or a lab/gen
    configuration id), 'labgen' (``seed`` a lab/gen seed, ``family`` optional: labgen_family_of) or 'labgen_named'
    (``seed`` a lab/gen/named.py vehicle, 'name' or 'name:instance'): see Config. The file is named after ``seed`` as
    given (bench/final_jobs.py looks for cfg_<seed>.json)."""
    from bench import epsilon_scoring as S
    from hydroid import check as CK
    from hydroid.est import dataset as D, fit as F, pem as PEM
    from hydroid.model import six as SX
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'cfg_{seed}.json'
    try:
        key = int(seed)
    except (TypeError, ValueError):
        key = str(seed)
    rec = dict(seed=key, status={}, seconds={}, errors={})
    T0 = time.time()

    def save():
        path.write_text(json.dumps(rec, indent=1, default=float))

    def log_(msg):
        if verbose:
            print(f'[{seed} {time.time() - T0:7.1f}s] {msg}', flush=True)
    if version == 'auto':
        version = version_of(seed)
    cfg = Config(seed, version=version, truth=truth, knobs=knobs, overrides=overrides, source=source, family=family,
                 name=name)
    if cfg.labgen is not None:
        rec.update(config_id=cfg.seed, labgen=dict(zip(('family', 'seed', 'named'), cfg.labgen)),
                   labgen_block=labgen_block(cfg.labgen[0], cfg.labgen[1]), labgen_attempts=cfg.gen['attempts'],
                   labgen_rejections=cfg.gen['rejections'], labgen_fins=cfg.gen['fins'],
                   labgen_steer_locked=cfg.gen['steer_locked'], labgen_card=cfg.gen['card_hash'])
    rec.update(steering=steering_of(cfg))
    rec.update(cfg.summary, gen_version=cfg.version, pool=cfg.pool.name, dims=cfg.gen['dims'], fault_draw=cfg.gen['faults'],
               desc_err=cfg.gen['description'], truth=cfg.truth, truth_detail=cfg.gen.get('truth'),
               truth_overrides=overrides or {})
    log_(f'{cfg.summary}')
    t = time.time()
    flog, ftr, famp = session(cfg, FIT_S, cfg.fit_seed, 'holds')
    tlog, ttr, tamp = session(cfg, TEST_S, cfg.test_seed, 'pilot')
    rec['seconds']['sim'] = time.time() - t
    rec.update(amp_fit=famp, amp_test=tamp, contact_fit=float(np.mean(ftr['contact'])),
               contact_test=float(np.mean(ttr['contact'])),
               speed_fit=float(np.percentile(np.linalg.norm(ftr['nu'][:, :2], axis=1), 90)),
               yawrate_fit=float(np.percentile(np.abs(ftr['nu'][:, 5]), 90)),
               speed_test=float(np.percentile(np.linalg.norm(ttr['nu'][:, :2], axis=1), 90)),
               yawrate_test=float(np.percentile(np.abs(ttr['nu'][:, 5]), 90)),
               depth_span_fit=float(np.ptp(ftr['pos'][:, 2])) if cfg.sub else 0.0,
               surfaced_fit=float(np.mean(ftr['submerged'] < 0.99)) if cfg.sub else 0.0)
    log_(f'sessions {rec["seconds"]["sim"]:.0f} s; contact {rec["contact_fit"]:.3f}/{rec["contact_test"]:.3f}')
    save()
    # ---- setup check -> corrected description
    spec_c, acts = cfg.spec, []
    t = time.time()
    try:
        res = CK.thrusters(flog, cfg.spec)
        rec['check'] = [dict(i=v.index, verdict=v.verdict, gain=float(v.gain), slot=v.slot) for v in res.verdicts]
        spec_c, acts = corrected_spec(cfg.spec, res)
        rec['status']['check'] = 'ok'
    except Exception as e:
        rec['status']['check'] = 'crash'
        rec['errors']['check'] = traceback.format_exc()[-2000:]
    rec['check_actions'] = acts
    rec['seconds']['check'] = time.time() - t
    log_(f'check {rec["status"]["check"]}: {acts}')
    # ---- EE fits
    fits = {}
    ds = D.build(flog)
    for name, sp in (('ee_raw', cfg.spec), ('ee', spec_c)):
        t = time.time()
        try:
            f = F.fit(ds, sp, actuator='thrusters')
            fits[name] = f
            ph = f.physical()
            rec['status'][name] = 'ok'
            rec[f'{name}_fit'] = dict(delay=float(f.delay), lag=float(np.mean(np.atleast_1d(f.lag)))
                                      if f.lag is not None else None, M=np.diag(ph.M).tolist(),
                                      kf=np.asarray(ph.thr.kf).tolist(), kr=np.asarray(ph.thr.kr).tolist())
        except Exception:
            rec['status'][name] = 'crash'
            rec['errors'][name] = traceback.format_exc()[-2000:]
        rec['seconds'][name] = time.time() - t
        log_(f'{name} {rec["status"][name]} {rec["seconds"][name]:.1f} s')
    save()
    # ---- PEM fit
    card = None
    if not pem:
        rec['status']['pem'] = 'skipped'
    elif cfg.veh.n_srv:
        rec['status']['pem'] = 'unsupported'
        rec['errors']['pem'] = 'the six.Card has no control surfaces (fin-steered vehicle)'
    elif 'ee' not in fits:
        rec['status']['pem'] = 'no_warm_start'
    else:
        t = time.time()
        a_, b_ = flog.span()
        r_imu = imu_lever(cfg, spec_c)                       # described CG, never the true one
        try:
            fp = PEM.fit(flog, spec_c, [(a_ + 3.0, b_ - 0.5)], pose_stream='odom', r_imu=r_imu,
                         theta0=fits['ee'].physical(), **PEM_KW)
            card = fp.card
            rec['status']['pem'] = 'ok'
            rec['pem_fit'] = dict(iters=fp.iters, message=str(fp.message), seconds=fp.seconds,
                                  summary={k: [float(x) for x in v] for k, v in card.summary().items()})
        except Exception:
            rec['status']['pem'] = 'crash'
            rec['errors']['pem'] = traceback.format_exc()[-3000:]
        rec['seconds']['pem'] = time.time() - t
        log_(f'pem {rec["status"]["pem"]} {rec["seconds"]["pem"]:.0f} s')
    save()
    # ---- score on the held-out session
    models = [S.Zero(), S.ConstVel()]
    try:
        models.append(CardRun(SX.Card.prior(spec_c), spec_c, 'nominal'))
    except Exception:
        rec['errors']['nominal'] = traceback.format_exc()[-1500:]
    for name in ('ee_raw', 'ee'):
        if name in fits:
            models.append(EE6(fits[name].physical(), fits[name].current, name, cfg.veh.n_thr))
    if card is not None:
        models.append(CardRun(card, spec_c, 'pem'))
    models.append(TruthRun(cfg, cfg.test_seed))                  # oracle reference column (scorer side)
    t = time.time()
    sc, per, t0s = score(models, tlog, ttr, cfg.sub)
    rec['seconds']['score'] = time.time() - t
    for name in ('ee_raw', 'ee', 'pem'):                         # a fit that diverges in every window has failed
        if name in sc and all(sc[name][h].get('diverged', 0.0) >= 1.0 for h in HORIZONS):
            rec['status'][name] = 'failed'
            rec['errors'][name] = (rec['errors'].get(name, '') + ' diverged in every scored window').strip()
    rec['score'] = {m: {str(h): v for h, v in d.items()} for m, d in sc.items()}
    rec['windows'] = per
    rec['t0s'] = [float(x) for x in t0s]
    rec['seconds']['total'] = time.time() - T0
    for m, d in sc.items():
        log_(f'  {m:10s} pos ' + ' '.join(f'{d[h]["pos"]:.3f}' for h in HORIZONS) + ' | yaw '
             + ' '.join(f'{d[h]["yaw"]:.3f}' for h in HORIZONS))
    save()
    if card is not None:
        import pickle
        with open(out / f'cfg_{seed}_pem.pkl', 'wb') as fh:
            pickle.dump(dict(card=card, spec=spec_c), fh)
    return rec


# ============================================================================================ setup-check evaluation
# The 60 generality configurations (v1 1000-1035, v2 the submerged 2000-2045) as a dev set for hydroid.check: the
# check's verdicts against the world's hidden faults, and the EE error on the held-out session with the verdicts
# applied (corrected_spec). Sessions are cached (deterministic), so check versions are compared on identical data.
CHECK_SEEDS = '1000-1035,2000,2001,2003,2006,2007,2009,2012,2013,2015,2018,2019,2021,2024,2025,2027,2030,2031,2033,' \
              '2036,2037,2039,2042,2043,2045'
SESS = Path(os.environ.get('HYDROID_GEN_SESS', '~/.cache/hydroid-runs/2026-12/gen_sessions')).expanduser()


def version_of(seed):
    return 1 if int(seed) < 2000 else 2


def cached_sessions(seed):
    """(cfg, fit log, test log, test truth), simulated once per seed and cached under SESS."""
    from hydroid.log import Log
    cfg = Config(seed, version=version_of(seed))
    SESS.mkdir(parents=True, exist_ok=True)
    fp, tp, trp = (SESS / f'v{cfg.version}_{seed}_{k}.npz' for k in ('fit', 'test', 'truth'))
    if not (fp.exists() and tp.exists() and trp.exists()):
        flog, _, _ = session(cfg, FIT_S, cfg.fit_seed, 'holds')
        tlog, ttr, _ = session(cfg, TEST_S, cfg.test_seed, 'pilot')
        flog.save(fp)
        tlog.save(tp)
        np.savez_compressed(trp, **{k: np.asarray(v) for k, v in ttr.items()})
    with np.load(trp) as z:
        ttr = {k: z[k] for k in z.files}
    return cfg, Log.load(fp), Log.load(tp), ttr


def check_labels(cfg):
    """Per channel (labels, don't-care) from the hidden faults (bench.detection.channel_labels); a thruster whose
    described position is wrong (a description error, not a fault) may read misoriented or derated."""
    from bench.detection import channel_labels
    f = cfg.faults(cfg.fit_seed, FIT_S)
    lab = channel_labels(f, cfg.veh)
    chan = f.channel_of(cfg.veh.n_thr)
    for i in cfg.gen['description']['pos_err']:
        lab[int(chan[int(i)])][1].update({'misoriented', 'derated'})
    return lab


def verdict_correct(v, lab, dc):
    """'ok' a correct verdict, 'abstain' inconclusive, 'wrong' otherwise (verdicts in the don't-care set count ok)."""
    if v == 'inconclusive':
        return 'abstain'
    if not lab:
        return 'ok' if v == 'ok' or v in dc else 'wrong'
    return 'ok' if v in lab or v in dc else 'wrong'


def oracle_spec(cfg):
    """The description corrected with the TRUE structural faults (scorer only): what a perfect check would let the
    team fix (reversed, permuted, dead; derates and misorientations left to the fit, as corrected_spec does)."""
    from types import SimpleNamespace as NS
    a = cfg.gen['faults']
    n = cfg.veh.n_thr
    chan = list(a['perm']) if a['perm'] is not None else list(range(n))
    phys_of = {int(chan[i]): i for i in range(n)}
    vs = []
    for c in range(n):
        i = phys_of[c]
        v = 'dead' if i in a['dead'] else ('permuted' if i != c else ('reversed' if str(i) in a['sign'] else 'ok'))
        vs.append(NS(index=c, verdict=v, slot=i if v == 'permuted' else None))
    sp, acts = corrected_spec(cfg.spec, NS(verdicts=vs))
    for c in range(n):
        i = phys_of[c]
        if i != c and str(i) in a['sign'] and i not in a['dead']:
            t = sp.thrusters[c]
            t.dir = -np.asarray(t.dir, float)
            t.kf, t.kr = t.kr, t.kf
            acts.append(f'flip{c}')
    return sp, acts


def check_eval(seed, out, ee=True):
    """One configuration: the check on the fit session, verdict scoring against truth, EE (raw and with the
    verdicts applied) scored on the held-out session. -> out/chk_<seed>.json"""
    from bench import epsilon_scoring as S
    from hydroid import check as CK
    from hydroid.est import dataset as D, fit as F
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg, flog, tlog, ttr = cached_sessions(seed)
    rec = dict(seed=int(seed), gen_version=cfg.version, **cfg.summary)
    t = time.time()
    res = CK.thrusters(flog, cfg.spec)
    rec['seconds_check'] = time.time() - t
    labels = check_labels(cfg)
    rec['verdicts'] = [v.verdict for v in res.verdicts]
    rec['slots'] = [v.slot for v in res.verdicts]
    rec['lr_perm'] = round(float(res.log_lr_perm), 2)
    rec['p_perm'] = [round(v.posterior.get('permuted', 0.0), 3) for v in res.verdicts]
    rec['perm_gate'] = res.meta.get('perm_gate')
    rec['gains'] = [round(float(v.gain), 3) for v in res.verdicts]
    rec['labels'] = [sorted(l) for l, _ in labels]
    rec['dont_care'] = [sorted(d) for _, d in labels]
    rec['correct'] = [verdict_correct(v.verdict, l, d) for v, (l, d) in zip(res.verdicts, labels)]
    rec['words'] = CK.words(res)
    spec_c, acts = corrected_spec(cfg.spec, res)
    rec['check_actions'] = acts
    if ee:
        ds = D.build(flog)
        models = [S.Zero()]
        spec_o, rec['oracle_actions'] = oracle_spec(cfg)
        for name, sp in (('ee_raw', cfg.spec), ('ee', spec_c), ('ee_oracle', spec_o)):
            try:
                f = F.fit(ds, sp, actuator='thrusters')
                models.append(EE6(f.physical(), f.current, name, cfg.veh.n_thr))
            except Exception:
                rec.setdefault('errors', {})[name] = traceback.format_exc()[-1500:]
        sc, _, _ = score(models, tlog, ttr, cfg.sub)
        rec['score'] = {m: {str(h): v for h, v in d.items()} for m, d in sc.items()}
    (out / f'chk_{seed}.json').write_text(json.dumps(rec, indent=1, default=float))
    return rec


def _check_eval_job(args):
    seed, out, ee = args
    try:
        r = check_eval(seed, out, ee)
        print(f'{seed} {r["faults"]} -> {r["check_actions"]} {r["correct"].count("wrong")} wrong', flush=True)
    except Exception:
        print(f'{seed} CRASH {traceback.format_exc()[-800:]}', flush=True)


def check_eval_many(seeds, out, jobs=16, ee=True):
    import multiprocessing as mp
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[k] = '1'
    with mp.get_context('fork').Pool(jobs) as p:
        list(p.imap_unordered(_check_eval_job, [(s, out, ee) for s in seeds]))


def check_report(out):
    """Verdict accuracy and EE-with-verdicts summary of one check_eval directory."""
    recs = [json.loads(f.read_text()) for f in sorted(Path(out).glob('chk_*.json'))]
    ch = {'ok': 0, 'abstain': 0, 'wrong': 0}
    faulty = {'ok': 0, 'abstain': 0, 'wrong': 0}
    healthy = {'ok': 0, 'abstain': 0, 'wrong': 0}
    per = {}
    ee, ee_raw, ee_or = [], [], []
    for r in recs:
        for c, l, v in zip(r['correct'], r['labels'], r['verdicts']):
            ch[c] += 1
            (faulty if l else healthy)[c] += 1
            for t in l:
                d = per.setdefault(t, [0, 0])
                d[0] += int(v == t)
                d[1] += 1
        sc = r.get('score', {})
        if 'ee' in sc and 'ee_raw' in sc:
            ee.append(sc['ee']['10.0']['pos'])
            ee_raw.append(sc['ee_raw']['10.0']['pos'])
            ee_or.append(sc.get('ee_oracle', {}).get('10.0', {}).get('pos', np.nan))
    ee, ee_raw, ee_or = np.array(ee, float), np.array(ee_raw, float), np.array(ee_or, float)
    L = [f'configs {len(recs)}; channels {sum(ch.values())}: correct {ch["ok"]}, abstain {ch["abstain"]}, '
         f'wrong {ch["wrong"]}',
         f'  faulty channels {faulty}; healthy channels {healthy}',
         '  recall per fault type: ' + ', '.join(f'{t} {a}/{b}' for t, (a, b) in sorted(per.items()))]
    if len(ee):
        L.append(f'  EE 10 s: raw median {np.nanmedian(ee_raw):.3f} mean {np.nanmean(ee_raw):.3f}; with verdicts '
                 f'median {np.nanmedian(ee):.3f} mean {np.nanmean(ee):.3f}; verdicts hurt (>10 %) in '
                 f'{int(np.sum(ee > 1.1 * ee_raw))}, helped (>10 %) in {int(np.sum(ee < ee_raw / 1.1))}')
        if np.isfinite(ee_or).any():
            L.append(f'  EE 10 s with the TRUE structural faults applied (oracle check): median {np.nanmedian(ee_or):.3f} '
                     f'mean {np.nanmean(ee_or):.3f}; check verdicts within 10 % of the oracle in '
                     f'{int(np.sum(np.abs(ee - ee_or) <= 0.1 * ee_or))}/{len(ee)}; oracle worse than raw (>10 %) in '
                     f'{int(np.sum(ee_or > 1.1 * ee_raw))} (an EE-side effect, not the check)')
    bad = [(r['seed'], r['faults'], r['check_actions'], [f'{i}:{v}' for i, (v, c) in
            enumerate(zip(r['verdicts'], r['correct'])) if c == 'wrong']) for r in recs if 'wrong' in r['correct']]
    L += [f'  wrong: {s} [{f}] actions {a} wrong {w}' for s, f, a, w in bad]
    return '\n'.join(L)


# ============================================================================================ driver + report
def _seeds(s):
    """'1000-1035,2000' -> ints; lab/gen parts 'lg:<family>:<a>-<b>' (or 'lg:named:<name>:<a>-<b>') -> config ids."""
    out = []
    for part in s.split(','):
        if part.startswith('lg:'):
            bits = part.split(':')
            fam, nm = bits[1], (bits[2] if bits[1] == 'named' else None)
            rng_ = bits[-1]
            a, b = (rng_.split('-') + [rng_])[:2] if '-' in rng_ else (rng_, rng_)
            out += [labgen_id(fam, k, nm) for k in range(int(a), int(b) + 1)]
            continue
        if '-' in part:
            a, b = part.split('-')
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def run_many(seeds, jobs=12, timeout=4200, out=OUT, threads=3, extra=()):
    """One subprocess per configuration (crash/timeout isolation), ``jobs`` at a time, ``threads`` BLAS/XLA threads
    each."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads),
               MKL_NUM_THREADS=str(threads), NUMBA_NUM_THREADS=str(threads),
               XLA_FLAGS=f'--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads={threads}',
               HYDROID_GEN_OUT=str(out))
    todo = [s for s in seeds if not (out / f'cfg_{s}.json').exists()
            or 'score' not in json.loads((out / f'cfg_{s}.json').read_text())]
    running = {}
    while todo or running:
        while todo and len(running) < jobs:
            s = todo.pop(0)
            fh = open(out / f'cfg_{s}.log', 'w')
            p = subprocess.Popen([sys.executable, '-m', 'bench.generality', 'one', '--seed', str(s), *extra], cwd=ROOT,
                                 stdout=fh, stderr=subprocess.STDOUT, env=env)
            running[s] = (p, time.time(), fh)
            print(f'start {s} pid {p.pid}', flush=True)
        time.sleep(5)
        for s, (p, t0, fh) in list(running.items()):
            if p.poll() is not None:
                fh.close()
                del running[s]
                print(f'done {s} rc {p.returncode} {time.time() - t0:.0f} s', flush=True)
            elif time.time() - t0 > timeout:
                p.kill()
                fh.close()
                del running[s]
                f = out / f'cfg_{s}.json'
                rec = json.loads(f.read_text()) if f.exists() else dict(seed=s, status={}, errors={})
                rec['status']['pem'] = 'timeout'
                rec['errors']['pem'] = f'killed after {timeout} s'
                f.write_text(json.dumps(rec, indent=1, default=float))
                print(f'timeout {s}', flush=True)
                # score what exists without PEM
                subprocess.run([sys.executable, '-m', 'bench.generality', 'one', '--seed', str(s), '--no-pem', *extra],
                               cwd=ROOT, env=env, stdout=open(out / f'cfg_{s}_nopem.log', 'w'),
                               stderr=subprocess.STDOUT)
                rec2 = json.loads(f.read_text())
                rec2['status']['pem'] = 'timeout'
                rec2['errors']['pem'] = f'killed after {timeout} s'
                f.write_text(json.dumps(rec2, indent=1, default=float))


FIELDS = ('seed', 'family', 'layout', 'n_thr', 'mass', 'length', 'classes', 'faults', 'pool', 'amp_fit', 'amp_test',
          'contact_fit', 'contact_test', 'speed_fit', 'yawrate_fit', 'speed_test', 'yawrate_test', 'check_actions',
          'st_check', 'st_ee_raw', 'st_ee', 'st_pem', 's_sim', 's_ee', 's_pem', 's_total')


def rows(out=OUT):
    rr = []
    def _key(p):
        k = p.stem[4:]
        return (0, int(k), '') if k.isdigit() else (1, 0, k)
    for f in sorted((f for f in Path(out).glob('cfg_*.json') if not f.stem.endswith('_pem')), key=_key):
        r = json.loads(f.read_text())
        row = {k: r.get(k) for k in FIELDS if not k.startswith(('st_', 's_'))}
        row['check_actions'] = ' '.join(r.get('check_actions') or []) or '-'
        for k in ('check', 'ee_raw', 'ee', 'pem'):
            row[f'st_{k}'] = r.get('status', {}).get(k, 'missing')
        for k in ('sim', 'ee', 'pem', 'total'):
            v = r.get('seconds', {}).get(k)
            row[f's_{k}'] = round(v, 1) if v is not None else None
        sc = r.get('score', {})
        for m in MODELS:
            for h in HORIZONS:
                for q in ('pos', 'yaw', 'depth'):
                    v = sc.get(m, {}).get(str(h), {}).get(q)
                    if m == 'truth' and v is None:
                        row[f'{m}_{q}_{h:g}'] = None                  # reference column absent in older records
                    else:                                             # unscored / crashed / unsupported -> a loss
                        row[f'{m}_{q}_{h:g}'] = np.inf if v is None or not np.isfinite(v) else round(float(v), 4)
        row['scored'] = bool(sc)
        st = r.get('steering') or ('fin' if r.get('layout') == 'fins' else 'thruster')  # older records: generate
        row['steering'] = STEERING.get(st, st)                       # 'fins' is its only servo layout
        rr.append(row)
    return rr


def _med(v):
    v = [x for x in v if x is not None and not np.isnan(x)]          # inf (a failed / unscored config) is a loss
    return float(np.median(v)) if v else float('nan')


def report(out=OUT, csv_path=ROOT / 'results/generality.csv', md_path=ROOT / 'results/generality.md'):
    import csv
    rr = rows(out)                     # unscored configs stay in as rows with status and inf errors (losses)
    if not rr:
        print('no configurations')
        return
    keys = list(rr[0].keys())
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rr)
    lines = ['# Generality benchmark (bench/generality.py)', '',
             f'{len(rr)} configurations ({sum(r["scored"] for r in rr)} scored; unscored ones count inf). 10 s free-run displacement error (m; 3-D for submerged, horizontal '
             'for ASVs) on the held-out session: median per group; "PEM wins" = fraction of configs where PEM < EE '
             '(PEM crash/timeout/unsupported counts as a loss); "fit beats zero" = fraction where the model beats '
             'holding still.', '']

    def table(group):
        head = (f'| {group} | n | zero | const vel | nominal | EE raw | EE | PEM | PEM wins vs EE | EE beats zero | '
                'PEM beats zero | yaw10 EE | yaw10 PEM |')
        out_ = [head, '|' + '---|' * 13]
        groups = {}
        for r in rr:
            groups.setdefault(r[group], []).append(r)
        groups['ALL'] = rr
        for gk, g in groups.items():
            def c(m, q='pos'):
                return _med([r[f'{m}_{q}_10'] for r in g])

            def win(a, b):
                n = 0
                for r in g:
                    x, y = r[f'{a}_pos_10'], r[f'{b}_pos_10']
                    n += int(x is not None and (y is None or x < y))
                return n / len(g)
            out_.append(f'| {gk} | {len(g)} | {c("zero"):.2f} | {c("const_vel"):.2f} | {c("nominal"):.2f} | '
                        f'{c("ee_raw"):.2f} | {c("ee"):.2f} | {c("pem"):.2f} | {win("pem", "ee"):.2f} | '
                        f'{win("ee", "zero"):.2f} | {win("pem", "zero"):.2f} | {c("ee", "yaw"):.2f} | '
                        f'{c("pem", "yaw"):.2f} |')
        return out_
    lines += table('family') + [''] + table('layout') + ['']
    st = {}
    for r in rows(out):
        for k in ('check', 'ee_raw', 'ee', 'pem'):
            st.setdefault(k, {}).setdefault(r[f'st_{k}'], 0)
            st[k][r[f'st_{k}']] += 1
    lines += ['Fit status counts: ' + '; '.join(f'{k}: {v}' for k, v in st.items()), '']
    md_path.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def plot(seed, path=None, out=OUT, n_win=6):
    """One configuration's traces: re-simulates both sessions (deterministic), re-runs check + EE (seconds), loads the
    PEM card saved by ``one`` and plots (a) the test-session track with 10 s free runs of EE and PEM from a few
    anchors, (b) yaw, (c) the per-window 10 s error of every model, (d) fit vs test excitation coverage (speed and
    yaw-rate distributions)."""
    import pickle
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from bench import epsilon_scoring as S
    from hydroid import check as CK
    from hydroid.est import dataset as D, fit as F
    from hydroid.model import six as SX
    cfg = Config(seed)
    flog, ftr, _ = session(cfg, FIT_S, cfg.fit_seed, 'holds')
    tlog, ttr, _ = session(cfg, TEST_S, cfg.test_seed, 'pilot')
    try:
        spec_c, _ = corrected_spec(cfg.spec, CK.thrusters(flog, cfg.spec))
    except Exception:
        spec_c = cfg.spec
    ds = D.build(flog)
    models = [S.Zero(), S.ConstVel(), CardRun(SX.Card.prior(spec_c), spec_c, 'nominal')]
    for name, sp in (('ee_raw', cfg.spec), ('ee', spec_c)):
        try:
            f = F.fit(ds, sp, actuator='thrusters')
            models.append(EE6(f.physical(), f.current, name, cfg.veh.n_thr))
        except Exception:
            pass
    pk = Path(out) / f'cfg_{seed}_pem.pkl'
    if pk.exists():
        with open(pk, 'rb') as fh:
            d = pickle.load(fh)
        models.append(CardRun(d['card'], d['spec'], 'pem'))
    keep = {}
    sc, per, t0s = score(models, tlog, ttr, cfg.sub, keep=keep)
    fig, ax = plt.subplots(2, 2, figsize=(13, 10))
    od = tlog['odom']
    tt = ttr['t']
    col = dict(zero='0.6', const_vel='0.4', nominal='tab:purple', ee_raw='tab:orange', ee='tab:red', pem='tab:blue')
    pick = np.linspace(0, len(t0s) - 1, min(n_win, len(t0s))).astype(int)
    a0 = ax[0, 0]
    k0 = np.searchsorted(tt, od.t[0])
    a0.plot(ttr['pos'][k0:, 1], ttr['pos'][k0:, 0], color='k', lw=0.8, label='truth (test session)')
    for b in pick:
        j0 = int(np.searchsorted(tt, t0s[b]))
        j1 = int(np.searchsorted(tt, t0s[b] + 10.0))
        a0.plot(ttr['pos'][j0:j1, 1], ttr['pos'][j0:j1, 0], color='k', lw=2.5, alpha=0.4)
        for m in ('ee', 'pem'):
            if m not in keep:
                continue
            e0, eta = keep[m]
            # map the free run (odometry frame) onto the truth frame at t0: same displacement in the heading frame
            dpsi = np.unwrap(ttr['rpy'][:, 2])[j0] - e0[b, 5]
            c, s_ = math.cos(dpsi), math.sin(dpsi)
            dx = eta[b, :501, 0] - e0[b, 0]
            dy = eta[b, :501, 1] - e0[b, 1]
            X = ttr['pos'][j0, 0] + c * dx - s_ * dy
            Y = ttr['pos'][j0, 1] + s_ * dx + c * dy
            a0.plot(Y, X, color=col[m], lw=1.2, label=m if b == pick[0] else None)
    a0.set_xlabel('y east (m)')
    a0.set_ylabel('x north (m)')
    a0.axis('equal')
    a0.legend(fontsize=8)
    s = cfg.summary
    a0.set_title(f'seed {seed}: {s["family"]} {s["layout"]} n={s["n_thr"]} m={s["mass"]:.0f} kg L={s["length"]:.2f} m\n'
                 f'faults: {s["faults"]}', fontsize=9)
    a1 = ax[0, 1]
    a1.plot(tt[k0:], np.unwrap(ttr['rpy'][k0:, 2]), color='k', lw=0.8, label='truth yaw')
    for b in pick:
        j0 = int(np.searchsorted(tt, t0s[b]))
        for m in ('ee', 'pem'):
            if m not in keep:
                continue
            e0, eta = keep[m]
            y = eta[b, :501, 5] - e0[b, 5] + np.unwrap(ttr['rpy'][:, 2])[j0]
            a1.plot(t0s[b] + 0.02 * np.arange(len(y)), y, color=col[m], lw=1.2)
    a1.set_xlabel('t (s)')
    a1.set_ylabel('yaw (rad)')
    a2 = ax[1, 0]
    for m, dd in per.items():
        v = np.array([np.nan if x is None else x for x in dd['10.0']['pos']], float)
        a2.plot(t0s, v, 'o-', color=col.get(m, 'k'), ms=3, lw=1, label=f'{m} (mean {np.nanmean(v):.2f})')
    a2.set_xlabel('anchor t0 (s)')
    a2.set_ylabel('10 s displacement error (m)')
    a2.legend(fontsize=8)
    a3 = ax[1, 1]
    for tr_, lab, c_ in ((ftr, 'fit', 'tab:green'), (ttr, 'test', 'tab:gray')):
        a3.scatter(np.linalg.norm(tr_['nu'][::40, :2], axis=1), np.abs(tr_['nu'][::40, 5]), s=3, alpha=0.4,
                   color=c_, label=f'{lab} session')
    a3.set_xlabel('horizontal speed (m/s)')
    a3.set_ylabel('|yaw rate| (rad/s)')
    a3.legend(fontsize=8)
    a3.set_title('excitation coverage (truth)', fontsize=9)
    fig.tight_layout()
    path = Path(path or ROOT / f'results/generality_plots/seed_{seed}.png')
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    print(path, {m: round(v[10.0]['pos'], 3) for m, v in sc.items()})
    return path


# ============================================================================================ independent truth
# world/indep.py tiers on the same configurations. 'strong' = the upper ends of the sourced ranges (SOURCES §10):
# memory fraction 0.5, Coanda 0.3, wall images x3, drag on the resultant velocity (kappa 1) for every body class.
STRONG = dict(f_mem=0.5, k_co=0.3, wall_gain=3.0, kappa=1.0)


def _truth_args(p):
    p.add_argument('--truth', default='fossen', choices=('fossen', 'indep'))
    p.add_argument('--knobs', default='all', help="world/indep.py knobs: all, none or a comma list "
                   "(strip,damping,memory,thruster,wall)")
    p.add_argument('--strong', action='store_true', help='independent tier at the upper ends of the sourced ranges')
    p.add_argument('--gen-version', default=None, help="generator version: 1, 2 or auto (v1 below seed 2000)")


def _truth_kw(a):
    return dict(truth=a.truth, knobs=a.knobs, overrides=dict(STRONG) if a.strong else None,
                version=(a.gen_version if a.gen_version in (None, 'auto') else int(a.gen_version)))


def _truth_cli(a):
    out = ['--truth', a.truth, '--knobs', a.knobs]
    if a.strong:
        out.append('--strong')
    if a.gen_version:
        out += ['--gen-version', str(a.gen_version)]
    return out


def compare(dirs, md_path, csv_path):
    """Per tier (label=dir): median 10 s error of zero / const vel / EE / PEM, PEM-vs-EE wins, beats-zero and
    beats-const-vel rates, and the PEM margin (EE - PEM, and median ratio PEM/EE) on the configurations scored in
    EVERY tier. The first tier is the reference: margin kept = median(EE - PEM) / reference median(EE - PEM)."""
    import csv
    tabs = {lab: {r['seed']: r for r in rows(Path(d).expanduser()) if r['scored']} for lab, d in dirs}
    common = sorted(set.intersection(*[set(t) for t in tabs.values()]))
    if not common:
        print('no configuration scored in every tier')
        return
    fam = {s: tabs[dirs[0][0]][s]['family'] for s in common}

    def stats(t, seeds):
        def col(m, q='pos'):
            return np.array([np.nan if t[s].get(f'{m}_{q}_10') is None else t[s][f'{m}_{q}_10'] for s in seeds])
        z, cv, ee, pm = col('zero'), col('const_vel'), col('ee'), col('pem')
        has = np.isfinite(pm)
        d = ee - pm
        return dict(n=len(seeds), n_pem=int(has.sum()), zero=np.nanmedian(z), cv=np.nanmedian(cv), ee=np.nanmedian(ee),
                    pem=np.nanmedian(pm), win=float(np.mean(np.where(has, pm < ee, False))),
                    pem_zero=float(np.mean(np.where(has, pm < z, False))), ee_zero=float(np.mean(ee < z)),
                    pem_cv=float(np.mean(np.where(has, pm < cv, False))), ee_cv=float(np.mean(ee < cv)),
                    margin=float(np.nanmedian(d)), ratio=float(np.nanmedian(pm / ee)),
                    yaw_ee=np.nanmedian(col('ee', 'yaw')), yaw_pem=np.nanmedian(col('pem', 'yaw')))
    groups = {'ALL': common}
    for s in common:
        groups.setdefault(fam[s], []).append(s)
    ref = dirs[0][0]
    L = ['# Generality: Fossen truth vs independent truth (bench/generality.py compare)', '',
         f'{len(common)} configurations scored in every tier ({", ".join(lab for lab, _ in dirs)}). 10 s free-run '
         'displacement error (m), median over configurations; "PEM<EE" etc. = fraction of configurations (PEM '
         'missing = loss); margin = median over configs of (EE - PEM); kept = margin / reference margin; '
         'ratio = median PEM/EE.', '']
    head = ('| group | tier | n | zero | const vel | EE | PEM | PEM<EE | PEM<zero | EE<zero | PEM<cv | EE<cv | '
            'margin | kept | PEM/EE | yaw EE | yaw PEM |')
    out_rows = []
    for g, seeds in groups.items():
        L += [f'### {g}', '', head, '|' + '---|' * 17]
        refm = stats(tabs[ref], seeds)['margin']
        for lab, _ in dirs:
            st = stats(tabs[lab], seeds)
            kept = st['margin'] / refm if refm and np.isfinite(refm) and abs(refm) > 1e-9 else np.nan
            L.append(f'| {g} | {lab} | {st["n"]} | {st["zero"]:.2f} | {st["cv"]:.2f} | {st["ee"]:.2f} | '
                     f'{st["pem"]:.2f} | {st["win"]:.2f} | {st["pem_zero"]:.2f} | {st["ee_zero"]:.2f} | '
                     f'{st["pem_cv"]:.2f} | {st["ee_cv"]:.2f} | {st["margin"]:.2f} | {kept:.2f} | {st["ratio"]:.2f} | '
                     f'{st["yaw_ee"]:.2f} | {st["yaw_pem"]:.2f} |')
            out_rows.append(dict(group=g, tier=lab, kept=kept, **{k: (round(float(v), 4) if isinstance(v, float)
                                                                     else v) for k, v in st.items()}))
        L.append('')
    # per configuration: change of each model's error from the reference tier
    L += ['### Per configuration, 10 s error EE / PEM per tier', '',
          '| seed | family | layout | ' + ' | '.join(lab for lab, _ in dirs) + ' |', '|' + '---|' * (3 + len(dirs))]
    for s in common:
        r0 = tabs[ref][s]
        cells = []
        for lab, _ in dirs:
            r = tabs[lab][s]
            e, p_ = r.get('ee_pos_10'), r.get('pem_pos_10')
            cells.append(f'{e if e is not None else float("nan"):.2f} / {p_ if p_ is not None else float("nan"):.2f}')
        L.append(f'| {s} | {r0["family"]} | {r0["layout"]} | ' + ' | '.join(cells) + ' |')
    Path(md_path).write_text('\n'.join(L) + '\n')
    with open(csv_path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print('\n'.join(L[:60]))


def divergence(seeds, csv_path, T=60.0, every=5.0, horizon=10.0):
    """Plant-only effect size of the independent tier: the same open-loop PWM holds (no operator, open water at
    the pool centre) on the Fossen truth and on each independent tier; per 10 s window started every 5 s from the
    Fossen state ... measured as the RMS over windows of |displacement(indep) - displacement(Fossen)| over 10 s
    and the RMS 10 s Fossen displacement (the motion scale)."""
    import csv
    from world import generate as GN, plant as WP, vehicles as WV
    from world.indep import KNOBS
    tiers = [('all', 'all', None), ('strong', 'all', STRONG)] + [(k, k, STRONG) for k in KNOBS]
    out = []
    for seed in seeds:
        cfg = Config(seed, version=version_of(seed))
        n = cfg.veh.n_thr + cfg.veh.n_srv
        g = np.random.default_rng([int(seed), 77])
        kf = np.array([t.kf for t in cfg.spec.thrusters])
        steps = int(T / 0.02)
        cmd = np.full((steps, n), 1500)
        u = np.full(n, 1500)
        for k in range(steps):
            if k % 150 == 0:
                u = (1500 + g.uniform(-250, 250, n) * (g.random(n) < 0.7)).astype(int)
                if cfg.veh.n_srv:
                    u[cfg.veh.n_thr:] = 1500 + g.integers(-150, 150, cfg.veh.n_srv)
            cmd[k] = u
        poly = np.asarray(cfg.pool.poly, float)
        c = poly.mean(axis=0)
        z0 = float(np.clip(0.4 * cfg.pool.depth, 0.6, 1.5)) if cfg.sub else 0.0

        def sim(veh):
            pl = WP.Plant(veh, cfg.pool, seed=cfg.fit_seed, pos=(float(c[0]), float(c[1]), z0))
            for k in range(steps):
                pl.step(cmd[k], 0.02)
            tr = pl.truth()
            return tr['t'], tr['pos'], np.unwrap(tr['rpy'][:, 2])
        t0, p0, y0 = sim(cfg.veh)
        row = dict(seed=seed, family=cfg.summary['family'], layout=cfg.summary['layout'])
        ws = np.arange(5.0, T - horizon, every)
        i0 = np.searchsorted(t0, ws)
        i1 = np.searchsorted(t0, ws + horizon)
        d0 = p0[i1] - p0[i0]
        row['motion_rms'] = float(np.sqrt(np.mean(np.sum(d0[:, :2 if not cfg.sub else 3] ** 2, axis=1))))
        for lab, kn, ov in tiers:
            prof = GN.profile(seed, version=cfg.version)
            GN.set_truth(prof, kn, ov)
            try:
                t1, p1, y1 = sim(WV.from_profile(prof))
                d1 = p1[i1] - p1[i0]
                e = d1 - d0
                row[f'div_{lab}'] = float(np.sqrt(np.mean(np.sum(e[:, :2 if not cfg.sub else 3] ** 2, axis=1))))
                row[f'yaw_{lab}'] = float(np.sqrt(np.mean(((y1[i1] - y1[i0]) - (y0[i1] - y0[i0])) ** 2)))
            except Exception as ex:
                row[f'div_{lab}'] = np.nan
                row[f'err_{lab}'] = str(ex)[:200]
        out.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    keys = sorted({k for r in out for k in r}, key=lambda k: (k not in ('seed', 'family', 'layout'), k))
    with open(csv_path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p1 = sub.add_parser('one')
    p1.add_argument('--seed', required=True, help='world/generate seed or lab/gen config id; with --source labgen a '
                    'lab/gen seed; with --source labgen_named a vehicle name[:instance]')
    p1.add_argument('--no-pem', action='store_true')
    p1.add_argument('--source', default=None, choices=('world', 'labgen', 'labgen_named'))
    p1.add_argument('--family', default=None, help='lab/gen family for --source labgen (default: from the seed)')
    _truth_args(p1)
    p2 = sub.add_parser('run')
    p2.add_argument('--seeds', default='1000-1035')
    p2.add_argument('--jobs', type=int, default=12)
    p2.add_argument('--timeout', type=float, default=4200)
    p2.add_argument('--threads', type=int, default=3)
    p2.add_argument('--out', default=None, help='output directory (default HYDROID_GEN_OUT)')
    _truth_args(p2)
    p3 = sub.add_parser('report')
    p3.add_argument('--tag', default='', help='suffix for results/generality<tag>.csv/.md (e.g. _v2)')
    p3.add_argument('--out', default=None)
    p6 = sub.add_parser('compare', help='Fossen vs independent-truth tables over several run directories')
    p6.add_argument('dirs', nargs='+', help='label=directory pairs; the first is the reference (Fossen)')
    p6.add_argument('--md', default=str(ROOT / 'results/generality_indep.md'))
    p6.add_argument('--csv', default=str(ROOT / 'results/generality_indep.csv'))
    p7 = sub.add_parser('divergence', help='how far the independent truth moves from the Fossen truth (plant only)')
    p7.add_argument('--seeds', default=CHECK_SEEDS)
    p7.add_argument('--csv', default=str(ROOT / 'results/indep_divergence.csv'))
    p5 = sub.add_parser('checkeval', help='setup-check dev evaluation (verdicts vs truth, EE with verdicts)')
    p5.add_argument('--seeds', default=CHECK_SEEDS)
    p5.add_argument('--out', required=True)
    p5.add_argument('--jobs', type=int, default=16)
    p5.add_argument('--no-ee', action='store_true')
    p5.add_argument('--report', action='store_true', help='only summarise --out')
    p4 = sub.add_parser('plot')
    p4.add_argument('--seed', type=int, required=True)
    p4.add_argument('--path', default=None)
    a = ap.parse_args(argv)
    if a.cmd == 'one':
        kw = _truth_kw(a)
        seed = int(a.seed) if a.seed.isdigit() else a.seed
        run_one(seed, pem=not a.no_pem, source=a.source, family=a.family, **kw)
    elif a.cmd == 'run':
        run_many(_seeds(a.seeds), a.jobs, a.timeout, out=Path(a.out).expanduser() if a.out else OUT,
                 threads=a.threads, extra=_truth_cli(a))
    elif a.cmd == 'compare':
        compare([d.split('=', 1) for d in a.dirs], a.md, a.csv)
    elif a.cmd == 'divergence':
        divergence(_seeds(a.seeds), a.csv)
    elif a.cmd == 'plot':
        plot(a.seed, a.path)
    elif a.cmd == 'checkeval':
        if not a.report:
            check_eval_many(_seeds(a.seeds), a.out, a.jobs, ee=not a.no_ee)
        print(check_report(a.out))
    else:
        report(out=Path(a.out).expanduser() if a.out else OUT, csv_path=ROOT / f'results/generality{a.tag}.csv',
               md_path=ROOT / f'results/generality{a.tag}.md')


if __name__ == '__main__':
    main()
