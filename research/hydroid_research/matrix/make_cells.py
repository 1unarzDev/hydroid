"""Build cells.json for a matrix wave.  python -m hydroid_research.matrix.make_cells WAVE OUT.json

dev      seeds 1000-1009: every vehicle x plan x path x mixer family with no ablation (+ the astro ladder baseline),
         and every ablation on quick x both paths at seeds 1000-1004 (mixer family alternating by seed). Used to calibrate uncertainty and find failures.
confirm  seeds 2000-2029, the same layout, analysed once, by the pre-registered rules (docs/validation.md).
dev4, confirm2   (added 2026-12-04 after the fixes) dev + kinds layouts together with G10 verify cells on quick;
         dev4 seeds 1000+, confirm2 seeds 3000+ (never used before), scored once against G1-G10.
kinds_dev, kinds_confirm
         the same layout over the actuator-kind vehicles (vehicles.KINDS), plus the no_command ablation (a
         command-free fit) on every vehicle, kept apart so the pre-registered dev and confirm waves do not change.
"""
from __future__ import annotations

import json
import sys

VEHICLES = ['diff_boat', 'omni_boat', 'pvc_sub', 'bluerov2_heavy', 'torpedo_bow', 'twin_bow_boat', 'vectored6_boat']
PLANS = ['quick', 'standard', 'manual', 'manual_hh']
PATHS = ['thrusters', 'body']
ABLATIONS = ['noisy', 'latency', 'sag', 'dead_thruster', 'no_current', 'bollard', 'no_volt']
KIND_VEHICLES = ['table_boat', 'azimuth_boat', 'rudder_boat', 'torpedo_fins']
KIND_ABLATIONS = ['no_command']   # kinds waves only: a command-free fit (coasts only) on every vehicle


MIXERS = ['thrust', 'effort']     # how the vehicle's own stack mixes: thrust-space or effort-space (mhseals)


def cells(wave):
    if wave in ('dev4', 'confirm2'):
        # after the 2026-12-04 fixes: everything (main + kinds vehicles), verify cells for G10 on quick/no ablation;
        # confirm2 uses seeds never used before (3000+)
        b = 1000 if wave == 'dev4' else 3000
        out = cells('dev' if wave == 'dev4' else 'confirm') + cells('kinds_dev' if wave == 'dev4' else 'kinds_confirm')
        shift = b - (1000 if wave == 'dev4' else 2000)
        for c in out:
            c['seed'] += shift
            if c['plan'] == 'quick' and c['ablation'] == 'none':
                c['verify'] = True
        return out
    base = {'dev': 1000, 'confirm': 2000, 'kinds_dev': 1000, 'kinds_confirm': 2000}[wave]
    n_main, n_abl = (10, 5) if wave.endswith('dev') else (30, 15)
    vehicles = KIND_VEHICLES if wave.startswith('kinds') else VEHICLES
    out = []
    for v in vehicles:
        for s in range(base, base + n_main):
            for plan in PLANS:
                for path in PATHS:
                    for mx in MIXERS:
                        out.append(dict(vehicle=v, plan=plan, path=path, seed=s, ablation='none', mixer=mx,
                                        baseline=plan == 'quick'))
        for s in range(base, base + n_abl):
            for ab in ABLATIONS:
                for path in PATHS:
                    if ab == 'bollard' and path == 'body':
                        continue
                    out.append(dict(vehicle=v, plan='quick', path=path, seed=s, ablation=ab,
                                    mixer=MIXERS[s % 2], baseline=False))
    if wave.startswith('kinds'):
        for v in VEHICLES + KIND_VEHICLES:
            for s in range(base, base + n_abl):
                for ab in KIND_ABLATIONS:
                    out.append(dict(vehicle=v, plan='quick', path='none', seed=s, ablation=ab,
                                    mixer=MIXERS[s % 2], baseline=False))
    return out


def pack(cs, per_job):
    return [cs[i:i + per_job] for i in range(0, len(cs), per_job)]


if __name__ == '__main__':
    wave, path = sys.argv[1], sys.argv[2]
    per = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    cs = cells(wave)
    jobs = pack(cs, per)
    json.dump(jobs, open(path, 'w'))
    print(f'{wave}: {len(cs)} cells in {len(jobs)} jobs of <= {per}')
