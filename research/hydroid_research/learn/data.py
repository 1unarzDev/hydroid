"""DEV corpus access with the held-out seed guards (D0025): TEST [5e6, 6e6) and UNSEEN [7e6, 8e6) are never
generated or read here. Designs are regenerated from (family, seed) and checked against the DEV card hash."""
from __future__ import annotations

import os

from hydroid_research.gen import export, grammar

DEV_DIR = os.path.expanduser("~/.cache/marine-runs/2026-12/hydroid/dev300")
FORBIDDEN = (export.TEST_SEED_RANGE, export.UNSEEN_SEED_RANGE)
DEV_FAMILIES = tuple(grammar.FAMILIES)


class SeedGuardError(RuntimeError):
    pass


def check_seed(seed, family):
    s = int(seed)
    for lo, hi in FORBIDDEN:
        if lo <= s <= hi:
            raise SeedGuardError(f"seed {s} is in a reserved range [{lo}, {hi}]")
    if family not in DEV_FAMILIES:
        raise SeedGuardError(f"family {family} is not a DEV family")
    if s < export.DEV_SEED0:
        raise SeedGuardError(f"seed {s} below DEV_SEED0")
    return s


def design_of(meta):
    """Regenerate the design of a DEV item (seed-guarded) and verify its card hash."""
    check_seed(meta["seed"], meta["family"])
    d = grammar.generate(meta["family"], int(meta["seed"]))
    if d.card_hash() != meta["card"]:
        raise RuntimeError(f"card hash mismatch for {meta}")
    return d


def load(dev_dir=DEV_DIR, with_design=True):
    items = export.load_dev(dev_dir)
    for it in items:
        check_seed(it["meta"]["seed"], it["meta"]["family"])
        if with_design:
            it["design"] = design_of(it["meta"])
    return items
