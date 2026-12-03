"""Truth tiers behind one interface (sim_architecture.md §3).

    from hydroid_research import truth
    T = truth.factory("F1b", v)                       # F1b defaults (all effects on at physical defaults)
    T = truth.factory("F1b", v, wall=0, memory=2.0)   # ablate / scale single effects (multipliers on defaults)
    T = truth.factory("F1", v)                        # the planar F1 truth through the same interface

Names: "F1" (hydroid_research.planar, in the rich identifier class) and "F1b" (out-of-class: strip cross-flow drag, thruster
interaction, wall images, fluid memory, tether; see truth/f1b.py for physics and sources). Knobs: truth.KNOBS.
"""
from __future__ import annotations

from .core import Truth
from .f1b import DEFAULTS, KNOBS, RANGES

TIERS = ("F1", "F1b")


def factory(name, vehicle, pool=None, overrides=None, **knobs):
    """Truth object for ``vehicle`` (a planar.Vehicle card). ``pool`` = (L, W) for wall effects (default
    vehicle.arena); ``overrides`` replaces family DEFAULTS entries (physical values); ``knobs`` are multipliers on
    the defaults (0 = off)."""
    if name not in TIERS:
        raise ValueError(f"unknown truth tier {name!r}; known: {TIERS}")
    if name == "F1" and knobs:
        raise ValueError("F1 has no knobs")
    return Truth(name, vehicle, knobs=knobs or None, pool=pool, overrides=overrides)


__all__ = ["factory", "Truth", "KNOBS", "DEFAULTS", "RANGES", "TIERS"]
