"""Declared truth-side yaw-inertia (Izz) perturbation: CAD error of the rigid-body yaw inertia (D0119 (b)).

Circularity audit D0119: the GEN-X truth and the prior card shared the rigid-body mass m AND yaw inertia Izz
identically, never perturbed. The weighed mass m is a calibration measurement and stays exact; Izz comes from CAD
and is not weighed, so the truth now carries a declared CAD-error draw on it:

    Izz_true = Izz_cad * exp(SD * clip(z, -2, 2)),  z ~ N(0, 1)          (DECLARED_SD = 0.15, log-normal)

Representation. ``v.mrb`` stays the designer's KNOWN rigid body (weighed m, CAD Izz): every identifier / anchor /
prior consumer reads ``v.mrb`` and therefore never sees the true Izz. The truth dynamics carry it in the total mass
matrix ``v.params["M"][2, 2] += Izz_cad (f - 1)`` (Izz does not enter the planar Coriolis terms, which use m11, m22,
m23 only). ``v.mrb_true`` holds the true rigid body (F1b's fluid-memory term splits added mass with it, so the memory
fraction keeps acting on the added mass only); ``v.izz`` records sd, z, factor and dI.

Flag. Off by default (old results bit-identical: no rng draw, no attribute). On with the environment variable
HYDROID_TRUTH_IZZ_SD = "on" | "declared" (DECLARED_SD) or a float sd, or in-process ``set_sd(x)`` (wins over the
environment). The draw uses its OWN stream, a child SeedSequence of the vehicle's per-seed rng (same entropy, spawn
key + (IZZ_KEY,)), so turning the flag on changes no other truth number of any tier (GEN-X, held-out, named, T3,
LIT-BR2H, CAT-OWN, legacy planar).

Pinned draws (bench.genx_pin): pins hold flag-off truths; apply_pin overwrites the numbers and then calls
``after_pin``, which re-adds dI to the vehicle's M and the truth's M / M_hi when the flag was on at build time.
"""
from __future__ import annotations

import os

import numpy as np

ENV = "HYDROID_TRUTH_IZZ_SD"
DECLARED_SD = 0.15
CLIP = 2.0
IZZ_KEY = 4122                  # spawn-key suffix of the Izz child stream
_STATE = {"sd": None}


def set_sd(x):
    """In-process override (None = read the environment again)."""
    _STATE["sd"] = None if x is None else float(x)


def sd():
    if _STATE["sd"] is not None:
        return float(_STATE["sd"])
    s = os.environ.get(ENV, "").strip().lower()
    if s in ("", "0", "0.0", "off", "false", "no", "none"):
        return 0.0
    if s in ("on", "declared", "true", "yes"):
        return DECLARED_SD
    return float(s)


def child_rng(rng, key):
    """Deterministic child stream of a default_rng(...) generator that does not consume or shift the parent stream."""
    ss = rng.bit_generator.seed_seq
    return np.random.default_rng(np.random.SeedSequence(ss.entropy, spawn_key=tuple(ss.spawn_key) + (int(key),)))


def apply(v, rng):
    """Perturb the truth vehicle's Izz in place when the flag is on (module docstring); returns v."""
    s = sd()
    if s <= 0:
        return v
    if getattr(v, "izz", None):
        raise RuntimeError("Izz perturbation applied twice to the same vehicle")
    z = float(np.clip(child_rng(rng, IZZ_KEY).normal(), -CLIP, CLIP))
    f = float(np.exp(s * z))
    I0 = float(np.asarray(v.mrb, float)[2, 2])
    dI = I0 * (f - 1.0)
    p = dict(v.params)
    M = np.array(p["M"], float, copy=True)
    M[2, 2] += dI
    p["M"] = M
    v.params = p
    mt = np.array(getattr(v, "mrb_true", v.mrb), float, copy=True)
    mt[2, 2] += dI
    v.mrb_true = mt
    v.izz = dict(sd=s, z=z, factor=f, dI=dI, Izz_known=I0, Izz_true=I0 + dI)
    return v


def after_pin(g):
    """Re-apply the build-time Izz shift after bench.genx_pin.apply_pin overwrote the numbers (flag-off pins)."""
    iz = getattr(g.vehicle, "izz", None)
    if not iz:
        return g
    dI = float(iz["dI"])
    M = np.array(g.vehicle.params["M"], float, copy=True)
    M[2, 2] += dI
    g.vehicle.params["M"] = M
    for k in ("M", "M_hi"):
        if k in g.truth.tp_np:
            x = np.array(g.truth.tp_np[k], float, copy=True)
            x[2, 2] += dI
            g.truth.tp_np[k] = x
    g.truth._cache = {}
    g.truth._jstep = None
    g.meta.setdefault("pin", {})["izz_reapplied"] = dict(iz)
    return g
