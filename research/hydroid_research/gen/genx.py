"""GEN-X single entry point: (family, layout, seed) -> F1b truth sim, prior card, identifier-class mask, actuator map.

    from hydroid_research.gen import genx
    g = genx.draw("mono", "twin", 3_000_000)       # one generator draw with its OWN geometry in the F1b truth
    g.truth      # hydroid_research.truth.Truth (tier "F1b" by default): step / rollout / simulator / make_episode / fit_oracle
    g.vehicle    # planar.Vehicle of the truth (truth chain + per-seed unit perturbation), carries f1b_geom/f1b_defaults
    g.card       # design.model.Card: prior chain of the SAME design, weighed M_RB, DEV-calibrated sd (class g.cls)
    g.mask       # (3, K) bool identifier class (export.MASK_THR / MASK_FIN)
    g.actuator   # dict: kind, B (3, n) / Gd, kf, kr, lag, cmd_lo, cmd_hi, thruster names/models/pos/dir/D (planar)
    seeds = genx.cell_seeds("rov", "heavy8", n=5)  # first n seeds >= start whose draw passes filters + planar export

Cells (planar tier, GENX_BRIEF): rov x {vectored6, heavy8, eps6, simple4, red10}, torpedo x {stern},
mono x {twin, diff_bow}, multi x {x4, twin}. torpedo/hover and */azimuth raise (3D tier; see GENX-TRUTH report).

Draw rule. ``grammar.sample_params(family, seed)`` with the layout field ("layout" for rov, "actuation" otherwise)
overwritten by ``layout`` (the layout draw is independent of every other grammar draw, so the remaining parameters
keep their seeded distribution; the same seed gives paired draws across layouts of one family). Then
``coeffs.vehicle_card`` (truth chain L0/L1 + truth perturbation layer; prior chain) and ``export.export_card``.
Truth vehicle = export truth + ``genprior.perturb_truth`` (per-seed TRUTH_SEED_SD unit perturbation and the
dissipativity guard, rng [seed, FAM_ID, 13], exactly as the named-vehicle path) when ``unit_perturb``.

F1b geometry of the draw (``vehicle.f1b_geom``, read by truth.f1b.geom_of): body length / beam / displaced volume
from the design, hull rectangles about the CG (ROV frame box, torpedo L x D, each ASV demihull), planar thruster
positions and directions about the CG (exactly the export allocation: B == planar._alloc(layout) is asserted), prop
diameter per thruster, tether attach at the ROV frame's aft end (0.44 Lx behind the frame centre, as the BlueROV2
GEOM entry). ``vehicle.f1b_defaults``: zero-thrust advance speed per thruster V0_i = J0_cls * n_i * D_i from the
draw's own propeller (rev/s at the draw's voltage, as gen.truth.thrust_truth), J0_cls calibrated so the named
vehicle of the class (BlueROV2 Heavy / RoboBoat cat / REMUS 100 encoded by the grammar) reproduces the F1b DEFAULTS
V0. Other F1b physical defaults (wake, k_x, Coanda, memory f/beta, tether C_D d) stay the class defaults.
Mass, added mass, damping, Kt (kf / kr) and lag come from the draw's own card (export).
Known simplification: f1b.RHO = 1000 is used for jets / wall images also for sea-water draws (rho 1025, <= 2.5 %).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from hydroid_research.gen import coeffs, export, grammar
from hydroid_research.gen.geom import allocation6, planar_alloc

CELLS = {"rov": grammar.ROV_LAYOUTS, "torpedo": ("stern",), "mono": ("twin", "diff_bow"), "multi": ("x4", "twin")}
OUT_OF_TIER = {"torpedo": ("hover",), "mono": ("azimuth",), "multi": ("azimuth",)}
LAYOUT_KEY = {"rov": "layout", "torpedo": "actuation", "mono": "actuation", "multi": "actuation"}
CLS = {"rov": "rov", "torpedo": "torpedo", "mono": "cat", "multi": "cat"}
FAM_ID = {"rov": 1, "torpedo": 3, "mono": 4, "multi": 5}      # rov/torpedo = design.run.FAM_ID; 2 = named cat
DEV_START = 3_000_000
NAMED_OF_CLS = {"rov": "bluerov2_heavy", "cat": "roboboat_cat", "torpedo": "remus100"}


@dataclass
class GenxDraw:
    family: str
    layout: str
    seed: int
    cls: str                       # controller / calibration class: rov | cat | torpedo
    truth: object                  # hydroid_research.truth.Truth
    vehicle: object                # planar.Vehicle (truth)
    card: object                   # design.model.Card (prior)
    mask: np.ndarray               # (3, K) bool
    actuator: dict
    design: object = None          # gen.geom.Design
    meta: dict = field(default_factory=dict)


def _rev_s(t, d):
    """Propeller speed (rev/s) and diameter of thruster t on design d (gen.truth.thrust_truth rule)."""
    c = grammar.CATALOG[t.model]
    D = t.prop_d or c["D"]
    n = c["n_nom"] * (d.voltage / c["V_nom"]) ** 0.6
    if t.prop_d:
        n *= c["D"] / D
    return n, D


@lru_cache(maxsize=None)
def j0(cls):
    """Zero-thrust advance ratio of class cls, calibrated on its named vehicle: J0 = DEFAULTS V0 / (n D)."""
    from hydroid_research.gen import named
    from hydroid_research.truth.f1b import DEFAULTS
    d = named.design(NAMED_OF_CLS[cls])
    t = d.thrusters[0]
    n, D = _rev_s(t, d)
    return float(DEFAULTS[cls]["V0"] / (n * D))


def _check_cell(family, layout):
    if family in OUT_OF_TIER and layout in OUT_OF_TIER[family]:
        raise ValueError(f"{family}/{layout} is not runnable in the planar tier (3D tier needed)")
    if family not in CELLS or layout not in CELLS[family]:
        raise ValueError(f"unknown planar cell {family}/{layout}; cells: {CELLS}")


@lru_cache(maxsize=256)
def design_card(family, layout, seed):
    """(design, card, export) of the draw; cached."""
    _check_cell(family, layout)
    p = grammar.sample_params(family, seed)
    p[LAYOUT_KEY[family]] = layout
    d = grammar.build(family, p, seed)
    card = coeffs.vehicle_card(d)
    ex = export.export_card(card)
    return d, card, ex


def f1b_geometry(d, card, B):
    """(f1b_geom, f1b_defaults, actuator extras) of design d; B = the exported planar allocation (checked)."""
    from hydroid_research import planar as P
    tr = card["truth_raw"]
    cg = np.asarray(tr["cg"], float)
    T6 = allocation6(d.thrusters, cg)
    _, keep = planar_alloc(T6)
    thr = [t for t, k in zip(d.thrusters, keep) if k]
    layout, Ds, V0, names, models = [], [], [], [], []
    for t in thr:
        r = np.asarray(t.pos, float) - cg
        dv = np.asarray(t.dir, float)
        layout.append((float(r[0]), float(r[1]), float(dv[0]), float(dv[1])))
        n, D = _rev_s(t, d)
        Ds.append(D)
        V0.append(n * D)
        names.append(t.name)
        models.append(t.model)
    V = float(tr["V"])
    if d.family == "rov":
        Lx, Ly = d_extent(d)
        g = dict(length=Lx, beam=Ly, disp=V, surface=False, n_seg=1, hulls=[(-cg[0], -cg[1], Lx, Ly)],
                 tether_attach=(-0.44 * Lx - cg[0], -cg[1]))
        cls = "rov"
    elif d.family == "torpedo":
        h = d.hull
        L = h["a"] + h["b"] + h["c"]
        g = dict(length=L, beam=h["d"], disp=V, surface=False, n_seg=4, hulls=[(-cg[0], -cg[1], L, h["d"])],
                 layout=None, prop_x=float(d.thrusters[0].pos[0] - cg[0]), tether_attach=None)
        cls = "torpedo"
    else:
        hs = d.hull["hulls"]
        span = max(abs(hh["y"]) + hh["B"] / 2 for hh in hs)
        g = dict(length=max(hh["L"] for hh in hs), beam=2 * span, disp=V, surface=True, n_seg=2,
                 hulls=[(-cg[0], hh["y"] - cg[1], hh["L"], hh["B"]) for hh in hs], tether_attach=None)
        cls = "cat"
    if cls == "torpedo":
        n, D = _rev_s(d.thrusters[0], d)
        g["D"] = float(D)
        dfl = dict(V0=float(j0(cls) * n * D))
        act = dict(names=[d.thrusters[0].name, "rudder"], models=[d.thrusters[0].model, "fin"], D=[float(D)])
    else:
        lay = np.asarray(layout, float)
        if lay.shape[0] != B.shape[1] or not np.allclose(P._alloc(layout), B, atol=1e-9):
            raise AssertionError("generator thruster layout does not reproduce the exported planar B")
        g["layout"] = layout
        g["D"] = np.asarray(Ds, float)
        dfl = dict(V0=j0(cls) * np.asarray(V0, float))
        act = dict(names=names, models=models, pos=lay[:, :2].copy(), dir=lay[:, 2:].copy(), D=np.asarray(Ds, float))
    return g, dfl, act, cls


def d_extent(d):
    """ROV frame length / width from the frame primitives (plates / rails), not the payload overhang."""
    fr = [p for p in d.prims if p.role in ("plate", "frame")]
    lo = np.min([np.asarray(p.pos) - p.extents() / 2 for p in fr], 0)
    hi = np.max([np.asarray(p.pos) + p.extents() / 2 for p in fr], 0)
    return float(hi[0] - lo[0]), float(hi[1] - lo[1])


def draw(family, layout, seed, tier="F1b", pool=None, unit_perturb=True, overrides=None, **knobs):
    """Single GEN-X entry point.

    Args:
      family, layout: a planar cell (CELLS); 3D-tier cells (torpedo/hover, mono|multi/azimuth) raise ValueError.
      seed: generator seed (GENX_BRIEF ranges: DEV 3,000,000+, G0 10,000+, ...). A draw that fails the generator
        filters or the planar export raises ValueError (use cell_seeds for the first passing seeds).
      tier: hydroid_research.truth tier, "F1b" (out-of-class, default) or "F1" (in-class planar truth of the same vehicle).
      pool: (L, W) wall arena for the F1b images (default: the vehicle's export arena, scaled with its length).
      unit_perturb: apply genprior.perturb_truth (per-seed unit-to-unit perturbation + dissipativity guard).
      overrides, knobs: passed to hydroid_research.truth.factory (physical-default replacements / effect multipliers).
    Returns:
      GenxDraw(family, layout, seed, cls, truth, vehicle, card, mask, actuator, design, meta) where truth is the
      hydroid_research.truth.Truth of the draw with its own geometry, card the prior Card (design.model.Card) of the same
      design, mask the (3, K) identifier class, actuator the planar actuator map (kind, B or Gd, kf, kr, lag, bounds,
      thruster names/models/positions/directions/diameters), meta = filters, metrics, export flags, card hash.
    """
    from hydroid_research import truth as TR
    from hydroid_research.design import genprior as GP
    d, card, ex = design_card(family, layout, int(seed))
    if not all(card["filters"].values()):
        raise ValueError(f"{family}/{layout}/{seed} fails generator filters {[k for k, v in card['filters'].items() if not v]}")
    if not ex["flags"]["exportable"]:
        raise ValueError(f"{family}/{layout}/{seed} is not planar-exportable: {ex['flags']}")
    v = copy.deepcopy(ex["vehicle"])
    B = np.asarray(v.params["B"], float) if v.kind == "thr" else None
    g, dfl, act, cls = f1b_geometry(d, card, B)
    if unit_perturb:
        v = GP.perturb_truth(v, np.random.default_rng([int(seed), FAM_ID[family], 13]))
    else:
        v.guard = []
    v.f1b_geom, v.f1b_defaults = g, dfl
    T = TR.factory(tier, v, pool=pool, overrides=overrides, **knobs)
    pv, half = GP.prior_from_export(ex)
    pcard = GP.card_from_prior(pv, half, cls)
    pcard.fam = cls
    pcard.genx = dict(family=family, layout=layout, seed=int(seed))
    p = v.params
    actuator = dict(kind=v.kind, cmd_lo=np.asarray(v.cmd_lo).copy(), cmd_hi=np.asarray(v.cmd_hi).copy(),
                    kf=np.asarray(p["kf"]).copy(), kr=np.asarray(p["kr"]).copy(), lag=np.asarray(p["lag"]).copy(),
                    delay_s=float(v.delay_s), **act)
    if v.kind == "thr":
        actuator["B"] = np.asarray(p["B"]).copy()
    else:
        actuator["Gd"] = np.asarray(p["Gd"]).copy()
    meta = dict(card=ex["meta"]["card"], length=ex["meta"]["length"], filters=card["filters"], metrics=card["metrics"],
                flags=ex["flags"], tags=d.tags, rho=d.rho, voltage=d.voltage, guard=getattr(v, "guard", []))
    return GenxDraw(family, layout, int(seed), cls, T, v, pcard, np.asarray(v.mask, bool).copy(), actuator, d, meta)


def passes(family, layout, seed):
    d, card, ex = design_card(family, layout, int(seed))
    return all(card["filters"].values()) and ex["flags"]["exportable"]


def cell_seeds(family, layout, n=5, start=DEV_START, max_tries=200):
    """First n seeds >= start whose draw passes the generator filters and the planar export (deterministic)."""
    _check_cell(family, layout)
    out, s = [], int(start)
    while len(out) < n and s < start + max_tries:
        if passes(family, layout, s):
            out.append(s)
        s += 1
    return out
