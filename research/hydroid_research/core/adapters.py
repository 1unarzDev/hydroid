"""Build ModelCards from the estimators and vehicles that exist (read-only use of their outputs):

  from_vehicle   a planar.Vehicle (named families rov / cat / torpedo, or a fit's params dict) -> card
  from_fit_ls    fit.fit_ls / fit_oracle output + the samples it was fitted on -> card with a scale-free covariance
                 (row-wise Fisher approximation on the same samples) and a data envelope
  from_reparam   est.reparam.fit_scale_free blocks (decoupled surge/yaw, nominal-wrench input) -> card
  from_mine      est.mine.fit_rows output (identifiable coordinates already) -> card

Mapping to identifiable coordinates (D0021): C = M^-1 [Theta | actuator gains], restricted to the identifier mask; a
row's free basis set is the union of the masks of the rows M^-1 mixes into it (e.g. torpedo sway/yaw).
"""
from __future__ import annotations

import numpy as np

from .card import (BASIS, DOFS, Anchor, DataProvenance, Envelope, ModelCard, Posterior, SegmentRecord, Structure,
                   VehicleDescription)

_TOL = 1e-12


def _actuator_names(v):
    return [f"t{i}" for i in range(v.n_act)] if v.kind == "thr" else ["prop", "rudder"]


def _vehicle_desc(v, notes=""):
    p = v.params
    return VehicleDescription(name=v.name, kind=v.kind, actuator_names=_actuator_names(v),
                              B=np.asarray(p["B"], float) if v.kind == "thr" else None,
                              cmd_lo=np.asarray(v.cmd_lo, float), cmd_hi=np.asarray(v.cmd_hi, float),
                              lag=np.asarray(p["lag"], float), delay_s=float(v.delay_s),
                              mrb=None if v.mrb is None else np.asarray(v.mrb, float), notes=notes or v.notes)


def design_envelope(v, input_names):
    """Box the vehicle is designed to operate in (fit.truth_samples default: up to 1.3 x deploy speed). NOT data
    supported: the source says so and readiness must not rely on it."""
    U = v.speeds.get("deploy", 1.0) * 1.3
    rmax = 1.5 if v.kind == "thr" else 0.5
    lo = np.concatenate([[-0.5 * U, -0.5 * U, -rmax], v.cmd_lo])
    hi = np.concatenate([[U, 0.5 * U, rmax], v.cmd_hi])
    return Envelope(list(DOFS) + list(input_names), lo, hi, source="design box from vehicle speeds (no data)")


def scale_free(v, params=None, actuator_model="auto", cls="mask"):
    """(structure rows, phi, actuator_model) of the identifier class in identifiable coordinates."""
    p = v.params if params is None else params
    M = np.asarray(p["M"], float)
    Th = np.asarray(p["Theta"], float).copy()
    mask = np.asarray(v.mask, bool) if cls == "mask" else np.ones_like(Th, bool)
    Th[~mask] = 0.0
    Mi = np.linalg.inv(M)
    mix = np.abs(Mi) > _TOL
    diagM = np.allclose(M, np.diag(np.diag(M)))
    Cb = Mi @ Th
    rows, vals = [[] for _ in range(3)], [[] for _ in range(3)]
    for d in range(3):
        bmask = np.any(mask[mix[d]], axis=0)
        for k in range(len(BASIS)):
            if bmask[k]:
                rows[d].append(BASIS[k])
                vals[d].append(Cb[d, k])
    if v.kind == "thr":
        kf, kr = np.asarray(p["kf"], float), np.asarray(p["kr"], float)
        B = np.asarray(p["B"], float)
        if actuator_model == "auto":
            same = np.allclose(kf, kf[0]) and np.allclose(kr, kr[0])
            actuator_model = "thr_shared" if (same and diagM) else "thr_per"
        if actuator_model == "thr_shared":
            if not diagM:
                raise ValueError("thr_shared needs a diagonal M")
            for d in range(3):
                if np.any(np.abs(B[d]) > _TOL):
                    rows[d] += [f"thr+[{DOFS[d]}]", f"thr-[{DOFS[d]}]"]
                    vals[d] += [np.mean(kf) / M[d, d], np.mean(kr) / M[d, d]]
        else:
            Gf, Gr = Mi @ B * kf, Mi @ B * kr
            pat = (mix.astype(float) @ (np.abs(B) > _TOL).astype(float)) > 0
            for d in range(3):
                for i in range(v.n_act):
                    if pat[d, i]:
                        rows[d] += [f"thr+{i}", f"thr-{i}"]
                        vals[d] += [Gf[d, i], Gr[d, i]]
    else:
        actuator_model = "fin"
        G = np.column_stack([[p["kf"][0], 0, 0], [p["kr"][0], 0, 0], p["Gd"]])
        CG = Mi @ G
        pat = (mix.astype(float) @ (np.abs(G) > _TOL).astype(float)) > 0
        for d in range(3):
            for j, nm in enumerate(["prop+", "prop-", "rud"]):
                if pat[d, j]:
                    rows[d].append(nm)
                    vals[d].append(CG[d, j])
    return rows, np.array(sum(vals, []), float), actuator_model


def _anchors_bollard(v, params):
    p = params
    out = []
    kf = np.asarray(p["kf"], float)
    src = "vehicle card forward gain (bollard/bench calibration assumed)"
    if v.kind == "thr" and not np.allclose(kf, kf[0]):
        out += [Anchor(f"kf_{i}", float(k), 0.0, "gain", "N", "scale", src, "assumed") for i, k in enumerate(kf)]
    else:
        out.append(Anchor("kf", float(np.mean(kf)), 0.0, "gain", "N", "scale", src, "assumed"))
    if v.kind == "fin":
        M = np.asarray(p["M"], float)
        for (i, j) in [(1, 1), (1, 2), (2, 2)]:
            out.append(Anchor(f"M[{i},{j}]", float(M[i, j]), 0.0, "mass", "kg" if i == j == 1 else "-", "scale",
                              "rigid body + added-mass prior (sway/yaw block; rudder gains are free)", "prior"))
    if v.mrb is not None:
        for d in range(3):
            out.append(Anchor(f"M_RB[{d},{d}]", float(v.mrb[d, d]), 0.0, "mass", "kg" if d < 2 else "kg m^2", "info",
                              "weighed rigid-body mass/inertia (not a scale anchor while M_A and gains are free)",
                              "measured"))
    return out


def from_vehicle(v, params=None, actuator_model="auto", cls="mask", cov=None, rel_sd=None, envelope=None,
                 estimator="vehicle card (nominal values)", notes=""):
    """Card of a planar.Vehicle (identifier class unless cls="full"). Without ``cov``/``rel_sd`` the posterior is a
    point (no uncertainty claim). ``rel_sd``: diagonal prior sd = rel_sd * max(|phi|, 1e-3)."""
    params = v.params if params is None else params
    rows, phi, am = scale_free(v, params, actuator_model, cls)
    st = Structure(actuator_model=am, rows=rows,
                   notes=f"planar identifier class ({cls}); truth-only terms outside the mask are not modelled")
    names = st.coord_names
    if cov is None and rel_sd is not None:
        cov = np.diag((rel_sd * np.maximum(np.abs(phi), 1e-3)) ** 2)
    post = Posterior(names, phi, None if cov is None else np.asarray(cov, float), estimator=estimator)
    vd = _vehicle_desc(v)
    card = ModelCard(vd, st, post, anchors=_anchors_bollard(v, params), notes=notes)
    card.envelope = design_envelope(v, card.input_names) if envelope is None else envelope
    return card


def _row_cov(card, nu, a, nudot, volt=None, weights=None, refit=False):
    X = card.features_np(nu, a, volt)
    C = card.C()
    F = card.features
    w = np.ones(len(nu)) if weights is None else np.asarray(weights, float)
    m = (w > 0) & np.all(np.isfinite(X), axis=1) & np.all(np.isfinite(nudot), axis=1)
    covs, means, sig = [], [], np.zeros(3)
    for d in range(3):
        idx = [F.index(f_) for f_ in card.structure.rows[d]]
        if not idx:
            continue
        Xd, y, ww = X[m][:, idx], nudot[m, d] - X[m] @ card.structure.C_fixed[d], w[m]
        sw = np.sqrt(ww)
        if refit:
            b, *_ = np.linalg.lstsq(Xd * sw[:, None], y * sw, rcond=None)
        else:
            b = C[d, idx] - card.structure.C_fixed[d, idx]
        res = y - Xd @ b
        s2 = float(np.sum(ww * res ** 2) / max(np.sum(ww) - len(idx), 1.0))
        r = res * sw
        rho = float(np.clip(np.corrcoef(r[:-1], r[1:])[0, 1], 0, 0.999)) if len(r) > 10 and np.std(r) > 0 else 0.0
        covs.append(s2 * (1 + rho) / (1 - rho) * np.linalg.pinv((Xd * ww[:, None]).T @ Xd))
        means.append(b)
        sig[d] = np.sqrt(s2)
    p = card.p
    Cv = np.zeros((p, p))
    o = 0
    for c in covs:
        Cv[o:o + len(c), o:o + len(c)] = c
        o += len(c)
    return np.concatenate(means), Cv, sig, int(m.sum())


def from_fit_ls(v, fit_out, nu, a, nudot, volt=None, anchor="bollard", actuator_model="auto", refit=False,
                weights=None, segments=None, qualification=None, pathway="sim", source="", hull_dims="auto",
                envelope_margin=0.0):
    """Card from ``fit.fit_ls`` (or fit_oracle) output and the samples it was fitted on (nu = relative velocity,
    actuator states a, nudot). Mean: the fit mapped to identifiable coordinates (refit=True: re-estimated row-wise in
    those coordinates, = est.mine.fit_rows). Covariance: row-wise scale-free equation-error Fisher approximation on
    the same samples, AR(1)-inflated. Envelope: box + hull of the samples."""
    params = fit_out[0] if isinstance(fit_out, tuple) else fit_out
    if anchor not in ("bollard", "none"):
        raise ValueError(anchor)
    card = from_vehicle(v, params, actuator_model=actuator_model,
                        estimator=f"fit.fit_ls equation error (anchor={anchor}) mapped to scale-free coordinates; "
                                  "cov = row-wise scale-free Fisher approximation" + (" (refit)" if refit else ""))
    if anchor == "none":
        card.anchors = [an for an in card.anchors if an.role != "scale"]
    nu, a, nudot = np.asarray(nu, float), np.asarray(a, float), np.asarray(nudot, float)
    mean, cov, sig, n = _row_cov(card, nu, a, nudot, volt, weights, refit)
    card.posterior.mean, card.posterior.cov, card.posterior.sigma, card.posterior.n_data = mean, cov, sig, n
    keep = np.ones(len(nu), bool) if weights is None else np.asarray(weights) > 0
    card.envelope = Envelope.from_samples(list(DOFS) + card.input_names, np.hstack([nu, a])[keep],
                                          None if volt is None else np.asarray(volt)[keep], hull_dims=hull_dims,
                                          margin=envelope_margin, source=source or "fit samples")
    card.provenance = DataProvenance(segments=list(segments or [SegmentRecord(source or "fit samples",
                                                                              pathway=pathway)]),
                                     qualification=qualification or {"status": "not run"}, pathways=[pathway])
    return card


# ----------------------------------------------------------------------------- est.reparam
_PHYS = {"D_u": "u", "D_uu": "u|u|", "D_v": "v", "D_vv": "v|v|", "D_r": "r", "D_rr": "r|r|"}
_MASS = {"M_u": 0, "M_v": 1, "M_r": 2}
_FORCE = ["fX", "fY", "fN"]


def _anchor_from(a):
    if isinstance(a, Anchor):
        return a
    mu, sd = a["value"]
    if a["type"] == "gain":
        return Anchor("k", float(mu), float(sd), "gain", "-", "scale", a.get("source", ""), a.get("fidelity", "measured"))
    d = _MASS[a["name"]]
    return Anchor(f"M[{d},{d}]", float(mu), float(sd), "mass", "kg" if d < 2 else "kg m^2", "scale",
                  a.get("source", ""), a.get("fidelity", "prior"))


def from_reparam(fits, blocks=None, anchors=(), volt=None, vehicle_name="vehicle", actuator_names=None,
                 lag=None, delay_s=0.0, segments=None, qualification=None, pathway="log", source="", notes=""):
    """Card from ``est.reparam.fit_scale_free`` outputs (one per block; block physical names [M_d, D_d, D_dd] and
    nuisance b_*). Model per identified row d: nu_dot_d = (k/M) f_d - (D/M) nu_d - (D2/M) nu_d|nu_d| - b/M, input =
    the nominal body wrench from the thrust map at gain 1 (structure "wrench"). Covariance by the delta method from
    the block covariance (nuisance included). Envelope from the blocks' velocity and wrench columns (weight > 0)."""
    rows = [[] for _ in range(3)]
    vals, covs = {}, {}
    any_bias = any(len(f["names"]) > len(f["phys_names"]) for f in fits)
    for f in fits:
        ph = list(f["phys_names"])
        d = _MASS[ph[0]]
        phi, cov = np.asarray(f["phi"], float), np.asarray(f["cov"], float)
        q = len(phi)
        feats, g = [_FORCE[d]], np.zeros((q, q))
        c = [1.0 / phi[0]]
        g[0, 0] = -1.0 / phi[0] ** 2
        allnames = ph + [n[:-2] if n.endswith("/k") else n for n in f["names"][len(ph):]]
        for j in range(1, q):
            nm = allnames[j]
            feats.append(_PHYS[nm] if j < len(ph) else "1")
            c.append(-phi[j] / phi[0])
            g[j, 0] = phi[j] / phi[0] ** 2
            g[j, j] = -1.0 / phi[0]
        cc = g @ cov @ g.T
        order = sorted(range(q), key=lambda j: (BASIS + ["1"] + _FORCE).index(feats[j]))
        rows[d] = [feats[j] for j in order]
        vals[d] = np.array(c)[order]
        covs[d] = cc[np.ix_(order, order)]
    st = Structure("wrench", rows, bias=any_bias, notes="decoupled rows from est.reparam; unlisted DOFs not identified")
    mean = np.concatenate([vals[d] for d in range(3) if rows[d]])
    p = len(mean)
    Cv = np.zeros((p, p))
    o = 0
    for d in range(3):
        if rows[d]:
            k = len(rows[d])
            Cv[o:o + k, o:o + k] = covs[d]
            o += k
    post = Posterior(st.coord_names, mean, Cv, estimator="est.reparam.fit_scale_free (weighted LS, AR(1)-inflated) "
                     "-> ratios by delta method", n_data=int(sum(f["n"] for f in fits)))
    vd = VehicleDescription(vehicle_name, "wrench", list(actuator_names or []),
                            lag=None if lag is None else np.asarray(lag, float), delay_s=float(delay_s), notes=notes)
    card = ModelCard(vd, st, post, anchors=[_anchor_from(a) for a in anchors], notes=notes)
    if blocks is not None:
        names, cols, ws = [], [], []
        for b, f in zip(blocks, fits):
            d = _MASS[f["phys_names"][0]]
            names += [DOFS[d], _FORCE[d]]
            cols += [b.Phi[:, 1], b.f]
            ws.append(np.asarray(b.w, float))
        if len({len(c_) for c_ in cols}) == 1:
            keep = np.all(np.column_stack(ws) > 0, axis=1)
            Z = np.column_stack(cols)[keep]
            order = sorted(range(len(names)), key=lambda j: (list(DOFS) + _FORCE).index(names[j]))
            vv = None if volt is None else np.asarray(volt, float)[keep] if np.size(volt) == len(keep) else volt
            card.envelope = Envelope.from_samples([names[j] for j in order], Z[:, order], vv,
                                                  source=source or "reparam blocks (weight > 0)")
        else:                                                # blocks on different grids: per-variable box, no hull
            lo, hi = [], []
            for c_, w_ in zip(cols, [w for w in ws for _ in (0, 1)]):
                z = c_[w_ > 0]
                lo.append(z.min())
                hi.append(z.max())
            card.envelope = Envelope(names, np.array(lo), np.array(hi), source=source or "reparam blocks (box only)")
            if volt is not None:
                card.envelope.volt_range = [float(np.nanmin(volt)), float(np.nanmax(volt))]
    card.provenance = DataProvenance(segments=list(segments or []), qualification=qualification or {},
                                     pathways=[pathway])
    return card


# ----------------------------------------------------------------------------- est.mine
def from_mine(spec, fit, v=None, envelope=None, segments=None, qualification=None, pathway="log", source="",
              v_nom=16.0):
    """Card from ``est.mine.fit_rows`` (coordinates C = M^-1 [Theta, B kf, B kr] per row, thrusters identical;
    deadband and voltage law of the qualified pipeline). ``v`` (planar.Vehicle) supplies bounds, lag, delay, name."""
    ren = {"kf_prop": "prop+", "kr_prop": "prop-", "rud": "rud"}
    rows = []
    for d in range(3):
        r = []
        for n in spec.names[d]:
            if spec.kind == "thr" and n in ("kf", "kr"):
                r.append(f"thr{'+' if n == 'kf' else '-'}[{DOFS[d]}]")
            else:
                r.append(ren.get(n, n))
        rows.append(r)
    am = "thr_shared" if spec.kind == "thr" else "fin"
    st = Structure(am, rows, deadband=float(spec.db), gamma=float(spec.gamma), v_nom=v_nom,
                   notes="est.mine identifiable structure (identical thrusters)")
    post = Posterior(st.coord_names, np.asarray(fit["phi"], float), np.asarray(fit["cov"], float),
                     estimator="est.mine.fit_rows (row-wise weighted LS, AR(1)-inflated)",
                     sigma=np.asarray(fit.get("sigma"), float) if fit.get("sigma") is not None else None,
                     n_data=int(fit.get("n", 0)))
    if v is not None:
        vd = _vehicle_desc(v)
    else:
        n = spec.n_act
        vd = VehicleDescription("vehicle", spec.kind, [f"t{i}" for i in range(n)] if spec.kind == "thr"
                                else ["prop", "rudder"], B=None if spec.B is None else np.asarray(spec.B, float),
                                cmd_lo=-np.ones(n), cmd_hi=np.ones(n))
    card = ModelCard(vd, st, post, envelope=envelope)
    card.provenance = DataProvenance(segments=list(segments or []), qualification=qualification or {},
                                     pathways=[pathway], notes=source)
    return card
